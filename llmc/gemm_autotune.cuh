/* Optional cuBLASLt tuning for non-batched GEMMs with DEFAULT/BIAS epilogues.
   Only scratch outputs are written during search, including when beta=1.
   The cache shares the existing single-host-thread/single-workspace contract.
*/
#ifndef LLMC_GEMM_AUTOTUNE_CUH
#define LLMC_GEMM_AUTOTUNE_CUH
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
#include "cuda_common.h"
#include "cublas_common.h"

#ifndef LLMC_GEMM_AUTOTUNE
#define LLMC_GEMM_AUTOTUNE 0
#endif
static_assert(LLMC_GEMM_AUTOTUNE == 0 || LLMC_GEMM_AUTOTUNE == 1, "Invalid autotune flag");

struct GemmAlgorithmChoice {
    cublasLtMatmulAlgo_t algo;
    size_t workspace;
};
struct GemmTuningStats {
    size_t searches = 0, hits = 0, rejected = 0, selected = 0, frozen_misses = 0;
    double setup_ms = 0;
};
static GemmTuningStats gemm_tuning_stats;
static bool gemm_tuning_frozen = false;
using GemmTuningKey = std::array<uint64_t, 16>;
static std::map<GemmTuningKey, GemmAlgorithmChoice> gemm_algorithm_cache;

void gemm_autotune_reset() {
    gemm_algorithm_cache.clear();
    gemm_tuning_stats = {};
    gemm_tuning_frozen = false;
}
void gemm_autotune_freeze(bool frozen = true) { gemm_tuning_frozen = frozen; }
void gemm_autotune_print_stats(const char* phase) {
    printf("GEMM_AUTOTUNE_STATS phase=%s enabled=%d cache=%zu searches=%zu hits=%zu "
           "rejected=%zu selected=%zu frozen_misses=%zu setup_ms=%.3f workspace_cap_bytes=%zu\n",
           phase, LLMC_GEMM_AUTOTUNE, gemm_algorithm_cache.size(), gemm_tuning_stats.searches,
           gemm_tuning_stats.hits, gemm_tuning_stats.rejected, gemm_tuning_stats.selected,
           gemm_tuning_stats.frozen_misses, gemm_tuning_stats.setup_ms, cublaslt_workspace_size);
}

#if LLMC_GEMM_AUTOTUNE
__global__ void gemm_validate_candidate(const floatX* actual, const floatX* reference,
                                       size_t count, unsigned int* invalid) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = (float)actual[i], y = (float)reference[i];
    constexpr float tolerance = sizeof(floatX) == 4 ? 1e-4f :
                               PRECISION_MODE == PRECISION_FP16 ? 3e-3f : 2e-2f;
    if (!isfinite(x) || !isfinite(y) || fabsf(x - y) > tolerance * (1.f + fabsf(y))) {
        atomicExch(invalid, 1u);
    }
}

// Release temporary buffers even on the ordinary memory-pressure fallback path.
struct GemmTuningScratch {
    floatX *output = nullptr, *reference = nullptr, *initial = nullptr;
    unsigned int* invalid = nullptr;
    cudaEvent_t start = nullptr, end = nullptr;
    ~GemmTuningScratch() {
        if (start) cudaCheck(cudaEventDestroy(start));
        if (end) cudaCheck(cudaEventDestroy(end));
        if (output) cudaCheck(cudaFree(output));
        if (reference) cudaCheck(cudaFree(reference));
        if (initial) cudaCheck(cudaFree(initial));
        if (invalid) cudaCheck(cudaFree(invalid));
    }
    bool allocate(void** p, size_t bytes) {
        cudaError_t status = cudaMalloc(p, bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();  // consume this expected allocation failure only
            return false;
        }
        cudaCheck(status);
        return true;
    }
};

static uint32_t gemm_pointer_alignment(const void* ptr) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    uint32_t alignment = 256;
    while (address % alignment) alignment /= 2;
    return alignment;
}

static int gemm_algorithm_id(const cublasLtMatmulAlgo_t& algo) {
    int id = -1;
    size_t written = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &written);
    return id;
}

static GemmAlgorithmChoice gemm_run_search(
        cublasLtMatmulDesc_t operation, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
        cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D,
        const floatX* a, const floatX* b, const floatX* d, int m, int n, int k,
        bool transA, bool transB, bool has_bias, bool accumulate,
        cudaStream_t stream, const GemmAlgorithmChoice& baseline) {
    NvtxRange range("gemm_autotune_search");
    if (m <= 0 || n <= 0 || (size_t)m > SIZE_MAX / (size_t)n / sizeof(floatX)) return baseline;
    const size_t count = (size_t)m * n, bytes = count * sizeof(floatX);
    GemmTuningScratch scratch;
    if (!scratch.allocate((void**)&scratch.output, bytes) ||
        !scratch.allocate((void**)&scratch.reference, bytes) ||
        (accumulate && !scratch.allocate((void**)&scratch.initial, bytes)) ||
        !scratch.allocate((void**)&scratch.invalid, sizeof(unsigned int))) {
        printf("GEMM_AUTOTUNE fallback=memory m=%d n=%d k=%d scratch_bytes=%zu\n",
               m, n, k, bytes * (accumulate ? 3 : 2));
        return baseline;
    }
    cudaCheck(cudaEventCreate(&scratch.start));
    cudaCheck(cudaEventCreate(&scratch.end));
    if (accumulate) cudaCheck(cudaMemcpyAsync(scratch.initial, d, bytes, cudaMemcpyDeviceToDevice, stream));
    const float alpha = 1.f, beta = accumulate ? 1.f : 0.f;
    auto reset_output = [&](floatX* dest) {
        if (accumulate) cudaCheck(cudaMemcpyAsync(dest, scratch.initial, bytes, cudaMemcpyDeviceToDevice, stream));
    };
    auto launch = [&](const GemmAlgorithmChoice& choice, floatX* dest) {
        return cublasLtMatmul(cublaslt_handle, operation, &alpha, a, A, b, B,
                             &beta, dest, C, dest, D, &choice.algo, cublaslt_workspace,
                             choice.workspace, stream);
    };
    reset_output(scratch.reference);
    cublasCheck(launch(baseline, scratch.reference));
    cudaCheck(cudaStreamSynchronize(stream));

    std::vector<GemmAlgorithmChoice> candidates{baseline};
    cublasLtMatmulPreference_t preference;
    cublasCheck(cublasLtMatmulPreferenceCreate(&preference));
    const uint32_t alignments[] = {gemm_pointer_alignment(a), gemm_pointer_alignment(b),
                                   gemm_pointer_alignment(d), gemm_pointer_alignment(d)};
    const cublasLtMatmulPreferenceAttributes_t attrs[] = {
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
    for (int i = 0; i < 4; ++i) {
        cublasCheck(cublasLtMatmulPreferenceSetAttribute(preference, attrs[i], &alignments[i], sizeof(uint32_t)));
    }
    // Eight candidates per budget, at most 25 including the original heuristic.
    std::vector<size_t> budgets{0, std::min(cublaslt_workspace_size, (size_t)4 * 1024 * 1024), cublaslt_workspace_size};
    std::sort(budgets.begin(), budgets.end());
    budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
    for (size_t budget : budgets) {
        cublasCheck(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &budget, sizeof(budget)));
        cublasLtMatmulHeuristicResult_t found[8] = {};
        int returned = 0;
        auto status = cublasLtMatmulAlgoGetHeuristic(cublaslt_handle, operation, A, B, C, D,
                                                    preference, 8, found, &returned);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED) continue;
        cublasCheck(status);
        for (int i = 0; i < returned; ++i) {
            if (found[i].state != CUBLAS_STATUS_SUCCESS || found[i].workspaceSize > budget) continue;
            cublasLtMatmulHeuristicResult_t checked = {};
            if (cublasLtMatmulAlgoCheck(cublaslt_handle, operation, A, B, C, D, &found[i].algo, &checked)
                    != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS ||
                    checked.workspaceSize > cublaslt_workspace_size) continue;
            GemmAlgorithmChoice choice{found[i].algo, checked.workspaceSize};
            bool duplicate = false;
            for (const auto& existing : candidates) {
                duplicate |= std::memcmp(&existing.algo, &choice.algo, sizeof(choice.algo)) == 0;
            }
            if (!duplicate) candidates.push_back(choice);
        }
    }
    cublasCheck(cublasLtMatmulPreferenceDestroy(preference));

    std::vector<bool> valid(candidates.size(), true);
    std::vector<std::vector<float>> timings(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        reset_output(scratch.output);
        const auto status = launch(candidates[i], scratch.output);
        cudaCheck(cudaStreamSynchronize(stream));  // asynchronous CUDA errors must not be hidden
        if (status != CUBLAS_STATUS_SUCCESS) {
            if (i == 0) cublasCheck(status);
            valid[i] = false;
        } else {
            cudaCheck(cudaMemsetAsync(scratch.invalid, 0, sizeof(unsigned int), stream));
            gemm_validate_candidate<<<CEIL_DIV(count, (size_t)256), 256, 0, stream>>>(
                scratch.output, scratch.reference, count, scratch.invalid);
            cudaCheck(cudaGetLastError());
            unsigned int invalid = 0;
            cudaCheck(cudaMemcpyAsync(&invalid, scratch.invalid, sizeof(invalid), cudaMemcpyDeviceToHost, stream));
            cudaCheck(cudaStreamSynchronize(stream));
            valid[i] = invalid == 0;
        }
        if (!valid[i]) ++gemm_tuning_stats.rejected;
    }
    // Invalid reference data (e.g. NaN) must not be used to select another algorithm.
    if (!valid[0]) return baseline;
    for (int round = 0; round < 3; ++round) {
        for (size_t j = 0; j < candidates.size(); ++j) {
            const size_t i = round % 2 ? candidates.size() - 1 - j : j;
            if (!valid[i]) continue;
            float total_ms = 0;
            for (int repeat = 0; repeat < 3; ++repeat) {
                // Restore beta=1 input outside the measured interval, on the same stream.
                reset_output(scratch.output);
                cudaCheck(cudaEventRecord(scratch.start, stream));
                auto status = launch(candidates[i], scratch.output);
                cudaCheck(cudaEventRecord(scratch.end, stream));
                cudaCheck(cudaEventSynchronize(scratch.end));
                if (status != CUBLAS_STATUS_SUCCESS) {
                    if (i == 0) cublasCheck(status);
                    valid[i] = false;
                    ++gemm_tuning_stats.rejected;
                    break;
                }
                float elapsed = 0;
                cudaCheck(cudaEventElapsedTime(&elapsed, scratch.start, scratch.end));
                total_ms += elapsed;
            }
            if (valid[i]) timings[i].push_back(total_ms / 3);
        }
    }
    std::vector<float> medians(candidates.size(), std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (valid[i] && timings[i].size() == 3) {
            std::sort(timings[i].begin(), timings[i].end());
            medians[i] = timings[i][1];
        }
    }
    size_t best = 0;
    for (size_t i = 1; i < candidates.size(); ++i) if (medians[i] < medians[best]) best = i;
    // A small apparent gain is not sufficient to replace the baseline algorithm.
    if (!(medians[best] < medians[0] * 0.99f)) best = 0;
    if (best != 0) ++gemm_tuning_stats.selected;
    printf("GEMM_AUTOTUNE m=%d n=%d k=%d transA=%d transB=%d bias=%d beta=%d candidates=%zu "
           "baseline_algo=%d selected_algo=%d baseline_ms=%.6f selected_ms=%.6f workspace_bytes=%zu\n",
           m, n, k, transA, transB, has_bias, accumulate, candidates.size(), gemm_algorithm_id(baseline.algo),
           gemm_algorithm_id(candidates[best].algo), medians[0], medians[best], candidates[best].workspace);
    return candidates[best];
}
#endif

static GemmAlgorithmChoice gemm_select_algorithm(
        cublasLtMatmulDesc_t operation, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B,
        cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D,
        const floatX* a, const floatX* b, const floatX* d, const floatX* bias,
        int m, int n, int k, bool transA, bool transB, bool accumulate, bool backward,
        int batch_count, const floatX* pre_gelu, cudaStream_t stream,
        const cublasLtMatmulHeuristicResult_t& heuristic) {
    const GemmAlgorithmChoice baseline{heuristic.algo, cublaslt_workspace_size};
#if LLMC_GEMM_AUTOTUNE
    // Auxiliary outputs/gradients need separate scratch ownership: preserve their original path.
    if (batch_count != 0 || pre_gelu != nullptr || (backward && bias)) return baseline;
    int device = 0;
    cudaCheck(cudaGetDevice(&device));
    const GemmTuningKey key{{(uint64_t)device, (uint64_t)m, (uint64_t)n, (uint64_t)k,
        transA, transB, accumulate, bias != nullptr, (uint64_t)cublas_compute, (uint64_t)CUBLAS_LOWP,
        cublaslt_workspace_size, gemm_pointer_alignment(a), gemm_pointer_alignment(b),
        gemm_pointer_alignment(d), gemm_pointer_alignment(bias), backward}};
    auto found = gemm_algorithm_cache.find(key);
    if (found != gemm_algorithm_cache.end()) {
        ++gemm_tuning_stats.hits;
        return found->second;
    }
    cudaStreamCaptureStatus capture;
    cudaCheck(cudaStreamIsCapturing(stream, &capture));
    if (gemm_tuning_frozen || capture != cudaStreamCaptureStatusNone) {
        ++gemm_tuning_stats.frozen_misses;
        return baseline;
    }
    ++gemm_tuning_stats.searches;
    const auto start = std::chrono::steady_clock::now();
    auto choice = gemm_run_search(operation, A, B, C, D, a, b, d, m, n, k,
                                  transA, transB, bias != nullptr, accumulate, stream, baseline);
    gemm_tuning_stats.setup_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    gemm_algorithm_cache.emplace(key, choice);
    return choice;
#else
    return baseline;
#endif
}
#endif
