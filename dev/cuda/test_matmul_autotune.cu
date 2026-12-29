// Exercise the production GEMM wrapper, independently of GPT-2 checkpoints.
// make test_matmul_autotune PRECISION=FP32 GEMM_AUTOTUNE=1
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "../../llmc/matmul.cuh"

cudaDeviceProp deviceProp;

struct DeviceBuffer {
    floatX* base;
    floatX* data;
    size_t count;
    explicit DeviceBuffer(size_t count, bool offset = false) : count(count) {
        cudaCheck(cudaMalloc(&base, (count + 64) * sizeof(floatX)));
        data = base + (offset ? 16 / sizeof(floatX) : 0);
    }
    ~DeviceBuffer() { cudaCheck(cudaFree(base)); }
    void put(const std::vector<floatX>& values) {
        cudaCheck(cudaMemcpy(data, values.data(), values.size() * sizeof(floatX), cudaMemcpyHostToDevice));
    }
    std::vector<floatX> get(size_t length) const {
        std::vector<floatX> values(length);
        cudaCheck(cudaMemcpy(values.data(), data, length * sizeof(floatX), cudaMemcpyDeviceToHost));
        return values;
    }
};

static void require(bool condition, const char* message) {
    if (!condition) { fprintf(stderr, "FAIL: %s\n", message); exit(EXIT_FAILURE); }
}
static void close_value(float got, double expected, double tolerance, const char* name, size_t i) {
    if (!std::isfinite(got) || fabs(got - expected) > tolerance * (1.0 + fabs(expected))) {
        fprintf(stderr, "FAIL %s[%zu]: got %.9g expected %.9g\n", name, i, got, expected);
        exit(EXIT_FAILURE);
    }
}
static double tolerance() {
    return PRECISION_MODE == PRECISION_FP32 ? 1e-4 :
           PRECISION_MODE == PRECISION_FP16 ? 3e-3 : 2e-2;
}
static std::vector<floatX> values(size_t count, unsigned seed) {
    std::vector<floatX> result(count);
    for (auto& v : result) {
        seed = seed * 1664525u + 1013904223u;
        v = (floatX)(((int)(seed >> 16) - 32768) / 131072.f);
    }
    return result;
}
static void unchanged(const DeviceBuffer& d, const std::vector<floatX>& before) {
    auto after = d.get(before.size());
    require(memcmp(after.data(), before.data(), before.size() * sizeof(floatX)) == 0,
            "GEMM search modified a read-only input");
}

static void run_case(int m, int n, int k, bool ta, bool tb, bool bias, bool accumulate,
                     int batches = 0, bool gelu = false, bool offset = false, bool frozen = false) {
    const size_t sa = (size_t)m*k, sb = (size_t)n*k, sd = (size_t)m*n;
    const int copies = std::max(batches, 1);
    DeviceBuffer da(sa*copies, offset), db(sb*copies, offset), dbias(m, offset);
    DeviceBuffer out(sd*copies + 16, offset), other_out(sd*copies + 16, offset), aux(sd*copies + 16);
    const auto before = gemm_tuning_stats;
    for (int pass = 0; pass < 2; ++pass) {
        gemm_autotune_freeze(frozen || pass == 1);
        auto a = values(sa*copies, 11 + pass), b = values(sb*copies, 23 + pass);
        auto bias_values = values(m, 37 + pass), initial = values(sd*copies + 16, 51 + pass);
        std::fill(initial.begin() + sd*copies, initial.end(), (floatX)17.f);
        auto aux_initial = initial;
        std::fill(aux_initial.begin(), aux_initial.end(), (floatX)17.f);
        da.put(a); db.put(b); dbias.put(bias_values); aux.put(aux_initial);
        // A second output allocation and new data must still work on a cache hit.
        DeviceBuffer& dest = pass ? other_out : out;
        dest.put(initial);
        matmul_cublaslt(dest.data, da.data, db.data, bias ? dbias.data : nullptr,
                       m, n, k, 0, ta, tb, batches, sa, sb, sd, accumulate,
                       gelu ? aux.data : nullptr, accumulate && !bias && !gelu);
        cudaCheck(cudaDeviceSynchronize());
        auto got = dest.get(initial.size()), pre = aux.get(aux_initial.size());
        for (int batch = 0; batch < copies; ++batch) {
            for (int col = 0; col < n; ++col) for (int row = 0; row < m; ++row) {
                const size_t i = batch*sd + row + (size_t)col*m;
                double expected = accumulate ? (float)initial[i] : 0;
                for (int p = 0; p < k; ++p) {
                    const size_t ai = batch*sa + (ta ? p + (size_t)row*k : row + (size_t)p*m);
                    const size_t bi = batch*sb + (tb ? col + (size_t)p*n : p + (size_t)col*k);
                    expected += (double)(float)a[ai] * (float)b[bi];
                }
                if (bias) expected += (float)bias_values[row];
                if (gelu) {
                    close_value((float)pre[i], expected, tolerance(), "GELU auxiliary", i);
                    expected = 0.5 * expected * (1.0 + tanh(0.7978845608028654 *
                               (expected + 0.044715 * expected*expected*expected)));
                }
                close_value((float)got[i], expected, tolerance(), "CPU GEMM reference", i);
            }
        }
        for (size_t i = sd*copies; i < got.size(); ++i) {
            close_value((float)got[i], 17, 0, "output canary", i);
            close_value((float)pre[i], 17, 0, "aux canary", i);
        }
        unchanged(da, a); unchanged(db, b); unchanged(dbias, bias_values);
        if (!gelu) unchanged(aux, aux_initial);
    }
    const bool eligible = LLMC_GEMM_AUTOTUNE && batches == 0 && !gelu;
    require(gemm_tuning_stats.searches - before.searches == (size_t)(eligible && !frozen), "search count");
    require(gemm_tuning_stats.hits - before.hits == (size_t)(eligible && !frozen), "cache hit across changed inputs/pointers");
    require(gemm_tuning_stats.frozen_misses - before.frozen_misses == (size_t)(eligible && frozen ? 2 : 0), "frozen fallback count");
    printf("PASS m=%d n=%d k=%d ta=%d tb=%d bias=%d beta=%d batches=%d gelu=%d offset=%d frozen=%d\n",
           m, n, k, ta, tb, bias, accumulate, batches, gelu, offset, frozen);
}

static void benchmark_projection() {
    const int m = 50304, n = 1024, k = 768;  // GPT-2 padded vocabulary, B=4, T=256
    DeviceBuffer a((size_t)m*k), b((size_t)n*k), d((size_t)m*n);
    auto ha = values(a.count, 123), hb = values(b.count, 456);
    a.put(ha); b.put(hb);
    gemm_autotune_reset();
    auto launch = [&]() { matmul_cublaslt(d.data, a.data, b.data, nullptr, m, n, k); };
    const auto cold_start = std::chrono::steady_clock::now();
    launch();
    cudaCheck(cudaDeviceSynchronize());
    const double cold_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - cold_start).count();
    // Independent double-precision reference at 32 spread-out output locations.
    for (int sample = 0; sample < 32; ++sample) {
        const int row = (sample * 1597) % m, col = (sample * 37) % n;
        double expected = 0;
        for (int p = 0; p < k; ++p) expected += (double)(float)ha[(size_t)row*k+p] * (float)hb[(size_t)col*k+p];
        floatX got;
        cudaCheck(cudaMemcpy(&got, d.data + row + (size_t)col*m, sizeof(got), cudaMemcpyDeviceToHost));
        close_value((float)got, expected, tolerance(), "vocabulary CPU sample", sample);
    }
    for (int i = 0; i < 10; ++i) launch();
    cudaCheck(cudaDeviceSynchronize());
    gemm_autotune_freeze();
    gemm_autotune_print_stats("warmup");
    cudaEvent_t start, end;
    cudaCheck(cudaEventCreate(&start)); cudaCheck(cudaEventCreate(&end));
    std::vector<float> ms;
    cudaCheck(cudaProfilerStart());
    for (int i = 0; i < 100; ++i) {
        cudaCheck(cudaEventRecord(start)); launch(); cudaCheck(cudaEventRecord(end));
        cudaCheck(cudaEventSynchronize(end));
        float elapsed;
        cudaCheck(cudaEventElapsedTime(&elapsed, start, end)); ms.push_back(elapsed);
    }
    cudaCheck(cudaProfilerStop());
    std::sort(ms.begin(), ms.end());
    gemm_autotune_print_stats("measured");
    require(gemm_tuning_stats.frozen_misses == 0, "benchmark used an unwarmed shape");
    printf("GEMM_BENCH GEMM_AUTOTUNE=%d m=%d n=%d k=%d cold_ms=%.6f "
           "median_ms=%.6f p10_ms=%.6f p90_ms=%.6f\n",
           LLMC_GEMM_AUTOTUNE, m, n, k, cold_ms, (ms[49]+ms[50])*0.5f, ms[9], ms[89]);
    cudaCheck(cudaEventDestroy(start)); cudaCheck(cudaEventDestroy(end));
}

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && !strcmp(argv[1], "--benchmark");
    if (argc != 1 && !benchmark) {
        fprintf(stderr, "Usage: %s [--benchmark]\n", argv[0]); return 1;
    }
    cudaCheck(cudaGetDeviceProperties(&deviceProp, 0));
    cublasCheck(cublasLtCreate(&cublaslt_handle));
    cudaCheck(cudaMalloc(&cublaslt_workspace, cublaslt_workspace_size));
    cublas_compute = CUBLAS_COMPUTE_32F; // no TF32 when comparing architectures
    printf("GPU=%s SM=%d.%d GEMM_AUTOTUNE=%d precision=%d workspace_bytes=%zu\n",
           deviceProp.name, deviceProp.major, deviceProp.minor, LLMC_GEMM_AUTOTUNE,
           (int)PRECISION_MODE, cublaslt_workspace_size);
    if (benchmark) {
        benchmark_projection();
    } else {
        // Keep choices across cases to expose collisions between operation configurations.
        gemm_autotune_reset();
        int cases = 0;
        for (bool ta : {false, true}) for (bool tb : {false, true}) {
            for (bool bias : {false, true}) for (bool accum : {false, true}) {
                run_case(32, 16, 64, ta, tb, bias, accum); ++cases;
            }
            run_case(32, 16, 64, ta, tb, false, true, 2); ++cases;
        }
        run_case(36, 20, 28, true, false, true, true, 0, false, true); ++cases;
        run_case(128, 16, 64, true, false, true, false, 0, true); ++cases;
        run_case(48, 16, 64, true, false, false, true, 0, false, false, true); ++cases;
        printf("All %d CPU-reference cases passed (two data sets/output buffers each).\n", cases);
    }
    gemm_autotune_reset();
    cudaCheck(cudaFree(cublaslt_workspace));
    cublasCheck(cublasLtDestroy(cublaslt_handle));
    return 0;
}
