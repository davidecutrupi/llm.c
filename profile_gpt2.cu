/* make profile_gpt2cu NO_MULTI_GPU=1 USE_CUDNN=0 PRECISION=FP32
   ./profile_gpt2cu --mode forward --batch 4 --seq 256 --warmup 10 --steps 100
   Use ncu --profile-from-start off or nsys --capture-range=cudaProfilerApi
   to exclude model initialization and warm-up. Input tokens are synthetic.
*/
#include <algorithm>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cmath>
#include <vector>
#define TESTING
#include "train_gpt2.cu"

static int positive_arg(const char* text, bool allow_zero = false) {
    char* end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end || value < (allow_zero ? 0 : 1) || value > INT_MAX) {
        fprintf(stderr, "Invalid integer: %s\n", text);
        exit(EXIT_FAILURE);
    }
    return (int)value;
}

int main(int argc, char *argv[]) {
    int B = 4, T = 256, warmup = 10, steps = 100;
    int gelu_fusion = 0, recompute = 1;
    const char* mode = "train";
    const char* checkpoint = PRECISION_MODE == PRECISION_FP32 ? "gpt2_124M.bin" : "gpt2_124M_bf16.bin";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--help")) {
            printf("Usage: %s [--mode forward|train] [--batch B] [--seq T] "
                   "[--warmup N] [--steps N] [--checkpoint PATH] "
                   "[--gelu-fusion 0|1|2] [--recompute 0|1|2]\n"
                   "GELU: 0=separate, 1=fused forward, 2=fused forward/backward.\n"
                   "Recompute: 0=keep activations, 1=recompute GELU, 2=also LayerNorm.\n", argv[0]);
            return 0;
        }
        if (i + 1 == argc) { fprintf(stderr, "Missing value for %s\n", argv[i]); return 1; }
        const char* key = argv[i++];
        if (!strcmp(key, "--mode")) mode = argv[i];
        else if (!strcmp(key, "--checkpoint")) checkpoint = argv[i];
        else if (!strcmp(key, "--batch")) B = positive_arg(argv[i]);
        else if (!strcmp(key, "--seq")) T = positive_arg(argv[i]);
        else if (!strcmp(key, "--warmup")) warmup = positive_arg(argv[i], true);
        else if (!strcmp(key, "--steps")) steps = positive_arg(argv[i]);
        else if (!strcmp(key, "--gelu-fusion")) gelu_fusion = positive_arg(argv[i], true);
        else if (!strcmp(key, "--recompute")) recompute = positive_arg(argv[i], true);
        else { fprintf(stderr, "Unknown option: %s\n", key); return 1; }
    }
    const bool training = !strcmp(mode, "train");
    if ((!training && strcmp(mode, "forward")) || (size_t)B * T > INT_MAX ||
        warmup > INT_MAX - steps || gelu_fusion > 2 || recompute > 2) {
        fprintf(stderr, "Invalid mode, dimensions, iteration count or GELU/recompute policy\n"); return 1;
    }
    if (PRECISION_MODE == PRECISION_FP16) {
        fprintf(stderr, "Repository checkpoint loading does not support FP16; use FP32 on T4.\n");
        return 1;
    }
    if (LLMC_GEMM_AUTOTUNE && warmup == 0) {
        fprintf(stderr, "GEMM_AUTOTUNE requires --warmup >= 1 to exclude search from measurements.\n");
        return 1;
    }
    char nccl_init_method[256] = "mpi", server_ip[256] = "", fs_path[256] = "";
    multi_gpu_config = multi_gpu_config_init(-1, -1, -1, server_ip, fs_path, nccl_init_method);
    if (multi_gpu_config.num_processes != 1) {
        fprintf(stderr, "This profiling harness requires one process/GPU.\n"); return 1;
    }
    common_start(false, true);  // Full FP32 also on A100: don't change math across variants.
    GPT2 model;
    gpt2_init_common(&model);
    gpt2_build_from_checkpoint(&model, checkpoint);
    model.gelu_fusion = gelu_fusion;
    model.recompute = recompute;
    if (T > model.config.max_seq_len || T % 4 != 0) {
        fprintf(stderr, "Use T divisible by 4 and <= model max_seq_len\n"); return 1;
    }
    set_zero_configs(&multi_gpu_config, 0, model.num_parameters);
    gpt2_allocate_state(&model, B, T);
    std::vector<int> x((size_t)B * T), y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = i % model.config.vocab_size;
        y[i] = (i + 1) % model.config.vocab_size;
    }
    printf("P05=%d mode=%s B=%d T=%d layers=%d C=%d warmup=%d steps=%d precision=%d "
           "GEMM_AUTOTUNE=%d workspace_cap_bytes=%zu GELU_FUSION=%d RECOMPUTE=%d\n",
           LLMC_LAYERNORM_P05, mode, B, T, model.config.num_layers, model.config.channels,
           warmup, steps, (int)PRECISION_MODE, LLMC_GEMM_AUTOTUNE, cublaslt_workspace_size,
           gelu_fusion, recompute);
    cudaEvent_t start, end;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&end));
    std::vector<double> gpu_ms, wall_ms;
    gpu_ms.reserve(steps);
    wall_ms.reserve(steps);
    for (int i = 0; i < warmup + steps; ++i) {
        if (i == warmup) {
            gemm_autotune_freeze();
            gemm_autotune_print_stats("warmup");
            cudaCheck(cudaProfilerStart());
        }
        const auto begin = std::chrono::steady_clock::now();
        cudaCheck(cudaEventRecord(start, main_stream));
        gpt2_forward(&model, x.data(), B, T);
        if (training) {
            gpt2_backward_and_reduce(&model, x.data(), y.data(), 1, 0);
            const float norm = gpt2_calculate_grad_norm(&model, &multi_gpu_config);
            if (!std::isfinite(norm) || !std::isfinite(model.mean_loss)) {
                fprintf(stderr, "Non-finite training loss or gradient norm\n"); return 1;
            }
            gpt2_update(&model, 1e-4f, 0.9f, 0.999f, 1e-8f, 0.f,
                        norm > 1.f ? 1.f / norm : 1.f, i + 1, &multi_gpu_config);
        }
        cudaCheck(cudaEventRecord(end, main_stream));
        cudaCheck(cudaEventSynchronize(end));
        const auto finish = std::chrono::steady_clock::now();
        float elapsed;
        cudaCheck(cudaEventElapsedTime(&elapsed, start, end));
        if (i >= warmup) {
            gpu_ms.push_back(elapsed);
            wall_ms.push_back(std::chrono::duration<double, std::milli>(finish - begin).count());
        }
    }
    cudaCheck(cudaProfilerStop());
    gemm_autotune_print_stats("measured");
    if (gemm_tuning_stats.frozen_misses != 0) {
        fprintf(stderr, "Unwarmed GEMM shapes used the baseline; rerun with more warm-up steps.\n");
        return 1;
    }
    double total_wall = 0;
    for (double t : wall_ms) total_wall += t;
    std::sort(gpu_ms.begin(), gpu_ms.end());
    std::sort(wall_ms.begin(), wall_ms.end());
    const auto median = [](const std::vector<double>& values) {
        return (values[(values.size()-1)/2] + values[values.size()/2]) * 0.5;
    };
    printf("RESULT mode=%s P05=%d event_median_ms=%.6f wall_median_ms=%.6f "
           "wall_p10_ms=%.6f wall_p90_ms=%.6f tokens_per_second=%.2f GEMM_AUTOTUNE=%d "
           "GELU_FUSION=%d RECOMPUTE=%d\n",
           mode, LLMC_LAYERNORM_P05, median(gpu_ms), median(wall_ms),
           wall_ms[(steps-1)/10], wall_ms[(steps-1)*9/10],
           (double)B * T * steps * 1000.0 / total_wall, LLMC_GEMM_AUTOTUNE,
           gelu_fusion, recompute);
    cudaCheck(cudaEventDestroy(start));
    cudaCheck(cudaEventDestroy(end));
    gpt2_free(&model);
    common_free(model);
    return 0;
}
