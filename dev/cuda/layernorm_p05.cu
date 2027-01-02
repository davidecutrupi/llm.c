// Tests and times the actual production launchers (no checkpoints required).
// Build from the repository root: make layernorm_p05 PRECISION=FP32
#include <algorithm>
#include <cmath>
#include <vector>
#include "../../llmc/layernorm.cuh"

cudaDeviceProp deviceProp;

template<class T> T* device_alloc(size_t count) {
    T* p;
    cudaCheck(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

static void check_value(float got, double expected, double tolerance, const char* name, size_t i) {
    if (!std::isfinite(got) || fabs(got - expected) > tolerance * (1.0 + fabs(expected))) {
        fprintf(stderr, "%s[%zu]: got %.9g expected %.9g\n", name, i, got, expected);
        exit(EXIT_FAILURE);
    }
}

static void run_case(int N, int C, bool fused, bool timing) {
    const size_t count = (size_t)N * C;
    // One extra row is a canary for partial last blocks, including the former idx==N bug.
    std::vector<floatX> a(count + C), b(count + C), w(C), bias(C), out(count + C), res(count + C);
    for (size_t i = 0; i < a.size(); ++i) {
        const int row = i / C;
        a[i] = (floatX)(row % 3 == 0 ? 2.f : row % 3 == 1 ? sinf(i * 0.013f) : 10.f + 0.1f * sinf(i * 0.017f));
        b[i] = (floatX)(row % 3 == 0 ? -0.5f : 0.2f * cosf(i * 0.019f));
    }
    for (int c = 0; c < C; ++c) {
        w[c] = (floatX)(0.75f + 0.1f * sinf(c));
        bias[c] = (floatX)(0.1f * cosf(c));
    }
    floatX* da = device_alloc<floatX>(count + C);
    floatX* db = device_alloc<floatX>(count + C);
    floatX* dw = device_alloc<floatX>(C);
    floatX* dbias = device_alloc<floatX>(C);
    floatX* dout = device_alloc<floatX>(count + C);
    floatX* dres = device_alloc<floatX>(count + C);
    float* dm = device_alloc<float>(N + 1);
    float* ds = device_alloc<float>(N + 1);
    cudaCheck(cudaMemcpy(da, a.data(), a.size()*sizeof(floatX), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(db, b.data(), b.size()*sizeof(floatX), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dw, w.data(), C*sizeof(floatX), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dbias, bias.data(), C*sizeof(floatX), cudaMemcpyHostToDevice));
    std::fill(out.begin(), out.end(), (floatX)17.f);
    cudaCheck(cudaMemcpy(dout, out.data(), out.size()*sizeof(floatX), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(dres, out.data(), out.size()*sizeof(floatX), cudaMemcpyHostToDevice));
    std::vector<float> means(N + 1, 17.f), rstd(N + 1, 17.f);
    cudaCheck(cudaMemcpy(dm, means.data(), means.size()*sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(ds, rstd.data(), rstd.size()*sizeof(float), cudaMemcpyHostToDevice));
    auto launch = [&]() {
        if (fused) fused_residual_forward5(dres, dout, dm, ds, da, db, dw, dbias, N, C, 0);
        else layernorm_forward(dout, dm, ds, da, dw, dbias, N, 1, C, 0);
    };
    launch();
    cudaCheck(cudaDeviceSynchronize());
    cudaCheck(cudaMemcpy(out.data(), dout, out.size()*sizeof(floatX), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(res.data(), dres, res.size()*sizeof(floatX), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(means.data(), dm, means.size()*sizeof(float), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(rstd.data(), ds, rstd.size()*sizeof(float), cudaMemcpyDeviceToHost));
    const double tolerance = PRECISION_MODE == PRECISION_FP32 ? 3e-4 :
                             PRECISION_MODE == PRECISION_FP16 ? 3e-3 : 2e-2;
    std::vector<double> row(C);
    for (int n = 0; n < N; ++n) {
        double mean = 0, variance = 0;
        for (int c = 0; c < C; ++c) {
            const size_t i = (size_t)n * C + c;
            // The fused baseline rounds the residual to floatX BEFORE computing moments.
            row[c] = fused ? (float)(floatX)((float)a[i] + (float)b[i]) : (float)a[i];
            if (fused) check_value((float)res[i], row[c], 0, "residual", i);
            mean += row[c];
        }
        mean /= C;
        for (double v : row) variance += (v - mean) * (v - mean);
        const double s = 1.0 / sqrt(variance / C + 1e-5);
        check_value(means[n], mean, 3e-5, "mean", n);
        check_value(rstd[n], s, 3e-4, "rstd", n);
        for (int c = 0; c < C; ++c) {
            const double expected = (row[c] - mean) * s * (float)w[c] + (float)bias[c];
            check_value((float)out[(size_t)n*C+c], expected, tolerance, "output", (size_t)n*C+c);
        }
    }
    for (size_t i = count; i < out.size(); ++i) {
        check_value((float)out[i], 17, 0, "output canary", i);
        check_value((float)res[i], 17, 0, "residual canary", i);
    }
    check_value(means[N], 17, 0, "mean canary", N);
    check_value(rstd[N], 17, 0, "rstd canary", N);
    if (!fused) {
        // Optional statistics are a supported API contract.
        layernorm_forward(dout, nullptr, nullptr, da, dw, dbias, N, 1, C, 0);
        cudaCheck(cudaDeviceSynchronize());
    }
    if (timing) {
        for (int i = 0; i < 20; ++i) launch();
        cudaCheck(cudaDeviceSynchronize());
        cudaEvent_t start, end;
        cudaCheck(cudaEventCreate(&start));
        cudaCheck(cudaEventCreate(&end));
        std::vector<float> samples;
        cudaCheck(cudaProfilerStart());
        for (int repeat = 0; repeat < 5; ++repeat) {
            cudaCheck(cudaEventRecord(start));
            for (int i = 0; i < 100; ++i) launch();
            cudaCheck(cudaEventRecord(end));
            cudaCheck(cudaEventSynchronize(end));
            float ms;
            cudaCheck(cudaEventElapsedTime(&ms, start, end));
            samples.push_back(ms * 1000.f / 100);
        }
        cudaCheck(cudaProfilerStop());
        std::sort(samples.begin(), samples.end());
        printf("RESULT P05=%d fused=%d N=%d C=%d median_us=%.6f min_us=%.6f max_us=%.6f\n",
               LLMC_LAYERNORM_P05, fused, N, C, samples[2], samples.front(), samples.back());
        cudaCheck(cudaEventDestroy(start));
        cudaCheck(cudaEventDestroy(end));
    }
    for (auto p : {da, db, dw, dbias, dout, dres}) cudaCheck(cudaFree(p));
    cudaCheck(cudaFree(dm));
    cudaCheck(cudaFree(ds));
}

int main() {
    cudaCheck(cudaSetDevice(0));
    cudaCheck(cudaGetDeviceProperties(&deviceProp, 0));
    printf("GPU=%s SM=%d.%d P05=%d precision=%d\n", deviceProp.name,
           deviceProp.major, deviceProp.minor, LLMC_LAYERNORM_P05, (int)PRECISION_MODE);
    const int register_threads = layernorm_register_threads(deviceProp.major, deviceProp.minor);
    printf("REGISTER_LAYERNORM supported_arch=%d enabled=%d threads=%d channels=768,1024\n",
           register_threads != 0, LLMC_LAYERNORM_P05 && register_threads != 0,
           LLMC_LAYERNORM_P05 ? register_threads : 0);
    // 512 checks the unchanged generic path without requiring opt-in shared memory.
    for (int C : {512, 768, 1024}) {
        for (int N : {1, 7, 8, 9, 257}) {
            run_case(N, C, false, false);
            run_case(N, C, true, false);
        }
    }
    printf("All 30 CPU-reference/partial-block checks passed.\n");
    for (int C : {768, 1024}) {
        for (int N : {256, 4096}) {
            run_case(N, C, false, true);
            run_case(N, C, true, true);
        }
    }
    return 0;
}
