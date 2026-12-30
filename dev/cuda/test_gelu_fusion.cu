// FP32 reference checks for the production two-layer MLP, including backward.
// make test_gelu_fusion PRECISION=FP32 GEMM_AUTOTUNE=0 (repeat with =1)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "../../llmc/matmul.cuh"
static_assert(PRECISION_MODE == PRECISION_FP32, "Build this test with PRECISION=FP32");
cudaDeviceProp deviceProp;

struct Buffer {
    float* data;
    size_t count;
    explicit Buffer(size_t count) : count(count) {
        cudaCheck(cudaMalloc(&data, (count + 16) * sizeof(float)));
        std::vector<float> initial(count + 16, 17.f);
        cudaCheck(cudaMemcpy(data, initial.data(), initial.size()*sizeof(float), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaCheck(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<float>& values) {
        assert(values.size() == count);
        cudaCheck(cudaMemcpy(data, values.data(), count*sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<float> get() const {
        std::vector<float> result(count + 16);
        cudaCheck(cudaMemcpy(result.data(), data, result.size()*sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i=count; i<result.size(); ++i) {
            if (result[i] != 17.f) { fprintf(stderr, "FAIL output canary\n"); exit(EXIT_FAILURE); }
        }
        result.resize(count);
        return result;
    }
};

static std::vector<float> values(size_t count, unsigned seed) {
    std::vector<float> result(count);
    for (float& x : result) {
        seed = seed * 1664525u + 1013904223u;
        x = ((int)(seed >> 16) - 32768) / 262144.f;
    }
    return result;
}
static double gelu(double x) {
    return 0.5*x*(1.0 + tanh(0.7978845608028654*(x+0.044715*x*x*x)));
}
static double dgelu(double x) {
    const double t = tanh(0.7978845608028654*(x+0.044715*x*x*x));
    return 0.5*(1+t) + 0.5*x*(1-t*t)*0.7978845608028654*(1+3*0.044715*x*x);
}
static void check(const Buffer& buffer, const std::vector<double>& expected, const char* name) {
    auto got = buffer.get();
    assert(got.size() == expected.size());
    double maximum = 0;
    for (size_t i=0; i<got.size(); ++i) {
        const double error = fabs(got[i]-expected[i]);
        maximum = std::max(maximum, error);
        if (!std::isfinite(got[i]) || error > 1e-4*(1+fabs(expected[i]))) {
            fprintf(stderr, "FAIL %s[%zu]: got %.9g expected %.9g\n", name, i, got[i], expected[i]);
            exit(EXIT_FAILURE);
        }
    }
    printf("  %s max_abs_diff=%.6g\n", name, maximum);
}
static void unchanged(const Buffer& buffer, const std::vector<float>& expected) {
    auto got = buffer.get();
    if (memcmp(got.data(), expected.data(), expected.size()*sizeof(float))) {
        fprintf(stderr, "FAIL read-only input was changed\n"); exit(EXIT_FAILURE);
    }
}
static std::vector<double> accumulated(const std::vector<float>& initial,
                                       const std::vector<double>& gradient, int passes) {
    std::vector<double> result(gradient.size());
    for (size_t i=0; i<result.size(); ++i) result[i] = initial[i] + passes*gradient[i];
    return result;
}

static void run_case(int N, int C, int H, int O, int fusion, bool recompute, cudaStream_t stream) {
    gemm_autotune_reset();
    auto x = values(N*C, 11), w1 = values(H*C, 21), b1 = values(H, 31);
    auto w2 = values(O*H, 41), b2 = values(O, 51), dy = values(N*O, 61);
    for (int h=0; h<H; ++h) b1[h] += ((h%13)-6)*0.75f; // negatives, zero region, saturation
    auto iw1 = values(H*C, 71), ib1 = values(H, 81), iw2 = values(O*H, 91), ib2 = values(O, 101);
    Buffer X(x.size()), W1(w1.size()), B1(b1.size()), W2(w2.size()), B2(b2.size()), DY(dy.size());
    Buffer Z(N*H), A(N*H), Y(N*O), DX(N*C), DH(N*H);
    Buffer DW1(iw1.size()), DB1(ib1.size()), DW2(iw2.size()), DB2(ib2.size());
    const int block = deviceProp.maxThreadsPerMultiProcessor == 1536 ? 768 : 1024;
    const int max_rows = std::max(1, deviceProp.maxThreadsPerMultiProcessor*deviceProp.multiProcessorCount/block);
    Buffer bias_scratch((size_t)max_rows*std::max(H,O));
    X.put(x); W1.put(w1); B1.put(b1); W2.put(w2); B2.put(b2); DY.put(dy);
    DW1.put(iw1); DB1.put(ib1); DW2.put(iw2); DB2.put(ib2);

    std::vector<double> z(N*H), a(N*H), y(N*O), dh(N*H), dx(N*C);
    std::vector<double> dw1(H*C), db1(H), dw2(O*H), db2(O);
    for (int n=0; n<N; ++n) {
        for (int h=0; h<H; ++h) {
            double sum=b1[h];
            for (int c=0; c<C; ++c) sum += (double)x[n*C+c]*w1[h*C+c];
            z[n*H+h]=sum; a[n*H+h]=gelu(sum);
        }
        for (int o=0; o<O; ++o) {
            double sum=b2[o];
            for (int h=0; h<H; ++h) {
                sum += a[n*H+h]*w2[o*H+h];
                dw2[o*H+h] += (double)dy[n*O+o]*a[n*H+h];
            }
            y[n*O+o]=sum; db2[o] += dy[n*O+o];
        }
        for (int h=0; h<H; ++h) {
            double sum=0;
            for (int o=0; o<O; ++o) sum += (double)dy[n*O+o]*w2[o*H+h];
            dh[n*H+h]=sum*dgelu(z[n*H+h]); db1[h] += dh[n*H+h];
            for (int c=0; c<C; ++c) {
                dx[n*C+c] += dh[n*H+h]*w1[h*C+c];
                dw1[h*C+c] += dh[n*H+h]*x[n*C+c];
            }
        }
    }
    for (int pass=1; pass<=2; ++pass) {
        matmul_forward_cublaslt(A.data, X.data, W1.data, B1.data, N, 1, C, H, stream, Z.data, fusion);
        matmul_forward_cublaslt(Y.data, A.data, W2.data, B2.data, N, 1, H, O, stream);
        if (recompute) {
            // In the model this activation buffer is reused by later layers.
            // Destroy its old contents to verify reconstruction from AUX alone.
            cudaCheck(cudaMemsetAsync(A.data, 0, N*H*sizeof(float), stream));
            gelu_forward(A.data, Z.data, N*H, stream);
        }
        matmul_backward(DH.data, DW2.data, DB2.data, DY.data, A.data, W2.data,
                        bias_scratch.data, N, 1, H, O, stream, Z.data, fusion);
        matmul_backward(DX.data, DW1.data, DB1.data, DH.data, X.data, W1.data,
                        bias_scratch.data, N, 1, C, H, stream);
        cudaCheck(cudaStreamSynchronize(stream));
        check(Z,z,"pre_gelu"); check(A,a,"activation"); check(Y,y,"mlp_output");
        check(DH,dh,"hidden_gradient"); check(DX,dx,"input_gradient");
        check(DW1,accumulated(iw1,dw1,pass),"weight1_gradient");
        check(DB1,accumulated(ib1,db1,pass),"bias1_gradient");
        check(DW2,accumulated(iw2,dw2,pass),"weight2_gradient");
        check(DB2,accumulated(ib2,db2,pass),"bias2_gradient");
        // The second backward must accumulate once, including on an autotune cache hit.
        gemm_autotune_freeze();
    }
    unchanged(X,x); unchanged(W1,w1); unchanged(B1,b1); unchanged(W2,w2); unchanged(B2,b2); unchanged(DY,dy);
    bias_scratch.get(); // check the end canary of the temporary bias reduction buffer
    if (gemm_tuning_stats.frozen_misses) { fprintf(stderr,"FAIL unwarmed GEMM\n"); exit(EXIT_FAILURE); }
    printf("PASS N=%d C=%d H=%d O=%d GELU_FUSION=%d RECOMPUTE_GELU=%d\n",N,C,H,O,fusion,recompute);
}
int main(int argc, char** argv) {
    const bool include_backward = argc == 2 && !strcmp(argv[1], "--include-backward-fusion");
    if (argc != 1 && !include_backward) {
        fprintf(stderr, "Usage: %s [--include-backward-fusion]\n", argv[0]);
        return EXIT_FAILURE;
    }
    cudaCheck(cudaGetDeviceProperties(&deviceProp,0));
    cublasCheck(cublasLtCreate(&cublaslt_handle));
    cudaCheck(cudaMalloc(&cublaslt_workspace,cublaslt_workspace_size));
    cublas_compute=CUBLAS_COMPUTE_32F;
    cudaStream_t stream;
    cudaCheck(cudaStreamCreate(&stream));
    printf("GPU=%s GEMM_AUTOTUNE=%d precision=FP32 workspace_bytes=%zu\n",
           deviceProp.name, LLMC_GEMM_AUTOTUNE, cublaslt_workspace_size);
    for (int fusion=0; fusion<=(include_backward ? 2 : 1); ++fusion) for (bool recompute : {false,true}) {
        run_case(16,64,256,64,fusion,recompute,stream);
        run_case(32,128,512,128,fusion,recompute,stream);
    }
    printf("All %d FP32 MLP forward/backward cases passed (two accumulations each).\n",
           include_backward ? 12 : 8);
    gemm_autotune_reset();
    cudaCheck(cudaStreamDestroy(stream));
    cudaCheck(cudaFree(cublaslt_workspace));
    cublasCheck(cublasLtDestroy(cublaslt_handle));
    return 0;
}
