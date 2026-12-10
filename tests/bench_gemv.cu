// Decode GEMV timing at the Llama 3.2 1B shapes, for batch rows nb = 1..8.
// Each launch reads a different copy of W (enough copies to overflow L2), so
// every launch streams its weights from DRAM as a decode step does.
//   bench_gemv [nb ...]
#include "kernels/kernels.cuh"
#include "utils/cuda_utils.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    std::vector<int> nbs;
    for (int i = 1; i < argc; i++) nbs.push_back(atoi(argv[i]));
    if (nbs.empty()) nbs = {1, 2, 4, 8};

    struct Shape { const char* name; int N, K, epi; };   // epi: 0 plain+norm, 1 residual, 2 SwiGLU+norm
    const Shape shapes[] = { {"qkv", 3072, 2048, 0}, {"o", 2048, 2048, 1}, {"gate/up", 16384, 2048, 2},
                             {"down", 2048, 8192, 1}, {"lm_head", 128256, 2048, 0} };
    const size_t pool = 600ull << 20;                     // bytes of weight copies
    half *W, *x, *y, *nw;
    CUDA_CHECK(cudaMalloc(&W, pool));
    CUDA_CHECK(cudaMemset(W, 0x11, pool));
    CUDA_CHECK(cudaMalloc(&x, MAX_DECODE_BATCH * 8192 * sizeof(half)));
    CUDA_CHECK(cudaMemset(x, 0x22, MAX_DECODE_BATCH * 8192 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&nw, 8192 * sizeof(half)));
    CUDA_CHECK(cudaMemset(nw, 0x33, 8192 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&y, (size_t)MAX_DECODE_BATCH * 128256 * sizeof(half)));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    printf("%-8s", "nb");
    for (const Shape& s : shapes) printf(" %14s", s.name);
    printf("   (us per launch, GB/s of weights)\n");
    for (int nb : nbs) {
        printf("%-8d", nb);
        for (const Shape& s : shapes) {
            const size_t bytes = (size_t)s.N * s.K * sizeof(half);
            const int copies = (int)(pool / bytes);
            auto run = [&](int i) {
                const half* Wi = W + (size_t)(i % copies) * s.N * s.K;
                if (s.epi == 0) launch_gemv(y, x, Wi, s.N, s.K, nw, 1e-5f, nb);
                else if (s.epi == 1) launch_gemv_residual(y, x, Wi, s.N, s.K, nb);
                else launch_gemv_swiglu(y, x, Wi, s.N / 2, s.K, nw, 1e-5f, nb);
            };
            const int iters = copies >= 40 ? 200 : 20 * copies;
            for (int i = 0; i < iters; i++) run(i);
            CUDA_CHECK(cudaEventRecord(e0, cudaStreamPerThread));
            for (int i = 0; i < iters; i++) run(i);
            CUDA_CHECK(cudaEventRecord(e1, cudaStreamPerThread));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            const double us = ms * 1000.0 / iters;
            printf(" %7.1f %5.0f", us, bytes / (us * 1e3));
        }
        printf("\n");
    }
    return 0;
}
