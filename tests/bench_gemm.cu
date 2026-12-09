// Prefill GEMM timing at the Llama 3.2 1B projection shapes, stream-K off vs on.
// Rounds alternate inside one process, so both see the same clocks.
//   bench_gemm [M ...]
#include "kernels/kernels.cuh"
#include "utils/cuda_utils.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    std::vector<int> Ms;
    for (int i = 1; i < argc; i++) Ms.push_back(atoi(argv[i]));
    if (Ms.empty()) Ms = {134, 514, 1027, 1500, 2002};

    struct Shape { const char* name; int N, K, epi; };   // epi: 0 plain, 1 residual, 2 SwiGLU
    const Shape shapes[] = { {"qkv", 3072, 2048, 0}, {"o", 2048, 2048, 1},
                             {"gate/up", 16384, 2048, 2}, {"down", 2048, 8192, 1} };
    const int max_m = *std::max_element(Ms.begin(), Ms.end());

    half *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, (size_t)max_m * 8192 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&B, (size_t)16384 * 2048 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&C, (size_t)max_m * 16384 * sizeof(half)));
    CUDA_CHECK(cudaMemset(A, 0x22, (size_t)max_m * 8192 * sizeof(half)));
    CUDA_CHECK(cudaMemset(B, 0x11, (size_t)16384 * 2048 * sizeof(half)));
    CUDA_CHECK(cudaMemset(C, 0, (size_t)max_m * 16384 * sizeof(half)));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    const int rounds = 7, iters = 20;
    printf("%6s %-8s %10s %10s %7s\n", "M", "proj", "off (us)", "on (us)", "on/off");
    for (int M : Ms) {
        double sum_off = 0, sum_on = 0;
        for (const Shape& s : shapes) {
            auto run = [&] {
                if (s.epi == 0) launch_gemm_mma(C, A, B, M, s.N, s.K);
                else if (s.epi == 1) launch_gemm_mma_residual(C, A, B, M, s.N, s.K);
                else launch_gemm_mma_swiglu(C, A, B, M, s.N / 2, s.K);
            };
            float best[2] = {1e30f, 1e30f};
            for (int r = 0; r < rounds; r++)
                for (int on = 0; on < 2; on++) {
                    set_gemm_mma_stream_k(on);
                    run();
                    CUDA_CHECK(cudaEventRecord(e0));
                    for (int i = 0; i < iters; i++) run();
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                    best[on] = std::min(best[on], ms * 1000 / iters);
                }
            printf("%6d %-8s %10.1f %10.1f %7.3f\n", M, s.name, best[0], best[1], best[1] / best[0]);
            int layers_per_shape = 16;
            sum_off += best[0] * layers_per_shape;
            sum_on += best[1] * layers_per_shape;
        }
        printf("%6d %-8s %10.2f %10.2f %7.3f   (ms, 16 layers)\n", M, "all", sum_off / 1000, sum_on / 1000, sum_on / sum_off);
    }
    set_gemm_mma_stream_k(true);
    cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
}
