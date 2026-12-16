// Can a persistent kernel stream a decode step's weights faster than one launch per GEMV?
// 16 layers of the four Llama 3.2 1B decode GEMVs (QKV with RMSNorm, o with the residual,
// gate/up with RMSNorm and SwiGLU, down with the residual), attention left out, each layer
// with its own weights (1.95 GB, so every read comes from DRAM):
//   graph:      the engine's GEMV kernels, 64 launches captured in one CUDA graph
//   persistent: one cooperative kernel, a grid barrier between GEMVs. Each block streams its
//               share of the weights through a cp.async ring in shared memory, and the ring
//               runs ahead across the barrier: the next GEMV's weights don't depend on the
//               activations, so they are already loading while the block waits.
// Partial sums go to FP32 with atomicAdd (order not fixed), fine for timing; the engine
// would need a fixed-order reduction.
//   bench_persist [steps=20]
#include "kernels/kernels.cuh"
#include "kernels/mma_ptx.cuh"
#include "utils/cuda_utils.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

using fa::cp_async16;
using fa::cp_async_commit;
using fa::cp_async_wait;

constexpr int L = 16, H = 2048, QKV = 3072, I = 8192, GU = 2 * I;
constexpr int PT = 256;                 // threads per block
constexpr int UC = 64;                  // a unit: UR rows × 64 columns of W
constexpr float EPS = 1e-5f;

struct Phase { const half* W; int N, K, type; };   // type 0 qkv, 1 o, 2 gate/up, 3 down
struct Args {
    Phase ph[4 * L];
    int nph;
    float* acc[3];                      // [GU] FP32 outputs, rotating per phase
    float* x[2];                        // [H] residual stream, double-buffered
    const half* nw;                     // [H] RMSNorm weight
    unsigned* bar;                      // grid barrier: arrival count, generation
    unsigned long long* prof;           // [G][3] ns: barrier, input, units
};

__global__ void fill_kernel(half* p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned h = (unsigned)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
        p[i] = __float2half(((h & 0xffff) / 65535.0f - 0.5f) * 0.04f);
    }
}

__global__ void read_kernel(const half* p, size_t n, float* sink) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 8; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = q[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) sink[0] = 1.0f;
}

// All 64 weight buffers in one launch, no barriers: each block reads its share of each in turn
struct Bufs { const half* p[4 * L]; size_t n[4 * L]; };
__global__ void read_all_kernel(Bufs b, float* sink) {
    unsigned acc = 0;
    for (int j = 0; j < 4 * L; j++) {
        const uint4* q = reinterpret_cast<const uint4*>(b.p[j]);
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < b.n[j] / 8; i += (size_t)gridDim.x * blockDim.x) {
            const uint4 v = q[i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0x12345678u) sink[0] = 1.0f;
}

__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
    for (int w = 0; w < PT / 32; w++) s += red[w];
    return s;
}

// All blocks are resident (cooperative launch). The last block to arrive resets the count
// and bumps the generation the others spin on.
__device__ void grid_barrier(unsigned* bar, unsigned gen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&bar[0], 1) == gridDim.x - 1) {
            bar[0] = 0;
            __threadfence();
            atomicExch(&bar[1], gen);
        } else {
            while (*(volatile unsigned*)&bar[1] < gen) {}
        }
        __threadfence();
    }
    __syncthreads();
}

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template <int UR, int DEPTH>
__global__ void __launch_bounds__(PT, 1) persistent_kernel(Args a) {
    extern __shared__ __align__(16) unsigned char smem[];
    half* ring = reinterpret_cast<half*>(smem);                 // [DEPTH][UR][UC]
    half* xs = ring + DEPTH * UR * UC;                          // [I] this GEMV's input
    __shared__ float red[PT / 32];
    __shared__ float part[PT / 32][UC];

    const int tid = threadIdx.x, G = gridDim.x, b = blockIdx.x;
    auto range = [&](int p, int& u0, int& u1) {
        const int U = a.ph[p].N / UC * (a.ph[p].K / UR);
        u0 = (int)((long long)U * b / G), u1 = (int)((long long)U * (b + 1) / G);
    };

    // Producer: the next unit to load, possibly of a later phase
    int pp = 0, pu, pend, produced = 0;
    range(0, pu, pend);
    auto issue = [&]() {
        while (pp < a.nph && pu == pend) { if (++pp < a.nph) range(pp, pu, pend); }
        if (pp < a.nph) {
            const Phase& ph = a.ph[pp];
            const int R = ph.K / UR, tile = pu / R, rb = pu % R;
            half* dst = ring + (produced % DEPTH) * UR * UC;
            for (int c = tid; c < UR * UC / 8; c += PT) {
                const int r = c / (UC / 8), col = c % (UC / 8) * 8;
                cp_async16(dst + r * UC + col, ph.W + (size_t)(rb * UR + r) * ph.N + tile * UC + col, true);
            }
            pu++;
        }
        cp_async_commit();
        produced++;
    };
    for (int i = 0; i < DEPTH; i++) issue();

    int consumed = 0, xi = 0;
    for (int p = 0; p < a.nph; p++) {
        const Phase& ph = a.ph[p];
        const unsigned long long t0 = now_ns();
        if (p > 0) grid_barrier(a.bar, p);
        const unsigned long long t1 = now_ns();
        float* prev = a.acc[(p + 2) % 3];
        if (b == 0) for (int i = tid; i < GU; i += PT) a.acc[(p + 1) % 3][i] = 0.0f;

        // This GEMV's input, in every block
        if (ph.type == 0 || ph.type == 2) {
            const bool add = !(ph.type == 0 && p == 0);
            float ss = 0;
            for (int i = tid; i < H; i += PT) {
                const float v = a.x[xi][i] + (add ? prev[i] : 0.0f);
                if (b == 0) a.x[xi ^ 1][i] = v;
                ss += v * v;
            }
            const float inv = rsqrtf(block_sum(ss, red) / H + EPS);
            for (int i = tid; i < H; i += PT)
                xs[i] = __float2half((a.x[xi][i] + (add ? prev[i] : 0.0f)) * inv * __half2float(a.nw[i]));
            xi ^= 1;
        } else if (ph.type == 1) {
            for (int i = tid; i < H; i += PT) xs[i] = __float2half(prev[i]);
        } else {
            for (int i = tid; i < I; i += PT) {
                const float g = prev[i], u = prev[I + i];
                xs[i] = __float2half(g / (1.0f + __expf(-g)) * u);
            }
        }
        __syncthreads();
        const unsigned long long t2 = now_ns();

        int u0, u1;
        range(p, u0, u1);
        const int R = ph.K / UR, rg = tid / 8, cgp = tid % 8;   // rows rg, rg + 32 of a unit
        float s[8] = {};
        int cur = u0 < u1 ? u0 / R : -1;
        auto flush = [&]() {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j] += __shfl_xor_sync(0xffffffffu, s[j], 8);
                s[j] += __shfl_xor_sync(0xffffffffu, s[j], 16);
            }
            if ((tid & 31) < 8)
                #pragma unroll
                for (int j = 0; j < 8; j++) part[tid >> 5][cgp * 8 + j] = s[j];
            __syncthreads();
            if (tid < UC) {
                float t = 0;
                for (int w = 0; w < PT / 32; w++) t += part[w][tid];
                atomicAdd(a.acc[p % 3] + cur * UC + tid, t);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; j++) s[j] = 0;
        };
        for (int u = u0; u < u1; u++) {
            if (u / R != cur) { flush(); cur = u / R; }
            cp_async_wait<DEPTH - 1>();
            __syncthreads();
            const half* w = ring + (consumed % DEPTH) * UR * UC;
            const int k0 = (u % R) * UR;
            #pragma unroll
            for (int rr = 0; rr < UR; rr += PT / 8) {
                const uint4 q = *reinterpret_cast<const uint4*>(w + (rg + rr) * UC + cgp * 8);
                const half2* h2 = reinterpret_cast<const half2*>(&q);
                const float xv = __half2float(xs[k0 + rg + rr]);
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 f = __half22float2(h2[j]);
                    s[2 * j] += f.x * xv, s[2 * j + 1] += f.y * xv;
                }
            }
            consumed++;
            __syncthreads();
            issue();
        }
        if (cur >= 0) flush();
        if (tid == 0 && a.prof) {
            a.prof[b * 3] += t1 - t0, a.prof[b * 3 + 1] += t2 - t1, a.prof[b * 3 + 2] += now_ns() - t2;
        }
    }
    cp_async_wait<0>();
}

int main(int argc, char** argv) {
    const int steps = argc > 1 ? atoi(argv[1]) : 20;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    struct LayerW { half *qkv, *o, *gu, *d; };
    std::vector<LayerW> lw(L);
    size_t bytes = 0;
    auto alloc_w = [&](half** p, size_t n, unsigned seed) {
        CUDA_CHECK(cudaMalloc(p, n * sizeof(half)));
        fill_kernel<<<1024, 256>>>(*p, n, seed);
        bytes += n * sizeof(half);
    };
    for (int l = 0; l < L; l++) {
        alloc_w(&lw[l].qkv, (size_t)H * QKV, 4 * l + 1);
        alloc_w(&lw[l].o, (size_t)H * H, 4 * l + 2);
        alloc_w(&lw[l].gu, (size_t)H * GU, 4 * l + 3);
        alloc_w(&lw[l].d, (size_t)I * H, 4 * l + 4);
    }
    half *nw, *xh, *qkv, *h, *yh;
    CUDA_CHECK(cudaMalloc(&nw, H * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&xh, H * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&qkv, QKV * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&h, I * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&yh, QKV * sizeof(half)));
    fill_kernel<<<8, 256>>>(nw, H, 99);
    fill_kernel<<<8, 256>>>(xh, H, 98);

    Args a{};
    for (int l = 0; l < L; l++) {
        a.ph[4 * l + 0] = {lw[l].qkv, QKV, H, 0};
        a.ph[4 * l + 1] = {lw[l].o, H, H, 1};
        a.ph[4 * l + 2] = {lw[l].gu, GU, H, 2};
        a.ph[4 * l + 3] = {lw[l].d, H, I, 3};
    }
    for (int i = 0; i < 3; i++) CUDA_CHECK(cudaMalloc(&a.acc[i], GU * sizeof(float)));
    for (int i = 0; i < 2; i++) CUDA_CHECK(cudaMalloc(&a.x[i], H * sizeof(float)));
    a.nw = nw;
    CUDA_CHECK(cudaMalloc(&a.bar, 2 * sizeof(unsigned)));
    std::vector<half> hx(H);
    CUDA_CHECK(cudaMemcpy(hx.data(), xh, H * sizeof(half), cudaMemcpyDeviceToHost));
    std::vector<float> fx(H);
    for (int i = 0; i < H; i++) fx[i] = __half2float(hx[i]);

    auto prep = [&] {
        for (int i = 0; i < 3; i++) CUDA_CHECK(cudaMemsetAsync(a.acc[i], 0, GU * sizeof(float), cudaStreamPerThread));
        CUDA_CHECK(cudaMemsetAsync(a.bar, 0, 2 * sizeof(unsigned), cudaStreamPerThread));
        CUDA_CHECK(cudaMemcpyAsync(a.x[0], fx.data(), H * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    };
    struct Config { const char* name; void* fn; int ur, depth; };
    const Config configs[] = {
        {"64x64 x4", (void*)persistent_kernel<64, 4>, 64, 4},
        {"64x64 x6", (void*)persistent_kernel<64, 6>, 64, 6},
        {"64x64 x10", (void*)persistent_kernel<64, 10>, 64, 10},
        {"32x64 x8", (void*)persistent_kernel<32, 8>, 32, 8},
    };
    auto launch = [&](const Config& c, int nph, int& G) {
        const size_t smem = (size_t)(c.depth * c.ur * UC + I) * sizeof(half);
        CUDA_CHECK(cudaFuncSetAttribute(c.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, c.fn, PT, smem));
        G = per_sm * prop.multiProcessorCount;
        a.nph = nph;
        void* params[] = { &a };
        CUDA_CHECK(cudaLaunchCooperativeKernel(c.fn, G, PT, params, smem, cudaStreamPerThread));
    };

    // Check: the first GEMV against launch_gemv, every config
    launch_gemv(yh, xh, lw[0].qkv, QKV, H, nw, EPS);
    std::vector<half> ref(QKV);
    CUDA_CHECK(cudaMemcpy(ref.data(), yh, QKV * sizeof(half), cudaMemcpyDeviceToHost));
    for (const Config& c : configs) {
        int G;
        prep();
        launch(c, 1, G);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(QKV);
        CUDA_CHECK(cudaMemcpy(got.data(), a.acc[0], QKV * sizeof(float), cudaMemcpyDeviceToHost));
        float err = 0, mag = 0;
        for (int i = 0; i < QKV; i++) err = fmaxf(err, fabsf(got[i] - __half2float(ref[i]))), mag = fmaxf(mag, fabsf(got[i]));
        printf("%-10s %d blocks, %zu KB shared each; qkv max abs err %.2e (max |y| %.2e)\n", c.name, G,
               (c.depth * c.ur * UC + I) * sizeof(half) / 1024, err, mag);
        if (!(err <= 1e-2f * mag)) { fprintf(stderr, "persistent GEMV disagrees with launch_gemv\n"); return 1; }
    }

    // The engine's kernels, captured once
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < L; l++) {
        launch_gemv(qkv, xh, lw[l].qkv, QKV, H, nw, EPS);
        launch_gemv_residual(xh, qkv, lw[l].o, H, H);
        launch_gemv_swiglu(h, xh, lw[l].gu, I, H, nw, EPS);
        launch_gemv_residual(xh, h, lw[l].d, H, I);
    }
    CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

    // Plain sequential read of the same bytes: the ceiling
    float* sink;
    CUDA_CHECK(cudaMalloc(&sink, 1024 * sizeof(float)));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto time_it = [&](auto&& before, auto&& fn) {
        for (int i = 0; i < 3; i++) before(), fn();
        float best = 1e9f, sum = 0;
        for (int i = 0; i < steps; i++) {
            before();
            CUDA_CHECK(cudaEventRecord(e0, cudaStreamPerThread));
            fn();
            CUDA_CHECK(cudaEventRecord(e1, cudaStreamPerThread));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            best = fminf(best, ms), sum += ms;
        }
        return std::pair<float, float>(best, sum / steps);
    };
    auto none = [] {};
    Bufs bufs;
    for (int l = 0; l < L; l++) {
        bufs.p[4 * l] = lw[l].qkv, bufs.n[4 * l] = (size_t)H * QKV;
        bufs.p[4 * l + 1] = lw[l].o, bufs.n[4 * l + 1] = (size_t)H * H;
        bufs.p[4 * l + 2] = lw[l].gu, bufs.n[4 * l + 2] = (size_t)H * GU;
        bufs.p[4 * l + 3] = lw[l].d, bufs.n[4 * l + 3] = (size_t)I * H;
    }
    printf("%zu MB of weights per step, %d GEMVs\n", bytes >> 20, 4 * L);
    for (int rep = 0; rep < 3; rep++) {
        auto r = time_it(none, [&] {
            for (int l = 0; l < L; l++) {
                read_kernel<<<4 * prop.multiProcessorCount, 512>>>(lw[l].qkv, (size_t)H * QKV, sink);
                read_kernel<<<4 * prop.multiProcessorCount, 512>>>(lw[l].o, (size_t)H * H, sink);
                read_kernel<<<4 * prop.multiProcessorCount, 512>>>(lw[l].gu, (size_t)H * GU, sink);
                read_kernel<<<4 * prop.multiProcessorCount, 512>>>(lw[l].d, (size_t)I * H, sink);
            }
        });
        auto r1 = time_it(none, [&] { read_all_kernel<<<4 * prop.multiProcessorCount, 512>>>(bufs, sink); });
        auto g = time_it(none, [&] { CUDA_CHECK(cudaGraphLaunch(exec, cudaStreamPerThread)); });
        printf("plain read  %.3f ms (best %.3f), %.0f GB/s\n", r.second, r.first, bytes / (r.second * 1e6));
        printf("one read    %.3f ms (best %.3f), %.0f GB/s\n", r1.second, r1.first, bytes / (r1.second * 1e6));
        printf("graph       %.3f ms (best %.3f), %.0f GB/s\n", g.second, g.first, bytes / (g.second * 1e6));
        for (const Config& c : configs) {
            int G;
            auto p = time_it(prep, [&] { launch(c, 4 * L, G); });
            printf("%-11s %.3f ms (best %.3f), %.0f GB/s\n", c.name, p.second, p.first, bytes / (p.second * 1e6));
        }
    }
    // Where a block's time goes, per GEMV, averaged over blocks
    CUDA_CHECK(cudaMalloc(&a.prof, 4096 * 3 * sizeof(unsigned long long)));
    for (const Config& c : configs) {
        int G;
        CUDA_CHECK(cudaMemset(a.prof, 0, 4096 * 3 * sizeof(unsigned long long)));
        prep();
        launch(c, 4 * L, G);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<unsigned long long> pr(G * 3);
        CUDA_CHECK(cudaMemcpy(pr.data(), a.prof, pr.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        double s[3] = {};
        for (int i = 0; i < G; i++) for (int j = 0; j < 3; j++) s[j] += pr[i * 3 + j];
        printf("%-11s per GEMV: barrier wait %.2f us, input %.2f us, weights %.2f us\n", c.name,
               s[0] / G / (4 * L) / 1e3, s[1] / G / (4 * L) / 1e3, s[2] / G / (4 * L) / 1e3);
    }
    return 0;
}
