#include "kernels/kernels.cuh"
#include "utils/cuda_utils.cuh"
#include "kernels/rope_freq.cuh"

// ============================================================
//  GEMM: C[M,N] = A[M,K] × B[K,N]
//
//  All matrices are row-major, FP16 storage.
//  Accumulation in FP32 for numerical stability.
//
//  Three variants showing the optimization journey:
//    4a. Naive:  1 thread → 1 output element
//    4b. Tiled:  shared memory blocking
//    4c. wmma:   Tensor Core via nvcuda::wmma
// ============================================================

// ============================================================
//  4a: Naive GEMM
//
//  Each thread computes one element of C:
//    C[row][col] = Σ_k A[row][k] * B[k][col]
//
//  Grid:  (cdiv(N, 32), cdiv(M, 32))
//  Block: (32, 32)
//
//  Performance: ~2% of peak — memory-bound due to no reuse.
//  Every thread reads an entire row of A and column of B
//  from global memory for each output element.
// ============================================================

__global__ void gemm_naive_kernel(
    half*       C,
    const half* A,
    const half* B,
    int M, int N, int K
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        float a = __half2float(A[row * K + k]);
        float b = __half2float(B[k * N + col]);
        acc += a * b;
    }

    C[row * N + col] = __float2half(acc);
}

void launch_gemm_naive(half* C, const half* A, const half* B,
                        int M, int N, int K) {
    dim3 block(32, 32);
    dim3 grid(cdiv(N, 32), cdiv(M, 32));
    gemm_naive_kernel<<<grid, block>>>(C, A, B, M, N, K);
}

// ============================================================
//  4b: Tiled shared memory GEMM
//
//  Load TILE×TILE sub-blocks of A and B into shared memory
//  to exploit data reuse. Each element of A and B is loaded
//  once per tile instead of once per output element.
//
//  Data reuse: TILE = 32 → 32× fewer global loads vs naive.
//  Still FP16 load → FP32 accumulate → FP16 store.
//
//  Grid:  (cdiv(N, TILE), cdiv(M, TILE))
//  Block: (TILE, TILE) = (32, 32)
// ============================================================

constexpr int TILE = 32;

__global__ void gemm_tiled_kernel(
    half*       C,
    const half* A,
    const half* B,
    int M, int N, int K
) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;

    // Loop over tiles along the K dimension
    for (int t = 0; t < cdiv(K, TILE); t++) {
        // Collaborative load: each thread loads one element of A and B
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        if (row < M && a_col < K) {
            sA[threadIdx.y][threadIdx.x] = __half2float(A[row * K + a_col]);
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (b_row < K && col < N) {
            sB[threadIdx.y][threadIdx.x] = __half2float(B[b_row * N + col]);
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Multiply the tile
        for (int k = 0; k < TILE; k++) {
            acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = __float2half(acc);
    }
}

void launch_gemm_tiled(half* C, const half* A, const half* B,
                        int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid(cdiv(N, TILE), cdiv(M, TILE));
    gemm_tiled_kernel<<<grid, block>>>(C, A, B, M, N, K);
}

// ============================================================
//  4c: wmma Tensor Core GEMM
//
//  Uses nvcuda::wmma API for 16×16×16 matrix multiply-accumulate.
//  A warp (32 threads) cooperates on one 16×16 output tile.
//
//  Each warp:
//    - Loads 16×16 fragment of A (row_major, FP16)
//    - Loads 16×16 fragment of B (row_major, FP16)
//    - MMA accumulates into 16×16 fragment of C (FP32)
//    - Stores result as FP16
//
//  Block layout: (WMMA_BLOCK_N/16, WMMA_BLOCK_M/16) warps per block
//  where each warp handles one 16×16 output tile.
//
//  Grid: covers the full M×N output.
// ============================================================

#include <mma.h>
#include <cstdint>
#include <algorithm>
using namespace nvcuda;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// Block-level tiling: how many wmma tiles per block
constexpr int WMMA_BLOCK_M = 64;  // 4 wmma tiles in M
constexpr int WMMA_BLOCK_N = 64;  // 4 wmma tiles in N
// Warps per block: (64/16) × (64/16) = 4×4 = 16 warps = 512 threads

__global__ void gemm_wmma_kernel(
    half*       C,
    const half* A,
    const half* B,
    int M, int N, int K
) {
    // Which wmma tile this warp is responsible for
    int warp_id = (threadIdx.y * blockDim.x + threadIdx.x) / 32;
    int warps_per_row = WMMA_BLOCK_N / WMMA_N;  // 4
    int warp_row = warp_id / warps_per_row;      // 0..3
    int warp_col = warp_id % warps_per_row;      // 0..3

    int lane = threadIdx.x % 32;

    // Global output tile position
    int tile_row = blockIdx.y * WMMA_BLOCK_M + warp_row * WMMA_M;
    int tile_col = blockIdx.x * WMMA_BLOCK_N + warp_col * WMMA_N;

    // Warp-uniform exit; the kernel has no block-level barriers
    if (tile_row >= M || tile_col >= N) return;

    // Edge tiles (M=1 in decode, ragged prefill lengths, K/N not a multiple
    // of 16, unaligned base pointers) go through per-warp shared memory,
    // zero-padded on load and masked on store. Full tiles read/write global
    // directly.
    constexpr int TILE_ELEMS = WMMA_M * WMMA_K;
    constexpr int WARPS = (WMMA_BLOCK_M / WMMA_M) * (WMMA_BLOCK_N / WMMA_N);
    __shared__ half  sA[WARPS][TILE_ELEMS];
    __shared__ half  sB[WARPS][TILE_ELEMS];
    __shared__ float sC[WARPS][WMMA_M * WMMA_N];

    bool rows_full = tile_row + WMMA_M <= M;
    bool cols_full = tile_col + WMMA_N <= N;
    bool a_direct = rows_full && K % 16 == 0 && (uintptr_t)A % 32 == 0;
    bool b_direct = cols_full && K % 16 == 0 && N % 16 == 0 && (uintptr_t)B % 32 == 0;
    bool c_direct = rows_full && cols_full && N % 16 == 0 && (uintptr_t)C % 32 == 0;

    // Declare wmma fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    // Loop over K in steps of WMMA_K=16
    for (int k = 0; k < K; k += WMMA_K) {
        // A fragment: A[tile_row : tile_row+16, k : k+16], leading dim K
        if (a_direct) {
            wmma::load_matrix_sync(a_frag, A + tile_row * K + k, K);
        } else {
            for (int i = lane; i < TILE_ELEMS; i += 32) {
                int r = tile_row + i / WMMA_K, c = k + i % WMMA_K;
                sA[warp_id][i] = (r < M && c < K) ? A[r * K + c] : __float2half(0.0f);
            }
            __syncwarp();
            wmma::load_matrix_sync(a_frag, sA[warp_id], WMMA_K);
        }

        // B fragment: B[k : k+16, tile_col : tile_col+16], leading dim N
        if (b_direct) {
            wmma::load_matrix_sync(b_frag, B + k * N + tile_col, N);
        } else {
            for (int i = lane; i < TILE_ELEMS; i += 32) {
                int r = k + i / WMMA_N, c = tile_col + i % WMMA_N;
                sB[warp_id][i] = (r < K && c < N) ? B[r * N + c] : __float2half(0.0f);
            }
            __syncwarp();
            wmma::load_matrix_sync(b_frag, sB[warp_id], WMMA_N);
        }

        // Matrix multiply-accumulate
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();  // staging buffers are rewritten next iteration
    }

    // Store result as FP16
    if (c_direct) {
        // Convert FP32 accumulator to FP16 output
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_half_frag;
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_half_frag.x[i] = __float2half(c_frag.x[i]);
        }
        wmma::store_matrix_sync(C + tile_row * N + tile_col, c_half_frag, N, wmma::mem_row_major);
    } else {
        wmma::store_matrix_sync(sC[warp_id], c_frag, WMMA_N, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < WMMA_M * WMMA_N; i += 32) {
            int r = tile_row + i / WMMA_N, c = tile_col + i % WMMA_N;
            if (r < M && c < N) C[r * N + c] = __float2half(sC[warp_id][i]);
        }
    }
}

void launch_gemm_wmma(half* C, const half* A, const half* B,
                       int M, int N, int K) {
    // Block: 16 warps (512 threads), arranged as a flat 1D block
    // Each warp handles one 16×16 tile
    dim3 block(512);
    dim3 grid(cdiv(N, WMMA_BLOCK_N), cdiv(M, WMMA_BLOCK_M));
    gemm_wmma_kernel<<<grid, block>>>(C, A, B, M, N, K);
}

// ============================================================
//  4d: Prefill GEMM — block-tiled mma.sync with a cp.async pipeline
//
//  The wmma kernel has every warp load its own 16×16 A and B fragments
//  straight from global memory, so the 16 warps of a block re-read the same
//  data through L1. ncu on a 2002-token prefill: L1/LSU ~90% busy, DRAM
//  2–37%, ~43% of stall cycles waiting on the MIO queue, 13–15 TFLOPS.
//
//  Here a block of 8 warps computes a 128×128 C tile:
//    - A [128×32] and B [32×128] k-tiles are copied to shared memory with
//      cp.async (16 B per instruction), 3 stages in flight.
//    - Each warp computes 64×32 (4×4 m16n8 tiles, 64 FP32 accumulators per
//      thread). A fragments come from ldmatrix, B fragments from
//      ldmatrix.trans (B is row-major [K, N]), so the MMA sees B column-major.
//    - Shared tiles are XOR-swizzled in 16 B chunks so the 8 rows one
//      ldmatrix phase reads land in 8 different bank groups.
//    - Epilogue: the 128×128 tile is rounded to FP16 into shared memory
//      (the pipeline buffers, now free), then written out in 16 B chunks.
//      MG_RESIDUAL adds it to C (C += A×B, rounded like residual_add);
//      MG_SWIGLU reads the tile as two interleaved gate/up group pairs
//      and writes silu(g)·u, 64 columns of out[M, N/2], with the math of
//      silu_mul_interleaved.
//  Needs K % 32 == 0, N % 128 == 0 and 16-byte aligned A/B/C; rows past M are
//  zero-filled on load and masked on store.
//  When the tiles leave the last wave partly empty, those tiles are split
//  along k over all slots (stream-K, see plan_stream_k).
// ============================================================

#include "kernels/mma_ptx.cuh"

namespace {

constexpr int MG_BM = 128, MG_BN = 128, MG_BK = 32, MG_STAGES = 3, MG_THREADS = 256;
constexpr int MG_A_HALVES = MG_BM * MG_BK;   // per stage
constexpr int MG_B_HALVES = MG_BK * MG_BN;
constexpr int MG_SMEM_BYTES = MG_STAGES * (MG_A_HALVES + MG_B_HALVES) * (int)sizeof(half);
constexpr int MG_CT_STRIDE = MG_BN + 8;   // staged C tile row, padded: a fragment store hits 32 banks
static_assert(MG_BM * MG_CT_STRIDE * (int)sizeof(half) <= MG_SMEM_BYTES, "C tile must fit the pipeline smem");
static_assert(MG_BN == 4 * GATE_UP_GROUP, "a tile holds two gate/up group pairs");

enum { MG_PLAIN, MG_RESIDUAL, MG_SWIGLU };

// A tile row = 32 halves = 4 chunks (64 B, two rows per 128 B line): chunk c of row r at c ^ ((r/2) % 4)
__device__ __forceinline__ int a_off(int r, int c) { return r * MG_BK + ((c ^ (r >> 1)) & 3) * 8; }
// B tile row = 128 halves = 16 chunks: the low 3 bits of the chunk index are XORed with r % 8
__device__ __forceinline__ int b_off(int r, int c) { return r * MG_BN + (((c ^ r) & 7) | (c & 8)) * 8; }

// Accumulates k-tiles [kb, ke) of the C tile at (bm, bn) into acc
__device__ __forceinline__ void mg_mainloop(float (&acc)[4][4][4], half* sA, half* sB,
                                            const half* __restrict__ A, const half* __restrict__ B,
                                            int M, int N, int K, int bm, int bn, int kb, int ke) {
    using namespace fa;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;         // 2 × 4 warps, 64 × 32 each

    auto load = [&](int stage, int kt) {
        half* a = sA + stage * MG_A_HALVES;
        half* b = sB + stage * MG_B_HALVES;
        const int k0 = kt * MG_BK;
#pragma unroll
        for (int j = 0; j < 2; j++) {                // A: 128 rows × 4 chunks
            int i = tid + j * MG_THREADS, r = i >> 2, c = i & 3;
            bool in = bm + r < M;
            cp_async16(a + a_off(r, c), A + (size_t)(in ? bm + r : 0) * K + k0 + c * 8, in);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {                // B: 32 rows × 16 chunks
            int i = tid + j * MG_THREADS, r = i >> 4, c = i & 15;
            cp_async16(b + b_off(r, c), B + (size_t)(k0 + r) * N + bn + c * 8, true);
        }
    };

    __syncthreads();                      // the previous segment's warps are out of shared memory
#pragma unroll
    for (int s = 0; s < MG_STAGES - 1; s++) {
        if (kb + s < ke) load(s, kb + s);
        cp_async_commit();
    }

    for (int kt = kb; kt < ke; kt++) {
        const int st = (kt - kb) % MG_STAGES;
        cp_async_wait<MG_STAGES - 2>();   // k-tile kt has landed
        __syncthreads();                  // ...for every thread, and stage kt-1 is free
        int nt = kt + MG_STAGES - 1;
        if (nt < ke) load((nt - kb) % MG_STAGES, nt);
        cp_async_commit();

        const half* a = sA + st * MG_A_HALVES;
        const half* b = sB + st * MG_B_HALVES;
#pragma unroll
        for (int kk = 0; kk < MG_BK; kk += 16) {
            uint32_t af[4][4], bf[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
                ldsm_x4(af[mi], a + a_off(wm * 64 + mi * 16 + (lane & 15), (kk >> 3) + (lane >> 4)));
#pragma unroll
            for (int nj = 0; nj < 2; nj++) {
                uint32_t r[4];
                ldsm_x4_t(r, b + b_off(kk + (lane & 7) + ((lane >> 3) & 1) * 8,
                                       ((wn * 32 + nj * 16) >> 3) + (lane >> 4)));
                bf[2 * nj][0] = r[0]; bf[2 * nj][1] = r[1];
                bf[2 * nj + 1][0] = r[2]; bf[2 * nj + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++)
                    mma16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
    }
    cp_async_wait<0>();
}

template <int EPI>
__device__ __forceinline__ void mg_epilogue(const float (&acc)[4][4][4], half* smem, half* __restrict__ C,
                                            int M, int N, int bm, int bn) {
    using namespace fa;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;

    // Stage the tile as FP16. m16n8 accumulator: c0,c1 at (lane/4, 2·(lane%4) + {0,1}),
    // c2,c3 eight rows down
    __syncthreads();                      // every warp is done reading the pipeline buffers
    half* ct = smem;                      // [BM][CT_STRIDE]
#pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        int r = wm * 64 + mi * 16 + (lane >> 2);
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int c = wn * 32 + ni * 8 + (lane & 3) * 2;
            *reinterpret_cast<uint32_t*>(ct + r * MG_CT_STRIDE + c)       = pack_half2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<uint32_t*>(ct + (r + 8) * MG_CT_STRIDE + c) = pack_half2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    if constexpr (EPI == MG_SWIGLU) {
        // Tile columns g[0:32] u[0:32] g[32:64] u[32:64] → 64 outputs per row, 8 chunks
        constexpr int G = GATE_UP_GROUP;
        const int I = N / 2;
#pragma unroll
        for (int j = 0; j < MG_BM * 8 / MG_THREADS; j++) {
            int i = tid + j * MG_THREADS, r = i >> 3, oc = i & 7;
            if (bm + r >= M) continue;
            int gc = (oc >> 2) * 2 * G + (oc & 3) * 8;          // gate chunk; up is G further
            uint4 gv = *reinterpret_cast<const uint4*>(ct + r * MG_CT_STRIDE + gc);
            uint4 uv = *reinterpret_cast<const uint4*>(ct + r * MG_CT_STRIDE + gc + G);
            const half* gh = reinterpret_cast<const half*>(&gv);
            const half* uh = reinterpret_cast<const half*>(&uv);
            uint4 ov;
            half* oh = reinterpret_cast<half*>(&ov);
#pragma unroll
            for (int e = 0; e < 8; e++) {
                float g = __half2float(gh[e]), u = __half2float(uh[e]);
                float sigmoid_g = 1.0f / (1.0f + expf(-g));
                float silu_g = g * sigmoid_g;
                oh[e] = __float2half(silu_g * u);
            }
            *reinterpret_cast<uint4*>(C + (size_t)(bm + r) * I + bn / 2 + oc * 8) = ov;
        }
    } else {
#pragma unroll
        for (int j = 0; j < MG_BM * 16 / MG_THREADS; j++) {
            int i = tid + j * MG_THREADS, r = i >> 4, c = i & 15;
            if (bm + r >= M) continue;
            uint4 v = *reinterpret_cast<const uint4*>(ct + r * MG_CT_STRIDE + c * 8);
            uint4* dst = reinterpret_cast<uint4*>(C + (size_t)(bm + r) * N + bn + c * 8);
            if constexpr (EPI == MG_RESIDUAL) {
                uint4 old = *dst;
                const half* oh = reinterpret_cast<const half*>(&old);
                half* vh = reinterpret_cast<half*>(&v);
#pragma unroll
                for (int e = 0; e < 8; e++) vh[e] = __float2half(__half2float(oh[e]) + __half2float(vh[e]));
            }
            *dst = v;
        }
    }
}

// Stream-K schedule. Tiles [0, dp_tiles) get a block each. The remaining sk_tiles·ktiles
// k-iterations are cut into sk_blocks contiguous, equal ranges; block g owns
// [g·total/sk_blocks, (g+1)·total/sk_blocks). A range is contiguous, so only the first and
// the last tile a block touches can be partial: each block has two FP32 partial slots.
struct StreamK {
    int dp_tiles, sk_tiles, sk_blocks;
    float* partials;   // [sk_blocks][2][64 per thread][MG_THREADS]
    int* arrived;      // [sk_tiles], zero between launches
};

__device__ __forceinline__ long long sk_begin(int g, long long total, int blocks) {
    return (long long)g * total / blocks;
}

// Block whose range holds k-iteration i
__device__ __forceinline__ int sk_owner(long long i, long long total, int blocks) {
    int g = (int)(i * blocks / total);
    while (g + 1 < blocks && sk_begin(g + 1, total, blocks) <= i) g++;
    while (sk_begin(g, total, blocks) > i) g--;
    return g;
}

template <int EPI>
__global__ void __launch_bounds__(MG_THREADS, 2)
gemm_mma_kernel(half* __restrict__ C, const half* __restrict__ A, const half* __restrict__ B,
                int M, int N, int K, StreamK sk) {
    extern __shared__ __align__(128) half mg_smem[];
    __shared__ int s_g0, s_g1;
    half* sA = mg_smem;                              // [STAGES][BM*BK]
    half* sB = mg_smem + MG_STAGES * MG_A_HALVES;    // [STAGES][BK*BN]

    const int tid = threadIdx.x;
    const int mtiles = cdiv(M, MG_BM), ktiles = K / MG_BK;
    float acc[4][4][4] = {};

    // A data-parallel block runs one segment covering its whole tile, so the
    // mainloop and the epilogue are emitted once
    const bool dp = (int)blockIdx.x < sk.dp_tiles;
    const int g = blockIdx.x - sk.dp_tiles;
    const long long total = (long long)sk.sk_tiles * ktiles;
    long long it = dp ? 0 : sk_begin(g, total, sk.sk_blocks);
    const long long end = dp ? ktiles : sk_begin(g + 1, total, sk.sk_blocks);
    const int first = (int)(it / ktiles);
    float* flat = &acc[0][0][0];

    while (it < end) {
        const int t = (int)(it / ktiles), kb = (int)(it - (long long)t * ktiles);
        const int ke = (int)min((long long)ktiles, end - (long long)t * ktiles);
        it = (long long)t * ktiles + ke;
        const int tile = dp ? (int)blockIdx.x : sk.dp_tiles + t;
        const int bm = (tile % mtiles) * MG_BM, bn = (tile / mtiles) * MG_BN;

#pragma unroll
        for (int e = 0; e < 64; e++) flat[e] = 0.0f;
        mg_mainloop(acc, sA, sB, A, B, M, N, K, bm, bn, kb, ke);
        if (kb != 0 || ke != ktiles) {
            // Partial tile: park it, and the last block to arrive sums every part in block order
            float* mine = sk.partials + (size_t)(2 * g + (t != first)) * 64 * MG_THREADS;
#pragma unroll
            for (int e = 0; e < 64; e++) mine[e * MG_THREADS + tid] = flat[e];
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                int g0 = sk_owner((long long)t * ktiles, total, sk.sk_blocks);
                int g1 = sk_owner((long long)(t + 1) * ktiles - 1, total, sk.sk_blocks);
                bool last = atomicAdd(&sk.arrived[t], 1) == g1 - g0;
                if (last) sk.arrived[t] = 0;
                s_g0 = g0;
                s_g1 = last ? g1 : -1;
            }
            __syncthreads();
            const int g0 = s_g0, g1 = s_g1;
            if (g1 < 0) continue;
            __threadfence();

#pragma unroll
            for (int e = 0; e < 64; e++) flat[e] = 0.0f;
            for (int gg = g0; gg <= g1; gg++) {
                bool second = t != (int)(sk_begin(gg, total, sk.sk_blocks) / ktiles);
                const float* part = sk.partials + (size_t)(2 * gg + second) * 64 * MG_THREADS;
#pragma unroll
                for (int e = 0; e < 64; e++) flat[e] += __ldcg(part + e * MG_THREADS + tid);
            }
        }
        mg_epilogue<EPI>(acc, mg_smem, C, M, N, bm, bn);
    }
}

}  // namespace

bool gemm_mma_supported(const half* C, const half* A, const half* B, int M, int N, int K) {
    return M > 0 && K > 0 && K % MG_BK == 0 && N % MG_BN == 0 &&
           (uintptr_t)A % 16 == 0 && (uintptr_t)B % 16 == 0 && (uintptr_t)C % 16 == 0;
}

// What a split tile costs on top of its k-iterations (partial store, the
// reducer's loads, a pipeline refill), in k-iterations
constexpr int MG_SK_FIXUP_ITERS = 4;
constexpr int MG_SK_MIN_ITERS = 8;

static int mg_slots = 0;
static float* mg_partials = nullptr;
static int* mg_arrived = nullptr;
static bool mg_stream_k = true;

void set_gemm_mma_stream_k(bool on) { mg_stream_k = on; }

// Hybrid schedule: full waves stay one block per tile, the tiles of the last,
// partial wave are spread over the slots in segments of at least
// MG_SK_MIN_ITERS k-iterations. Stream-K only when the model says it saves at
// least 5%: below that the split costs more than it gains in practice.
static StreamK plan_stream_k(int M, int N, int K) {
    const int tiles = cdiv(M, MG_BM) * (N / MG_BN), kt = K / MG_BK;
    StreamK sk{tiles, 0, 0, mg_partials, mg_arrived};
    const int full = tiles / mg_slots, rem = tiles % mg_slots;
    if (rem == 0 || !mg_stream_k) return sk;
    const int sk_tiles = rem;
    const int blocks = (int)std::min<long long>(mg_slots, std::max(1LL, (long long)sk_tiles * kt / MG_SK_MIN_ITERS));
    long long dp_cost = (long long)(full + 1) * kt;
    long long sk_cost = (long long)full * kt +
                        ((long long)sk_tiles * kt + blocks - 1) / blocks + MG_SK_FIXUP_ITERS;
    if (sk_cost * 20 > dp_cost * 19) return sk;
    sk.dp_tiles = tiles - sk_tiles;
    sk.sk_tiles = sk_tiles;
    sk.sk_blocks = blocks;
    return sk;
}

template <int EPI>
static void launch_gemm_mma_impl(half* C, const half* A, const half* B, int M, int N, int K) {
    static bool configured = false;
    if (!configured) {   // ask for the full shared-memory carveout so two 48 KB blocks fit per SM
        CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_kernel<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, MG_SMEM_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_kernel<EPI>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        configured = true;
        if (!mg_slots) {
            int dev, sms, per_sm;
            CUDA_CHECK(cudaGetDevice(&dev));
            CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gemm_mma_kernel<EPI>, MG_THREADS, MG_SMEM_BYTES));
            mg_slots = sms * per_sm;
            CUDA_CHECK(cudaMalloc(&mg_partials, (size_t)mg_slots * 2 * 64 * MG_THREADS * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&mg_arrived, (size_t)2 * mg_slots * sizeof(int)));
            CUDA_CHECK(cudaMemset(mg_arrived, 0, (size_t)2 * mg_slots * sizeof(int)));
        }
    }
    StreamK sk = plan_stream_k(M, N, K);
    gemm_mma_kernel<EPI><<<sk.dp_tiles + sk.sk_blocks, MG_THREADS, MG_SMEM_BYTES>>>(C, A, B, M, N, K, sk);
}

void launch_gemm_mma(half* C, const half* A, const half* B, int M, int N, int K) {
    launch_gemm_mma_impl<MG_PLAIN>(C, A, B, M, N, K);
}

void launch_gemm_mma_residual(half* C, const half* A, const half* B, int M, int N, int K) {
    launch_gemm_mma_impl<MG_RESIDUAL>(C, A, B, M, N, K);
}

void launch_gemm_mma_swiglu(half* out, const half* A, const half* B_gate_up, int M, int I, int K) {
    launch_gemm_mma_impl<MG_SWIGLU>(out, A, B_gate_up, M, 2 * I, K);
}

// ============================================================
//  4e: Decode GEMV — y[N] = x[K] × W[K,N]   (the M=1 case)
//
//  At M=1 every weight element is used exactly once, so the only
//  thing that matters is streaming W at DRAM bandwidth. The wmma
//  kernel pads the single row to a 16-row tile and stages it
//  through shared memory; this kernel does neither.
//
//  Block: 256 threads = 8 warps, owns 64 consecutive columns.
//    lane → (row group rg = lane/8, column group cg = lane%8)
//    each thread loads one uint4 = 8 halves of W[k, n0+cg*8 ..],
//    so 8 lanes read one full 128-byte line of a row and a warp
//    covers 4 rows; the block covers 32 rows per step.
//  Split-K: narrow outputs (k/v proj: N=512 → 8 column blocks)
//    can't fill the GPU, so gridDim.y splits K into chunks. Each
//    block writes its 64 partial sums to a workspace; the last
//    block to finish a column range (atomic counter) adds the
//    partials in split order and writes FP16. One launch, and the
//    summation order is fixed, so results are deterministic.
//  Requires N % 8 == 0 and 16-byte aligned W (cudaMalloc is).
//
//  Batched decode: NB = 1..8 rows of x (one token of each sequence).
//    Each thread loads a weight uint4 once and accumulates it into
//    all NB rows, so W is streamed once per step for the batch. The
//    block's slice of x is staged in shared memory as xs[k][row], one
//    16-byte load per k at NB = 8. The 32 row-group partials are then
//    summed up to 4 rows per pass, 256 threads each adding one
//    (row, column) over rg = 0..31. Every row sums in the same order
//    as an NB = 1 launch, so a sequence's output does not depend on
//    the batch it runs in.
//
//  Fusions for the decode step, each dropping one kernel:
//    NORM: x is the raw hidden state; every block first computes the
//      RMSNorm of each row (x sits in L2), with the same summation
//      order as rmsnorm_kernel, so the normalized vector is
//      bit-identical to the unfused one.
//    GEMV_RESIDUAL: y += x × W, rounded like residual_add_kernel.
//    GEMV_QKV_ROPE: a 64-column block is one Q, K or V head, so it
//      holds both halves of every rotate_half pair. It rotates Q and
//      K heads like rope_kernel and writes Q to q and K/V to the
//      cache rows at the position, replacing the QKV split and RoPE.
// ============================================================

constexpr int GEMV_COLS    = 64;                 // columns per block
constexpr int GEMV_THREADS = 256;
constexpr int GEMV_ROWS    = GEMV_THREADS / 8;   // rows per block step (32)
constexpr int GEMV_MAX_PARTIAL_BLOCKS = 1024;    // cap on split * col_blocks when split > 1
constexpr int GEMV_NORM_MAX_K = 2048;            // NORM is only used and tested at K = hidden_size

enum { GEMV_PLAIN, GEMV_SWIGLU, GEMV_RESIDUAL, GEMV_QKV_ROPE };

__device__ float    g_gemv_ws[MAX_DECODE_BATCH * GEMV_MAX_PARTIAL_BLOCKS * GEMV_COLS];
__device__ unsigned g_gemv_count[GEMV_MAX_PARTIAL_BLOCKS];

static_assert(GEMV_COLS == 2 * GATE_UP_GROUP, "a GEMV block must hold one gate group and its up group");

// Rows are finished RP = min(NB, 4) at a time: thread t holds the sum of row
// p·RP + t/64, column t%64 of the block, for pass p. gemv_store writes one pass;
// the whole block must reach it. GEMV_SWIGLU: columns 0..31 are gate, 32..63 the
// matching up; write silu(g) * u for 32 outputs. g and u are rounded to FP16
// first and the math matches silu_mul_kernel, so the result is the same as
// two plain GEMVs followed by launch_silu_mul given the same sums.
// GEMV_RESIDUAL: the sum is rounded to FP16, then added to y like residual_add_kernel.
template <int EPI, int RP>
__device__ __forceinline__ void gemv_store(half* __restrict__ y, int n0, int N, float v, int row, bool valid,
                                           const QkvRopeArgs& qa) {
    const int r = threadIdx.x / GEMV_COLS, c = threadIdx.x % GEMV_COLS;
    (void)r;
    if constexpr (EPI == GEMV_QKV_ROPE) {
        // Values rounded to FP16 as the qkv buffer held them, then rotated as rope_kernel does
        __shared__ float fin[RP][GEMV_COLS];
        if (valid) fin[r][c] = __half2float(__float2half(v));
        __syncthreads();
        if (!valid) return;
        const int pos = qa.d_pos ? qa.d_pos[row] : qa.start_pos;
        const int prow = qa.kv_rows ? row
                         : qa.pages ? qa.pages[row * qa.page_stride + pos / KV_PAGE] * KV_PAGE + pos % KV_PAGE : pos;
        const size_t crow = (size_t)prow * qa.kv_dim;
        if (n0 >= qa.q_dim + qa.kv_dim) {
            qa.v_cache[crow + (n0 - qa.q_dim - qa.kv_dim) + c] = __float2half(fin[r][c]);
        } else if (c < GEMV_COLS / 2) {
            float freq = rope_freq(c, qa.head_dim, qa.theta, qa.scaling);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle);
            float sin_a = sinf(angle);
            float x0 = fin[r][c], x1 = fin[r][c + GEMV_COLS / 2];
            float out0 = x0 * cos_a - x1 * sin_a;
            float out1 = x0 * sin_a + x1 * cos_a;
            half* dst = n0 < qa.q_dim ? qa.q + (size_t)row * qa.q_dim + n0 : qa.k_cache + crow + (n0 - qa.q_dim);
            dst[c]                 = __float2half(out0);
            dst[c + GEMV_COLS / 2] = __float2half(out1);
        }
    } else if constexpr (EPI == GEMV_PLAIN) {
        if (valid && n0 + c < N) y[(size_t)row * N + n0 + c] = __float2half(v);
    } else if constexpr (EPI == GEMV_RESIDUAL) {
        half* yr = y + (size_t)row * N;
        if (valid && n0 + c < N)
            yr[n0 + c] = __float2half(__half2float(yr[n0 + c]) + __half2float(__float2half(v)));
    } else {
        __shared__ float fin[RP][GEMV_COLS];
        if (valid) fin[r][c] = __half2float(__float2half(v));
        __syncthreads();
        if (valid && c < GATE_UP_GROUP) {
            float g = fin[r][c], u = fin[r][GATE_UP_GROUP + c];
            float sigmoid_g = 1.0f / (1.0f + expf(-g));
            float silu_g = g * sigmoid_g;
            y[(size_t)row * (N / 2) + blockIdx.x * GATE_UP_GROUP + c] = __float2half(silu_g * u);
        }
    }
}

// NB rows: each weight uint4 is loaded once and used for all NB rows. The
// block's slice of x, rows k0..k1 of all NB vectors, is staged in shared memory
// as xs[k][b], so one 16-byte load gives every row's x at k. Row b accumulates
// in the same order as an NB = 1 launch, so its result is the same.
// minBlocks = 1 spelled out: without it nvcc caps NB = 8 at ~100 registers, which
// measured ~8% slower than the 118 it uses here (2 blocks per SM either way).
template <int EPI, bool NORM, int NB>
__global__ void __launch_bounds__(GEMV_THREADS, 1)
gemv_kernel(half* __restrict__ y, const half* __restrict__ x,
            const half* __restrict__ W, int N, int K, int chunk,
            const half* __restrict__ norm_w, float eps, QkvRopeArgs qa) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int rg   = warp * 4 + (lane >> 3);         // 0..31
    const int cg   = lane & 7;                       // 0..7
    const int n0   = blockIdx.x * GEMV_COLS;
    const int col  = n0 + cg * 8;
    const int k0   = blockIdx.y * chunk;
    const int k1   = min(K, k0 + chunk);
    const int len  = k1 - k0;

    // Dynamic shared memory: xs[len][NB] for the main loop, then red for the reduction
    extern __shared__ __align__(16) unsigned char gemv_smem[];
    half* xs = reinterpret_cast<half*>(gemv_smem);
    __shared__ float s_rms_inv[NB];
    if constexpr (NORM) {
        // Sum of squares of every row in one pass, each with the per-thread order
        // and reduction of rmsnorm_kernel with 256 threads (see block_reduce_sum)
        float ss[NB] = {};
        for (int i = tid; i < K; i += GEMV_THREADS) {
            #pragma unroll
            for (int b = 0; b < NB; b++) {
                float v = __half2float(x[(size_t)b * K + i]);
                ss[b] += v * v;
            }
        }
        __shared__ float s_warp[NB][GEMV_THREADS / 32];
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            ss[b] = warp_reduce_sum(ss[b]);
            if (lane == 0) s_warp[b][warp] = ss[b];
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int b = 0; b < NB; b++) {
                float v = warp_reduce_sum(lane < GEMV_THREADS / 32 ? s_warp[b][lane] : 0.0f);
                if (lane == 0) s_rms_inv[b] = rsqrtf(v / (float)K + eps);
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < NB * len; i += GEMV_THREADS) {
        const int b = i / len, kk = i - b * len;
        const half v = x[(size_t)b * K + k0 + kk];
        xs[kk * NB + b] = NORM ? __float2half(__half2float(v) * s_rms_inv[b] * __half2float(norm_w[k0 + kk])) : v;
    }
    __syncthreads();

    float acc[NB][8] = {};
    auto fma_row = [&](uint4 w, int k) {
        const half2* w2 = reinterpret_cast<const half2*>(&w);
        half xv[NB];
        const half* xp = xs + (k - k0) * NB;
        if constexpr (NB == 8)      *reinterpret_cast<uint4*>(xv) = *reinterpret_cast<const uint4*>(xp);
        else if constexpr (NB == 4) *reinterpret_cast<uint2*>(xv) = *reinterpret_cast<const uint2*>(xp);
        else if constexpr (NB == 2) *reinterpret_cast<unsigned*>(xv) = *reinterpret_cast<const unsigned*>(xp);
        else {
            #pragma unroll
            for (int b = 0; b < NB; b++) xv[b] = xp[b];
        }
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            float xk = __half2float(xv[b]);
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 f = __half22float2(w2[j]);
                acc[b][2 * j]     = fmaf(xk, f.x, acc[b][2 * j]);
                acc[b][2 * j + 1] = fmaf(xk, f.y, acc[b][2 * j + 1]);
            }
        }
    };
    if (col < N) {
        #pragma unroll 4
        for (int k = k0 + rg; k < k1; k += GEMV_ROWS)
            fma_row(__ldg(reinterpret_cast<const uint4*>(W + (size_t)k * N + col)), k);
    }

    // Reduce the 32 row groups, RP batch rows per pass: red[r][rg][col_in_block].
    // Thread t then adds row r = t/64, column t%64 over rg = 0..31 in order.
    constexpr int RP = NB < 4 ? NB : 4;
    constexpr int NP = (NB + RP - 1) / RP;
    auto red = reinterpret_cast<float (*)[GEMV_ROWS][GEMV_COLS]>(gemv_smem);   // [RP] after xs is done
    const int my_r = tid / GEMV_COLS, my_c = tid % GEMV_COLS;
    float sum[NP];
    #pragma unroll
    for (int p = 0; p < NP; p++) {
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < RP; r++)
            if (p * RP + r < NB) {
                #pragma unroll
                for (int j = 0; j < 8; j++) red[r][rg][cg * 8 + j] = acc[p * RP + r][j];
            }
        __syncthreads();
        float v = 0.0f;
        if (my_r < RP && p * RP + my_r < NB) {
            #pragma unroll 8
            for (int r = 0; r < GEMV_ROWS; r++) v += red[my_r][r][my_c];
        }
        sum[p] = v;
    }
    auto row_of = [&](int p) { return p * RP + my_r; };
    auto valid  = [&](int p) { return my_r < RP && p * RP + my_r < NB; };

    if (gridDim.y == 1) {
        #pragma unroll
        for (int p = 0; p < NP; p++) {
            if (p) __syncthreads();
            gemv_store<EPI, RP>(y, n0, N, sum[p], row_of(p), valid(p), qa);
        }
        return;
    }

    // Split-K: publish this block's partials, last block finishes
    const int n = n0 + my_c;
    const int cols_in_grid = gridDim.x * GEMV_COLS;
    const int rows_ws = gridDim.y * cols_in_grid;    // one batch row's partials
    #pragma unroll
    for (int p = 0; p < NP; p++)
        if (valid(p)) g_gemv_ws[row_of(p) * rows_ws + blockIdx.y * cols_in_grid + n] = sum[p];
    __threadfence();
    __syncthreads();

    __shared__ bool is_last;
    if (tid == 0) {
        unsigned done = atomicAdd(&g_gemv_count[blockIdx.x], 1u);
        is_last = (done == gridDim.y - 1);
    }
    __syncthreads();
    if (!is_last) return;

    float total[NP] = {};
    #pragma unroll
    for (int p = 0; p < NP; p++)
        if (valid(p) && n < N)
            for (int sp = 0; sp < (int)gridDim.y; sp++)
                total[p] += __ldcg(&g_gemv_ws[row_of(p) * rows_ws + sp * cols_in_grid + n]);  // other SMs wrote these
    if (tid == 0) g_gemv_count[blockIdx.x] = 0;  // ready for the next launch
    #pragma unroll
    for (int p = 0; p < NP; p++) {
        if (p) __syncthreads();
        gemv_store<EPI, RP>(y, n0, N, total[p], row_of(p), valid(p), qa);
    }
}

bool gemv_supported(int N) { return N % 8 == 0; }
bool gemv_norm_supported(int K) { return K <= GEMV_NORM_MAX_K; }

template <bool NORM, int EPI, int NB>
static void launch_gemv_k(dim3 grid, size_t smem, half* y, const half* x, const half* W, int N, int K,
                          int chunk, const half* norm_w, float eps, const QkvRopeArgs& qa) {
    static size_t smem_set = 0;
    if (smem > smem_set) {
        CUDA_CHECK(cudaFuncSetAttribute(gemv_kernel<EPI, NORM, NB>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        smem_set = smem;
    }
    gemv_kernel<EPI, NORM, NB><<<grid, GEMV_THREADS, smem>>>(y, x, W, N, K, chunk, norm_w, eps, qa);
}

template <int EPI, int NB>
static void launch_gemv_nb(dim3 grid, half* y, const half* x, const half* W, int N, int K, int chunk,
                           const half* norm_w, float eps, const QkvRopeArgs& qa) {
    // The block's x slice, then (reused) the reduction buffer of min(NB, 4) rows
    constexpr size_t red_bytes = (size_t)(NB < 4 ? NB : 4) * GEMV_ROWS * GEMV_COLS * sizeof(float);
    const size_t smem = std::max((size_t)chunk * NB * sizeof(half), red_bytes);
    if (smem > 96 * 1024) { fprintf(stderr, "gemv: x slice of %zu B does not fit in shared memory\n", smem); exit(1); }
    if (norm_w) launch_gemv_k<true, EPI, NB>(grid, smem, y, x, W, N, K, chunk, norm_w, eps, qa);
    else        launch_gemv_k<false, EPI, NB>(grid, smem, y, x, W, N, K, chunk, nullptr, 0.0f, qa);
}

template <int EPI>
static void launch_gemv_impl(half* y, const half* x, const half* W, int N, int K,
                             const half* norm_w, float eps, int nb, const QkvRopeArgs& qa = {}) {
    static int target_blocks = 0;
    if (!target_blocks) {
        int dev = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        target_blocks = 4 * sms;
    }
    const int col_blocks = cdiv(N, GEMV_COLS);
    int split = 1;
    if (col_blocks < target_blocks) {
        split = cdiv(target_blocks, col_blocks);
        split = min(split, cdiv(K, GEMV_ROWS));                       // >= one block step each
        split = min(split, GEMV_MAX_PARTIAL_BLOCKS / col_blocks);     // workspace capacity
        split = max(split, 1);
    }
    // Round chunks to whole block steps, then drop empty trailing splits
    int chunk = cdiv(cdiv(K, split), GEMV_ROWS) * GEMV_ROWS;
    split = cdiv(K, chunk);
    dim3 grid(col_blocks, split);
    if (norm_w && !gemv_norm_supported(K)) { fprintf(stderr, "gemv: NORM needs K <= %d\n", GEMV_NORM_MAX_K); exit(1); }
    switch (nb) {
    case 1: launch_gemv_nb<EPI, 1>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 2: launch_gemv_nb<EPI, 2>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 3: launch_gemv_nb<EPI, 3>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 4: launch_gemv_nb<EPI, 4>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 5: launch_gemv_nb<EPI, 5>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 6: launch_gemv_nb<EPI, 6>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 7: launch_gemv_nb<EPI, 7>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    case 8: launch_gemv_nb<EPI, 8>(grid, y, x, W, N, K, chunk, norm_w, eps, qa); break;
    default: fprintf(stderr, "gemv: nb must be 1..%d\n", MAX_DECODE_BATCH); exit(1);
    }
}
static_assert(MAX_DECODE_BATCH == 8, "launch_gemv_impl instantiates nb = 1..8");

void launch_gemv(half* y, const half* x, const half* W, int N, int K,
                 const half* norm_w, float eps, int nb) {
    launch_gemv_impl<GEMV_PLAIN>(y, x, W, N, K, norm_w, eps, nb);
}

void launch_gemv_residual(half* y, const half* x, const half* W, int N, int K, int nb) {
    launch_gemv_impl<GEMV_RESIDUAL>(y, x, W, N, K, nullptr, 0.0f, nb);
}

bool gemv_qkv_rope_supported(int q_dim, int kv_dim, int head_dim) {
    return head_dim == GEMV_COLS && q_dim % GEMV_COLS == 0 && kv_dim % GEMV_COLS == 0;
}

void launch_gemv_qkv_rope(const half* x, const half* W_qkv, int K, const QkvRopeArgs& a,
                          const half* norm_w, float eps, int nb) {
    launch_gemv_impl<GEMV_QKV_ROPE>(nullptr, x, W_qkv, a.q_dim + 2 * a.kv_dim, K, norm_w, eps, nb, a);
}

void launch_gemv_swiglu(half* out, const half* x, const half* W_gate_up, int I, int K,
                        const half* norm_w, float eps, int nb) {
    // 2*I columns, a multiple of 64: every block is a full gate group + up group
    launch_gemv_impl<GEMV_SWIGLU>(out, x, W_gate_up, 2 * I, K, norm_w, eps, nb);
}
