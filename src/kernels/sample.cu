// Sampling (temperature, top-p) for the next token of each row

#include "kernels/kernels.cuh"
#include <cfloat>

namespace {
// ============================================================
//  Sampling (temperature, top-p): one 1024-thread block per row
//
//  The random number is a hash of (seed, sequence id, position of the
//  token being drawn), so a sequence draws the same tokens whatever
//  else is in the batch. Over s = (logit - max) / T: the top-p
//  threshold is found by bisection on s (the kept mass is the sum of
//  e^s over s >= x), not by sorting the vocabulary; then u in [0, kept
//  mass) picks a token in index order, through a prefix sum over
//  contiguous chunks. Every reduction runs in a fixed order.
// ============================================================

constexpr int SAMPLE_THREADS = 1024;

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Block-wide sum or max, result in every thread
__device__ float sample_reduce(float v, bool is_max) {
    __shared__ float s_red[SAMPLE_THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) {
        const float t = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, t) : v + t;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    v = s_red[lane];
    for (int o = 16; o > 0; o >>= 1) {
        const float t = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, t) : v + t;
    }
    return v;
}

// Same outputs as argmax_kernel. The drawn token's position is d_pos[b] + 1 with d_pos,
// otherwise out_pos[b]; seq[b] is the row's sequence id (0 when seq is null).
__global__ void __launch_bounds__(SAMPLE_THREADS)
sample_kernel(const half* logits, int n, int* result, int* token_ids, int* d_pos, int max_seq, int* next,
              const int* seq, const int* out_pos, float inv_t, float top_p, unsigned long long seed) {
    const int b = blockIdx.x, t = threadIdx.x;
    logits += (size_t)b * n;
    auto sv = [&](int i) { return __half2float(logits[i]) * inv_t; };

    float mx = -FLT_MAX, mn = FLT_MAX;
    for (int i = t; i < n; i += SAMPLE_THREADS) { const float x = sv(i); mx = fmaxf(mx, x); mn = fminf(mn, x); }
    mx = sample_reduce(mx, true);
    mn = -sample_reduce(-mn, true);
    auto mass = [&](float x) {   // sum of e^(s - max) over s >= x
        float a = 0.0f;
        for (int i = t; i < n; i += SAMPLE_THREADS) { const float y = sv(i) - mx; if (y >= x) a += __expf(y); }
        return sample_reduce(a, false);
    };
    const float total = mass(-FLT_MAX);
    float lo = mn - mx;   // mass(lo) = total
    if (top_p < 1.0f) {
        float hi = 0.0f;
        for (int it = 0; it < 24; it++) {
            const float mid = 0.5f * (lo + hi);
            if (mass(mid) >= top_p * total) lo = mid;
            else                            hi = mid;
        }
    }
    const float kept = mass(lo);

    const int sq = seq ? seq[b] : 0;
    const int pos = d_pos ? d_pos[b] + 1 : out_pos[b];
    const unsigned long long h = splitmix64(splitmix64(seed ^ ((unsigned long long)sq << 32)) ^ (unsigned)pos);
    const float u = (float)(h >> 40) * (1.0f / 16777216.0f) * kept;

    // Prefix sum over contiguous chunks, then the thread whose chunk holds u walks it
    const int chunk = (n + SAMPLE_THREADS - 1) / SAMPLE_THREADS, i0 = t * chunk, i1 = min(n, i0 + chunk);
    float c = 0.0f;
    for (int i = i0; i < i1; i++) { const float y = sv(i) - mx; if (y >= lo) c += __expf(y); }
    __shared__ float s_pre[SAMPLE_THREADS];
    __shared__ int s_tok;
    s_pre[t] = c;
    if (t == 0) s_tok = -1;
    __syncthreads();
    for (int o = 1; o < SAMPLE_THREADS; o <<= 1) {   // inclusive scan, fixed order
        const float add = t >= o ? s_pre[t - o] : 0.0f;
        __syncthreads();
        s_pre[t] += add;
        __syncthreads();
    }
    const float before = t ? s_pre[t - 1] : 0.0f;
    if (c > 0.0f && u >= before && u < s_pre[t]) {
        float a = before;
        int pick = -1;
        for (int i = i0; i < i1; i++) {
            const float y = sv(i) - mx;
            if (y < lo) continue;
            pick = i;
            a += __expf(y);
            if (u < a) break;
        }
        s_tok = pick;
    }
    __syncthreads();
    if (t != 0) return;
    int tok = s_tok;
    if (tok < 0) {   // u past every chunk by rounding: the last kept token
        for (int i = n - 1; i >= 0; i--) if (sv(i) - mx >= lo) { tok = i; break; }
    }
    if (d_pos) {
        const int p = d_pos[b];
        if (token_ids && p + 1 < max_seq) token_ids[p + 1] = tok;
        d_pos[b] = p + 1;
        if (next) next[b] = tok;
    } else {
        result[b] = tok;
    }
}

}  // namespace

void launch_sample(const half* logits, int n, int nb, int* result, int* token_ids, int* d_pos, int max_seq,
                   int* next, const int* seq, const int* out_pos, float temperature, float top_p,
                   unsigned long long seed) {
    sample_kernel<<<nb, SAMPLE_THREADS>>>(logits, n, result, token_ids, d_pos, max_seq, next, seq, out_pos,
                                          1.0f / temperature, top_p, seed);
}
