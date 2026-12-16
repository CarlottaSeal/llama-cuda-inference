// ============================================================
//  Llama Inference Engine — Forward Pass Implementation
//
//  Orchestrates all kernels into a complete Llama forward pass:
//    Embedding → 16× { Attn Block, FFN Block } → LM Head
//
//  Attention Block:
//    RMSNorm → Q/K/V Projection (GEMM) → RoPE → KV Cache Update
//    → Attention → O Projection (GEMM) → Residual Add
//
//  FFN Block:
//    RMSNorm → Gate+Up Projection (GEMM) → SiLU×Mul
//    → Down Projection (GEMM) → Residual Add
//
//  Weight layout: HF stores linear weights as [out, in]; the loader
//  transposes them once to [in, out], so every projection here is a
//  plain C[M,N] = A[M,K] × B[K,N] with no per-forward transposes.
// ============================================================

#include "model/inference.h"
#include "kernels/rope_freq.cuh"
#include "kernels/kernels.cuh"
#include "utils/cuda_utils.cuh"

#include <cstdio>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <algorithm>
#include <array>
#include <map>
#include <deque>
#include <climits>
#include <chrono>

// ============================================================
//  Argmax kernel for greedy sampling
//
//  Reads the FP16 logits directly. Each block reduces a slice to one
//  64-bit key (order-preserving value bits | ~index, so equal values
//  go to the lower index, like torch.argmax); the last block to finish
//  reduces the per-block keys and resets the counter for the next call.
// ============================================================

constexpr int ARGMAX_BLOCKS = 64;
constexpr int ARGMAX_THREADS = 256;

__device__ __forceinline__ unsigned long long argmax_key(float v, int i) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned)~i;
}

__device__ __forceinline__ unsigned long long block_max_key(unsigned long long k) {
    __shared__ unsigned long long s_warp[ARGMAX_THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long t = __shfl_down_sync(0xffffffff, k, o);
        k = t > k ? t : k;
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = k;
    __syncthreads();
    if (warp == 0) {
        k = lane < ARGMAX_THREADS / 32 ? s_warp[lane] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            unsigned long long t = __shfl_down_sync(0xffffffff, k, o);
            k = t > k ? t : k;
        }
    }
    return k;  // valid in thread 0
}

// With d_pos set (graph decode), the winner is written as the next token,
// token_ids[*d_pos + 1] (when that is inside the buffer), and *d_pos advances,
// so the next replay of the decode step consumes it. Otherwise into result[0].
// Batched decode: blockIdx.y is the row, with its own logits row, position and counter;
// token_ids is null and next[b] gets the winner, the row's next input token.
__global__ void __launch_bounds__(ARGMAX_THREADS)
argmax_kernel(const half* logits, int n, unsigned long long* partial, unsigned* counter,
              int* result, int* token_ids, int* d_pos, int max_seq, int* next) {
    const int b = blockIdx.y;
    logits += (size_t)b * n;
    partial += b * gridDim.x;
    counter += b;
    if (d_pos) d_pos += b;
    unsigned long long best = 0;
    int n8 = n / 8;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n8; v += gridDim.x * blockDim.x) {
        uint4 raw = reinterpret_cast<const uint4*>(logits)[v];
        const half* h = reinterpret_cast<const half*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned long long k = argmax_key(__half2float(h[j]), v * 8 + j);
            best = k > best ? k : best;
        }
    }
    if (blockIdx.x == 0)
        for (int i = n8 * 8 + threadIdx.x; i < n; i += blockDim.x) {
            unsigned long long k = argmax_key(__half2float(logits[i]), i);
            best = k > best ? k : best;
        }

    best = block_max_key(best);
    __shared__ bool s_last;
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = best;
        __threadfence();
        s_last = atomicAdd(counter, 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    best = threadIdx.x < gridDim.x ? ((volatile unsigned long long*)partial)[threadIdx.x] : 0;
    best = block_max_key(best);
    if (threadIdx.x == 0) {
        *counter = 0;
        int idx = (int)~(unsigned)best;
        if (d_pos) {
            int p = *d_pos;
            if (token_ids && p + 1 < max_seq) token_ids[p + 1] = idx;
            *d_pos = p + 1;
            if (next) next[b] = idx;
        } else {
            result[b] = idx;
        }
    }
}

// ============================================================
//  Split the fused QKV projection output
//
//  qkv[seq, q_dim | kv_dim | kv_dim] → q[seq, q_dim], and K/V
//  written straight into this layer's KV cache rows. Replaces the
//  two cache cudaMemcpys the separate-projection path needed.
// ============================================================

// d_pos (optional): k_dst/v_dst are the cache bases; rows go to the device position.
__global__ void qkv_split_kernel(half* q, half* k_dst, half* v_dst,
                                 const half* qkv, int seq_len, const int* d_pos) {
    using C = LlamaConfig;
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // index in half2 units
    constexpr int row2 = C::qkv_dim / 2;
    if (i >= seq_len * row2) return;
    if (d_pos) {
        size_t off = (size_t)*d_pos * C::kv_dim;
        k_dst += off;
        v_dst += off;
    }
    int r = i / row2, c = (i % row2) * 2;
    half2 val = reinterpret_cast<const half2*>(qkv)[i];
    half* dst;
    if (c < C::q_dim)                  dst = q     + (size_t)r * C::q_dim  + c;
    else if (c < C::q_dim + C::kv_dim) dst = k_dst + (size_t)r * C::kv_dim + (c - C::q_dim);
    else                               dst = v_dst + (size_t)r * C::kv_dim + (c - C::q_dim - C::kv_dim);
    *reinterpret_cast<half2*>(dst) = val;
}

static void launch_qkv_split(half* q, half* k_dst, half* v_dst, const half* qkv, int seq_len,
                             const int* d_pos = nullptr) {
    int n2 = seq_len * LlamaConfig::qkv_dim / 2;
    qkv_split_kernel<<<cdiv(n2, 256), 256>>>(q, k_dst, v_dst, qkv, seq_len, d_pos);
}

// Mixed step: row r's Q goes to q, rotated at position pos[r]; its K (rotated) and V go to
// pool row prow[r]. Same rotation as rope_kernel. One block per row.
__global__ void mix_qkv_rope_kernel(half* q, half* k_cache, half* v_cache, const half* qkv,
                                    const int* pos, const int* prow, float theta, RopeScaling sc) {
    using C = LlamaConfig;
    constexpr int HALF = C::head_dim / 2, QP = C::num_q_heads * HALF, KP = C::num_kv_heads * HALF;
    const int r = blockIdx.x;
    const float p = (float)pos[r];
    const half* src = qkv + (size_t)r * C::qkv_dim;
    half* dq = q + (size_t)r * C::q_dim;
    half* dk = k_cache + (size_t)prow[r] * C::kv_dim;
    half* dv = v_cache + (size_t)prow[r] * C::kv_dim;
    for (int i = threadIdx.x; i < QP + KP; i += blockDim.x) {
        const bool is_q = i < QP;
        const int j = is_q ? i : i - QP, pair = j % HALF, base = j / HALF * C::head_dim + pair;
        const half* s = src + (is_q ? 0 : C::q_dim) + base;
        half* d = (is_q ? dq : dk) + base;
        const float angle = p * rope_freq(pair, C::head_dim, theta, sc);
        const float c = cosf(angle), sn = sinf(angle);
        const float x0 = __half2float(s[0]), x1 = __half2float(s[HALF]);
        d[0]    = __float2half(x0 * c - x1 * sn);
        d[HALF] = __float2half(x0 * sn + x1 * c);
    }
    for (int i = threadIdx.x; i < C::kv_dim; i += blockDim.x) dv[i] = src[C::q_dim + C::kv_dim + i];
}

// Quantized cache: a decode step's kv lengths, d_pos + 1
__global__ void kv_lens_kernel(int* lens, const int* d_pos, int nb) {
    if (threadIdx.x < nb) lens[threadIdx.x] = d_pos[threadIdx.x] + 1;
}

// ============================================================
//  Buffer allocation / cleanup
// ============================================================

bool LlamaInference::init(int max_seq_len, int max_batch, int kv_pages) {
    using C = LlamaConfig;
    if (max_batch < 1 || max_batch > MAX_DECODE_BATCH) {
        fprintf(stderr, "init: max_batch must be 1..%d\n", MAX_DECODE_BATCH);
        return false;
    }
    max_seq_ = max_seq_len;
    max_batch_ = max_batch;
    page_stride_ = cdiv(max_seq_, KV_PAGE);
    // A single-sequence run uses the first page_stride_ pages as its contiguous cache
    kv_pages_ = kv_pages > 0 ? kv_pages : max_batch_ * page_stride_;
    if (kv_pages_ < page_stride_) kv_pages_ = page_stride_;
    const size_t pool = (size_t)kv_pages_ * KV_PAGE * C::kv_dim;
    // Prefill uses max_seq rows of activations, a batched decode step max_batch
    const size_t rows = (size_t)(max_seq_ > max_batch ? max_seq_ : max_batch);

    size_t total = 0;
    auto alloc = [&](half** ptr, size_t count, const char* name) {
        size_t bytes = count * sizeof(half);
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        CUDA_CHECK(cudaMemset(*ptr, 0, bytes));
        total += bytes;
    };

    auto alloc_i = [&](int** ptr, size_t count, const char* name) {
        size_t bytes = count * sizeof(int);
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        total += bytes;
    };

    // Activation buffers
    alloc(&buf_.hidden,  rows * C::hidden_size, "hidden");
    alloc(&buf_.hidden2, rows * C::hidden_size, "hidden2");
    alloc(&buf_.q,       rows * C::q_dim, "q");
    alloc(&buf_.qkv,     rows * C::qkv_dim, "qkv");
    alloc(&buf_.attn_out,rows * C::q_dim, "attn_out");
    alloc(&buf_.gate,    rows * C::intermediate_size, "gate");
    alloc(&buf_.gate_up, rows * 2 * C::intermediate_size, "gate_up");
    alloc(&buf_.ffn_out, rows * C::hidden_size, "ffn_out");

    // Logits are only computed for the last token (of each sequence in a batch)
    alloc(&buf_.logits_half, (size_t)max_batch_ * C::vocab_size, "logits_half");

    // Token IDs, and the decode position / argmax slots
    alloc_i(&buf_.token_ids, max_seq_, "token_ids");
    alloc_i(&buf_.d_pos, max_batch_, "d_pos");
    alloc_i(&buf_.d_argmax, max_batch_, "d_argmax");
    alloc_i(&buf_.d_tok, max_batch_, "d_tok");
    alloc_i(&buf_.d_rseq, max_batch_, "d_rseq");
    alloc_i(&buf_.d_samp_pos, max_batch_, "d_samp_pos");
    CUDA_CHECK(cudaMemset(buf_.d_rseq, 0, max_batch_ * sizeof(int)));
    alloc_i(&buf_.d_pages, (size_t)max_batch_ * page_stride_, "d_pages");
    CUDA_CHECK(cudaMalloc(&buf_.d_argmax_partial, (size_t)max_batch_ * ARGMAX_BLOCKS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&buf_.d_argmax_count, max_batch_ * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(buf_.d_argmax_count, 0, max_batch_ * sizeof(unsigned)));

    // KV Cache: per-layer K and V pools, and the prefill staging rows for paged runs
    const size_t before = total;
    if (!kv_quant_) {
        for (int l = 0; l < C::num_layers; l++) {
            alloc(&buf_.kv_cache_k[l], pool, "kv_cache_k");
            alloc(&buf_.kv_cache_v[l], pool, "kv_cache_v");
        }
    } else {
        // kv-cache-lab pools: slots are (page, head, position) rows of head_dim
        const size_t slots = (size_t)kv_pages_ * C::num_kv_heads * KV_PAGE;
        const bool kivi = kv_type_ == KvType::KIVI4;
        const size_t kv_bytes = slots * C::head_dim / 2 * kv_pair_bytes(kv_type_);
        const size_t ks_bytes = kivi ? slots / KV_PAGE * 2 * C::head_dim * sizeof(half) : slots * sizeof(float);
        const size_t res_bytes = kivi ? (size_t)max_batch_ * C::num_kv_heads * KV_PAGE * C::head_dim * sizeof(half) : 0;
        auto alloc_b = [&](void** ptr, size_t bytes) {
            if (!bytes) return;
            CUDA_CHECK(cudaMalloc(ptr, bytes));
            CUDA_CHECK(cudaMemset(*ptr, 0, bytes));
            total += bytes;
        };
        for (int l = 0; l < C::num_layers; l++) {
            PagedKV& kv = buf_.kvq[l];
            kv = PagedKV{};
            alloc_b(&kv.k, kv_bytes);
            alloc_b(&kv.v, kv_bytes);
            if (kv_type_ != KvType::FP16) alloc_b(&kv.k_scale, ks_bytes), alloc_b(&kv.v_scale, slots * 4);
            alloc_b((void**)&kv.k_res, res_bytes);
            kv.kv_heads = C::num_kv_heads, kv.head_dim = C::head_dim, kv.type = kv_type_, kv.gqa = C::gqa_ratio;
        }
        kv_cache_bytes_ = total - before;
        alloc(&buf_.kv_new_k, (size_t)max_batch_ * C::kv_dim, "kv_new_k");
        alloc(&buf_.kv_new_v, (size_t)max_batch_ * C::kv_dim, "kv_new_v");
        alloc_i(&buf_.d_iota, max_seq_, "d_iota");
        alloc_i(&buf_.d_zero, max_seq_, "d_zero");
        alloc_i(&buf_.d_lens, max_batch_, "d_lens");
        alloc_i(&buf_.d_slot, max_batch_, "d_slot");
        std::vector<int> iota(max_seq_);
        for (int i = 0; i < max_seq_; i++) iota[i] = i;
        CUDA_CHECK(cudaMemcpy(buf_.d_iota, iota.data(), max_seq_ * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(buf_.d_zero, 0, max_seq_ * sizeof(int)));
        // The split count depends on the row count, so fewer rows can need more partials
        for (int b = 1; b <= max_batch_; b++) decode_attn_reserve(b, C::num_kv_heads, C::gqa_ratio, max_seq_);
    }
    if (!kv_quant_) kv_cache_bytes_ = total - before;
    alloc_i(&buf_.d_mix_tok, rows, "d_mix_tok");
    alloc_i(&buf_.d_mix_pos, rows, "d_mix_pos");
    alloc_i(&buf_.d_mix_prow, rows, "d_mix_prow");
    alloc_i(&buf_.d_mix_out, max_batch_, "d_mix_out");
    alloc_i(&buf_.d_mix_seq, rows, "d_mix_seq");
    if (kv_quant_) {
        alloc(&buf_.kv_mix_k, rows * C::kv_dim, "kv_mix_k");
        alloc(&buf_.kv_mix_v, rows * C::kv_dim, "kv_mix_v");
    }
    alloc(&buf_.kv_stage_k, (size_t)max_seq_ * C::kv_dim, "kv_stage_k");
    alloc(&buf_.kv_stage_v, (size_t)max_seq_ * C::kv_dim, "kv_stage_v");

    printf("Inference buffers allocated: %.1f MB\n", total / (1024.0 * 1024.0));
    printf("  KV cache: %.1f MB (%d pages of %d positions, %s)\n", kv_cache_mb(), kv_pages_, KV_PAGE,
           kv_quant_ ? kv_name(kv_type_) : "engine fp16");

    return true;
}

void LlamaInference::cleanup() {
    auto free_ptr = [](auto& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };

    free_ptr(buf_.hidden);
    free_ptr(buf_.hidden2);
    free_ptr(buf_.q);
    free_ptr(buf_.qkv);
    free_ptr(buf_.attn_out);
    free_ptr(buf_.gate);
    free_ptr(buf_.gate_up);
    free_ptr(buf_.ffn_out);
    free_ptr(buf_.logits_half);
    free_ptr(buf_.token_ids);
    free_ptr(buf_.d_pos);
    free_ptr(buf_.d_argmax);
    free_ptr(buf_.d_tok);
    free_ptr(buf_.d_rseq);
    free_ptr(buf_.d_samp_pos);
    free_ptr(buf_.d_pages);
    free_ptr(buf_.kv_stage_k);
    free_ptr(buf_.kv_stage_v);
    free_ptr(buf_.d_argmax_partial);
    free_ptr(buf_.d_argmax_count);

    if (graph_exec_) { cudaGraphExecDestroy((cudaGraphExec_t)graph_exec_); graph_exec_ = nullptr; }
    graph_weights_ = nullptr;
    for (auto& e : events_) if (e) { cudaEventDestroy((cudaEvent_t)e); e = nullptr; }
    if (h_tokens_) { cudaFreeHost(h_tokens_); h_tokens_ = nullptr; }
    for (int n = 0; n <= MAX_DECODE_BATCH; n++) {
        if (batch_exec_[n]) { cudaGraphExecDestroy((cudaGraphExec_t)batch_exec_[n]); batch_exec_[n] = nullptr; }
        batch_weights_[n] = nullptr;
    }
    if (h_batch_) { cudaFreeHost(h_batch_); h_batch_ = nullptr; }

    for (int l = 0; l < LlamaConfig::num_layers; l++) {
        free_ptr(buf_.kv_cache_k[l]);
        free_ptr(buf_.kv_cache_v[l]);
        PagedKV& kv = buf_.kvq[l];
        for (void* p : {kv.k, kv.v, kv.k_scale, kv.v_scale, (void*)kv.k_res}) if (p) cudaFree(p);
        kv = PagedKV{};
    }
    free_ptr(buf_.kv_new_k);
    free_ptr(buf_.kv_new_v);
    free_ptr(buf_.d_iota);
    free_ptr(buf_.d_zero);
    free_ptr(buf_.d_lens);
    free_ptr(buf_.d_slot);
    free_ptr(buf_.d_mix_tok);
    free_ptr(buf_.d_mix_pos);
    free_ptr(buf_.d_mix_prow);
    free_ptr(buf_.d_mix_out);
    free_ptr(buf_.d_mix_seq);
    free_ptr(buf_.kv_mix_k);
    free_ptr(buf_.kv_mix_v);
}

// ============================================================
//  Token input
// ============================================================

void LlamaInference::set_tokens(const int* ids, int count, int offset) {
    CUDA_CHECK(cudaMemcpy(buf_.token_ids + offset, ids,
                           count * sizeof(int), cudaMemcpyHostToDevice));
}

// ============================================================
//  GEMM dispatch — GEMV for a single row (decode, LM head),
//  otherwise wmma or tiled
// ============================================================

void LlamaInference::gemm(half* C, const half* A, const half* B, int M, int N, int K) {
    if (M == 1 && gemv_supported(N)) {
        launch_gemv(C, A, B, N, K);
    } else if (use_wmma_ && gemm_mma_supported(C, A, B, M, N, K)) {
        launch_gemm_mma(C, A, B, M, N, K);
    } else if (use_wmma_) {
        launch_gemm_wmma(C, A, B, M, N, K);
    } else {
        launch_gemm_tiled(C, A, B, M, N, K);
    }
}

// ============================================================
//  Forward pass — single call through all layers
//
//  seq_len: number of NEW tokens in this pass
//  start_pos: position of first new token (= past KV length)
//
//  On entry: token_ids[start_pos .. start_pos+seq_len-1] are set
//  On exit:  logits[] has logits for the LAST token
// ============================================================

void LlamaInference::forward(const LlamaWeights& weights, int seq_len, int start_pos) {
    forward_impl(weights, seq_len, start_pos, nullptr);
    kv_len_ = start_pos + seq_len;
}

void LlamaInference::forward_impl(const LlamaWeights& weights, int seq_len, int start_pos,
                                  const int* d_pos, int nb, const int* pages) {
    using C = LlamaConfig;
    // Paged prefill: K/V go to the staging rows, which the prefill kernels read as a
    // contiguous cache, and each layer's new rows are then copied into the pages
    const bool paged_prefill = pages && !d_pos;
    auto kv_k = [&](int l) { return paged_prefill ? buf_.kv_stage_k : buf_.kv_cache_k[l]; };
    auto kv_v = [&](int l) { return paged_prefill ? buf_.kv_stage_v : buf_.kv_cache_v[l]; };

    // Quantized cache: decode reads and appends through layer l's pools with this page table;
    // a prefill appends its staging rows (pages is the sequence's own row, so its slot is too)
    if (kv_quant_ && !pages) {
        fprintf(stderr, "forward: the quantized KV cache needs generate_batch\n");
        exit(1);
    }
    auto kvq = [&](int l) {
        PagedKV kv = buf_.kvq[l];
        kv.pages = pages;
        kv.page_stride = d_pos ? page_stride_ : 0;
        kv.lens = buf_.d_lens;
        kv.res_slot = d_pos ? buf_.d_slot : buf_.d_slot + (pages - buf_.d_pages) / page_stride_;
        return kv;
    };
    if (kv_quant_ && d_pos) kv_lens_kernel<<<1, 32>>>(buf_.d_lens, d_pos, nb);

    int kv_len = start_pos + seq_len;  // total KV length after this pass (host mode)

    // Decode: RMSNorm runs inside the GEMV that consumes it, the residual adds
    // inside the GEMV that produces them, and the QKV split and RoPE inside the
    // QKV GEMV's epilogue
    const bool fused = seq_len == 1 && gemv_norm_supported(C::hidden_size) &&
                       gemv_supported(C::qkv_dim) && gemv_supported(2 * C::intermediate_size) &&
                       gemv_supported(C::hidden_size) &&
                       gemv_qkv_rope_supported(C::q_dim, C::kv_dim, C::head_dim);

    // Prefill projections that go to the mma.sync GEMM can take its residual / SwiGLU epilogue
    auto mma = [&](const half* Cp, const half* A, const half* B, int N, int K) {
        return seq_len > 1 && use_wmma_ && gemm_mma_supported(Cp, A, B, seq_len, N, K);
    };

    // ---- Step 1: Embedding lookup ----
    // hidden[seq_len, hidden_size] = embedding_table[token_ids[start_pos:]]
    if (pages && d_pos)
        launch_embedding(buf_.hidden, weights.embedding, buf_.d_tok, nb, C::hidden_size);
    else
        launch_embedding(buf_.hidden, weights.embedding, d_pos ? buf_.token_ids : buf_.token_ids + start_pos,
                         seq_len, C::hidden_size, d_pos);

    // ---- Step 2: Transformer layers ----
    for (int l = 0; l < C::num_layers; l++) {
        const auto& layer = weights.layers[l];
        if (paged_prefill && start_pos > 0 && kv_quant_) {
            if (!direct_prefill_) dequant_kv(buf_.kv_stage_k, buf_.kv_stage_v, kvq(l), 0, start_pos, start_pos);
        } else if (paged_prefill && start_pos > 0)
            launch_kv_page_copy(buf_.kv_cache_k[l], buf_.kv_cache_v[l], buf_.kv_stage_k, buf_.kv_stage_v,
                                pages, 0, start_pos, C::kv_dim, false);

        // ========== Attention Block ==========

        const RopeScaling rope_scaling{C::rope_factor, C::rope_low_freq_factor,
                                       C::rope_high_freq_factor, C::rope_original_max_pos};
        if (fused) {
            // 2a–d. One GEMV: RMSNorm in its prologue; the split and RoPE in its
            //       epilogue, Q → q, K/V → the cache rows at the position
            QkvRopeArgs qa{buf_.q, kv_k(l), kv_v(l), d_pos, start_pos,
                           C::q_dim, C::kv_dim, C::head_dim, C::rope_theta, rope_scaling,
                           d_pos ? pages : nullptr, page_stride_};
            if (kv_quant_ && d_pos) qa.k_cache = buf_.kv_new_k, qa.v_cache = buf_.kv_new_v, qa.kv_rows = true;
            launch_gemv_qkv_rope(buf_.hidden, layer.qkv_proj, C::hidden_size, qa,
                                 layer.attn_norm, C::rms_norm_eps, nb);
            if (kv_quant_ && d_pos) append_kv(kvq(l), buf_.kv_new_k, buf_.kv_new_v, buf_.d_iota, d_pos, nb);
        } else {
            // 2a–b. RMSNorm(hidden), then the fused QKV projection
            //       qkv[seq, q|k|v] = norm(hidden)[seq, hidden] × W_qkv
            launch_rmsnorm(buf_.hidden2, buf_.hidden, layer.attn_norm,
                           seq_len, C::hidden_size, C::rms_norm_eps);
            gemm(buf_.qkv, buf_.hidden2, layer.qkv_proj, seq_len, C::qkv_dim, C::hidden_size);

            // 2c. Split: Q → q buffer, K/V → KV cache rows [start_pos .. start_pos+seq_len)
            //     (with d_pos the cache bases are passed and the row is found on the device)
            const size_t row0 = d_pos ? 0 : (size_t)start_pos * C::kv_dim;
            half* k_new = kv_k(l) + row0;
            half* v_new = kv_v(l) + row0;
            launch_qkv_split(buf_.q, k_new, v_new, buf_.qkv, seq_len, d_pos);

            // 2d. RoPE on Q and on the new K rows (in place, K inside the cache)
            launch_rope(buf_.q, k_new, seq_len,
                        C::num_q_heads, C::num_kv_heads, C::head_dim,
                        start_pos, C::rope_theta, rope_scaling, d_pos);
        }

        // 2h. Attention: Q against full KV cache [0..kv_len)
        float scale = 1.0f / sqrtf((float)C::head_dim);

        if (d_pos && kv_quant_) {
            decode_attn(buf_.attn_out, buf_.q, kvq(l), nb, max_seq_, scale, true);
        } else if (d_pos) {
            // graph_decode_ready() checked flash_decode_supported
            launch_flash_decode_dev(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                d_pos, max_seq_, C::num_q_heads, C::num_kv_heads, C::head_dim, scale,
                nb, pages, page_stride_);
        } else if (paged_prefill && start_pos > 0 && kv_quant_ && direct_prefill_) {
            // The cached prefix straight from its quantized pages, this prompt's rows from staging
            launch_flash_prefill_quant(buf_.attn_out, buf_.q, kvq(l), 0, start_pos, start_pos,
                                       buf_.kv_stage_k + (size_t)start_pos * C::kv_dim,
                                       buf_.kv_stage_v + (size_t)start_pos * C::kv_dim, C::kv_dim, seq_len, kv_len,
                                       C::num_q_heads, scale);
        } else if (use_flash_ && seq_len == 1 &&
            flash_decode_supported(C::num_q_heads, C::num_kv_heads, C::head_dim)) {
            launch_flash_decode(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                kv_len, C::num_q_heads, C::num_kv_heads, C::head_dim, scale);
        } else if (use_flash_ && flash_prefill_supported(C::num_q_heads, C::num_kv_heads, C::head_dim)) {
            launch_flash_prefill(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                seq_len, kv_len, C::num_q_heads, C::num_kv_heads, C::head_dim, scale);
        } else if (use_flash_) {
            launch_flash_attention_gqa(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                seq_len, kv_len,
                C::num_q_heads, C::num_kv_heads, C::head_dim, scale);
        } else {
            launch_attention_naive(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                seq_len, kv_len,
                C::num_q_heads, C::num_kv_heads, C::head_dim, scale);
        }

        if (paged_prefill && kv_quant_)
            append_kv(kvq(l), buf_.kv_stage_k + (size_t)start_pos * C::kv_dim,
                      buf_.kv_stage_v + (size_t)start_pos * C::kv_dim, buf_.d_zero, buf_.d_iota + start_pos, seq_len);
        else if (paged_prefill)
            launch_kv_page_copy(buf_.kv_cache_k[l], buf_.kv_cache_v[l], buf_.kv_stage_k, buf_.kv_stage_v,
                                pages, start_pos, kv_len, C::kv_dim, true);

        // 2i–j. O projection and residual: hidden += attn_out[seq, q_dim] × W_o
        if (fused) {
            launch_gemv_residual(buf_.hidden, buf_.attn_out, layer.o_proj, C::hidden_size, C::q_dim, nb);
        } else if (mma(buf_.hidden, buf_.attn_out, layer.o_proj, C::hidden_size, C::q_dim)) {
            launch_gemm_mma_residual(buf_.hidden, buf_.attn_out, layer.o_proj,
                                     seq_len, C::hidden_size, C::q_dim);
        } else {
            gemm(buf_.ffn_out, buf_.attn_out, layer.o_proj, seq_len, C::hidden_size, C::q_dim);
            launch_residual_add(buf_.hidden, buf_.hidden, buf_.ffn_out,
                                seq_len * C::hidden_size);
        }

        // ========== FFN Block ==========

        // 2k–l. RMSNorm(hidden), fused gate/up projection + SiLU(gate) × up → gate[seq, intermediate]
        if (fused) {
            // Decode: one GEMV over the interleaved W_gate|W_up, RMSNorm in its
            // prologue and SwiGLU in its epilogue
            launch_gemv_swiglu(buf_.gate, buf_.hidden, layer.gate_up_proj,
                               C::intermediate_size, C::hidden_size,
                               layer.ffn_norm, C::rms_norm_eps, nb);
        } else {
            launch_rmsnorm(buf_.hidden2, buf_.hidden, layer.ffn_norm,
                           seq_len, C::hidden_size, C::rms_norm_eps);
            if (mma(buf_.gate, buf_.hidden2, layer.gate_up_proj, 2 * C::intermediate_size, C::hidden_size)) {
                // Prefill: one GEMM with SwiGLU in its epilogue
                launch_gemm_mma_swiglu(buf_.gate, buf_.hidden2, layer.gate_up_proj,
                                       seq_len, C::intermediate_size, C::hidden_size);
            } else {
                // One GEMM into gate_up[seq, 2·intermediate], then SwiGLU
                gemm(buf_.gate_up, buf_.hidden2, layer.gate_up_proj,
                     seq_len, 2 * C::intermediate_size, C::hidden_size);
                launch_silu_mul_interleaved(buf_.gate, buf_.gate_up, seq_len, C::intermediate_size);
            }
        }

        // 2m–n. Down projection and residual: hidden += gate[seq, intermediate] × W_down
        if (fused) {
            launch_gemv_residual(buf_.hidden, buf_.gate, layer.down_proj, C::hidden_size,
                                 C::intermediate_size, nb);
        } else if (mma(buf_.hidden, buf_.gate, layer.down_proj, C::hidden_size, C::intermediate_size)) {
            launch_gemm_mma_residual(buf_.hidden, buf_.gate, layer.down_proj,
                                     seq_len, C::hidden_size, C::intermediate_size);
        } else {
            gemm(buf_.ffn_out, buf_.gate, layer.down_proj, seq_len, C::hidden_size, C::intermediate_size);
            launch_residual_add(buf_.hidden, buf_.hidden, buf_.ffn_out,
                                seq_len * C::hidden_size);
        }
    }

    // ---- Step 3–4: Final RMSNorm and LM head, last token only ----
    // logits[vocab] = norm(hidden[last]) × lm_head, lm_head stored [hidden_size, vocab_size]
    // (a batched step: rows 0..nb-1, one per sequence)
    half* last_hidden = buf_.hidden + (size_t)(seq_len - 1) * C::hidden_size;
    if (gemv_supported(C::vocab_size) && gemv_norm_supported(C::hidden_size)) {
        launch_gemv(buf_.logits_half, last_hidden, weights.lm_head, C::vocab_size, C::hidden_size,
                    weights.final_norm, C::rms_norm_eps, nb);
    } else {
        launch_rmsnorm(buf_.hidden2, last_hidden, weights.final_norm, 1, C::hidden_size, C::rms_norm_eps);
        gemm(buf_.logits_half, buf_.hidden2, weights.lm_head, 1, C::vocab_size, C::hidden_size);
    }
}

// ============================================================
//  Next token: argmax over logits, or launch_sample when sampling
// ============================================================

void LlamaInference::launch_argmax(int* result, int* token_ids, int* d_pos, int max_seq, int nb, int* next) {
    if (temperature_ > 0.0f) {
        launch_sample(buf_.logits_half, LlamaConfig::vocab_size, nb, result, token_ids, d_pos, max_seq, next,
                      buf_.d_rseq, buf_.d_samp_pos, temperature_, top_p_, seed_);
        return;
    }
    argmax_kernel<<<dim3(ARGMAX_BLOCKS, nb), ARGMAX_THREADS>>>(buf_.logits_half, LlamaConfig::vocab_size,
                                                               buf_.d_argmax_partial, buf_.d_argmax_count,
                                                               result, token_ids, d_pos, max_seq, next);
}

void LlamaInference::set_sampling(float temperature, float top_p, unsigned long long seed) {
    temperature_ = temperature, top_p_ = top_p, seed_ = seed;
    // Captured steps hold the old arguments: capture again on next use
    graph_weights_ = nullptr;
    for (auto& w : batch_weights_) w = nullptr;
}

void LlamaInference::set_rows_seq(const int* seq, int nb) {
    CUDA_CHECK(cudaMemcpy(buf_.d_rseq, seq, nb * sizeof(int), cudaMemcpyHostToDevice));
}

int LlamaInference::sample_next(int pos, int seq) {
    if (temperature_ > 0.0f) {
        CUDA_CHECK(cudaMemcpy(buf_.d_samp_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(buf_.d_rseq, &seq, sizeof(int), cudaMemcpyHostToDevice));
    }
    launch_argmax(buf_.d_argmax, nullptr, nullptr, 0);
    int result;
    CUDA_CHECK(cudaMemcpy(&result, buf_.d_argmax, sizeof(int), cudaMemcpyDeviceToHost));
    return result;
}

// ============================================================
//  Graph decode
//
//  One decode step — the single-token forward plus the argmax that
//  writes the next token and advances d_pos — is captured once into
//  a CUDA Graph and replayed per token: 1 launch instead of ~197.
//  Nothing in the captured step depends on host values that change
//  between tokens; position-dependent work reads d_pos.
// ============================================================

bool LlamaInference::graph_decode_ready(const LlamaWeights& weights) {
    using C = LlamaConfig;
    if (graph_exec_ && graph_weights_ == &weights) return true;
    if (!use_flash_ || !flash_decode_supported(C::num_q_heads, C::num_kv_heads, C::head_dim) ||
        !gemv_supported(C::qkv_dim) || !gemv_supported(2 * C::intermediate_size) ||
        !gemv_supported(C::hidden_size) || !gemv_supported(C::vocab_size))
        return false;
    if (graph_exec_) { cudaGraphExecDestroy((cudaGraphExec_t)graph_exec_); graph_exec_ = nullptr; }

    cudaStream_t s = cudaStreamPerThread;
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    forward_impl(weights, 1, 0, buf_.d_pos);
    launch_argmax(nullptr, buf_.token_ids, buf_.d_pos, max_seq_);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    graph_exec_ = exec;
    graph_weights_ = &weights;

    if (!h_tokens_) CUDA_CHECK(cudaMallocHost(&h_tokens_, 2 * sizeof(int)));
    for (auto& e : events_)
        if (!e) { cudaEvent_t ev; CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); e = ev; }
    return true;
}

void LlamaInference::graph_decode_start(int first_token, int pos) {
    cudaStream_t s = cudaStreamPerThread;
    CUDA_CHECK(cudaMemcpyAsync(buf_.token_ids + pos, &first_token, sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(buf_.d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, s));
    // first_token and pos are host stack values: wait until both copies have read them
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void LlamaInference::graph_decode_launch(int k, int pos, bool copy_out) {
    cudaStream_t s = cudaStreamPerThread;
    CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t)graph_exec_, s));
    if (copy_out) {
        // Step k wrote the token at pos + k + 1; copy it before step k + 1 can run
        CUDA_CHECK(cudaMemcpyAsync(&h_tokens_[k & 1], buf_.token_ids + pos + k + 1, sizeof(int),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord((cudaEvent_t)events_[k & 1], s));
    }
}

int LlamaInference::graph_decode_wait(int k) {
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)events_[k & 1]));
    return h_tokens_[k & 1];
}

void LlamaInference::graph_decode_finish(int pos, int steps) {
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    kv_len_ = pos + steps;
}

// ============================================================
//  KV page pool with prefix caching (host side)
//
//  Every page has a reference count, one per sequence using it. A
//  full page of a prompt is registered under (parent page, its 32
//  tokens), so a page is found again only through the same chain of
//  pages, i.e. the same prefix. A cached page whose count drops to 0
//  stays cached until a page is needed and none is free; then the
//  least recently used one is evicted along with the pages cached
//  under it (a sequence holding a page holds its whole chain, so
//  those are unused too).
// ============================================================

namespace {

struct PageKey {
    int parent;                          // previous page of the prefix, -1 for the first
    std::array<int, KV_PAGE> tokens;
    bool operator<(const PageKey& o) const {
        return parent != o.parent ? parent < o.parent : tokens < o.tokens;
    }
};

class PagePool {
public:
    PagePool(int pages, bool caching)
        : caching_(caching), ref_(pages, 0), last_use_(pages, 0), key_(pages), cached_(pages, false),
          children_(pages) {
        for (int p = pages - 1; p >= 0; p--) free_.push_back(p);
    }

    // Longest chain of cached pages that covers a prefix of the first max_tokens tokens.
    // Takes a reference on each.
    std::vector<int> match(const std::vector<int>& tokens, int max_tokens) {
        std::vector<int> pages;
        if (!caching_) return pages;
        PageKey k{-1, {}};
        for (int i = 0; (i + 1) * KV_PAGE <= max_tokens; i++) {
            std::copy(tokens.begin() + i * KV_PAGE, tokens.begin() + (i + 1) * KV_PAGE, k.tokens.begin());
            auto it = map_.find(k);
            if (it == map_.end()) break;
            pages.push_back(it->second);
            k.parent = it->second;
        }
        for (int p : pages) {
            if (ref_[p]++ == 0) held_++;
            last_use_[p] = ++clock_;
        }
        return pages;
    }

    // Pages that alloc could hand out right now
    int available() const {
        int n = (int)free_.size();
        for (size_t p = 0; p < ref_.size(); p++) n += cached_[p] && ref_[p] == 0;
        return n;
    }

    int alloc() {
        if (free_.empty()) evict_lru();
        int p = free_.back();
        free_.pop_back();
        ref_[p] = 1;
        held_++;
        return p;
    }

    // Register the sequence's full prompt pages [0, full) so later prompts can share them
    void publish(const std::vector<int>& tokens, const std::vector<int>& pages, int full) {
        if (!caching_) return;
        PageKey k{-1, {}};
        for (int i = 0; i < full; i++) {
            const int p = pages[i];
            std::copy(tokens.begin() + i * KV_PAGE, tokens.begin() + (i + 1) * KV_PAGE, k.tokens.begin());
            auto it = map_.find(k);
            if (it == map_.end()) {
                map_.emplace(k, p);
                key_[p] = k;
                cached_[p] = true;
                if (k.parent >= 0) children_[k.parent].push_back(p);
            } else if (it->second != p) {
                return;  // same content already cached under another page: the chain stops here
            }
            k.parent = p;
        }
    }

    void release(const std::vector<int>& pages) {
        for (int p : pages)
            if (--ref_[p] == 0) {
                held_--;
                if (cached_[p]) last_use_[p] = ++clock_;
                else            free_.push_back(p);
            }
    }

    int held() const { return held_; }   // pages some sequence holds

private:
    void evict_lru() {
        int victim = -1;
        for (size_t p = 0; p < ref_.size(); p++)
            if (cached_[p] && ref_[p] == 0 && (victim < 0 || last_use_[p] < last_use_[victim])) victim = (int)p;
        if (victim < 0) { fprintf(stderr, "PagePool: out of KV pages\n"); exit(1); }
        uncache(victim);
    }

    void uncache(int p) {
        std::vector<int> kids;
        kids.swap(children_[p]);
        for (int c : kids) uncache(c);
        map_.erase(key_[p]);
        if (key_[p].parent >= 0) {
            auto& sib = children_[key_[p].parent];
            sib.erase(std::remove(sib.begin(), sib.end(), p), sib.end());
        }
        cached_[p] = false;
        free_.push_back(p);
    }

    bool caching_;
    std::vector<int> free_, ref_;
    std::vector<unsigned long long> last_use_;
    std::vector<PageKey> key_;
    std::vector<bool> cached_;
    std::vector<std::vector<int>> children_;
    std::map<PageKey, int> map_;
    unsigned long long clock_ = 0;
    int held_ = 0;
};

}  // namespace

// ============================================================
//  Batched decode (continuous batching)
//
//  Each batched row is one sequence: its position d_pos[b], its
//  current token d_tok[b] and row b of the page table. A step is one
//  forward over the rows (the GEMVs read each weight once for all of
//  them) and a per-row argmax that advances d_pos[b] and writes the
//  next token to d_tok[b], which the host copies back. One graph per
//  row count. Between steps the host can end sequences, free their
//  pages, and prefill new ones into free rows; it then rewrites the
//  rows' state and continues with the new row count.
// ============================================================

bool LlamaInference::batch_supported() const {
    using C = LlamaConfig;
    return use_flash_ && flash_decode_supported(C::num_q_heads, C::num_kv_heads, C::head_dim) &&
           gemv_supported(C::qkv_dim) && gemv_supported(2 * C::intermediate_size) &&
           gemv_supported(C::hidden_size) && gemv_supported(C::vocab_size) &&
           gemv_norm_supported(C::hidden_size) &&
           gemv_qkv_rope_supported(C::q_dim, C::kv_dim, C::head_dim);
}

void LlamaInference::batch_step(const LlamaWeights& weights, int nb) {
    forward_impl(weights, 1, 0, buf_.d_pos, nb, buf_.d_pages);
    launch_argmax(nullptr, nullptr, buf_.d_pos, max_seq_, nb, buf_.d_tok);
}

bool LlamaInference::batch_graph_ready(const LlamaWeights& weights, int nb) {
    if (batch_exec_[nb] && batch_weights_[nb] == &weights) return true;
    if (!batch_supported()) return false;
    if (batch_exec_[nb]) { cudaGraphExecDestroy((cudaGraphExec_t)batch_exec_[nb]); batch_exec_[nb] = nullptr; }
    cudaStream_t s = cudaStreamPerThread;
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    batch_step(weights, nb);
    CUDA_CHECK(cudaStreamEndCapture(s, &graph));
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    batch_exec_[nb] = exec;
    batch_weights_[nb] = &weights;
    return true;
}

void LlamaInference::batch_launch(const LlamaWeights& weights, int k, int nb) {
    cudaStream_t s = cudaStreamPerThread;
    if (use_graph_ && batch_graph_ready(weights, nb)) CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t)batch_exec_[nb], s));
    else                                              batch_step(weights, nb);
    // d_tok is rewritten by step k + 1, which is enqueued after this copy
    CUDA_CHECK(cudaMemcpyAsync(h_batch_ + (k & 1) * MAX_DECODE_BATCH, buf_.d_tok, nb * sizeof(int),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)events_[k & 1], s));
}

const int* LlamaInference::batch_wait(int k) {
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)events_[k & 1]));
    return h_batch_ + (k & 1) * MAX_DECODE_BATCH;
}

LlamaInference::LookupStats LlamaInference::decode_lookup(const LlamaWeights& weights, std::vector<int> context,
                                                          int max_new, int k, int ngram,
                                                          const std::function<bool(int)>& on_token) {
    if (k < 1 || k + 1 > max_batch_ || !batch_supported()) {
        fprintf(stderr, "decode_lookup: k must be 1..%d (init max_batch - 1) on the fused decode path\n", max_batch_ - 1);
        exit(1);
    }
    if (!h_batch_) CUDA_CHECK(cudaMallocHost(&h_batch_, 2 * MAX_DECODE_BATCH * sizeof(int)));
    for (auto& e : events_)
        if (!e) { cudaEvent_t ev; CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); e = ev; }
    // Every row reads the sequence's contiguous cache: the first page_stride_ pages in order
    std::vector<int> h_pages((size_t)(k + 1) * page_stride_);
    for (size_t i = 0; i < h_pages.size(); i++) h_pages[i] = (int)(i % page_stride_);
    CUDA_CHECK(cudaMemcpy(buf_.d_pages, h_pages.data(), h_pages.size() * sizeof(int), cudaMemcpyHostToDevice));
    // One sequence (id 0): row b draws the token at pos + b + 1, as plain decode would
    CUDA_CHECK(cudaMemset(buf_.d_rseq, 0, (k + 1) * sizeof(int)));

    LookupStats st;
    std::vector<int> tok(k + 1), pos(k + 1);
    int p = (int)context.size() - 1, left = max_new;
    // Draft cap: a step costs more with more rows (8 rows ~1.26x one, 2 rows the same), so after
    // a miss the cap drops to what was accepted plus one, and goes back to k after a full accept
    int cap = k;
    while (left > 0 && p + 1 < max_seq_) {
        // Drafts: what followed the latest earlier occurrence of the last n tokens
        const int len = (int)context.size();
        const int dmax = std::min({cap, left - 1, max_seq_ - 2 - p});
        int d = 0;
        for (int n = std::min(ngram, len - 1); n >= 1 && d == 0 && dmax > 0; n--) {
            const int* tail = context.data() + len - n;
            for (int j = len - n - 1; j >= 0; j--) {
                if (!std::equal(tail, tail + n, context.data() + j)) continue;
                d = std::min(dmax, len - (j + n));
                std::copy(context.begin() + j + n, context.begin() + j + n + d, tok.begin() + 1);
                break;
            }
        }
        tok[0] = context.back();
        for (int b = 0; b <= d; b++) pos[b] = p + b;
        CUDA_CHECK(cudaMemcpy(buf_.d_tok, tok.data(), (d + 1) * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(buf_.d_pos, pos.data(), (d + 1) * sizeof(int), cudaMemcpyHostToDevice));
        batch_launch(weights, 0, d + 1);
        const int* pred = batch_wait(0);
        int a = 0;
        while (a < d && pred[a] == tok[a + 1]) a++;
        st.steps++;
        st.drafted += d;
        st.accepted += a;
        if (d > 0) cap = a == d ? k : a + 1;
        // Row a's prediction follows the accepted drafts; the K/V of the rows after it are
        // overwritten by the next step
        for (int b = 0; b <= a; b++) {
            context.push_back(pred[b]);
            left--;
            if (!on_token(pred[b])) return st;
        }
        p += a + 1;
    }
    kv_len_ = p;
    return st;
}

// One step of chunked prefill. Rows [0, nb) are decoding sequences (row b of the page
// table, position d_pos[b]); after them come the pieces, each the next positions of one
// prompt, with its own page table row and the end of its cache after this piece. d_mix_tok /
// d_mix_pos / d_mix_prow hold every row's token, position and pool row. All rows go
// through the prefill GEMMs together, so each weight is read once for the step. Logits
// for the decode rows, and for the last row of each piece that ends its prompt; their
// argmax goes to d_mix_out in that order.
void LlamaInference::mixed_step(const LlamaWeights& weights, int nb, int rows, const std::vector<MixPiece>& pieces) {
    using C = LlamaConfig;
    const RopeScaling rs{C::rope_factor, C::rope_low_freq_factor, C::rope_high_freq_factor, C::rope_original_max_pos};
    const float scale = 1.0f / sqrtf((float)C::head_dim);
    auto mma = [&](const half* Cp, const half* A, const half* B, int N, int K) {
        return rows > 1 && use_wmma_ && gemm_mma_supported(Cp, A, B, rows, N, K);
    };
    launch_embedding(buf_.hidden, weights.embedding, buf_.d_mix_tok, rows, C::hidden_size);
    if (kv_quant_ && nb > 0) kv_lens_kernel<<<1, 32>>>(buf_.d_lens, buf_.d_pos, nb);
    for (int l = 0; l < C::num_layers; l++) {
        const auto& layer = weights.layers[l];
        launch_rmsnorm(buf_.hidden2, buf_.hidden, layer.attn_norm, rows, C::hidden_size, C::rms_norm_eps);
        gemm(buf_.qkv, buf_.hidden2, layer.qkv_proj, rows, C::qkv_dim, C::hidden_size);
        if (kv_quant_) {
            // Quantized cache: the rows' new K/V go to kv_mix in row order and are appended to
            // their pages. The decode rows attend through the quantized pages; each piece's
            // prefill attention sees its prompt's earlier positions dequantized and its own new
            // rows in FP16 (as a whole-prompt prefill sees them): either dequant_kv into the
            // staging rows plus a copy of the new rows, or (direct_prefill_) the attention
            // kernel reading the pages and kv_mix itself.
            mix_qkv_rope_kernel<<<rows, 256>>>(buf_.q, buf_.kv_mix_k, buf_.kv_mix_v, buf_.qkv,
                                              buf_.d_mix_pos, buf_.d_iota, C::rope_theta, rs);
            PagedKV kv = buf_.kvq[l];
            kv.pages = buf_.d_pages, kv.page_stride = page_stride_, kv.lens = buf_.d_lens, kv.res_slot = buf_.d_slot;
            append_kv(kv, buf_.kv_mix_k, buf_.kv_mix_v, buf_.d_mix_seq, buf_.d_mix_pos, rows);
            if (nb > 0) decode_attn(buf_.attn_out, buf_.q, kv, nb, max_seq_, scale, true);
            for (const MixPiece& pc : pieces) {
                const int row = (int)((pc.pages - buf_.d_pages) / page_stride_), done = pc.kv_end - pc.rows;
                if (direct_prefill_) {
                    launch_flash_prefill_quant(buf_.attn_out + (size_t)pc.row * C::q_dim, buf_.q + (size_t)pc.row * C::q_dim,
                                               kv, row, done, pc.kv_end, buf_.kv_mix_k + (size_t)pc.row * C::kv_dim,
                                               buf_.kv_mix_v + (size_t)pc.row * C::kv_dim, C::kv_dim, pc.rows, pc.kv_end,
                                               C::num_q_heads, scale);
                    continue;
                }
                dequant_kv(buf_.kv_stage_k, buf_.kv_stage_v, kv, row, done, pc.kv_end);
                const size_t n = (size_t)pc.rows * C::kv_dim * sizeof(half);
                CUDA_CHECK(cudaMemcpyAsync(buf_.kv_stage_k + (size_t)done * C::kv_dim, buf_.kv_mix_k + (size_t)pc.row * C::kv_dim,
                                           n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                CUDA_CHECK(cudaMemcpyAsync(buf_.kv_stage_v + (size_t)done * C::kv_dim, buf_.kv_mix_v + (size_t)pc.row * C::kv_dim,
                                           n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                launch_flash_prefill(buf_.attn_out + (size_t)pc.row * C::q_dim, buf_.q + (size_t)pc.row * C::q_dim,
                                     buf_.kv_stage_k, buf_.kv_stage_v, pc.rows, pc.kv_end,
                                     C::num_q_heads, C::num_kv_heads, C::head_dim, scale);
            }
        } else {
            mix_qkv_rope_kernel<<<rows, 256>>>(buf_.q, buf_.kv_cache_k[l], buf_.kv_cache_v[l], buf_.qkv,
                                              buf_.d_mix_pos, buf_.d_mix_prow, C::rope_theta, rs);
            if (nb > 0)
                launch_flash_decode_dev(buf_.attn_out, buf_.q, buf_.kv_cache_k[l], buf_.kv_cache_v[l], buf_.d_pos,
                                        max_seq_, C::num_q_heads, C::num_kv_heads, C::head_dim, scale, nb,
                                        buf_.d_pages, page_stride_);
            for (const MixPiece& pc : pieces)
                launch_flash_prefill(buf_.attn_out + (size_t)pc.row * C::q_dim, buf_.q + (size_t)pc.row * C::q_dim,
                                     buf_.kv_cache_k[l], buf_.kv_cache_v[l], pc.rows, pc.kv_end,
                                     C::num_q_heads, C::num_kv_heads, C::head_dim, scale, pc.pages);
        }

        if (mma(buf_.hidden, buf_.attn_out, layer.o_proj, C::hidden_size, C::q_dim)) {
            launch_gemm_mma_residual(buf_.hidden, buf_.attn_out, layer.o_proj, rows, C::hidden_size, C::q_dim);
        } else {
            gemm(buf_.ffn_out, buf_.attn_out, layer.o_proj, rows, C::hidden_size, C::q_dim);
            launch_residual_add(buf_.hidden, buf_.hidden, buf_.ffn_out, rows * C::hidden_size);
        }
        launch_rmsnorm(buf_.hidden2, buf_.hidden, layer.ffn_norm, rows, C::hidden_size, C::rms_norm_eps);
        if (mma(buf_.gate, buf_.hidden2, layer.gate_up_proj, 2 * C::intermediate_size, C::hidden_size)) {
            launch_gemm_mma_swiglu(buf_.gate, buf_.hidden2, layer.gate_up_proj, rows, C::intermediate_size,
                                   C::hidden_size);
        } else {
            gemm(buf_.gate_up, buf_.hidden2, layer.gate_up_proj, rows, 2 * C::intermediate_size, C::hidden_size);
            launch_silu_mul_interleaved(buf_.gate, buf_.gate_up, rows, C::intermediate_size);
        }
        if (mma(buf_.hidden, buf_.gate, layer.down_proj, C::hidden_size, C::intermediate_size)) {
            launch_gemm_mma_residual(buf_.hidden, buf_.gate, layer.down_proj, rows, C::hidden_size,
                                     C::intermediate_size);
        } else {
            gemm(buf_.ffn_out, buf_.gate, layer.down_proj, rows, C::hidden_size, C::intermediate_size);
            launch_residual_add(buf_.hidden, buf_.hidden, buf_.ffn_out, rows * C::hidden_size);
        }
    }
    // The rows that get logits must be contiguous: each finishing piece's last row moves up
    // to the next row after the decode rows (never past a later piece's last row)
    int nl = nb;
    for (const MixPiece& pc : pieces) {
        if (!pc.last) continue;
        const int src = pc.row + pc.rows - 1;
        if (src != nl)
            CUDA_CHECK(cudaMemcpyAsync(buf_.hidden + (size_t)nl * C::hidden_size,
                                       buf_.hidden + (size_t)src * C::hidden_size,
                                       C::hidden_size * sizeof(half), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        nl++;
    }
    if (nl == 0) return;
    launch_gemv(buf_.logits_half, buf_.hidden, weights.lm_head, C::vocab_size, C::hidden_size,
                weights.final_norm, C::rms_norm_eps, nl);
    launch_argmax(buf_.d_mix_out, nullptr, nullptr, max_seq_, nl, nullptr);
}

LlamaInference::BatchStats LlamaInference::generate_batch(
        const LlamaWeights& weights, const std::vector<std::vector<int>>& prompts, const std::vector<int>& max_new,
        int max_rows, const std::function<bool(int, int)>& on_token, bool refill, bool prefix_cache) {
    if (max_rows < 1 || max_rows > max_batch_ || !batch_supported()) {
        fprintf(stderr, "generate_batch: max_rows must be 1..%d (init max_batch) on the fused decode path\n",
                max_batch_);
        exit(1);
    }
    if (!h_batch_) CUDA_CHECK(cudaMallocHost(&h_batch_, 2 * MAX_DECODE_BATCH * sizeof(int)));
    for (auto& e : events_)
        if (!e) { cudaEvent_t ev; CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); e = ev; }

    struct Row {
        int seq, pos, tok;
        int left;                // tokens still to produce; 0 = finished
        std::vector<int> pages;
        int slot = 0;            // quantized cache: KIVI4 residual slot, fixed for the sequence
        std::vector<int> toks;   // chunked: prompt and the tokens given so far (to recompute it)
    };
    std::vector<int> free_slots;
    for (int s = max_batch_ - 1; s >= 0; s--) free_slots.push_back(s);
    std::vector<Row> rows;
    PagePool pool(kv_pages_, prefix_cache);
    BatchStats st;
    int next = 0;
    const int n = (int)prompts.size();

    // Prefill waiting prompts into free rows, while their pages fit in the pool
    auto admit = [&]() {
        if (!refill && !rows.empty()) return;
        while ((int)rows.size() < max_rows && next < n) {
            const std::vector<int>& p = prompts[next];
            const int len = (int)p.size();
            const int budget = std::min(max_new[next], max_seq_ - len);
            if (len < 1 || budget < 1) {
                fprintf(stderr, "generate_batch: prompt %d (%d tokens) skipped, max_seq is %d\n", next, len, max_seq_);
                next++;
                continue;
            }
            // Cached pages of the prompt's prefix are shared; at least the last prompt token
            // is prefilled, for the logits of the first new token
            std::vector<int> shared = pool.match(p, len - 1);
            const int reused = (int)shared.size() * KV_PAGE;
            const int need = cdiv(len + budget, KV_PAGE) - (int)shared.size();
            if (pool.available() < need) {
                pool.release(shared);
                if (rows.empty()) {
                    fprintf(stderr, "generate_batch: prompt %d needs %d KV pages, the pool has %d\n", next, need, kv_pages_);
                    exit(1);
                }
                return;
            }
            Row r{next++, len, 0, budget, std::move(shared)};
            for (int i = 0; i < need; i++) r.pages.push_back(pool.alloc());
            r.slot = free_slots.back();
            free_slots.pop_back();
            st.peak_pages = std::max(st.peak_pages, pool.held());
            st.cached_tokens += reused;
            st.prefill_tokens += len - reused;

            auto t0 = std::chrono::high_resolution_clock::now();
            int* d_row = buf_.d_pages + rows.size() * page_stride_;
            CUDA_CHECK(cudaMemcpy(d_row, r.pages.data(), r.pages.size() * sizeof(int), cudaMemcpyHostToDevice));
            if (kv_quant_)
                CUDA_CHECK(cudaMemcpy(buf_.d_slot + rows.size(), &r.slot, sizeof(int), cudaMemcpyHostToDevice));
            set_tokens(p.data(), len, 0);
            forward_impl(weights, len - reused, reused, nullptr, 1, d_row);
            r.tok = sample_next(len, r.seq);
            pool.publish(p, r.pages, len / KV_PAGE);
            st.prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

            r.left--;
            if (!on_token(r.seq, r.tok)) r.left = 0;
            if (r.left == 0) pool.release(r.pages), free_slots.push_back(r.slot);
            else             rows.push_back(std::move(r));
        }
    };

    // Chunked prefill: prompts are prefilled in pieces, each step carrying the decoding rows
    // and pieces of as many prompts as fit in the step's rows (mixed_step); a prompt joins the
    // decoding rows when it is done
    const bool chunked = chunk_ > 0 && refill;
    const int budget_rows = std::min(chunk_, max_seq_);
    if (chunked && budget_rows <= max_rows) {
        fprintf(stderr, "generate_batch: the chunk budget (%d) must exceed the rows (%d)\n", chunk_, max_rows);
        exit(1);
    }
    // Prompts in prefill, oldest first, each with the positions already in its cache. A
    // prompt starts while a row is free and the ones before it leave tokens in the budget.
    struct Prefill { Row r; int done; };
    std::vector<Prefill> pfs;
    auto pf_left = [&]() {
        int t = 0;
        for (const Prefill& f : pfs) t += (int)f.r.toks.size() - f.done;
        return t;
    };
    // Lazy pages: a row holds pages up to a little past its position, and a sequence waits
    // until its prompt's pages fit with one page to spare per running row. When a row
    // needs a page and none is left, the newest sequence is preempted: its pages go back
    // (its full pages stay cached, so with the prefix cache on it may not be recomputed
    // whole) and it waits at the head of the queue with its prompt and tokens so far.
    const bool lazy = chunked && lazy_pages_;
    const int lookahead = 2 * KV_PAGE;
    struct Waiting { int seq; std::vector<int> toks; int left; };
    std::deque<Waiting> waiting;
    auto start_prefill = [&]() {
        while ((int)(rows.size() + pfs.size()) < max_rows && pf_left() < budget_rows - (int)rows.size() &&
               (!waiting.empty() || next < n)) {
            Waiting w;
            if (!waiting.empty()) {
                w = std::move(waiting.front());
            } else {
                w = {next, prompts[next], std::min(max_new[next], max_seq_ - (int)prompts[next].size())};
                if (w.toks.empty() || w.left < 1) {
                    fprintf(stderr, "generate_batch: prompt %d (%d tokens) skipped, max_seq is %d\n", next,
                            (int)w.toks.size(), max_seq_);
                    next++;
                    continue;
                }
            }
            const int len = (int)w.toks.size();
            std::vector<int> shared = pool.match(w.toks, len - 1);
            const int need = cdiv(lazy ? len : len + w.left, KV_PAGE) - (int)shared.size();
            if (pool.available() < need + (lazy ? (int)(rows.size() + pfs.size()) : 0)) {
                pool.release(shared);
                if (rows.empty() && pfs.empty()) {
                    fprintf(stderr, "generate_batch: prompt %d needs %d KV pages, the pool has %d\n", w.seq, need, kv_pages_);
                    exit(1);
                }
                if (!waiting.empty()) waiting.front() = std::move(w);
                return;
            }
            const bool again = !waiting.empty();
            if (again) waiting.pop_front();
            else       next++;
            Prefill f{Row{w.seq, len, 0, w.left, std::move(shared)}, 0};
            f.r.toks = std::move(w.toks);
            f.done = (int)f.r.pages.size() * KV_PAGE;
            for (int i = 0; i < need; i++) f.r.pages.push_back(pool.alloc());
            f.r.slot = free_slots.back();
            free_slots.pop_back();
            st.peak_pages = std::max(st.peak_pages, pool.held());
            st.cached_tokens += f.done;
            st.prefill_tokens += len - f.done;
            if (again) st.recompute_tokens += len - f.done;
            pfs.push_back(std::move(f));
        }
    };
    auto preempt_newest = [&]() {
        Row r;
        int done;
        if (!pfs.empty()) r = std::move(pfs.back().r), done = pfs.back().done, pfs.pop_back();
        else              r = std::move(rows.back()), done = r.pos, rows.pop_back();
        pool.publish(r.toks, r.pages, done / KV_PAGE);
        pool.release(r.pages);
        free_slots.push_back(r.slot);
        waiting.push_front({r.seq, std::move(r.toks), r.left});
        st.preemptions++;
    };
    // Every row needs a page for its position; then, while pages are free, it gets them up
    // to `lookahead` positions ahead so a decode run is not cut at each page boundary
    auto grow = [&]() {
        for (size_t b = 0; b < rows.size(); b++) {
            while ((int)rows[b].pages.size() * KV_PAGE <= rows[b].pos) {
                if (pool.available() > 0) { rows[b].pages.push_back(pool.alloc()); continue; }
                if (rows.size() == 1 && pfs.empty()) {
                    fprintf(stderr, "generate_batch: sequence %d needs more KV pages than the pool has (%d)\n",
                            rows[b].seq, kv_pages_);
                    exit(1);
                }
                const bool self = pfs.empty() && b + 1 == rows.size();
                preempt_newest();
                if (self) break;
            }
        }
        for (Row& r : rows)
            while (pool.available() > 0 && (int)r.pages.size() * KV_PAGE < r.pos + std::min(r.left, lookahead))
                r.pages.push_back(pool.alloc());
        st.peak_pages = std::max(st.peak_pages, pool.held());
    };
    auto pool_row = [](const Row& r, int pos) { return r.pages[pos / KV_PAGE] * KV_PAGE + pos % KV_PAGE; };

    std::vector<int> h_pos, h_tok, h_pages, h_slot, h_prow, h_out, h_seq, h_rs, h_sp;
    for (;;) {
        if (chunked) start_prefill();
        else         admit();
        if (lazy) grow();
        if (rows.empty() && pfs.empty()) {
            if (waiting.empty()) break;
            continue;
        }
        const int nb = (int)rows.size();

        if (!pfs.empty()) {
            auto t0 = std::chrono::high_resolution_clock::now();
            // Pieces in prompt order until the budget is spent; page table rows nb, nb + 1, ...
            std::vector<MixPiece> pieces;
            std::vector<int> fin;   // pfs index of each piece that ends its prompt, in order
            int T = nb;
            for (size_t i = 0; i < pfs.size() && T < budget_rows; i++) {
                const int len = (int)pfs[i].r.toks.size(), take = std::min(budget_rows - T, len - pfs[i].done);
                pieces.push_back({T, take, pfs[i].done + take,
                                  buf_.d_pages + (size_t)(nb + i) * page_stride_, pfs[i].done + take == len});
                if (pieces.back().last) fin.push_back((int)i);
                T += take;
            }
            h_tok.assign(T, 0); h_pos.assign(T, 0); h_prow.assign(T, 0);
            h_pages.assign((size_t)(nb + pieces.size()) * page_stride_, 0);
            for (size_t b = 0; b < nb + pieces.size(); b++) {
                const Row& r = (int)b < nb ? rows[b] : pfs[b - nb].r;
                std::copy(r.pages.begin(), r.pages.end(), h_pages.begin() + b * page_stride_);
            }
            for (int b = 0; b < nb; b++)
                h_tok[b] = rows[b].tok, h_pos[b] = rows[b].pos, h_prow[b] = pool_row(rows[b], rows[b].pos);
            for (size_t i = 0; i < pieces.size(); i++) {
                const Row& r = pfs[i].r;
                for (int j = 0; j < pieces[i].rows; j++) {
                    const int pos = pfs[i].done + j, row = pieces[i].row + j;
                    h_tok[row] = r.toks[pos], h_pos[row] = pos, h_prow[row] = pool_row(r, pos);
                }
            }
            CUDA_CHECK(cudaMemcpy(buf_.d_pages, h_pages.data(), h_pages.size() * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(buf_.d_mix_tok, h_tok.data(), T * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(buf_.d_mix_pos, h_pos.data(), T * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(buf_.d_mix_prow, h_prow.data(), T * sizeof(int), cudaMemcpyHostToDevice));
            if (nb) CUDA_CHECK(cudaMemcpy(buf_.d_pos, h_pos.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
            if (kv_quant_) {
                // Each row's page table row, and each page table row's KIVI4 residual slot
                const int np = nb + (int)pieces.size();
                h_seq.assign(T, 0); h_slot.assign(np, 0);
                for (int b = 0; b < nb; b++) h_seq[b] = b, h_slot[b] = rows[b].slot;
                for (size_t i = 0; i < pieces.size(); i++) {
                    h_slot[nb + i] = pfs[i].r.slot;
                    for (int j = 0; j < pieces[i].rows; j++) h_seq[pieces[i].row + j] = nb + (int)i;
                }
                CUDA_CHECK(cudaMemcpy(buf_.d_mix_seq, h_seq.data(), T * sizeof(int), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(buf_.d_slot, h_slot.data(), np * sizeof(int), cudaMemcpyHostToDevice));
            }
            if (temperature_ > 0.0f) {
                // The rows that get logits: the decode rows, then the prompts this step finishes
                h_rs.clear(); h_sp.clear();
                for (int b = 0; b < nb; b++) h_rs.push_back(rows[b].seq), h_sp.push_back(rows[b].pos + 1);
                for (int f : fin) h_rs.push_back(pfs[f].r.seq), h_sp.push_back((int)pfs[f].r.toks.size());
                if (!h_rs.empty()) {
                    set_rows_seq(h_rs.data(), (int)h_rs.size());
                    CUDA_CHECK(cudaMemcpy(buf_.d_samp_pos, h_sp.data(), h_sp.size() * sizeof(int), cudaMemcpyHostToDevice));
                }
            }
            mixed_step(weights, nb, T, pieces);
            const int nl = nb + (int)fin.size();
            h_out.assign(nl, 0);
            if (nl) CUDA_CHECK(cudaMemcpyAsync(h_out.data(), buf_.d_mix_out, nl * sizeof(int), cudaMemcpyDeviceToHost,
                                               cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            st.mixed_steps++;
            st.steps++;
            st.row_steps += nb;

            for (int b = 0; b < nb; b++) {
                Row& r = rows[b];
                r.pos++;
                r.tok = h_out[b];
                r.toks.push_back(r.tok);
                r.left--;
                if (!on_token(r.seq, r.tok)) r.left = 0;
            }
            for (size_t i = 0; i < pieces.size(); i++) pfs[i].done += pieces[i].rows;
            for (size_t f = 0; f < fin.size(); f++) {
                Row& r = pfs[fin[f]].r;
                const int len = (int)r.toks.size();
                r.tok = h_out[nb + f];
                pool.publish(r.toks, r.pages, len / KV_PAGE);
                r.toks.push_back(r.tok);
                r.left--;
                if (!on_token(r.seq, r.tok)) r.left = 0;
                if (r.left == 0) pool.release(r.pages), free_slots.push_back(r.slot);
                else             rows.push_back(std::move(r));
            }
            for (size_t f = fin.size(); f-- > 0;) pfs.erase(pfs.begin() + fin[f]);
            std::vector<Row> keep;
            for (Row& r : rows) {
                if (r.left == 0) pool.release(r.pages), free_slots.push_back(r.slot);
                else             keep.push_back(std::move(r));
            }
            rows.swap(keep);
            st.mixed_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
            continue;
        }

        // Rows are packed 0..nb-1: rewrite every row's state
        h_pos.assign(nb, 0); h_tok.assign(nb, 0); h_slot.assign(nb, 0); h_pages.assign((size_t)nb * page_stride_, 0);
        for (int b = 0; b < nb; b++) {
            h_pos[b] = rows[b].pos;
            h_tok[b] = rows[b].tok;
            h_slot[b] = rows[b].slot;
            std::copy(rows[b].pages.begin(), rows[b].pages.end(), h_pages.begin() + (size_t)b * page_stride_);
        }
        CUDA_CHECK(cudaMemcpy(buf_.d_pos, h_pos.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(buf_.d_tok, h_tok.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(buf_.d_pages, h_pages.data(), h_pages.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (kv_quant_) CUDA_CHECK(cudaMemcpy(buf_.d_slot, h_slot.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
        if (temperature_ > 0.0f) {
            h_rs.assign(nb, 0);
            for (int b = 0; b < nb; b++) h_rs[b] = rows[b].seq;
            set_rows_seq(h_rs.data(), nb);
        }

        // Two deep, as in decode_greedy: the next step is enqueued before the previous
        // one's tokens are waited for. Stop enqueuing when a row ends; the steps already
        // enqueued still give tokens to the rows that go on.
        bool ended = false;
        auto deliver = [&](const int* t) {
            for (int b = 0; b < nb; b++) {
                Row& r = rows[b];
                if (r.left == 0) continue;
                r.pos++;
                r.tok = t[b];
                if (chunked) r.toks.push_back(r.tok);
                r.left--;
                if (!on_token(r.seq, r.tok)) r.left = 0;
                if (r.left == 0) ended = true;
            }
        };
        // Lazy pages: every row of the batch writes K/V each step, ended or not, so the run
        // stops before any row passes its last page
        int room = INT_MAX;
        if (lazy)
            for (const Row& r : rows) room = std::min(room, (int)r.pages.size() * KV_PAGE - r.pos);
        int launched = 0, waited = 0;
        while (!ended) {
            while (launched - waited < 2 && launched < room) {
                bool more = false;   // does a row need more tokens than the steps in flight give?
                for (const Row& r : rows) more |= r.left > launched - waited;
                if (!more) break;
                batch_launch(weights, launched++, nb);
            }
            if (waited == launched) break;
            deliver(batch_wait(waited++));
        }
        while (waited < launched) deliver(batch_wait(waited++));
        st.steps += launched;
        st.row_steps += launched * nb;

        // Free the ended rows' pages; the rest keep their order
        std::vector<Row> keep;
        for (Row& r : rows) {
            if (r.left == 0) pool.release(r.pages), free_slots.push_back(r.slot);
            else             keep.push_back(std::move(r));
        }
        rows.swap(keep);
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return st;
}

// ============================================================
//  Teacher-forced scoring
// ============================================================

// Row b: nll[b] += logsumexp(logits) - logits[target], target = targets[b·n + k]; the target
// becomes the row's next input token and its position advances. One block per row.
__global__ void score_step_kernel(const half* logits, int vocab, const int* targets, int n, int k,
                                  double* nll, int* d_tok, int* d_pos) {
    const int b = blockIdx.x;
    const half* x = logits + (size_t)b * vocab;
    __shared__ float red[32];
    auto block_reduce = [&](float v, bool is_max) {
        for (int o = 16; o > 0; o >>= 1) {
            const float w = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, w) : v + w;
        }
        if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
        __syncthreads();
        v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : (is_max ? -FLT_MAX : 0.0f);
        if (threadIdx.x < 32)
            for (int o = 16; o > 0; o >>= 1) {
                const float w = __shfl_xor_sync(0xffffffffu, v, o);
                v = is_max ? fmaxf(v, w) : v + w;
            }
        __syncthreads();
        if (threadIdx.x == 0) red[0] = v;
        __syncthreads();
        v = red[0];
        __syncthreads();
        return v;
    };
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) m = fmaxf(m, __half2float(x[i]));
    m = block_reduce(m, true);
    float s = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) s += __expf(__half2float(x[i]) - m);
    s = block_reduce(s, false);
    if (threadIdx.x == 0) {
        const int t = targets[(size_t)b * n + k];
        nll[b] += (double)(m + logf(s) - __half2float(x[t]));
        d_tok[b] = t;
        if (d_pos) d_pos[b]++;
    }
}

std::vector<double> LlamaInference::score_batch(const LlamaWeights& weights,
                                                const std::vector<std::vector<int>>& seqs, int n_score) {
    const int nb = (int)seqs.size();
    if (nb < 1 || nb > max_batch_ || !batch_supported()) {
        fprintf(stderr, "score_batch: 1..%d sequences on the fused decode path\n", max_batch_);
        exit(1);
    }
    std::vector<int> h_tgt((size_t)nb * n_score), h_pos(nb), h_pages((size_t)nb * page_stride_, 0);
    int next_page = 0;
    for (int b = 0; b < nb; b++) {
        const int len = (int)seqs[b].size(), prefix = len - n_score;
        if (prefix < 1 || len > max_seq_ || next_page + cdiv(len, KV_PAGE) > kv_pages_) {
            fprintf(stderr, "score_batch: sequence %d (%d tokens) doesn't fit\n", b, len);
            exit(1);
        }
        std::copy(seqs[b].begin() + prefix, seqs[b].end(), h_tgt.begin() + (size_t)b * n_score);
        h_pos[b] = prefix;
        for (int p = 0; p < cdiv(len, KV_PAGE); p++) h_pages[(size_t)b * page_stride_ + p] = next_page++;
    }
    int* d_tgt;
    double* d_nll;
    CUDA_CHECK(cudaMalloc(&d_tgt, h_tgt.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_nll, nb * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), h_tgt.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_nll, 0, nb * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(buf_.d_pages, h_pages.data(), h_pages.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (kv_quant_) {
        std::vector<int> slot(nb);
        for (int b = 0; b < nb; b++) slot[b] = b;
        CUDA_CHECK(cudaMemcpy(buf_.d_slot, slot.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
    }

    // Prefill each sequence's prefix; its last logits score the first target
    for (int b = 0; b < nb; b++) {
        set_tokens(seqs[b].data(), h_pos[b], 0);
        forward_impl(weights, h_pos[b], 0, nullptr, 1, buf_.d_pages + (size_t)b * page_stride_);
        score_step_kernel<<<1, 1024>>>(buf_.logits_half, LlamaConfig::vocab_size, d_tgt + (size_t)b * n_score,
                                       n_score, 0, d_nll + b, buf_.d_tok + b, nullptr);
    }
    // Then one batched step per remaining target: the input is the previous target
    CUDA_CHECK(cudaMemcpy(buf_.d_pos, h_pos.data(), nb * sizeof(int), cudaMemcpyHostToDevice));
    for (int k = 1; k < n_score; k++) {
        forward_impl(weights, 1, 0, buf_.d_pos, nb, buf_.d_pages);
        score_step_kernel<<<nb, 1024>>>(buf_.logits_half, LlamaConfig::vocab_size, d_tgt, n_score, k, d_nll,
                                        buf_.d_tok, buf_.d_pos);
    }
    std::vector<double> nll(nb);
    CUDA_CHECK(cudaMemcpy(nll.data(), d_nll, nb * sizeof(double), cudaMemcpyDeviceToHost));
    cudaFree(d_tgt);
    cudaFree(d_nll);
    return nll;
}



