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
#include "kernels/kernels.cuh"
#include "utils/cuda_utils.cuh"

#include <cstdio>
#include <cstring>
#include <cfloat>
#include <cmath>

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
// Batched decode: blockIdx.y is the sequence, with its own logits row, token row
// (max_seq apart), position and counter; next[b] (if set) gets a copy of the winner.
__global__ void __launch_bounds__(ARGMAX_THREADS)
argmax_kernel(const half* logits, int n, unsigned long long* partial, unsigned* counter,
              int* result, int* token_ids, int* d_pos, int max_seq, int* next) {
    const int b = blockIdx.y;
    logits += (size_t)b * n;
    partial += b * gridDim.x;
    counter += b;
    if (d_pos) { d_pos += b; token_ids += (size_t)b * max_seq; }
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
            if (p + 1 < max_seq) token_ids[p + 1] = idx;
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

// ============================================================
//  Buffer allocation / cleanup
// ============================================================

bool LlamaInference::init(int max_seq_len, int max_batch) {
    using C = LlamaConfig;
    if (max_batch < 1 || max_batch > MAX_DECODE_BATCH) {
        fprintf(stderr, "init: max_batch must be 1..%d\n", MAX_DECODE_BATCH);
        return false;
    }
    max_seq_ = max_seq_len;
    max_batch_ = max_batch;
    slot_stride_ = (size_t)max_seq_ * C::kv_dim;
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
    alloc_i(&buf_.token_ids, (size_t)max_batch_ * max_seq_, "token_ids");
    alloc_i(&buf_.d_pos, max_batch_, "d_pos");
    alloc_i(&buf_.d_argmax, max_batch_, "d_argmax");
    alloc_i(&buf_.d_next, max_batch_, "d_next");
    CUDA_CHECK(cudaMalloc(&buf_.d_argmax_partial, (size_t)max_batch_ * ARGMAX_BLOCKS * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&buf_.d_argmax_count, max_batch_ * sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(buf_.d_argmax_count, 0, max_batch_ * sizeof(unsigned)));

    // KV Cache: per-layer K and V tensors, one max_seq slot per sequence
    for (int l = 0; l < C::num_layers; l++) {
        alloc(&buf_.kv_cache_k[l], max_batch_ * slot_stride_, "kv_cache_k");
        alloc(&buf_.kv_cache_v[l], max_batch_ * slot_stride_, "kv_cache_v");
    }

    printf("Inference buffers allocated: %.1f MB\n", total / (1024.0 * 1024.0));
    printf("  KV cache: %.1f MB (%d x %d tokens)\n",
           (size_t)C::num_layers * 2 * max_batch_ * slot_stride_ * sizeof(half) / (1024.0 * 1024.0),
           max_batch_, max_seq_);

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
    free_ptr(buf_.d_next);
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
    }
}

// ============================================================
//  Token input
// ============================================================

void LlamaInference::set_tokens(const int* ids, int count, int offset, int slot) {
    CUDA_CHECK(cudaMemcpy(buf_.token_ids + (size_t)slot * max_seq_ + offset, ids,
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

void LlamaInference::forward(const LlamaWeights& weights, int seq_len, int start_pos, int slot) {
    forward_impl(weights, seq_len, start_pos, nullptr, slot);
    kv_len_ = start_pos + seq_len;
}

void LlamaInference::forward_impl(const LlamaWeights& weights, int seq_len, int start_pos,
                                  const int* d_pos, int slot, int nb) {
    using C = LlamaConfig;
    const size_t slot0 = (size_t)slot * slot_stride_;
    auto kv_k = [&](int l) { return buf_.kv_cache_k[l] + slot0; };
    auto kv_v = [&](int l) { return buf_.kv_cache_v[l] + slot0; };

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
    int* tokens = buf_.token_ids + (size_t)slot * max_seq_;
    if (nb > 1)
        launch_embedding(buf_.hidden, weights.embedding, tokens, nb, C::hidden_size, d_pos, max_seq_);
    else
        launch_embedding(buf_.hidden, weights.embedding, d_pos ? tokens : tokens + start_pos, seq_len,
                         C::hidden_size, d_pos);

    // ---- Step 2: Transformer layers ----
    for (int l = 0; l < C::num_layers; l++) {
        const auto& layer = weights.layers[l];

        // ========== Attention Block ==========

        const RopeScaling rope_scaling{C::rope_factor, C::rope_low_freq_factor,
                                       C::rope_high_freq_factor, C::rope_original_max_pos};
        if (fused) {
            // 2a–d. One GEMV: RMSNorm in its prologue; the split and RoPE in its
            //       epilogue, Q → q, K/V → the cache rows at the position
            QkvRopeArgs qa{buf_.q, kv_k(l), kv_v(l), d_pos, start_pos,
                           C::q_dim, C::kv_dim, C::head_dim, C::rope_theta, rope_scaling, slot_stride_};
            launch_gemv_qkv_rope(buf_.hidden, layer.qkv_proj, C::hidden_size, qa,
                                 layer.attn_norm, C::rms_norm_eps, nb);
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

        if (d_pos) {
            // graph_decode_ready() checked flash_decode_supported
            launch_flash_decode_dev(
                buf_.attn_out, buf_.q,
                kv_k(l), kv_v(l),
                d_pos, max_seq_, C::num_q_heads, C::num_kv_heads, C::head_dim, scale,
                nb, slot_stride_);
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
//  Greedy sampling: argmax over logits
// ============================================================

void LlamaInference::launch_argmax(int* result, int* token_ids, int* d_pos, int max_seq, int nb, int* next) {
    argmax_kernel<<<dim3(ARGMAX_BLOCKS, nb), ARGMAX_THREADS>>>(buf_.logits_half, LlamaConfig::vocab_size,
                                                               buf_.d_argmax_partial, buf_.d_argmax_count,
                                                               result, token_ids, d_pos, max_seq, next);
}

int LlamaInference::sample_greedy(int seq_len) {
    (void)seq_len;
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
//  Batched decode
//
//  nb sequences, each in its own KV slot and token row, step
//  together: one forward over nb rows (the GEMVs read each weight
//  once for all rows) and a per-sequence argmax that advances each
//  d_pos[b] and also writes the token to d_next[b], so the host
//  copies one small array per step. One graph per batch size.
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
    forward_impl(weights, 1, 0, buf_.d_pos, 0, nb);
    launch_argmax(nullptr, buf_.token_ids, buf_.d_pos, max_seq_, nb, buf_.d_next);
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

void LlamaInference::batch_start(const LlamaWeights& weights, const int* first_tokens, const int* pos, int nb) {
    if (nb < 1 || nb > max_batch_ || !batch_supported()) {
        fprintf(stderr, "decode_batch: nb must be 1..%d (init max_batch) on the fused decode path\n", max_batch_);
        exit(1);
    }
    if (use_graph_) batch_graph_ready(weights, nb);
    if (!h_batch_) CUDA_CHECK(cudaMallocHost(&h_batch_, 4 * MAX_DECODE_BATCH * sizeof(int)));
    for (auto& e : events_)
        if (!e) { cudaEvent_t ev; CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); e = ev; }
    cudaStream_t s = cudaStreamPerThread;
    int* h_pos = h_batch_ + 2 * MAX_DECODE_BATCH;
    int* h_first = h_pos + MAX_DECODE_BATCH;
    for (int b = 0; b < nb; b++) { h_pos[b] = pos[b]; h_first[b] = first_tokens[b]; }
    for (int b = 0; b < nb; b++)
        CUDA_CHECK(cudaMemcpyAsync(buf_.token_ids + (size_t)b * max_seq_ + pos[b], &h_first[b], sizeof(int),
                                   cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(buf_.d_pos, h_pos, nb * sizeof(int), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
}

void LlamaInference::batch_launch(const LlamaWeights& weights, int k, int nb, bool copy_out) {
    cudaStream_t s = cudaStreamPerThread;
    if (use_graph_ && batch_exec_[nb]) CUDA_CHECK(cudaGraphLaunch((cudaGraphExec_t)batch_exec_[nb], s));
    else                               batch_step(weights, nb);
    if (copy_out) {
        // d_next is rewritten by step k + 1, which is enqueued after this copy
        CUDA_CHECK(cudaMemcpyAsync(h_batch_ + (k & 1) * MAX_DECODE_BATCH, buf_.d_next, nb * sizeof(int),
                                   cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord((cudaEvent_t)events_[k & 1], s));
    }
}

const int* LlamaInference::batch_wait(int k) {
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)events_[k & 1]));
    return h_batch_ + (k & 1) * MAX_DECODE_BATCH;
}

void LlamaInference::batch_finish() {
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// ============================================================
//  Top-p sampling (placeholder — greedy first)
// ============================================================

int LlamaInference::sample_top_p(int seq_len, float temperature, float top_p) {
    // TODO: implement proper top-p sampling
    // For now, just use greedy
    return sample_greedy(seq_len);
}
