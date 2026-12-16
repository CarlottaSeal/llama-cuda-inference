#pragma once

#include "model/llama_config.h"
#include "kernels/kernels.cuh"
#include "kernels/kv_quant.cuh"
#include <functional>
#include <vector>

// ============================================================
//  Llama Inference Engine
//
//  Manages GPU scratch buffers, KV cache, and runs the
//  full forward pass (prefill + decode).
//
//  Buffer layout (all FP16 unless noted):
//    hidden:     [max_seq, hidden_size]     — current hidden states
//    hidden2:    [max_seq, hidden_size]     — scratch for RMSNorm output
//    qkv:        [max_seq, qkv_dim]         — fused Q|K|V projection output
//    q:          [max_seq, q_dim]           — Q split out of qkv (K/V go
//                                             straight into the KV cache)
//    attn_out:   [max_seq, q_dim]           — attention output
//    gate:       [max_seq, intermediate]    — FFN activation silu(gate)·up
//    gate_up:    [max_seq, 2·intermediate]  — fused gate|up GEMM output (prefill only)
//    ffn_out:    [max_seq, hidden_size]     — FFN down output
//    logits_half:[vocab_size]               — FP16 logits, last token
//
//  KV Cache: per layer K and V, each a pool of [kv_pages, KV_PAGE, kv_dim], FP16.
//    A single-sequence run uses rows [0, max_seq) as one contiguous cache.
//    generate_batch gives each sequence its own pages, listed in its row of
//    the page table d_pages; prefill writes K/V to kv_stage_k/v (contiguous,
//    as the prefill kernels expect) and copies them into the pages per layer.
//
//  Quantized KV cache (set_kv_format, batch mode only): the pools are kv-cache-lab's
//    (kv_quant.cuh: [pages, kv_heads, 32, head_dim], FP16 / INT8 / FP8 / KIVI4) and so
//    is decode attention. A decode step's QKV GEMV writes the new K/V to kv_new rows,
//    append_kv quantizes them into the pages; a prefill appends its staging rows. A cached
//    prefix, or a chunked prompt's earlier pieces, are dequantized into the staging rows.
// ============================================================

struct InferenceBuffers {
    // Activation buffers
    half* hidden;       // [max_seq, hidden_size]
    half* hidden2;      // [max_seq, hidden_size]
    half* q;            // [max_seq, q_dim]
    half* qkv;          // [max_seq, qkv_dim] — fused Q|K|V projection output
    half* attn_out;     // [max_seq, q_dim]
    half* gate;         // [max_seq, intermediate_size] — silu(gate)·up, input to down_proj
    half* gate_up;      // [max_seq, 2*intermediate_size], interleaved gate/up groups
    half* ffn_out;      // [max_seq, hidden_size]
    half* logits_half;  // [vocab_size] — LM head output, last token only

    // KV Cache
    half* kv_cache_k[LlamaConfig::num_layers];  // each [kv_pages · KV_PAGE, kv_dim]
    half* kv_cache_v[LlamaConfig::num_layers];
    half* kv_stage_k;   // [max_seq, kv_dim] one layer's K/V during a paged prefill
    half* kv_stage_v;
    int* d_pages;       // [max_batch, page_stride] page table of the batched rows

    // Quantized KV cache (kv_quant_ only)
    PagedKV kvq[LlamaConfig::num_layers];
    half* kv_new_k;     // [max_batch, kv_dim] a decode step's new K/V, before append_kv
    half* kv_new_v;
    int* d_iota;        // [max_seq] 0, 1, 2, ...: decode rows' sequence ids, prefill positions
    int* d_zero;        // [max_seq] zeros: a prefill's sequence id (its own page list)
    int* d_lens;        // [max_batch] kv length of each row in the current step
    int* d_slot;        // [max_batch] KIVI4 residual slot of each row

    // Chunked prefill: a mixed step's rows (decode rows, then the chunk)
    int* d_mix_tok;     // [max_seq] input token of each row
    int* d_mix_pos;     // [max_seq] its position
    int* d_mix_prow;    // [max_seq] the pool row its K/V go to
    int* d_mix_out;     // [max_batch] next token of the rows that get logits
    int* d_mix_seq;     // [max_seq] quantized cache: page table row of each row
    half* kv_mix_k;     // [max_seq, kv_dim] quantized cache: each row's new K/V before append_kv
    half* kv_mix_v;

    // Token IDs on GPU
    int* token_ids;     // [max_seq]

    // Decode state on the GPU, so one captured decode step serves every position
    int* d_pos;         // [max_batch] position of the token the next decode step consumes
    int* d_argmax;      // [max_batch] sample_greedy result
    int* d_tok;         // [max_batch] batched decode: each row's current token
    int* d_rseq;        // [max_batch] sampling: sequence id of each row
    int* d_samp_pos;    // [max_batch] sampling: position of the token drawn (calls without d_pos)
    unsigned long long* d_argmax_partial;  // [max_batch, ARGMAX_BLOCKS] per-block argmax keys
    unsigned* d_argmax_count;              // [max_batch] blocks done; the last one resets it
};

class LlamaInference {
public:
    // Allocate all GPU buffers: up to max_batch (<= MAX_DECODE_BATCH) rows per batched step,
    // and a KV pool of kv_pages pages (default: max_batch · max_seq_len positions)
    bool init(int max_seq_len = LlamaConfig::max_seq_len, int max_batch = 1, int kv_pages = 0);

    // Free all GPU buffers
    void cleanup();

    // Run forward pass on token sequence
    // Returns logits for the last token (on GPU)
    // seq_len: number of tokens in this pass
    // start_pos: position offset (0 for prefill, past_len for decode)
    void forward(const LlamaWeights& weights, int seq_len, int start_pos);

    // The next token from the last logits row: argmax, or with sampling on, drawn for the
    // token at position pos of sequence seq (the draw depends only on seed, seq and pos)
    int sample_next(int pos, int seq = 0);

    // Sampling for every next token, here and in generate_batch / decode_lookup: temperature
    // 0 is greedy (argmax); otherwise softmax(logits / temperature) cut to the smallest top
    // set with mass >= top_p. Captured decode steps are captured again on next use.
    void set_sampling(float temperature, float top_p, unsigned long long seed);
    // Sequence id of each batched row, for the draws (default 0)
    void set_rows_seq(const int* seq, int nb);

    // Copy token IDs to GPU
    void set_tokens(const int* ids, int count, int offset = 0);

    // Get current KV cache length
    int kv_len() const { return kv_len_; }

    // Pages in the KV pool
    int kv_pages() const { return kv_pages_; }

    // Before init: keep the KV cache as kv-cache-lab's paged pools of this type and use its
    // decode attention (generate_batch only). Without it the cache is the engine's own FP16.
    void set_kv_format(KvType t) { kv_quant_ = true; kv_type_ = t; }
    bool kv_quant() const { return kv_quant_; }
    double kv_cache_mb() const { return kv_cache_bytes_ / (1024.0 * 1024.0); }

    // Chunked prefill in generate_batch: a prompt is prefilled in pieces, each in one step
    // with the decoding rows, at most `tokens` rows per step (0 = whole prompts, alone)
    void set_prefill_chunk(int tokens) { chunk_ = tokens; }
    // With chunked prefill: a sequence gets KV pages as it grows instead of its whole
    // budget up front; when the pool runs dry the newest sequence is preempted and
    // recomputed later
    void set_lazy_pages(bool on) { lazy_pages_ = on; }
    // Quantized cache: prefill attention over a cached prefix or earlier pieces reads their
    // pages directly instead of dequantizing them into the FP16 staging rows first
    void set_direct_prefill(bool on) { direct_prefill_ = on; }

    // Use flash attention instead of naive
    void set_use_flash(bool use_flash) { use_flash_ = use_flash; }

    // Use wmma GEMM instead of tiled
    void set_use_wmma(bool use_wmma) { use_wmma_ = use_wmma; }

    // Replay decode steps from a CUDA Graph (default) instead of launching each kernel
    void set_use_graph(bool use_graph) { use_graph_ = use_graph; }

    // Capture the decode-step graph now (otherwise the first decode_greedy does it).
    // Returns false when graphs are off or this configuration can't use them.
    bool prepare_decode_graph(const LlamaWeights& weights) { return use_graph_ && graph_decode_ready(weights); }

    // Greedy decode. first_token sits at position pos (already sampled from the prefill
    // logits). Runs max_steps single-token forwards; forward k consumes the token at
    // pos + k and produces the token at pos + k + 1, which is passed to on_token for
    // k + 1 < max_steps. Stops early when on_token returns false. With graphs, the host
    // runs one step behind the GPU, so one extra forward may run after a stop.
    // Returns the number of forwards run.
    template <typename OnToken>
    int decode_greedy(const LlamaWeights& weights, int first_token, int pos, int max_steps, OnToken on_token);

    // Continuous batching: greedy-decodes every prompt, up to max_rows (<= max_batch) at a
    // time. A prompt is admitted when a row and KV pages for its prompt + max_new tokens are
    // free; it is prefilled alone, then decodes in the batched step with the other rows (each
    // weight read once per step for all of them). When a sequence ends its pages go back to
    // the pool and the next prompt takes its row. on_token(i, token) gets prompt i's tokens
    // in order, the first from its prefill; returning false ends that sequence, which also
    // ends after max_new[i] tokens. Every sequence gets the tokens it would get decoded alone.
    // refill = false is static batching for comparison: prompts are admitted only once
    // every row has ended. With prefix_cache, a prompt's full KV pages stay cached after it
    // ends, and a later prompt with the same leading tokens shares them and prefills only
    // the rest (see PagePool in inference.cu).
    struct BatchStats {
        int steps = 0;          // batched steps run
        int row_steps = 0;      // sum over steps of the rows in the step
        int peak_pages = 0;     // most KV pages held by sequences at once
        int prefill_tokens = 0; // prompt tokens prefilled
        int cached_tokens = 0;  // prompt tokens whose K/V came from cached pages
        double prefill_ms = 0;  // host time in admissions (prefill + first token)
        int mixed_steps = 0;    // chunked prefill: steps that carried a prompt chunk
        double mixed_ms = 0;    // host time in those steps
        int preemptions = 0;    // lazy pages: sequences sent back to the queue
        int recompute_tokens = 0; // lazy pages: tokens prefilled again after preemption
    };
    // Greedy decode with prompt-lookup drafts (needs init max_batch > k). context holds the
    // prompt and the first token, which sits at position context.size() - 1. Each step looks
    // for the latest earlier occurrence of the context's last n tokens (n = ngram down to 1),
    // takes up to k tokens that followed it as drafts, and checks them in one batched decode
    // step: row b consumes token b at position pos + b, so draft b is right if row b - 1
    // predicted it. The rows see each other's K/V (all are written before attention), and a
    // batched step is batch-invariant, so the tokens are the ones plain greedy decode gives.
    // on_token gets up to max_new tokens after the first; returning false stops.
    struct LookupStats {
        int steps = 0;      // verify steps run
        int drafted = 0;    // draft tokens checked
        int accepted = 0;   // draft tokens that were right
    };
    LookupStats decode_lookup(const LlamaWeights& weights, std::vector<int> context, int max_new, int k, int ngram,
                              const std::function<bool(int)>& on_token);

    BatchStats generate_batch(const LlamaWeights& weights, const std::vector<std::vector<int>>& prompts,
                              const std::vector<int>& max_new, int max_rows,
                              const std::function<bool(int, int)>& on_token, bool refill = true,
                              bool prefix_cache = true);
    bool prepare_batch_graph(const LlamaWeights& weights, int nb) { return use_graph_ && batch_graph_ready(weights, nb); }

    // Teacher-forced scoring: each of the (<= max_batch) sequences is prefilled up to its
    // last n_score tokens, which are then fed one per batched decode step, as decode would
    // see them. Returns the summed negative log-likelihood of those n_score tokens per
    // sequence (natural log, from the FP16 logits).
    std::vector<double> score_batch(const LlamaWeights& weights, const std::vector<std::vector<int>>& seqs,
                                    int n_score);

private:
    InferenceBuffers buf_{};
    int max_seq_ = 0;
    int max_batch_ = 1;
    int kv_pages_ = 0;
    int page_stride_ = 0;          // page table entries per row: pages of a max_seq sequence
    int kv_len_ = 0;
    int chunk_ = 0;
    bool lazy_pages_ = false;
    bool direct_prefill_ = false;
    float temperature_ = 0.0f, top_p_ = 1.0f;
    unsigned long long seed_ = 0;
    bool kv_quant_ = false;
    KvType kv_type_ = KvType::FP16;
    size_t kv_cache_bytes_ = 0;
    bool use_flash_ = true;
    bool use_wmma_ = true;
    bool use_graph_ = true;

    // Decode-step graph (captured on first use) and the host side of its pipeline
    void* graph_exec_ = nullptr;   // cudaGraphExec_t
    const LlamaWeights* graph_weights_ = nullptr;
    int* h_tokens_ = nullptr;      // pinned [2]
    void* events_[2] = {};         // cudaEvent_t

    // Batched decode: one graph per batch size
    void* batch_exec_[MAX_DECODE_BATCH + 1] = {};
    const LlamaWeights* batch_weights_[MAX_DECODE_BATCH + 1] = {};
    int* h_batch_ = nullptr;       // pinned [2, MAX_DECODE_BATCH] step outputs

    // Internal: GEMM dispatch (picks wmma or tiled based on config)
    void gemm(half* C, const half* A, const half* B, int M, int N, int K);

    void launch_argmax(int* result, int* token_ids, int* d_pos, int max_seq, int nb = 1, int* next = nullptr);

    // Forward pass body. With d_pos set (decode, seq_len 1) every position-dependent
    // argument is read from the device, so the launches can be captured once.
    // pages (device) switches the KV cache to the paged pool: with d_pos, a batched decode
    // step of nb rows (tokens from d_tok, page table rows 0..nb-1 at pages); without, a
    // prefill of one sequence whose page list is pages.
    void forward_impl(const LlamaWeights& weights, int seq_len, int start_pos, const int* d_pos,
                      int nb = 1, const int* pages = nullptr);
    bool batch_supported() const;
    void batch_step(const LlamaWeights& weights, int nb);
    struct MixPiece {
        int row, rows;       // the piece's first row in the step, and its row count
        int kv_end;          // its prompt's cache length after this piece
        const int* pages;    // its prompt's page table row (device)
        bool last;           // the piece ends its prompt: its last row gets logits
    };
    void mixed_step(const LlamaWeights& weights, int nb, int rows, const std::vector<MixPiece>& pieces);

    // Graph-mode decode helpers (non-template parts of decode_greedy)
    bool graph_decode_ready(const LlamaWeights& weights);
    void graph_decode_start(int first_token, int pos);
    void graph_decode_launch(int k, int pos, bool copy_out);
    int  graph_decode_wait(int k);
    void graph_decode_finish(int pos, int steps);

    bool batch_graph_ready(const LlamaWeights& weights, int nb);
    void batch_launch(const LlamaWeights& weights, int k, int nb);
    const int* batch_wait(int k);
};

template <typename OnToken>
int LlamaInference::decode_greedy(const LlamaWeights& weights, int first_token, int pos,
                                  int max_steps, OnToken on_token) {
    if (max_steps <= 0) return 0;
    if (!use_graph_ || !graph_decode_ready(weights)) {
        // Eager path: one launch per kernel, a host round trip per token
        int token = first_token;
        for (int k = 0; k < max_steps; k++) {
            set_tokens(&token, 1, pos + k);
            forward(weights, 1, pos + k);
            token = sample_next(pos + k + 1);
            if (k + 1 < max_steps && !on_token(token)) return k + 1;
        }
        return max_steps;
    }

    // Graph path, two deep: step k is enqueued before waiting for step k-1's token,
    // so the GPU never idles on the host. Step k's token exists only if pos + k + 1 is
    // still inside the token buffer.
    graph_decode_start(first_token, pos);
    auto wanted = [&](int k) { return k + 1 < max_steps && pos + k + 1 < max_seq_; };
    // The last step's token is never wanted (k + 1 == max_steps), so every wanted token
    // is collected inside the loop, one iteration after its step was enqueued.
    int k = 0;
    for (; k < max_steps; k++) {
        graph_decode_launch(k, pos, wanted(k));
        if (k > 0 && wanted(k - 1) && !on_token(graph_decode_wait(k - 1))) { k++; break; }
    }
    graph_decode_finish(pos, k);
    return k;
}
