// Quantized paged KV cache and its decode attention, from kv-cache-lab
// (github.com/CarlottaSeal/kv-cache-lab, include/attn.cuh), unchanged, plus dequant_kv at the end.

#pragma once

#include <cuda_fp16.h>

// Paged KV cache: the K and V pools are [pages, kv_heads, PAGE, head_dim]. Sequence b's
// position p is in page pages[b * page_stride + p / PAGE], row p % PAGE.
constexpr int PAGE = 32;

// INT8 and FP8 (E4M3) store one FP32 scale per token per head, [pages, kv_heads, PAGE]:
// x ≈ q · scale with scale = amax / 127 (INT8) or amax / 448 (FP8), round to nearest even.
//
// KIVI4: 4-bit asymmetric, x ≈ q · s + m with q in 0..15, s = (max - min) / 15 and m = min,
// both stored as FP16 (q is computed from the FP16 values). Two values per byte, the even dim
// in the low nibble.
//   K per channel over each full page: k_scale [pages, kv_heads, 2, head_dim], the s row then
//     the m row. A sequence's last, partial page stays FP16 in k_res [batch, kv_heads, PAGE,
//     head_dim]; it's quantized when its 32nd token is appended.
//   V per token: v_scale [pages, kv_heads, PAGE] of (s, m) half pairs.
enum class KvType { FP16, INT8, FP8, KIVI4 };

// Bytes of K (or V) per 2 values
inline int kv_pair_bytes(KvType t) { return t == KvType::FP16 ? 4 : t == KvType::KIVI4 ? 1 : 2; }
inline const char* kv_name(KvType t) {
    return t == KvType::FP16 ? "fp16" : t == KvType::INT8 ? "int8" : t == KvType::FP8 ? "fp8" : "kivi4";
}

struct PagedKV {
    void* k;
    void* v;
    void* k_scale;       // quantized types only, float (INT8 / FP8) or half (KIVI4)
    void* v_scale;
    const int* pages;    // [batch, page_stride]
    int page_stride;
    const int* lens;     // [batch] context length of each sequence
    int kv_heads;
    int head_dim;        // 64 or 128
    KvType type;
    int gqa = 4;         // Q heads per KV head: 4, 8 or 16
    half* k_res = nullptr;          // KIVI4 only
    const int* res_slot = nullptr;  // KIVI4: k_res slot of sequence b, [batch] (default b)
};

// Decode attention, one query token per sequence: q [batch, kv_heads·gqa, head_dim] FP16,
// out the same shape. max_len bounds lens[] and sizes the grid. scale multiplies q·k.
// tensor_cores: S and P·V as mma.sync with the Q heads of a KV head as M; false runs the
// CUDA-core kernel (FMAs), kept for comparison. KIVI4 has only the tensor-core kernel.
void decode_attn(half* out, const half* q, const PagedKV& kv, int batch, int max_len, float scale,
                 bool tensor_cores = true);

// Allocates the split workspace for up to this shape now, so later calls (e.g. inside a CUDA
// Graph capture) don't have to
void decode_attn_reserve(int batch, int kv_heads, int gqa, int max_len);

// The split count the launcher picks for this shape (for reports)
int decode_attn_splits(int batch, int kv_heads, int max_len);

// Writes n new tokens into the cache, quantizing for INT8/FP8: k_new, v_new [n, kv_heads, head_dim];
// token i goes to sequence seq[i] at position pos[i] (its page must already be in the table).
// KIVI4 also needs each sequence's tokens in one call to be contiguous and in position order
// (a prefill chunk or one decode token), with every earlier position appended before.
void append_kv(const PagedKV& kv, const half* k_new, const half* v_new, const int* seq, const int* pos, int n);

// Engine addition: positions [0, n) of page table row `row`, dequantized to FP16 rows
// [n, kv_heads, head_dim] in k_out / v_out. appended is how many positions the row has had
// appended (KIVI4: K of positions past its last full page is read from the residual).
void dequant_kv(half* k_out, half* v_out, const PagedKV& kv, int row, int n, int appended);
