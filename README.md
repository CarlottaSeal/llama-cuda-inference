# llama-cuda-inference

A CUDA inference engine for Llama 3.2 1B with **hand-written GPU kernels**. No cuBLAS, no cuDNN, no frameworks — every kernel from scratch.

```
$ ./llama_inference ./models/Llama-3.2-1B "The capital of France is" 32
...
The capital of France is Paris. It is the most populous city in France and the country’s
capital and largest city. Paris is the most populous urban area in the European Union and the
```

**Status:** runs the official `meta-llama/Llama-3.2-1B` checkpoint end to end. Greedy output
matches HF `transformers` token for token on the prompts checked (see [Correctness](#correctness)).
Every kernel is also unit-tested against a CPU reference (24 tests), and the forward pass runs
clean under `compute-sanitizer`. Decode runs at ~273 tok/s at 128 tokens and ~254 tok/s for 200
tokens after an 1802-token prompt. A split-KV decode attention kernel keeps long contexts from slowing it down. It started at ~14.6:
transposing weights at load time brought it to ~51, a dedicated M=1 GEMV to ~200, fusing
Q/K/V into one projection added ~6%, fusing gate/up another ~2%, and replaying each decode step
from a CUDA Graph ~10% (~273 tok/s at 128 tokens). Folding the argmax, RMSNorm, residual adds,
QKV split and RoPE into fewer kernels (197 → 83 per step) added another ~7% (~276 tok/s over
1000 tokens), and a parallel split merge in decode attention ~3% more (~283 tok/s). The large
decode projections stream weights at 92–95% of DRAM bandwidth. Prefill attention runs on Tensor
Cores (a port of the author's FlashAttention-lite
v5), and the projections use a block-tiled `mma.sync` GEMM at 70–78 TFLOPS, so a 2K-token prefill
takes ~53 ms, down from ~715 ms; see [Performance](#performance). Up to 8 prompts can also
decode as one batch, each weight read once per step for all of them: 8 sequences produce ~1770
tok/s together (6.3× one sequence), and each one's output is identical to running it alone; see
[Batched decode](#batched-decode). The KV cache is paged and batch mode is continuous: a
finished sequence's row and pages go to the next prompt, 1.43× the throughput of static batches
on a workload with mixed output lengths; see
[Paged KV cache and continuous batching](#paged-kv-cache-and-continuous-batching). Prompts that
start with the same tokens share their cached KV pages and prefill only the rest; see
[Prefix caching](#prefix-caching). Contexts run to 32K and beyond, and the KV cache can be stored
as INT8, FP8 or 4-bit (KIVI) with the decode attention kernels from
[kv-cache-lab](https://github.com/CarlottaSeal/kv-cache-lab): at 8 rows × 32K, INT8 decodes 1.51×
and KIVI4 1.89× faster than FP16, for +0.06% and +1.0% perplexity; see
[Quantized KV cache](#quantized-kv-cache). With chunked prefill a new prompt is prefilled in
pieces inside the decode steps, so a long prompt no longer stops the other rows: on a mixed
workload the longest gap between two tokens of a sequence drops from ~540 to ~13 ms, at 3–5% more
throughput; see [Chunked prefill](#chunked-prefill). KV pages can also be taken as a sequence
grows, with the newest sequence preempted and recomputed when the pool runs out: 17–27% more
throughput on a constrained pool; see [Lazy KV pages and preemption](#lazy-kv-pages-and-preemption).
A single sequence can decode several tokens per step with drafts looked up in its own context,
verified in one batched step and identical to plain greedy decode: up to 4× on text that copies
its context; see [Prompt-lookup decoding](#prompt-lookup-decoding). The quantized cache works
with chunked prefill and prefix caching too; see
[Chunked prefill and prefix caching on the quantized cache](#chunked-prefill-and-prefix-caching-on-the-quantized-cache).
Temperature and top-p sampling draw each token from a hash of (seed, sequence, position), so a
sequence samples the same text alone, in a batch or with lookup drafts, for ~4% of step time;
see [Sampling](#sampling).

## Architecture

```
Token IDs ──► Embedding Lookup ──► hidden[seq, 2048]
                                       │
              ┌────────────────────────┘
              │        ×16 Transformer Layers
              ▼
     ┌─── RMSNorm ───► QKV Proj (one GEMM) ──► split ─┬─ Q ──► RoPE ──┐
     │                                                ├─ K ──► KV Cache ──► RoPE (in place) ──►├─► Attention ──► O Proj ──► + residual
     │                                                └─ V ──► KV Cache ─────────────────────┘
     │
     └─── RMSNorm ───► Gate|Up Proj (one GEMM/GEMV) ──► SiLU×Mul ──► Down Proj ──► + residual
                                   │
              ┌────────────────────┘
              ▼
         Final RMSNorm ──► LM Head (GEMM) ──► Argmax / Sample ──► Token
```

## Kernels

Every kernel is written from first principles. Three optimization levels for GEMM and two for Attention let you trace the path from naive to hardware-optimal.

| Kernel | File | Strategy | Key Technique |
|--------|------|----------|---------------|
| **Embedding** | `embedding.cu` | 1 thread per element | Coalesced lookup from [vocab, hidden] table |
| **Residual Add** | `residual.cu` | 1 thread per element | In-place a += b, vectorizable |
| **SiLU×Mul** | `silu.cu` | 1 thread per element | Fused σ(x)·x·y, FP32 intermediate; prefill reads the interleaved gate/up GEMM output (decode folds it into the GEMV) |
| **RMSNorm** | `rmsnorm.cu` | 1 block per row | Warp shuffle `__shfl_xor_sync` → block reduce via shmem |
| **Softmax** | `softmax.cu` | 1 block per row | 3-pass: max → exp+sum → normalize; numerically stable |
| **RoPE** | `rope.cu` | 1 thread per dim pair | HF rotate_half pairing (i, i+d/2), Llama 3 frequency scaling |
| **GEMM Naive** | `gemm.cu` | 1 thread per output | O(MNK) global loads — the baseline |
| **GEMM Tiled** | `gemm.cu` | 32×32 shmem tiles | 32× fewer global memory loads, collaborative loading |
| **GEMM wmma** | `gemm.cu` | Tensor Core 16×16×16 | `nvcuda::wmma` fragments, 4×4 warp grid, FP16→FP32 accumulate (fallback for shapes the mma GEMM can't take) |
| **GEMM mma.sync** | `gemm.cu` | 128×128 tile per block, 64×32 per warp | 3-stage cp.async pipeline, XOR-swizzled shmem, `ldmatrix` (+`.trans` for B), `mma.sync` m16n8k16, stream-K tail (prefill) |
| **Decode GEMV** | `gemm.cu` | 64 columns per block, split-K | 128-bit weight loads, block reduce, last-block split-K reduction (one launch, deterministic) |
| **Attention Naive** | `attention.cu` | Materialize S matrix | 3-pass (QK^T → causal mask + softmax → SV), shmem for scores |
| **Flash Attention** | `attention.cu` | Online softmax over KV tiles | KV tiles of 32, running (m, l, O) — O(head_dim) memory per block (prefill) |
| **Split-KV decode attention** | `attention.cu` | (KV head, KV chunk) per warp | All 4 GQA Q heads per K/V read, 128-bit K rows, last-block merge of (m, l, O) (decode) |
| **Tensor Core prefill attention** | `attention.cu` | 64 query rows per block, 16 per warp | `mma.sync` m16n8k16, S/P/O in registers, cp.async double-buffered K/V, XOR-swizzled shmem + `ldmatrix`, causal tile skip (prefill); K/V source is a template: FP16 cache by cp.async, or quantized pages copied raw and dequantized in shared memory |
| **Sampling** | `sample.cu` | 1 block of 1024 threads per row | Top-p threshold by bisection over the logits (no sort), token picked in index order through a block prefix scan, counter-based RNG |

### GEMM Optimization Path

The GEMM variants demonstrate a clear optimization progression:

**Naive** → Each thread computes one output element. `M×N` threads, each does `K` multiply-adds from global memory.
```
Thread (i,j): C[i,j] = Σ_k A[i,k] * B[k,j]    // K global loads each for A and B
```

**Tiled (Shared Memory)** → 32×32 thread blocks collaboratively load tiles of A and B into shared memory. Each element is loaded once from global memory and reused 32 times.
```
for tile in 0..K/32:
    sA[ty][tx] = A[row, tile*32+tx]     // one global load
    sB[ty][tx] = B[tile*32+ty, col]     // one global load
    __syncthreads()
    for k in 0..31:
        acc += sA[ty][k] * sB[k][tx]    // 32 shmem loads (fast!)
```

**wmma (Tensor Core)** → Hardware 16×16×16 matrix multiply-accumulate via `nvcuda::wmma`. Each warp owns a 16×16 output tile and issues one `mma_sync` per 16-wide K step. A 4×4 warp grid (16 warps = 512 threads per block) covers a 64×64 output tile.
```
wmma::load_matrix_sync(a_frag, A + ...);    // straight from global when the tile is full and aligned
wmma::load_matrix_sync(b_frag, sB + ...);   // otherwise via a zero-padded per-warp shmem tile
wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
```
Edge tiles (decode has M=1, and N/K need not be multiples of 16) take the staged path and a masked store, so the kernel is safe for any shape.

**mma.sync (block-tiled Tensor Core)** → The wmma kernel's warps share nothing: each reads its own fragments from global memory, so on a 2002-token prefill ncu showed L1/LSU ~90% busy, DRAM 2–37%, ~40% of stalls waiting on the MIO queue, and 13–15 TFLOPS. The prefill GEMM now stages tiles in shared memory and reuses them across the block:
```
block = 256 threads (2×4 warps) owns C[128×128]; warp owns 64×32 = 4×4 m16n8 tiles (64 FP32 acc/thread)
3-stage ring of A[128×32] + B[32×128] tiles (48 KB), filled with cp.async 16 B copies
per k-tile: wait for stage kt → __syncthreads → issue cp.async for kt+2 → 2 × (4 ldmatrix A, 2 ldmatrix.trans B, 16 mma)
```
B is stored row-major `[K, N]`, so `ldmatrix.trans` hands the MMA its column-major operand directly. Shared tiles are XOR-swizzled in 16-byte chunks (A: chunk ^ (row/2 % 4), B: chunk ^ (row % 8)), so each 8-row `ldmatrix` phase hits 8 different bank groups. Rows past M are zero-filled by cp.async and masked on store. It needs K % 32 == 0, N % 128 == 0 and 16-byte aligned pointers, which every Llama 3.2 1B prefill projection meets; anything else falls back to wmma. See [Prefill GEMM](#prefill-gemm) for numbers.

**GEMV (decode, M=1)** → With one token, every projection is `y[N] = x[K] × W[K,N]`, and each weight element is used exactly once. The job is to stream `W` at DRAM bandwidth, so no Tensor Cores and no reuse. `gemm()` sends every M=1 call (all decode projections, and the LM head in both prefill and decode) here, and everything else to the mma.sync GEMM (or wmma).
```
block = 256 threads, owns 64 columns
  lane → (row group = lane/8, column group = lane%8)
  each thread: uint4 load of W[k, n0 + 8·cg .. +8]   // 8 lanes = one 128 B line, a block covers 32 rows per step
  acc[8] += x[k] · w                                 // FP32
block reduce over the 32 row groups (8 KB shmem)
```
`k_proj`/`v_proj` have N=512, which is only 8 column blocks for 70 SMs. So K is also split across `gridDim.y` until the grid is about 4×SM blocks. Each block writes its 64 partial sums to a static workspace. The last block of a column range, found with an atomic counter, adds the partials in split order and writes FP16, then resets the counter. That keeps it to one launch with a fixed summation order. Two runs give bit-identical output, and the unit test checks that.

### Flash Attention

The Flash Attention kernel avoids materializing the full `[seq, kv_len]` score matrix, using **online softmax** with running statistics:

```
for each KV tile (size 32):
    s[j] = dot(Q, K[j]) * scale           // compute scores for tile
    apply causal mask                       // -inf for masked positions
    m_new = max(m, max(s))                 // running max
    α = exp(m - m_new)                     // rescale factor
    O = O * α + Σ_j exp(s[j] - m_new) * V[j]  // rescale + accumulate
    l = l * α + Σ_j exp(s[j] - m_new)     // running sum
    m = m_new
O = O / l                                  // final normalize
```

Memory usage: O(head_dim) per thread block vs O(kv_len) for naive — critical for long sequences.

One block handles one (query, head) pair, and K/V rows are read from global memory as each tile is processed rather than staged in shared memory, so this is the online-softmax half of FlashAttention without its SRAM tiling. It is now only the fallback for shapes the two kernels below don't support (head_dim ≠ 64, or a GQA ratio other than 4 at decode).

### Split-KV Decode Attention

At decode there is one query per head. The kernel above then has only 32 blocks, which walk the whole KV range serially. That cost grows linearly with context: 465 µs per layer at kv_len 2032 ([Context length](#context-length)). `flash_decode_kernel` is flash-decoding adapted to GQA:

```
grid = (kv_head, split), one warp per block; chunk = max(32, kv_len/64 rounded up to 32)
q·scale for the 4 Q heads of this KV head → shmem
for each 32-position tile in this block's chunk:
    lane l: K row (base+l), 8 × uint4 → s[h] = q_h·k for h = 0..3       // each K row read once for 4 heads
    per head: m, l, O rescaled with warp max/sum (online softmax)
    lane l owns dims 2l, 2l+1: for each position j: O_h += p_h[j] · V[j]  // p broadcast by shuffle
store (m, l, O) per Q head; the last block of this KV head (atomic counter)
    merges the splits in order: O = Σ e^(m_s−M) O_s / Σ e^(m_s−M) l_s
```

At kv_len 2048 that is 64 splits × 8 KV heads = 512 single-warp blocks, against 32 before. The merge is in-kernel and in fixed split order, the same scheme as the GEMV's split-K: one launch, bit-identical across runs (unit-tested with kv_len from 1 to 3000).

**Parallel merge.** At kv_len ~1900 the kernel took ~26 µs per layer, ~10% of a decode step, and
ncu showed 137 GB/s (15% of DRAM) with ~5.5 active warps per SM: latency, not bandwidth. Timing
it with the merge removed gave 7.6 µs, so ~18 µs was the last block reading the partials one
split at a time, each load waiting on the one before, four heads in a row. Now the lanes load
the (m, l) of all splits at once (two splits per lane) and take the max with a warp reduction,
and the O partials are loaded 8 splits × 4 heads at a time before being summed. The sums still
run in split order, and under graph replay only the splits that hold positions are read (the
grid is sized for 2048, and the empty ones are weighted by 0 anyway).

The first version of this was not bit-identical: in one of 20 test cases one output differed by
one FP16 ulp. The old serial loop had compiled `o += x * w` to an FMA; in the batched loop the
compiler did not contract it. With explicit `__fmaf_rn` the kernel output equals the old one bit
for bit on all 20 cases (kv_len 7 to 2048, eager and graph), and generated text is identical to
`902995e` for 200 tokens after the France prompt and after an 1807-token prompt, graph and eager.

| | Before | After |
|---|---|---|
| decode attention, kv_len ~1900 (nsys median per layer) | 25.6 µs | **12.8 µs** |
| decode attention, kv_len ≤ 156 | 7.9 µs | **5.4 µs** |
| decode, 1000 tokens (3 interleaved runs) | 273.5–276.9 tok/s | **282.2–285.2 tok/s** |
| decode, 200 tokens after 1807 (3 interleaved runs) | 244.0–253.5 tok/s | **251.5–277.6 tok/s** |

Batching 16 splits instead of 8 measured the same. 21/21 unit tests pass; `compute-sanitizer`
memcheck, racecheck and synccheck report 0 errors on a 40-token decode.

### Tensor Core Prefill Attention

`flash_prefill_kernel` is the author's FlashAttention-lite v5 (FA-2 structure on raw `mma.sync`), adapted to the inference engine:

```
grid = (ceil(seq_len/64), q_head), 128 threads = 4 warps, each warp owns 16 query rows
Q tile → shmem (cp.async) → registers via ldmatrix, kept for the whole loop
for each 64-position K/V tile, up to the block's last visible position:   // causal tile skip
    prefetch the next K/V tile into the other shmem stage (cp.async)
    S = Q Kᵀ        mma.sync m16n8k16, FP32 accumulators in registers
    mask col > pos or col ≥ kv_len → −inf; online softmax on registers (quad shuffles)
    O = O·α + P V   the S accumulators are repacked to FP16 as the A fragment, V via ldmatrix.trans
O / l → attn_out
```

What changed from FA-lite: a causal mask with per-row positions `start + i` and tile skip (a block stops at the last position its rows can see, so the causal triangle costs about half the full square); GQA (`kv_head = q_head / ratio`, read in place, no K/V duplication); a query offset `start = kv_len − seq_len` so chunked prefill into a non-empty cache works; and strided addressing, since Q is `[seq, q_heads·64]` and the cache is `[pos, kv_heads·64]` rather than contiguous `[B, H, N, D]`. Out-of-range rows load as zeros (cp.async src-size 0) and are not stored. Shared memory is 32 KB (two K/V stages, Q borrowing stage 1 before the loop). The unit test checks seq_len 6, 64, 65, 100 and 513 from an empty cache, plus chunked prefill (130 rows at start_pos 37, 200 at start_pos 300), against the CPU reference (max abs error 3.6e-4).

**GQA (Grouped Query Attention)**: 32 Q heads share 8 KV heads (4:1 ratio). Mapping: `kv_head = q_head / 4`.

## Project Structure

```
llama-cuda-inference/
├── CMakeLists.txt                      # Build config (SM arch configurable)
├── README.md
├── scripts/
│   ├── benchmark.sh                    # Prefill / decode throughput sweep
│   ├── check_tokenizer.py              # Tokenizer vs HF tokenizers (ids and pre-tokenizer pieces)
│   ├── gen_unicode_ranges.py           # Generates include/model/unicode_ranges.h
│   ├── long_prompts.py                 # Long book-excerpt prompts files for batch mode
│   ├── kv_matrix.ps1                   # Decode speed per KV format × context × rows
│   ├── mixed_prompts.py                # Prompts of mixed lengths and budgets
│   ├── chunk_matrix.ps1                # Chunked vs whole-prompt prefill: throughput and token gaps
│   ├── lazy_matrix.ps1                 # Reserved vs lazy KV pages at several pool sizes
│   └── lookup_bench.ps1                # Prompt-lookup vs plain decode: speed, acceptance, same text
│
├── include/
│   ├── kernels/kernels.cuh             # All kernel launch declarations
│   ├── kernels/kv_quant.cuh            # Quantized paged KV cache (from kv-cache-lab)
│   ├── model/
│   │   ├── llama_config.h              # Hardcoded Llama 3.2 1B config
│   │   ├── inference.h                 # Inference engine (buffers, KV cache)
│   │   ├── safetensors.h               # Safetensors file parser
│   │   ├── weight_loader.h             # HF weight loading + dtype conversion
│   │   ├── tokenizer.h                 # BPE tokenizer
│   │   └── unicode_ranges.h            # Unicode L / N code point ranges (generated)
│   └── utils/cuda_utils.cuh            # CUDA_CHECK, warp/block reduce, cdiv
│
├── src/
│   ├── kernels/
│   │   ├── embedding.cu                # Token embedding lookup
│   │   ├── residual.cu                 # Residual add (a + b)
│   │   ├── silu.cu                     # SiLU×Mul (fused activation)
│   │   ├── rmsnorm.cu                  # RMSNorm with warp shuffle
│   │   ├── softmax.cu                  # Numerically stable softmax
│   │   ├── rope.cu                     # Rotary Position Embedding
│   │   ├── gemm.cu                     # GEMM variants (naive/tiled/wmma/mma.sync) + decode GEMV
│   │   ├── attention.cu                # Naive + Flash Attention with GQA
│   │   ├── kv_quant.cu                 # INT8/FP8/KIVI4 append + decode attention (from kv-cache-lab)
│   │   └── sample.cu                   # Temperature / top-p sampling
│   ├── model/
│   │   ├── inference.cu                # Forward pass orchestration
│   │   ├── safetensors.cpp             # Safetensors parser (mmap / MapViewOfFile, hand-written JSON)
│   │   ├── weight_loader.cpp           # Weight loading (F16/BF16/F32 → FP16)
│   │   └── tokenizer.cpp               # Llama 3 pre-tokenizer + byte-level BPE
│   └── main.cu                         # CLI entry point
│
└── tests/
    ├── test_kernels.cu                 # Per-kernel unit tests with CPU reference
    ├── bench_gemm.cu                   # Prefill GEMM timing, stream-K off vs on
    ├── bench_gemv.cu                   # Decode GEMV timing per batch size
    ├── bench_persist.cu                # A layer's GEMVs as one persistent kernel vs a CUDA graph
    └── tokenizer_check.cpp             # Tokenizer cases with ids from HF
```

**~4000 lines** of hand-written CUDA/C++. Zero external dependencies beyond CUDA toolkit.

## Build & Run

### Requirements
- CUDA Toolkit 11.0+ and a Tensor Core GPU (sm_70+) for the wmma path
- CMake 3.18+
- A C++17 host compiler (GCC/Clang, or MSVC with Visual Studio 2022)
- ~3 GB VRAM: 2.86 GB of FP16 weights (2.36 GB, plus a 0.5 GB transposed copy of the tied embedding for the LM head), plus KV cache and activations

Developed and tested on Windows (MSVC, CUDA 13.2, RTX 5070 Ti / sm_120). The POSIX `mmap` path is in place but hasn't been built on Linux yet.

### Build
```bash
# CUDA_ARCH defaults to 89; set it to your GPU
# (80=Ampere, 86=GA10x, 89=Ada, 90=Hopper, 120=Blackwell RTX 50)
cmake -B build -DCUDA_ARCH=89
cmake --build build --config Release -j
```
With the Visual Studio generator the binaries land in `build/Release/`.

### Download Model
```bash
# Requires huggingface-cli (pip install huggingface-hub)
huggingface-cli download meta-llama/Llama-3.2-1B --local-dir ./models/Llama-3.2-1B
```
The repo is gated: accept the Llama 3.2 license on its Hugging Face page first. A fine-grained
token also needs "Read contents of gated repos you can access" enabled.

### Run Inference
```bash
./llama_inference ./models/Llama-3.2-1B "The future of AI is" 256
./llama_inference ./models/Llama-3.2-1B @prompts.txt 256    # continuous batching: one prompt per line, 8 rows
LLAMA_LOOKUP=7 ./llama_inference ./models/Llama-3.2-1B "The future of AI is" 256   # prompt-lookup drafts
LLAMA_TEMP=0.8 LLAMA_TOP_P=0.9 LLAMA_SEED=1 ./llama_inference ./models/Llama-3.2-1B "The future of AI is" 256
```

### Run Tests
```bash
./test_kernels
```

Tests cover every kernel with CPU reference implementations and cross-variant consistency checks (e.g., flash attention output matches naive attention, all three GEMMs agree at Llama projection sizes, wmma edge-tile shapes like M=1 and 37×50×72).

The tokenizer has its own check, 16 built-in cases with ids from HF, and a comparison against HF
`tokenizers` on hand-written and random strings (needs `pip install tokenizers`):
```bash
./tokenizer_check ./models/Llama-3.2-1B/tokenizer.json
python scripts/check_tokenizer.py ./models/Llama-3.2-1B ./tokenizer_check 20000
```

## Design Decisions

### FP16 Storage, FP32 Accumulation
All weights and activations stored as FP16 (`half`) to minimize memory bandwidth. All dot products and reductions accumulate in FP32 to prevent precision loss, then convert back to FP16 for storage.

### Weight Transpose at Load Time
HuggingFace stores linear layer weights as `[out_features, in_features]`. Our GEMM computes `C[M,N] = A[M,K] × B[K,N]`, so the loader transposes every linear weight once on the host (64×64 blocked) to `[in, out]` before uploading it. The forward pass then calls the GEMM on the weights directly.

The first version transposed each weight into a scratch buffer on every forward: 113 transpose kernels per forward, ~53 ms of a ~70 ms decode step (nsys). Moving that to load time:

- Llama 3.2 1B ties `lm_head` to `embed_tokens`. The embedding lookup needs `[vocab, hidden]` rows and the LM head GEMM needs `[hidden, vocab]`, so the LM head gets its own transposed copy: +0.5 GB of weights, about what the old scratch buffer took.
- Weight loading goes from ~3.1 s to ~7.8 s, because the transpose is single-threaded CPU code. A GPU transpose at upload time, or a `C = A × Bᵀ` GEMM that reads HF's layout directly, would remove that cost. Neither is done yet.

### KV Cache Layout
```
kv_cache_k[layer]: [kv_pages, 32, num_kv_heads × head_dim]
kv_cache_v[layer]: [kv_pages, 32, num_kv_heads × head_dim]
d_pages:           [max_batch, max_seq_len / 32]   page table of the batched rows
```
Separate K/V per layer. A single prompt uses the first `max_seq_len` positions of the pool as one contiguous cache: during prefill, positions `[0, seq_len)` are filled; during decode, position `[kv_len]` is appended; the attention kernel reads `[0, kv_len)`. In batch mode each sequence's positions live in pages listed in its row of the page table; full prompt pages can be shared between sequences with the same prefix. See [Paged KV cache and continuous batching](#paged-kv-cache-and-continuous-batching) and [Prefix caching](#prefix-caching).

### Hand-Written JSON Parser
Both safetensors headers and tokenizer.json use a minimal hand-written JSON parser. This avoids the nlohmann/json dependency (300K+ lines) for parsing two specific, well-defined JSON structures.

### Pre-tokenizer

Llama 3's `tokenizer.json` splits the text with a regex before BPE, and merges never cross the
pieces:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Without it, BPE ran over the whole byte string, so pieces could merge across word and number
boundaries: `2024` became `20`+`24` instead of `202`+`4`, and `  leading` became `  `+`leading`
instead of ` `+` leading`. `std::regex` has no `\p{L}`, so the pattern is matched by hand
(`pretoken_end` in `tokenizer.cpp`): the seven alternatives are tried in order at each position,
and the two with backtracking are worked out directly (`\s*[\r\n]+` ends at the last line break
in the whitespace run; `\s+(?!\S)` takes the run minus its last character unless the run ends the
text). `\p{L}` and `\p{N}` are binary searches in code point ranges that
`scripts/gen_unicode_ranges.py` generates from Python's `unicodedata` (Unicode 15.0, the same
version as the HF `tokenizers` build used for checking). The model also sets `ignore_merges`:
a piece that is already a vocab entry is taken whole instead of being merged up from bytes.

`scripts/check_tokenizer.py` runs 30 hand-written strings (contractions in both cases, digit runs,
`\r\n`, tabs, CJK, Arabic-Indic and fullwidth digits, Roman numerals, emoji with ZWJ, no-break and
ideographic spaces, the long s `ſ` that case-folds to `s` in `'ſ`) and 20,000 random strings over a
mixed alphabet through `tokenizer_check` and through HF `tokenizers` 0.23. It compares the ids and,
separately, the pre-tokenizer pieces (byte lengths, from HF's `pre_tokenize_str` offsets), because
two different splits can give the same ids when no merge applies across the boundary. All 20,030
match on both. The tokenizer before this change matched 1,600 of 2,030 on ids.

### Safetensors with mmap
Weight files are memory-mapped (`mmap` on POSIX, `MapViewOfFile` on Windows), letting the OS manage page loading. Tensor data is accessed via offset into the mapped region: F16 tensors are copied straight from the mapping to the GPU, while BF16 tensors (what Llama 3.2 ships) are converted to FP16 on the CPU first.

## Profiling Guide

### NSight Systems (Timeline)
```bash
nsys profile --stats=true ./llama_inference ./models/Llama-3.2-1B "Hello" 32
nsys stats report.nsys-rep
```
Look for: kernel launch overhead, memory transfer gaps, kernel concurrency.

### NSight Compute (Kernel Deep Dive)
```bash
# Profile GEMM kernels (113 per forward: wmma in prefill, gemv_kernel in decode; cap the count)
ncu --set full --kernel-name gemm_wmma_kernel --launch-count 8 \
    ./llama_inference ./models/Llama-3.2-1B "Hello" 8
ncu --set full --kernel-name gemv_kernel --launch-skip 113 --launch-count 8 \
    ./llama_inference ./models/Llama-3.2-1B "Hello" 8

# Profile Flash Attention
ncu --kernel-name flash_attention_gqa_kernel --launch-count 8 \
    ./llama_inference ./models/Llama-3.2-1B "Hello" 8
```
Key metrics: achieved occupancy, memory throughput, compute throughput, warp stall reasons.

## Correctness

Checked against HF `transformers` (`generate`, greedy, FP16 and FP32 give the same tokens) on
the official checkpoint:

| Prompt | Generated | Result |
|--------|-----------|--------|
| `The capital of France is` | 32 tokens | prompt ids and all 32 generated tokens identical |
| `In 2024, the GPU had 16,384 cores. def fib(n): return` | 64 tokens | prompt ids and generated text identical |

The second prompt was first checked before the tokenizer had Llama 3's pre-tokenizer, when `2024`
became `20`+`24` instead of HF's `202`+`4`; the generated text matched anyway. With the
pre-tokenizer the prompt ids equal HF's, and the generated text is unchanged. The tokenizer alone
is checked against HF `tokenizers` by `scripts/check_tokenizer.py` (see [Pre-tokenizer](#pre-tokenizer)).

## Performance

RTX 5070 Ti (spec 896 GB/s), CUDA 13.2, Windows, Release build. Prompt `The capital of France is`
(6 tokens), 3 runs each. Each pair of builds was run interleaved in the same session. Builds are
commits `3654f25` (runtime transpose), `cdc00ac` (load-time transpose), `530f370` (+ GEMV), and
this one (+ fused QKV). Absolute numbers drift between sessions (the GEMV build measured 192–211
tok/s in one session and 223–225 in the next), so compare builds only within a session:

| Build | Generated tokens | Prefill (6 tok) | Decode | Weight load |
|-------|------------------|-----------------|--------|-------------|
| runtime transpose | 32  | 80.8–81.8 ms | 14.6–14.8 tok/s | 3.09–3.14 s |
| runtime transpose | 128 | 81.0–82.1 ms | 14.5–14.7 tok/s | 3.11–3.15 s |
| load-time transpose | 32  | 24.0–24.6 ms | 51.9–52.2 tok/s | 7.73–7.89 s |
| load-time transpose | 128 | 24.1–24.4 ms | 51.3–51.8 tok/s | 7.74–7.80 s |
| *second session:* | | | | |
| load-time transpose | 32  | 27.1–27.5 ms | 49.7–50.7 tok/s | |
| load-time transpose | 128 | 27.0–27.9 ms | 50.5–50.7 tok/s | |
| + decode GEMV | 32  | 27.2–27.4 ms | **144.7–181.6 tok/s** | |
| + decode GEMV | 128 | 27.1–27.6 ms | **191.8–211.0 tok/s** | |
| *third session:* | | | | |
| + decode GEMV | 32  | 23.5–27.2 ms | 165.0–236.2 tok/s | 7.76–7.85 s |
| + decode GEMV | 128 | 23.7–24.1 ms | 223.1–225.4 tok/s | 7.73–7.79 s |
| + fused QKV | 32  | 19.4–22.4 ms | 200.8–248.0 tok/s | 7.79–7.88 s |
| + fused QKV | 128 | 19.4–19.6 ms | **236.2–237.4 tok/s** | 7.78–7.91 s |

Generated text is identical across all four builds on both [Correctness](#correctness) prompts.
In the third session, the first 32-token run of each build is the slow end of its range
(165.0 and 200.8 tok/s). Runs 2–3 are 234–236 vs 246–248.

Fused QKV saves ~0.26 ms per decode step (4.48 → 4.22 ms at 128 tokens, +5.6%) and ~4 ms of
prefill (3 wmma GEMMs per layer become 1). Its decode GEMV kernel time accounts for only ~0.07 ms
of that (below). The rest presumably comes from dropping 2 GEMM launches and 2 `cudaMemcpy` calls
per layer (245 kernels + 32 copies → 213 kernels per token). That split hasn't been measured separately.
Prefill is unchanged by the GEMV because its 6-row projections still go through wmma, and the LM
head is only one of 113 GEMMs. The GEMV build's decode spread is much wider than the others'. At
~5 ms/token, the host side (245 kernel launches and 32 device-to-device copies per token, plus the argmax copy back) and GPU clock
ramp-up show up in the wall time. Short runs are hit harder. This has not been broken down further.

GPU kernel time per forward (nsys `cuda_gpu_kern_sum`, total divided by the number of forwards in each capture):

| Kernel | runtime transpose | load-time transpose |
|--------|-------------------|---------------------|
| `transpose_kernel` | ~53 ms | — |
| `gemm_wmma_kernel` (113 launches) | ~17 ms | ~18 ms (**97.9%** of GPU time) |
| everything else | < 0.5 ms | < 0.4 ms |

With load-time transposes, decode took ~19 ms/token. A 1B FP16 model is ~2.5 GB of weights, so a
bandwidth-bound step should take ~3 ms. At M=1 the wmma GEMM took at least ~103 µs per launch,
which for `q_proj` (8 MB) is ~80 GB/s: it pads the single row to a 16-row tile.

With the GEMV, per-shape decode times look like this (nsys, 128-token run, median over all launches of that shape):

| Projection | Weight | Grid (cols × split) | Median | Effective bandwidth |
|------------|--------|---------------------|--------|---------------------|
| q / o | 8.4 MB | 32 × 8 | 11.6 µs | 723 GB/s (81%) |
| k / v | 2.1 MB | 8 × 32 | 4.7 µs | 446 GB/s (50%) |
| fused q\|k\|v | 12.6 MB | 48 × 6 | 16.6 µs | 758 GB/s (85%) |
| gate / up | 33.6 MB | 128 × 3 | 40.8 µs | 822 GB/s (92%) |
| down | 33.6 MB | 32 × 9 | 40.9 µs | 820 GB/s (92%) |
| LM head | 525 MB | 2004 × 1 | 617 µs | 851 GB/s (95%) |

The fused row is from the fused-QKV build's capture; the others from the GEMV build's. Fusion
turns 11.6 + 4.7 + 4.7 = 21.0 µs into 16.6 µs per layer.

Summed over one forward (GEMV build), that is 3.10 ms for 2.47 GB of weights (797 GB/s, 89%);
with fused QKV, 3.03 ms (815 GB/s, 91%). The means are
higher than the medians (e.g. 47.9 µs for gate/up) because the first steps run before clocks ramp up.
In the GEMV build the GPU kernel mix is GEMV 82.7%, attention 6.6%, the prefill wmma GEMMs 4.3%,
RMSNorm 3.4%, and argmax 1.6% (one ~70 µs launch per token).

What's left: the weights are now read at ~91% of bandwidth overall, so further kernel-side gains
are small. The larger gap is between GPU kernel time and wall time: launch overhead and the host
round trip per token.

### Fused gate/up projection

`W_gate` and `W_up` are interleaved at load time into one `[2048, 16384]` matrix in groups of 32
columns (`g[0:32] u[0:32] g[32:64] u[32:64] …`), so each 64-column GEMV block holds 32 gate
outputs and their 32 up outputs. Decode runs one GEMV whose epilogue writes `silu(g)·u` directly
(after the split-K merge when K is split), and `silu_mul` and one GEMV launch disappear: 32 fewer
kernels per token (nsys, 128-token run: 229 → 197 kernels per forward on average). Prefill runs one wmma GEMM into a `[seq, 16384]` buffer and an
`silu_mul` variant that reads the interleaved layout. g and u are rounded to FP16 before the
SwiGLU, as in the unfused path. The unit test checks that prefill output matches the unfused
path bit for bit. Weight memory is unchanged (2858 MB). Load time goes from 7.89–7.97 s to
8.26–8.36 s (2 runs each) because of the extra host-side interleave copy.

Kernel medians (nsys, per layer):

| | Before (`a7d9040`) | After |
|---|---|---|
| decode gate + up GEMV | 41.4 + 41.4 µs (grid 128×3 each) | 82.2 µs (grid 256×2) |
| decode `silu_mul` | separate launch | in the GEMV epilogue |
| prefill gate + up wmma, 2002 tokens | 4266 + 4266 µs | **6451 µs** |
| prefill SwiGLU, 2002 tokens | 220 µs | 125 µs |

The decode GEMV takes the same time (it was already at ~92% of bandwidth), so the decode gain is
the two launches. The prefill GEMM gain was not expected and hasn't been analyzed. One N=16384
launch takes 24% less time than two N=8192 launches over the same A.

End to end, interleaved with `a7d9040`, 3 s idle before every run:

| | Before | After |
|---|---|---|
| decode, 32 tokens (5 runs) | 244.5–245.2 tok/s | 244.9–250.6 tok/s |
| decode, 128 tokens (5 runs) | 240.7–243.4 tok/s | **247.0–248.5 tok/s** (+2.4%) |
| prefill 132 tokens (6 runs) | 24.9–25.9 ms | 25.2–26.2 ms |
| prefill 262 tokens (6 runs) | 42.4–43.3 ms | 41.0–41.9 ms |
| prefill 512 tokens (3 runs) | 64.6–66.0 ms | 57.4–57.7 ms |
| prefill 1022 tokens (3 runs) | 150.9–153.1 ms | 137.7–138.7 ms |
| prefill 2002 tokens (3 runs) | 269.2–271.3 ms | **235.6–236.9 ms** (−12.6%) |

At 128 tokens that is 4.13 → 4.03 ms per step, ~6 µs per layer, more than the ~0.6 µs of GEMV
kernel time saved. Prompts of 132 tokens or fewer are unchanged within noise. Generated text is
identical on both [Correctness](#correctness) prompts and the 2002-token prompt. 17/17 unit tests
pass, and `compute-sanitizer` memcheck and synccheck report 0 errors on a 132-token prefill plus 3
decode steps.

### CUDA Graph decode

A decode step is 197 kernels. Launched one by one from the host, with a blocking argmax copy back
before the next step can start, the GPU sat idle for part of every step. The decode step is now
captured once into a CUDA Graph and replayed for every token:

- **Positions on the device.** `d_pos` holds the position of the token the step consumes. The
  embedding, the QKV split (KV cache write row), RoPE and decode attention read it when they run,
  so one captured graph serves every position. Decode attention uses a fixed grid sized for
  `max_seq`; splits past `*d_pos + 1` publish an empty partial (m = −∞, l = 0). With `max_seq` ≤ 2048
  the chunking matches the host-kv_len launch, so the output is bit-identical (unit-tested).
- **Argmax feeds the next step.** The argmax kernel writes the token into `token_ids[pos + 1]` and
  increments `d_pos`, so no host round trip sits between steps.
- **Two-deep host pipeline.** The host enqueues step k, then waits (event + pinned 4-byte copy) for
  step k−1's token, prints it, and checks for EOS. The GPU always has the next step queued. After an
  EOS one extra step may run; its output is discarded.
- The build uses `--default-stream per-thread` so the default stream can be captured
  (`cudaStreamCaptureModeThreadLocal`). Capture takes 5–11 ms at startup. `LLAMA_NO_GRAPH=1`
  falls back to per-kernel launches, for A/B runs and profiling.

nsys, 128-token run, median over 127 steps (`--cuda-graph-trace=node` for the graph run):

| | Eager | Graph |
|---|---|---|
| kernels / step | 197 | 197 |
| kernel time / step | 3410.5 µs | 3410.5 µs |
| step span (argmax to argmax) | 3960.5 µs | **3578.4 µs** |
| idle / step | 550 µs (13.9%) | 168 µs (4.7%) |

End to end, interleaved with `7b464af`, 3 s idle before every run. Of the 5 32-token runs the first
3 had 68–87% GPU utilization from another process before the run and are left out:

| | Before | After |
|---|---|---|
| decode, 32 tokens (runs 4–5) | 246.9–247.9 tok/s | 274.7 tok/s |
| decode, 128 tokens (5 runs) | 248.6–249.4 tok/s | **273.2–274.5 tok/s** (+10%) |
| decode, 200 tokens after a 1802-token prompt (3 runs) | 231.0–232.1 tok/s | **253.4–253.9 tok/s** (+9%) |

Generated text is identical to `7b464af` on both [Correctness](#correctness) prompts and the
2002-token prompt, and identical between graph and `LLAMA_NO_GRAPH=1` in the same build on 200
tokens (6-token prompt) and on the 2002-token prompt, which runs into `max_seq` = 2048. 17/17 unit
tests pass, and `compute-sanitizer` memcheck reports 0 errors.

### Argmax

The argmax was one 256-thread block over all 128,256 logits, fed by a separate kernel that
converted the FP16 LM head output to FP32. One block uses one SM, so the scan took ~70 µs, about 2%
of a decode step. It now reads the FP16 logits directly with 64 blocks of 256 threads and 16-byte
loads. Each block reduces its slice to a 64-bit key: the value's bits mapped so that unsigned
order matches float order, in the high half, and `~index` in the low half. A single unsigned max
then picks the largest value, and the lowest index among equal values. Each block writes its key,
takes a ticket from an atomic counter, and the block that takes the last ticket reduces the 64 keys,
writes the token and resets the counter. That keeps it one kernel inside the graph. The FP32
conversion kernel and buffer are gone.

nsys, 128-token run, median over 126 steps:

| | Before | After |
|---|---|---|
| kernels / step | 197 | 196 |
| argmax | 69.7 µs (+ 1.06 µs FP16→FP32) | **2.5 µs** |
| kernel time / step | 3468.8 µs | 3398.9 µs |

End to end, 1000 tokens from the 6-token prompt, 5 interleaved runs, 3 s idle before each:
260.7–263.7 tok/s before, **264.0–268.9 tok/s** after (+1.5% on the means). Every "after" run was
faster than the "before" run just ahead of it. Shorter runs were too noisy to show this: weight loading drops the
GPU back to a 7 GHz memory clock, and decode spends its first stretch of steps ramping back up to
14 GHz, so in one session 128-token runs spread over 217–255 tok/s.

Ties are broken differently. The old reduction kept whichever of two equal values its thread layout
reached first. The new one takes the lower index, like `torch.argmax`. After 96 tokens on
`The capital of France is`, the FP16 logits of `,` (11) and ` with` (449) are exactly equal
(22.359375). The old kernel picked ` with` and the new one picks `,`, so 200-token output from that
prompt differs from step 96 on. Generated text is otherwise identical to `c11e3c7` on both
[Correctness](#correctness) prompts, 96 tokens from the first one, and 50 tokens after a 1996-token
prompt. It is identical between graph and `LLAMA_NO_GRAPH=1` in every case above. 18/18 unit tests pass, and `compute-sanitizer`
memcheck reports 0 errors (graph and eager).

### Fused RMSNorm and residual adds

A decode layer was 12 kernels. 4 of them did almost no work: two RMSNorms over one 2048-wide
vector, launched as a single block each, and two residual adds of 2048 elements. In nsys the 33
RMSNorm launches per step (2 per layer and the final one) took 139.5 µs together, ~4.2 µs each for
a 4 KB read, and the residual adds 19.6 µs. Both now live inside the GEMVs next to them:

- **RMSNorm in the GEMV prologue.** The QKV, gate/up and LM head GEMVs take the raw hidden state
  and the norm weight. Every block first computes the RMSNorm of the whole vector into shared memory
  (the 4 KB input sits in L2, so 2004 LM head blocks reading it cost little), then streams its weight
  columns as before. The sum of squares uses the same per-thread order and block reduction as
  `rmsnorm_kernel`, so the normalized vector is bit-identical.
- **Residual add in the GEMV epilogue.** The o and down GEMVs write `hidden += x × W` directly.
  With split-K the last block adds the partials, rounds to FP16, and then adds to `hidden`, which
  rounds the same way as a GEMV followed by `residual_add_kernel`.
- The final RMSNorm now runs only on the last token's row inside the LM head GEMV, in prefill too.
  Prefill otherwise keeps the separate kernels.

A unit test checks both fusions against the unfused sequence bit for bit, on split-K and
non-split shapes.

nsys, 1000-token run, median over steps 101–999 (after clocks ramp up):

| | Before | After |
|---|---|---|
| kernels / step | 196 | **131** |
| RMSNorm + residual kernels | 139.5 + 19.6 µs | — |
| QKV GEMV | 269.2 µs | 294.2 µs |
| gate/up GEMV | 1318.5 µs | 1337.8 µs |
| LM head GEMV | 626.4 µs | 633.7 µs |
| kernel time / step | 3490.8 µs | 3388.0 µs |
| step span | 3645.8 µs | **3523.2 µs** |
| idle / step | 155.0 µs (4.3%) | 135.2 µs (3.8%) |

The fused GEMVs got ~56 µs per step slower in total, of the 159 µs removed. Most of it is the
prologue, ~1–1.6 µs per launch (QKV +25, gate/up +19, LM head +7 µs per step): each block computes
the norm before it starts loading weights. The 65 fewer graph nodes save another
~20 µs of idle time.

End to end, 1000 tokens from the 6-token prompt, 5 interleaved runs, 3 s idle before each:
265.2–268.7 tok/s before, **274.4–278.2 tok/s** after (+3.7% on the means). Each run of the new
build was faster than the base run just before it. Prefill of a 1806-token prompt is unchanged (72–74 ms).
200 tokens after that prompt spread over 234–254 tok/s for both builds and shows no difference.

Generated text is identical to `301ec9e` on both [Correctness](#correctness) prompts, on 200 and
1000 tokens from the first one, and on 50 tokens after a 1996-token prompt. It is identical between
graph and `LLAMA_NO_GRAPH=1` in every case. 19/19 unit tests pass, and `compute-sanitizer` memcheck
reports 0 errors (graph, eager and the tests).

### QKV split and RoPE in the GEMV epilogue

After the RMSNorm fusion a decode layer was 8 kernels. 3 of them only moved the QKV GEMV's
output around: `qkv_split_kernel` copied Q to its buffer and K/V into the cache row, and two
`rope_kernel` launches (Q heads, then K heads) rotated them in place. A QKV GEMV block owns 64
consecutive columns, and `head_dim` is 64, so every block is exactly one Q, K or V head, and both
halves of each rotate_half pair (i, i + 32) are in that block. The epilogue now does the rest:

- The 64 sums are rounded to FP16 (what the `qkv` buffer held), then threads 0–31 rotate pair i
  and write Q to `q` or K to the cache row at the position. V heads go straight to their cache row.
- The position comes from `d_pos` in the graph and from `start_pos` in eager decode, as in the
  kernels it replaces. The frequency function (`rope_freq`, Llama 3 scaling) moved to a header
  shared by `rope_kernel` and the GEMV, so both compute the same angles.
- With split-K (the QKV GEMV runs 48 × 6 blocks) only the last block per column range runs the
  epilogue, as before.

A unit test compares the fused GEMV with RMSNorm, GEMV, copy and RoPE bit for bit, at positions
0, 5, 1500 and 2047, from the host position and from `d_pos`, and checks that no other cache row
changes.

nsys, 1000-token run, median over steps 101–999:

| | Before | After |
|---|---|---|
| kernels / step | 131 | **83** |
| QKV split + RoPE (Q) + RoPE (K) | 10.3 + 12.8 + 11.9 µs | — |
| QKV GEMV | 294.3 µs | 293.8 µs |
| kernel time / step | 3395.3 µs | 3354.1 µs |
| step span | 3532.4 µs | **3473.3 µs** |
| idle / step | 137.1 µs (3.9%) | 119.2 µs (3.4%) |

The epilogue costs nothing measurable in the QKV GEMV. The 35 µs of removed kernels and 18 µs
less idle time account for the shorter step.

End to end, 1000 tokens from the 6-token prompt, 5 interleaved runs, 3 s idle before each:
271.1–272.2 tok/s before, **275.4–276.7 tok/s** after (+1.6% on the means). Each run of the new
build was faster than the base run just before it. Prefill is unchanged (it keeps the separate
kernels). 200 tokens after a 1806-token prompt spread over 240–264 tok/s and are left out.

Generated text is identical to `370b559` on both [Correctness](#correctness) prompts, on 200 and
1000 tokens from the first one, and on 50 tokens after a 1996-token prompt. It is identical between
graph and `LLAMA_NO_GRAPH=1` in every case. 20/20 unit tests pass, and `compute-sanitizer` memcheck
reports 0 errors (graph, eager and the tests).

### Context length

The tables above use a 6-token prompt, so attention barely shows up. With the generic flash
attention kernel it took over at longer contexts, in both phases (nsys). Both phases now have
their own kernel: split-KV for decode, Tensor Core tiles for prefill.

**Decode**: one run from a 6-token prompt to kv_len 2048. Each decode step is matched to its kv_len,
and each row is the median over steps within ±16. "Before" is the fused-QKV build (`b083602`), which
used the generic flash attention kernel for decode too; "after" adds the split-KV decode kernel:

| kv_len | Attention / token (before → after) | GPU time / token (before → after) | Attention share | Attention / layer |
|--------|------------------------------------|-----------------------------------|-----------------|-------------------|
| 64   | 0.28 → 0.12 ms | 3.61 → 3.45 ms  | 7.9% → 3.4%  | 17.8 → 7.3 µs |
| 128  | 0.50 → 0.12 ms | 3.84 → 3.44 ms  | 13.1% → 3.5% | 31.4 → 7.5 µs |
| 256  | 0.97 → 0.14 ms | 4.29 → 3.47 ms  | 22.6% → 4.1% | 60.8 → 8.9 µs |
| 512  | 1.88 → 0.18 ms | 5.21 → 3.51 ms  | 36.1% → 5.2% | 118 → 11.4 µs |
| 1024 | 3.82 → 0.25 ms | 7.27 → 3.60 ms  | 52.5% → 7.0% | 239 → 15.8 µs |
| 1536 | 5.50 → 0.33 ms | 8.82 → 3.90 ms  | 62.3% → 8.4% | 344 → 20.4 µs |
| 2032 | 7.44 → 0.39 ms | 10.98 → 3.73 ms | 67.8% → 10.5% | 465 → 24.5 µs |

The old kernel launched one block per (query, head): 32 blocks of 64 threads, each walking the
whole KV range serially, and each KV head read by 4 separate Q-head blocks. At kv_len 2032 a
layer's K and V are 4.2 MB, read in 465 µs: ~9 GB/s, latency-bound. The split-KV kernel
([design](#split-kv-decode-attention)) reads the same 4.2 MB in 24.5 µs, ~171 GB/s. That is still
well under DRAM bandwidth, but attention is now ~10% of a step even at 2K context. The ~7 µs floor
at short contexts is one launch plus the in-kernel merge.

End to end (3 runs each, interleaved with `b083602`, both builds checked idle before and after every run):

| Generated tokens | Before | After |
|------------------|--------|-------|
| 32   | 130.0–181.8 tok/s | 132.3–196.8 tok/s |
| 128  | 191.0–211.1 tok/s | 197.6–209.1 tok/s |
| 2042 | 124.7–125.1 tok/s | **224.1–226.9 tok/s** (1.80×) |

At 32 and 128 tokens the difference (~0.16 ms/step) is inside run-to-run noise. Generated text is
identical between the builds, including the 2042-token run (7,876 characters).

**Prefill**: prompts of repeated text, generating 1 token. Wall time is from 3 plain runs; the
kernel split is from one nsys run of the prefill forward. Measured on the split-KV build (`eb370e7`),
which still used the generic kernel for prefill:

| Prompt tokens | Prefill wall | Attention | wmma GEMM | GEMV (LM head) | Attention share |
|---------------|--------------|-----------|-----------|----------------|-----------------|
| 131  | 28.1–29.2 ms   | 2.2 ms   | 23.4 ms  | 0.6 ms | 8.4%  |
| 511  | 114.4–115.6 ms | 31.0 ms  | 79.2 ms  | 0.6 ms | 27.7% |
| 1021 | 272.7–278.8 ms | 119.0 ms | 147.3 ms | 0.6 ms | 44.2% |
| 2001 | 717.4–723.2 ms | 454.0 ms | 265.0 ms | 0.6 ms | 62.7% |

Attention grows quadratically: at 2001 tokens it is ~0.26 TFLOP of causal attention in 454 ms,
~0.6 TFLOPS. The wmma GEMMs do ~3.9 TFLOP in 265 ms, ~15 TFLOPS. Both are far from the GPU's
Tensor Core rate. For comparison, the author's FlashAttention-lite v5 (mma.sync, cp.async, swizzled
shmem) runs a non-causal N=2048, D=64, 16-head forward in 0.273 ms, ~63 TFLOPS on this GPU.

With the [Tensor Core prefill kernel](#tensor-core-prefill-attention) (3 runs each, interleaved with
`eb370e7`, a 3 s idle gap before every run, GPU at ≤ 8% utilization before each). Prompt
`"The quick brown fox jumps over the lazy dog. "` repeated 13/51/102/200 times:

| Prompt tokens | Prefill wall (before → after) |
|---------------|-------------------------------|
| 132  | 27.8–98.1 → 25.4–26.4 ms |
| 512  | 94.4–97.0 → 65.3–67.4 ms |
| 1022 | 276.5–286.4 → 154.1–162.6 ms |
| 2002 | 712.4–719.4 → **272.4–281.7 ms** (2.6×) |

At 132 tokens the base build's first two runs were 98.1 and 85.0 ms and its third 27.8 ms, so that
row is mostly noise. Kernel time at 2002 tokens (nsys, one prefill forward):

| Kernel | Before | After |
|--------|--------|-------|
| attention (16 launches) | 448.4 ms (62.6%) | **3.94 ms** (1.4%), median 231 µs/layer |
| `gemm_wmma_kernel` (80 launches) | 259.3 ms | 259.6 ms (95.4%) |

Causal attention at 2002 tokens is ~0.26 TFLOP, so the new kernel runs at ~67 TFLOPS, the same
range as FA-lite's own non-causal benchmark. Prefill is now almost entirely the wmma GEMM (item 2 under [Known Optimization Opportunities](#known-optimization-opportunities)).

Generated text is identical to `eb370e7` on both [Correctness](#correctness) prompts and on the
2002-token prompt (64 generated tokens). Decode doesn't touch the new kernel (seq_len 1 goes to split-KV).
At 128 tokens, 3 interleaved runs gave 197.2–210.9 tok/s before and 203.0–213.0 after. At 32 tokens
a first set of 3 runs gave 170.0–233.2 before and 136.6–162.2 after. A repeat with 5 runs gave
143.2–241.9 before and 227.8–245.9 after, so 32-token decode here is noise of about ±50 tok/s. `compute-sanitizer`
memcheck on a 132-token prefill (ragged last tile) plus 2 decode steps reports 0 errors.

### Prefill GEMM

[Block-tiled mma.sync GEMM](#gemm-optimization-path) vs. the wmma kernel, ncu on layer 0 of a
2002-token prefill (M = 2002):

| Projection | N × K | wmma | mma.sync | TFLOPS (wmma → mma) |
|---|---|---|---|---|
| qkv | 3072 × 2048 | 1.74 ms | **357 µs** | 14.5 → 70.5 |
| o | 2048 × 2048 | 1.12 ms | **240 µs** | 15.0 → 69.9 |
| gate/up | 16384 × 2048 | 9.42 ms | **1.73 ms** | 14.3 → 77.6 |
| down | 2048 × 8192 | 5.15 ms | **944 µs** | 13.0 → 71.2 |

For the new kernel ncu reports SM throughput 82–92% and DRAM 7–13% (64% for gate/up, whose B is
64 MB). The top stall reason is now waiting for the execution pipe, ~22 of ~33 cycles between
issues. 124 registers per thread and 48 KB of shared memory per block give 2 blocks (16 warps) per
SM, 33% theoretical occupancy. o and down are 256 blocks on 70 SMs × 2, i.e. 1.83 waves, so their
last wave is partly empty.

End to end, interleaved with `c16c239`, 3 s idle before every run (GPU ≤ 3% before each):

| Prompt tokens | Before | After |
|---|---|---|
| 132  | 24.6–25.4 ms | **10.8–11.2 ms** |
| 512  | 57.7–58.5 ms | **16.4–20.9 ms** |
| 1022 | 134.8–149.3 ms | **28.0–39.4 ms** (28.0, 28.6 after a first run of 39.4) |
| 2002 | 235.2–243.2 ms | **54.9–78.0 ms** (54.9, 55.6 after a first run of 78.0) |

In one nsys run of the 2002-token prefill (span 77.8 ms, one of the slow first runs) the GEMMs
are 85.5% of kernel time, prefill attention 4.7%, `silu_mul_interleaved` 4.6%, the LM-head GEMV
1.7%, residual adds 1.6%. Generated text is identical to `c16c239` on both
[Correctness](#correctness) prompts and the 2002-token prompt. Decode doesn't use this kernel
(M = 1 goes to the GEMV); 3 interleaved 128-token runs gave 224.6–253.0 tok/s before and
225.7–253.1 after, i.e. noise. 18/18 unit tests pass (the new test checks 6 shapes, including
M = 1, ragged M and K = 8192, against an FP64 reference to 1e-3 relative), and `compute-sanitizer`
memcheck, racecheck and synccheck report 0 errors on a 132-token prefill.

### Prefill GEMM block order

The grid was `(N / 128, M / 128)`, so consecutive blocks walked along N. For gate/up
(N = 16384, K = 2048) the ~140 blocks resident at once each read a different 512 KB column
strip of B, ~70 MB together, more than the 48 MB L2. A strip is used again only by the block
16 row tiles later, 128 blocks on, by which time it has been evicted. So the 64 MB B came from
DRAM once per row tile, ~1 GB in all. The grid is now `(M / 128, N / 128)`: the 16 row tiles of
one column strip run next to each other, B is read about once, and A (8 MB at M = 2002) stays
in L2. Each tile's arithmetic is unchanged, so the output is bit-identical.

nsys, 1996-token prefill, each run after a warm-up run, 2 runs per build:

| | Before | After |
|---|---|---|
| gate/up GEMM | 2650–2713 µs | **1509–1526 µs** |
| qkv GEMM | 307 µs | 307–308 µs |
| o and down GEMMs (mean of both) | 512–522 µs | 511–522 µs |
| prefill span | 75.8–77.0 ms | **57.5–58.1 ms** |

qkv, o and down don't change: their B is 8–32 MB and fit in L2 either way.

End to end, interleaved, 3 runs per build, 3 s idle before each:

| Prompt tokens | Before | After |
|---|---|---|
| 134  | 13.4–13.6 ms | **11.4–11.8 ms** |
| 514  | 26.2–26.4 ms | **22.9–23.1 ms** |
| 1027 | 46.2–48.3 ms | **35.7–37.9 ms** |
| 1996 | 76.2–80.3 ms | **59.8–60.3 ms** |

The 55 ms 2K prefill in the table above did not reproduce in this session. `c11e3c7` itself
took 75.5–79.0 ms for 1996 tokens, the same as the build before this change, which matches the
"first run" times recorded there. The 134- and 514-token baselines are also slower than that
table. What differed between the sessions hasn't been pinned down; with the new block order
every run in this session landed at ~60 ms.

Generated text is identical to `a99c90d` on both [Correctness](#correctness) prompts and on
50 tokens after 514- and 1996-token prompts. 20/20 unit tests pass.

### Prefill GEMM epilogue

The GEMM wrote its accumulators straight to global memory as 4-byte `half2` stores, and two
element-wise kernels followed: `silu_mul_interleaved` after gate/up (which also meant writing and
re-reading a `[M, 16384]` buffer, 65 MB at M = 2002) and `residual_add` after o and down. The
epilogue now rounds the 128×128 tile to FP16 into shared memory (the pipeline buffers, free once
the k loop is done; rows padded by 8 halves so a fragment store hits 32 different banks) and
writes it out in 16-byte chunks, with three variants:

- **plain**: the tile as is (qkv).
- **residual** (o, down): `C += A×B`. Each chunk of C is read, the FP16 tile values added, and
  the result written back, rounded like a GEMM into a buffer followed by `residual_add_kernel`.
- **SwiGLU** (gate/up): a 128-column tile is two interleaved gate/up group pairs, so it yields 64
  finished columns of `silu(g)·u`, computed from the FP16 values with the math of
  `silu_mul_interleaved`. The GEMM writes `[M, 8192]` directly.

A unit test compares both fused variants with the two-kernel sequences bit for bit (M = 1, 130,
300 and 2002, K up to 8192).

nsys, 1996-token prefill, each run after a warm-up run, 2 runs per build:

| | Before | After |
|---|---|---|
| kernels | 210 | **162** |
| `silu_mul_interleaved` + `residual_add` | 3.46–3.79 + 1.30–1.31 ms | — |
| gate/up GEMMs (16) | 24.15–25.29 ms | 24.46–25.65 ms |
| o + down GEMMs (32) | 16.34–17.20 ms | 16.48–17.36 ms |
| prefill span | 57.45 / 60.14 ms | **53.07 / 56.19 ms** |

The GEMMs themselves didn't get faster: the 16-byte stores and the halved gate/up output made
no measurable difference to a kernel that is limited by its MMA pipe. The gain is the two removed
kernels.

End to end, interleaved, 3 runs per build, 3 s idle before each:

| Prompt tokens | Before | After |
|---|---|---|
| 134  | 11.4–12.1 ms | 11.2–11.8 ms |
| 514  | 21.9–22.9 ms | 21.2–22.3 ms |
| 1027 | 35.7–38.0 ms | **33.7–35.5 ms** |
| 1996 | 57.6–58.0 ms | **53.1–54.8 ms** (−7%) |

At 134 and 514 tokens the difference is within run-to-run noise. Generated text is identical to
`c08ae9b` on both [Correctness](#correctness) prompts and on 50 tokens after 514- and
1996-token prompts, and identical between graph and `LLAMA_NO_GRAPH=1`. 21/21 unit tests pass;
`compute-sanitizer` memcheck, racecheck and synccheck report 0 errors on a 134-token prefill, and
memcheck 0 errors on the tests.

### Prefill GEMM tail (stream-K)

The GEMM runs 2 blocks per SM, 140 slots on the 70 SMs. When the tile count isn't a multiple of
140 the last wave is partly empty, and how empty depends on the prompt length: at M = 1027, o and
down have 144 tiles, so the second wave is 4 tiles and the GPU is mostly idle for half the time.

Now the tiles that fill whole waves still get one block each, and only the tiles of the last,
partial wave are split. Their k-iterations are cut into equal contiguous ranges, one per block
(at most 140 blocks, at least 8 k-iterations per range). A range can start and end inside a
tile, so each block has two FP32 partial slots in a workspace. A block that finishes part of a
tile writes its partial, bumps a per-tile counter, and the last one to arrive adds the parts in
block order and runs the usual epilogue (plain, residual or SwiGLU). No block waits on another,
so nothing depends on which blocks are resident, and the sum order is fixed, so the output is
deterministic. Whole-wave tiles are bit-identical to before; split tiles differ only by FP32
rounding of the sum.

The host picks the schedule per launch from a cost model in k-iterations: data-parallel takes
`ceil(T / 140)` waves; stream-K takes the full waves plus `ceil(rem · kt / blocks)` plus 4 for
the fixup. Stream-K is used only when the model saves at least 5%.

Two things went wrong on the way. The first version also split the last full wave, as in the
stream-K paper; at M = 1500–2002 that made o and down 18–24% slower, likely because 140 blocks at
staggered k offsets reuse L2 worse than blocks walking k together. It also inlined the mainloop
twice (once for whole tiles, once for segments), and the kernel went from ~700 to ~2300 SASS
instructions. With one loop for both, a whole tile being a single segment, qkv at M = 134 (48
tiles, split the same way in both versions) went from 21% slower than before to 9% faster.

Timing between processes moved by 5–10% (gate/up, whose B is 64 MB, by up to 20%), more than
some of the effects. `bench_gemm` times each projection shape in one process, alternating
stream-K off and on, 7 rounds of 20 launches, best round, per launch:

| M | qkv | o | gate/up | down | all 4 × 16 layers |
|---|---|---|---|---|---|
| 134  | 59 → 49 µs | 61 → 39 µs | 209 → 209 µs | 230 → 109 µs | 8.94 → **6.49 ms** |
| 514  | 108 → 100 µs | 109 → 72 µs | 509 → 474 µs | 431 → 251 µs | 18.50 → **14.35 ms** |
| 1027 | 222 → 170 µs | 160 → 114 µs | 891 → 873 µs | 626 → 430 µs | 30.39 → **25.41 ms** |
| 1500 | 260 → 215 µs | 162 → 155 µs | 1133 → 1114 µs | 629 → 575 µs | 34.93 → **32.95 ms** |
| 2002 | 311 → 292 µs | 211 → 211 µs | 1514 → 1528 µs | 854 → 790 µs | 46.23 → **45.14 ms** |

For gate/up at M = 134 and 1500, and o and gate/up at 2002, the model keeps one block per tile,
so those cells are the same launch twice. gate/up moved by up to 20% between such identical runs
in other sessions, so its numbers are noise either way.

End to end, interleaved with `15a3dbf`, 3 runs per build, 3 s idle before each:

| Prompt tokens | Before | After |
|---|---|---|
| 134  | 11.5–12.0 ms | **10.0–10.4 ms** |
| 514  | 21.2–22.5 ms | **19.0–19.5 ms** |
| 1027 | 35.3–35.9 ms | **29.5–30.7 ms** (−16%) |
| 1996 | 55.9–56.5 ms | **53.1–53.7 ms** |

Generated text matches HF `transformers` on both [Correctness](#correctness) prompts and on 50
tokens after 134-, 514-, 1027-, 1500- and 1996-token prompts. 21/21 unit tests pass; the mma
test adds shapes where every tile is split and where whole waves come before a split tail, and
checks that two runs are bit-identical. `compute-sanitizer` memcheck, racecheck and synccheck
report 0 errors on the tests and on a 158-token prefill.

```bash
./bench_gemm [M ...]   # default 134 514 1027 1500 2002
```

To sweep prefill and decode throughput:
```bash
./scripts/benchmark.sh ./models/Llama-3.2-1B [build_dir]
```

### Batched decode

A decode step reads all 2.47 GB of weights to produce one token. Batched decode runs up to 8
sequences together: each prompt is prefilled into its own KV slot, then every step is one
forward over all of them, one token per sequence, with the weights read once.

```bash
./llama_inference ./models/Llama-3.2-1B @prompts.txt 256    # one prompt per line, 8 rows
```

- **GEMV over NB rows.** `gemv_kernel<EPI, NORM, NB>`, NB = 1..8: each thread loads a weight
  uint4 once and accumulates it into all NB rows. The block's slice of x is staged in shared
  memory as `xs[k][row]`, one 16-byte load per k at NB = 8, and the RMSNorm prologue sums the
  squares of all rows in one pass.
- **Same order as one sequence.** Each row accumulates over k in the same order as an NB = 1
  launch, the 32 row-group partials are added in the same order (up to 4 rows per pass, one
  (row, column) per thread), and the norm keeps `rmsnorm_kernel`'s order. A sequence's output
  does not depend on the batch it runs in.
- **Per-sequence state.** `d_pos[b]`, a token row and a KV slot per sequence. The QKV + RoPE
  epilogue writes each row's K/V into its slot at its position; decode attention gets a third
  grid dimension for the sequence, with its own length, partials and counters; the argmax runs
  one row per sequence and also writes the token to `d_next[b]`, so the host copies one small
  array per step. One CUDA graph per batch size.

Throughput, 1000 steps from short prompts (5–21 tokens), 2 runs per batch size. tok/s is B ×
steps/s: every sequence gets a token each step (a sequence that reaches EOS keeps stepping until
the run ends, and those tokens are dropped).

| B | steps/s | tok/s | vs B = 1 |
|---|---|---|---|
| 1 | 278–280 | 279 | 1.0× |
| 2 | 277–278 | 555 | 2.0× |
| 3 | 267–270 | 805 | 2.9× |
| 4 | 260 | 1041 | 3.7× |
| 5 | 242–244 | 1214 | 4.4× |
| 6 | 236–238 | 1422 | 5.1× |
| 7 | 227 | 1591 | 5.7× |
| 8 | 221 | **1769** | **6.3×** |

nsys, 1000-step runs, median over steps 101–999:

| | B = 1 | B = 8 |
|---|---|---|
| step span | 3.31 ms | 4.32 ms |
| gate/up GEMV | 1326 µs | 1655 µs |
| down GEMV | 689 µs | 835 µs |
| LM head | 637 µs | 715 µs |
| QKV GEMV | 310 µs | 491 µs |
| o GEMV | 194 µs | 248 µs |
| decode attention | 114 µs | 302 µs |

At B = 8 the GEMVs read weights at ~650 GB/s instead of ~790. ncu on gate/up at NB = 8: 118
registers per thread (the 64 accumulators of 8 rows × 8 columns), so 2 blocks, 16 warps, per SM;
61% of the stalls wait on global loads, and DRAM is at 69%. What did not help:

- Capping registers for 3 blocks per SM (`__launch_bounds__(256, 3)`): spills, 2–4× slower.
- Software-pipelining the weight loads in registers, or a cp.async pipeline into shared memory
  (4–12 stages): no gain. The cp.async version still needs ~98 registers for the accumulators,
  so it stays at 2 blocks per SM.
- Loading the first weight rows before the RMSNorm prologue: within run-to-run spread.

What did help, at B = 8: finishing the reduction 4 rows per pass with all 256 threads instead of
one row per pass on 64 threads, and spelling out `__launch_bounds__(256, 1)`. Without the 1, nvcc
held NB = 8 to ~100 registers and the kernels ran ~8% slower (`bench_gemv`). The first working
version ran 199 steps/s at B = 8 (200 steps); this one runs 221.

B = 1 runs the same kernel with NB = 1. In nsys a step went from 3.28 to 3.31 ms (QKV +15 µs,
o and down +26 µs, gate/up −12 µs); end to end, 5 interleaved 1000-token runs gave 281.1–286.5
tok/s before and 281.2–284.6 after, no measurable difference.

Each sequence's output is identical to running it alone: 8 prompts for 300 tokens with graphs
and with `LLAMA_NO_GRAPH=1`, the first 3 of them, and 4 prompts mixing 1403- and 557-token
prompts with 6-token ones (200 tokens). Single-prompt output is unchanged from `18bcdcb` over
1000 tokens. A new unit test (22 in total) compares every GEMV epilogue (split-K and not), QKV +
RoPE with per-sequence positions and slots, and decode attention with per-sequence lengths at
nb = 2, 3, 5 and 8 against one row at a time, bit for bit. `compute-sanitizer` memcheck reports
0 errors on batched runs (graph and eager) and on the tests, racecheck 0 hazards on the tests.

```bash
./bench_gemv [nb ...]   # default 1 2 4 8
```

The numbers above were measured with fixed KV slots and static batching (`d6f8a2e`); the next
section replaced both.

### Paged KV cache and continuous batching

With fixed slots, a batch is only as busy as its longest sequence: when sequences want different
numbers of tokens, the rows that finish early sit idle until the whole batch ends, and every
slot reserves `max_seq` positions whatever the sequence needs. The KV cache is now a pool of
32-position pages with a page table per batched row, and batch mode is continuous: when a
sequence ends, its pages go back to the pool and the next prompt is prefilled into its row.

```bash
./llama_inference ./models/Llama-3.2-1B @prompts.txt 400 8         # 8 rows, any number of prompts
./llama_inference ./models/Llama-3.2-1B @prompts.txt 400 8 112     # KV pool of 112 pages
LLAMA_STATIC_BATCH=1 ./llama_inference ./models/Llama-3.2-1B @prompts.txt 400 8   # static, for A/B
```

A line `N<tab>prompt` caps that prompt at N new tokens.

- **Pages.** Each layer's K and V pool is `[pages, 32, kv_dim]`; row b's position p is in page
  `pages[b][p / 32]`. A page is the size of a decode attention tile (32 positions, one per lane),
  so the kernel looks up one page per tile and the inner loops are unchanged; the QKV + RoPE
  epilogue looks up the page of the position it writes.
- **Prefill.** The prefill kernels read the cache as contiguous rows, so a paged prefill writes
  K/V into one layer's worth of staging rows, runs attention on them as before, then copies the
  new rows into the sequence's pages (`launch_kv_page_copy`, one 16-byte load per thread per
  chunk).
- **Scheduler** (`generate_batch`, host side). A prompt is admitted when a row is free and the
  pool has pages for its prompt plus its token budget. It is prefilled alone and its first token
  sampled, then it joins the batched steps. Steps run two deep as in single-sequence decode; when
  a row ends, no further step is enqueued, the one already in flight is collected, ended rows
  free their pages, the survivors are packed into rows 0..n-1, and the rows' positions, tokens
  and page tables are uploaded again. Each row count has its own CUDA graph, captured before the
  run.

The paged decode step costs the same as the slot layout: 8 short prompts for 1000 tokens, 3
interleaved runs each, 220.6–221.7 steps/s with slots (`d6f8a2e`) and 220.7–223.5 paged. The
single-sequence path does not use pages, and its output and speed are unchanged (1000 tokens,
279.1–284.0 tok/s before and 278.9–283.4 after).

Workload: 32 prompts (30 short, two of ~500 tokens), each with a token budget drawn uniformly
from 16 to 400 (fixed seed, 5868 in total, 5579 generated after EOS), 8 rows, 2 runs each:

| | static | continuous | continuous, 112 pages | continuous, 64 pages |
|---|---|---|---|---|
| batched steps | 1385 | 877 | 877 | 1021 |
| rows per step | 4.03 | 6.36 | 6.36 | 5.47 |
| steps/s | 259–261 | 238–241 | 238 | 245 |
| total tok/s (incl. prefill) | 1005–1010 | **1432–1446** | 1433 | 1276 |
| peak KV pages | 73 | 111 | 111 | 64 |

Static batching steps faster (fewer rows per step) but runs 58% more steps, because each wave
waits for its longest budget; continuous batching keeps 6.4 rows busy on average and gets 1.43×
the throughput. It does not reach 8 rows on average because the queue runs dry at the end and
the last sequences finish alone. With slots, 8 rows would reserve 248 pages (8 × the longest
prompt plus 400 tokens); the continuous run never holds more than 111, and with the pool capped at
112 it runs the same steps. At 64 pages admission waits for pages, rows per step drop to 5.5,
and throughput to 1276 tok/s.

Every sequence's output is identical to running it alone: the 32-prompt workload continuous,
static, without graphs, and with 112 and 64 pages; and 12 prompts (one of ~1400 tokens) at 200
tokens with 4 and 8 rows, without graphs, and with 64 pages. The unit test now builds each
sequence's cache in pages scattered through the pool (`launch_kv_page_copy`) and compares the
paged QKV + RoPE writes and paged decode attention with one contiguous sequence at a time, bit
for bit. `compute-sanitizer` memcheck: 0 errors on the 32-prompt run with 64 pages (graph and
eager) and on the tests; racecheck 0 hazards on the tests.

What this does not do: a prompt's pages for its whole budget are taken at admission (no
preemption, so a sequence can never run out mid-decode; see
[Lazy KV pages and preemption](#lazy-kv-pages-and-preemption) for the alternative); a prefill runs alone between steps,
so the other rows wait for it (211 ms of prefill in the 3.9 s run); and the pipeline is drained
whenever a row ends or joins.

### Prefix caching

Requests often start with the same text, such as a system prompt. With pages, a sequence can
point at pages another sequence already filled, so the shared part is prefilled once.

- **What is cached.** When a prompt has been prefilled, its full pages (32 positions each) are
  registered under (previous page, the page's 32 tokens), so a page is found again only through
  the same chain of pages: the same tokens from position 0. Pages holding generated tokens, and
  the prompt's last partial page, stay private, so a cached page is never written again.
- **Admission.** A new prompt walks the chain as far as its full pages match, up to its
  second-to-last token, takes a reference on each matched page, and prefills only the rest:
  the forward pass gathers the cached rows into the staging rows, computes positions
  `[matched, len)` as a prefill with a start offset, and copies the new rows into its own pages.
- **Lifetime.** Each page has a reference count, one per sequence using it. A cached page whose
  count drops to 0 stays cached; when a page is needed and none is free, the least recently used
  unreferenced cached page is evicted, with the pages cached under it. A sequence that holds a
  page holds its whole chain, so those are unreferenced too.
- Host side only (`PagePool` in `inference.cu`); no kernel changed. `LLAMA_NO_PREFIX_CACHE=1`
  turns it off.

Workload: 32 questions after the same system prompt (prompts of 461–468 tokens, the first 448 of
them, 14 pages, shared), each with a token budget drawn from 16 to 128 (fixed seed, 2550 generated), 8 rows, 3 interleaved
runs each:

| | prefix cache off | prefix cache on |
|---|---|---|
| prompt tokens prefilled | 14843 | 955 (13888 from cached pages) |
| prefill, 32 prompts | 460.6–463.3 ms | 201.8–204.4 ms |
| total tok/s (incl. prefill) | 1293–1302 | 1452–1514 |
| peak KV pages held | 148 | 50 |

Only 6.4% of the prompt tokens are computed, but prefill time drops by 56%, not 94%: a prefill
of any length reads all 2.47 GB of weights once, ~3 ms here, so a 13–20-token suffix costs about as
much as a decode step plus the attention over the cached rows (~6.3 ms per prompt including the
first token, against ~14.4 ms for the whole prompt). Decode is unchanged, and it is most of this
run, so the end-to-end gain is 14%.

**Is the output unchanged?** Not always, and the cache is not the reason. With the cache, 30 of
the 32 sequences match running alone; the other two diverge after 60 and 254 characters. With
`LLAMA_NO_STREAM_K=1` (prefill GEMMs without stream-K) all 32 match, and the solo runs give the
same text with stream-K on and off. Stream-K splits the K loop of the partial last wave, and which tiles get
split depends on the number of rows M. A 16-row suffix prefill and a 465-row full prefill sum
some outputs in a different order, the last bits differ, and a few greedy steps later that can
flip a token. The same holds in any engine whose kernel choice depends on batch shape; the
output is batch-invariant only if every kernel's reduction order is independent of M, which
stream-K's partial-wave split is not. Turning stream-K off here makes the cached prefill take
~304 ms instead of ~203 ms (the small suffix GEMMs are mostly partial waves), so it stays on.

With stream-K off, every sequence matches running alone in these runs: the 32-question workload
at 8 rows; and the same questions as four blocks of 8 alternating between two system prompts at
2 and 8 rows (pools of 40, 60, 152 and 400 pages) and at 1 row with pools of 400, 24 and 20
pages. At 24 and 20 pages each system prompt's pages are evicted when the other one's block
runs, and the next block prefills it again (2299 instead of 1403 tokens prefilled).
`compute-sanitizer` memcheck: 0 errors on the alternating workload with 24 pages, where pages are
evicted, graph and eager.

### Quantized KV cache

At long contexts and several rows, decode reads more KV cache than weights: at 8 rows × 32K the
cache is 8 GB against 2.47 GB of weights, and a step takes 14.6 ms instead of ~4.3 at short
contexts. The cache formats and decode attention kernels of
[kv-cache-lab](https://github.com/CarlottaSeal/kv-cache-lab)
are copied in unchanged (`kv_quant.cu`, lab commit `2776388`) and selected in batch mode with
`LLAMA_KV`:

```bash
LLAMA_KV=int8  ./llama_inference ./models/Llama-3.2-1B @prompts.txt 128 8   # fp16 | int8 | fp8 | kivi4
LLAMA_KV=kivi4 LLAMA_SCORE=512 ./llama_inference ./models/Llama-3.2-1B @prompts.txt 1   # perplexity, see below
```

- **Formats.** `int8`: symmetric, one FP32 scale per token per head for K and for V. `fp8`: E4M3,
  scaled the same way. `kivi4`: 4-bit asymmetric with FP16 scale and min, V per token, K per
  channel over each full 32-position page; the K of a sequence's partial last page stays FP16 in a
  residual slot and is quantized when the page fills. `fp16` is the lab's FP16 pool, for checking
  the integration against the engine's own cache. Pages and page tables are the engine's.
- **Decode.** The QKV GEMV epilogue writes the new K/V rows to a scratch buffer instead of the
  cache, the lab's append kernel quantizes them into their pages (two kernels for KIVI4: K pages
  that just filled, then V and the residual rows), and the lab's decode attention reads the
  quantized pages on Tensor Cores. Lengths and positions are read on the device, so the step is
  still one CUDA Graph.
- **Prefill** is unchanged: FP16 K/V in the staging rows and the Tensor Core prefill attention,
  then the append kernel writes the staging rows into the pages in place of the page copy. A
  prompt's own attention therefore runs on FP16 K/V; only decode steps read the quantized cache.
- **KIVI4 residual slots** belong to sequences, not rows: a free slot is taken at admission and
  the slot index is uploaded with the page table, so a sequence keeps its residual page when
  continuous batching moves it.
- Prefix caching was off in these modes at first: a prefill after a cached prefix gathers the
  cached rows into its FP16 staging rows, which here means dequantizing the pages first. Now
  done, see [Chunked prefill and prefix caching on the quantized cache](#chunked-prefill-and-prefix-caching-on-the-quantized-cache).

`max_seq_len` is now 131072 (`max_position_embeddings`); the Llama 3 RoPE frequency scaling was
already in place. With `LLAMA_KV` unset nothing changes: decode at 1000 tokens is 281–283 tok/s
with and without this change (3 interleaved runs each), and the 22 unit tests pass.

**Speed.** `scripts/kv_matrix.ps1`: each row decodes 128 tokens after a prompt of 4000, 16000 or
32000 tokens of book text (`scripts/long_prompts.py`), decode tok/s over all rows, 2 runs each:

| context | rows | FP16 (engine) | INT8 | KIVI4 | KV MB FP16 / INT8 / KIVI4 |
|---|---|---|---|---|---|
| 4K | 1 | 259–275 | 276–284 | 247–257 | 130 / 69 / 39 |
| 4K | 8 | 1425 | 1606–1623 (1.13×) | 1710–1714 (1.20×) | 1040 / 553 / 313 |
| 16K | 1 | 242 | 262–264 (1.08×) | 270 (1.12×) | 505 / 268 / 150 |
| 16K | 8 | 846 | 1146–1148 (1.36×) | 1338–1342 (1.58×) | 4040 / 2146 / 1203 |
| 32K | 1 | 209–210 | 240–241 (1.15×) | 255–256 (1.22×) | 1005 / 534 / 299 |
| 32K | 8 | 547–548 | 826–827 (1.51×) | 1034 (**1.89×**) | 8040 / 4271 / 2391 |

The lab's FP16 pool runs at the engine's speed (549–557 tok/s at 8 × 32K) with the same 8040 MB,
so the gain comes from the bytes, not a faster attention kernel. At 8 × 32K the step reads the
weights plus the whole cache, 10.5 / 6.7 / 4.9 GB in 14.6 / 9.7 / 7.7 ms: 720, 700 and 630 GB/s.
KIVI4's lower rate is its dequantization; it saves 3.4× the bytes of FP16 and gives 1.89×.
At 4K × 1 row the cache is 39–130 MB next to 2.47 GB of weights, there is nothing to gain, and
KIVI4's two extra kernels per layer make it slightly slower.

**Accuracy.** Greedy text with the lab's FP16 pool is identical to the engine's at 16K; with
INT8, FP8 and KIVI4 it diverges after ~15 tokens and stays coherent. Perplexity is measured by
teacher forcing in the engine (`LLAMA_SCORE=n`): each line is prefilled up to its last n tokens,
then the true tokens are fed through batched decode steps, which read the quantized cache, and
each step adds logsumexp − logit[target]. 8 lines of book text, 512 tokens scored per line
(4096 per context):

| context | HF FP16 | engine FP16 | INT8 | FP8 | KIVI4 |
|---|---|---|---|---|---|
| 4K | 15.7072 | 15.7043 | 15.7270 (+0.14%) | 15.7576 (+0.34%) | 15.8245 (+0.77%) |
| 16K | 13.4614 | 13.4599 | 13.4648 (+0.04%) | 13.5255 (+0.49%) | 13.5594 (+0.74%) |
| 32K | 16.0914 | 16.0933 | 16.1026 (+0.06%) | 16.1845 (+0.57%) | 16.2472 (+0.96%) |

HF FP16 (`transformers`, same tokens, kv-cache-lab `scripts/score_windows.py`) agrees with the
engine within 0.02%, which checks the scoring, and the lab's FP16 pool gives the engine's numbers
(15.7042, 13.4599, 16.0944). Percentages are against the engine's FP16.

The same script with the cache fake-quantized in PyTorch gives worse numbers for KIVI4: 15.9094,
13.7456 and 16.4063 (+1.3–2.1% over HF FP16). Two differences, both in the engine's favor and
both how a real cache behaves: the fake-quant pass quantizes every K block including the one the
query is in, while in the engine the partial last page is still FP16, so each step sees its last
1–32 tokens unquantized (what KIVI's FP16 recent window is for); and in the fake-quant pass the
context's own K/V come from layers that already attended over quantized K/V, while the engine
prefills the context in FP16.

### Chunked prefill

In continuous batching a new prompt's prefill used to run on its own while every decoding row
waited: an 8000-token prompt stops the other sequences for ~540 ms. With `LLAMA_CHUNK=n` a prompt
is prefilled in pieces, each piece in the same step as the decoding rows, at most n rows per step:

```bash
LLAMA_CHUNK=256 ./llama_inference ./models/Llama-3.2-1B @prompts.txt 256 8
```

- **Mixed step** (`mixed_step`). The decoding rows (one token each) and the next piece of the
  prompt (up to n minus the decoding rows) are one batch of rows for the prefill GEMMs, so each
  weight is read once for the step. A kernel rotates every row's Q and K at its own position and
  writes K/V straight into that row's page. Attention is two launches: the decode rows through the
  paged decode kernel, the piece through the Tensor Core prefill kernel, which now reads K/V
  through the prompt's page table (one lookup per 16-byte load; unit test: bit-identical to
  contiguous K/V, with the unused pages of the pool set to NaN). Logits for the decode rows, and
  for the piece's last row when it ends the prompt.
- **No staging rows.** The piece's K/V go into the prompt's pages before its attention, so the
  earlier pieces are read in place. A prefix-cache hit simply starts the first piece after the
  shared pages, with nothing gathered.
- **Scheduler.** A step's rows are filled in order: the decoding rows, then pieces of the prompts
  in prefill, oldest first, until the budget is spent; a new prompt starts while a row is free and
  the prompts before it leave rows in the budget. Each piece has its own page table row and its
  own prefill attention launch. A prompt joins the decoding rows when its last piece is done.
  Steps with no prompt piece are the usual graph-replayed decode steps. Mixed steps run eagerly
  and the host waits on each one.
- Off with static batches. With `LLAMA_KV` it came later, see
  [Chunked prefill and prefix caching on the quantized cache](#chunked-prefill-and-prefix-caching-on-the-quantized-cache).

Workload (`scripts/mixed_prompts.py`): 24 book excerpts of 500 to 8000 tokens (66,000 in total)
with budgets of 64 to 256 new tokens, 8 rows, all queued at the start. `scripts/chunk_matrix.ps1`,
3 interleaved runs per setting. Token gap = host time between two tokens of the same sequence;
same = outputs identical to the whole-prompt run's:

| chunk | tok/s | TTFT median | token gap p50 | gap p99 | gap max | same |
|---|---|---|---|---|---|---|
| off | 815–839 | 1951–2031 ms | 5.2–5.4 ms | 32–34 ms | 525–560 ms | |
| 128 | 841–858 | 1980–2015 ms | 6.7–6.8 ms | 8.6–8.8 ms | 9.1–9.8 ms | 21/24 |
| 256 | 846–876 | 1811–1881 ms | 5.4–5.7 ms | 12.5–13.0 ms | 13.0–13.6 ms | 21/24 |
| 512 | 863–879 | 1825–1857 ms | 5.3–5.4 ms | 20.9–21.0 ms | 22.0–22.1 ms | 20/24 |
| 1024 | 849–866 | 1859–1891 ms | 5.2–5.4 ms | 35.4–36.6 ms | 38.2–39.6 ms | 20/24 |

The worst stall is set by the chunk: a step costs about the weights plus its rows, so n bounds the
gap and n = 128 makes every mixed step slow enough to move the median. Throughput rises because
the decoding rows ride on GEMMs that run anyway. In one run at n = 256 the 282 mixed steps took
2931 ms, ~10.4 ms each for ~234 prompt tokens and ~6 decode rows. The whole-prompt run prefilled
the same 66,024 tokens in 1932 ms (29 µs a token, ~6.8 ms for 234), so the decode rows added
~3.6 ms to a mixed step, where a decode step of their own takes ~5.0 ms here (3212 ms for 639
steps). In total 4938 ms against 1932 + 3212 = 5144 ms.

A single 4000-token prompt with `LLAMA_NO_STREAM_K=1`: the same output with n = 256, n = 1000
and whole-prompt prefill. The first token comes later in pieces, 178 ms at n = 256 against
112 ms, since each of the 16 pieces reads all the weights.

With several rows the output is not batch-invariant: in a mixed step the decode rows go through
the GEMM instead of the GEMV, which sums in a different order, and stream-K's split depends on the
row count. 3 of the 24 sequences diverge from the whole-prompt run (1 with `LLAMA_NO_STREAM_K=1`),
all late (after 2194 to 36,344 characters) and coherent after.

With the prefix cache (16 prompts sharing a 1500-token prefix plus 200 tokens of their own, 64 new
tokens each, 8 rows, one run each):

| | whole-prompt prefill | chunk 256 |
|---|---|---|
| prefix cache on | 1209 tok/s, gap max 81 ms | 1315 tok/s, gap max 11 ms |
| prefix cache off | 762 tok/s, gap max 321 ms | 729 tok/s, gap max 11 ms |

With the cache, a piece reads the shared pages in place, while whole-prompt prefill copies them
back into the staging rows first. Without it chunking costs 4% here: the prompts are short and
arrive together, so the whole-prompt run prefills 8 of them before any decoding starts, and the
chunked run spreads the same 27,216 tokens over 112 mixed steps (token gap median 4.8 → 8.8 ms).
`compute-sanitizer` memcheck: 0 errors on 6 of the mixed prompts at n = 256, 4 rows.

Several prompts per step came after the measurements above, which prefilled one prompt at a time.
It changes little, measured against that version in the same session (3 runs each, chunk 256, 8
rows). On the workloads above the prompts are long enough to fill a step's budget alone, so only a
prompt's last piece shares its step: mixed steps 282 → 274 (mixed prompts) and 112 → 109 (shared
prefix, cache off), throughput within run-to-run spread. With 48 short prompts (40 to 120 tokens,
32 to 128 new tokens) the mixed steps halve, 48 → 23, but tok/s and TTFT stay within the spread
(1540–1572 one at a time, 1536–1583 packed). A row frees up one at a time as sequences end, so after
the first 8 prompts there is rarely more than one prompt to start: here the 8 rows are the limit,
not the prefill. Outputs differ from the one-at-a-time version in 2 of 48 (short) and up to 6 of
24 (mixed) sequences, late, from the different row counts of the mixed steps (see batch
invariance above). memcheck: 0 errors on 12 short prompts with 4 rows at n = 128.

### Lazy KV pages and preemption

Admission used to take pages for a prompt's whole budget, so a sequence that will write 640
tokens holds their pages from its first step, and a small pool runs few rows. With
`LLAMA_LAZY_PAGES=1` (on top of `LLAMA_CHUNK`) a sequence takes pages as it grows:

```bash
LLAMA_CHUNK=256 LLAMA_LAZY_PAGES=1 ./llama_inference ./models/Llama-3.2-1B @prompts.txt 640 8 128
```

- **Admission** takes the prompt's pages only, and waits until they fit with one page to spare
  per running row.
- **Growth.** Before each step or run of decode steps every row gets a page for its position and,
  while pages are free, pages up to 64 positions ahead, so a graph-replayed run is not cut at every
  page boundary. Every row of the batch writes K/V each step, ended or not, so a run stops before
  any row passes its last page.
- **Preemption.** When a row needs a page and none is left, the newest sequence goes (the one in
  prefill first, then the last row admitted). Its pages are released and it waits at the head of
  the queue with its prompt and the tokens it has produced; it comes back through chunked prefill
  over all of them, and its next token continues the sequence (the tokens it already gave are not
  given again). Its full pages are published to the prefix cache first, so if they are still
  cached when it comes back, only the rest is prefilled.

Workload: 24 book excerpts of 300 to 700 tokens (12,000 in total) with budgets of 384 to 640 new
tokens, 8 rows, chunk 256, prefix cache on, all queued at the start. `scripts/lazy_matrix.ps1`, 3
interleaved runs per setting. Pool 336 is what the engine allocates for this workload; same =
outputs identical to the reservation run at 336 pages:

| pool (pages) | allocation | tok/s | rows per step | preemptions | prefilled again | TTFT median | gap max | same |
|---|---|---|---|---|---|---|---|---|
| 336 | reserved | 1450–1473 | 6.63 | | | 2509–2570 ms | 10.7–10.9 ms | 24/24 |
| 336 | lazy | 1443–1470 | 6.63 | 0 | | 2527–2533 ms | 10.3–10.9 ms | 24/24 |
| 192 | reserved | 1108–1110 | 4.65 | | | 3992–4060 ms | 10.3–10.8 ms | 22/24 |
| 192 | lazy | 1304–1317 | 5.83 | 8 | 5576 tokens | 2715–2760 ms | 1109–1125 ms | 21/24 |
| 128 | reserved | 770–775 | 2.93 | | | 6477–6628 ms | 10.1–10.5 ms | 20/24 |
| 128 | lazy | 968–980 | 4.02 | 12 | 7820 tokens | 4458–4496 ms | 1228–1271 ms | 22/24 |
| 96 | reserved | 653–659 | 2.46 | | | 7797–7850 ms | 10.0–10.7 ms | 22/24 |
| 96 | lazy | 764–775 | 2.97 | 10 | 8000 tokens | 6586–6658 ms | 1438–1458 ms | 22/24 |

On a smaller pool lazy pages run 17–27% more tokens per second, from more rows per step, and the
median first token comes 1.2–2 s sooner. The price is the preempted sequences: each waits until
pages free up and then prefills its prompt and tokens again, so the longest gap between two of a
sequence's tokens goes from ~10 ms to 1.1–1.5 s. Here the published pages rarely survive until the
sequence comes back: the pool is short of pages, so LRU eviction hands them out first, and 5576 to
8000 tokens are prefilled again. When they do survive the recompute is small: 6 of these prompts
at 96 new tokens, 4 rows, 56 pages, chunk 128, 1 preemption: 1 token prefilled again with the
prefix cache, 769 without. With room to spare (336 pages) lazy pages never preempt and give the
same tokens as reservation, 24/24; the decode runs cut at page boundaries cost nothing measurable.
The outputs that differ under pressure are the batch-invariance effect of
[Chunked prefill](#chunked-prefill): different admission times give different mixed-step row
counts, and a recomputed sequence's last tokens go through the prefill GEMM instead of the GEMV
(the reservation runs at 192 to 96 pages differ just as often). `compute-sanitizer` memcheck: 0
errors on the 56-page run with and without the prefix cache.

### Prompt-lookup decoding

One sequence decodes at ~280 tok/s and each GEMV already reads its weights as fast as a plain
sequential read, so more tokens per second need more than one token per step. With
`LLAMA_LOOKUP=k` (single-prompt mode) drafts come from the context itself, with no draft model:

```bash
LLAMA_LOOKUP=7 ./llama_inference ./models/Llama-3.2-1B "The future of AI is" 400
```

- **Drafts** (`decode_lookup`). Find the latest earlier occurrence of the context's last 3 tokens
  (then 2, then 1) and take up to k of the tokens that followed it.
- **Verify in the batched decode step.** The current token and the drafts are k + 1 rows of one
  graph-replayed batched step: row b consumes token b at position pos + b, and every row's page
  table is the sequence's own contiguous cache. The QKV epilogue writes all rows' K/V before
  the attention kernel runs, so row b attends to the drafts before it. Draft b is accepted if
  row b − 1 predicted it; the first row that disagrees gives the next token, so a step yields
  accepted + 1 tokens. The K/V of rejected rows are overwritten by the next step.
- **Same tokens as plain decode.** The batched step is batch-invariant (see
  [Batched decode](#batched-decode)): a row's result does not depend on the other rows, so the
  text is identical to plain greedy decode, checked on every run below.
- **Draft cap.** A step costs more with more rows (2 rows the same as one, 8 rows 1.26×), so after
  a miss the cap drops to the accepted count plus one, and returns to k after a full accept.
  The host waits on every step (the next drafts depend on it), so steps are not pipelined.

`scripts/lookup_bench.ps1`, 400 new tokens, 2 interleaved runs (same = identical to plain decode,
all runs):

| prompt | plain | k = 2 | k = 4 | k = 7 | tokens per step (k = 7) |
|---|---|---|---|---|---|
| code: a 60-line class to "rename a member" | 263–274 tok/s | 562–584 | 751–793 | 1097–1112 | 5.54 (79% accepted) |
| book: a 1000-token excerpt to continue | 274 | 571–580 | 653–739 | 751–807 | 3.69 (73%) |
| free: "The history of the Roman Empire" | 265–273 | 482–511 | 568–580 | 658–699 | 2.81 (68%) |

These are the cases lookup is good at, and they are partly the base model's own failure: the
1B base model does not rename anything, it copies the class verbatim, and greedy continuation of
the book and of the free prompt falls into a loop that repeats a sentence, which the drafts then
predict. Over the first 64 tokens of the book and free prompts, before the loop, only 13–17% of
drafts are accepted (1.07–1.17 tokens per step; 64-token runs are too short to time reliably).
Counting ("1, 2, … 10," and 1000 new tokens) gets every comma right and no number: 50% accepted,
1.50 tokens per step, 282–284 → 407–416 tok/s.

When nothing is accepted the cap stays at 1 draft: a 2-row step with the host waiting costs
3.72–3.79 ms against 3.58–3.64 ms for a pipelined single-row step (1000 tokens, 3 runs), so the
worst case is ~4% slower than plain decode. A fixed k = 7 gave 1158–1232 tok/s on the code
prompt but would run every step at 8 rows, 1.26× the cost, when drafts miss. `compute-sanitizer`
memcheck: 0 errors with k = 7.

### Chunked prefill and prefix caching on the quantized cache

Both used to need the engine's FP16 cache: the prefill attention reads FP16 K/V, and a cached
prefix or a prompt's earlier pieces exist only as quantized pages. With `LLAMA_KV` they now work:

- **Dequantize into the staging rows** (`dequant_kv`, added to the kv-cache-lab file). One block
  per position turns a sequence's INT8 / FP8 / KIVI4 pages back into FP16 rows; for KIVI4, K past
  the last full page comes from the sequence's residual slot. A prefill after a cached prefix
  dequantizes the shared pages into its staging rows, where the FP16 path copies them.
- **Mixed step**: every row's new K/V go to a scratch buffer and one `append_kv` call writes them
  into their pages. The decode rows then attend through the quantized pages as before. Each
  piece gets its prompt's earlier positions dequantized into the staging rows, its own new rows
  appended in FP16, and the prefill attention over those.
- So a prompt's own rows are FP16 inside its piece, as in a whole-prompt prefill, while the cached
  prefix and the earlier pieces are read quantized, as decode reads them.
- Unit test: K/V appended into scattered pages (in two calls, so KIVI4 has a residual) and
  dequantized come back within half a quantization step of each value, and KIVI4's residual
  positions exactly. `compute-sanitizer` memcheck: 0 errors with INT8 and KIVI4 on 4
  shared-prefix prompts at chunk 128 and on the 56-page preemption case.

Found on the way: `init` reserved the split-attention workspace for `max_batch` rows only, but
fewer rows can take more splits (5 rows at 1765 positions need 2240 partial rows, 8 rows 2048),
so capturing the 5-row graph tried to allocate inside the capture and failed. It now reserves for
every row count.

16 prompts sharing a 1500-token prefix plus 200 tokens of their own, 64 new tokens, 8 rows, one
run each. Match = characters of generated text (236 on average) before the first difference from
the FP16 cache with whole-prompt prefill and no prefix cache, mean over the 16:

| cache | prefix cache, chunk | tok/s | prompt tokens prefilled | gap max | match |
|---|---|---|---|---|---|
| INT8 | off, off | 769 | 27216 | 336 ms | 163 |
| INT8 | on, off | 1323 | 5136 | 85 ms | 165 |
| INT8 | off, 256 | 751 | 27216 | 10.5 ms | 166 |
| INT8 | on, 256 | 1212 | 6608 | 12.9 ms | 159 |
| KIVI4 | off, off | 773 | 27216 | 333 ms | 55 |
| KIVI4 | on, off | 1246 | 5136 | 86 ms | 48 |
| KIVI4 | off, 256 | 722 | 27216 | 12.0 ms | 60 |
| KIVI4 | on, 256 | 1236 | 6608 | 13.4 ms | 57 |

Neither the prefix cache nor chunking moves the agreement with FP16 beyond the spread within a
type (FP8: 109–123 over the same four settings; the FP16 cache itself with prefix cache or chunk:
225–226 of 236). With chunking, prompts start before the first one has finished and published its
pages, so fewer find them cached (6608 prompt tokens prefilled against 5136).

On the 24 mixed prompts (500 to 8000 tokens, chunk 256, 2 runs) the longest gap between two
tokens drops from 538–547 ms to 13.4–13.9 ms for INT8 and KIVI4, as for FP16, and throughput goes
from 869–870 to 895–899 tok/s (INT8) and 878–882 to 893–894 (KIVI4). The mixed steps take as long
as with the FP16 cache (2836–2894 ms in total). The dequantization grows with the prompt: a single
32K prompt prefilled in pieces of 256 takes 2096 ms with INT8 and 2128 ms with KIVI4 against
1918 ms with the FP16 cache (+9–11%, about 1.4 ms a piece), and in pieces of 1024 1727 and 1741
against 1682 (+3%). A prefill kernel that reads the quantized pages itself would remove that;
see the next section for how far it does.

### Prefill attention over the quantized pages

`LLAMA_DIRECT_PREFILL=1` (with `LLAMA_KV`) skips the staging rows: the Tensor Core prefill kernel
reads a cached prefix or a prompt's earlier pieces straight from their INT8 / FP8 / KIVI4 pages
and its own new rows from FP16. It is opt-in because it only wins for INT8 and FP8 at one chunk size.

- **The K/V source is a template parameter** of `flash_prefill_kernel`; the math is unchanged.
  The FP16 cache source is the old cp.async loader. The quantized source copies a tile's raw
  bytes and scales (8.5 KB for INT8, 4.8 KB for KIVI4) into a shared-memory stage one tile ahead
  by cp.async. Before the tile is used, the block turns the stage into the FP16 tile with
  dequant_kv's arithmetic (KIVI4's partial last page from the residual slot). The two raw
  stages reuse Q's space once Q is in registers, so a block needs 33 KB (INT8) or 26 KB
  (KIVI4) instead of 42 / 34 KB.
- **Bit-identical to dequant + staging.** The unit test checks it for all four formats, with
  the boundary between pages and FP16 rows at 70 and 33, so the KIVI4 residual page is crossed.
  End to end, the generated text is identical with and without the flag for every format, on
  16 shared-prefix prompts (prefix cache) and 6 mixed prompts at chunk 256.

How it got there, chunk 256, 32K prompt (time in mixed steps; rows from different sessions, which drift by up to 2%):

| version | INT8 | KIVI4 | FP16 pool |
|---|---|---|---|
| dequant + staging (default) | 2072–2076 ms | 2106–2120 ms | 2082–2094 ms |
| plain loads, dequantized on the way into shared memory | 2587–2589 | 3215–3226 | 2422 |
| raw bytes by cp.async one tile ahead, converted in shared memory | 2010–2012 | 2201–2202 | 1892–1896 |
| + one block per KV head (4 Q heads, 32 positions, 8 warps) | 2149–2155 | 2239–2243 | 2033 |
| one Q head per block again, raw stages in Q's space (final) | 1993–2018 | 2175–2183 | |

Plain loads exposed the latency: even the FP16 pool, with nothing to convert, ran 14% slower
than with staging. cp.async brought the FP16 pool level with the engine's own FP16 cache
(1892–1896 against 1901–1907 ms). What remains for INT8 and KIVI4 is the conversion, repeated by
every block that reads a tile: a 256-row piece has 4 blocks of query rows × 32 Q heads, so each
tile is dequantized 128 times, where dequant_kv does it once. Putting the 4 Q heads that share a
KV head in one block halves that, but halves the block count too, and at chunk 256 it was slower;
it is not kept. The final kernel uses 167 registers, no spills.

The final kernel against staging, same session, interleaved (3 runs at chunk 256, 2 at the others):

| chunk | engine FP16 | INT8 staging | INT8 direct | FP8 staging | FP8 direct | KIVI4 staging | KIVI4 direct |
|---|---|---|---|---|---|---|---|
| 128 | 2402–2412 ms | 2697–2719 | 2870–2927 | 2678–2720 | 2773–2781 | 2773–2795 | 3037–3040 |
| 256 | 1892–1913 | 2057–2078 | 1993–2018 | 2055–2080 | 1932–1938 | 2109–2111 | 2175–2183 |
| 512 | 1757–1764 | 1841 | 1900 | 1840–1848 | 1826–1832 | 1856–1873 | 2154–2165 |
| 1024 | 1677–1682 | 1719–1729 | 1851–1856 | 1716–1721 | 1783–1786 | 1732–1733 | 1970–1980 |

It wins only where the conversion is cheap and the grid is the right size: FP8, whose bytes
convert to FP16 pairs in one instruction, −6% at chunk 256 (from +8% over the FP16 cache to
+2%) and −1% at 512; INT8 −2 to −4% at 256 only; KIVI4, with a scale and offset per value, never.
Larger pieces have more blocks converting the same tiles, and the conversion outgrows the staging
rows it saves. At 128 the grid is 64 blocks for 70 SMs, each walking up to 500 tiles one after
another with the conversion between two barriers on every tile, while dequant_kv is spread over
the whole GPU. With the flag off the FP16 path is the same kernel through the template: 2K
prefill 50.3–52.5 ms before and 50.3–53.8 after (5 interleaved runs). `compute-sanitizer`
memcheck: 0 errors with INT8 and KIVI4, prefix cache and chunk 128.

### Sampling

`LLAMA_TEMP` (0, the default, is greedy), `LLAMA_TOP_P` (default 1) and `LLAMA_SEED` (default 0)
work in single-prompt mode, batch mode and with `LLAMA_LOOKUP`:

```bash
LLAMA_TEMP=0.8 LLAMA_TOP_P=0.9 LLAMA_SEED=1 ./llama_inference ./models/Llama-3.2-1B @prompts.txt 256
```

- **Counter-based random numbers.** The number for a draw is splitmix64 of (seed, the sequence's
  index in the prompts file, the position of the token being drawn), not a generator state that
  advances. A sequence therefore draws the same tokens whatever else is in its batch, and the
  sampler needs no state across steps, so it runs inside the captured decode graph like the
  argmax it replaces (it reads the position from the device, writes the next input token).
- **Top-p without a sort.** One 1024-thread block per row works on s = (logit − max) / T. The kept
  set is every token with s ≥ x, where x is the largest threshold whose mass (the sum of e^s over
  s ≥ x) is still ≥ top_p of the total, found by 24 rounds of bisection, each one pass over the
  128K logits. Ties at the threshold are kept.
- **Pick in index order.** u in [0, kept mass) is located through an inclusive scan of
  per-thread sums over contiguous chunks; the one thread whose chunk holds u walks it. Every
  reduction runs in a fixed order, so the same logits always give the same token.
- **Lookup drafts stay valid.** Row b of a verify step draws position pos + b + 1 with the same
  number plain decode would use there, so a draft is accepted when the sampled token equals it
  and the text is the same as plain sampling.

Unit test: one row of 1000 logits drawn 40000 times (a different position each), T = 0.7, top-p
= 0.8: every token lands in the CPU's top-p set (141 tokens), the largest frequency error is 2.33
standard deviations and the total variation from the truncated softmax 0.023, about what 40000
draws give by chance (≲0.024); a top-p of 10⁻⁶ returns the argmax; the same seed gives the same
draws; and a row drawn through the decode-graph path (position on the device) gets the same token
as through the explicit-position path.

Same text, T = 0.8, top-p 0.9 (12 short prompts, 40 tokens, unless noted):

| run against 8 rows, seed 1 | identical |
|---|---|
| 1 row, 3 rows, static batches, prefix cache off, CUDA Graph off | 12 / 12 each |
| seed 2 | 0 / 12 |
| prompt lookup k = 7 against plain sampling, single prompt, 200 tokens | 4 / 4 prompts |
| 24 prompts, 300 tokens, chunk 256: lazy pages (no preemption) against reserved | 8 / 24; 24 / 24 with `LLAMA_NO_STREAM_K=1` |
| the same, 64-page pool (19 preemptions), stream-K off | 1 / 24 (greedy: 22 / 24) |
| the same, whole-prompt prefill against chunk 256, stream-K off | 2 / 24 |

The decode steps are batch-invariant, so batch size does not change the text. Anything that
changes a logit in its last bits does: stream-K's split of a mixed-step GEMM depends on the
step's row count, a chunked prompt's attention runs over pages piece by piece, and a preempted
sequence's tokens are recomputed by the prefill kernels, not the decode ones. Greedy decode only
changes a token where the top two nearly tie, which on this text is rare; a sampled draw changes
whenever u falls within that last-bit difference of a boundary, and from there the text diverges.
A top-p of 10⁻⁶ matches greedy on 9–11 of 12
prompts depending on the seed: the rest hit two tokens with the same FP16 logit, which greedy
breaks to the lower index and sampling at random.

Cost (decode, 300 new tokens): one sequence 267–275 → 263 tok/s (~0.1 ms per token); 8 rows
218–220 → 211–212 steps/s, 4.55 → 4.73 ms per step (~4%), of which the bisection is most: with
top-p 1 the step is 4.60 ms. `compute-sanitizer` memcheck: 0 errors on the unit tests, batch mode
with chunk 64, and lookup with sampling.

### Persistent decode GEMVs

The last idea for the decode step was a persistent kernel: one launch that streams every
layer's weights, so the step has no kernel boundaries. Before building it into the engine I
measured the part it could win in `tests/bench_persist.cu`: 16 layers of the four decode GEMVs
(QKV with RMSNorm, o with the residual, gate/up with RMSNorm and SwiGLU, down with the
residual), attention and the LM head left out, 1.95 GB of distinct weights.

- **Graph**: the engine's GEMV kernels, 64 launches in one CUDA graph.
- **Persistent**: one cooperative launch, one block per SM, a grid barrier between GEMVs
  (atomic arrival count and a generation flag). Each block streams its share of every GEMV,
  in 64-row × 64-column units, through a cp.async ring in shared memory. The ring runs ahead
  across the barrier, because the next GEMV's weights don't depend on the activations. After a
  barrier every block rebuilds the GEMV's input from FP32 partial sums: the residual add, the
  RMSNorm, or SwiGLU. Partial sums are added with atomicAdd, so the order is not fixed;
  the engine would need a fixed-order reduction on top. The first GEMV matches `launch_gemv`
  to 7.5e-6.
- **Ceilings**: a plain read kernel over the same 64 buffers, once as 64 launches and once as
  a single launch.

Best of 30 per run, 4 runs:

| | ms | GB/s |
|---|---|---|
| plain read, one launch | 2.300–2.309 | 843–846 |
| plain read, 64 launches | 2.494–2.508 | 776–780 |
| graph (engine GEMVs) | 2.518–2.526 | 770–773 |
| persistent, ring of 10 units (80 KB) | 2.542–2.558 | 761–766 |
| persistent, ring of 6 units | 2.553–2.564 | |
| persistent, ring of 4 units | 2.561–2.579 | |
| persistent, 32-row units, ring of 8 | 2.569–2.583 | |

The graph's GEMVs are within 1% of reading the same 64 buffers with 64 launches; the gap to
one launch, 8.5%, is what the kernel boundaries cost, about 3.3 µs each. The persistent kernel
doesn't recover it. Timed with `%globaltimer` inside the kernel, each GEMV spends on average
1.8–2.3 µs waiting at the barrier and 2.2 µs rebuilding its input in every block, then streams
its weights at the full rate (35.8 µs on average with the ring of 10). A barrier plus the input
costs about as much as a kernel boundary, and every GEMV needs one, because each needs the whole
previous output. Hiding it would mean deep enough prefetch to keep DRAM busy through ~4 µs per
GEMV, while the input vector (16 KB for down) already takes shared memory from the ring. On top
of that comes the fixed-order reduction the engine needs. So it stays a benchmark.

## Known Optimization Opportunities

Done:
- **Weight pre-transpose** (see [Weight Transpose at Load Time](#weight-transpose-at-load-time)): 3.5× decode.
- **Decode GEMV** (see [GEMM Optimization Path](#gemm-optimization-path)): another 2.9–4.2× decode. The large projections run at 92–95% of DRAM bandwidth.
- **Fused QKV projection**: W_q | W_k | W_v concatenated at load time into one `[hidden, 3072]` matrix. A split kernel writes Q to its buffer and K/V straight into the KV cache, which replaces the two cache copies. +5.6% decode, −4 ms prefill.
- **Split-KV decode attention** (see [Split-KV Decode Attention](#split-kv-decode-attention)): decode attention at kv_len 2032 goes from 465 to 24.5 µs per layer, and 2K-context decode from ~125 to ~225 tok/s.
- **Tensor Core prefill attention** (see [Tensor Core Prefill Attention](#tensor-core-prefill-attention)): FlashAttention-lite v5 ported with causal tile skip, GQA, query offset and strided KV. Prefill attention at 2002 tokens goes from 448 to 3.9 ms, and the 2K-token prefill from ~715 to ~275 ms.
- **Fused gate/up projection** (see [Fused gate/up projection](#fused-gategup-projection)): W_gate and W_up interleaved in 32-column groups; decode runs one GEMV with SwiGLU in its epilogue, prefill one wmma GEMM. +2.4% decode at 128 tokens, −12.6% prefill at 2002 tokens.
- **CUDA Graph decode** (see [CUDA Graph decode](#cuda-graph-decode)): one captured step replayed per token, positions read on the device, argmax writes the next input token, host one step behind. Idle per step 550 → 168 µs; +10% decode at 128 tokens.
- **Multi-block argmax** (see [Argmax](#argmax)): 64 blocks over the FP16 logits, last-block reduction, ties to the lower index. 69.7 → 2.5 µs per token; +1.5% decode at 1000 tokens.
- **Fused RMSNorm and residual adds** (see [Fused RMSNorm and residual adds](#fused-rmsnorm-and-residual-adds)): RMSNorm in the prologue of the GEMV that consumes it, residual add in the epilogue of the GEMV that produces it, bit-identical. 196 → 131 kernels per decode step; +3.7% decode at 1000 tokens.
- **QKV split and RoPE in the GEMV epilogue** (see [QKV split and RoPE in the GEMV epilogue](#qkv-split-and-rope-in-the-gemv-epilogue)): one 64-column GEMV block is one head, so it rotates Q/K itself and writes Q, K and V to their destinations, bit-identical. 131 → 83 kernels per decode step; +1.6% decode at 1000 tokens.
- **Block-tiled mma.sync prefill GEMM** (see [Prefill GEMM](#prefill-gemm)): shared-memory tiles reused by 8 warps, 3-stage cp.async, swizzled `ldmatrix`, `mma.sync`. 13–15 → 70–78 TFLOPS; 2K-token prefill ~236 → ~55 ms.
- **Prefill GEMM block order** (see [Prefill GEMM block order](#prefill-gemm-block-order)): row tiles of one column strip run together, so B is read from DRAM about once. gate/up 2.65 → 1.52 ms; 2K-token prefill ~78 → ~60 ms.
- **Prefill GEMM epilogue** (see [Prefill GEMM epilogue](#prefill-gemm-epilogue)): tile staged in shared memory, 16-byte stores, residual add (o, down) and SwiGLU (gate/up) in the epilogue, bit-identical. 210 → 162 prefill kernels; 2K-token prefill ~58 → ~54 ms.
- **Prefill GEMM tail** (see [Prefill GEMM tail (stream-K)](#prefill-gemm-tail-stream-k)): the tiles of a partial last wave are split along k over all slots, last-arriving block sums the parts in a fixed order. Prefill −16% at 1027 tokens, −12–13% at 134 and 514, −5% at 1996.
- **Decode attention merge** (see [Split-KV Decode Attention](#split-kv-decode-attention)): the last block loads all split partials up front instead of one split at a time, same summation order, bit-identical. 25.6 → 12.8 µs per layer at kv_len ~1900; +3% decode at 1000 tokens.
- **Batched decode** (see [Batched decode](#batched-decode)): up to 8 sequences per step, each weight read once for all of them, each sequence's output identical to running it alone. 8 sequences: ~1770 tok/s, 6.3× one sequence.
- **Paged KV cache and continuous batching** (see [Paged KV cache and continuous batching](#paged-kv-cache-and-continuous-batching)): 32-position KV pages with a page table per row; a finished sequence's row and pages go to the next prompt. 32 prompts with mixed budgets: 1005 → ~1440 tok/s against static batches, peak KV 111 pages instead of 248 reserved; same step cost, every output identical to running alone.
- **Prefix caching** (see [Prefix caching](#prefix-caching)): full prompt pages are cached under their prefix and shared by later prompts, with reference counts and LRU eviction. 32 questions after one system prompt: 14843 → 955 prompt tokens prefilled, prefill 462 → 203 ms, 1300 → ~1480 tok/s.
- **Quantized KV cache** (see [Quantized KV cache](#quantized-kv-cache)): INT8, FP8 and KIVI4 pages with kv-cache-lab's append and decode attention kernels, measured to 32K positions. 8 rows × 32K: 548 → 827 (INT8) and 1034 (KIVI4) tok/s, KV 8040 → 4271 and 2391 MB, perplexity +0.06% and +0.96%.
- **Chunked prefill** (see [Chunked prefill](#chunked-prefill)): a prompt is prefilled in pieces inside the decode steps, the prefill attention reads K/V through the page table. 24 mixed prompts, 8 rows, chunk 256: longest token gap 525–560 → 13–14 ms, 815–839 → 846–876 tok/s.
- **Lazy KV pages and preemption** (see [Lazy KV pages and preemption](#lazy-kv-pages-and-preemption)): pages taken as a sequence grows; when none is left the newest sequence is preempted and recomputed through chunked prefill. 24 decode-heavy prompts, 8 rows, 128-page pool: 770–775 → 968–980 tok/s, 2.93 → 4.02 rows per step, preempted sequences stall 1.1–1.5 s.
- **Prompt-lookup decoding** (see [Prompt-lookup decoding](#prompt-lookup-decoding)): drafts from the context's own n-grams, verified as rows of one batched decode step, same text as plain greedy. Copying a 60-line class: 263–274 → 1097–1112 tok/s at k = 7; ~4% slower at worst when no draft is right.
- **Chunked prefill and prefix caching on the quantized cache** (see [Chunked prefill and prefix caching on the quantized cache](#chunked-prefill-and-prefix-caching-on-the-quantized-cache)): pages dequantized into the FP16 staging rows for the prefill attention. 16 shared-prefix prompts with INT8: 769 → 1323 tok/s with the prefix cache; 24 mixed prompts: longest token gap ~540 → ~14 ms with chunking; agreement with FP16 unchanged.
- **Prefill attention over the quantized pages** (see [Prefill attention over the quantized pages](#prefill-attention-over-the-quantized-pages)), opt-in: raw tiles copied by cp.async and dequantized in shared memory, bit-identical to the staging path. 32K prompt at chunk 256: FP8 2055–2080 → 1932–1938 ms (−6%), INT8 −2 to −4%, KIVI4 +3%; slower at chunk 128 and 1024, where block count or repeated conversion dominates.
- **Sampling** (see [Sampling](#sampling)): temperature and top-p with random numbers hashed from (seed, sequence, position), inside the decode graph; the same text alone, in any batch and with lookup drafts. ~4% of step time at 8 rows.

Not implemented yet, in the order the measurements suggest:

1. **Decode step** — a layer is now 5 kernels (QKV, attention, o, gate/up, down), and a step is 83. In nsys (graph node trace, steps 101–999 of a 1000-token run) a step spans ~3.28 ms, of which ~28 µs is idle, and the GEMVs take ~3.12 ms for 2.47 GB of weights (~790 GB/s). Each GEMV is already as fast as a plain sequential-read kernel over the same number of bytes: QKV reads 12.6 MB in 18.4 µs and a plain read of 12 MB also takes 18.4 µs, gate/up reads 67 MB in 83.9 µs against 83.4 µs for 64 MB, and the LM head reaches 829 GB/s where the plain read tops out at ~830. What is left is the ramp-up of the small GEMVs (8–13 MB run at 640–680 GB/s), ~150 µs per step at most. Three tries did not move it:
   - Programmatic dependent launch (each GEMV launched early, waiting on `griddepcontrol.wait`): step span 3.28 → 3.29 ms. There is almost no idle time left to hide.
   - The same plus an L2 prefetch of each block's weight rows before the wait: decode ~282 → ~238 tok/s.
   - Loading the first 4 weight rows per thread into registers before the RMSNorm prologue: step span 3.28 → 3.30 ms in nsys, and +0.6% end to end over 6 interleaved runs, within run-to-run spread.

   A persistent kernel was the remaining idea; measured in isolation it is 1–2% slower than the graph (see [Persistent decode GEMVs](#persistent-decode-gemvs)), so it was not built into the engine.

2. **Scheduling around prefill** — Preemption recomputes; swapping a preempted sequence's pages to host memory would avoid the 5576–8000 recomputed tokens at the price of PCIe copies, and the victim is simply the newest sequence. Lazy pages need chunked prefill. Prefix caching matches whole pages only, so up to 31 shared tokens past the last full page are prefilled again. With the quantized cache a chunked prompt's earlier pieces are dequantized for every piece (+9–11% prefill time for a 32K prompt in pieces of 256); reading the pages in the attention kernel saves 2–6% (INT8, FP8) at chunk 256 only, because every block of query rows converts the same tiles again. A prefill split over the KV length, as decode is, would give small pieces more blocks. Chunked prefill does not yet shrink the activation buffers, which are still sized for the longest prompt.

3. **Speculative decoding with a draft model** — Prompt-lookup drafts only help when the output repeats its context (13–17% accepted on fresh text). A draft model would propose tokens for any text, but Llama 3.2 1B is already the smallest of its family, so it would need a smaller model with the same tokenizer or self-drafting (e.g. early-exit layers). Verification would reuse the batched step.

## Limitations

- Output is not batch-invariant: stream-K's split of a prefill GEMM depends on the row count, so a prompt prefilled after a cached prefix can round differently from a full prefill and, rarely, change a greedy token (`LLAMA_NO_STREAM_K=1` restores it; see [Prefix caching](#prefix-caching)). Sampled text is far more sensitive to this than greedy text, and also changes with chunked prefill and preemption (see [Sampling](#sampling)).
- Batch mode runs up to 8 rows. A prompt's KV pages for its whole budget are reserved when it is admitted unless `LLAMA_LAZY_PAGES=1`, and without `LLAMA_CHUNK` its prefill pauses the other rows' decoding.
- Model shape is hardcoded in `llama_config.h` for Llama 3.2 1B, with `max_seq_len` = 131072; contexts are measured to 32K.
- `LLAMA_KV` works in batch mode only; by default prefill attention runs on FP16 staging rows, with a cached prefix or a chunked prompt's earlier pieces dequantized into them (`LLAMA_DIRECT_PREFILL=1` reads the pages instead).
- Special-token strings in the prompt text (e.g. a literal `<|eot_id|>`) are tokenized as plain text; HF matches them as added tokens first.

## License

MIT

## Acknowledgments

- [Meta AI](https://ai.meta.com/) for the Llama model family
- [Tri Dao](https://tridao.me/) for the Flash Attention algorithm
- NVIDIA for CUDA, wmma intrinsics, and NSight profiling tools
