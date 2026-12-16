// ============================================================
//  CUDA LLM Inference Engine — Llama 3.2 1B
//
//  End-to-end: load model → tokenize → prefill → decode → print
//
//  Usage: ./llama_inference <model_dir> "prompt text" [max_tokens]
//         ./llama_inference <model_dir> @prompts.txt [max_tokens] [rows] [kv_pages]
//    @file: one prompt per line, continuous batching over up to MAX_DECODE_BATCH rows
//
//  model_dir should contain:
//    - model.safetensors (or model-00001-of-*.safetensors)
//    - tokenizer.json
// ============================================================

#include "utils/cuda_utils.cuh"
#include "model/llama_config.h"
#include "model/inference.h"
#include "model/weight_loader.h"
#include "model/tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <fstream>

static void print_gpu_info() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %.1f GB, %d SMs)\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.multiProcessorCount);
}

static void print_config() {
    using C = LlamaConfig;
    printf("Model: Llama 3.2 1B (L=%d, H=%d, Q=%d, KV=%d, D=%d, FFN=%d, V=%d)\n",
           C::num_layers, C::hidden_size,
           C::num_q_heads, C::num_kv_heads, C::head_dim,
           C::intermediate_size, C::vocab_size);
}

static int run_batch(const std::string& model_dir, const std::string& path, int max_new_tokens,
                     int rows, int kv_pages);
static void set_sampling_from_env(LlamaInference& engine);

int main(int argc, char** argv) {
    // ---- Parse arguments ----
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model_dir> \"prompt\" [max_tokens]\n", argv[0]);
        fprintf(stderr, "       %s <model_dir> @prompts.txt [max_tokens] [rows] [kv_pages]\n", argv[0]);
        fprintf(stderr, "  model_dir: directory with model.safetensors and tokenizer.json\n");
        fprintf(stderr, "  prompt: input text\n");
        fprintf(stderr, "  max_tokens: max new tokens to generate (default: 128)\n");
        return 1;
    }

    std::string model_dir = argv[1];
    std::string prompt = argv[2];
    int max_new_tokens = (argc > 3) ? atoi(argv[3]) : 128;
    if (!prompt.empty() && prompt[0] == '@')
        return run_batch(model_dir, prompt.substr(1), max_new_tokens, argc > 4 ? atoi(argv[4]) : 0,
                         argc > 5 ? atoi(argv[5]) : 0);

    printf("=== CUDA LLM Inference Engine ===\n");
    print_gpu_info();
    print_config();
    printf("\n");

    // ---- Step 1: Load tokenizer ----
    printf("--- Loading tokenizer ---\n");
    Tokenizer tokenizer;
    std::string tok_path = model_dir + "/tokenizer.json";
    if (!tokenizer.load(tok_path)) {
        fprintf(stderr, "Failed to load tokenizer: %s\n", tokenizer.error().c_str());
        return 1;
    }
    printf("\n");

    // ---- Step 2: Tokenize prompt ----
    printf("--- Tokenizing ---\n");
    std::vector<int> prompt_tokens = tokenizer.encode(prompt, /*add_bos=*/true);
    printf("Prompt: \"%s\"\n", prompt.c_str());
    printf("Tokens: %zu [", prompt_tokens.size());
    for (size_t i = 0; i < prompt_tokens.size() && i < 16; i++) {
        printf("%d", prompt_tokens[i]);
        if (i + 1 < prompt_tokens.size()) printf(", ");
    }
    if (prompt_tokens.size() > 16) printf("...");
    printf("]\n\n");

    if (prompt_tokens.empty()) {
        fprintf(stderr, "Empty prompt after tokenization\n");
        return 1;
    }

    int prompt_len = (int)prompt_tokens.size();
    int total_len = prompt_len + max_new_tokens;
    if (total_len > LlamaConfig::max_seq_len) {
        total_len = LlamaConfig::max_seq_len;
        max_new_tokens = total_len - prompt_len;
        printf("Warning: clamped total length to %d (max_seq=%d)\n",
               total_len, LlamaConfig::max_seq_len);
    }

    // ---- Step 3: Load model weights ----
    printf("--- Loading model weights ---\n");
    LlamaWeights weights{};
    WeightLoader loader;

    auto t_load_start = std::chrono::high_resolution_clock::now();
    if (!loader.load(model_dir, weights)) {
        fprintf(stderr, "Failed to load weights: %s\n", loader.error().c_str());
        return 1;
    }
    auto t_load_end = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
    printf("Weight loading: %.1f ms\n\n", load_ms);

    // ---- Step 4: Initialize inference engine ----
    printf("--- Initializing inference ---\n");
    LlamaInference engine;
    // LLAMA_LOOKUP=k: prompt-lookup decoding with up to k drafts per step (LLAMA_LOOKUP_NGRAM=n, default 3)
    const char* lk = getenv("LLAMA_LOOKUP");
    const int lookup = lk ? std::max(0, std::min(atoi(lk), MAX_DECODE_BATCH - 1)) : 0;
    const char* lng = getenv("LLAMA_LOOKUP_NGRAM");
    const int ngram = lng ? std::max(1, atoi(lng)) : 3;
    engine.init(total_len, lookup + 1, cdiv(total_len, KV_PAGE));
    set_sampling_from_env(engine);
    engine.set_use_flash(true);
    engine.set_use_wmma(true);
    // LLAMA_NO_GRAPH=1 launches every decode kernel individually (for A/B runs and profiling)
    // LLAMA_NO_STREAM_K=1: prefill GEMMs without stream-K, whose split depends on the row count
    const char* no_sk = getenv("LLAMA_NO_STREAM_K");
    if (no_sk && no_sk[0] == '1') set_gemm_mma_stream_k(false);
    const char* no_graph = getenv("LLAMA_NO_GRAPH");
    engine.set_use_graph(!(no_graph && no_graph[0] == '1'));
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        bool graph = engine.prepare_decode_graph(weights);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (graph) printf("Decode graph captured: %.1f ms\n", ms);
        else       printf("Decode graph: off\n");
        if (lookup) {
            bool ok = true;
            for (int nb = 1; nb <= lookup + 1; nb++) ok &= engine.prepare_batch_graph(weights, nb);
            printf("Lookup decode: up to %d drafts, %d-gram, graphs %s\n", lookup, ngram, ok ? "captured" : "off");
        }
    }
    printf("\n");

    // ---- Step 5: Prefill ----
    printf("--- Prefill (%d tokens) ---\n", prompt_len);
    engine.set_tokens(prompt_tokens.data(), prompt_len, 0);

    auto t_prefill_start = std::chrono::high_resolution_clock::now();
    engine.forward(weights, prompt_len, /*start_pos=*/0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t_prefill_end = std::chrono::high_resolution_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    printf("Prefill: %.1f ms (%.0f tok/s)\n\n", prefill_ms, prompt_len / (prefill_ms / 1000.0));

    // ---- Step 6: Autoregressive decode ----
    printf("--- Generating (max %d tokens) ---\n", max_new_tokens);
    printf("Prompt: %s", prompt.c_str());
    fflush(stdout);

    std::vector<int> generated;
    auto t_decode_start = std::chrono::high_resolution_clock::now();

    // Print a token; false (stop) on EOS
    auto emit = [&](int token) {
        if (token == tokenizer.eos_id()) {
            printf(" [EOS]");
            return false;
        }
        generated.push_back(token);
        std::string token_str = tokenizer.decode_token(token);
        printf("%s", token_str.c_str());
        fflush(stdout);
        return true;
    };

    // The first token comes from the prefill logits; each decode forward then
    // produces the next one (max_new_tokens forwards in total, as before)
    LlamaInference::LookupStats ls;
    if (max_new_tokens > 0 && emit(engine.sample_next(prompt_len))) {
        if (lookup) {
            std::vector<int> ctx = prompt_tokens;
            ctx.push_back(generated.back());
            ls = engine.decode_lookup(weights, ctx, max_new_tokens - 1, lookup, ngram, emit);
        } else {
            engine.decode_greedy(weights, generated.back(), prompt_len, max_new_tokens, emit);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t_decode_end = std::chrono::high_resolution_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
    printf("\n\n");

    // ---- Step 7: Stats ----
    int gen_tokens = (int)generated.size();
    printf("=== Performance ===\n");
    printf("Prefill:  %d tokens in %.1f ms = %.1f tok/s\n",
           prompt_len, prefill_ms, prompt_len / (prefill_ms / 1000.0));
    if (gen_tokens > 0) {
        printf("Decode:   %d tokens in %.1f ms = %.1f tok/s\n",
               gen_tokens, decode_ms, gen_tokens / (decode_ms / 1000.0));
        printf("Time to first token: %.1f ms\n", prefill_ms);
        if (ls.steps)
            printf("Lookup:   %d steps, %d drafted, %d accepted (%.0f%%), %.2f tokens per step\n", ls.steps,
                   ls.drafted, ls.accepted, ls.drafted ? 100.0 * ls.accepted / ls.drafted : 0.0,
                   (double)(ls.steps + ls.accepted) / ls.steps);
    }
    printf("Total:    %.1f ms\n", prefill_ms + decode_ms);

    // ---- Cleanup ----
    engine.cleanup();
    loader.free_weights(weights);

    printf("\nDone.\n");
    return 0;
}

// ============================================================
//  Batch mode (continuous batching): one prompt per line, any
//  number of them, decoded up to `rows` at a time (default
//  min(prompts, MAX_DECODE_BATCH)); a finished sequence's row goes
//  to the next prompt. A line "N<tab>prompt" caps that prompt at N
//  new tokens (default max_tokens). kv_pages sizes the KV pool
//  (default: rows · max_seq positions). LLAMA_STATIC_BATCH=1 admits
//  prompts only when every row has ended, for comparison;
//  LLAMA_NO_PREFIX_CACHE=1 turns off sharing of cached prompt pages.
//  LLAMA_KV=fp16|int8|fp8|kivi4 keeps the KV cache in kv-cache-lab's
//  pools of that type and decodes with its attention.
//  LLAMA_SCORE=n scores instead of generating: each line's last n tokens
//  are fed by decode steps and their perplexity is printed.
// ============================================================
// LLAMA_TEMP=t (default 0 = greedy), LLAMA_TOP_P=p (default 1), LLAMA_SEED=s (default 0)
static void set_sampling_from_env(LlamaInference& engine) {
    const char* t = getenv("LLAMA_TEMP");
    const char* p = getenv("LLAMA_TOP_P");
    const char* s = getenv("LLAMA_SEED");
    const float temp = t ? (float)atof(t) : 0.0f;
    if (temp <= 0.0f) return;
    const float top_p = p ? (float)atof(p) : 1.0f;
    engine.set_sampling(temp, top_p, s ? strtoull(s, nullptr, 10) : 0);
    printf("Sampling: temperature %.2f, top-p %.2f, seed %s\n", temp, top_p, s ? s : "0");
}

static int run_batch(const std::string& model_dir, const std::string& path, int max_new_tokens,
                     int rows, int kv_pages) {
    std::vector<std::string> prompts;
    std::vector<int> budget;
    {
        std::ifstream f(path);
        if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            int cap = max_new_tokens;
            size_t tab = line.find('\t');
            if (tab != std::string::npos && tab > 0 && line.find_first_not_of("0123456789") == tab) {
                cap = std::min(cap, atoi(line.c_str()));
                line = line.substr(tab + 1);
            }
            prompts.push_back(line);
            budget.push_back(cap);
        }
    }
    const int n = (int)prompts.size();
    if (n < 1) { fprintf(stderr, "No prompts in %s\n", path.c_str()); return 1; }
    const char* static_batch = getenv("LLAMA_STATIC_BATCH");
    const bool refill = !(static_batch && static_batch[0] == '1');
    const char* no_prefix = getenv("LLAMA_NO_PREFIX_CACHE");
    const bool prefix_cache = !(no_prefix && no_prefix[0] == '1');
    if (rows <= 0) rows = std::min(n, MAX_DECODE_BATCH);
    if (rows > MAX_DECODE_BATCH) { fprintf(stderr, "rows must be 1..%d\n", MAX_DECODE_BATCH); return 1; }

    printf("=== CUDA LLM Inference Engine (%d prompts, %d rows, %s batching) ===\n", n, rows,
           refill ? "continuous" : "static");
    print_gpu_info();
    print_config();

    Tokenizer tokenizer;
    if (!tokenizer.load(model_dir + "/tokenizer.json")) {
        fprintf(stderr, "Failed to load tokenizer: %s\n", tokenizer.error().c_str());
        return 1;
    }
    std::vector<std::vector<int>> toks(n);
    int longest = 0;
    for (int i = 0; i < n; i++) {
        toks[i] = tokenizer.encode(prompts[i], /*add_bos=*/true);
        longest = std::max(longest, (int)toks[i].size());
    }
    if (longest + max_new_tokens > LlamaConfig::max_seq_len) {
        max_new_tokens = LlamaConfig::max_seq_len - longest;
        printf("Warning: clamped to %d new tokens (max_seq=%d)\n", max_new_tokens, LlamaConfig::max_seq_len);
        for (int& b : budget) b = std::min(b, max_new_tokens);
    }
    if (max_new_tokens < 1) { fprintf(stderr, "Prompt too long\n"); return 1; }

    LlamaWeights weights{};
    WeightLoader loader;
    if (!loader.load(model_dir, weights)) {
        fprintf(stderr, "Failed to load weights: %s\n", loader.error().c_str());
        return 1;
    }

    LlamaInference engine;
    if (const char* kv = getenv("LLAMA_KV")) {
        const std::string f = kv;
        if (f == "fp16") engine.set_kv_format(KvType::FP16);
        else if (f == "int8") engine.set_kv_format(KvType::INT8);
        else if (f == "fp8") engine.set_kv_format(KvType::FP8);
        else if (f == "kivi4") engine.set_kv_format(KvType::KIVI4);
        else { fprintf(stderr, "LLAMA_KV must be fp16, int8, fp8 or kivi4\n"); return 1; }
    }
    if (!engine.init(longest + max_new_tokens, rows, kv_pages)) return 1;
    set_sampling_from_env(engine);
    if (const char* sc = getenv("LLAMA_SCORE")) {
        const int n_score = atoi(sc);
        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<double> nll = engine.score_batch(weights, toks, n_score);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        double sum = 0;
        for (int i = 0; i < n; i++) {
            printf("score [%d]: %d context + %d scored tokens, ppl %.4f\n", i, (int)toks[i].size() - n_score, n_score,
                   exp(nll[i] / n_score));
            sum += nll[i];
        }
        printf("Score:    nll %.6f per token, ppl %.4f over %d tokens (%.0f ms)\n", sum / (n * n_score),
               exp(sum / (n * n_score)), n * n_score, ms);
        engine.cleanup();
        loader.free_weights(weights);
        return 0;
    }
    // LLAMA_NO_STREAM_K=1: prefill GEMMs without stream-K, whose split depends on the row count
    const char* no_sk = getenv("LLAMA_NO_STREAM_K");
    if (no_sk && no_sk[0] == '1') set_gemm_mma_stream_k(false);
    const char* no_graph = getenv("LLAMA_NO_GRAPH");
    engine.set_use_graph(!(no_graph && no_graph[0] == '1'));
    bool graphs = true;
    for (int nb = 1; nb <= rows; nb++) graphs &= engine.prepare_batch_graph(weights, nb);
    printf("Decode graphs (1..%d rows): %s\n\n", rows, graphs ? "captured" : "off");

    // LLAMA_CHUNK=n: chunked prefill, at most n rows (decode rows + prompt chunk) per step
    if (const char* ch = getenv("LLAMA_CHUNK")) {
        engine.set_prefill_chunk(atoi(ch));
        if (!refill) printf("LLAMA_CHUNK ignored: chunked prefill needs continuous batching\n");
    }
    // LLAMA_LAZY_PAGES=1 (with LLAMA_CHUNK): KV pages on demand, preempting when the pool runs dry
    const char* lazy = getenv("LLAMA_LAZY_PAGES");
    engine.set_lazy_pages(lazy && lazy[0] == '1');
    // LLAMA_DIRECT_PREFILL=1 (with LLAMA_KV): prefill attention reads the quantized pages itself
    const char* dp = getenv("LLAMA_DIRECT_PREFILL");
    engine.set_direct_prefill(dp && dp[0] == '1');

    std::vector<std::vector<int>> gen(n);
    std::vector<bool> eos(n, false);
    // Host time of each sequence's tokens: first token (from the start) and the gaps between tokens
    using clk = std::chrono::high_resolution_clock;
    std::vector<clk::time_point> last_tok(n);
    std::vector<double> ttft, gaps;
    auto t0 = clk::now();
    LlamaInference::BatchStats st = engine.generate_batch(weights, toks, budget, rows,
        [&](int i, int token) {
            const auto now = clk::now();
            if (gen[i].empty() && !eos[i]) ttft.push_back(std::chrono::duration<double, std::milli>(now - t0).count());
            else gaps.push_back(std::chrono::duration<double, std::milli>(now - last_tok[i]).count());
            last_tok[i] = now;
            if (token == tokenizer.eos_id()) { eos[i] = true; return false; }
            gen[i].push_back(token);
            return true;
        }, refill, prefix_cache);
    double total_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    double decode_ms = total_ms - st.prefill_ms;

    int total = 0;
    for (int i = 0; i < n; i++) {
        std::string text;
        for (int id : gen[i]) text += tokenizer.decode_token(id);
        printf("--- [%d] %d prompt tokens, %zu generated%s\n%s%s\n\n", i, (int)toks[i].size(), gen[i].size(),
               eos[i] ? " [EOS]" : "", prompts[i].c_str(), text.c_str());
        total += (int)gen[i].size();
    }
    printf("=== Performance (%d prompts, %d rows, %s batching) ===\n", n, rows, refill ? "continuous" : "static");
    printf("Prefill:  %.1f ms for %d prompts, %d tokens prefilled, %d from cached pages%s\n", st.prefill_ms, n,
           st.prefill_tokens, st.cached_tokens, prefix_cache ? "" : " (prefix cache off)");
    printf("Decode:   %d steps in %.1f ms = %.1f steps/s, %.2f rows per step\n", st.steps, decode_ms,
           st.steps / (decode_ms / 1000.0), st.steps ? (double)st.row_steps / st.steps : 0.0);
    printf("KV pool:  peak %d of %d pages (%d positions each), %.1f MB\n", st.peak_pages, engine.kv_pages(), KV_PAGE,
           engine.kv_cache_mb());
    if (st.mixed_steps)
        printf("Chunked:  %d steps carried prompt chunks, %.1f ms\n", st.mixed_steps, st.mixed_ms);
    if (st.preemptions)
        printf("Preempt:  %d preemptions, %d tokens prefilled again\n", st.preemptions, st.recompute_tokens);
    auto pct = [](std::vector<double> v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, (size_t)(q * v.size()))];
    };
    printf("Latency:  TTFT median %.1f ms, max %.1f ms; token gap median %.2f ms, p99 %.2f ms, max %.1f ms\n",
           pct(ttft, 0.5), pct(ttft, 1.0), pct(gaps, 0.5), pct(gaps, 0.99), pct(gaps, 1.0));
    printf("Total:    %d tokens in %.1f ms = %.1f tok/s\n", total, total_ms, total / (total_ms / 1000.0));

    engine.cleanup();
    loader.free_weights(weights);
    return 0;
}
