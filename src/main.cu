// ============================================================
//  CUDA LLM Inference Engine — Llama 3.2 1B
//
//  End-to-end: load model → tokenize → prefill → decode → print
//
//  Usage: ./llama_inference <model_dir> "prompt text" [max_tokens]
//         ./llama_inference <model_dir> @prompts.txt [max_tokens]
//    @file: one prompt per line, up to MAX_DECODE_BATCH, decoded as one batch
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

static int run_batch(const std::string& model_dir, const std::string& path, int max_new_tokens);

int main(int argc, char** argv) {
    // ---- Parse arguments ----
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model_dir> \"prompt\" [max_tokens]\n", argv[0]);
        fprintf(stderr, "  model_dir: directory with model.safetensors and tokenizer.json\n");
        fprintf(stderr, "  prompt: input text\n");
        fprintf(stderr, "  max_tokens: max new tokens to generate (default: 128)\n");
        return 1;
    }

    std::string model_dir = argv[1];
    std::string prompt = argv[2];
    int max_new_tokens = (argc > 3) ? atoi(argv[3]) : 128;
    if (!prompt.empty() && prompt[0] == '@') return run_batch(model_dir, prompt.substr(1), max_new_tokens);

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
    engine.init(total_len);
    engine.set_use_flash(true);
    engine.set_use_wmma(true);
    // LLAMA_NO_GRAPH=1 launches every decode kernel individually (for A/B runs and profiling)
    const char* no_graph = getenv("LLAMA_NO_GRAPH");
    engine.set_use_graph(!(no_graph && no_graph[0] == '1'));
    {
        auto t0 = std::chrono::high_resolution_clock::now();
        bool graph = engine.prepare_decode_graph(weights);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        if (graph) printf("Decode graph captured: %.1f ms\n", ms);
        else       printf("Decode graph: off\n");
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
    if (max_new_tokens > 0 && emit(engine.sample_greedy(1)))
        engine.decode_greedy(weights, generated.back(), prompt_len, max_new_tokens, emit);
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
    }
    printf("Total:    %.1f ms\n", prefill_ms + decode_ms);

    // ---- Cleanup ----
    engine.cleanup();
    loader.free_weights(weights);

    printf("\nDone.\n");
    return 0;
}

// ============================================================
//  Batch mode: every prompt is prefilled into its own KV slot,
//  then all of them decode together, one token each per step.
// ============================================================

static int run_batch(const std::string& model_dir, const std::string& path, int max_new_tokens) {
    std::vector<std::string> prompts;
    {
        std::ifstream f(path);
        if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty()) prompts.push_back(line);
        }
    }
    const int nb = (int)prompts.size();
    if (nb < 1 || nb > MAX_DECODE_BATCH) {
        fprintf(stderr, "Batch mode takes 1..%d prompts, got %d\n", MAX_DECODE_BATCH, nb);
        return 1;
    }

    printf("=== CUDA LLM Inference Engine (batch of %d) ===\n", nb);
    print_gpu_info();
    print_config();

    Tokenizer tokenizer;
    if (!tokenizer.load(model_dir + "/tokenizer.json")) {
        fprintf(stderr, "Failed to load tokenizer: %s\n", tokenizer.error().c_str());
        return 1;
    }
    std::vector<std::vector<int>> toks(nb);
    int longest = 0;
    for (int b = 0; b < nb; b++) {
        toks[b] = tokenizer.encode(prompts[b], /*add_bos=*/true);
        longest = std::max(longest, (int)toks[b].size());
    }
    if (longest + max_new_tokens > LlamaConfig::max_seq_len) {
        max_new_tokens = LlamaConfig::max_seq_len - longest;
        printf("Warning: clamped to %d new tokens (max_seq=%d)\n", max_new_tokens, LlamaConfig::max_seq_len);
    }
    if (max_new_tokens < 1) { fprintf(stderr, "Prompt too long\n"); return 1; }

    LlamaWeights weights{};
    WeightLoader loader;
    if (!loader.load(model_dir, weights)) {
        fprintf(stderr, "Failed to load weights: %s\n", loader.error().c_str());
        return 1;
    }

    LlamaInference engine;
    if (!engine.init(longest + max_new_tokens, nb)) return 1;
    const char* no_graph = getenv("LLAMA_NO_GRAPH");
    engine.set_use_graph(!(no_graph && no_graph[0] == '1'));
    printf("Decode graph (batch %d): %s\n\n", nb, engine.prepare_batch_graph(weights, nb) ? "captured" : "off");

    // Prefill one sequence at a time, each into its slot; the first token comes from its logits
    std::vector<int> first(nb), pos(nb);
    std::vector<std::vector<int>> gen(nb);
    std::vector<bool> done(nb, false);
    double prefill_ms = 0;
    for (int b = 0; b < nb; b++) {
        int n = (int)toks[b].size();
        engine.set_tokens(toks[b].data(), n, 0, b);
        auto t0 = std::chrono::high_resolution_clock::now();
        engine.forward(weights, n, 0, b);
        first[b] = engine.sample_greedy(1);
        prefill_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
        pos[b] = n;
        if (first[b] == tokenizer.eos_id()) done[b] = true;
        else gen[b].push_back(first[b]);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    int steps = engine.decode_batch(weights, first.data(), pos.data(), nb, max_new_tokens,
        [&](int, const int* t) {
            bool any = false;
            for (int b = 0; b < nb; b++) {
                if (done[b]) continue;
                if (t[b] == tokenizer.eos_id()) { done[b] = true; continue; }
                gen[b].push_back(t[b]);
                any = true;
            }
            return any;
        });
    double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();

    int total = 0;
    for (int b = 0; b < nb; b++) {
        std::string text;
        for (int id : gen[b]) text += tokenizer.decode_token(id);
        printf("--- [%d] %d prompt tokens, %zu generated%s\n%s%s\n\n", b, (int)toks[b].size(), gen[b].size(),
               done[b] ? " [EOS]" : "", prompts[b].c_str(), text.c_str());
        total += (int)gen[b].size();
    }
    printf("=== Performance (batch %d) ===\n", nb);
    printf("Prefill:  %.1f ms for %d prompts\n", prefill_ms, nb);
    printf("Decode:   %d steps in %.1f ms = %.1f steps/s, %d tokens = %.1f tok/s\n",
           steps, decode_ms, steps / (decode_ms / 1000.0), total, total / (decode_ms / 1000.0));

    engine.cleanup();
    loader.free_weights(weights);
    return 0;
}
