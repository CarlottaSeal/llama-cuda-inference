#include "kernels/kernels.cuh"
#include "kernels/kv_quant.cuh"
#include "utils/cuda_utils.cuh"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>

// ============================================================
//  Kernel unit test framework
//  Each test allocates GPU memory, runs kernel, copies back,
//  and verifies against CPU reference.
// ============================================================

#define TEST_ASSERT(cond, msg) do {                                    \
    if (!(cond)) {                                                     \
        fprintf(stderr, "  FAIL: %s (line %d)\n", msg, __LINE__);     \
        return false;                                                  \
    }                                                                  \
} while (0)

static bool approx_equal(float a, float b, float tol = 1e-2f) {
    return fabsf(a - b) < tol;
}

// Helper: create half array from float array
static std::vector<half> to_half(const std::vector<float>& f) {
    std::vector<half> h(f.size());
    for (size_t i = 0; i < f.size(); i++) {
        h[i] = __float2half(f[i]);
    }
    return h;
}

// Helper: convert half array back to float
static std::vector<float> to_float(const std::vector<half>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); i++) {
        f[i] = __half2float(h[i]);
    }
    return f;
}

// ============================================================
//  M1 Tests: Element-wise kernels
// ============================================================

bool test_residual_add() {
    printf("Testing Residual Add... ");

    const int N = 2048;  // realistic: one token's hidden vector
    std::vector<float> h_a(N), h_b(N);
    for (int i = 0; i < N; i++) {
        h_a[i] = (float)(i % 100) * 0.01f;
        h_b[i] = (float)(i % 50) * 0.02f - 0.5f;
    }

    auto h_a_h = to_half(h_a);
    auto h_b_h = to_half(h_b);

    half *d_a, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a_h.data(), N * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b_h.data(), N * sizeof(half), cudaMemcpyHostToDevice));

    launch_residual_add(d_out, d_a, d_b, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(half), cudaMemcpyDeviceToHost));

    auto result = to_float(h_out);
    for (int i = 0; i < N; i++) {
        float expected = h_a[i] + h_b[i];
        TEST_ASSERT(approx_equal(result[i], expected, 0.05f), "Residual add mismatch");
    }

    // Edge case: out can alias a (in-place residual)
    launch_residual_add(d_a, d_a, d_b, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(half), cudaMemcpyDeviceToHost));
    result = to_float(h_out);
    for (int i = 0; i < N; i++) {
        float expected = h_a[i] + h_b[i];
        TEST_ASSERT(approx_equal(result[i], expected, 0.05f), "In-place residual mismatch");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    printf("PASSED\n");
    return true;
}

bool test_silu_mul() {
    printf("Testing SiLU+Mul (SwiGLU)... ");

    const int N = 8192;  // realistic: intermediate_size
    std::vector<float> h_gate(N), h_up(N);
    for (int i = 0; i < N; i++) {
        // Range roughly [-3, 3] to exercise sigmoid around its full range
        h_gate[i] = (float)(i % 600) * 0.01f - 3.0f;
        h_up[i] = (float)(i % 200) * 0.01f + 0.5f;
    }

    auto h_gate_h = to_half(h_gate);
    auto h_up_h = to_half(h_up);

    half *d_gate, *d_up, *d_out;
    CUDA_CHECK(cudaMalloc(&d_gate, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_up, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_gate, h_gate_h.data(), N * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up_h.data(), N * sizeof(half), cudaMemcpyHostToDevice));

    launch_silu_mul(d_out, d_gate, d_up, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(half), cudaMemcpyDeviceToHost));

    auto result = to_float(h_out);
    for (int i = 0; i < N; i++) {
        float g = h_gate[i];
        float u = h_up[i];
        float sigmoid_g = 1.0f / (1.0f + expf(-g));
        float expected = g * sigmoid_g * u;
        // FP16 tolerance is wider for larger values
        float tol = fmaxf(0.05f, fabsf(expected) * 0.02f);
        TEST_ASSERT(approx_equal(result[i], expected, tol), "SiLU+Mul mismatch");
    }

    cudaFree(d_gate);
    cudaFree(d_up);
    cudaFree(d_out);
    printf("PASSED\n");
    return true;
}

bool test_embedding() {
    printf("Testing Embedding Lookup... ");

    const int VOCAB = 1000;
    const int HIDDEN = 2048;
    const int SEQ = 8;

    // Create a small embedding table with recognizable values
    std::vector<float> h_table(VOCAB * HIDDEN);
    for (int v = 0; v < VOCAB; v++) {
        for (int h = 0; h < HIDDEN; h++) {
            // Each row has a unique pattern based on vocab index
            h_table[v * HIDDEN + h] = (float)v * 0.001f + (float)h * 0.0001f;
        }
    }

    int h_ids[SEQ] = {0, 42, 999, 1, 500, 0, 42, 123};

    auto h_table_h = to_half(h_table);

    half* d_table;
    int* d_ids;
    half* d_out;
    CUDA_CHECK(cudaMalloc(&d_table, VOCAB * HIDDEN * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ids, SEQ * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, SEQ * HIDDEN * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_table, h_table_h.data(), VOCAB * HIDDEN * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, SEQ * sizeof(int), cudaMemcpyHostToDevice));

    launch_embedding(d_out, d_table, d_ids, SEQ, HIDDEN);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(SEQ * HIDDEN);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, SEQ * HIDDEN * sizeof(half), cudaMemcpyDeviceToHost));

    auto result = to_float(h_out);

    // Verify each token's output matches the correct table row
    for (int s = 0; s < SEQ; s++) {
        int id = h_ids[s];
        for (int h = 0; h < HIDDEN; h += 256) {  // spot check every 256th element
            float expected = h_table[id * HIDDEN + h];
            float got = result[s * HIDDEN + h];
            TEST_ASSERT(approx_equal(got, expected, 0.01f), "Embedding mismatch");
        }
    }

    // Verify that duplicate token ids produce identical rows
    // ids[0] == ids[5] == 0, ids[1] == ids[6] == 42
    for (int h = 0; h < HIDDEN; h += 128) {
        float row0 = result[0 * HIDDEN + h];
        float row5 = result[5 * HIDDEN + h];
        TEST_ASSERT(approx_equal(row0, row5, 1e-6f), "Duplicate id mismatch (id=0)");

        float row1 = result[1 * HIDDEN + h];
        float row6 = result[6 * HIDDEN + h];
        TEST_ASSERT(approx_equal(row1, row6, 1e-6f), "Duplicate id mismatch (id=42)");
    }

    cudaFree(d_table);
    cudaFree(d_ids);
    cudaFree(d_out);
    printf("PASSED\n");
    return true;
}

// ============================================================
//  M2 Tests: Reduction kernels
// ============================================================

bool test_rmsnorm() {
    printf("Testing RMSNorm... ");

    const int ROWS = 4;    // small batch of tokens
    const int COLS = 2048;  // hidden_size
    const float EPS = 1e-5f;

    // Input: values in a reasonable range for hidden states
    std::vector<float> h_x(ROWS * COLS);
    std::vector<float> h_weight(COLS);
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            // Mix of positive and negative values
            h_x[r * COLS + c] = ((r * 137 + c * 31) % 200 - 100) * 0.01f;
        }
    }
    for (int c = 0; c < COLS; c++) {
        h_weight[c] = 0.5f + ((c % 100) * 0.01f);  // weights around 0.5 - 1.5
    }

    auto h_x_h = to_half(h_x);
    auto h_weight_h = to_half(h_weight);

    half *d_x, *d_weight, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, ROWS * COLS * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_weight, COLS * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_out, ROWS * COLS * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x_h.data(), ROWS * COLS * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weight, h_weight_h.data(), COLS * sizeof(half), cudaMemcpyHostToDevice));

    launch_rmsnorm(d_out, d_x, d_weight, ROWS, COLS, EPS);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_out(ROWS * COLS);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, ROWS * COLS * sizeof(half), cudaMemcpyDeviceToHost));
    auto result = to_float(h_out);

    // CPU reference: RMSNorm
    for (int r = 0; r < ROWS; r++) {
        // Compute RMS
        float ss = 0.0f;
        for (int c = 0; c < COLS; c++) {
            float val = h_x[r * COLS + c];
            ss += val * val;
        }
        float rms_inv = 1.0f / sqrtf(ss / COLS + EPS);

        // Check each element
        for (int c = 0; c < COLS; c += 64) {  // spot check every 64th
            float expected = h_x[r * COLS + c] * rms_inv * h_weight[c];
            float got = result[r * COLS + c];
            float tol = fmaxf(0.05f, fabsf(expected) * 0.05f);
            TEST_ASSERT(approx_equal(got, expected, tol), "RMSNorm mismatch");
        }
    }

    // Verify normalization property: after RMSNorm (ignoring weight),
    // the RMS of the output / weight should be ~1.0
    for (int r = 0; r < ROWS; r++) {
        float ss = 0.0f;
        for (int c = 0; c < COLS; c++) {
            float val = result[r * COLS + c] / h_weight[c];
            ss += val * val;
        }
        float rms = sqrtf(ss / COLS);
        TEST_ASSERT(approx_equal(rms, 1.0f, 0.1f), "RMSNorm output RMS not ~1.0");
    }

    // Test in-place: out == x
    CUDA_CHECK(cudaMemcpy(d_x, h_x_h.data(), ROWS * COLS * sizeof(half), cudaMemcpyHostToDevice));
    launch_rmsnorm(d_x, d_x, d_weight, ROWS, COLS, EPS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, ROWS * COLS * sizeof(half), cudaMemcpyDeviceToHost));
    auto result_inplace = to_float(h_out);
    for (int i = 0; i < ROWS * COLS; i += 256) {
        TEST_ASSERT(approx_equal(result[i], result_inplace[i], 1e-4f),
                    "In-place RMSNorm mismatch");
    }

    cudaFree(d_x);
    cudaFree(d_weight);
    cudaFree(d_out);
    printf("PASSED\n");
    return true;
}

bool test_softmax() {
    printf("Testing Softmax... ");

    // Test 1: small row (attention-like)
    const int ROWS1 = 2;
    const int COLS1 = 128;

    std::vector<float> h_x1(ROWS1 * COLS1);
    for (int i = 0; i < ROWS1 * COLS1; i++) {
        h_x1[i] = (float)(i % 50) * 0.1f - 2.5f;  // range [-2.5, 2.4]
    }

    float* d_x1;
    CUDA_CHECK(cudaMalloc(&d_x1, ROWS1 * COLS1 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x1, h_x1.data(), ROWS1 * COLS1 * sizeof(float), cudaMemcpyHostToDevice));

    launch_softmax(d_x1, ROWS1, COLS1);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result1(ROWS1 * COLS1);
    CUDA_CHECK(cudaMemcpy(result1.data(), d_x1, ROWS1 * COLS1 * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify: each row sums to 1, all values in [0, 1]
    for (int r = 0; r < ROWS1; r++) {
        float row_sum = 0.0f;
        for (int c = 0; c < COLS1; c++) {
            float val = result1[r * COLS1 + c];
            TEST_ASSERT(val >= 0.0f && val <= 1.0f, "Softmax value out of [0,1]");
            row_sum += val;
        }
        TEST_ASSERT(approx_equal(row_sum, 1.0f, 1e-4f), "Softmax row doesn't sum to 1");
    }

    // Verify against CPU reference
    for (int r = 0; r < ROWS1; r++) {
        float max_val = -FLT_MAX;
        for (int c = 0; c < COLS1; c++) {
            max_val = fmaxf(max_val, h_x1[r * COLS1 + c]);
        }
        float sum = 0.0f;
        for (int c = 0; c < COLS1; c++) {
            sum += expf(h_x1[r * COLS1 + c] - max_val);
        }
        for (int c = 0; c < COLS1; c += 8) {
            float expected = expf(h_x1[r * COLS1 + c] - max_val) / sum;
            TEST_ASSERT(approx_equal(result1[r * COLS1 + c], expected, 1e-5f),
                        "Softmax mismatch vs CPU reference");
        }
    }
    cudaFree(d_x1);

    // Test 2: large row (vocab-size = 128256)
    const int ROWS2 = 1;
    const int COLS2 = 128256;
    printf("\n  Subtesting vocab-size softmax (cols=%d)... ", COLS2);

    std::vector<float> h_x2(COLS2);
    for (int i = 0; i < COLS2; i++) {
        h_x2[i] = (float)(i % 1000) * 0.01f - 5.0f;  // range [-5, 5]
    }

    float* d_x2;
    CUDA_CHECK(cudaMalloc(&d_x2, COLS2 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x2, h_x2.data(), COLS2 * sizeof(float), cudaMemcpyHostToDevice));

    launch_softmax(d_x2, ROWS2, COLS2);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result2(COLS2);
    CUDA_CHECK(cudaMemcpy(result2.data(), d_x2, COLS2 * sizeof(float), cudaMemcpyDeviceToHost));

    // Check sum to 1
    float sum2 = 0.0f;
    for (int i = 0; i < COLS2; i++) {
        TEST_ASSERT(result2[i] >= 0.0f, "Softmax negative value");
        sum2 += result2[i];
    }
    TEST_ASSERT(approx_equal(sum2, 1.0f, 1e-3f),
                "Vocab-size softmax doesn't sum to 1");

    // Check monotonicity: larger input → larger probability
    // Input has a clear pattern, so we can verify relative ordering
    // The max input is at indices where (i % 1000) * 0.01 - 5.0 is max → i % 1000 == 999
    float max_prob = 0.0f;
    int max_idx = -1;
    for (int i = 0; i < COLS2; i++) {
        if (result2[i] > max_prob) {
            max_prob = result2[i];
            max_idx = i;
        }
    }
    TEST_ASSERT(max_idx % 1000 == 999, "Softmax argmax incorrect");

    cudaFree(d_x2);

    printf("PASSED\n");
    return true;
}

// ============================================================
//  M3 Tests: RoPE
// ============================================================

bool test_rope() {
    printf("Testing RoPE... ");

    // Llama 3.2 1B params
    const int SEQ_LEN = 4;
    const int NUM_Q_HEADS = 32;
    const int NUM_KV_HEADS = 8;
    const int HEAD_DIM = 64;
    const float THETA = 500000.0f;
    const int START_POS = 0;

    const int Q_SIZE = SEQ_LEN * NUM_Q_HEADS * HEAD_DIM;
    const int K_SIZE = SEQ_LEN * NUM_KV_HEADS * HEAD_DIM;

    // Fill Q and K with recognizable values
    std::vector<float> h_q(Q_SIZE), h_k(K_SIZE);
    for (int i = 0; i < Q_SIZE; i++) {
        h_q[i] = ((i % 200) - 100) * 0.01f;
    }
    for (int i = 0; i < K_SIZE; i++) {
        h_k[i] = ((i % 150) - 75) * 0.01f;
    }

    // Keep a copy for CPU reference
    std::vector<float> ref_q = h_q;
    std::vector<float> ref_k = h_k;

    auto h_q_h = to_half(h_q);
    auto h_k_h = to_half(h_k);

    half *d_q, *d_k;
    CUDA_CHECK(cudaMalloc(&d_q, Q_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k, K_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q_h.data(), Q_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k_h.data(), K_SIZE * sizeof(half), cudaMemcpyHostToDevice));

    launch_rope(d_q, d_k, SEQ_LEN, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, START_POS, THETA);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_q_out(Q_SIZE), h_k_out(K_SIZE);
    CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q, Q_SIZE * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, K_SIZE * sizeof(half), cudaMemcpyDeviceToHost));

    auto result_q = to_float(h_q_out);
    auto result_k = to_float(h_k_out);

    // CPU reference RoPE
    auto cpu_rope = [&](std::vector<float>& x, int seq_len, int num_heads, int start_pos) {
        for (int t = 0; t < seq_len; t++) {
            int pos = start_pos + t;
            for (int h = 0; h < num_heads; h++) {
                for (int p = 0; p < HEAD_DIM / 2; p++) {
                    float freq = 1.0f / powf(THETA, (2.0f * p) / (float)HEAD_DIM);
                    float angle = (float)pos * freq;
                    float cos_a = cosf(angle);
                    float sin_a = sinf(angle);

                    // HF rotate_half pairing: (p, p + HEAD_DIM/2)
                    long long off = (long long)t * num_heads * HEAD_DIM
                                  + (long long)h * HEAD_DIM + p;
                    float x0 = x[off];
                    float x1 = x[off + HEAD_DIM / 2];
                    x[off]                = x0 * cos_a - x1 * sin_a;
                    x[off + HEAD_DIM / 2] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
    };

    cpu_rope(ref_q, SEQ_LEN, NUM_Q_HEADS, START_POS);
    cpu_rope(ref_k, SEQ_LEN, NUM_KV_HEADS, START_POS);

    // Verify Q (spot check every 4th head, every pair)
    for (int t = 0; t < SEQ_LEN; t++) {
        for (int h = 0; h < NUM_Q_HEADS; h += 4) {
            for (int d = 0; d < HEAD_DIM; d++) {
                long long idx = (long long)t * NUM_Q_HEADS * HEAD_DIM + h * HEAD_DIM + d;
                float tol = fmaxf(0.05f, fabsf(ref_q[idx]) * 0.05f);
                TEST_ASSERT(approx_equal(result_q[idx], ref_q[idx], tol),
                            "RoPE Q mismatch");
            }
        }
    }

    // Verify K (all heads — only 8)
    for (int t = 0; t < SEQ_LEN; t++) {
        for (int h = 0; h < NUM_KV_HEADS; h++) {
            for (int d = 0; d < HEAD_DIM; d++) {
                long long idx = (long long)t * NUM_KV_HEADS * HEAD_DIM + h * HEAD_DIM + d;
                float tol = fmaxf(0.05f, fabsf(ref_k[idx]) * 0.05f);
                TEST_ASSERT(approx_equal(result_k[idx], ref_k[idx], tol),
                            "RoPE K mismatch");
            }
        }
    }

    // Property: RoPE preserves vector magnitude (rotation is unitary)
    for (int t = 0; t < SEQ_LEN; t++) {
        for (int h = 0; h < NUM_Q_HEADS; h += 8) {
            float mag_before = 0.0f, mag_after = 0.0f;
            long long base = (long long)t * NUM_Q_HEADS * HEAD_DIM + h * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; d++) {
                mag_before += h_q[base + d] * h_q[base + d];
                mag_after  += result_q[base + d] * result_q[base + d];
            }
            mag_before = sqrtf(mag_before);
            mag_after = sqrtf(mag_after);
            float tol = fmaxf(0.1f, mag_before * 0.05f);
            TEST_ASSERT(approx_equal(mag_before, mag_after, tol),
                        "RoPE doesn't preserve magnitude");
        }
    }

    cudaFree(d_q);
    cudaFree(d_k);

    // Test 2: with start_pos > 0 (decode phase)
    printf("\n  Subtesting decode phase (start_pos=128)... ");

    const int DECODE_SEQ = 1;  // single token in decode
    const int DECODE_START = 128;
    const int DQ_SIZE = DECODE_SEQ * NUM_Q_HEADS * HEAD_DIM;
    const int DK_SIZE = DECODE_SEQ * NUM_KV_HEADS * HEAD_DIM;

    std::vector<float> h_dq(DQ_SIZE), h_dk(DK_SIZE);
    for (int i = 0; i < DQ_SIZE; i++) h_dq[i] = 0.5f;
    for (int i = 0; i < DK_SIZE; i++) h_dk[i] = 0.3f;

    std::vector<float> ref_dq = h_dq, ref_dk = h_dk;

    auto h_dq_h = to_half(h_dq);
    auto h_dk_h = to_half(h_dk);

    half *d_dq, *d_dk;
    CUDA_CHECK(cudaMalloc(&d_dq, DQ_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dk, DK_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_dq, h_dq_h.data(), DQ_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk, h_dk_h.data(), DK_SIZE * sizeof(half), cudaMemcpyHostToDevice));

    launch_rope(d_dq, d_dk, DECODE_SEQ, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, DECODE_START, THETA);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_dq_out(DQ_SIZE);
    CUDA_CHECK(cudaMemcpy(h_dq_out.data(), d_dq, DQ_SIZE * sizeof(half), cudaMemcpyDeviceToHost));
    auto result_dq = to_float(h_dq_out);

    // CPU reference with start_pos=128
    cpu_rope(ref_dq, DECODE_SEQ, NUM_Q_HEADS, DECODE_START);

    for (int h = 0; h < NUM_Q_HEADS; h += 8) {
        for (int d = 0; d < HEAD_DIM; d++) {
            long long idx = h * HEAD_DIM + d;
            float tol = fmaxf(0.05f, fabsf(ref_dq[idx]) * 0.05f);
            TEST_ASSERT(approx_equal(result_dq[idx], ref_dq[idx], tol),
                        "RoPE decode-phase mismatch");
        }
    }

    // Verify position 128 gives different result than position 0
    // (at least for the low-frequency pairs)
    {
        // head 0, pair 0 — lowest frequency, still should rotate differently at pos=128
        float val_pos0_d0 = ref_q[0];  // from first test: pos=0, head=0, dim=0
        float val_pos128_d0 = ref_dq[0]; // pos=128, head=0, dim=0
        // They had different inputs so we can't compare directly,
        // but we can verify the decode result isn't identical to the input
        bool changed = false;
        for (int d = 0; d < HEAD_DIM; d++) {
            if (fabsf(result_dq[d] - 0.5f) > 0.01f) {
                changed = true;
                break;
            }
        }
        // At pos=128, the rotation angles are non-trivial, so values should change
        // (input was uniform 0.5, output should differ for most dimensions)
        TEST_ASSERT(changed, "RoPE decode result unchanged from input");
    }

    cudaFree(d_dq);
    cudaFree(d_dk);

    // Test 3: Llama 3 frequency scaling (factor 32, low 1, high 4, L 8192)
    printf("\n  Subtesting llama3 rope scaling (start_pos=1000)... ");
    {
        const int S_SEQ = 2, S_START = 1000;
        RopeScaling sc;
        sc.factor = 32.0f;
        sc.low_freq_factor = 1.0f;
        sc.high_freq_factor = 4.0f;
        sc.original_max_pos = 8192;

        const int SQ = S_SEQ * NUM_Q_HEADS * HEAD_DIM;
        const int SK = S_SEQ * NUM_KV_HEADS * HEAD_DIM;
        std::vector<float> h_sq(SQ), h_sk(SK);
        for (int i = 0; i < SQ; i++) h_sq[i] = ((i * 13) % 200 - 100) * 0.01f;
        for (int i = 0; i < SK; i++) h_sk[i] = ((i * 17) % 150 - 75) * 0.01f;

        auto h_sq_h = to_half(h_sq);
        auto h_sk_h = to_half(h_sk);
        half *d_sq, *d_sk;
        CUDA_CHECK(cudaMalloc(&d_sq, SQ * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sk, SK * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_sq, h_sq_h.data(), SQ * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sk, h_sk_h.data(), SK * sizeof(half), cudaMemcpyHostToDevice));

        launch_rope(d_sq, d_sk, S_SEQ, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM, S_START, THETA, sc);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_sq_out(SQ);
        CUDA_CHECK(cudaMemcpy(h_sq_out.data(), d_sq, SQ * sizeof(half), cudaMemcpyDeviceToHost));
        auto result_sq = to_float(h_sq_out);

        // Reference: HF _compute_llama3_parameters, in double
        const double PI = 3.14159265358979323846;
        std::vector<double> inv_freq(HEAD_DIM / 2);
        int n_unchanged = 0, n_divided = 0, n_smoothed = 0;
        for (int p = 0; p < HEAD_DIM / 2; p++) {
            double f = 1.0 / pow((double)THETA, 2.0 * p / HEAD_DIM);
            double wavelen = 2.0 * PI / f;
            double low_wl = sc.original_max_pos / sc.low_freq_factor;
            double high_wl = sc.original_max_pos / sc.high_freq_factor;
            if (wavelen < high_wl) {
                n_unchanged++;
            } else if (wavelen > low_wl) {
                f /= sc.factor;
                n_divided++;
            } else {
                double s = (sc.original_max_pos / wavelen - sc.low_freq_factor)
                         / (sc.high_freq_factor - sc.low_freq_factor);
                f = (1.0 - s) * f / sc.factor + s * f;
                n_smoothed++;
            }
            inv_freq[p] = f;
        }
        // head_dim=64, theta=5e5 hits all three branches
        TEST_ASSERT(n_unchanged > 0 && n_divided > 0 && n_smoothed > 0,
                    "llama3 scaling test does not cover all frequency bands");

        float max_err = 0.0f;
        for (int t = 0; t < S_SEQ; t++) {
            for (int h = 0; h < NUM_Q_HEADS; h++) {
                long long base = (long long)t * NUM_Q_HEADS * HEAD_DIM + (long long)h * HEAD_DIM;
                for (int p = 0; p < HEAD_DIM / 2; p++) {
                    double a = (S_START + t) * inv_freq[p];
                    double x0 = __half2float(h_sq_h[base + p]);
                    double x1 = __half2float(h_sq_h[base + p + HEAD_DIM / 2]);
                    double e0 = x0 * cos(a) - x1 * sin(a);
                    double e1 = x0 * sin(a) + x1 * cos(a);
                    max_err = fmaxf(max_err, fabsf(result_sq[base + p] - (float)e0));
                    max_err = fmaxf(max_err, fabsf(result_sq[base + p + HEAD_DIM / 2] - (float)e1));
                }
            }
        }
        // FP16 storage of values in [-1.4, 1.4]: half-ulp ~ 5e-4
        TEST_ASSERT(max_err < 2e-3f, "llama3-scaled RoPE mismatch");

        cudaFree(d_sq);
        cudaFree(d_sk);
    }

    printf("PASSED\n");
    return true;
}

// ============================================================
//  M4 Tests: GEMM
// ============================================================

// CPU reference GEMM for correctness verification
static void cpu_gemm(const std::vector<float>& A, const std::vector<float>& B,
                     std::vector<float>& C, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

// Helper: verify GEMM result against CPU reference
static bool verify_gemm(const std::vector<float>& result,
                         const std::vector<float>& ref,
                         int M, int N, const char* name) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float got = result[i * N + j];
            float exp = ref[i * N + j];
            // FP16 accumulation tolerance: relative + absolute
            float tol = fmaxf(0.5f, fabsf(exp) * 0.05f);
            if (!approx_equal(got, exp, tol)) {
                fprintf(stderr, "  %s mismatch at [%d][%d]: got %f, expected %f\n",
                        name, i, j, got, exp);
                return false;
            }
        }
    }
    return true;
}

bool test_gemm_naive() {
    printf("Testing GEMM Naive... ");

    // Small test: 64×128 × 128×96 = 64×96
    const int M = 64, N = 96, K = 128;

    std::vector<float> h_A(M * K), h_B(K * N);
    for (int i = 0; i < M * K; i++) h_A[i] = ((i % 200) - 100) * 0.01f;
    for (int i = 0; i < K * N; i++) h_B[i] = ((i % 150) - 75) * 0.01f;

    std::vector<float> ref_C(M * N);
    cpu_gemm(h_A, h_B, ref_C, M, N, K);

    auto h_A_h = to_half(h_A);
    auto h_B_h = to_half(h_B);

    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

    launch_gemm_naive(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_C(M * N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    auto result = to_float(h_C);

    bool ok = verify_gemm(result, ref_C, M, N, "naive");
    TEST_ASSERT(ok, "Naive GEMM failed verification");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    printf("PASSED\n");
    return true;
}

bool test_gemm_tiled() {
    printf("Testing GEMM Tiled... ");

    // Non-tile-aligned to test boundary handling: 65×97 × 97×33
    const int M = 65, N = 33, K = 97;

    std::vector<float> h_A(M * K), h_B(K * N);
    for (int i = 0; i < M * K; i++) h_A[i] = ((i % 300) - 150) * 0.005f;
    for (int i = 0; i < K * N; i++) h_B[i] = ((i % 250) - 125) * 0.005f;

    std::vector<float> ref_C(M * N);
    cpu_gemm(h_A, h_B, ref_C, M, N, K);

    auto h_A_h = to_half(h_A);
    auto h_B_h = to_half(h_B);

    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

    launch_gemm_tiled(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_C(M * N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    auto result = to_float(h_C);

    bool ok = verify_gemm(result, ref_C, M, N, "tiled");
    TEST_ASSERT(ok, "Tiled GEMM failed verification");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    printf("PASSED\n");
    return true;
}

bool test_gemm_wmma() {
    printf("Testing GEMM wmma... ");

    // Must be 16-aligned for wmma; use realistic Llama sizes
    // QKV projection: seq_len=16 × hidden=2048 → 16×2048 × 2048×2048
    // Use smaller for quick test: 32×64 × 64×48
    const int M = 32, N = 48, K = 64;

    std::vector<float> h_A(M * K), h_B(K * N);
    for (int i = 0; i < M * K; i++) h_A[i] = ((i % 200) - 100) * 0.01f;
    for (int i = 0; i < K * N; i++) h_B[i] = ((i % 150) - 75) * 0.01f;

    std::vector<float> ref_C(M * N);
    cpu_gemm(h_A, h_B, ref_C, M, N, K);

    auto h_A_h = to_half(h_A);
    auto h_B_h = to_half(h_B);

    half *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

    launch_gemm_wmma(d_C, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_C(M * N);
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    auto result = to_float(h_C);

    bool ok = verify_gemm(result, ref_C, M, N, "wmma");
    TEST_ASSERT(ok, "wmma GEMM failed verification");

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    printf("PASSED\n");
    return true;
}

bool test_gemm_realistic() {
    printf("Testing GEMM realistic sizes (Llama linear projection)... ");

    // Llama 3.2 1B: hidden=2048, intermediate=8192
    // QKV projection: [seq, 2048] × [2048, 2048] (simplified)
    // Use seq=8 to keep test fast
    const int M = 8, N = 2048, K = 2048;

    std::vector<float> h_A(M * K), h_B(K * N);
    for (int i = 0; i < M * K; i++) h_A[i] = ((i * 7 + 3) % 200 - 100) * 0.005f;
    for (int i = 0; i < K * N; i++) h_B[i] = ((i * 11 + 5) % 200 - 100) * 0.005f;

    auto h_A_h = to_half(h_A);
    auto h_B_h = to_half(h_B);

    half *d_A, *d_B, *d_C_naive, *d_C_tiled, *d_C_wmma;
    CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_naive, M * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_tiled, M * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C_wmma, M * N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

    launch_gemm_naive(d_C_naive, d_A, d_B, M, N, K);
    launch_gemm_tiled(d_C_tiled, d_A, d_B, M, N, K);
    launch_gemm_wmma(d_C_wmma, d_A, d_B, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_naive(M * N), h_tiled(M * N), h_wmma(M * N);
    CUDA_CHECK(cudaMemcpy(h_naive.data(), d_C_naive, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tiled.data(), d_C_tiled, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wmma.data(), d_C_wmma, M * N * sizeof(half), cudaMemcpyDeviceToHost));

    auto r_naive = to_float(h_naive);
    auto r_tiled = to_float(h_tiled);
    auto r_wmma = to_float(h_wmma);

    // Cross-compare: all three should agree within FP16 tolerance
    for (int i = 0; i < M * N; i += 64) {
        float tol = fmaxf(1.0f, fabsf(r_naive[i]) * 0.1f);
        TEST_ASSERT(approx_equal(r_naive[i], r_tiled[i], tol),
                    "naive vs tiled mismatch at realistic size");
        TEST_ASSERT(approx_equal(r_naive[i], r_wmma[i], tol),
                    "naive vs wmma mismatch at realistic size");
    }

    cudaFree(d_A); cudaFree(d_B);
    cudaFree(d_C_naive); cudaFree(d_C_tiled); cudaFree(d_C_wmma);
    printf("PASSED\n");
    return true;
}

bool test_gemm_wmma_edges() {
    printf("Testing GEMM wmma edge tiles... ");

    // Decode (M=1), q/kv projection widths, and a fully ragged shape.
    // C is allocated at exactly M*N so compute-sanitizer flags any overrun.
    const int shapes[][3] = {
        {1, 2048, 2048},
        {1, 512, 2048},
        {7, 2048, 2048},
        {37, 50, 72},
    };

    for (const auto& s : shapes) {
        int M = s[0], N = s[1], K = s[2];

        std::vector<float> h_A(M * K), h_B(K * N);
        for (int i = 0; i < M * K; i++) h_A[i] = ((i * 7 + 3) % 200 - 100) * 0.005f;
        for (int i = 0; i < K * N; i++) h_B[i] = ((i * 11 + 5) % 200 - 100) * 0.005f;

        std::vector<float> ref_C(M * N);
        cpu_gemm(h_A, h_B, ref_C, M, N, K);

        auto h_A_h = to_half(h_A);
        auto h_B_h = to_half(h_B);

        half *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, M * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_B, K * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_C, M * N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_A, h_A_h.data(), M * K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B_h.data(), K * N * sizeof(half), cudaMemcpyHostToDevice));

        launch_gemm_wmma(d_C, d_A, d_B, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_C(M * N);
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(half), cudaMemcpyDeviceToHost));

        bool ok = verify_gemm(to_float(h_C), ref_C, M, N, "wmma edge");
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        TEST_ASSERT(ok, "wmma GEMM edge-tile mismatch");
    }

    printf("PASSED\n");
    return true;
}

bool test_gemm_mma() {
    printf("Testing GEMM mma.sync (prefill)... ");

    // One tile, ragged M (single row, partial last block tile), several k-tiles
    // and stage wrap-arounds, and the Llama K=8192 down projection.
    // C is exactly M*N so compute-sanitizer flags any overrun.
    const int shapes[][3] = {  // {M, N, K}
        {1, 128, 32}, {7, 256, 64}, {128, 128, 96}, {130, 384, 2048}, {65, 256, 8192}, {300, 640, 1024},
        // stream-K: tiles split across blocks, and whole waves plus a split tail
        {300, 2048, 2048}, {2002, 2560, 512}, {1027, 3072, 1024},
    };
    double worst = 0;
    for (const auto& s : shapes) {
        int M = s[0], N = s[1], K = s[2];
        std::vector<half> hA((size_t)M * K), hB((size_t)K * N);
        for (size_t i = 0; i < hA.size(); i++) hA[i] = __float2half(((int)((i * 7 + 3) % 200) - 100) * 0.01f);
        for (size_t i = 0; i < hB.size(); i++) hB[i] = __float2half(((int)((i * 13 + 5) % 170) - 85) * 0.002f);

        // Reference in double from the same FP16 inputs
        std::vector<double> ref((size_t)M * N, 0.0);
        for (int i = 0; i < M; i++)
            for (int k = 0; k < K; k++) {
                double a = __half2float(hA[(size_t)i * K + k]);
                const half* brow = &hB[(size_t)k * N];
                double* crow = &ref[(size_t)i * N];
                for (int j = 0; j < N; j++) crow[j] += a * __half2float(brow[j]);
            }

        half *d_A, *d_B, *d_C;
        CUDA_CHECK(cudaMalloc(&d_A, hA.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_B, hB.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_A, hA.data(), hA.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, hB.data(), hB.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_C, 0xff, (size_t)M * N * sizeof(half)));
        TEST_ASSERT(gemm_mma_supported(d_C, d_A, d_B, M, N, K), "mma GEMM should support this shape");
        launch_gemm_mma(d_C, d_A, d_B, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> hC((size_t)M * N), hC2((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(hC.data(), d_C, hC.size() * sizeof(half), cudaMemcpyDeviceToHost));
        // Split tiles are summed in a fixed order, so a second run is bit-identical
        launch_gemm_mma(d_C, d_A, d_B, M, N, K);
        CUDA_CHECK(cudaMemcpy(hC2.data(), d_C, hC2.size() * sizeof(half), cudaMemcpyDeviceToHost));
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        TEST_ASSERT(memcmp(hC.data(), hC2.data(), hC.size() * sizeof(half)) == 0, "mma GEMM not deterministic");

        // FP32 accumulation, one FP16 rounding at the end
        for (size_t i = 0; i < hC.size(); i++) {
            double got = __half2float(hC[i]), err = fabs(got - ref[i]);
            double tol = 1e-3 * fabs(ref[i]) + 1e-3;
            if (!(err <= tol)) {
                fprintf(stderr, "  M=%d N=%d K=%d mismatch at [%zu][%zu]: got %f, expected %f\n",
                        M, N, K, i / N, i % N, got, ref[i]);
                return false;
            }
            worst = fmax(worst, err / (fabs(ref[i]) + 1e-3));
        }
    }
    TEST_ASSERT(!gemm_mma_supported(nullptr, nullptr, nullptr, 8, 2048 + 64, 2048), "N % 128 != 0 must fall back");
    TEST_ASSERT(!gemm_mma_supported(nullptr, nullptr, nullptr, 8, 2048, 2048 + 16), "K % 32 != 0 must fall back");
    printf("PASSED (max rel err %.2e)\n", worst);
    return true;
}

bool test_gemv() {
    printf("Testing decode GEMV... ");

    // Every Llama decode shape (q/o, k/v, gate/up, down), a ragged K, an N
    // that isn't a multiple of 64, and a wide-N shape that skips split-K.
    // Each shape runs twice so a stale split-K counter would show up.
    const int shapes[][2] = {  // {N, K}
        {2048, 2048}, {512, 2048}, {8192, 2048}, {2048, 8192},
        {520, 1000}, {8, 37}, {32064, 2048},
    };

    for (const auto& s : shapes) {
        int N = s[0], K = s[1];
        std::vector<float> h_x(K), h_W((size_t)K * N);
        for (int i = 0; i < K; i++) h_x[i] = ((i * 7 + 3) % 200 - 100) * 0.005f;
        for (size_t i = 0; i < h_W.size(); i++) h_W[i] = ((int)((i * 11 + 5) % 200) - 100) * 0.005f;
        auto h_x_h = to_half(h_x);
        auto h_W_h = to_half(h_W);

        // Reference in double from the FP16-rounded inputs
        std::vector<float> ref(N);
        for (int n = 0; n < N; n++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++)
                acc += (double)__half2float(h_x_h[k]) * __half2float(h_W_h[(size_t)k * N + n]);
            ref[n] = (float)acc;
        }

        half *d_x, *d_W, *d_y;
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x_h.data(), K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W_h.data(), h_W.size() * sizeof(half), cudaMemcpyHostToDevice));

        bool ok = gemv_supported(N);
        std::vector<half> h_y(N), h_y2(N);
        for (int rep = 0; rep < 2 && ok; rep++) {
            CUDA_CHECK(cudaMemset(d_y, 0xff, N * sizeof(half)));  // NaN fill: catches unwritten outputs
            launch_gemv(d_y, d_x, d_W, N, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rep ? h_y2.data() : h_y.data(), d_y, N * sizeof(half), cudaMemcpyDeviceToHost));
        }
        for (int n = 0; n < N && ok; n++) {
            float got = __half2float(h_y[n]);
            // FP32 accumulation; the error left is FP16 output rounding
            float tol = fmaxf(1e-2f, fabsf(ref[n]) * 2e-3f);
            if (!(fabsf(got - ref[n]) <= tol)) {
                fprintf(stderr, "  gemv N=%d K=%d mismatch at %d: got %f, expected %f\n", N, K, n, got, ref[n]);
                ok = false;
            }
            if (ok && memcmp(&h_y[n], &h_y2[n], sizeof(half)) != 0) {
                fprintf(stderr, "  gemv N=%d K=%d not deterministic at %d\n", N, K, n);
                ok = false;
            }
        }
        cudaFree(d_x); cudaFree(d_W); cudaFree(d_y);
        TEST_ASSERT(ok, "GEMV mismatch");
    }

    printf("PASSED\n");
    return true;
}

// The decode fusions must reproduce the unfused kernel sequence bit for bit:
// RMSNorm in the GEMV prologue (plain and SwiGLU) vs launch_rmsnorm + GEMV,
// and the residual epilogue vs GEMV + launch_residual_add.
bool test_gemv_fused() {
    printf("Testing fused RMSNorm / residual GEMV... ");

    // {N, K}: the qkv, gate|up, LM-head-like and o / down shapes, split-K and not
    const int norm_shapes[][2] = { {3072, 2048}, {16384, 2048}, {32064, 2048}, {520, 1000} };
    const int res_shapes[][2]  = { {2048, 2048}, {2048, 8192}, {520, 1000}, {32064, 64} };
    const float eps = 1e-5f;

    auto fill = [](int n, int a, int b, float scale) {
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = ((int)(((long long)i * a + b) % 200) - 100) * scale;
        return to_half(v);
    };
    auto same = [](const half* d_a, const half* d_b, int n) {
        std::vector<half> a(n), b(n);
        CUDA_CHECK(cudaMemcpy(a.data(), d_a, n * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), d_b, n * sizeof(half), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++)
            if (memcmp(&a[i], &b[i], sizeof(half)) != 0) {
                fprintf(stderr, "  differs at %d: %f vs %f\n", i, __half2float(a[i]), __half2float(b[i]));
                return false;
            }
        return true;
    };

    for (const auto& sh : norm_shapes) {
        const int N = sh[0], K = sh[1];
        auto x = fill(K, 7, 3, 0.02f), w = fill(K, 3, 50, 0.01f), W = fill(K * N, 11, 5, 0.005f);
        half *d_x, *d_w, *d_W, *d_xn, *d_ref, *d_got;
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_w, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W, (size_t)K * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_xn, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ref, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_got, N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, w.data(), K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, W.data(), (size_t)K * N * sizeof(half), cudaMemcpyHostToDevice));

        launch_rmsnorm(d_xn, d_x, d_w, 1, K, eps);
        launch_gemv(d_ref, d_xn, d_W, N, K);
        CUDA_CHECK(cudaMemset(d_got, 0xff, N * sizeof(half)));
        launch_gemv(d_got, d_x, d_W, N, K, d_w, eps);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = same(d_ref, d_got, N);
        if (!ok) fprintf(stderr, "  norm GEMV N=%d K=%d\n", N, K);

        if (ok && N % (2 * GATE_UP_GROUP) == 0) {
            launch_gemv_swiglu(d_ref, d_xn, d_W, N / 2, K);
            CUDA_CHECK(cudaMemset(d_got, 0xff, N * sizeof(half)));
            launch_gemv_swiglu(d_got, d_x, d_W, N / 2, K, d_w, eps);
            CUDA_CHECK(cudaDeviceSynchronize());
            ok = same(d_ref, d_got, N / 2);
            if (!ok) fprintf(stderr, "  norm SwiGLU GEMV I=%d K=%d\n", N / 2, K);
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_W); cudaFree(d_xn); cudaFree(d_ref); cudaFree(d_got);
        TEST_ASSERT(ok, "fused RMSNorm GEMV differs from rmsnorm + GEMV");
    }

    for (const auto& sh : res_shapes) {
        const int N = sh[0], K = sh[1];
        auto x = fill(K, 7, 3, 0.005f), h = fill(N, 13, 1, 0.03f), W = fill(K * N, 11, 5, 0.005f);
        half *d_x, *d_W, *d_y, *d_ref, *d_got;
        CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W, (size_t)K * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ref, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_got, N * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, W.data(), (size_t)K * N * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref, h.data(), N * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_got, h.data(), N * sizeof(half), cudaMemcpyHostToDevice));

        launch_gemv(d_y, d_x, d_W, N, K);
        launch_residual_add(d_ref, d_ref, d_y, N);
        launch_gemv_residual(d_got, d_x, d_W, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        bool ok = same(d_ref, d_got, N);
        if (!ok) fprintf(stderr, "  residual GEMV N=%d K=%d\n", N, K);
        cudaFree(d_x); cudaFree(d_W); cudaFree(d_y); cudaFree(d_ref); cudaFree(d_got);
        TEST_ASSERT(ok, "residual GEMV differs from GEMV + residual_add");
    }

    printf("PASSED\n");
    return true;
}

// Fused QKV GEMV (RMSNorm prologue, split + RoPE epilogue) against the unfused
// sequence: RMSNorm, GEMV into qkv, copy Q/K/V out (what the split does), RoPE.
// Checks q, the K and V cache rows at the position bit for bit, and that no
// other cache row is touched. Host position and device position both.
bool test_gemv_qkv_rope() {
    printf("Testing fused QKV + RoPE GEMV... ");
    const int K = 2048, H = 64, QD = 2048, KVD = 512, N = QD + 2 * KVD, MAXS = 2048;
    const float eps = 1e-5f, theta = 500000.0f;
    const RopeScaling sc{32.0f, 1.0f, 4.0f, 8192};
    TEST_ASSERT(gemv_qkv_rope_supported(QD, KVD, H), "shape not supported");

    auto fill = [](size_t n, int a, int b, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) v[i] = ((int)((i * a + b) % 200) - 100) * scale;
        return to_half(v);
    };
    auto x = fill(K, 7, 3, 0.02f), w = fill(K, 3, 50, 0.01f), W = fill((size_t)K * N, 11, 5, 0.005f);
    auto cache0 = fill((size_t)MAXS * KVD, 17, 9, 0.01f);
    const size_t cache_bytes = (size_t)MAXS * KVD * sizeof(half);

    half *d_x, *d_w, *d_W, *d_xn, *d_qkv, *d_q_ref, *d_k_ref, *d_v_ref, *d_q, *d_k, *d_v;
    int* d_pos;
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_w, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)K * N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xn, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_qkv, N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q_ref, QD * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_q, QD * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_k_ref, cache_bytes));
    CUDA_CHECK(cudaMalloc(&d_v_ref, cache_bytes));
    CUDA_CHECK(cudaMalloc(&d_k, cache_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, cache_bytes));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, w.data(), K * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, W.data(), (size_t)K * N * sizeof(half), cudaMemcpyHostToDevice));

    bool ok = true;
    for (int pos : {0, 5, 1500, MAXS - 1}) {
        for (int dev = 0; dev < 2 && ok; dev++) {
            for (half* c : {d_k_ref, d_v_ref, d_k, d_v})
                CUDA_CHECK(cudaMemcpy(c, cache0.data(), cache_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));

            launch_rmsnorm(d_xn, d_x, d_w, 1, K, eps);
            launch_gemv(d_qkv, d_xn, d_W, N, K);
            CUDA_CHECK(cudaMemcpy(d_q_ref, d_qkv, QD * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_k_ref + (size_t)pos * KVD, d_qkv + QD, KVD * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_v_ref + (size_t)pos * KVD, d_qkv + QD + KVD, KVD * sizeof(half), cudaMemcpyDeviceToDevice));
            launch_rope(d_q_ref, d_k_ref + (size_t)pos * KVD, 1, QD / H, KVD / H, H, pos, theta, sc);

            CUDA_CHECK(cudaMemset(d_q, 0xff, QD * sizeof(half)));
            QkvRopeArgs qa{d_q, d_k, d_v, dev ? d_pos : nullptr, dev ? -1 : pos, QD, KVD, H, theta, sc};
            launch_gemv_qkv_rope(d_x, d_W, K, qa, d_w, eps);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<half> a(MAXS * KVD), b(MAXS * KVD);
            auto cmp = [&](const half* d_a, const half* d_b, size_t n, const char* what) {
                CUDA_CHECK(cudaMemcpy(a.data(), d_a, n * sizeof(half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), d_b, n * sizeof(half), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; i++)
                    if (memcmp(&a[i], &b[i], sizeof(half)) != 0) {
                        fprintf(stderr, "  %s differs at %zu (pos %d, %s): %f vs %f\n", what, i, pos,
                                dev ? "d_pos" : "host pos", __half2float(a[i]), __half2float(b[i]));
                        return false;
                    }
                return true;
            };
            ok = cmp(d_q_ref, d_q, QD, "q") && cmp(d_k_ref, d_k, (size_t)MAXS * KVD, "k cache") &&
                 cmp(d_v_ref, d_v, (size_t)MAXS * KVD, "v cache");
        }
    }
    for (half* p : {d_x, d_w, d_W, d_xn, d_qkv, d_q_ref, d_k_ref, d_v_ref, d_q, d_k, d_v}) cudaFree(p);
    cudaFree(d_pos);
    TEST_ASSERT(ok, "fused QKV + RoPE GEMV differs from GEMV + split + RoPE");
    printf("PASSED\n");
    return true;
}

// The mma.sync GEMM's residual and SwiGLU epilogues against the two-kernel
// sequences they replace, bit for bit (ragged M, a single row, long K).
bool test_gemm_mma_epilogues() {
    printf("Testing mma.sync GEMM epilogues... ");
    const int shapes[][3] = { {300, 2048, 512}, {130, 256, 8192}, {1, 512, 2048}, {2002, 1024, 256} };  // {M, N, K}

    auto fill = [](size_t n, int a, int b, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) v[i] = ((int)((i * a + b) % 200) - 100) * scale;
        return to_half(v);
    };
    bool ok = true;
    for (const auto& sh : shapes) {
        const int M = sh[0], N = sh[1], K = sh[2];
        auto A = fill((size_t)M * K, 7, 3, 0.01f), B = fill((size_t)K * N, 11, 5, 0.01f);
        auto R = fill((size_t)M * N, 13, 1, 0.05f);
        half *d_A, *d_B, *d_ref, *d_got, *d_tmp;
        CUDA_CHECK(cudaMalloc(&d_A, A.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_B, B.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ref, R.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_got, R.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tmp, R.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_A, A.data(), A.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, B.data(), B.size() * sizeof(half), cudaMemcpyHostToDevice));
        if (!gemm_mma_supported(d_ref, d_A, d_B, M, N, K)) { ok = false; break; }

        std::vector<half> a(R.size()), b(R.size());
        auto cmp = [&](size_t n, const char* what) {
            CUDA_CHECK(cudaMemcpy(a.data(), d_ref, n * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_got, n * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; i++)
                if (memcmp(&a[i], &b[i], sizeof(half)) != 0) {
                    fprintf(stderr, "  %s M=%d N=%d K=%d differs at %zu: %f vs %f\n", what, M, N, K, i,
                            __half2float(a[i]), __half2float(b[i]));
                    return false;
                }
            return true;
        };

        // Residual: C += A×B
        CUDA_CHECK(cudaMemcpy(d_ref, R.data(), R.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_got, R.data(), R.size() * sizeof(half), cudaMemcpyHostToDevice));
        launch_gemm_mma(d_tmp, d_A, d_B, M, N, K);
        launch_residual_add(d_ref, d_ref, d_tmp, M * N);
        launch_gemm_mma_residual(d_got, d_A, d_B, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        ok = cmp(R.size(), "residual");

        // SwiGLU: B read as interleaved gate/up, out[M, N/2]
        if (ok) {
            launch_silu_mul_interleaved(d_ref, d_tmp, M, N / 2);
            CUDA_CHECK(cudaMemset(d_got, 0xff, R.size() * sizeof(half)));
            launch_gemm_mma_swiglu(d_got, d_A, d_B, M, N / 2, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            ok = cmp((size_t)M * N / 2, "swiglu");
        }
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_ref); cudaFree(d_got); cudaFree(d_tmp);
        if (!ok) break;
    }
    TEST_ASSERT(ok, "mma.sync GEMM epilogue differs from the unfused kernels");
    printf("PASSED\n");
    return true;
}

// Interleave two [K, I] matrices into [K, 2I]: a[0:G] b[0:G] a[G:2G] b[G:2G] ...
static std::vector<half> interleave_gate_up(const std::vector<half>& a, const std::vector<half>& b,
                                            int K, int I) {
    const int G = GATE_UP_GROUP;
    std::vector<half> out((size_t)K * 2 * I);
    for (int k = 0; k < K; k++)
        for (int c = 0; c < I; c++) {
            out[(size_t)k * 2 * I + (c / G) * 2 * G + c % G]     = a[(size_t)k * I + c];
            out[(size_t)k * 2 * I + (c / G) * 2 * G + c % G + G] = b[(size_t)k * I + c];
        }
    return out;
}

bool test_gate_up_fused() {
    printf("Testing fused gate/up + SwiGLU... ");

    // {I, K, M}: the Llama MLP shape (decode M=1, and a prefill M), a small
    // shape whose K gets split, and a single group (no split, one block).
    const int shapes[][3] = { {8192, 2048, 7}, {96, 1000, 20}, {32, 37, 3} };

    for (const auto& s : shapes) {
        const int I = s[0], K = s[1], M = s[2];
        std::vector<float> h_x((size_t)M * K), h_g((size_t)K * I), h_u((size_t)K * I);
        for (size_t i = 0; i < h_x.size(); i++) h_x[i] = ((int)((i * 7 + 3) % 200) - 100) * 0.005f;
        for (size_t i = 0; i < h_g.size(); i++) h_g[i] = ((int)((i * 11 + 5) % 200) - 100) * 0.003f;
        for (size_t i = 0; i < h_u.size(); i++) h_u[i] = ((int)((i * 13 + 1) % 200) - 100) * 0.003f;
        auto xh = to_half(h_x), gh = to_half(h_g), uh = to_half(h_u);
        auto guh = interleave_gate_up(gh, uh, K, I);

        half *d_x, *d_g, *d_u, *d_gu, *d_out, *d_ref, *d_tg, *d_tu, *d_tgu;
        size_t w_bytes = (size_t)K * I * sizeof(half);
        CUDA_CHECK(cudaMalloc(&d_x, xh.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_g, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_u, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_gu, 2 * w_bytes));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)M * I * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ref, (size_t)M * I * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tg, (size_t)M * I * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tu, (size_t)M * I * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_tgu, (size_t)M * 2 * I * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_x, xh.data(), xh.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, gh.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, uh.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gu, guh.data(), 2 * w_bytes, cudaMemcpyHostToDevice));

        // --- Decode (row 0): fused GEMV vs a double-precision reference, run twice ---
        std::vector<half> y1(I), y2(I);
        for (int rep = 0; rep < 2; rep++) {
            CUDA_CHECK(cudaMemset(d_out, 0xff, I * sizeof(half)));  // NaN fill
            launch_gemv_swiglu(d_out, d_x, d_gu, I, K);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rep ? y2.data() : y1.data(), d_out, I * sizeof(half), cudaMemcpyDeviceToHost));
        }
        bool ok = true;
        for (int c = 0; c < I && ok; c++) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < K; k++) {
                double xv = __half2float(xh[k]);
                g += xv * __half2float(gh[(size_t)k * I + c]);
                u += xv * __half2float(uh[(size_t)k * I + c]);
            }
            float ref = (float)(g / (1.0 + exp(-g)) * u);
            float got = __half2float(y1[c]);
            float tol = fmaxf(1e-2f, fabsf(ref) * 5e-3f);  // g, u and the result each rounded to FP16
            if (!(fabsf(got - ref) <= tol)) {
                fprintf(stderr, "  decode I=%d K=%d mismatch at %d: got %f, expected %f\n", I, K, c, got, ref);
                ok = false;
            }
            if (ok && memcmp(&y1[c], &y2[c], sizeof(half)) != 0) {
                fprintf(stderr, "  decode I=%d K=%d not deterministic at %d\n", I, K, c);
                ok = false;
            }
        }

        // --- Prefill: one wmma GEMM + interleaved SwiGLU must equal the unfused path bit for bit
        //     (each wmma output tile is computed the same way whatever N is) ---
        launch_gemm_wmma(d_tg, d_x, d_g, M, I, K);
        launch_gemm_wmma(d_tu, d_x, d_u, M, I, K);
        launch_silu_mul(d_ref, d_tg, d_tu, M * I);
        launch_gemm_wmma(d_tgu, d_x, d_gu, M, 2 * I, K);
        launch_silu_mul_interleaved(d_out, d_tgu, M, I);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> p_ref((size_t)M * I), p_got((size_t)M * I);
        CUDA_CHECK(cudaMemcpy(p_ref.data(), d_ref, p_ref.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(p_got.data(), d_out, p_got.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < p_ref.size() && ok; i++) {
            if (memcmp(&p_ref[i], &p_got[i], sizeof(half)) != 0) {
                fprintf(stderr, "  prefill I=%d K=%d M=%d differs at row %zu col %zu: %f vs %f\n", I, K, M,
                        i / I, i % I, __half2float(p_got[i]), __half2float(p_ref[i]));
                ok = false;
            }
        }

        cudaFree(d_x); cudaFree(d_g); cudaFree(d_u); cudaFree(d_gu); cudaFree(d_out);
        cudaFree(d_ref); cudaFree(d_tg); cudaFree(d_tu); cudaFree(d_tgu);
        TEST_ASSERT(ok, "fused gate/up mismatch");
    }

    printf("PASSED\n");
    return true;
}

// ============================================================
//  M5 Tests: Attention
// ============================================================

// CPU reference attention with GQA and causal mask
static void cpu_attention(
    std::vector<float>& O,
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    int seq_len, int kv_len,
    int num_q_heads, int num_kv_heads,
    int head_dim, float scale
) {
    int gqa_ratio = num_q_heads / num_kv_heads;

    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        int q_abs_pos = kv_len - seq_len + q_idx;
        for (int qh = 0; qh < num_q_heads; qh++) {
            int kv_head = qh / gqa_ratio;

            // Compute scores
            std::vector<float> scores(kv_len);
            float max_s = -FLT_MAX;
            for (int k_idx = 0; k_idx < kv_len; k_idx++) {
                if (k_idx <= q_abs_pos) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        float q_val = Q[(long long)q_idx * num_q_heads * head_dim + qh * head_dim + d];
                        float k_val = K[(long long)k_idx * num_kv_heads * head_dim + kv_head * head_dim + d];
                        dot += q_val * k_val;
                    }
                    scores[k_idx] = dot * scale;
                } else {
                    scores[k_idx] = -FLT_MAX;
                }
                max_s = fmaxf(max_s, scores[k_idx]);
            }

            // Softmax
            float sum_exp = 0.0f;
            for (int k_idx = 0; k_idx < kv_len; k_idx++) {
                scores[k_idx] = expf(scores[k_idx] - max_s);
                sum_exp += scores[k_idx];
            }
            for (int k_idx = 0; k_idx < kv_len; k_idx++) {
                scores[k_idx] /= sum_exp;
            }

            // Weighted sum of V
            for (int d = 0; d < head_dim; d++) {
                float acc = 0.0f;
                for (int k_idx = 0; k_idx < kv_len; k_idx++) {
                    float v_val = V[(long long)k_idx * num_kv_heads * head_dim + kv_head * head_dim + d];
                    acc += scores[k_idx] * v_val;
                }
                O[(long long)q_idx * num_q_heads * head_dim + qh * head_dim + d] = acc;
            }
        }
    }
}

bool test_attention_naive() {
    printf("Testing Naive Attention (GQA)... ");

    // Small test: seq=4, kv=4 (prefill, no cache), 8 Q heads, 2 KV heads, head_dim=64
    const int SEQ = 4, KV_LEN = 4;
    const int NQH = 8, NKVH = 2, HD = 64;
    const float SCALE = 1.0f / sqrtf((float)HD);

    const int Q_SIZE = SEQ * NQH * HD;
    const int KV_SIZE = KV_LEN * NKVH * HD;
    const int O_SIZE = SEQ * NQH * HD;

    std::vector<float> h_Q(Q_SIZE), h_K(KV_SIZE), h_V(KV_SIZE);
    for (int i = 0; i < Q_SIZE; i++) h_Q[i] = ((i % 100) - 50) * 0.01f;
    for (int i = 0; i < KV_SIZE; i++) h_K[i] = ((i % 80) - 40) * 0.01f;
    for (int i = 0; i < KV_SIZE; i++) h_V[i] = ((i % 120) - 60) * 0.01f;

    // CPU reference
    std::vector<float> ref_O(O_SIZE);
    cpu_attention(ref_O, h_Q, h_K, h_V, SEQ, KV_LEN, NQH, NKVH, HD, SCALE);

    auto h_Q_h = to_half(h_Q);
    auto h_K_h = to_half(h_K);
    auto h_V_h = to_half(h_V);

    half *d_Q, *d_K, *d_V, *d_O;
    CUDA_CHECK(cudaMalloc(&d_Q, Q_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_K, KV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_V, KV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_O, O_SIZE * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q_h.data(), Q_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K_h.data(), KV_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V_h.data(), KV_SIZE * sizeof(half), cudaMemcpyHostToDevice));

    launch_attention_naive(d_O, d_Q, d_K, d_V, SEQ, KV_LEN, NQH, NKVH, HD, SCALE);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_O(O_SIZE);
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, O_SIZE * sizeof(half), cudaMemcpyDeviceToHost));
    auto result = to_float(h_O);

    // Verify against CPU reference
    for (int i = 0; i < O_SIZE; i += 8) {
        float tol = fmaxf(0.1f, fabsf(ref_O[i]) * 0.1f);
        TEST_ASSERT(approx_equal(result[i], ref_O[i], tol), "Naive attention mismatch");
    }

    // Verify causal mask: first query should only attend to first KV position
    // (output should be exactly V[0] for the first Q's attention)
    // This is a weak check — the detailed comparison above is the real test

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    printf("PASSED\n");
    return true;
}

bool test_flash_attention() {
    printf("Testing Flash Attention (GQA)... ");

    // Same params as naive test for cross-comparison
    const int SEQ = 4, KV_LEN = 4;
    const int NQH = 8, NKVH = 2, HD = 64;
    const float SCALE = 1.0f / sqrtf((float)HD);

    const int Q_SIZE = SEQ * NQH * HD;
    const int KV_SIZE = KV_LEN * NKVH * HD;
    const int O_SIZE = SEQ * NQH * HD;

    std::vector<float> h_Q(Q_SIZE), h_K(KV_SIZE), h_V(KV_SIZE);
    for (int i = 0; i < Q_SIZE; i++) h_Q[i] = ((i % 100) - 50) * 0.01f;
    for (int i = 0; i < KV_SIZE; i++) h_K[i] = ((i % 80) - 40) * 0.01f;
    for (int i = 0; i < KV_SIZE; i++) h_V[i] = ((i % 120) - 60) * 0.01f;

    // CPU reference
    std::vector<float> ref_O(O_SIZE);
    cpu_attention(ref_O, h_Q, h_K, h_V, SEQ, KV_LEN, NQH, NKVH, HD, SCALE);

    auto h_Q_h = to_half(h_Q);
    auto h_K_h = to_half(h_K);
    auto h_V_h = to_half(h_V);

    half *d_Q, *d_K, *d_V, *d_O_naive, *d_O_flash;
    CUDA_CHECK(cudaMalloc(&d_Q, Q_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_K, KV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_V, KV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_O_naive, O_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_O_flash, O_SIZE * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q_h.data(), Q_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K_h.data(), KV_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V_h.data(), KV_SIZE * sizeof(half), cudaMemcpyHostToDevice));

    launch_attention_naive(d_O_naive, d_Q, d_K, d_V, SEQ, KV_LEN, NQH, NKVH, HD, SCALE);
    launch_flash_attention_gqa(d_O_flash, d_Q, d_K, d_V, SEQ, KV_LEN, NQH, NKVH, HD, SCALE);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_O_naive(O_SIZE), h_O_flash(O_SIZE);
    CUDA_CHECK(cudaMemcpy(h_O_naive.data(), d_O_naive, O_SIZE * sizeof(half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_O_flash.data(), d_O_flash, O_SIZE * sizeof(half), cudaMemcpyDeviceToHost));

    auto r_naive = to_float(h_O_naive);
    auto r_flash = to_float(h_O_flash);

    // Cross-compare: flash should match naive
    for (int i = 0; i < O_SIZE; i += 4) {
        float tol = fmaxf(0.15f, fabsf(r_naive[i]) * 0.15f);
        TEST_ASSERT(approx_equal(r_naive[i], r_flash[i], tol),
                    "Flash vs naive attention mismatch");
    }

    // Also verify flash vs CPU
    for (int i = 0; i < O_SIZE; i += 8) {
        float tol = fmaxf(0.15f, fabsf(ref_O[i]) * 0.15f);
        TEST_ASSERT(approx_equal(r_flash[i], ref_O[i], tol),
                    "Flash vs CPU attention mismatch");
    }

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_O_naive); cudaFree(d_O_flash);

    // Test 2: decode scenario — seq=1, kv_len=64 (simulating cache)
    printf("\n  Subtesting decode scenario (seq=1, kv=64)... ");

    const int DSEQ = 1, DKV = 64;
    const int DQ_SIZE = DSEQ * NQH * HD;
    const int DKV_SIZE = DKV * NKVH * HD;
    const int DO_SIZE = DSEQ * NQH * HD;

    std::vector<float> h_dQ(DQ_SIZE), h_dK(DKV_SIZE), h_dV(DKV_SIZE);
    for (int i = 0; i < DQ_SIZE; i++) h_dQ[i] = ((i * 7) % 100 - 50) * 0.01f;
    for (int i = 0; i < DKV_SIZE; i++) h_dK[i] = ((i * 11) % 80 - 40) * 0.01f;
    for (int i = 0; i < DKV_SIZE; i++) h_dV[i] = ((i * 13) % 120 - 60) * 0.01f;

    std::vector<float> ref_dO(DO_SIZE);
    cpu_attention(ref_dO, h_dQ, h_dK, h_dV, DSEQ, DKV, NQH, NKVH, HD, SCALE);

    auto h_dQ_h = to_half(h_dQ);
    auto h_dK_h = to_half(h_dK);
    auto h_dV_h = to_half(h_dV);

    half *d_dQ, *d_dK, *d_dV, *d_dO;
    CUDA_CHECK(cudaMalloc(&d_dQ, DQ_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dK, DKV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dV, DKV_SIZE * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_dO, DO_SIZE * sizeof(half)));

    CUDA_CHECK(cudaMemcpy(d_dQ, h_dQ_h.data(), DQ_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dK, h_dK_h.data(), DKV_SIZE * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dV, h_dV_h.data(), DKV_SIZE * sizeof(half), cudaMemcpyHostToDevice));

    launch_flash_attention_gqa(d_dO, d_dQ, d_dK, d_dV, DSEQ, DKV, NQH, NKVH, HD, SCALE);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<half> h_dO_out(DO_SIZE);
    CUDA_CHECK(cudaMemcpy(h_dO_out.data(), d_dO, DO_SIZE * sizeof(half), cudaMemcpyDeviceToHost));
    auto r_decode = to_float(h_dO_out);

    for (int i = 0; i < DO_SIZE; i += 4) {
        float tol = fmaxf(0.15f, fabsf(ref_dO[i]) * 0.15f);
        TEST_ASSERT(approx_equal(r_decode[i], ref_dO[i], tol),
                    "Flash attention decode mismatch");
    }

    cudaFree(d_dQ); cudaFree(d_dK); cudaFree(d_dV); cudaFree(d_dO);

    printf("PASSED\n");
    return true;
}

// ============================================================
//  Test runner
// ============================================================

bool test_flash_decode() {
    printf("Testing split-KV decode attention... ");

    // Llama 3.2 1B head layout; kv lengths cover a partial single tile,
    // tile boundaries, one tile per split, and chunks longer than a tile.
    const int NQH = 32, NKVH = 8, HD = 64;
    const float SCALE = 1.0f / sqrtf((float)HD);
    const int kv_lens[] = {1, 7, 32, 33, 100, 1000, 2048, 3000};
    TEST_ASSERT(flash_decode_supported(NQH, NKVH, HD), "decode shape not supported");

    for (int KV : kv_lens) {
        const size_t q_n = NQH * HD, kv_n = (size_t)KV * NKVH * HD;
        std::vector<float> h_Q(q_n), h_K(kv_n), h_V(kv_n);
        for (size_t i = 0; i < q_n; i++)  h_Q[i] = (int)((i * 37 + 11) % 401) * 0.005f - 1.0f;
        for (size_t i = 0; i < kv_n; i++) h_K[i] = (int)((i * 53 + 7) % 397) * 0.005f - 1.0f;
        for (size_t i = 0; i < kv_n; i++) h_V[i] = (int)((i * 29 + 3) % 389) * 0.005f - 1.0f;
        auto h_Q_h = to_half(h_Q), h_K_h = to_half(h_K), h_V_h = to_half(h_V);

        // Reference on the FP16-rounded inputs
        std::vector<float> ref(q_n);
        cpu_attention(ref, to_float(h_Q_h), to_float(h_K_h), to_float(h_V_h),
                      1, KV, NQH, NKVH, HD, SCALE);

        half *d_Q, *d_K, *d_V, *d_O;
        CUDA_CHECK(cudaMalloc(&d_Q, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_K, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_V, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_O, q_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q_h.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, h_K_h.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V_h.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));

        // Twice: the split counter must reset, and the merge order is fixed
        std::vector<half> o1(q_n), o2(q_n);
        for (int rep = 0; rep < 2; rep++) {
            CUDA_CHECK(cudaMemset(d_O, 0xff, q_n * sizeof(half)));
            launch_flash_decode(d_O, d_Q, d_K, d_V, KV, NQH, NKVH, HD, SCALE);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(rep ? o2.data() : o1.data(), d_O, q_n * sizeof(half), cudaMemcpyDeviceToHost));
        }

        // Graph-replay variant (kv_len = *d_pos + 1 on the device, grid sized for a
        // longer max): bit-identical whenever its chunking matches, i.e. max <= 2048 or max == KV
        int* d_pos;
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        int pos = KV - 1;
        CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
        for (int max_kv : {KV, 2048}) {
            if (max_kv < KV || (KV > 2048 && max_kv != KV)) continue;
            std::vector<half> o3(q_n);
            CUDA_CHECK(cudaMemset(d_O, 0xff, q_n * sizeof(half)));
            launch_flash_decode_dev(d_O, d_Q, d_K, d_V, d_pos, max_kv, NQH, NKVH, HD, SCALE);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(o3.data(), d_O, q_n * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < q_n; i++)
                if (memcmp(&o1[i], &o3[i], sizeof(half)) != 0) {
                    fprintf(stderr, "  kv=%d max_kv=%d device-position launch differs at %zu: %f vs %f\n",
                            KV, max_kv, i, __half2float(o3[i]), __half2float(o1[i]));
                    return false;
                }
        }
        cudaFree(d_pos);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);

        for (size_t i = 0; i < q_n; i++) {
            float got = __half2float(o1[i]);
            if (!(fabsf(got - ref[i]) <= 2e-3f + fabsf(ref[i]) * 2e-3f)) {
                fprintf(stderr, "  kv=%d mismatch at %zu: got %f, expected %f\n", KV, i, got, ref[i]);
                return false;
            }
            TEST_ASSERT(memcmp(&o1[i], &o2[i], sizeof(half)) == 0, "decode attention not deterministic");
        }
    }

    printf("PASSED\n");
    return true;
}

// Batched decode kernels against the same kernels run one sequence at a time:
// GEMV (every epilogue, split-K and not), the QKV + RoPE GEMV with per-sequence
// positions and caches, and split-KV attention with per-sequence lengths. Row b
// of a batch must be bit-identical to a launch on row b alone.
bool test_batched_decode() {
    printf("Testing batched decode (GEMV, paged QKV + RoPE and attention)... ");
    auto fill = [](size_t n, int a, int b, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) v[i] = ((int)((i * a + b) % 200) - 100) * scale;
        return to_half(v);
    };
    auto upload = [](const std::vector<half>& h) {
        half* d;
        CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(half), cudaMemcpyHostToDevice));
        return d;
    };
    auto download = [](const half* d, size_t n) {
        std::vector<half> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(half), cudaMemcpyDeviceToHost));
        return h;
    };
    const float eps = 1e-5f;
    const int nbs[] = {2, 3, 5, 8};

    // ---- GEMV: {N, K, epi}, epi 0 plain + norm, 1 plain, 2 residual, 3 SwiGLU + norm ----
    const int shapes[][3] = { {3072, 2048, 0}, {20480, 2048, 0}, {4096, 2048, 1}, {2048, 8192, 2},
                              {2048, 2048, 2}, {16384, 2048, 3} };
    for (const auto& sh : shapes) {
        const int N = sh[0], K = sh[1], epi = sh[2];
        const int out_n = epi == 3 ? N / 2 : N;
        half* d_W = upload(fill((size_t)K * N, 11, 5, 0.005f));
        half* d_w = upload(fill(K, 3, 50, 0.01f));
        half* d_x = upload(fill((size_t)8 * K, 7, 3, epi == 2 ? 0.005f : 0.02f));
        auto y0 = fill((size_t)8 * N, 13, 1, 0.03f);
        half* d_ref = upload(y0);
        half* d_got = upload(y0);
        auto launch = [&](half* y, const half* x, int nb) {
            if (epi == 0)      launch_gemv(y, x, d_W, N, K, d_w, eps, nb);
            else if (epi == 1) launch_gemv(y, x, d_W, N, K, nullptr, 0.0f, nb);
            else if (epi == 2) launch_gemv_residual(y, x, d_W, N, K, nb);
            else               launch_gemv_swiglu(y, x, d_W, N / 2, K, d_w, eps, nb);
        };
        for (int b = 0; b < 8; b++) launch(d_ref + (size_t)b * out_n, d_x + (size_t)b * K, 1);
        auto ref = download(d_ref, (size_t)8 * out_n);
        for (int nb : nbs) {
            CUDA_CHECK(cudaMemcpy(d_got, y0.data(), y0.size() * sizeof(half), cudaMemcpyHostToDevice));
            launch(d_got, d_x, nb);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got = download(d_got, (size_t)nb * out_n);
            if (memcmp(got.data(), ref.data(), got.size() * sizeof(half)) != 0) {
                fprintf(stderr, "  GEMV N=%d K=%d epi=%d nb=%d differs from row-by-row\n", N, K, epi, nb);
                return false;
            }
        }
        for (half* p : {d_W, d_w, d_x, d_ref, d_got}) cudaFree(p);
    }

    // Paged KV: sequence b's pages are pps entries of a page table, scattered through a
    // pool of 8·pps pages. launch_kv_page_copy moves a contiguous cache in and out.
    auto page_table = [](int pps) {
        std::vector<int> t(8 * pps);
        for (int i = 0; i < 8 * pps; i++) t[i] = (i * 37 + 5) % (8 * pps);
        int* d;
        CUDA_CHECK(cudaMalloc(&d, t.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d, t.data(), t.size() * sizeof(int), cudaMemcpyHostToDevice));
        return d;
    };

    // ---- QKV + RoPE: sequence b at position pos[b], K/V into its pages ----
    {
        const int K = 2048, H = 64, QD = 2048, KVD = 512, N = QD + 2 * KVD, MAXS = 320, PPS = MAXS / KV_PAGE;
        const RopeScaling sc{32.0f, 1.0f, 4.0f, 8192};
        const size_t slot = (size_t)MAXS * KVD;
        const int pos[8] = {0, 319, 17, 5, 150, 64, 1, 200};
        half* d_W = upload(fill((size_t)K * N, 11, 5, 0.005f));
        half* d_w = upload(fill(K, 3, 50, 0.01f));
        half* d_x = upload(fill((size_t)8 * K, 7, 3, 0.02f));
        auto cache0 = fill(8 * slot, 17, 9, 0.01f);
        half *d_q_ref = upload(fill(8 * QD, 1, 0, 0.0f)), *d_q = upload(fill(8 * QD, 1, 0, 0.0f));
        half *d_k_ref = upload(cache0), *d_v_ref = upload(cache0), *d_k = upload(cache0), *d_v = upload(cache0);
        half *d_kp = upload(cache0), *d_vp = upload(cache0);   // pools, 8·PPS pages
        int* d_pages = page_table(PPS);
        int* d_pos;
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(pos)));
        CUDA_CHECK(cudaMemcpy(d_pos, pos, sizeof(pos), cudaMemcpyHostToDevice));
        for (int b = 0; b < 8; b++) {
            QkvRopeArgs qa{d_q_ref + (size_t)b * QD, d_k_ref + b * slot, d_v_ref + b * slot, d_pos + b, -1,
                           QD, KVD, H, 500000.0f, sc};
            launch_gemv_qkv_rope(d_x + (size_t)b * K, d_W, K, qa, d_w, eps);
        }
        auto q_ref = download(d_q_ref, 8 * QD), k_ref = download(d_k_ref, 8 * slot), v_ref = download(d_v_ref, 8 * slot);
        for (int nb : nbs) {
            CUDA_CHECK(cudaMemcpy(d_k, cache0.data(), cache0.size() * sizeof(half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v, cache0.data(), cache0.size() * sizeof(half), cudaMemcpyHostToDevice));
            for (int b = 0; b < 8; b++)
                launch_kv_page_copy(d_kp, d_vp, d_k + b * slot, d_v + b * slot, d_pages + b * PPS, 0, MAXS, KVD, true);
            QkvRopeArgs qa{d_q, d_kp, d_vp, d_pos, -1, QD, KVD, H, 500000.0f, sc, d_pages, PPS};
            launch_gemv_qkv_rope(d_x, d_W, K, qa, d_w, eps, nb);
            for (int b = 0; b < 8; b++)
                launch_kv_page_copy(d_kp, d_vp, d_k + b * slot, d_v + b * slot, d_pages + b * PPS, 0, MAXS, KVD, false);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto q = download(d_q, (size_t)nb * QD), k = download(d_k, 8 * slot), v = download(d_v, 8 * slot);
            if (memcmp(q.data(), q_ref.data(), q.size() * sizeof(half)) != 0 ||
                memcmp(k.data(), k_ref.data(), nb * slot * sizeof(half)) != 0 ||
                memcmp(v.data(), v_ref.data(), nb * slot * sizeof(half)) != 0 ||
                memcmp(k.data() + nb * slot, cache0.data() + nb * slot, (8 - nb) * slot * sizeof(half)) != 0) {
                fprintf(stderr, "  paged QKV + RoPE nb=%d differs from row-by-row\n", nb);
                return false;
            }
        }
        for (half* p : {d_W, d_w, d_x, d_q_ref, d_q, d_k_ref, d_v_ref, d_k, d_v, d_kp, d_vp}) cudaFree(p);
        cudaFree(d_pos);
        cudaFree(d_pages);
    }

    // ---- split-KV attention: sequence b has kv_len pos[b] + 1, read through its pages ----
    {
        const int NQH = 32, NKVH = 8, HD = 64, MAXS = 2048, PPS = MAXS / KV_PAGE;
        const float scale = 1.0f / sqrtf((float)HD);
        const size_t slot = (size_t)MAXS * NKVH * HD, qn = NQH * HD;
        const int pos[8] = {0, 2047, 31, 32, 999, 64, 7, 1500};
        half* d_Q = upload(fill(8 * qn, 37, 11, 0.01f));
        half* d_K = upload(fill(8 * slot, 53, 7, 0.01f));
        half* d_V = upload(fill(8 * slot, 29, 3, 0.01f));
        half *d_Kp = upload(fill(8 * slot, 1, 0, 0.0f)), *d_Vp = upload(fill(8 * slot, 1, 0, 0.0f));
        half *d_ref = upload(fill(8 * qn, 1, 0, 0.0f)), *d_got = upload(fill(8 * qn, 1, 0, 0.0f));
        int* d_pages = page_table(PPS);
        int* d_pos;
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(pos)));
        CUDA_CHECK(cudaMemcpy(d_pos, pos, sizeof(pos), cudaMemcpyHostToDevice));
        for (int b = 0; b < 8; b++) {
            launch_flash_decode_dev(d_ref + b * qn, d_Q + b * qn, d_K + b * slot, d_V + b * slot, d_pos + b,
                                    MAXS, NQH, NKVH, HD, scale);
            launch_kv_page_copy(d_Kp, d_Vp, d_K + b * slot, d_V + b * slot, d_pages + b * PPS, 0, MAXS,
                                NKVH * HD, true);
        }
        auto ref = download(d_ref, 8 * qn);
        for (int nb : nbs) {
            CUDA_CHECK(cudaMemset(d_got, 0xff, 8 * qn * sizeof(half)));
            launch_flash_decode_dev(d_got, d_Q, d_Kp, d_Vp, d_pos, MAXS, NQH, NKVH, HD, scale, nb, d_pages, PPS);
            CUDA_CHECK(cudaDeviceSynchronize());
            auto got = download(d_got, nb * qn);
            if (memcmp(got.data(), ref.data(), got.size() * sizeof(half)) != 0) {
                fprintf(stderr, "  paged decode attention nb=%d differs from one sequence at a time\n", nb);
                return false;
            }
        }
        for (half* p : {d_Q, d_K, d_V, d_Kp, d_Vp, d_ref, d_got}) cudaFree(p);
        cudaFree(d_pos);
        cudaFree(d_pages);
    }

    printf("PASSED\n");
    return true;
}

bool test_flash_prefill() {
    printf("Testing Tensor Core prefill attention (contiguous and paged K/V)... ");

    // {seq_len, start_pos}: short prompt, one exact block, a block + 1 row,
    // ragged, and chunked prefill where queries start partway into the cache.
    const int NQH = 32, NKVH = 8, HD = 64;
    const float SCALE = 1.0f / sqrtf((float)HD);
    const int cases[][2] = { {6, 0}, {64, 0}, {65, 0}, {100, 0}, {130, 37}, {200, 300}, {513, 0} };
    TEST_ASSERT(flash_prefill_supported(NQH, NKVH, HD), "prefill shape not supported");

    float worst = 0.0f;
    for (const auto& cs : cases) {
        const int S = cs[0], KV = cs[0] + cs[1];
        const size_t q_n = (size_t)S * NQH * HD, kv_n = (size_t)KV * NKVH * HD;
        std::vector<float> h_Q(q_n), h_K(kv_n), h_V(kv_n);
        for (size_t i = 0; i < q_n; i++)  h_Q[i] = (int)((i * 37 + 11) % 401) * 0.005f - 1.0f;
        for (size_t i = 0; i < kv_n; i++) h_K[i] = (int)((i * 53 + 7) % 397) * 0.005f - 1.0f;
        for (size_t i = 0; i < kv_n; i++) h_V[i] = (int)((i * 29 + 3) % 389) * 0.005f - 1.0f;
        auto h_Q_h = to_half(h_Q), h_K_h = to_half(h_K), h_V_h = to_half(h_V);

        std::vector<float> ref(q_n);
        cpu_attention(ref, to_float(h_Q_h), to_float(h_K_h), to_float(h_V_h),
                      S, KV, NQH, NKVH, HD, SCALE);

        half *d_Q, *d_K, *d_V, *d_O;
        CUDA_CHECK(cudaMalloc(&d_Q, q_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_K, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_V, kv_n * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_O, q_n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_Q, h_Q_h.data(), q_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, h_K_h.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, h_V_h.data(), kv_n * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_O, 0xff, q_n * sizeof(half)));  // NaN: catches unwritten rows

        launch_flash_prefill(d_O, d_Q, d_K, d_V, S, KV, NQH, NKVH, HD, SCALE);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_O(q_n);
        CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, q_n * sizeof(half), cudaMemcpyDeviceToHost));

        // Paged: the same K/V scattered over a pool in shuffled pages, the unused pages NaN;
        // the output must be bit-identical to the contiguous one
        const int np = (KV + KV_PAGE - 1) / KV_PAGE, pool_pages = 2 * np + 1, row = NKVH * HD;
        std::vector<int> pg(np);
        for (int i = 0; i < np; i++) pg[i] = 2 * (np - 1 - i) + 1;   // reversed, odd pages; even ones stay NaN
        std::vector<half> pk((size_t)pool_pages * KV_PAGE * row, __float2half(NAN)), pv = pk;
        for (int p = 0; p < KV; p++)
            for (int d = 0; d < row; d++) {
                const size_t dst = ((size_t)pg[p / KV_PAGE] * KV_PAGE + p % KV_PAGE) * row + d;
                pk[dst] = h_K_h[(size_t)p * row + d];
                pv[dst] = h_V_h[(size_t)p * row + d];
            }
        half *d_PK, *d_PV;
        int* d_pg;
        CUDA_CHECK(cudaMalloc(&d_PK, pk.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_PV, pv.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_pg, np * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_PK, pk.data(), pk.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_PV, pv.data(), pv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pg, pg.data(), np * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_O, 0xff, q_n * sizeof(half)));
        launch_flash_prefill(d_O, d_Q, d_PK, d_PV, S, KV, NQH, NKVH, HD, SCALE, d_pg);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<half> h_P(q_n);
        CUDA_CHECK(cudaMemcpy(h_P.data(), d_O, q_n * sizeof(half), cudaMemcpyDeviceToHost));
        cudaFree(d_PK); cudaFree(d_PV); cudaFree(d_pg);
        cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
        TEST_ASSERT(memcmp(h_P.data(), h_O.data(), q_n * sizeof(half)) == 0, "paged K/V output differs from contiguous");

        for (size_t i = 0; i < q_n; i++) {
            float got = __half2float(h_O[i]);
            float err = fabsf(got - ref[i]);
            // P is rounded to FP16 before the P·V mma, as in FlashAttention-2
            if (!(err <= 5e-3f + fabsf(ref[i]) * 5e-3f)) {
                fprintf(stderr, "  S=%d KV=%d mismatch at row %zu dim %zu: got %f, expected %f\n",
                        S, KV, i / (NQH * HD), i % HD, got, ref[i]);
                return false;
            }
            worst = fmaxf(worst, err);
        }
    }

    printf("PASSED (max abs err %.2e)\n", worst);
    return true;
}

// dequant_kv: K/V appended with append_kv into scattered pages (in two calls, so KIVI4 has a
// residual), dequantized back. Each value must be within half a quantization step of the
// original (plus FP16 rounding); KIVI4 K past the last full page is read from the residual and
// must be exact.
bool test_dequant_kv() {
    printf("Testing dequant_kv and prefill attention over quantized pages... ");
    const int H = 8, D = 64, N = 100, np = (N + PAGE - 1) / PAGE, pool_pages = 2 * np + 1;
    std::vector<float> kf(N * H * D), vf(N * H * D);
    srand(7);
    for (auto& x : kf) x = (rand() / (float)RAND_MAX - 0.5f) * 8.0f;
    for (auto& x : vf) x = (rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    std::vector<half> kh = to_half(kf), vh = to_half(vf);
    kf = to_float(kh), vf = to_float(vh);
    std::vector<int> pg(np), pos(N), zero(N, 0);
    for (int i = 0; i < np; i++) pg[i] = 2 * (np - 1 - i) + 1;
    for (int i = 0; i < N; i++) pos[i] = i;

    half *d_k, *d_v, *d_ok, *d_ov;
    int *d_pg, *d_pos, *d_zero, *d_slot;
    CUDA_CHECK(cudaMalloc(&d_k, N * H * D * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_v, N * H * D * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ok, N * H * D * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ov, N * H * D * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_pg, np * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_zero, N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_slot, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_k, kh.data(), N * H * D * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, vh.data(), N * H * D * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pg, pg.data(), np * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_zero, zero.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    const int one = 1;
    CUDA_CHECK(cudaMemcpy(d_slot, &one, sizeof(int), cudaMemcpyHostToDevice));

    const size_t slots = (size_t)pool_pages * H * PAGE;
    for (KvType t : {KvType::FP16, KvType::INT8, KvType::FP8, KvType::KIVI4}) {
        const bool kivi = t == KvType::KIVI4;
        PagedKV kv{};
        kv.kv_heads = H, kv.head_dim = D, kv.type = t, kv.gqa = 4;
        kv.pages = d_pg, kv.page_stride = 0, kv.res_slot = d_slot;
        const size_t bytes = slots * D / 2 * kv_pair_bytes(t);
        CUDA_CHECK(cudaMalloc(&kv.k, bytes));
        CUDA_CHECK(cudaMalloc(&kv.v, bytes));
        CUDA_CHECK(cudaMemset(kv.k, 0xff, bytes));
        CUDA_CHECK(cudaMemset(kv.v, 0xff, bytes));
        if (t != KvType::FP16) {
            CUDA_CHECK(cudaMalloc(&kv.k_scale, kivi ? slots / PAGE * 2 * D * sizeof(half) : slots * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&kv.v_scale, slots * 4));
        }
        if (kivi) CUDA_CHECK(cudaMalloc(&kv.k_res, 2 * H * PAGE * D * sizeof(half)));
        append_kv(kv, d_k, d_v, d_zero, d_pos, 70);
        append_kv(kv, d_k + 70 * H * D, d_v + 70 * H * D, d_zero, d_pos + 70, N - 70);
        dequant_kv(d_ok, d_ov, kv, 0, N, N);
        std::vector<half> ok(N * H * D), ov(N * H * D);
        CUDA_CHECK(cudaMemcpy(ok.data(), d_ok, ok.size() * sizeof(half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ov.data(), d_ov, ov.size() * sizeof(half), cudaMemcpyDeviceToHost));

        // Half a step of each value's quantization group, from the original values
        auto step = [&](const std::vector<float>& x, int p, int h, int d, bool is_k) {
            const float* row = &x[((size_t)p * H + h) * D];
            if (t == KvType::FP16) return 0.0f;
            if (t == KvType::INT8 || t == KvType::FP8) {
                float amax = 0;
                for (int e = 0; e < D; e++) amax = fmaxf(amax, fabsf(row[e]));
                return t == KvType::INT8 ? amax / 127 * 0.5f : fabsf(row[d]) / 16 + amax / 448 * 0.01f;
            }
            float lo = 1e30f, hi = -1e30f;
            if (is_k) {   // per channel over the page
                for (int r = p / PAGE * PAGE; r < p / PAGE * PAGE + PAGE; r++) {
                    const float y = x[((size_t)r * H + h) * D + d];
                    lo = fminf(lo, y), hi = fmaxf(hi, y);
                }
            } else {
                for (int e = 0; e < D; e++) lo = fminf(lo, row[e]), hi = fmaxf(hi, row[e]);
            }
            return (hi - lo) / 15 * 0.5f + 0.01f * (hi - lo);
        };
        float worst = 0;
        for (int p = 0; p < N; p++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < D; d++) {
                    const size_t i = ((size_t)p * H + h) * D + d;
                    const float ek = fabsf(__half2float(ok[i]) - kf[i]), ev = fabsf(__half2float(ov[i]) - vf[i]);
                    const bool res = kivi && p >= N / PAGE * PAGE;
                    const float tk = res ? 0.0f : step(kf, p, h, d, true) + fabsf(kf[i]) * 1e-3f;
                    const float tv = step(vf, p, h, d, false) + fabsf(vf[i]) * 1e-3f;
                    if (ek > tk || ev > tv) {
                        fprintf(stderr, "  %s pos %d head %d dim %d: K %f vs %f, V %f vs %f\n", kv_name(t), p, h, d,
                                __half2float(ok[i]), kf[i], __half2float(ov[i]), vf[i]);
                        return false;
                    }
                    worst = fmaxf(worst, fmaxf(ek, ev));
                }
        printf("%s %.3f ", kv_name(t), worst);

        // Prefill attention reading the pages directly must equal dequant + FP16 staging rows,
        // bit for bit: positions [0, done) from the pool, [done, N) from FP16 rows
        for (int done : {70, 33}) {
            const int S = N - done, QH = 4 * H;
            std::vector<half> qh(S * QH * D);
            for (auto& x : qh) x = __float2half((rand() / (float)RAND_MAX - 0.5f) * 2.0f);
            half *d_q, *d_sk, *d_sv, *d_o1, *d_o2;
            CUDA_CHECK(cudaMalloc(&d_q, qh.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_sk, N * H * D * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_sv, N * H * D * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_o1, qh.size() * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_o2, qh.size() * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_q, qh.data(), qh.size() * sizeof(half), cudaMemcpyHostToDevice));
            dequant_kv(d_sk, d_sv, kv, 0, done, N);
            CUDA_CHECK(cudaMemcpy(d_sk + done * H * D, d_k + done * H * D, S * H * D * sizeof(half), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_sv + done * H * D, d_v + done * H * D, S * H * D * sizeof(half), cudaMemcpyDeviceToDevice));
            const float sc = 0.125f;
            launch_flash_prefill(d_o1, d_q, d_sk, d_sv, S, N, QH, H, D, sc);
            launch_flash_prefill_quant(d_o2, d_q, kv, 0, done, N, d_k + done * H * D, d_v + done * H * D, H * D, S, N, QH, sc);
            std::vector<half> o1(qh.size()), o2(qh.size());
            CUDA_CHECK(cudaMemcpy(o1.data(), d_o1, o1.size() * sizeof(half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o2.data(), d_o2, o2.size() * sizeof(half), cudaMemcpyDeviceToHost));
            cudaFree(d_q); cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_o1); cudaFree(d_o2);
            if (memcmp(o1.data(), o2.data(), o1.size() * sizeof(half)) != 0) {
                fprintf(stderr, "  %s: prefill over the pages differs from dequant + staging (done %d)\n", kv_name(t), done);
                return false;
            }
        }
        cudaFree(kv.k); cudaFree(kv.v); cudaFree(kv.k_scale); cudaFree(kv.v_scale); cudaFree(kv.k_res);
    }
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ok); cudaFree(d_ov);
    cudaFree(d_pg); cudaFree(d_pos); cudaFree(d_zero); cudaFree(d_slot);
    printf("PASSED (max abs err)\n");
    return true;
}

// Sampling: many draws of one row (a different position each) against the CPU
// truncated softmax; a tiny top_p must give the argmax; seq and d_pos mode.
bool test_sample() {
    printf("[TEST] Sampling (temperature, top-p)\n");
    const int N = 1000, ROWS = 40000;
    const float T = 0.7f, P = 0.8f;
    std::vector<float> lf(N);
    unsigned r = 12345;
    for (int i = 0; i < N; i++) { r = r * 1664525u + 1013904223u; lf[i] = ((r >> 8) / 16777216.0f) * 8.0f - 4.0f; }
    std::vector<half> lh = to_half(lf);
    std::vector<float> sv(N);
    for (int i = 0; i < N; i++) sv[i] = __half2float(lh[i]) / T;
    std::vector<int> ord(N);
    for (int i = 0; i < N; i++) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sv[a] > sv[b]; });
    double total = 0; for (int i = 0; i < N; i++) total += exp(sv[i] - sv[ord[0]]);
    double acc = 0; float thr = 0;
    for (int k = 0; k < N; k++) { acc += exp(sv[ord[k]] - sv[ord[0]]); if (acc >= P * total) { thr = sv[ord[k]]; break; } }
    double kept = 0; for (int i = 0; i < N; i++) if (sv[i] >= thr) kept += exp(sv[i] - sv[ord[0]]);

    std::vector<half> big((size_t)ROWS * N);
    for (int b = 0; b < ROWS; b++) memcpy(&big[(size_t)b * N], lh.data(), N * sizeof(half));
    std::vector<int> pos(ROWS);
    for (int b = 0; b < ROWS; b++) pos[b] = b;
    half* d_l; int *d_res, *d_pos;
    CUDA_CHECK(cudaMalloc(&d_l, big.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_res, ROWS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pos, ROWS * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_l, big.data(), big.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), ROWS * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<int> res(ROWS), res2(ROWS);
    launch_sample(d_l, N, ROWS, d_res, nullptr, nullptr, 0, nullptr, nullptr, d_pos, T, P, 7);
    CUDA_CHECK(cudaMemcpy(res.data(), d_res, ROWS * sizeof(int), cudaMemcpyDeviceToHost));
    launch_sample(d_l, N, ROWS, d_res, nullptr, nullptr, 0, nullptr, nullptr, d_pos, T, P, 7);
    CUDA_CHECK(cudaMemcpy(res2.data(), d_res, ROWS * sizeof(int), cudaMemcpyDeviceToHost));
    TEST_ASSERT(res == res2, "same seed, same draws");

    std::vector<int> cnt(N, 0);
    for (int b = 0; b < ROWS; b++) {
        TEST_ASSERT(res[b] >= 0 && res[b] < N, "token in range");
        TEST_ASSERT(sv[res[b]] >= thr - 1e-3f, "token outside the top-p set");
        cnt[res[b]]++;
    }
    double worst = 0, tv = 0;
    for (int i = 0; i < N; i++) {
        const double p = sv[i] >= thr ? exp(sv[i] - sv[ord[0]]) / kept : 0.0, f = (double)cnt[i] / ROWS;
        tv += fabs(f - p);
        worst = std::max(worst, fabs(f - p) / (sqrt(p * (1 - p) / ROWS) + 1e-4));
    }
    printf("  top-p set %d tokens, total variation %.4f, worst |f-p| %.2f sigma\n",
           (int)std::count_if(sv.begin(), sv.end(), [&](float x) { return x >= thr; }), 0.5 * tv, worst);
    TEST_ASSERT(worst < 5.0, "frequencies off the truncated softmax");

    launch_sample(d_l, N, 64, d_res, nullptr, nullptr, 0, nullptr, nullptr, d_pos, T, 1e-6f, 7);
    CUDA_CHECK(cudaMemcpy(res.data(), d_res, 64 * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < 64; b++) TEST_ASSERT(res[b] == ord[0], "tiny top_p is the argmax");

    // d_pos mode: row b draws position d_pos[b] + 1 of sequence seq[b]; the same
    // (seq, position) in result mode must give the same token
    const int B = 8, MS = 64;
    std::vector<int> hseq(B), hdp(B), hop(B);
    for (int b = 0; b < B; b++) { hseq[b] = 3 * b + 1; hdp[b] = 5 + b; hop[b] = hdp[b] + 1; }
    int *d_seq, *d_dp, *d_op, *d_ids, *d_next;
    CUDA_CHECK(cudaMalloc(&d_seq, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_dp, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_op, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_ids, B * MS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next, B * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_seq, hseq.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dp, hdp.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_op, hop.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    launch_sample(d_l, N, B, d_res, nullptr, nullptr, 0, nullptr, d_seq, d_op, T, P, 9);
    launch_sample(d_l, N, B, nullptr, nullptr, d_dp, MS, d_next, d_seq, nullptr, T, P, 9);
    std::vector<int> a(B), nx(B), dp2(B);
    CUDA_CHECK(cudaMemcpy(a.data(), d_res, B * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(nx.data(), d_next, B * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dp2.data(), d_dp, B * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; b++) {
        TEST_ASSERT(a[b] == nx[b], "d_pos mode draws the same token");
        TEST_ASSERT(dp2[b] == hdp[b] + 1, "d_pos advances");
    }
    cudaFree(d_seq); cudaFree(d_dp); cudaFree(d_op); cudaFree(d_ids); cudaFree(d_next);
    cudaFree(d_l); cudaFree(d_res); cudaFree(d_pos);
    printf("  PASSED\n");
    return true;
}

int main() {
    printf("=== Kernel Unit Tests ===\n\n");

    int passed = 0, failed = 0;

    auto run = [&](bool (*fn)(), const char* name) {
        if (fn()) {
            passed++;
        } else {
            fprintf(stderr, "FAILED: %s\n", name);
            failed++;
        }
    };

    // M1: Element-wise
    run(test_residual_add, "Residual Add");
    run(test_silu_mul,     "SiLU+Mul");
    run(test_embedding,    "Embedding");

    // M2: Reduction
    run(test_rmsnorm,  "RMSNorm");
    run(test_softmax,  "Softmax");

    // M3: RoPE
    run(test_rope,     "RoPE");

    // M4: GEMM
    run(test_gemm_naive,     "GEMM Naive");
    run(test_gemm_tiled,     "GEMM Tiled");
    run(test_gemm_wmma,      "GEMM wmma");
    run(test_gemm_realistic, "GEMM Realistic");
    run(test_gemm_wmma_edges, "GEMM wmma edges");
    run(test_gemm_mma,        "GEMM mma.sync");
    run(test_gemm_mma_epilogues, "GEMM mma.sync epilogues");
    run(test_gemv,            "Decode GEMV");
    run(test_gate_up_fused,   "Fused gate/up + SwiGLU");
    run(test_gemv_fused,      "Fused RMSNorm / residual GEMV");
    run(test_gemv_qkv_rope,   "Fused QKV + RoPE GEMV");

    // M5: Attention
    run(test_attention_naive, "Attention Naive");
    run(test_flash_attention, "Flash Attention");
    run(test_flash_decode,    "Split-KV decode attention");
    run(test_flash_prefill,   "Tensor Core prefill attention");

    // Batched decode
    run(test_batched_decode,  "Batched decode");
    run(test_dequant_kv,      "Quantized KV dequant");
    run(test_sample,          "Sampling");

    printf("\n=== Results: %d passed, %d failed ===\n", passed, failed);
    return (failed > 0) ? 1 : 0;
}
