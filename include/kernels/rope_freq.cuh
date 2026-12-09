#pragma once
#include "kernels/kernels.cuh"

// RoPE frequency of pair i, with Llama 3 scaling (see rope.cu). Shared by
// rope_kernel and the fused QKV GEMV epilogue so both rotate identically.
__device__ __forceinline__ float llama3_scaled_freq(float freq, RopeScaling s) {
    float wavelen = 2.0f * 3.14159265358979f / freq;
    float low_wavelen  = s.original_max_pos / s.low_freq_factor;
    float high_wavelen = s.original_max_pos / s.high_freq_factor;
    if (wavelen < high_wavelen) return freq;
    if (wavelen > low_wavelen)  return freq / s.factor;
    float smooth = (s.original_max_pos / wavelen - s.low_freq_factor)
                 / (s.high_freq_factor - s.low_freq_factor);
    return (1.0f - smooth) * freq / s.factor + smooth * freq;
}

__device__ __forceinline__ float rope_freq(int pair, int head_dim, float theta, RopeScaling s) {
    float freq = 1.0f / powf(theta, (2.0f * pair) / (float)head_dim);
    return llama3_scaled_freq(freq, s);
}
