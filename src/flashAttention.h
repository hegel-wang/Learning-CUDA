#pragma once

#include <cuda_fp16.h>
#include <type_traits>
#include <cmath>
#include <cfloat>

template <typename T>
__device__ __forceinline__ float fa_to_float(T x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float fa_to_float<half>(half x) {
    return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T fa_from_float(float x) {
    return static_cast<T>(x);
}

template <>
__device__ __forceinline__ half fa_from_float<half>(float x) {
    return __float2half_rn(x);
}

// Flash Attention kernel - simplified but correct implementation
// Each block processes one query position for one head
template <typename T>
__global__ void flashAttentionKernel(
    const T* __restrict__ q,      // [batch_size, tgt_seq_len, query_heads, head_dim]
    const T* __restrict__ k,      // [batch_size, src_seq_len, kv_heads, head_dim]
    const T* __restrict__ v,      // [batch_size, src_seq_len, kv_heads, head_dim]
    T* __restrict__ o,            // [batch_size, tgt_seq_len, query_heads, head_dim]
    int batch_size, int tgt_seq_len, int src_seq_len,
    int query_heads, int kv_heads, int head_dim, bool is_causal,
    float scale_factor) {

    // Each block handles one query position for one head
    int batch_idx = blockIdx.z / query_heads;
    int head_idx = blockIdx.z % query_heads;
    int q_seq_idx = blockIdx.y;
    // For grouped query attention: each kv_head serves (query_heads / kv_heads) query heads.
    // (Tests assume query_heads % kv_heads == 0.)
    int group_size = (kv_heads > 0) ? (query_heads / kv_heads) : 0;
    int kv_head_idx = (group_size > 0) ? (head_idx / group_size) : 0;

    if (batch_idx >= batch_size || q_seq_idx >= tgt_seq_len || head_idx >= query_heads) {
        return;
    }

    int tid = threadIdx.x;
    int q_base = ((batch_idx * tgt_seq_len + q_seq_idx) * query_heads + head_idx) * head_dim;
    int o_base = q_base;

    // Shared memory for attention scores
    extern __shared__ float shared_mem[];
    float* attn_scores = shared_mem;

    // Step 1: Compute QK^T for all key positions (parallelized over threads)
    for (int k_seq_idx = tid; k_seq_idx < src_seq_len; k_seq_idx += blockDim.x) {
        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            int q_idx = q_base + d;
            int k_idx = ((batch_idx * src_seq_len + k_seq_idx) * kv_heads + kv_head_idx) * head_dim + d;

            float q_val = fa_to_float<T>(q[q_idx]);
            float k_val = fa_to_float<T>(k[k_idx]);
            score = fmaf(q_val, k_val, score);
        }
        score *= scale_factor;

        // Apply causal masking (match common SDPA implementation: large negative)
        if (is_causal && q_seq_idx < k_seq_idx) {
            score = -FLT_MAX;
        }

        attn_scores[k_seq_idx] = score;
    }
    __syncthreads();

    // Step 2: Find max score for numerical stability (parallel reduction)
    __shared__ float max_vals[256];  // blockDim.x == 256
    float thread_max = -FLT_MAX;
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        thread_max = fmaxf(thread_max, attn_scores[i]);
    }
    max_vals[tid] = thread_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            max_vals[tid] = fmaxf(max_vals[tid], max_vals[tid + stride]);
        }
        __syncthreads();
    }
    float max_score = max_vals[0];
    __syncthreads();

    // Step 3: exp(score - max) (use fast intrinsic)
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        attn_scores[i] = __expf(attn_scores[i] - max_score);
    }
    __syncthreads();

    // Step 4: Sum exp and normalize (parallel reduction)
    __shared__ float sum_vals[256];
    float thread_sum = 0.0f;
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        thread_sum += attn_scores[i];
    }
    sum_vals[tid] = thread_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sum_vals[tid] += sum_vals[tid + stride];
        }
        __syncthreads();
    }
    float sum_exp = sum_vals[0];
    __syncthreads();

    if (sum_exp > 0.0f) {
        float inv_sum = __fdividef(1.0f, sum_exp);
        for (int i = tid; i < src_seq_len; i += blockDim.x) {
            attn_scores[i] *= inv_sum;
        }
    } else {
        for (int i = tid; i < src_seq_len; i += blockDim.x) {
            attn_scores[i] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5: Compute output = attention_weights @ V
    // Each thread computes one output dimension
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k_seq_idx = 0; k_seq_idx < src_seq_len; ++k_seq_idx) {
            int v_idx = ((batch_idx * src_seq_len + k_seq_idx) * kv_heads + kv_head_idx) * head_dim + d;
            float v_val = fa_to_float<T>(v[v_idx]);
            acc = fmaf(attn_scores[k_seq_idx], v_val, acc);
        }

        // Write output
        o[o_base + d] = fa_from_float<T>(acc);
    }
}
