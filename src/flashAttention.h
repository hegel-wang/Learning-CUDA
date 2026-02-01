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

// Flash Attention kernel (naive, but correctness-focused)
// Each block computes one (batch, head, q_pos)
template <typename T>
__global__ void flashAttentionKernel(
    const T* __restrict__ q,      // [batch_size, tgt_seq_len, query_heads, head_dim]
    const T* __restrict__ k,      // [batch_size, src_seq_len, kv_heads, head_dim]
    const T* __restrict__ v,      // [batch_size, src_seq_len, kv_heads, head_dim]
    T* __restrict__ o,            // [batch_size, tgt_seq_len, query_heads, head_dim]
    int batch_size, int tgt_seq_len, int src_seq_len,
    int query_heads, int kv_heads, int head_dim, bool is_causal,
    float scale_factor) {

    int batch_idx = blockIdx.z / query_heads;
    int head_idx  = blockIdx.z % query_heads;
    int q_seq_idx = blockIdx.y;

    if (batch_idx >= batch_size || q_seq_idx >= tgt_seq_len || head_idx >= query_heads) return;

    // GQA: tests enforce query_heads % kv_heads == 0
    int group_size  = (kv_heads > 0) ? (query_heads / kv_heads) : 0;
    int kv_head_idx = (group_size > 0) ? (head_idx / group_size) : 0;

    int tid = threadIdx.x;
    int q_base = ((batch_idx * tgt_seq_len + q_seq_idx) * query_heads + head_idx) * head_dim;
    int o_base = q_base;

    extern __shared__ float attn_scores[]; // length src_seq_len

    // 1) scores
    for (int k_seq_idx = tid; k_seq_idx < src_seq_len; k_seq_idx += blockDim.x) {
        float score = 0.0f;
        int k_base = ((batch_idx * src_seq_len + k_seq_idx) * kv_heads + kv_head_idx) * head_dim;
        for (int d = 0; d < head_dim; ++d) {
            float qv = fa_to_float<T>(q[q_base + d]);
            float kv = fa_to_float<T>(k[k_base + d]);
            score = fmaf(qv, kv, score);
        }
        score *= scale_factor;
        if (is_causal && q_seq_idx < k_seq_idx) score = -FLT_MAX;
        attn_scores[k_seq_idx] = score;
    }
    __syncthreads();

    // 2) max (warp-shuffle reduction; 256 threads => 8 warps)
    int lane = tid & 31;
    int warp_id = tid >> 5;
    float thread_max = -FLT_MAX;
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        thread_max = fmaxf(thread_max, attn_scores[i]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        thread_max = fmaxf(thread_max, __shfl_down_sync(0xffffffff, thread_max, offset));
    }
    __shared__ float warp_max[8];
    if (lane == 0) warp_max[warp_id] = thread_max;
    __syncthreads();
    float max_score = -FLT_MAX;
    if (warp_id == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_max[lane] : -FLT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    max_score = warp_max[0];

    // 3) exp(score-max)
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        attn_scores[i] = __expf(attn_scores[i] - max_score);
    }
    __syncthreads();

    // 4) sum + normalize (warp-shuffle reduction)
    float thread_sum = 0.0f;
    for (int i = tid; i < src_seq_len; i += blockDim.x) {
        thread_sum += attn_scores[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
    }
    __shared__ float warp_sum[8];
    if (lane == 0) warp_sum[warp_id] = thread_sum;
    __syncthreads();
    float sum_exp = 0.0f;
    if (warp_id == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_sum[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) warp_sum[0] = v;
    }
    __syncthreads();
    sum_exp = warp_sum[0];

    if (sum_exp > 0.0f) {
        float inv_sum = __fdividef(1.0f, sum_exp);
        for (int i = tid; i < src_seq_len; i += blockDim.x) {
            attn_scores[i] *= inv_sum;
        }
    } else {
        for (int i = tid; i < src_seq_len; i += blockDim.x) attn_scores[i] = 0.0f;
    }
    __syncthreads();

    // 5) output
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k_seq_idx = 0; k_seq_idx < src_seq_len; ++k_seq_idx) {
            int v_base = ((batch_idx * src_seq_len + k_seq_idx) * kv_heads + kv_head_idx) * head_dim;
            float vv = fa_to_float<T>(v[v_base + d]);
            acc = fmaf(attn_scores[k_seq_idx], vv, acc);
        }
        o[o_base + d] = fa_from_float<T>(acc);
    }
}
