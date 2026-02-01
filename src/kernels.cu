#include <vector>
#include <type_traits>
#include <cuda_fp16.h>

#include "../tester/utils.h"

#include "trace.h"
#include "flashAttention.h"

/**
 * @brief Computes the trace of a matrix.
 *
 * The trace of a matrix is defined as the sum of its diagonal elements.
 * This function expects a flattened row-major matrix stored in a
 * std::vector. If the matrix is not square, the trace will sum up
 * elements along the main diagonal up to the smaller of rows or cols.
 *
 * @tparam T The numeric type of matrix elements (e.g., float, int).
 * @param h_input A flattened matrix of size rows * cols.
 * @param rows Number of rows in the matrix.
 * @param cols Number of columns in the matrix.
 * @return The trace (sum of diagonal values) of the matrix.
 */
// template <typename T>
// T trace(const std::vector<T>& h_input, size_t rows, size_t cols) {
//   size_t min_dim = std::min(rows, cols);
//   dim3 block(256);
//   dim3 grid((min_dim + block.x - 1) / block.x);
//   // // 
//   // int elements_per_thread = 8;
//   // dim3 grid((min_dim + (block.x * elements_per_thread) - 1) / (block.x * elements_per_thread));
//   // //
//   T* d_input;
//   RUNTIME_CHECK(cudaMalloc(&d_input, rows * cols * sizeof(T)));
//   RUNTIME_CHECK(cudaMemcpy(d_input, h_input.data(), rows * cols * sizeof(T), cudaMemcpyHostToDevice));
//   T* d_output;
//   RUNTIME_CHECK(cudaMalloc(&d_output, sizeof(T)));
//   traceKernel<T><<<grid, block>>>(d_input, rows, cols, d_output);
//   // traceKernelOptimized<T, 256><<<grid, block>>>(d_input, rows, cols, d_output);
//   T h_output;
//   RUNTIME_CHECK(cudaMemcpy(&h_output, d_output, sizeof(T), cudaMemcpyDeviceToHost));
//   RUNTIME_CHECK(cudaFree(d_input));
//   RUNTIME_CHECK(cudaFree(d_output));
//   return h_output;
// }

template <typename T>
T trace(const std::vector<T>& h_input, size_t rows, size_t cols) {
    size_t min_dim = std::min(rows, cols);
    if (min_dim == 0) return 0;

    // 1. 分配并初始化显存
    T *d_input, *d_output;
    RUNTIME_CHECK(cudaMalloc(&d_input, rows * cols * sizeof(T)));
    RUNTIME_CHECK(cudaMemcpy(d_input, h_input.data(), rows * cols * sizeof(T), cudaMemcpyHostToDevice));
    
    RUNTIME_CHECK(cudaMalloc(&d_output, sizeof(T)));
    // 重要：确保初始值为0，因为内核内部使用 atomicAdd
    RUNTIME_CHECK(cudaMemset(d_output, 0, sizeof(T)));

    // 2. 配置线程块与网格
    const int block_size = 256;
    dim3 block(block_size);

    // 3. 使用模板元编程进行编译时分支
    if constexpr (std::is_same_v<T, float>) {
        // --- T 为 float 类型：调用基础内核 ---
        // 理由：如前所述，float 在高度优化的原子规约中可能由于硬件原子操作路径不同而变慢
        dim3 grid((min_dim + block.x - 1) / block.x);
        
        traceKernel<T><<<grid, block>>>(d_input, rows, cols, d_output);
    } else {
        // --- T 为非 float 类型 (如 int, double)：调用优化内核 ---
        int deviceId;
        cudaGetDevice(&deviceId);
        int numSMs;
        cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, deviceId);

        // 动态计算该内核在当前 GPU 上的最大活跃 Block 数
        int numBlocksPerSM;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSM, 
                                                      traceKernelOptimized<T, block_size>, 
                                                      block_size, 0);
        
        dim3 grid(numSMs * numBlocksPerSM);
        traceKernelOptimized<T, block_size><<<grid, block>>>(d_input, rows, cols, d_output);
    }

    // 4. 同步并获取结果
    T h_output;
    RUNTIME_CHECK(cudaMemcpy(&h_output, d_output, sizeof(T), cudaMemcpyDeviceToHost));

    // 5. 释放显存
    RUNTIME_CHECK(cudaFree(d_input));
    RUNTIME_CHECK(cudaFree(d_output));

    return h_output;
}

/**
 * @brief Computes flash attention for given query, key, and value tensors.
 * 
 * @tparam T Data type (float) for input/output tensors
 * @param[in] h_q Query tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] h_k Key tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[in] h_v Value tensor of shape [batch_size, src_seq_len, kv_heads, head_dim]
 * @param[out] h_o Output attention tensor of shape [batch_size, tgt_seq_len, query_heads, head_dim]
 * @param[in] batch_size Batch dimension size
 * @param[in] target_seq_len Target sequence length
 * @param[in] src_seq_len Source sequence length  
 * @param[in] query_heads Number of query attention heads
 * @param[in] kv_heads Number of key/value heads (supports grouped query attention)
 * @param[in] head_dim Dimension size of each attention head
 * @param[in] is_causal Whether to apply causal masking
 */
template <typename T>
void flashAttention(const std::vector<T>& h_q, const std::vector<T>& h_k,
                    const std::vector<T>& h_v, std::vector<T>& h_o,
                    int batch_size, int target_seq_len, int src_seq_len,
                    int query_heads, int kv_heads, int head_dim, bool is_causal) {
    
    // Calculate total sizes
    size_t q_size = batch_size * target_seq_len * query_heads * head_dim;
    size_t k_size = batch_size * src_seq_len * kv_heads * head_dim;
    size_t v_size = batch_size * src_seq_len * kv_heads * head_dim;
    size_t o_size = batch_size * target_seq_len * query_heads * head_dim;

    // Validate input sizes
    if (h_q.size() != q_size || h_k.size() != k_size || h_v.size() != v_size) {
        std::cerr << "Input tensor size mismatch!" << std::endl;
        return;
    }

    // Resize output if needed
    if (h_o.size() != o_size) {
        h_o.resize(o_size);
    }

    // Allocate device memory
    T *d_q, *d_k, *d_v, *d_o;
    RUNTIME_CHECK(cudaMalloc(&d_q, q_size * sizeof(T)));
    RUNTIME_CHECK(cudaMalloc(&d_k, k_size * sizeof(T)));
    RUNTIME_CHECK(cudaMalloc(&d_v, v_size * sizeof(T)));
    RUNTIME_CHECK(cudaMalloc(&d_o, o_size * sizeof(T)));

    // Copy input data to device
    RUNTIME_CHECK(cudaMemcpy(d_q, h_q.data(), q_size * sizeof(T), cudaMemcpyHostToDevice));
    RUNTIME_CHECK(cudaMemcpy(d_k, h_k.data(), k_size * sizeof(T), cudaMemcpyHostToDevice));
    RUNTIME_CHECK(cudaMemcpy(d_v, h_v.data(), v_size * sizeof(T), cudaMemcpyHostToDevice));

    // Initialize output to zero
    RUNTIME_CHECK(cudaMemset(d_o, 0, o_size * sizeof(T)));

    // Configure kernel launch parameters
    const int block_size = 256;
    dim3 block(block_size);

    // Grid dimensions: (1, target_seq_len, batch_size * query_heads)
    // Each block handles one query sequence position for one head in one batch
    dim3 grid(1, target_seq_len, batch_size * query_heads);

    // Calculate shared memory size (for attention scores)
    size_t shared_mem_size = src_seq_len * sizeof(float);

    // Calculate scale factor: 1 / sqrt(head_dim)
    // Use rsqrtf to match common CUDA SDPA implementations more closely.
    float scale_factor = rsqrtf((float)head_dim);

    // Launch kernel
    flashAttentionKernel<T><<<grid, block, shared_mem_size>>>(
        d_q, d_k, d_v, d_o,
        batch_size, target_seq_len, src_seq_len,
        query_heads, kv_heads, head_dim, is_causal,
        scale_factor
    );

    // Check for kernel launch errors
    RUNTIME_CHECK(cudaGetLastError());

    // Synchronize device
    RUNTIME_CHECK(cudaDeviceSynchronize());

    // Copy result back to host
    RUNTIME_CHECK(cudaMemcpy(h_o.data(), d_o, o_size * sizeof(T), cudaMemcpyDeviceToHost));

    // Free device memory
    RUNTIME_CHECK(cudaFree(d_q));
    RUNTIME_CHECK(cudaFree(d_k));
    RUNTIME_CHECK(cudaFree(d_v));
    RUNTIME_CHECK(cudaFree(d_o));
}

// *********************************************************************
// Explicit Template Instantiations (REQUIRED FOR LINKING WITH TESTER.O)
// DO NOT MODIFY THIS SECTION
// *********************************************************************
template int trace<int>(const std::vector<int>&, size_t, size_t);
template float trace<float>(const std::vector<float>&, size_t, size_t);
template void flashAttention<float>(const std::vector<float>&, const std::vector<float>&,
  const std::vector<float>&, std::vector<float>&,
  int, int, int, int, int, int, bool);
template void flashAttention<half>(const std::vector<half>&, const std::vector<half>&,
  const std::vector<half>&, std::vector<half>&,
  int, int, int, int, int, int, bool);
