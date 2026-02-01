#pragma once

template <typename T>
__global__ void traceKernel(T* d_input, size_t rows, size_t cols, T* d_output) {
    size_t min_dim = min(rows, cols);
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    T local_val = 0;

    // 1. 每个线程读取对应的对角线元素
    if (idx < min_dim) {
        local_val = d_input[idx * cols + idx];
    }

    // 2. 使用 Warp Shuffle 进行内部规约
    // 注意：即使 idx >= min_dim，这些线程也应参与规约（值为0），以保证同步掩码一致
    for (int offset = 16; offset > 0; offset /= 2) {
        local_val += __shfl_down_sync(0xffffffff, local_val, offset);
    }

    // 3. 每个 Warp 的第一个线程将结果累加到全局输出
    if ((threadIdx.x % 32) == 0) {
        // 只有当该 Warp 至少有一个线程在有效范围内时才累加
        // 或者直接 atomicAdd，因为无效线程的 local_val 是 0
        if (idx - (threadIdx.x % 32) < min_dim) {
            atomicAdd(d_output, local_val);
        }
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void traceKernelOptimized(const T* d_input, size_t rows, size_t cols, T* d_output) {
    size_t min_dim = min(rows, cols);
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + tid;
    size_t stride = blockDim.x * gridDim.x;

    T local_sum = 0;

    // 1. 网格跨步循环：每个线程累加多个对角线元素
    // 跨步访问：idx, idx + stride, idx + 2*stride...
    for (size_t i = idx; i < min_dim; i += stride) {
        // 对角线索引计算：i * cols + i = i * (cols + 1)
        local_sum += d_input[i * (cols + 1)];
    }

    // 2. Warp 内规约 (Shuffle)
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    // 3. Block 内规约 (Shared Memory)
    // 假设 BLOCK_SIZE 为 256，则有 8 个 Warp
    static __shared__ T shared_sums[32]; // 最大支持 1024 线程的 Block
    int lane = tid % 32;
    int wid = tid / 32;

    if (lane == 0) {
        shared_sums[wid] = local_sum;
    }

    __syncthreads();

    // 4. 由第一个 Warp 规约所有 Warp 的结果
    if (wid == 0) {
        // 读取之前 shared memory 里的各个 warp 分数
        T final_warp_sum = (tid < (blockDim.x / 32)) ? shared_sums[lane] : 0;
        
        // 再次进行 Warp Shuffle
        for (int offset = 16; offset > 0; offset /= 2) {
            final_warp_sum += __shfl_down_sync(0xffffffff, final_warp_sum, offset);
        }

        // 5. 每个 Block 仅执行一次全局原子操作
        if (tid == 0) {
            atomicAdd(d_output, final_warp_sum);
        }
    }
}