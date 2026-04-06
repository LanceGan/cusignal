#include "cusignal/gpu/correlate.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace gpu {
namespace correlate {

// ==========================================
// 1. correlate (1D 互相关) 
// ==========================================
__global__ void correlate_1d_kernel(
    float* out, const float* in1, const float* in2, 
    int N, int M, int out_size, int shift) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_size) {
        float sum = 0.0f;
        // 核心数学公式：out[idx] = sum_j (in1[idx + j - shift] * in2[j])
        for (int j = 0; j < M; ++j) {
            int in1_idx = idx + j - shift;
            if (in1_idx >= 0 && in1_idx < N) {
                sum += in1[in1_idx] * in2[j]; // 实数信号的共轭等于其本身
            }
        }
        out[idx] = sum;
    }
}

cusignal::core::DeviceArray<float> correlate(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode,
    const std::string& method)
{
    int N = in1.size();
    int M = in2.size();
    
    int out_size = 0;
    int shift = 0;
    
    // 极其严谨地对齐 SciPy 中的 mode 切片截断逻辑
    if (mode == "full") {
        out_size = N + M - 1;
        shift = M - 1;
    } else if (mode == "same") {
        out_size = N;
        shift = M / 2; // correlate 的中心截断偏移
    } else if (mode == "valid") {
        out_size = std::max(N, M) - std::min(N, M) + 1;
        shift = (N >= M) ? 0 : (M - N);
    } else {
        throw std::invalid_argument("correlate: mode must be 'full', 'valid', or 'same'");
    }
    
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)out_size});
    int blockSize = 256;
    int gridSize = (out_size + blockSize - 1) / blockSize;
    
    correlate_1d_kernel<<<gridSize, blockSize>>>(
        out.data(), in1.data(), in2.data(), N, M, out_size, shift);
    cudaDeviceSynchronize();
    
    return out;
}

// ==========================================
// 2. correlate2d (2D 互相关)
// ==========================================
__global__ void correlate_2d_kernel(
    float* out, const float* in1, const float* in2, 
    int N1, int N2, int M1, int M2, 
    int out_N1, int out_N2, 
    int shift1, int shift2, 
    float fillvalue) 
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // col
    int y = blockIdx.y * blockDim.y + threadIdx.y; // row
    
    if (x < out_N2 && y < out_N1) {
        float sum = 0.0f;
        for (int i = 0; i < M1; ++i) {
            for (int j = 0; j < M2; ++j) {
                int r = y + i - shift1;
                int c = x + j - shift2;
                
                float val1 = fillvalue; // 默认对齐 boundary="fill" 的逻辑
                if (r >= 0 && r < N1 && c >= 0 && c < N2) {
                    val1 = in1[r * N2 + c];
                }
                
                sum += val1 * in2[i * M2 + j];
            }
        }
        out[y * out_N2 + x] = sum;
    }
}

cusignal::core::DeviceArray<float> correlate2d(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode,
    const std::string& boundary,
    float fillvalue)
{
    if (boundary != "fill") {
        throw std::runtime_error("correlate2d: Only boundary='fill' is currently supported in C++.");
    }
    
    int N1 = in1.shape()[0], N2 = in1.shape()[1];
    int M1 = in2.shape()[0], M2 = in2.shape()[1];
    
    int out_N1 = 0, shift1 = 0;
    int out_N2 = 0, shift2 = 0;
    
    // 对每个维度独立计算切片边界
    if (mode == "full") {
        out_N1 = N1 + M1 - 1; shift1 = M1 - 1;
        out_N2 = N2 + M2 - 1; shift2 = M2 - 1;
    } else if (mode == "same") {
        out_N1 = N1; shift1 = M1 / 2;
        out_N2 = N2; shift2 = M2 / 2;
    } else if (mode == "valid") {
        out_N1 = std::max(N1, M1) - std::min(N1, M1) + 1; shift1 = (N1 >= M1) ? 0 : (M1 - N1);
        out_N2 = std::max(N2, M2) - std::min(N2, M2) + 1; shift2 = (N2 >= M2) ? 0 : (M2 - N2);
    }
    
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)out_N1, (size_t)out_N2});
    
    dim3 blockSize(16, 16);
    dim3 gridSize((out_N2 + 15) / 16, (out_N1 + 15) / 16);
    
    correlate_2d_kernel<<<gridSize, blockSize>>>(
        out.data(), in1.data(), in2.data(), 
        N1, N2, M1, M2, 
        out_N1, out_N2, shift1, shift2, fillvalue);
    cudaDeviceSynchronize();
    
    return out;
}

// ==========================================
// 3. correlation_lags (获取相关性偏移坐标)
// ==========================================
cusignal::core::DeviceArray<int> correlation_lags(
    int in1_len, int in2_len, const std::string& mode)
{
    // 利用 CPU 计算轻量级的偏移数组，然后一次性推入 GPU
    std::vector<int> host_lags;
    
    if (mode == "full") {
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            host_lags.push_back(i);
        }
    } else if (mode == "same") {
        // 严格复刻 Python 源码中围绕 full 数组的中心截取逻辑
        std::vector<int> full_lags;
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            full_lags.push_back(i);
        }
        int mid = full_lags.size() / 2;
        int lag_bound = in1_len / 2;
        
        int end_offset = (in1_len % 2 == 0) ? 0 : 1;
        for (int i = mid - lag_bound; i < mid + lag_bound + end_offset; ++i) {
            host_lags.push_back(full_lags[i]);
        }
    } else if (mode == "valid") {
        int lag_bound = in1_len - in2_len;
        if (lag_bound >= 0) {
            for (int i = 0; i <= lag_bound; ++i) host_lags.push_back(i);
        } else {
            for (int i = lag_bound; i <= 0; ++i) host_lags.push_back(i);
        }
    } else {
        throw std::invalid_argument("correlation_lags: Invalid mode");
    }
    
    cusignal::core::DeviceArray<int> out(std::vector<size_t>{host_lags.size()});
    cudaMemcpy(out.data(), host_lags.data(), host_lags.size() * sizeof(int), cudaMemcpyHostToDevice);
    
    return out;
}

} // namespace correlate
} // namespace gpu
} // namespace cusignal
