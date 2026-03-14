#include "cusignal/correlate.h"

namespace cusignal {
namespace correlate {

// ==========================================
// 核心 Kernel: 零相位中心互相关 (mode='same')
// 完美复刻 SciPy/CuPy correlate(..., mode='same')
// ==========================================
__global__ void correlate_same_kernel(float* out, const float* in1, const float* in2, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float sum = 0.0f;
        
        // 【核心修复】：SciPy 严格的 mode='same' 偏移法则！
        // 偶数向下取整导致 M/2 和 (M-1)/2 在偶数时差 1，这里必须用 M/2！
        int shift = M / 2; 

        // 执行滑动互相关乘加
        for (int j = 0; j < M; ++j) {
            int in1_idx = idx + j - shift;
            // 越界部分自动补零 (Zero Padding)
            if (in1_idx >= 0 && in1_idx < N) {
                sum += in1[in1_idx] * in2[j];
            }
        }
        out[idx] = sum;
    }
}

// ==========================================
// 调度控制层
// ==========================================
void correlate_same(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    cusignal::core::DeviceArray<float>& out)
{
    int N = in1.size();
    int M = in2.size();
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    correlate_same_kernel<<<gridSize, blockSize>>>(out.data(), in1.data(), in2.data(), N, M);
    
    cudaDeviceSynchronize();
}

} // namespace correlate
} // namespace cusignal