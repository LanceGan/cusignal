#include "cusignal/demod.h"
#include <math.h>

namespace cusignal {
namespace demod {

// ==========================================
// 核心 Kernel: 基于共轭差分的极速 FM 解调
// ==========================================
__global__ void fm_demod_kernel(float* out, const cuFloatComplex* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Python 的 diff 会让数组长度变成 N-1，它默认计算 idx+1 和 idx 的差
    if (idx < N - 1) {
        cuFloatComplex cur = in[idx + 1];  // 前向取点
        cuFloatComplex prev = in[idx];
        
        // 共轭相乘提取相位差
        float re = cur.x * prev.x + cur.y * prev.y;
        float im = cur.y * prev.x - cur.x * prev.y;
        
        out[idx] = atan2f(im, re); // 完美对齐 Python 的坐标轴！
    } else if (idx == N - 1) {
        // C++ 依然保持 2000 的长度，最后一位强行补 0
        out[idx] = 0.0f;
    }
}

// ==========================================
// 调度控制层
// ==========================================
void fm_demod(
    const cusignal::core::DeviceArray<cuFloatComplex>& in,
    cusignal::core::DeviceArray<float>& out)
{
    int N = in.size();
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    fm_demod_kernel<<<gridSize, blockSize>>>(out.data(), in.data(), N);
    
    cudaDeviceSynchronize();
}

} // namespace demod
} // namespace cusignal