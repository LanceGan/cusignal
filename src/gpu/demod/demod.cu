#include "cusignal/gpu/demod.h"
#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace demod {

// ==========================================
// 核心 Kernel：共轭相乘求相角 (彻底消灭 unwrap 和 diff)
// ==========================================
__global__ void fm_demod_kernel(float* out, const thrust::complex<float>* x, int N_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N_out) {
        // x[idx+1] 对应当前采样，x[idx] 对应前一个采样
        thrust::complex<float> curr = x[idx + 1];
        thrust::complex<float> prev = x[idx];
        
        // 计算复数共轭乘法：curr * conj(prev)
        // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
        float real_part = curr.real() * prev.real() + curr.imag() * prev.imag();
        float imag_part = curr.imag() * prev.real() - curr.real() * prev.imag();
        
        // atan2f 自动处理四个象限，并天然限制在 [-pi, pi] 之间
        // 这在数学上 100% 等效于 Python 里的 unwrap + diff！
        out[idx] = atan2f(imag_part, real_part);
    }
}

cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<thrust::complex<float>>& x,
    int axis)
{
    if (axis != -1 && axis != 0) {
        throw std::runtime_error("fm_demod: Only 1D array operations are currently supported in this C++ port.");
    }
    
    int N = x.size();
    if (N < 2) {
        throw std::runtime_error("fm_demod: Input array must have at least 2 elements to calculate diff.");
    }
    
    // 严格对齐 Python 中的 cp.diff 行为，输出长度为 N-1
    int N_out = N - 1;
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)N_out});
    
    int blockSize = 256;
    int gridSize = (N_out + blockSize - 1) / blockSize;
    
    fm_demod_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N_out);
    cudaDeviceSynchronize();
    
    return out;
}

} // namespace demod
} // namespace gpu
} // namespace cusignal
