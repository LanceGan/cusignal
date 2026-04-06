#include "cusignal/gpu/utility.h"
#include <cmath>

namespace cusignal {
namespace gpu {
namespace utility {

// 底层 CUDA Kernel：注入特定频率的干扰噪声
__global__ void add_noise_kernel(float* sig, const float* t, float noise_freq, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        sig[idx] += 0.5f * sinf(2.0f * M_PI * noise_freq * t[idx]); 
    }
}

// 主机端 Wrapper 函数
void add_noise(cusignal::core::DeviceArray<float>& sig, const cusignal::core::DeviceArray<float>& t, float noise_freq) {
    int N = sig.size();
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    
    // 在 .cu 文件里合法地调度 Kernel
    add_noise_kernel<<<gridSize, blockSize>>>(sig.data(), t.data(), noise_freq, N);
    cudaDeviceSynchronize();
}

} // namespace utility
} // namespace gpu
} // namespace cusignal
