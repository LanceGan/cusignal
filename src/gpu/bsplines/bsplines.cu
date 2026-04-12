#include "cusignal/gpu/bsplines.h"
#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace bsplines {

// ==========================================
// 1. 三次 B 样条 Kernel (Cubic)
// ==========================================
__global__ void cubic_kernel(float* out, const float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float abs_x = fabsf(x[idx]);
        
        // 严格对齐 SciPy cubic 分段方程
        if (abs_x <= 1.0f) {
            out[idx] = 2.0f / 3.0f - abs_x * abs_x + 0.5f * abs_x * abs_x * abs_x;
        } else if (abs_x <= 2.0f) {
            float val = 2.0f - abs_x;
            out[idx] = 1.0f / 6.0f * val * val * val;
        } else {
            out[idx] = 0.0f; // 超出支撑区间为 0
        }
    }
}

cusignal::core::DeviceArray<float> cubic(const cusignal::core::DeviceArray<float>& x) {
    int N = x.size();
    cusignal::core::DeviceArray<float> out(x.shape());
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    cubic_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// 2. 二次 B 样条 Kernel (Quadratic)
// ==========================================
__global__ void quadratic_kernel(float* out, const float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float abs_x = fabsf(x[idx]);
        
        // 严格对齐 SciPy quadratic 分段方程
        if (abs_x <= 0.5f) {
            out[idx] = 0.75f - abs_x * abs_x;
        } else if (abs_x <= 1.5f) {
            float val = 1.5f - abs_x;
            out[idx] = 0.5f * val * val;
        } else {
            out[idx] = 0.0f;
        }
    }
}

cusignal::core::DeviceArray<float> quadratic(const cusignal::core::DeviceArray<float>& x) {
    int N = x.size();
    cusignal::core::DeviceArray<float> out(x.shape());
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    quadratic_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// 3. 高斯样条 Kernel (Gauss Spline)
// ==========================================
__global__ void gauss_spline_kernel(float* out, const float* x, int N, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // 严格对齐 SciPy gauss_spline 方程：
        // sigma^2 = (n + 1) / 12
        // output = 1 / sqrt(2*pi*sigma^2) * exp(-x^2 / (2*sigma^2))
        
        float signsq = (n + 1.0f) / 12.0f;
        float norm_factor = 1.0f / sqrtf(2.0f * M_PI * signsq);
        
        out[idx] = norm_factor * expf(-x[idx] * x[idx] / (2.0f * signsq));
    }
}

cusignal::core::DeviceArray<float> gauss_spline(const cusignal::core::DeviceArray<float>& x, int n) {
    if (n < 0) {
        throw std::invalid_argument("gauss_spline requires n >= 0");
    }
    int N = x.size();
    cusignal::core::DeviceArray<float> out(x.shape());
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    gauss_spline_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N, n);
    cudaDeviceSynchronize();
    return out;
}

} // namespace bsplines
} // namespace gpu
} // namespace cusignal
