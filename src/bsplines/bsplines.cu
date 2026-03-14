#include "cusignal/bsplines.h"
#include <cmath>
#include <vector>

namespace cusignal {
namespace bsplines {

#define PI_F 3.14159265358979323846f

// ==========================================
// 核心 Kernel: Shared Memory 优化的 1D 零相位卷积
// 完美复刻 Python scipy.signal.convolve(..., mode='same')
// ==========================================
__global__ void convolve_same_kernel(float* out, const float* in, const float* kernel, int N, int kernel_size) {
    extern __shared__ float s_mem[];
    
    // 内存布局：前面存核，后面存带有【双向光晕】的数据块
    float* s_kernel = s_mem;
    float* s_in = &s_mem[kernel_size];

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int idx = bx * blockDim.x + tx;
    int half_k = kernel_size / 2;

    // 1. 协同加载：高斯核进入 L1 缓存
    if (tx < kernel_size) {
        s_kernel[tx] = kernel[tx];
    }

    // 2. 协同加载：核心数据块 (偏移 half_k 预留左光晕空间)
    int s_idx = tx + half_k;
    if (idx < N) {
        s_in[s_idx] = in[idx];
    } else {
        s_in[s_idx] = 0.0f;
    }

    // 3. 协同加载：左侧历史光晕 (Left Halo)
    if (tx < half_k) {
        int left_idx = idx - half_k;
        s_in[tx] = (left_idx >= 0) ? in[left_idx] : 0.0f;
    }

    // 4. 协同加载：右侧未来光晕 (Right Halo)
    if (tx < half_k) {
        int right_idx = idx + blockDim.x;
        s_in[s_idx + blockDim.x] = (right_idx < N) ? in[right_idx] : 0.0f;
    }

    // 必须等待所有数据落位！
    __syncthreads();

    // 5. 极速计算：中心对齐的滑动乘加
    if (idx < N) {
        float sum = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            // mode='same' 的索引映射法则：中心对齐，对称滑窗
            sum += s_in[tx + 2 * half_k - j] * s_kernel[j];
        }
        out[idx] = sum;
    }
}

// ==========================================
// 调度控制层：动态生成 Gauss Spline 核并触发卷积
// ==========================================
void gauss_spline_filter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    int n, int radius)
{
    // 1. 【严谨物理对账】根据 SciPy 数学定义推导 Gauss Spline 高斯核
    int kernel_size = 2 * radius + 1;
    std::vector<float> h_kernel(kernel_size);
    
    // 标准差推导公式: sigma^2 = (n + 1) / 12
    float sig2 = (n + 1) / 12.0f; 
    float sum = 0.0f;
    
    for (int i = 0; i < kernel_size; ++i) {
        float x = static_cast<float>(i - radius);
        // exp(-x^2 / (2 * sigma^2))
        h_kernel[i] = std::exp(-(x * x) / (2.0f * sig2));
        sum += h_kernel[i];
    }
    
    // 强制归一化 (对应 Python 的 spline_kernel / cp.sum)
    for (int i = 0; i < kernel_size; ++i) {
        h_kernel[i] /= sum;
    }

    // 2. 将造好的核推入 GPU 显存
    cusignal::core::DeviceArray<float> d_kernel(kernel_size);
    d_kernel.to_device(h_kernel);

    // 3. 启动 mode='same' 极限卷积
    int N = in.size();
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // 动态共享内存大小 = 核大小 + 线程块大小 + 左光晕 + 右光晕
    size_t shared_mem_size = (kernel_size + blockSize + 2 * (kernel_size / 2)) * sizeof(float);

    convolve_same_kernel<<<gridSize, blockSize, shared_mem_size>>>(
        out.data(), in.data(), d_kernel.data(), N, kernel_size
    );
    cudaDeviceSynchronize();
}

} // namespace bsplines
} // namespace cusignal