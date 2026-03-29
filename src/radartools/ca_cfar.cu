#include "cusignal/radartools.h"
#include <cmath>
#include <tuple>
#include <stdexcept>

namespace cusignal {
namespace radartools {

// ==========================================
// 辅助函数：计算 CA-CFAR 动态乘子 (alpha)
// 物理公式：alpha = N * (pfa^(-1/N) - 1)
// ==========================================
inline float cfar_alpha(float pfa, int N) {
    return N * (std::pow(pfa, -1.0f / N) - 1.0f);
}

// ==========================================
// Kernel 1: CA-CFAR 滑动窗口暴搜引擎
// ==========================================
__global__ void ca_cfar_kernel(
    float* d_threshold,
    bool* d_mask,
    const float* d_x,
    int size,
    int num_guard_cells,
    int num_train_cells,
    float alpha)
{
    // 每个线程负责判定数组中的一个“待检测单元 (CUT)”
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int margin = num_guard_cells + num_train_cells;

        // 【底层硬核优化】：直接在核函数内处理“雷达盲区”
        // 凡是靠近边缘、导致滑动窗口取不到足够参考单元的点，直接一票否决！
        if (idx < margin || idx >= size - margin) {
            d_threshold[idx] = 1e30f; // 将及格线设为无穷大
            d_mask[idx] = false;      // 强制判定为非目标
            return;
        }

        float sum = 0.0f;

        // 1. 采集左侧参考单元的能量底噪
        for (int i = 1; i <= num_train_cells; ++i) {
            sum += d_x[idx - num_guard_cells - i];
        }

        // 2. 采集右侧参考单元的能量底噪
        for (int i = 1; i <= num_train_cells; ++i) {
            sum += d_x[idx + num_guard_cells + i];
        }

        // 3. 计算局部平均底噪
        float avg = sum / (2.0f * num_train_cells);
        
        // 4. 计算动态及格线
        float threshold = avg * alpha;

        // 5. 宣判！
        d_threshold[idx] = threshold;
        d_mask[idx] = (d_x[idx] > threshold); // 大于及格线即触发报警 (True)
    }
}

// ==========================================
// Host 端：完美对齐官方 API，返回 Tuple
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<bool>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa)
{
    int size = x.size(); // CA-CFAR 通常对展平的数组或 1D 切片进行操作
    if (size == 0) {
        throw std::invalid_argument("Input array 'x' is empty.");
    }

    // 1. 动态生成返回容器 (阈值数组和掩码数组)
    cusignal::core::DeviceArray<float> threshold(x.shape());
    cusignal::core::DeviceArray<bool> mask(x.shape());

    // 2. 在 CPU 端预计算极其复杂的 Alpha 乘子
    int N = 2 * num_train_cells;
    float alpha = cfar_alpha(pfa, N);

    // 3. 部署 GPU 线程网格
    int blockSize = 256;
    int gridSize = (size + blockSize - 1) / blockSize;

    // 4. 轰鸣吧！让几万个滑动窗口同时开始扫荡！
    ca_cfar_kernel<<<gridSize, blockSize>>>(
        threshold.data(),
        mask.data(),
        x.data(),
        size,
        num_guard_cells,
        num_train_cells,
        alpha
    );
    
    // 确保所有警报判定完毕
    cudaDeviceSynchronize();

    // 5. 【架构艺术】：利用 std::make_tuple 和 std::move 极速打包返回！
    return std::make_tuple(std::move(threshold), std::move(mask));
}

} // namespace radartools
} // namespace cusignal