#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace estimation {

// 1D 卡尔曼滤波 (状态跟踪与平滑)
// in: 输入观测信号 (通常为平滑后的信号)
// out: 输出的卡尔曼最优估计信号
// Q: 过程噪声协方差 (默认 0.01)
// R: 测量噪声协方差 (默认 0.5)
void kalmanfilter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    float Q = 0.01f,
    float R = 0.5f
);

} // namespace estimation
} // namespace cusignal