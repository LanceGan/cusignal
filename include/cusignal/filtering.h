#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace filtering {

// 极速 FIR 一维滤波算子 (基于 Shared Memory 优化)
// in: 输入信号 (通常带有高频干扰)
// out: 输出的平滑信号
// taps: 滤波器抽头系数 (如 51 点的 FIR 系数)
void firfilter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    const cusignal::core::DeviceArray<float>& taps);

} // namespace filtering
} // namespace cusignal