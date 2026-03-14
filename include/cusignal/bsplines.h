#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace bsplines {

// 生成 B 样条的高斯近似核 (Gauss Spline) 并进行平滑滤波 (mode='same')
// in: 输入的带噪信号 (经 FIR 滤波后)
// out: 输出的平滑包络信号
// n: B 样条的阶数 (默认 3 阶)
// radius: 核的计算半径 (默认 10, 即采样范围 [-10, 10])
void gauss_spline_filter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    int n = 3,
    int radius = 10
);

} // namespace bsplines
} // namespace cusignal