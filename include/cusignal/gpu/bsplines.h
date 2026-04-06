#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace gpu {
namespace bsplines {

// 1. 三次 B 样条
// 100% 对齐 cusignal.bsplines.bsplines.cubic(x)
cusignal::core::DeviceArray<float> cubic(
    const cusignal::core::DeviceArray<float>& x);

// 2. 二次 B 样条
// 100% 对齐 cusignal.bsplines.bsplines.quadratic(x)
cusignal::core::DeviceArray<float> quadratic(
    const cusignal::core::DeviceArray<float>& x);

// 3. 高斯近似 B 样条
// 100% 对齐 cusignal.bsplines.bsplines.gauss_spline(x, n)
cusignal::core::DeviceArray<float> gauss_spline(
    const cusignal::core::DeviceArray<float>& x,
    int n);

} // namespace bsplines
} // namespace gpu
} // namespace cusignal
