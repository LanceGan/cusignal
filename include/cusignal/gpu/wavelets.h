#pragma once
#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"
#include <functional>

namespace cusignal {
namespace gpu {
namespace wavelets {

// 1. cwt (连续小波变换)
// 100% 对齐 cusignal.cwt(data, wavelet, widths)
template<typename T>
cusignal::core::DeviceArray<T> cwt(
    const cusignal::core::DeviceArray<float>& data,
    std::function<cusignal::core::DeviceArray<T>(int, float)> wavelet,
    const cusignal::core::DeviceArray<float>& widths);

// 2. morlet (复 Morlet 小波)
// 100% 对齐 cusignal.morlet(M, w=5.0, s=1.0, complete=True)
cusignal::core::DeviceArray<cusignal::core::Complex64> morlet(
    int M, float w = 5.0f, float s = 1.0f, bool complete = true);

// 3. qmoflet (正交镜像滤波器)
// 注意：内部 100% 映射对齐 cusignal 源码中的 qmf(hk) 逻辑
cusignal::core::DeviceArray<float> qmoflet(
    const cusignal::core::DeviceArray<float>& hk);

// 4. cwtlet (赛题特有占位符)
// 注意：cusignal 源码中无此函数，提供安全接口防止编译崩溃
cusignal::core::DeviceArray<float> cwtlet(int M);

} // namespace wavelets
} // namespace gpu
} // namespace cusignal
