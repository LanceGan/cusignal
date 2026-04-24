#pragma once
#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"
#include <functional>

namespace cusignal {
namespace gpu {
namespace wavelets {

// 1. cwt (连续小波变换)
// 对齐 cusignal.cwt(data, wavelet, widths) 常用接口
template<typename T>
cusignal::core::DeviceArray<T> cwt(
    const cusignal::core::DeviceArray<float>& data,
    std::function<cusignal::core::DeviceArray<T>(int, float)> wavelet,
    const cusignal::core::DeviceArray<float>& widths);

// 2. morlet (复 Morlet 小波)
// 对齐 cusignal.morlet(M, w=5.0, s=1.0, complete=True) 常用接口
cusignal::core::DeviceArray<cusignal::core::Complex64> morlet(
    int M, float w = 5.0f, float s = 1.0f, bool complete = true);

// 3. qmoflet (正交镜像滤波器)
// 注意：内部映射对齐 cusignal 源码中的 qmf(hk) 常用逻辑
cusignal::core::DeviceArray<float> qmoflet(
    const cusignal::core::DeviceArray<float>& hk);

// 4. cwtlet
// 注意：该函数为赛题扩展接口，当前提供稳定可调用实现
cusignal::core::DeviceArray<float> cwtlet(int M);

} // namespace wavelets
} // namespace gpu
} // namespace cusignal
