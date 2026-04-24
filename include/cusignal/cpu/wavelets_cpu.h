#pragma once

#include <functional>

#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace wavelets {

cusignal::core::HostArray<cusignal::core::Complex64> morlet(
    int M,
    float w = 5.0f,
    float s = 1.0f,
    bool complete = true);

cusignal::core::HostArray<float> qmoflet(
    const cusignal::core::HostArray<float>& hk);

cusignal::core::HostArray<float> cwtlet(int M);

template <typename T>
cusignal::core::HostArray<T> cwt(
    const cusignal::core::HostArray<float>& data,
    std::function<cusignal::core::HostArray<T>(int, float)> wavelet,
    const cusignal::core::HostArray<float>& widths);

}  // namespace wavelets
}  // namespace cpu
}  // namespace cusignal
