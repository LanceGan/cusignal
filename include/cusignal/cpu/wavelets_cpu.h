#pragma once

#include <complex>
#include <functional>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace wavelets {

cusignal::core::HostArray<std::complex<float>> morlet(
    int M,
    float w = 5.0f,
    float s = 1.0f,
    bool complete = true);

template <typename T>
cusignal::core::HostArray<T> cwt(
    const cusignal::core::HostArray<float>& data,
    std::function<cusignal::core::HostArray<T>(int, float)> wavelet,
    const cusignal::core::HostArray<float>& widths);

}  // namespace wavelets
}  // namespace cpu
}  // namespace cusignal

