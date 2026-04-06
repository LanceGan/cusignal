#pragma once

#include <complex>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

cusignal::core::HostArray<std::complex<float>> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N = -1,
    int axis = -1);

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal

