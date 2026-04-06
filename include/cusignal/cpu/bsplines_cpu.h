#pragma once

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace bsplines {

cusignal::core::HostArray<float> cubic(
    const cusignal::core::HostArray<float>& x);

cusignal::core::HostArray<float> quadratic(
    const cusignal::core::HostArray<float>& x);

cusignal::core::HostArray<float> gauss_spline(
    const cusignal::core::HostArray<float>& x,
    int n);

}  // namespace bsplines
}  // namespace cpu
}  // namespace cusignal
