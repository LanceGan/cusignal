#pragma once

#include <complex>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace demod {

cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<std::complex<float>>& x,
    int axis = -1);

}  // namespace demod
}  // namespace cpu
}  // namespace cusignal

