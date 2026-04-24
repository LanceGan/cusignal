#pragma once

#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace demod {

cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    int axis = -1);

}  // namespace demod
}  // namespace cpu
}  // namespace cusignal
