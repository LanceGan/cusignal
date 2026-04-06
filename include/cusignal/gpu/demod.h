#pragma once
#include "cusignal/core/device_array.h"
#include <thrust/complex.h>

namespace cusignal {
namespace gpu {
namespace demod {

// ------------------------------------------
// fm_demod (FM 信号解调)
// 100% 对齐 cusignal.demod.fm_demod(x, axis=-1)
// ------------------------------------------
cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<thrust::complex<float>>& x,
    int axis = -1);

} // namespace demod
} // namespace gpu
} // namespace cusignal
