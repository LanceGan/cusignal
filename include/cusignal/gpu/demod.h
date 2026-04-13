#pragma once
#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace gpu {
namespace demod {

// ------------------------------------------
// fm_demod (FM 信号解调)
// 任务二当前采用 1D 接口，输出长度与 diff 一致，为 N-1
// ------------------------------------------
cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    int axis = -1);

} // namespace demod
} // namespace gpu
} // namespace cusignal
