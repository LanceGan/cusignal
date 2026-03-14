#pragma once
#include "cusignal/core/device_array.h"
#include <cuComplex.h> // 引入 CUDA 官方的复数数学库

namespace cusignal {
namespace demod {

// FM 解调算子 (提取瞬时频率特征)
// in: 输入的复基带解析信号 (I/Q 两路)
// out: 输出的实数解调信号 (瞬时频率)
void fm_demod(
    const cusignal::core::DeviceArray<cuFloatComplex>& in,
    cusignal::core::DeviceArray<float>& out
);

} // namespace demod
} // namespace cusignal