#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace correlate {

// 1D 互相关算子 (匹配滤波) - 完美对齐 mode='same'
// in1: 输入信号 (如: 平滑后的接收信号)
// in2: 目标信号/滑动核 (如: 发射的完美波形)
// out: 输出的互相关能量信号
void correlate_same(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    cusignal::core::DeviceArray<float>& out
);

} // namespace correlate
} // namespace cusignal