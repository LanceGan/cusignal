#pragma once
#include "cusignal/core/device_array.h"
#include <string>

namespace cusignal {
namespace gpu {
namespace peak_finding {

// 1. argrelmin (寻找局部极小值)
// 100% 对齐 cusignal.argrelmin(data, axis=0, order=1, mode='clip')
cusignal::core::DeviceArray<int> argrelmin(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

// 2. argrelmax (寻找局部极大值)
// 100% 对齐 cusignal.argrelmax(data, axis=0, order=1, mode='clip')
cusignal::core::DeviceArray<int> argrelmax(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

// 3. argrelextrema (通用寻峰引擎)
// 100% 对齐 cusignal.argrelextrema(data, comparator, axis=0, order=1, mode='clip')
cusignal::core::DeviceArray<int> argrelextrema(
    const cusignal::core::DeviceArray<float>& data,
    const std::string& comparator,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

} // namespace peak_finding
} // namespace gpu
} // namespace cusignal
