#pragma once
#include "cusignal/core/device_array.h"
#include <string>

namespace cusignal {
namespace gpu {
namespace correlate {

// 1. 1D 互相关
// 对齐 cusignal.correlate(in1, in2, mode='full', method='auto') 常用接口
cusignal::core::DeviceArray<float> correlate(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode = "full",
    const std::string& method = "auto");

// 2. 2D 互相关
// 对齐 cusignal.correlate2d(in1, in2, mode='full', boundary='fill', fillvalue=0) 常用接口
cusignal::core::DeviceArray<float> correlate2d(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode = "full",
    const std::string& boundary = "fill",
    float fillvalue = 0.0f);

// 3. 计算互相关偏移量
// 对齐 cusignal.correlation_lags(in1_len, in2_len, mode='full') 常用接口
// 返回值必须是整型 (int)
cusignal::core::DeviceArray<int> correlation_lags(
    int in1_len, 
    int in2_len, 
    const std::string& mode = "full");

} // namespace correlate
} // namespace gpu
} // namespace cusignal
