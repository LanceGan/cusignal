#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace gpu {
namespace utility {

// 注入特定频率的高频干扰噪声
// 封装了底层的 add_noise_kernel
void add_noise(
    cusignal::core::DeviceArray<float>& sig, 
    const cusignal::core::DeviceArray<float>& t, 
    float noise_freq);

} // namespace utility
} // namespace gpu
} // namespace cusignal
