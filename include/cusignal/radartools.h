#pragma once
#include "cusignal/core/device_array.h"
#include <cuComplex.h>

namespace cusignal {
namespace radartools {

// 脉冲压缩核心算子
// echo: 回波矩阵 (num_pulses x samples_per_pulse)
// waveform: 发射波形 (长度为 waveform_len)
// out: 输出的脉冲压缩矩阵 (大小与 echo 相同)
void pulse_compression(
    const cusignal::core::DeviceArray<cuFloatComplex>& echo,
    const cusignal::core::DeviceArray<cuFloatComplex>& waveform,
    cusignal::core::DeviceArray<cuFloatComplex>& out,
    int num_pulses, 
    int samples_per_pulse, 
    int waveform_len);

} // namespace radartools
} // namespace cusignal