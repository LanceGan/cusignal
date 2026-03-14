#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace wavelets {

// 连续小波变换 (CWT) - 基于 Ricker (Mexican Hat) 小波
// in: 输入信号 (1D, 长度 N)
// out_matrix: 输出的时频联合矩阵 (1D 展开存储, 大小为 num_widths * N)
// num_widths: 尺度数量 (默认 30, 对应尺度 a = 1, 2, ..., 30)
void cwt_ricker(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out_matrix,
    int num_widths = 30
);

} // namespace wavelets
} // namespace cusignal