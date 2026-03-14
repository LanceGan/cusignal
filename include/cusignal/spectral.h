#pragma once
#include "cusignal/core/device_array.h"

namespace cusignal {
namespace spectral {

// 谱分析算子 (提取 Spectrogram 时频特征矩阵)
// in: 输入信号 (1D)
// out_matrix: 输出的时频功率矩阵 (PSD), 展开为 1D 存储
// fs: 采样率 (默认 1000)
// nperseg: 每个分段的窗口长度 (默认 128)
// noverlap: 分段重叠长度 (默认 64)
void spectrogram_power(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out_matrix,
    float fs = 1000.0f,
    int nperseg = 128,
    int noverlap = 64
);

} // namespace spectral
} // namespace cusignal