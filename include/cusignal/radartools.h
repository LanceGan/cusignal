#pragma once
#include "cusignal/core/device_array.h"
#include <cuComplex.h>

namespace cusignal {
namespace radartools {

// 脉冲压缩核心算子
// echo: 回波矩阵 (num_pulses x samples_per_pulse)
// waveform: 发射波形 (长度为 waveform_len)
// out: 输出的脉冲压缩矩阵 (大小与 echo 相同)
cusignal::core::DeviceArray<cuFloatComplex> pulse_compression(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    const cusignal::core::DeviceArray<cuFloatComplex>& template_,
    bool normalize = false,
    const cusignal::core::DeviceArray<float>* window = nullptr,
    int nfft = 0);

// 脉冲多普勒处理 (MTD)
// input: 脉冲压缩后的矩阵 (num_pulses x samples_per_pulse)
// out: 输出的多普勒矩阵 (大小与 input 相同)
cusignal::core::DeviceArray<cuFloatComplex> pulse_doppler(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    const std::string& window = "hamming", 
    int nfft = 0);


// 计算 CA-CFAR 的乘子 Alpha
// pfa: 虚警概率 (如 1e-6)
// n: 参考单元总数 (左右参考单元之和)
float cfar_alpha(float pfa, int n);

// CA-CFAR 恒虚警检测核心算子 (1D)
// input_power: 输入的信号功率数组 (1D)
// out_threshold: 输出的动态阈值数组 (与 input_power 等长)
// num_guard_cells: 单侧保护单元数
// num_train_cells: 单侧参考单元数
// pfa: 虚警概率
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<bool>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa);

// ==========================================
// 波形设计与评估算子
// ==========================================

// 模糊函数 (Ambiguity Function) 分析
// input_waveform: 一维发射波形 (长度为 N)
// out_ambg: 输出的二维模糊函数矩阵，大小为 (2N-1) * N
// N: 波形长度
cusignal::core::DeviceArray<cuFloatComplex> ambgfun(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    float fs = 1.0f,
    float prf = 1.0f,
    const cusignal::core::DeviceArray<cuFloatComplex>* y = nullptr, // 互模糊支持
    const std::string& cut = "2d",                                  // 剖面选项
    float cutValue = 0.0f) ;

} // namespace radartools
} // namespace cusignal

