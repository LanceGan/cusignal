#pragma once
#include "cusignal/core/device_array.h"
#include <string>

namespace cusignal {
namespace gpu {
namespace waveforms {

// 1.线性调频信号 (Chirp)
// 完全对齐 cusignal.chirp(t, f0, t1, f1, method='linear')
cusignal::core::DeviceArray<float> chirp(
    const cusignal::core::DeviceArray<float>& t,
    float f0, float t1, float f1,
    const std::string& method = "linear",
    float phi = 0.0f,
    bool vertex_zero = true);

// 简单的一维时间序列生成器 (类似 cp.linspace)
cusignal::core::DeviceArray<float> linspace(float start, float stop, int num, bool endpoint = true);

// 2. 高斯脉冲 (Gauss Pulse)
cusignal::core::DeviceArray<float> gausspulse(
    const cusignal::core::DeviceArray<float>& t,
    float fc,
    float bw = 0.5f,
    float bwr = -6.0f);

// 3. 方波信号 (Square)
cusignal::core::DeviceArray<float> square(
    const cusignal::core::DeviceArray<float>& t,
    float duty = 0.5f); // 新增占空比控制，完美对齐 scipy

// 4. 锯齿波/三角波 (Sawtooth)
cusignal::core::DeviceArray<float> sawtooth(
    const cusignal::core::DeviceArray<float>& t,
    float width = 1.0f); // 1.0为标准锯齿，0.5为等腰三角波

// 5. 单位脉冲/冲激函数 (Unit Pulse)
cusignal::core::DeviceArray<float> unit_pulse(
    int num_samples, 
    int idx = 0); // 默认在第 0 个点产生冲激

} // namespace waveforms
} // namespace gpu
} // namespace cusignal
