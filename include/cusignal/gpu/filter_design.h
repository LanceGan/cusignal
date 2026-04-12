#pragma once
#include "cusignal/core/device_array.h"
#include <vector>
#include <string>

namespace cusignal {
namespace gpu {
namespace filter_design {

// 1. firwin (多频带数组版 - 100% 对齐原生接口)
cusignal::core::DeviceArray<float> firwin(
    int numtaps, 
    const std::vector<float>& cutoff, 
    float width = -1.0f,                  // 对应 Python 的 width=None
    const std::string& window = "hamming", 
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,                    // 对应 Python 的 nyq=None
    float fs = -1.0f);                    // 对应 Python 的 fs=None

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

// 2. firwin (单截止频率标量版)
cusignal::core::DeviceArray<float> firwin(
    int numtaps, 
    float cutoff, 
    float width = -1.0f,
    const std::string& window = "hamming", 
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

// 3. firwin2 (频率采样法 - 100% 对齐原生接口)
cusignal::core::DeviceArray<float> firwin2(
    int numtaps, 
    const std::vector<float>& freq, 
    const std::vector<float>& gain,
    int nfreqs = -1,                      // 对应 Python 的 nfreqs=None
    const std::string& window = "hamming",
    float nyq = -1.0f,                    // 对应 Python 的 nyq=None
    bool antisymmetric = false,           // 控制滤波器对称性 (Type III / IV)
    float fs = -1.0f);                    // 对应 Python 的 fs=None

} // namespace filter_design
} // namespace gpu
} // namespace cusignal
