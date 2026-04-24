#pragma once
#include "cusignal/core/device_array.h"
#include "cusignal/core/complex.h"
#include <cstdint> // 【新增】：为了使用 uint8_t 避开 vector<bool> 陷阱
#include <string>
#include <tuple>
#include <utility>

namespace cusignal {
namespace gpu {
namespace radartools {

// 1. 脉冲压缩核心算子 (补回了默认参数)
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize = false,
    const std::string& window = "",
    int nfft = 0);

cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);

// 2. 脉冲多普勒处理
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const std::string& window = "",
    int nfft = 0);

cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);

// 计算 CA-CFAR 的乘子 Alpha
float cfar_alpha(float pfa, int n);

// 3. CA-CFAR 恒虚警检测
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa = 1e-3f);

std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa = 1e-3f);

// 4. 模糊函数分析
cusignal::core::DeviceArray<float> ambgfun(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    float fs,
    float prf,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);

} // namespace radartools
} // namespace gpu
} // namespace cusignal
