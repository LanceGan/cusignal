#pragma once
#include "cusignal/core/device_array.h"
#include <cuComplex.h>
#include <cstdint> // 【新增】：为了使用 uint8_t 避开 vector<bool> 陷阱

namespace cusignal {
namespace gpu {
namespace radartools {

// 1. 脉冲压缩核心算子 (补回了默认参数)
cusignal::core::DeviceArray<cuFloatComplex> pulse_compression(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    const cusignal::core::DeviceArray<cuFloatComplex>& template_,
    bool normalize = false,                                   
    const cusignal::core::DeviceArray<float>* window = nullptr, 
    int nfft = 0);

// 2. 脉冲多普勒处理 (补回了默认参数)
cusignal::core::DeviceArray<cuFloatComplex> pulse_doppler(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    const std::string& window = "hamming", 
    int nfft = 0);

// 计算 CA-CFAR 的乘子 Alpha
float cfar_alpha(float pfa, int n);

// 3. CA-CFAR 恒虚警检测 (【关键】：将 bool 彻底改为 uint8_t)
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa);

// 4. 模糊函数分析 (补回了默认参数)
cusignal::core::DeviceArray<cuFloatComplex> ambgfun(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    float fs = 1.0f,                                                
    float prf = 1.0f,                                               
    const cusignal::core::DeviceArray<cuFloatComplex>* y = nullptr, 
    const std::string& cut = "2d",                                  
    float cutValue = 0.0f);

} // namespace radartools
} // namespace gpu
} // namespace cusignal
