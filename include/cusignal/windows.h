#pragma once
#include "cusignal/core/device_array.h"
#include <vector>

namespace cusignal {
namespace gpu {
namespace windows {

// 核心母体：广义余弦窗
cusignal::core::DeviceArray<float> general_cosine(
    int M, 
    const std::vector<float>& a, 
    bool sym = true);

// ------------------------------------------
// 基于广义余弦衍生的经典窗函数
// ------------------------------------------
cusignal::core::DeviceArray<float> blackman(int M, bool sym = true);
cusignal::core::DeviceArray<float> hamming(int M, bool sym = true);
cusignal::core::DeviceArray<float> hanning(int M, bool sym = true);
cusignal::core::DeviceArray<float> taylor(int M, int nbar = 4, float sll = 30.0f, bool sym = true);

// ------------------------------------------
// 独立解析方程的特殊窗函数
// ------------------------------------------
cusignal::core::DeviceArray<float> general_gaussian(int M, float p, float sig, bool sym = true);
cusignal::core::DeviceArray<float> kaiser(int M, float beta, bool sym = true);
cusignal::core::DeviceArray<float> parzen(int M, bool sym = true);
cusignal::core::DeviceArray<float> triang(int M, bool sym = true);

} // namespace windows
} // namespace gpu
} // namespace cusignal
