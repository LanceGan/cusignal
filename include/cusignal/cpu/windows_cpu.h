#pragma once

#include <vector>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace windows {

cusignal::core::HostArray<float> general_cosine(
    int M,
    const std::vector<float>& a,
    bool sym = true);

cusignal::core::HostArray<float> hamming(int M, bool sym = true);
cusignal::core::HostArray<float> hanning(int M, bool sym = true);
cusignal::core::HostArray<float> blackman(int M, bool sym = true);
cusignal::core::HostArray<float> taylor(int M, int nbar = 4, float sll = 30.0f, bool sym = true);
cusignal::core::HostArray<float> general_gaussian(int M, float p, float sig, bool sym = true);
cusignal::core::HostArray<float> kaiser(int M, float beta, bool sym = true);
cusignal::core::HostArray<float> parzen(int M, bool sym = true);
cusignal::core::HostArray<float> triang(int M, bool sym = true);

}  // namespace windows
}  // namespace cpu
}  // namespace cusignal
