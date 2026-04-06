#pragma once

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace windows {

cusignal::core::HostArray<float> hamming(int M, bool sym = true);
cusignal::core::HostArray<float> hanning(int M, bool sym = true);
cusignal::core::HostArray<float> blackman(int M, bool sym = true);
cusignal::core::HostArray<float> triang(int M, bool sym = true);

}  // namespace windows
}  // namespace cpu
}  // namespace cusignal

