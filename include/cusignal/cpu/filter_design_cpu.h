#pragma once

#include <string>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace filter_design {

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

}  // namespace filter_design
}  // namespace cpu
}  // namespace cusignal

