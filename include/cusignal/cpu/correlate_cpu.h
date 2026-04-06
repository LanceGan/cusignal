#pragma once

#include <string>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace correlate {

cusignal::core::HostArray<float> correlate(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode = "full",
    const std::string& method = "auto");

cusignal::core::HostArray<float> correlate2d(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode = "full",
    const std::string& boundary = "fill",
    float fillvalue = 0.0f);

cusignal::core::HostArray<int> correlation_lags(
    int in1_len,
    int in2_len,
    const std::string& mode = "full");

}  // namespace correlate
}  // namespace cpu
}  // namespace cusignal
