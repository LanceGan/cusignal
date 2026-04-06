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

}  // namespace correlate
}  // namespace cpu
}  // namespace cusignal

