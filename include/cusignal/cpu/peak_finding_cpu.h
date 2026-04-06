#pragma once

#include <string>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace peak_finding {

cusignal::core::HostArray<int> argrelextrema(
    const cusignal::core::HostArray<float>& data,
    const std::string& comparator,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

cusignal::core::HostArray<int> argrelmin(
    const cusignal::core::HostArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

cusignal::core::HostArray<int> argrelmax(
    const cusignal::core::HostArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

}  // namespace peak_finding
}  // namespace cpu
}  // namespace cusignal
