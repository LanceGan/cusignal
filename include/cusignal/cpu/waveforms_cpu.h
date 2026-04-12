#pragma once

#include <string>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace waveforms {

cusignal::core::HostArray<float> linspace(float start, float stop, int num, bool endpoint = true);

cusignal::core::HostArray<float> chirp(
    const cusignal::core::HostArray<float>& t,
    float f0,
    float t1,
    float f1,
    const std::string& method = "linear",
    float phi = 0.0f,
    bool vertex_zero = true);

cusignal::core::HostArray<float> gausspulse(
    const cusignal::core::HostArray<float>& t,
    float fc,
    float bw = 0.5f,
    float bwr = -6.0f);

cusignal::core::HostArray<float> square(
    const cusignal::core::HostArray<float>& t,
    float duty = 0.5f);

cusignal::core::HostArray<float> sawtooth(
    const cusignal::core::HostArray<float>& t,
    float width = 1.0f);

cusignal::core::HostArray<float> unit_pulse(
    int num_samples,
    int idx = 0);

}  // namespace waveforms
}  // namespace cpu
}  // namespace cusignal
