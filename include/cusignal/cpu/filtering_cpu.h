#pragma once

#include <complex>
#include <string>
#include <utility>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis = -1);

cusignal::core::HostArray<std::complex<float>> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N = -1,
    int axis = -1);

cusignal::core::HostArray<std::complex<float>> freq_shift(
    const cusignal::core::HostArray<float>& x,
    float freq,
    float fs);

cusignal::core::HostArray<std::complex<float>> freq_shift(
    const cusignal::core::HostArray<std::complex<float>>& x,
    float freq,
    float fs);

cusignal::core::HostArray<float> detrend(
    const cusignal::core::HostArray<float>& data,
    int axis = -1,
    const std::string& type = "linear",
    int bp = 0,
    bool overwrite_data = false);

cusignal::core::HostArray<float> wiener(
    const cusignal::core::HostArray<float>& im,
    int mysize = 3,
    float noise = -1.0f);

cusignal::core::HostArray<float> resample(
    const cusignal::core::HostArray<float>& x,
    int num,
    int axis = 0,
    const std::string& window = "",
    const std::string& domain = "time");

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> resample(
    const cusignal::core::HostArray<float>& x,
    int num,
    const cusignal::core::HostArray<float>& t,
    int axis = 0,
    const std::string& window = "",
    const std::string& domain = "time");

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal
