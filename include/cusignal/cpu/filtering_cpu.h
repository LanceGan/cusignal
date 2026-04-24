#pragma once

#include <string>
#include <utility>

#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

cusignal::core::HostArray<float> firfilter2(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis = -1);

cusignal::core::HostArray<float> lfilter_zi(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& a);

cusignal::core::HostArray<cusignal::core::Complex64> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N = -1,
    int axis = -1);

cusignal::core::HostArray<cusignal::core::Complex64> hilbert2(
    const cusignal::core::HostArray<float>& x,
    int N0 = -1,
    int N1 = -1);

cusignal::core::HostArray<cusignal::core::Complex64> freq_shift(
    const cusignal::core::HostArray<float>& x,
    float freq,
    float fs);

cusignal::core::HostArray<cusignal::core::Complex64> freq_shift(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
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

cusignal::core::HostArray<float> upfirdn(
    const cusignal::core::HostArray<float>& h,
    const cusignal::core::HostArray<float>& x,
    int up = 1,
    int down = 1,
    int axis = -1,
    const std::string& mode = "constant",
    float cval = 0.0f);

cusignal::core::HostArray<float> resample_poly(
    const cusignal::core::HostArray<float>& x,
    int up,
    int down,
    int axis = 0,
    const std::string& window = "kaiser:5.0",
    const std::string& padtype = "constant",
    float cval = 0.0f);

cusignal::core::HostArray<float> decimate(
    const cusignal::core::HostArray<float>& x,
    int q,
    int n = -1,
    const std::string& ftype = "iir",
    int axis = -1,
    bool zero_phase = true);

cusignal::core::HostArray<float> sosfilt(
    const cusignal::core::HostArray<float>& sos,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> sosfilt(
    const cusignal::core::HostArray<float>& sos,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis = -1);

cusignal::core::HostArray<cusignal::core::Complex64> channelize_poly(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& h,
    int n_chans);

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal
