#pragma once

#include <string>
#include <tuple>
#include <variant>

#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace spectral {

using SpectrogramData = std::variant<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<cusignal::core::Complex64>>;

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    SpectrogramData>
spectrogram(
    const cusignal::core::HostArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "tukey",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& mode = "psd");

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<cusignal::core::Complex64>>
stft(
    const cusignal::core::HostArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = 256,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "false",
    bool return_onesided = true,
    const std::string& boundary = "zeros",
    bool padded = true,
    int axis = -1);

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<cusignal::core::Complex64>>
csd(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& average = "mean");

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>>
istft(
    const cusignal::core::HostArray<cusignal::core::Complex64>& Zxx,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    bool input_onesided = true,
    bool boundary = true,
    int time_axis = -1,
    int freq_axis = -2);

cusignal::core::HostArray<float> lombscargle(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    const cusignal::core::HostArray<float>& freqs,
    bool precenter = false,
    bool normalize = false);

std::tuple<float, float> vectorstrength(
    const cusignal::core::HostArray<float>& events,
    float period);

}  // namespace spectral
}  // namespace cpu
}  // namespace cusignal
