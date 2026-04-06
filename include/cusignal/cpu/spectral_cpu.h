#pragma once

#include <string>
#include <tuple>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace spectral {

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>>
spectrogram(
    const cusignal::core::HostArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = 256,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& mode = "psd");

}  // namespace spectral
}  // namespace cpu
}  // namespace cusignal

