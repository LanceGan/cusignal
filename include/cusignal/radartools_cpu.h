#pragma once

#include <complex>
#include <cstdint>
#include <string>
#include <tuple>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace radartools {

using Complex = std::complex<float>;

cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize = false,
    const cusignal::core::HostArray<float>* window = nullptr,
    int nfft = 0);

cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const std::string& window = "hamming",
    int nfft = 0);

float cfar_alpha(float pfa, int n);

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa);

cusignal::core::HostArray<Complex> ambgfun(
    const cusignal::core::HostArray<Complex>& x,
    float fs = 1.0f,
    float prf = 1.0f,
    const cusignal::core::HostArray<Complex>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
