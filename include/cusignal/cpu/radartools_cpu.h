#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace radartools {

using Complex = cusignal::core::Complex64;

cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize = false,
    const std::string& window = "",
    int nfft = 0);

cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize,
    const cusignal::core::HostArray<float>* window,
    int nfft = 0);

cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const std::string& window = "",
    int nfft = 0);

cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<float>* window,
    int nfft = 0);

float cfar_alpha(float pfa, int n);

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa = 1e-3f);

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa = 1e-3f);

cusignal::core::HostArray<float> ambgfun(
    const cusignal::core::HostArray<Complex>& x,
    float fs,
    float prf,
    const cusignal::core::HostArray<Complex>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
