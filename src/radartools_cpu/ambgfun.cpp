#include "cusignal/radartools_cpu.h"

#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace cpu {
namespace radartools {

namespace {

constexpr float kPi = 3.14159265358979323846f;

}  // namespace

cusignal::core::HostArray<Complex> ambgfun(
    const cusignal::core::HostArray<Complex>& x,
    float fs,
    float prf,
    const cusignal::core::HostArray<Complex>* y,
    const std::string& cut,
    float cutValue) {
    (void)fs;
    (void)prf;
    (void)cutValue;

    if (cut != "2d") {
        throw std::invalid_argument("Currently only cut='2d' is supported in this CPU port.");
    }
    if (x.shape().size() != 1) {
        throw std::invalid_argument("Input waveform must be a 1D array.");
    }

    const auto& ref = (y != nullptr) ? *y : x;
    if (ref.shape().size() != 1 || ref.size() != x.size()) {
        throw std::invalid_argument("Input 'y' must be a 1D array with the same length as 'x'.");
    }

    const int n = static_cast<int>(x.size());
    const int num_delays = 2 * n - 1;
    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(n), static_cast<size_t>(num_delays)});

    for (int tau_idx = 0; tau_idx < num_delays; ++tau_idx) {
        const int tau = tau_idx - (n - 1);
        for (int doppler = 0; doppler < n; ++doppler) {
            Complex acc(0.0f, 0.0f);
            for (int sample = 0; sample < n; ++sample) {
                const int shifted = sample - tau;
                if (shifted < 0 || shifted >= n) {
                    continue;
                }
                const Complex lagged = x[sample] * std::conj(ref[shifted]);
                const float angle = -2.0f * kPi * doppler * sample / n;
                const Complex twiddle(std::cos(angle), std::sin(angle));
                acc += lagged * twiddle;
            }
            const int shifted_doppler = (doppler + n / 2) % n;
            out[shifted_doppler * num_delays + tau_idx] = acc;
        }
    }

    return out;
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
