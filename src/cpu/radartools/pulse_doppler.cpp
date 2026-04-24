#include "cusignal/cpu/radartools_cpu.h"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace cusignal {
namespace cpu {
namespace radartools {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float window_value(const std::string& window, int index, int length) {
    if (window == "hamming") {
        return 0.54f - 0.46f * std::cos((2.0f * kPi * index) / length);
    }
    if (window == "hann" || window == "hanning") {
        return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / length);
    }
    if (window == "blackman") {
        const float phase = (2.0f * kPi * index) / length;
        return 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
    }
    if (window == "none" || window.empty()) {
        return 1.0f;
    }
    throw std::invalid_argument("Unsupported window type: " + window);
}

}  // namespace

cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const std::string& window,
    int nfft) {
    if (window.empty() || window == "none") {
        return pulse_doppler(x, static_cast<const cusignal::core::HostArray<float>*>(nullptr), nfft);
    }

    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    const int num_pulses = static_cast<int>(x.shape()[0]);
    cusignal::core::HostArray<float> window_values(std::vector<size_t>{static_cast<size_t>(num_pulses)});
    for (int index = 0; index < num_pulses; ++index) {
        window_values[index] = window_value(window, index, num_pulses);
    }
    return pulse_doppler(x, &window_values, nfft);
}

cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<float>* window,
    int nfft) {
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    const int num_pulses = static_cast<int>(x.shape()[0]);
    const int samples_per_pulse = static_cast<int>(x.shape()[1]);
    const int actual_nfft = (nfft > 0) ? nfft : num_pulses;

    if (actual_nfft < num_pulses) {
        throw std::invalid_argument("nfft must be >= num_pulses.");
    }
    if (window != nullptr && static_cast<int>(window->size()) != num_pulses) {
        throw std::invalid_argument("window must have the same length as the pulse dimension");
    }

    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(actual_nfft), static_cast<size_t>(samples_per_pulse)});

    for (int sample = 0; sample < samples_per_pulse; ++sample) {
        for (int freq_bin = 0; freq_bin < actual_nfft; ++freq_bin) {
            Complex acc(0.0f, 0.0f);
            for (int pulse = 0; pulse < num_pulses; ++pulse) {
                const float weight = (window != nullptr) ? (*window)[pulse] : 1.0f;
                const float angle = -2.0f * kPi * freq_bin * pulse / actual_nfft;
                const Complex twiddle(std::cos(angle), std::sin(angle));
                acc += x[pulse * samples_per_pulse + sample] * weight * twiddle;
            }
            out[freq_bin * samples_per_pulse + sample] = acc;
        }
    }

    return out;
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
