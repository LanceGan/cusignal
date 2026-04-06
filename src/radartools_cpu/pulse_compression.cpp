#include "cusignal/radartools_cpu.h"

#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace cpu {
namespace radartools {

cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize,
    const cusignal::core::HostArray<float>* window,
    int nfft) {
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    if (template_.shape().size() != 1) {
        throw std::invalid_argument("Input 'template_' must be a 1D array.");
    }

    const int num_pulses = static_cast<int>(x.shape()[0]);
    const int samples_per_pulse = static_cast<int>(x.shape()[1]);
    const int template_len = static_cast<int>(template_.size());
    const int actual_nfft = (nfft > 0) ? nfft : samples_per_pulse;

    if (actual_nfft != samples_per_pulse) {
        throw std::invalid_argument("CPU pulse_compression currently requires nfft == samples_per_pulse.");
    }
    if (window != nullptr && static_cast<int>(window->size()) != template_len) {
        throw std::invalid_argument("Window length must match template length.");
    }

    float norm_scale = 1.0f;
    if (normalize) {
        double energy = 0.0;
        for (int tap = 0; tap < template_len; ++tap) {
            Complex value = template_[tap];
            if (window != nullptr) {
                value *= (*window)[tap];
            }
            energy += std::norm(value);
        }
        if (energy > 0.0) {
            norm_scale = 1.0f / std::sqrt(static_cast<float>(energy));
        }
    }

    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)});

    for (int pulse = 0; pulse < num_pulses; ++pulse) {
        const int row_offset = pulse * samples_per_pulse;
        for (int sample = 0; sample < samples_per_pulse; ++sample) {
            Complex acc(0.0f, 0.0f);
            for (int tap = 0; tap < template_len; ++tap) {
                Complex waveform_value = template_[tap];
                if (window != nullptr) {
                    waveform_value *= (*window)[tap];
                }
                const int echo_idx = row_offset + ((sample + tap) % samples_per_pulse);
                acc += x[echo_idx] * std::conj(waveform_value);
            }
            out[row_offset + sample] = acc * norm_scale;
        }
    }

    return out;
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
