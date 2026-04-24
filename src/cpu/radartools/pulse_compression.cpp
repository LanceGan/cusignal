#include "cusignal/cpu/radartools_cpu.h"

#include <cmath>
#include <complex>
#include <stdexcept>

namespace cusignal {
namespace cpu {
namespace radartools {

namespace {

cusignal::core::HostArray<float> make_window_array(const std::string& window, int length) {
    cusignal::core::HostArray<float> values(std::vector<size_t>{static_cast<size_t>(length)});
    if (window == "hamming") {
        for (int i = 0; i < length; ++i) {
            values[i] = 0.54f - 0.46f * std::cos((2.0f * static_cast<float>(M_PI) * i) / length);
        }
        return values;
    }
    if (window == "hann" || window == "hanning") {
        for (int i = 0; i < length; ++i) {
            values[i] = 0.5f - 0.5f * std::cos((2.0f * static_cast<float>(M_PI) * i) / length);
        }
        return values;
    }
    if (window == "blackman") {
        for (int i = 0; i < length; ++i) {
            const float phase = (2.0f * static_cast<float>(M_PI) * i) / length;
            values[i] = 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
        }
        return values;
    }
    throw std::invalid_argument("Unsupported window type: " + window);
}

}  // namespace

cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize,
    const std::string& window,
    int nfft) {
    if (window.empty() || window == "none") {
        return pulse_compression(x, template_, normalize, static_cast<const cusignal::core::HostArray<float>*>(nullptr), nfft);
    }

    auto window_values = make_window_array(window, static_cast<int>(template_.size()));
    return pulse_compression(x, template_, normalize, &window_values, nfft);
}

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

    if (actual_nfft < samples_per_pulse || actual_nfft < template_len) {
        throw std::invalid_argument("nfft must be >= samples_per_pulse and template length.");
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
            energy += cusignal::core::norm(value);
        }
        if (energy > 0.0) {
            norm_scale = 1.0f / std::sqrt(static_cast<float>(energy));
        }
    }

    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(num_pulses), static_cast<size_t>(actual_nfft)});

    for (int pulse = 0; pulse < num_pulses; ++pulse) {
        for (int sample = 0; sample < actual_nfft; ++sample) {
            Complex acc(0.0f, 0.0f);
            for (int tap = 0; tap < template_len; ++tap) {
                Complex waveform_value = template_[tap];
                if (window != nullptr) {
                    waveform_value *= (*window)[tap];
                }
                const int padded_index = (sample + tap) % actual_nfft;
                if (padded_index < samples_per_pulse) {
                    acc += x[pulse * samples_per_pulse + padded_index] * cusignal::core::conj(waveform_value);
                }
            }
            out[pulse * actual_nfft + sample] = acc * norm_scale;
        }
    }

    return out;
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
