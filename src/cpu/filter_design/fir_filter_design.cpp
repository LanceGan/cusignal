#include "cusignal/cpu/filter_design_cpu.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

float window_value(const std::string& window, int index, int length, bool sym = true) {
    if (length <= 1) {
        return 1.0f;
    }
    const float denom = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
    if (window == "boxcar" || window.empty()) {
        return 1.0f;
    }
    if (window == "hamming") {
        return 0.54f - 0.46f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "hann" || window == "hanning") {
        return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "blackman") {
        const float phase = (2.0f * kPi * index) / denom;
        return 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
    }
    if (window == "triang") {
        const float n = static_cast<float>(index) - (length - 1) / 2.0f;
        const float L = (length % 2 == 0) ? static_cast<float>(length) : static_cast<float>(length + 1);
        return 1.0f - std::fabs(2.0f * n / L);
    }
    throw std::invalid_argument("Unsupported window: " + window);
}

std::vector<float> build_firwin2_taps(
    int numtaps,
    const std::vector<float>& H,
    int nfft,
    const std::string& window,
    bool antisymmetric) {
    const int num_freqs = static_cast<int>(H.size());
    const float center = (numtaps - 1) / 2.0f;
    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    for (int i = 0; i < numtaps; ++i) {
        const float m = static_cast<float>(i) - center;
        float value = 0.0f;
        if (antisymmetric) {
            for (int k = 1; k < num_freqs - 1; ++k) {
                value += 2.0f * H[static_cast<size_t>(k)] *
                         std::sin(2.0f * kPi * static_cast<float>(k) * m / static_cast<float>(nfft));
            }
            if (nfft % 2 == 0) {
                value += H[static_cast<size_t>(num_freqs - 1)] * std::sin(kPi * m);
            }
        } else {
            value = H[0] + H[static_cast<size_t>(num_freqs - 1)] * std::cos(kPi * m);
            for (int k = 1; k < num_freqs - 1; ++k) {
                value += 2.0f * H[static_cast<size_t>(k)] *
                         std::cos(2.0f * kPi * static_cast<float>(k) * m / static_cast<float>(nfft));
            }
        }
        taps[static_cast<size_t>(i)] =
            (value / static_cast<float>(nfft)) * window_value(window, i, numtaps, true);
    }
    return taps;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace filter_design {

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    bool pass_zero,
    bool scale,
    float nyq,
    float fs) {
    (void)width;
    if (numtaps <= 0) {
        throw std::invalid_argument("firwin requires numtaps > 0");
    }
    const float nyquist = (fs > 0.0f) ? (fs / 2.0f) : ((nyq > 0.0f) ? nyq : 1.0f);

    std::vector<float> bands;
    if (pass_zero) {
        bands.push_back(0.0f);
    }
    for (float c : cutoff) {
        const float cutoff_norm = c / nyquist;
        if (cutoff_norm <= 0.0f || cutoff_norm >= 1.0f) {
            throw std::invalid_argument("firwin cutoff must be in (0, nyquist)");
        }
        bands.push_back(cutoff_norm);
    }
    if (bands.size() % 2 != 0) {
        bands.push_back(1.0f);
    }

    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    const float alpha = (numtaps - 1) / 2.0f;
    for (int i = 0; i < numtaps; ++i) {
        const float m = i - alpha;
        float value = 0.0f;
        const int num_passbands = static_cast<int>(bands.size() / 2);
        for (int band = 0; band < num_passbands; ++band) {
            const float left = bands[static_cast<size_t>(2 * band)];
            const float right = bands[static_cast<size_t>(2 * band + 1)];
            if (std::fabs(m) < 1e-8f) {
                value += right - left;
            } else {
                value += (std::sin(kPi * right * m) - std::sin(kPi * left * m)) / (kPi * m);
            }
        }
        value *= window_value(window, i, numtaps, true);
        taps[static_cast<size_t>(i)] = value;
    }

    if (scale) {
        float scale_factor = 0.0f;
        if (pass_zero) {
            scale_factor = std::accumulate(taps.begin(), taps.end(), 0.0f);
        } else {
            for (int i = 0; i < numtaps; ++i) {
                scale_factor += taps[static_cast<size_t>(i)] * ((i % 2 == 0) ? 1.0f : -1.0f);
            }
        }
        if (std::fabs(scale_factor) > 1e-8f) {
            for (float& tap : taps) {
                tap /= scale_factor;
            }
        }
    }

    return to_host_array_1d(taps);
}

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    bool pass_zero,
    bool scale,
    float nyq,
    float fs) {
    return firwin(numtaps, std::vector<float>{cutoff}, width, window, pass_zero, scale, nyq, fs);
}

cusignal::core::HostArray<float> firwin2(
    int numtaps,
    const std::vector<float>& freq,
    const std::vector<float>& gain,
    int nfreqs,
    const std::string& window,
    float nyq,
    bool antisymmetric,
    float fs) {
    if (freq.size() != gain.size() || freq.size() < 2) {
        throw std::invalid_argument("firwin2 requires freq/gain of same size >= 2");
    }
    const float nyquist = (fs > 0.0f) ? (fs / 2.0f) : ((nyq > 0.0f) ? nyq : 1.0f);
    std::vector<float> norm_freq;
    norm_freq.reserve(freq.size());
    for (float f : freq) {
        norm_freq.push_back(f / nyquist);
    }
    if (norm_freq.front() != 0.0f || norm_freq.back() != 1.0f) {
        throw std::invalid_argument("firwin2 frequencies must start at 0 and end at nyquist");
    }

    const int nfft = (nfreqs > 0) ? (2 * (nfreqs - 1))
                                  : (1 << (static_cast<int>(std::ceil(std::log2(static_cast<float>(numtaps)))) + 1));
    const int num_freqs = nfft / 2 + 1;
    std::vector<float> H(static_cast<size_t>(num_freqs), 0.0f);
    for (int k = 0; k < num_freqs; ++k) {
        const float target = static_cast<float>(k) / static_cast<float>(num_freqs - 1);
        auto it = std::lower_bound(norm_freq.begin(), norm_freq.end(), target);
        if (it == norm_freq.begin()) {
            H[static_cast<size_t>(k)] = gain.front();
        } else if (it == norm_freq.end()) {
            H[static_cast<size_t>(k)] = gain.back();
        } else {
            const int right = static_cast<int>(std::distance(norm_freq.begin(), it));
            const int left = right - 1;
            const float alpha = (target - norm_freq[static_cast<size_t>(left)]) /
                                (norm_freq[static_cast<size_t>(right)] - norm_freq[static_cast<size_t>(left)]);
            H[static_cast<size_t>(k)] =
                gain[static_cast<size_t>(left)] +
                alpha * (gain[static_cast<size_t>(right)] - gain[static_cast<size_t>(left)]);
        }
    }

    if (antisymmetric) {
        H[0] = 0.0f;
        if (numtaps % 2 == 1) {
            H[static_cast<size_t>(num_freqs - 1)] = 0.0f;
        }
    }

    return to_host_array_1d(build_firwin2_taps(numtaps, H, nfft, window, antisymmetric));
}

}  // namespace filter_design
}  // namespace cpu
}  // namespace cusignal
