#include "cusignal/cpu/filter_design_cpu.h"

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

}  // namespace

namespace cusignal {
namespace cpu {
namespace filter_design {

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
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
    const float cutoff_norm = cutoff / nyquist;
    if (cutoff_norm <= 0.0f || cutoff_norm >= 1.0f) {
        throw std::invalid_argument("firwin cutoff must be in (0, nyquist)");
    }

    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    const float alpha = (numtaps - 1) / 2.0f;
    for (int i = 0; i < numtaps; ++i) {
        const float m = i - alpha;
        float value = 0.0f;
        if (std::fabs(m) < 1e-8f) {
            value = cutoff_norm;
        } else {
            value = std::sin(kPi * cutoff_norm * m) / (kPi * m);
        }
        if (!pass_zero) {
            value = ((i == static_cast<int>(alpha)) ? 1.0f : 0.0f) - value;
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

}  // namespace filter_design
}  // namespace cpu
}  // namespace cusignal
