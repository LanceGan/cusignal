#include "cusignal/cpu/filter_design_cpu.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

float kaiser_window_value(int index, int length, float beta, bool sym = true);

float resolve_nyquist(float nyq, float fs) {
    const float nyquist = (fs > 0.0f) ? (fs / 2.0f) : ((nyq > 0.0f) ? nyq : 1.0f);
    if (nyquist <= 0.0f) {
        throw std::invalid_argument("filter design requires a positive nyquist frequency");
    }
    return nyquist;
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
    if (window == "parzen") {
        const float N_form = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
        const float n = static_cast<float>(index) - N_form / 2.0f;
        const float n_norm = 2.0f * std::fabs(n) / static_cast<float>(length);
        if (n_norm <= 0.5f) {
            return 1.0f - 6.0f * n_norm * n_norm + 6.0f * n_norm * n_norm * n_norm;
        }
        if (n_norm <= 1.0f) {
            const float val = 1.0f - n_norm;
            return 2.0f * val * val * val;
        }
        return 0.0f;
    }
    if (window.rfind("kaiser:", 0) == 0) {
        const float beta = std::stof(window.substr(7));
        return kaiser_window_value(index, length, beta, sym);
    }
    throw std::invalid_argument("Unsupported window: " + window);
}

float firwin_scale_frequency(const std::vector<float>& passbands) {
    if (passbands.size() < 2 || passbands.size() % 2 != 0) {
        throw std::invalid_argument("firwin internal passband layout is invalid");
    }
    const float left = passbands[0];
    const float right = passbands[1];
    if (left <= 0.0f && right >= 1.0f) {
        return 0.0f;
    }
    if (left <= 0.0f) {
        return 0.0f;
    }
    if (right >= 1.0f) {
        return 1.0f;
    }
    return 0.5f * (left + right);
}

float kaiser_beta(float attenuation)
{
    if (attenuation > 50.0f) {
        return 0.1102f * (attenuation - 8.7f);
    }
    if (attenuation >= 21.0f) {
        const float delta = attenuation - 21.0f;
        return 0.5842f * std::pow(delta, 0.4f) + 0.07886f * delta;
    }
    return 0.0f;
}

float kaiser_attenuation(int numtaps, float width_norm)
{
    return 2.285f * static_cast<float>(numtaps - 1) * kPi * width_norm + 7.95f;
}

float kaiser_window_value(int index, int length, float beta, bool sym)
{
    if (length <= 1) {
        return 1.0f;
    }
    const float N_form = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
    const float alpha = N_form / 2.0f;
    const float n = static_cast<float>(index) - alpha;
    const float arg = beta * std::sqrt(std::max(1.0f - (n / alpha) * (n / alpha), 0.0f));
    return static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(arg))) /
           static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(beta)));
}

bool resolve_pass_zero(const std::vector<float>& cutoff, const std::string& pass_zero) {
    if (pass_zero == "lowpass") {
        if (cutoff.size() != 1) {
            throw std::invalid_argument("firwin pass_zero='lowpass' requires exactly one cutoff");
        }
        return true;
    }
    if (pass_zero == "highpass") {
        if (cutoff.size() != 1) {
            throw std::invalid_argument("firwin pass_zero='highpass' requires exactly one cutoff");
        }
        return false;
    }
    if (pass_zero == "bandpass") {
        if (cutoff.size() < 2) {
            throw std::invalid_argument("firwin pass_zero='bandpass' requires at least two cutoffs");
        }
        return false;
    }
    if (pass_zero == "bandstop") {
        if (cutoff.size() < 2) {
            throw std::invalid_argument("firwin pass_zero='bandstop' requires at least two cutoffs");
        }
        return true;
    }
    throw std::invalid_argument("firwin pass_zero must be bool or one of lowpass/highpass/bandpass/bandstop");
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
    if (numtaps <= 0) {
        throw std::invalid_argument("firwin requires numtaps > 0");
    }
    if (cutoff.empty()) {
        throw std::invalid_argument("firwin requires at least one cutoff frequency");
    }
    const float nyquist = resolve_nyquist(nyq, fs);
    const bool use_width_kaiser = (width > 0.0f);
    float beta = 0.0f;
    if (use_width_kaiser) {
        if (!(width < nyquist)) {
            throw std::invalid_argument("firwin width must be in (0, nyquist)");
        }
        beta = kaiser_beta(kaiser_attenuation(numtaps, width / nyquist));
    }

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
    for (size_t i = 1; i < bands.size(); ++i) {
        if (bands[i] <= bands[i - 1]) {
            throw std::invalid_argument("firwin cutoff frequencies must be strictly increasing");
        }
    }
    if (bands.size() % 2 != 0) {
        bands.push_back(1.0f);
    }
    if (numtaps % 2 == 0) {
        for (size_t i = 1; i < bands.size(); i += 2) {
            if (std::fabs(bands[i] - 1.0f) < 1e-8f) {
                throw std::invalid_argument("firwin with even numtaps must have zero response at nyquist");
            }
        }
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
        value *= use_width_kaiser ? kaiser_window_value(i, numtaps, beta, true)
                                  : window_value(window, i, numtaps, true);
        taps[static_cast<size_t>(i)] = value;
    }

    if (scale) {
        const float scale_freq = firwin_scale_frequency(bands);
        float scale_factor = 0.0f;
        for (int i = 0; i < numtaps; ++i) {
            const float m = static_cast<float>(i) - alpha;
            scale_factor += taps[static_cast<size_t>(i)] * std::cos(kPi * scale_freq * m);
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

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale,
    float nyq,
    float fs) {
    return firwin(numtaps, cutoff, width, window, resolve_pass_zero(cutoff, pass_zero), scale, nyq, fs);
}

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale,
    float nyq,
    float fs) {
    if (pass_zero == nullptr) {
        throw std::invalid_argument("firwin pass_zero string must not be null");
    }
    return firwin(numtaps, cutoff, width, window, std::string(pass_zero), scale, nyq, fs);
}

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale,
    float nyq,
    float fs) {
    return firwin(numtaps, std::vector<float>{cutoff}, width, window, resolve_pass_zero(std::vector<float>{cutoff}, pass_zero), scale, nyq, fs);
}

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale,
    float nyq,
    float fs) {
    if (pass_zero == nullptr) {
        throw std::invalid_argument("firwin pass_zero string must not be null");
    }
    return firwin(numtaps, cutoff, width, window, std::string(pass_zero), scale, nyq, fs);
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
    if (numtaps <= 0) {
        throw std::invalid_argument("firwin2 requires numtaps > 0");
    }
    if (freq.size() != gain.size() || freq.size() < 2) {
        throw std::invalid_argument("firwin2 requires freq/gain of same size >= 2");
    }
    if (nfreqs == 1) {
        throw std::invalid_argument("firwin2 requires nfreqs > 1 when specified");
    }
    if (nfreqs > 0 && nfreqs <= numtaps) {
        throw std::invalid_argument("firwin2 requires nfreqs > numtaps when specified");
    }
    const float nyquist = resolve_nyquist(nyq, fs);
    std::vector<float> norm_freq;
    norm_freq.reserve(freq.size());
    for (float f : freq) {
        if (f < 0.0f || f > nyquist) {
            throw std::invalid_argument("firwin2 frequencies must lie in [0, nyquist]");
        }
        norm_freq.push_back(f / nyquist);
    }
    if (norm_freq.front() != 0.0f || norm_freq.back() != 1.0f) {
        throw std::invalid_argument("firwin2 frequencies must start at 0 and end at nyquist");
    }
    if (norm_freq.size() > 1 && norm_freq[1] == 0.0f) {
        throw std::invalid_argument("firwin2 frequencies may not repeat 0");
    }
    if (norm_freq.size() > 1 && norm_freq[norm_freq.size() - 2] == 1.0f) {
        throw std::invalid_argument("firwin2 frequencies may not repeat nyquist");
    }
    for (size_t i = 1; i < norm_freq.size(); ++i) {
        if (norm_freq[i] < norm_freq[i - 1]) {
            throw std::invalid_argument("firwin2 frequencies must be nondecreasing");
        }
        if (i >= 2 && norm_freq[i] == norm_freq[i - 1] && norm_freq[i - 1] == norm_freq[i - 2]) {
            throw std::invalid_argument("firwin2 frequencies may not contain a value repeated more than twice");
        }
    }
    const bool type2 = (numtaps % 2 == 0) && !antisymmetric;
    const bool type3 = (numtaps % 2 == 1) && antisymmetric;
    const bool type4 = (numtaps % 2 == 0) && antisymmetric;
    if (type2 && std::fabs(gain.back()) > 1e-8f) {
        throw std::invalid_argument("firwin2 type-II filters must have zero gain at nyquist");
    }
    if (type3) {
        if (std::fabs(gain.front()) > 1e-8f || std::fabs(gain.back()) > 1e-8f) {
            throw std::invalid_argument("firwin2 type-III filters must have zero gain at 0 and nyquist");
        }
    }
    if (type4 && std::fabs(gain.front()) > 1e-8f) {
        throw std::invalid_argument("firwin2 type-IV filters must have zero gain at 0");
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
            const float f_left = norm_freq[static_cast<size_t>(left)];
            const float f_right = norm_freq[static_cast<size_t>(right)];
            if (std::fabs(f_right - f_left) < 1e-12f) {
                H[static_cast<size_t>(k)] = gain[static_cast<size_t>(right)];
            } else {
                const float alpha = (target - f_left) / (f_right - f_left);
                H[static_cast<size_t>(k)] =
                    gain[static_cast<size_t>(left)] +
                    alpha * (gain[static_cast<size_t>(right)] - gain[static_cast<size_t>(left)]);
            }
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
