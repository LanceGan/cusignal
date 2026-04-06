#include "cusignal/cpu/spectral_cpu.h"

#include <complex>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
using Complex = std::complex<float>;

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

std::vector<Complex> dft_complex(const std::vector<Complex>& input, int nfft, bool inverse) {
    std::vector<Complex> output(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / static_cast<float>(nfft) : 1.0f;
    for (int k = 0; k < nfft; ++k) {
        Complex acc(0.0f, 0.0f);
        for (size_t n = 0; n < input.size(); ++n) {
            const float angle = sign * 2.0f * kPi * static_cast<float>(k) * static_cast<float>(n) /
                                static_cast<float>(nfft);
            acc += input[n] * Complex(std::cos(angle), std::sin(angle));
        }
        output[static_cast<size_t>(k)] = acc * scale;
    }
    return output;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace spectral {

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>>
spectrogram(
    const cusignal::core::HostArray<float>& x,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    const std::string& detrend,
    bool return_onesided,
    const std::string& scaling,
    int axis,
    const std::string& mode) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D spectrogram is supported.");
    }
    if (mode != "psd") {
        throw std::invalid_argument("Only mode='psd' is supported.");
    }
    if (detrend != "constant" && detrend != "false" && detrend != "False" && detrend != "none") {
        throw std::invalid_argument("Unsupported detrend mode.");
    }
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : resolved_nperseg / 8;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    const int step = resolved_nperseg - resolved_noverlap;
    const int Nx = static_cast<int>(x.size());
    const int num_segments = (Nx <= resolved_nperseg) ? 1 : (1 + (Nx - resolved_nperseg) / step);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    std::vector<float> win(static_cast<size_t>(resolved_nperseg), 1.0f);
    for (int i = 0; i < resolved_nperseg; ++i) {
        win[static_cast<size_t>(i)] = window_value(window, i, resolved_nperseg);
    }
    const float win_energy = std::inner_product(win.begin(), win.end(), win.begin(), 0.0f);
    const float scale = 1.0f / (fs * win_energy);

    std::vector<float> freqs(static_cast<size_t>(num_freqs), 0.0f);
    for (int i = 0; i < num_freqs; ++i) {
        freqs[static_cast<size_t>(i)] = i * fs / resolved_nfft;
    }
    std::vector<float> times(static_cast<size_t>(num_segments), 0.0f);
    std::vector<float> sxx(static_cast<size_t>(num_freqs * num_segments), 0.0f);

    for (int seg = 0; seg < num_segments; ++seg) {
        const int start = seg * step;
        std::vector<Complex> segment(static_cast<size_t>(resolved_nfft), Complex(0.0f, 0.0f));
        float mean = 0.0f;
        if (detrend == "constant") {
            int count = 0;
            for (int i = 0; i < resolved_nperseg; ++i) {
                if (start + i < Nx) {
                    mean += x[static_cast<size_t>(start + i)];
                    ++count;
                }
            }
            if (count > 0) {
                mean /= count;
            }
        }
        for (int i = 0; i < resolved_nperseg; ++i) {
            if (start + i < Nx) {
                segment[static_cast<size_t>(i)] =
                    Complex((x[static_cast<size_t>(start + i)] - mean) * win[static_cast<size_t>(i)], 0.0f);
            }
        }
        const auto fft = dft_complex(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            float power = std::norm(fft[static_cast<size_t>(f)]) * scale;
            if (return_onesided && f > 0 && !(resolved_nfft % 2 == 0 && f == num_freqs - 1)) {
                power *= 2.0f;
            }
            if (scaling == "spectrum") {
                power *= fs;
            }
            sxx[static_cast<size_t>(f * num_segments + seg)] = power;
        }
        times[static_cast<size_t>(seg)] = (start + resolved_nperseg / 2.0f) / fs;
    }

    cusignal::core::HostArray<float> sxx_array(
        std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});
    sxx_array.from_host(sxx);
    return std::make_tuple(
        to_host_array_1d(freqs),
        to_host_array_1d(times),
        std::move(sxx_array));
}

}  // namespace spectral
}  // namespace cpu
}  // namespace cusignal
