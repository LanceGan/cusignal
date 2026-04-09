#include "cusignal/cpu/spectral_cpu.h"

#include <algorithm>
#include <complex>
#include <cmath>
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

template <typename T>
cusignal::core::HostArray<T> to_host_array_2d(
    const std::vector<T>& values,
    size_t rows,
    size_t cols) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{rows, cols});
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
    if (window == "tukey") {
        constexpr float alpha = 0.25f;
        if (alpha <= 0.0f) {
            return 1.0f;
        }
        if (alpha >= 1.0f) {
            return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / denom);
        }
        const float x = static_cast<float>(index) / denom;
        if (x < alpha * 0.5f) {
            return 0.5f * (1.0f + std::cos(kPi * ((2.0f * x / alpha) - 1.0f)));
        }
        if (x <= 1.0f - alpha * 0.5f) {
            return 1.0f;
        }
        return 0.5f * (1.0f + std::cos(kPi * ((2.0f * x / alpha) - (2.0f / alpha) + 1.0f)));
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

std::vector<float> build_window(const std::string& window, int nperseg) {
    std::vector<float> win(static_cast<size_t>(nperseg), 1.0f);
    for (int i = 0; i < nperseg; ++i) {
        win[static_cast<size_t>(i)] = window_value(window, i, nperseg);
    }
    return win;
}

int compute_num_segments(int Nx, int nperseg, int step) {
    return (Nx <= nperseg) ? 1 : (1 + (Nx - nperseg) / step);
}

std::vector<float> prepare_stft_signal(
    const cusignal::core::HostArray<float>& x,
    int nperseg,
    int noverlap,
    const std::string& boundary,
    bool padded) {
    std::vector<float> signal;
    x.to_host(signal);

    if (boundary == "zeros") {
        const int pad = nperseg / 2;
        std::vector<float> extended(static_cast<size_t>(signal.size() + 2 * pad), 0.0f);
        std::copy(signal.begin(), signal.end(), extended.begin() + pad);
        signal = std::move(extended);
    } else if (!boundary.empty() && boundary != "none") {
        throw std::invalid_argument("stft boundary must be 'zeros' or 'none'");
    }

    if (padded) {
        const int step = nperseg - noverlap;
        int target_size = static_cast<int>(signal.size());
        if (target_size <= nperseg) {
            target_size = nperseg;
        } else {
            const int rem = (target_size - nperseg) % step;
            if (rem != 0) {
                target_size += (step - rem);
            }
        }
        signal.resize(static_cast<size_t>(target_size), 0.0f);
    }

    return signal;
}

float compute_window_energy(const std::vector<float>& win) {
    return std::inner_product(win.begin(), win.end(), win.begin(), 0.0f);
}

float compute_window_sum_squared(const std::vector<float>& win) {
    const float sum = std::accumulate(win.begin(), win.end(), 0.0f);
    return sum * sum;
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
    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("spectrogram input must be non-empty");
    }
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : resolved_nperseg / 8;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("spectrogram requires nperseg > 0 and nfft >= nperseg");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("spectrogram noverlap must satisfy 0 <= noverlap < nperseg");
    }
    if (scaling != "density" && scaling != "spectrum") {
        throw std::invalid_argument("spectrogram scaling must be 'density' or 'spectrum'");
    }
    const int step = resolved_nperseg - resolved_noverlap;
    const int num_segments = compute_num_segments(Nx, resolved_nperseg, step);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = build_window(window, resolved_nperseg);
    const float win_energy = compute_window_energy(win);
    const float scale = 1.0f / (fs * win_energy);

    std::vector<float> freqs(static_cast<size_t>(num_freqs), 0.0f);
    for (int i = 0; i < num_freqs; ++i) {
        float bin = static_cast<float>(i);
        if (!return_onesided && i > resolved_nfft / 2) {
            bin = static_cast<float>(i - resolved_nfft);
        }
        freqs[static_cast<size_t>(i)] = bin * fs / resolved_nfft;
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

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<std::complex<float>>>
stft(
    const cusignal::core::HostArray<float>& x,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    bool detrend,
    bool return_onesided,
    const std::string& boundary,
    bool padded,
    int axis) {
    (void)boundary;
    (void)padded;
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D stft is supported.");
    }
    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("stft input must be non-empty");
    }
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : resolved_nperseg / 2;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("stft requires nperseg > 0 and nfft >= nperseg");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("stft noverlap must satisfy 0 <= noverlap < nperseg");
    }
    const auto signal = prepare_stft_signal(x, resolved_nperseg, resolved_noverlap, boundary, padded);
    const int step = resolved_nperseg - resolved_noverlap;
    const int signal_len = static_cast<int>(signal.size());
    const int num_segments = compute_num_segments(signal_len, resolved_nperseg, step);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = build_window(window, resolved_nperseg);
    std::vector<float> freqs(static_cast<size_t>(num_freqs), 0.0f);
    std::vector<float> times(static_cast<size_t>(num_segments), 0.0f);
    std::vector<Complex> zxx(static_cast<size_t>(num_freqs * num_segments), Complex(0.0f, 0.0f));

    for (int i = 0; i < num_freqs; ++i) {
        float bin = static_cast<float>(i);
        if (!return_onesided && i > resolved_nfft / 2) {
            bin = static_cast<float>(i - resolved_nfft);
        }
        freqs[static_cast<size_t>(i)] = bin * fs / static_cast<float>(resolved_nfft);
    }

    for (int seg = 0; seg < num_segments; ++seg) {
        const int start = seg * step;
        times[static_cast<size_t>(seg)] = (start + resolved_nperseg / 2.0f) / fs;
        std::vector<Complex> segment(static_cast<size_t>(resolved_nfft), Complex(0.0f, 0.0f));
        float mean = 0.0f;
        if (detrend) {
            int count = 0;
            for (int i = 0; i < resolved_nperseg; ++i) {
                if (start + i < signal_len) {
                    mean += signal[static_cast<size_t>(start + i)];
                    ++count;
                }
            }
            if (count > 0) {
                mean /= count;
            }
        }
        for (int i = 0; i < resolved_nperseg; ++i) {
            if (start + i < signal_len) {
                segment[static_cast<size_t>(i)] =
                    Complex((signal[static_cast<size_t>(start + i)] - mean) * win[static_cast<size_t>(i)], 0.0f);
            }
        }
        const auto fft = dft_complex(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            zxx[static_cast<size_t>(f * num_segments + seg)] = fft[static_cast<size_t>(f)];
        }
    }

    return std::make_tuple(
        to_host_array_1d(freqs),
        to_host_array_1d(times),
        to_host_array_2d(zxx, static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)));
}

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<std::complex<float>>>
csd(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    const std::string& detrend,
    bool return_onesided,
    const std::string& scaling,
    int axis,
    const std::string& average) {
    if (average != "mean") {
        throw std::invalid_argument("Only average='mean' is supported.");
    }
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    const auto win = build_window(window, resolved_nperseg);
    const float win_energy = compute_window_energy(win);
    const float win_sum_sq = compute_window_sum_squared(win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("csd invalid window statistics");
    }
    auto [freqs, tx, zxx_x] = stft(
        x, fs, window, nperseg, noverlap, nfft,
        detrend == "constant", return_onesided, "zeros", true, axis);
    auto [_, ty, zxx_y] = stft(
        y, fs, window, nperseg, noverlap, nfft,
        detrend == "constant", return_onesided, "zeros", true, axis);
    (void)tx;
    (void)ty;

    const size_t num_freqs = zxx_x.shape()[0];
    const size_t num_segments = zxx_x.shape()[1];
    std::vector<Complex> out(num_freqs, Complex(0.0f, 0.0f));
    for (size_t f = 0; f < num_freqs; ++f) {
        Complex accum(0.0f, 0.0f);
        for (size_t s = 0; s < num_segments; ++s) {
            accum += zxx_x[f * num_segments + s] * std::conj(zxx_y[f * num_segments + s]);
        }
        accum /= static_cast<float>(num_segments);
        float scale = 1.0f / (fs * win_energy);
        if (scaling == "spectrum") {
            scale = 1.0f / win_sum_sq;
        } else if (scaling != "density") {
            throw std::invalid_argument("csd scaling must be 'density' or 'spectrum'");
        }
        accum *= scale;
        if (return_onesided && f > 0) {
            const bool is_nyquist = (resolved_nfft % 2 == 0) && (f == num_freqs - 1);
            if (!is_nyquist) {
                accum *= 2.0f;
            }
        }
        out[f] = accum;
    }
    return std::make_tuple(std::move(freqs), to_host_array_1d(out));
}

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>>
istft(
    const cusignal::core::HostArray<std::complex<float>>& Zxx,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    bool input_onesided,
    bool boundary,
    int time_axis,
    int freq_axis) {
    (void)boundary;
    (void)time_axis;
    (void)freq_axis;
    if (Zxx.shape().size() != 2) {
        throw std::invalid_argument("istft requires 2D Zxx");
    }
    const int num_freqs = static_cast<int>(Zxx.shape()[0]);
    const int num_segments = static_cast<int>(Zxx.shape()[1]);
    const int resolved_nfft = (nfft > 0) ? nfft : (input_onesided ? (num_freqs - 1) * 2 : num_freqs);
    const int resolved_nperseg = (nperseg > 0) ? nperseg : resolved_nfft;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : resolved_nperseg / 2;
    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("istft requires nperseg > 0 and nfft >= nperseg");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("istft noverlap must satisfy 0 <= noverlap < nperseg");
    }
    const int step = resolved_nperseg - resolved_noverlap;
    const int output_length = (num_segments - 1) * step + resolved_nperseg;

    auto win = build_window(window, resolved_nperseg);
    std::vector<float> signal(static_cast<size_t>(output_length), 0.0f);
    std::vector<float> norm(static_cast<size_t>(output_length), 0.0f);
    for (int seg = 0; seg < num_segments; ++seg) {
        std::vector<Complex> full_fft(static_cast<size_t>(resolved_nfft), Complex(0.0f, 0.0f));
        for (int f = 0; f < num_freqs; ++f) {
            full_fft[static_cast<size_t>(f)] = Zxx[static_cast<size_t>(f * num_segments + seg)];
        }
        if (input_onesided) {
            for (int f = 1; f < num_freqs - (resolved_nfft % 2 == 0 ? 1 : 0); ++f) {
                full_fft[static_cast<size_t>(resolved_nfft - f)] = std::conj(full_fft[static_cast<size_t>(f)]);
            }
        }
        const auto time_seg = dft_complex(full_fft, resolved_nfft, true);
        const int start = seg * step;
        for (int i = 0; i < resolved_nperseg; ++i) {
            signal[static_cast<size_t>(start + i)] += time_seg[static_cast<size_t>(i)].real() * win[static_cast<size_t>(i)];
            norm[static_cast<size_t>(start + i)] += win[static_cast<size_t>(i)] * win[static_cast<size_t>(i)];
        }
    }
    for (size_t i = 0; i < signal.size(); ++i) {
        if (norm[i] > 1e-8f) {
            signal[i] /= norm[i];
        }
    }
    std::vector<float> times(static_cast<size_t>(output_length), 0.0f);
    for (int i = 0; i < output_length; ++i) {
        times[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }
    return std::make_tuple(to_host_array_1d(times), to_host_array_1d(signal));
}

cusignal::core::HostArray<float> lombscargle(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    const cusignal::core::HostArray<float>& freqs,
    bool precenter,
    bool normalize) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("lombscargle x/y size mismatch");
    }
    if (x.size() == 0 || freqs.size() == 0) {
        return to_host_array_1d(std::vector<float>(freqs.size(), 0.0f));
    }
    std::vector<float> centered_y(y.size(), 0.0f);
    if (precenter) {
        float mean = 0.0f;
        for (size_t i = 0; i < y.size(); ++i) {
            mean += y[i];
        }
        mean /= static_cast<float>(y.size());
        for (size_t i = 0; i < y.size(); ++i) {
            centered_y[i] = y[i] - mean;
        }
    } else {
        for (size_t i = 0; i < y.size(); ++i) {
            centered_y[i] = y[i];
        }
    }
    double y_dot = 0.0;
    for (float v : centered_y) {
        y_dot += static_cast<double>(v) * static_cast<double>(v);
    }

    std::vector<float> pgram(freqs.size(), 0.0f);
    for (size_t k = 0; k < freqs.size(); ++k) {
        const float f = freqs[k];
        float xc = 0.0f, xs = 0.0f, cc = 0.0f, ss = 0.0f, cs = 0.0f;
        for (size_t j = 0; j < x.size(); ++j) {
            const float c = std::cos(f * x[j]);
            const float s = std::sin(f * x[j]);
            xc += centered_y[j] * c;
            xs += centered_y[j] * s;
            cc += c * c;
            ss += s * s;
            cs += c * s;
        }
        const float tau = std::atan2(2.0f * cs, cc - ss) / (2.0f * f);
        const float c_tau = std::cos(f * tau);
        const float s_tau = std::sin(f * tau);
        const float term1 = xc * c_tau + xs * s_tau;
        const float term2 = xc * s_tau - xs * c_tau;
        const float den1 = cc * c_tau * c_tau + 2.0f * cs * c_tau * s_tau + ss * s_tau * s_tau;
        const float den2 = cc * s_tau * s_tau - 2.0f * cs * c_tau * s_tau + ss * c_tau * c_tau;
        float p = 0.0f;
        if (std::fabs(den1) > 1e-12f) {
            p += (term1 * term1) / den1;
        }
        if (std::fabs(den2) > 1e-12f) {
            p += (term2 * term2) / den2;
        }
        pgram[k] = normalize ? (y_dot > 1e-12 ? static_cast<float>(p / y_dot) : 0.0f) : 0.5f * p;
    }
    return to_host_array_1d(pgram);
}

std::tuple<float, float> vectorstrength(
    const cusignal::core::HostArray<float>& events,
    float period) {
    if (period <= 0.0f) {
        throw std::invalid_argument("vectorstrength period must be > 0");
    }
    if (events.size() == 0) {
        throw std::invalid_argument("vectorstrength events must be non-empty");
    }
    float sum_r = 0.0f;
    float sum_i = 0.0f;
    for (size_t i = 0; i < events.size(); ++i) {
        const float angle = 2.0f * kPi * events[i] / period;
        sum_r += std::cos(angle);
        sum_i += std::sin(angle);
    }
    const float mean_r = sum_r / static_cast<float>(events.size());
    const float mean_i = sum_i / static_cast<float>(events.size());
    return std::make_tuple(std::hypot(mean_r, mean_i), std::atan2(mean_i, mean_r));
}

}  // namespace spectral
}  // namespace cpu
}  // namespace cusignal
