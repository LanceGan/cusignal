#include "cusignal/cpu/filtering_cpu.h"

#include <algorithm>
#include <complex>
#include <numeric>
#include <stdexcept>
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

std::vector<float> estimate_firfilter_with_state(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>* zi,
    std::vector<float>* zf_out) {
    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        float sum = 0.0f;
        for (size_t j = 0; j < b.size(); ++j) {
            if (i >= j) {
                sum += x[i - j] * b[j];
            }
        }
        if (zi != nullptr && i < b.size() - 1) {
            sum += (*zi)[i];
        }
        out[i] = sum;
    }

    if (zf_out != nullptr) {
        zf_out->assign(b.size() > 0 ? b.size() - 1 : 0, 0.0f);
        if (b.size() > 1) {
            for (size_t k = 0; k < b.size() - 1; ++k) {
                float state = 0.0f;
                for (size_t j = k + 1; j < b.size(); ++j) {
                    const size_t x_index = x.size() - 1 - (j - (k + 1));
                    if (x_index < x.size()) {
                        state += b[j] * x[x_index];
                    }
                }
                (*zf_out)[k] = state;
            }
        }
    }

    return out;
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

std::vector<Complex> build_resampled_spectrum(
    const std::vector<Complex>& spectrum,
    int output_size) {
    const int input_size = static_cast<int>(spectrum.size());
    const int preserved = std::min(input_size, output_size);
    const int nyq = preserved / 2 + 1;
    const int neg_count = preserved - nyq;

    std::vector<Complex> output(static_cast<size_t>(output_size), Complex(0.0f, 0.0f));
    for (int i = 0; i < nyq; ++i) {
        output[static_cast<size_t>(i)] = spectrum[static_cast<size_t>(i)];
    }
    for (int i = 0; i < neg_count; ++i) {
        output[static_cast<size_t>(output_size - neg_count + i)] =
            spectrum[static_cast<size_t>(input_size - neg_count + i)];
    }

    if (preserved % 2 == 0) {
        const int preserved_nyq = preserved / 2;
        if (output_size < input_size) {
            output[static_cast<size_t>(preserved_nyq)] +=
                spectrum[static_cast<size_t>(input_size - preserved_nyq)];
        } else if (input_size < output_size) {
            const Complex nyq_val = spectrum[static_cast<size_t>(preserved_nyq)] * 0.5f;
            output[static_cast<size_t>(preserved_nyq)] = nyq_val;
            output[static_cast<size_t>(output_size - preserved_nyq)] = nyq_val;
        }
    }

    return output;
}

std::vector<float> resample_fft_host(
    const cusignal::core::HostArray<float>& x,
    int num,
    const std::string& domain) {
    if (x.size() == 0) {
        return {};
    }

    std::vector<Complex> spectrum(static_cast<size_t>(x.size()), Complex(0.0f, 0.0f));
    if (domain == "time") {
        std::vector<Complex> signal(static_cast<size_t>(x.size()), Complex(0.0f, 0.0f));
        for (size_t i = 0; i < x.size(); ++i) {
            signal[i] = Complex(x[i], 0.0f);
        }
        spectrum = dft_complex(signal, static_cast<int>(x.size()), false);
    } else if (domain == "freq") {
        for (size_t i = 0; i < x.size(); ++i) {
            spectrum[i] = Complex(x[i], 0.0f);
        }
    } else {
        throw std::invalid_argument("resample domain must be 'time' or 'freq'");
    }

    const auto resized = build_resampled_spectrum(spectrum, num);
    const auto time_signal = dft_complex(resized, num, true);

    std::vector<float> out(static_cast<size_t>(num), 0.0f);
    const float scale = static_cast<float>(num) / static_cast<float>(x.size());
    for (int i = 0; i < num; ++i) {
        out[static_cast<size_t>(i)] = time_signal[static_cast<size_t>(i)].real() * scale;
    }
    return out;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D firfilter is supported.");
    }
    return to_host_array_1d(estimate_firfilter_with_state(b, x, nullptr, nullptr));
}

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D firfilter is supported.");
    }
    if (zi.size() != b.size() - 1) {
        throw std::invalid_argument("firfilter zi size must equal len(b)-1");
    }
    std::vector<float> zf;
    auto out = estimate_firfilter_with_state(b, x, &zi, &zf);
    return std::make_pair(to_host_array_1d(out), to_host_array_1d(zf));
}

cusignal::core::HostArray<std::complex<float>> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D hilbert is supported.");
    }
    const int nfft = (N > 0) ? N : static_cast<int>(x.size());
    std::vector<Complex> input(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    for (size_t i = 0; i < x.size() && static_cast<int>(i) < nfft; ++i) {
        input[i] = Complex(x[i], 0.0f);
    }
    auto spectrum = dft_complex(input, nfft, false);
    std::vector<float> h(static_cast<size_t>(nfft), 0.0f);
    if (nfft % 2 == 0) {
        h[0] = 1.0f;
        h[static_cast<size_t>(nfft / 2)] = 1.0f;
        for (int i = 1; i < nfft / 2; ++i) {
            h[static_cast<size_t>(i)] = 2.0f;
        }
    } else {
        h[0] = 1.0f;
        for (int i = 1; i <= nfft / 2; ++i) {
            h[static_cast<size_t>(i)] = 2.0f;
        }
    }
    for (int i = 0; i < nfft; ++i) {
        spectrum[static_cast<size_t>(i)] *= h[static_cast<size_t>(i)];
    }
    auto analytic = dft_complex(spectrum, nfft, true);
    return to_host_array_1d(analytic);
}

cusignal::core::HostArray<std::complex<float>> freq_shift(
    const cusignal::core::HostArray<float>& x,
    float freq,
    float fs) {
    std::vector<Complex> out(x.size(), Complex(0.0f, 0.0f));
    for (size_t i = 0; i < x.size(); ++i) {
        const float angle = -2.0f * kPi * freq * static_cast<float>(i) / fs;
        out[i] = x[i] * std::polar(1.0f, angle);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<std::complex<float>> freq_shift(
    const cusignal::core::HostArray<std::complex<float>>& x,
    float freq,
    float fs) {
    std::vector<Complex> out(x.size(), Complex(0.0f, 0.0f));
    for (size_t i = 0; i < x.size(); ++i) {
        const float angle = -2.0f * kPi * freq * static_cast<float>(i) / fs;
        out[i] = x[i] * std::polar(1.0f, angle);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> detrend(
    const cusignal::core::HostArray<float>& data,
    int axis,
    const std::string& type,
    int bp,
    bool overwrite_data) {
    (void)overwrite_data;
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D detrend is supported.");
    }
    if (bp != 0) {
        throw std::invalid_argument("Piecewise detrend is not supported.");
    }
    std::vector<float> out(data.size(), 0.0f);
    if (type == "constant" || type == "c") {
        float mean = 0.0f;
        for (size_t i = 0; i < data.size(); ++i) {
            mean += data[i];
        }
        mean /= static_cast<float>(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            out[i] = data[i] - mean;
        }
        return to_host_array_1d(out);
    }
    if (type != "linear" && type != "l") {
        throw std::invalid_argument("Trend type must be 'linear' or 'constant'.");
    }

    const double N = static_cast<double>(data.size());
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xx = 0.0;
    double sum_xy = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        const double x = static_cast<double>(i) / N;
        const double y = static_cast<double>(data[i]);
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    const double denom = N * sum_xx - sum_x * sum_x;
    const double m = (N * sum_xy - sum_x * sum_y) / denom;
    const double c = (sum_y * sum_xx - sum_x * sum_xy) / denom;
    for (size_t i = 0; i < data.size(); ++i) {
        const double x = static_cast<double>(i) / N;
        out[i] = static_cast<float>(static_cast<double>(data[i]) - (m * x + c));
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> wiener(
    const cusignal::core::HostArray<float>& im,
    int mysize,
    float noise) {
    if (mysize <= 0 || mysize % 2 == 0) {
        throw std::invalid_argument("wiener mysize must be a positive odd integer");
    }
    std::vector<float> local_mean(im.size(), 0.0f);
    std::vector<float> local_var(im.size(), 0.0f);
    const int half = mysize / 2;
    for (size_t i = 0; i < im.size(); ++i) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (int j = -half; j <= half; ++j) {
            const int idx = static_cast<int>(i) + j;
            if (idx >= 0 && idx < static_cast<int>(im.size())) {
                sum += im[static_cast<size_t>(idx)];
                sum_sq += im[static_cast<size_t>(idx)] * im[static_cast<size_t>(idx)];
            }
        }
        local_mean[i] = sum / static_cast<float>(mysize);
        local_var[i] = sum_sq / static_cast<float>(mysize) - local_mean[i] * local_mean[i];
    }
    float resolved_noise = noise;
    if (resolved_noise < 0.0f) {
        resolved_noise = std::accumulate(local_var.begin(), local_var.end(), 0.0f) /
                         static_cast<float>(local_var.size());
    }
    std::vector<float> out(im.size(), 0.0f);
    for (size_t i = 0; i < im.size(); ++i) {
        if (local_var[i] < resolved_noise || local_var[i] <= 1e-12f) {
            out[i] = local_mean[i];
        } else {
            out[i] = local_mean[i] + (1.0f - resolved_noise / local_var[i]) * (im[i] - local_mean[i]);
        }
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> resample(
    const cusignal::core::HostArray<float>& x,
    int num,
    int axis,
    const std::string& window,
    const std::string& domain) {
    (void)window;
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D resample is supported.");
    }
    if (num <= 0) {
        throw std::invalid_argument("resample requires num > 0");
    }
    return to_host_array_1d(resample_fft_host(x, num, domain));
}

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> resample(
    const cusignal::core::HostArray<float>& x,
    int num,
    const cusignal::core::HostArray<float>& t,
    int axis,
    const std::string& window,
    const std::string& domain) {
    auto y = resample(x, num, axis, window, domain);
    std::vector<float> new_t(static_cast<size_t>(num), 0.0f);
    if (t.size() > 0 && num > 0) {
        if (num == 1) {
            new_t[0] = t[0];
        } else {
            const float step = (t[t.size() - 1] - t[0]) / static_cast<float>(num - 1);
            for (int i = 0; i < num; ++i) {
                new_t[static_cast<size_t>(i)] = t[0] + step * static_cast<float>(i);
            }
        }
    }
    return std::make_pair(std::move(y), to_host_array_1d(new_t));
}

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal
