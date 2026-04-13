#include "cusignal/cpu/filtering_cpu.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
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

int normalize_signal_axis(const std::vector<size_t>& shape, int axis, const char* context) {
    if (shape.size() == 1) {
        if (axis == -1 || axis == 0) {
            return 0;
        }
    } else if (shape.size() == 2) {
        if (axis == -1) {
            return 1;
        }
        if (axis == 0 || axis == 1) {
            return axis;
        }
    }
    throw std::invalid_argument(std::string(context) + " currently supports only 1D/2D input with axis in {0, 1, -1}");
}

template <typename T>
cusignal::core::HostArray<T> extract_signal(
    const cusignal::core::HostArray<T>& x,
    int axis,
    size_t batch_index) {
    const auto& shape = x.shape();
    if (shape.size() == 1) {
        std::vector<T> values;
        x.to_host(values);
        return to_host_array_1d(values);
    }
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    std::vector<T> values(axis == 1 ? cols : rows);
    if (axis == 1) {
        for (size_t c = 0; c < cols; ++c) {
            values[c] = x[batch_index * cols + c];
        }
    } else {
        for (size_t r = 0; r < rows; ++r) {
            values[r] = x[r * cols + batch_index];
        }
    }
    return to_host_array_1d(values);
}

float kaiser_window_value(int index, int length, float beta, bool sym = false) {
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

float window_value(const std::string& window, int index, int length, bool sym = false) {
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
    if (window == "triang" || window == "triangle" || window == "bartlett" || window == "bart") {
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
        return kaiser_window_value(index, length, std::stof(window.substr(7)), sym);
    }
    throw std::invalid_argument("Unsupported resample window: " + window);
}

std::vector<float> build_frequency_window(const std::string& window, int length) {
    std::vector<float> weights(static_cast<size_t>(length), 1.0f);
    if (window.empty() || window == "boxcar") {
        return weights;
    }
    std::vector<float> periodic(static_cast<size_t>(length), 1.0f);
    for (int i = 0; i < length; ++i) {
        periodic[static_cast<size_t>(i)] = window_value(window, i, length, false);
    }
    const int shift = length / 2;
    for (int i = 0; i < length; ++i) {
        weights[static_cast<size_t>(i)] = periodic[static_cast<size_t>((i + shift) % length)];
    }
    return weights;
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
    const std::string& window,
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

    const auto weights = build_frequency_window(window, static_cast<int>(x.size()));
    for (size_t i = 0; i < spectrum.size(); ++i) {
        spectrum[i] *= weights[i];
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

std::vector<float> solve_linear_system(
    std::vector<std::vector<float>> matrix,
    std::vector<float> rhs) {
    const size_t n = rhs.size();
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        float pivot_abs = std::fabs(matrix[col][col]);
        for (size_t row = col + 1; row < n; ++row) {
            const float value_abs = std::fabs(matrix[row][col]);
            if (value_abs > pivot_abs) {
                pivot = row;
                pivot_abs = value_abs;
            }
        }
        if (pivot_abs < 1e-12f) {
            throw std::invalid_argument("lfilter_zi coefficient matrix is singular");
        }
        if (pivot != col) {
            std::swap(matrix[pivot], matrix[col]);
            std::swap(rhs[pivot], rhs[col]);
        }
        const float scale = matrix[col][col];
        for (size_t j = col; j < n; ++j) {
            matrix[col][j] /= scale;
        }
        rhs[col] /= scale;
        for (size_t row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const float factor = matrix[row][col];
            for (size_t j = col; j < n; ++j) {
                matrix[row][j] -= factor * matrix[col][j];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    return rhs;
}

std::vector<Complex> dft_axis_2d(
    const std::vector<Complex>& input,
    size_t rows,
    size_t cols,
    int axis,
    bool inverse) {
    std::vector<Complex> output(rows * cols, Complex(0.0f, 0.0f));
    if (axis == 1) {
        for (size_t r = 0; r < rows; ++r) {
            std::vector<Complex> line(cols);
            for (size_t c = 0; c < cols; ++c) {
                line[c] = input[r * cols + c];
            }
            auto transformed = dft_complex(line, static_cast<int>(cols), inverse);
            for (size_t c = 0; c < cols; ++c) {
                output[r * cols + c] = transformed[c];
            }
        }
        return output;
    }
    for (size_t c = 0; c < cols; ++c) {
        std::vector<Complex> line(rows);
        for (size_t r = 0; r < rows; ++r) {
            line[r] = input[r * cols + c];
        }
        auto transformed = dft_complex(line, static_cast<int>(rows), inverse);
        for (size_t r = 0; r < rows; ++r) {
            output[r * cols + c] = transformed[r];
        }
    }
    return output;
}

std::vector<float> upfirdn_1d_values(
    const cusignal::core::HostArray<float>& h,
    const cusignal::core::HostArray<float>& x,
    int up,
    int down,
    const std::string& mode,
    float cval) {
    if (h.size() == 0) {
        throw std::invalid_argument("upfirdn requires non-empty filter coefficients");
    }
    if (up <= 0 || down <= 0) {
        throw std::invalid_argument("upfirdn requires up > 0 and down > 0");
    }
    if (mode != "constant") {
        throw std::invalid_argument("upfirdn currently supports mode='constant'");
    }
    if (x.size() == 0) {
        return {};
    }
    const size_t full_len = (x.size() - 1) * static_cast<size_t>(up) + h.size();
    const size_t out_len = (full_len - 1) / static_cast<size_t>(down) + 1;
    std::vector<float> out(out_len, 0.0f);
    for (size_t out_idx = 0; out_idx < out_len; ++out_idx) {
        const long upsampled_index = static_cast<long>(out_idx * static_cast<size_t>(down));
        float acc = 0.0f;
        for (size_t tap = 0; tap < h.size(); ++tap) {
            const long source_upsampled = upsampled_index - static_cast<long>(tap);
            if (source_upsampled % up != 0) {
                continue;
            }
            const long source_index = source_upsampled / up;
            const float sample =
                (source_index >= 0 && source_index < static_cast<long>(x.size()))
                    ? x[static_cast<size_t>(source_index)]
                    : cval;
            acc += h[tap] * sample;
        }
        out[out_idx] = acc;
    }
    return out;
}

std::vector<float> design_resample_poly_filter(
    int up,
    int down,
    const std::string& window,
    int half_len_override = -1) {
    const int max_rate = std::max(up, down);
    const int half_len = half_len_override > 0 ? half_len_override : 10 * max_rate;
    const int numtaps = 2 * half_len + 1;
    const float cutoff = 1.0f / static_cast<float>(max_rate);
    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    for (int i = 0; i < numtaps; ++i) {
        const float n = static_cast<float>(i - half_len);
        const float x = cutoff * n;
        const float sinc = std::fabs(x) < 1e-8f ? 1.0f : std::sin(kPi * x) / (kPi * x);
        taps[static_cast<size_t>(i)] =
            static_cast<float>(up) * cutoff * sinc * window_value(window, i, numtaps, true);
    }
    return taps;
}

cusignal::core::HostArray<float> pack_axis_result(
    const std::vector<float>& values,
    const std::vector<size_t>& shape,
    int axis,
    size_t out_axis_len) {
    if (shape.size() == 1) {
        return to_host_array_1d(values);
    }
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    const size_t out_rows = (axis == 0) ? out_axis_len : rows;
    const size_t out_cols = (axis == 1) ? out_axis_len : cols;
    return to_host_array_2d(values, out_rows, out_cols);
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        std::vector<float> values(x.size(), 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            auto filtered = firfilter(b, signal, -1);
            std::vector<float> local;
            filtered.to_host(local);
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * cols));
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    values[r * cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, rows, cols);
    }
    if (b.size() == 0) {
        throw std::invalid_argument("firfilter requires non-empty coefficients");
    }
    return to_host_array_1d(estimate_firfilter_with_state(b, x, nullptr, nullptr));
}

cusignal::core::HostArray<float> firfilter2(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter2");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        std::vector<float> values(x.size(), 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            auto filtered = firfilter2(b, signal, -1);
            std::vector<float> local;
            filtered.to_host(local);
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * cols));
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    values[r * cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, rows, cols);
    }
    auto forward = firfilter(b, x, -1);
    std::vector<float> forward_values;
    forward.to_host(forward_values);
    std::reverse(forward_values.begin(), forward_values.end());
    auto backward = firfilter(b, to_host_array_1d(forward_values), -1);
    std::vector<float> backward_values;
    backward.to_host(backward_values);
    std::reverse(backward_values.begin(), backward_values.end());
    return to_host_array_1d(backward_values);
}

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        const size_t state_len = b.size() > 0 ? b.size() - 1 : 0;
        const auto& zi_shape = zi.shape();
        const bool zi_broadcast = zi_shape.size() == 1;
        const bool zi_batched = zi_shape.size() == 2 && zi_shape[0] == batch && zi_shape[1] == state_len;
        if (!zi_broadcast && !zi_batched) {
            throw std::invalid_argument("firfilter 2D zi must be shape [len(b)-1] or [batch, len(b)-1]");
        }
        std::vector<float> out_values(x.size(), 0.0f);
        std::vector<float> zf_values(batch * state_len, 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            cusignal::core::HostArray<float> local_zi(std::vector<size_t>{state_len});
            std::vector<float> local_zi_values(state_len, 0.0f);
            if (zi_broadcast) {
                zi.to_host(local_zi_values);
            } else {
                for (size_t s = 0; s < state_len; ++s) {
                    local_zi_values[s] = zi[batch_index * state_len + s];
                }
            }
            local_zi.from_host(local_zi_values);
            auto [filtered, zf] = firfilter(b, signal, local_zi, -1);
            std::vector<float> local_out;
            std::vector<float> local_zf;
            filtered.to_host(local_out);
            zf.to_host(local_zf);
            if (resolved_axis == 1) {
                std::copy(local_out.begin(), local_out.end(), out_values.begin() + static_cast<std::ptrdiff_t>(batch_index * cols));
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    out_values[r * cols + batch_index] = local_out[r];
                }
            }
            std::copy(local_zf.begin(), local_zf.end(), zf_values.begin() + static_cast<std::ptrdiff_t>(batch_index * state_len));
        }
        return std::make_pair(
            to_host_array_2d(out_values, rows, cols),
            to_host_array_2d(zf_values, batch, state_len));
    }
    if (b.size() == 0) {
        throw std::invalid_argument("firfilter requires non-empty coefficients");
    }
    if (zi.size() != b.size() - 1) {
        throw std::invalid_argument("firfilter zi size must equal len(b)-1");
    }
    std::vector<float> zf;
    auto out = estimate_firfilter_with_state(b, x, &zi, &zf);
    return std::make_pair(to_host_array_1d(out), to_host_array_1d(zf));
}

cusignal::core::HostArray<float> lfilter_zi(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& a) {
    if (a.size() == 0 || b.size() == 0) {
        throw std::invalid_argument("lfilter_zi requires non-empty a and b");
    }
    if (std::fabs(a[0]) < 1e-12f) {
        throw std::invalid_argument("lfilter_zi requires a[0] != 0");
    }
    const size_t n = std::max(a.size(), b.size()) - 1;
    if (n == 0) {
        return to_host_array_1d(std::vector<float>{});
    }
    std::vector<float> a_norm(n + 1, 0.0f);
    std::vector<float> b_norm(n + 1, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        a_norm[i] = a[i] / a[0];
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b_norm[i] = b[i] / a[0];
    }

    std::vector<std::vector<float>> matrix(n, std::vector<float>(n, 0.0f));
    for (size_t r = 0; r < n; ++r) {
        matrix[r][r] = 1.0f;
        matrix[r][0] += a_norm[r + 1];
        if (r + 1 < n) {
            matrix[r][r + 1] = -1.0f;
        }
    }
    std::vector<float> rhs(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        rhs[i] = b_norm[i + 1] - a_norm[i + 1] * b_norm[0];
    }
    return to_host_array_1d(solve_linear_system(matrix, rhs));
}

cusignal::core::HostArray<std::complex<float>> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "hilbert");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        const size_t out_len = (N > 0) ? static_cast<size_t>(N) : ((resolved_axis == 1) ? cols : rows);
        const size_t out_rows = (resolved_axis == 0) ? out_len : rows;
        const size_t out_cols = (resolved_axis == 1) ? out_len : cols;
        std::vector<Complex> values(out_rows * out_cols, Complex(0.0f, 0.0f));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            auto analytic = hilbert(signal, N, -1);
            std::vector<Complex> local;
            analytic.to_host(local);
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * out_cols));
            } else {
                for (size_t r = 0; r < out_rows; ++r) {
                    values[r * out_cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, out_rows, out_cols);
    }
    if (x.size() == 0 && N == -1) {
        return to_host_array_1d(std::vector<Complex>{});
    }
    if (N < -1) {
        throw std::invalid_argument("hilbert requires N >= -1");
    }
    const int nfft = (N > 0) ? N : static_cast<int>(x.size());
    if (nfft <= 0) {
        throw std::invalid_argument("hilbert requires N > 0");
    }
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

cusignal::core::HostArray<std::complex<float>> hilbert2(
    const cusignal::core::HostArray<float>& x,
    int N0,
    int N1) {
    const auto& shape = x.shape();
    if (shape.size() != 2) {
        throw std::invalid_argument("hilbert2 requires 2D input");
    }
    if (N0 < -1 || N1 < -1) {
        throw std::invalid_argument("hilbert2 requires N0/N1 >= -1");
    }
    const size_t in_rows = shape[0];
    const size_t in_cols = shape[1];
    const size_t rows = (N0 > 0) ? static_cast<size_t>(N0) : in_rows;
    const size_t cols = (N1 > 0) ? static_cast<size_t>(N1) : in_cols;
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("hilbert2 requires positive transform lengths");
    }

    std::vector<Complex> values(rows * cols, Complex(0.0f, 0.0f));
    const size_t copy_rows = std::min(rows, in_rows);
    const size_t copy_cols = std::min(cols, in_cols);
    for (size_t r = 0; r < copy_rows; ++r) {
        for (size_t c = 0; c < copy_cols; ++c) {
            values[r * cols + c] = Complex(x[r * in_cols + c], 0.0f);
        }
    }

    auto spectrum = dft_axis_2d(values, rows, cols, 1, false);
    spectrum = dft_axis_2d(spectrum, rows, cols, 0, false);

    std::vector<float> h_rows(rows, 0.0f);
    std::vector<float> h_cols(cols, 0.0f);
    auto fill_h = [](std::vector<float>& h) {
        const size_t n = h.size();
        if (n % 2 == 0) {
            h[0] = 1.0f;
            h[n / 2] = 1.0f;
            for (size_t i = 1; i < n / 2; ++i) {
                h[i] = 2.0f;
            }
        } else {
            h[0] = 1.0f;
            for (size_t i = 1; i <= n / 2; ++i) {
                h[i] = 2.0f;
            }
        }
    };
    fill_h(h_rows);
    fill_h(h_cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            spectrum[r * cols + c] *= h_rows[r] * h_cols[c];
        }
    }

    auto analytic = dft_axis_2d(spectrum, rows, cols, 0, true);
    analytic = dft_axis_2d(analytic, rows, cols, 1, true);
    return to_host_array_2d(analytic, rows, cols);
}

cusignal::core::HostArray<std::complex<float>> freq_shift(
    const cusignal::core::HostArray<float>& x,
    float freq,
    float fs) {
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("freq_shift requires fs > 0");
    }
    if (x.shape().size() == 2) {
        const auto& shape = x.shape();
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        std::vector<Complex> out(x.size(), Complex(0.0f, 0.0f));
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                const float angle = -2.0f * kPi * freq * static_cast<float>(c) / fs;
                out[r * cols + c] = x[r * cols + c] * std::polar(1.0f, angle);
            }
        }
        return to_host_array_2d(out, rows, cols);
    }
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
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("freq_shift requires fs > 0");
    }
    if (x.shape().size() == 2) {
        const auto& shape = x.shape();
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        std::vector<Complex> out(x.size(), Complex(0.0f, 0.0f));
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                const float angle = -2.0f * kPi * freq * static_cast<float>(c) / fs;
                out[r * cols + c] = x[r * cols + c] * std::polar(1.0f, angle);
            }
        }
        return to_host_array_2d(out, rows, cols);
    }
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
    const auto& shape = data.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "detrend");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        std::vector<float> values(data.size(), 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(data, resolved_axis, batch_index);
            auto detrended = detrend(signal, -1, type, bp, false);
            std::vector<float> local;
            detrended.to_host(local);
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * cols));
            } else {
                for (size_t r = 0; r < rows; ++r) {
                    values[r * cols + batch_index] = local[r];
                }
            }
        }
        if (overwrite_data) {
            const_cast<cusignal::core::HostArray<float>&>(data).from_host(values);
        }
        return to_host_array_2d(values, rows, cols);
    }
    if (bp != 0) {
        throw std::invalid_argument("Piecewise detrend is not supported.");
    }
    if (data.size() == 0) {
        return to_host_array_1d(std::vector<float>{});
    }
    if (data.size() == 1) {
        std::vector<float> single(1, 0.0f);
        if (overwrite_data) {
            const_cast<cusignal::core::HostArray<float>&>(data).from_host(single);
        }
        return to_host_array_1d(single);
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
        if (overwrite_data) {
            const_cast<cusignal::core::HostArray<float>&>(data).from_host(out);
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
    if (overwrite_data) {
        const_cast<cusignal::core::HostArray<float>&>(data).from_host(out);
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
    if (im.size() == 0) {
        return to_host_array_1d(std::vector<float>{});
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
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        const size_t out_rows = (resolved_axis == 0) ? static_cast<size_t>(num) : rows;
        const size_t out_cols = (resolved_axis == 1) ? static_cast<size_t>(num) : cols;
        std::vector<float> values(out_rows * out_cols, 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            auto resampled = resample(signal, num, -1, window, domain);
            std::vector<float> local;
            resampled.to_host(local);
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * out_cols));
            } else {
                for (size_t r = 0; r < out_rows; ++r) {
                    values[r * out_cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, out_rows, out_cols);
    }
    if (num <= 0) {
        throw std::invalid_argument("resample requires num > 0");
    }
    return to_host_array_1d(resample_fft_host(x, num, window, domain));
}

std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> resample(
    const cusignal::core::HostArray<float>& x,
    int num,
    const cusignal::core::HostArray<float>& t,
    int axis,
    const std::string& window,
    const std::string& domain) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample");
    if (shape.size() == 2) {
        const size_t signal_len = (resolved_axis == 1) ? shape[1] : shape[0];
        if (t.size() != 0 && t.size() != signal_len) {
            throw std::invalid_argument("resample 2D t must be empty or match the length of the resampled axis");
        }
        auto y = resample(x, num, axis, window, domain);
        std::vector<float> new_t(static_cast<size_t>(num), 0.0f);
        if (t.size() > 0 && num > 0) {
            if (num == 1) {
                new_t[0] = t[0];
            } else if (t.size() >= 2) {
                const float step = (t[1] - t[0]) * static_cast<float>(signal_len) / static_cast<float>(num);
                for (int i = 0; i < num; ++i) {
                    new_t[static_cast<size_t>(i)] = t[0] + step * static_cast<float>(i);
                }
            } else {
                std::fill(new_t.begin(), new_t.end(), t[0]);
            }
        }
        return std::make_pair(std::move(y), to_host_array_1d(new_t));
    }
    if (t.size() != 0 && t.size() != x.size()) {
        throw std::invalid_argument("resample t must be empty or match x in length");
    }
    auto y = resample(x, num, axis, window, domain);
    std::vector<float> new_t(static_cast<size_t>(num), 0.0f);
    if (t.size() > 0 && num > 0) {
        if (num == 1) {
            new_t[0] = t[0];
        } else if (t.size() >= 2) {
            const float step = (t[1] - t[0]) * static_cast<float>(x.size()) / static_cast<float>(num);
            for (int i = 0; i < num; ++i) {
                new_t[static_cast<size_t>(i)] = t[0] + step * static_cast<float>(i);
            }
        } else {
            for (int i = 0; i < num; ++i) {
                new_t[static_cast<size_t>(i)] = t[0];
            }
        }
    }
    return std::make_pair(std::move(y), to_host_array_1d(new_t));
}

cusignal::core::HostArray<float> upfirdn(
    const cusignal::core::HostArray<float>& h,
    const cusignal::core::HostArray<float>& x,
    int up,
    int down,
    int axis,
    const std::string& mode,
    float cval) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "upfirdn");
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        size_t out_axis_len = 0;
        std::vector<std::vector<float>> locals(batch);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            locals[batch_index] = upfirdn_1d_values(h, signal, up, down, mode, cval);
            out_axis_len = std::max(out_axis_len, locals[batch_index].size());
        }
        const size_t out_rows = (resolved_axis == 0) ? out_axis_len : rows;
        const size_t out_cols = (resolved_axis == 1) ? out_axis_len : cols;
        std::vector<float> values(out_rows * out_cols, 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto& local = locals[batch_index];
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * out_cols));
            } else {
                for (size_t r = 0; r < local.size(); ++r) {
                    values[r * out_cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, out_rows, out_cols);
    }
    return to_host_array_1d(upfirdn_1d_values(h, x, up, down, mode, cval));
}

cusignal::core::HostArray<float> resample_poly(
    const cusignal::core::HostArray<float>& x,
    int up,
    int down,
    int axis,
    const std::string& window,
    const std::string& padtype,
    float cval) {
    if (up <= 0 || down <= 0) {
        throw std::invalid_argument("resample_poly requires up > 0 and down > 0");
    }
    if (padtype != "constant") {
        throw std::invalid_argument("resample_poly currently supports padtype='constant'");
    }
    const int factor = std::gcd(up, down);
    const int up_reduced = up / factor;
    const int down_reduced = down / factor;
    const auto taps = to_host_array_1d(
        design_resample_poly_filter(up_reduced, down_reduced, window));
    const int half_len = (static_cast<int>(taps.size()) - 1) / 2;

    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample_poly");
    auto resample_one = [&](const cusignal::core::HostArray<float>& signal) {
        const size_t out_len =
            (signal.size() * static_cast<size_t>(up_reduced) + static_cast<size_t>(down_reduced) - 1) /
            static_cast<size_t>(down_reduced);
        auto full = upfirdn_1d_values(taps, signal, up_reduced, down_reduced, "constant", cval);
        const size_t start = static_cast<size_t>((half_len + down_reduced - 1) / down_reduced);
        std::vector<float> out(out_len, 0.0f);
        for (size_t i = 0; i < out_len; ++i) {
            if (start + i < full.size()) {
                out[i] = full[start + i];
            }
        }
        return out;
    };

    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        const size_t batch = (resolved_axis == 1) ? rows : cols;
        size_t out_axis_len = 0;
        std::vector<std::vector<float>> locals(batch);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            locals[batch_index] = resample_one(extract_signal(x, resolved_axis, batch_index));
            out_axis_len = std::max(out_axis_len, locals[batch_index].size());
        }
        const size_t out_rows = (resolved_axis == 0) ? out_axis_len : rows;
        const size_t out_cols = (resolved_axis == 1) ? out_axis_len : cols;
        std::vector<float> values(out_rows * out_cols, 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto& local = locals[batch_index];
            if (resolved_axis == 1) {
                std::copy(local.begin(), local.end(), values.begin() + static_cast<std::ptrdiff_t>(batch_index * out_cols));
            } else {
                for (size_t r = 0; r < local.size(); ++r) {
                    values[r * out_cols + batch_index] = local[r];
                }
            }
        }
        return to_host_array_2d(values, out_rows, out_cols);
    }
    return to_host_array_1d(resample_one(x));
}

cusignal::core::HostArray<float> decimate(
    const cusignal::core::HostArray<float>& x,
    int q,
    int n,
    const std::string& ftype,
    int axis,
    bool zero_phase) {
    if (q <= 0) {
        throw std::invalid_argument("decimate requires q > 0");
    }
    if (ftype != "fir" && ftype != "iir") {
        throw std::invalid_argument("decimate currently supports ftype='fir' or ftype='iir'");
    }
    if (zero_phase) {
        return resample_poly(x, 1, q, axis, "hamming", "constant", 0.0f);
    }

    const int taps_each_side = n > 0 ? std::max(1, n / 2) : 10 * q;
    const auto taps = to_host_array_1d(design_resample_poly_filter(1, q, "hamming", taps_each_side));
    auto filtered = firfilter(taps, x, axis);
    return upfirdn(to_host_array_1d(std::vector<float>{1.0f}), filtered, 1, q, axis, "constant", 0.0f);
}

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal
