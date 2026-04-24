#include "cusignal/cpu/spectral_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
using Complex = cusignal::core::Complex64;

enum class DetrendMode {
    None,
    Constant,
    Linear,
};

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

template <typename T>
cusignal::core::HostArray<T> to_host_array_3d(
    const std::vector<T>& values,
    size_t dim0,
    size_t dim1,
    size_t dim2) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{dim0, dim1, dim2});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_nd(
    const std::vector<T>& values,
    const std::vector<size_t>& shape) {
    cusignal::core::HostArray<T> out(shape);
    out.from_host(values);
    return out;
}

std::vector<size_t> compute_strides(const std::vector<size_t>& shape) {
    std::vector<size_t> strides(shape.size(), 1);
    size_t stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

std::vector<size_t> shape_without_axis(const std::vector<size_t>& shape, int axis) {
    std::vector<size_t> out;
    out.reserve(shape.size() > 0 ? shape.size() - 1 : 0);
    for (size_t i = 0; i < shape.size(); ++i) {
        if (static_cast<int>(i) != axis) {
            out.push_back(shape[i]);
        }
    }
    return out;
}

size_t product(const std::vector<size_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<size_t> unravel_index(size_t flat_index, const std::vector<size_t>& shape) {
    std::vector<size_t> coords(shape.size(), 0);
    for (size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 0) {
            coords[i] = 0;
            continue;
        }
        coords[i] = flat_index % shape[i];
        flat_index /= shape[i];
    }
    return coords;
}

std::vector<size_t> append_dims(
    const std::vector<size_t>& prefix,
    std::initializer_list<size_t> suffix) {
    auto out = prefix;
    out.insert(out.end(), suffix.begin(), suffix.end());
    return out;
}

std::vector<size_t> shape_without_axes(
    const std::vector<size_t>& shape,
    int axis0,
    int axis1) {
    std::vector<size_t> out;
    out.reserve(shape.size() > 1 ? shape.size() - 2 : 0);
    for (size_t i = 0; i < shape.size(); ++i) {
        const int dim = static_cast<int>(i);
        if (dim != axis0 && dim != axis1) {
            out.push_back(shape[i]);
        }
    }
    return out;
}

int normalize_signal_axis(const std::vector<size_t>& shape, int axis, const char* context) {
    if (shape.empty()) {
        throw std::invalid_argument(std::string(context) + " requires input rank >= 1");
    }
    const int rank = static_cast<int>(shape.size());
    const int normalized = (axis < 0) ? (axis + rank) : axis;
    if (normalized < 0 || normalized >= rank) {
        throw std::invalid_argument(std::string(context) + " axis out of range");
    }
    return normalized;
}

int normalize_rank_axis(int rank, int axis, const char* context) {
    const int normalized = (axis < 0) ? (axis + rank) : axis;
    if (normalized < 0 || normalized >= rank) {
        throw std::invalid_argument(std::string(context) + " axis out of range");
    }
    return normalized;
}

cusignal::core::HostArray<float> extract_real_signal(
    const cusignal::core::HostArray<float>& x,
    int axis,
    size_t batch_index) {
    const auto& shape = x.shape();
    const size_t axis_len = shape[static_cast<size_t>(axis)];
    const auto batch_shape = shape_without_axis(shape, axis);
    const auto batch_coords = unravel_index(batch_index, batch_shape);
    const auto strides = compute_strides(shape);
    std::vector<float> values(axis_len, 0.0f);
    for (size_t i = 0; i < axis_len; ++i) {
        size_t linear_index = 0;
        size_t batch_dim = 0;
        for (size_t dim = 0; dim < shape.size(); ++dim) {
            const size_t coord =
                (static_cast<int>(dim) == axis) ? i : batch_coords[batch_dim++];
            linear_index += coord * strides[dim];
        }
        values[i] = x[linear_index];
    }
    return to_host_array_1d(values);
}

cusignal::core::HostArray<Complex> extract_complex_signal_2d(
    const cusignal::core::HostArray<Complex>& x,
    size_t batch_index) {
    const auto& shape = x.shape();
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    std::vector<Complex> values(rows * cols, Complex(0.0f, 0.0f));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            values[r * cols + c] = x[batch_index * rows * cols + r * cols + c];
        }
    }
    return to_host_array_2d(values, rows, cols);
}

cusignal::core::HostArray<Complex> extract_complex_signal_nd(
    const cusignal::core::HostArray<Complex>& x,
    int freq_axis,
    int time_axis,
    size_t batch_index) {
    const auto& shape = x.shape();
    const size_t num_freqs = shape[static_cast<size_t>(freq_axis)];
    const size_t num_times = shape[static_cast<size_t>(time_axis)];
    const auto batch_shape = shape_without_axes(shape, freq_axis, time_axis);
    const auto batch_coords = unravel_index(batch_index, batch_shape);
    const auto strides = compute_strides(shape);

    std::vector<Complex> values(
        num_freqs * num_times,
        Complex(0.0f, 0.0f));
    for (size_t f = 0; f < num_freqs; ++f) {
        for (size_t t = 0; t < num_times; ++t) {
            size_t linear_index = 0;
            size_t batch_dim = 0;
            for (size_t dim = 0; dim < shape.size(); ++dim) {
                size_t coord = 0;
                if (static_cast<int>(dim) == freq_axis) {
                    coord = f;
                } else if (static_cast<int>(dim) == time_axis) {
                    coord = t;
                } else {
                    coord = batch_coords[batch_dim++];
                }
                linear_index += coord * strides[dim];
            }
            values[f * num_times + t] = x[linear_index];
        }
    }
    return to_host_array_2d(values, num_freqs, num_times);
}

cusignal::core::HostArray<Complex> transpose_complex_2d(
    const cusignal::core::HostArray<Complex>& x) {
    const auto& shape = x.shape();
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    std::vector<Complex> out(rows * cols, Complex(0.0f, 0.0f));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    return to_host_array_2d(out, cols, rows);
}

template <typename T>
void assign_last_axis_slice(
    std::vector<T>& out,
    const std::vector<size_t>& batch_shape,
    size_t tail_len,
    size_t batch_index,
    const std::vector<T>& values) {
    if (values.size() != tail_len) {
        throw std::invalid_argument("assign_last_axis_slice values size mismatch");
    }
    const size_t offset = batch_index * tail_len;
    std::copy(values.begin(), values.end(), out.begin() + static_cast<std::ptrdiff_t>(offset));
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
    if (window.rfind("tukey:", 0) == 0) {
        const float alpha = std::stof(window.substr(6));
        if (alpha < 0.0f || alpha > 1.0f) {
            throw std::invalid_argument("Unsupported window: " + window);
        }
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
    if (window.rfind("kaiser:", 0) == 0) {
        const float beta = std::stof(window.substr(7));
        const float N_form = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
        const float alpha = N_form / 2.0f;
        const float n = static_cast<float>(index) - alpha;
        const float arg = beta * std::sqrt(std::max(1.0f - (n / alpha) * (n / alpha), 0.0f));
        return static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(arg))) /
               static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(beta)));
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

std::vector<float> unwrap_phase_rows(
    const std::vector<float>& phase,
    size_t rows,
    size_t cols) {
    std::vector<float> out = phase;
    for (size_t r = 0; r < rows; ++r) {
        size_t base = r * cols;
        for (size_t c = 1; c < cols; ++c) {
            const float prev = out[base + c - 1];
            const float raw = phase[base + c];
            const float delta = raw - phase[base + c - 1];
            float wrapped = std::fmod(delta + kPi, 2.0f * kPi);
            if (wrapped < 0.0f) {
                wrapped += 2.0f * kPi;
            }
            wrapped -= kPi;
            if (wrapped == -kPi && delta > 0.0f) {
                wrapped = kPi;
            }
            const float correction = (std::fabs(delta) < kPi) ? 0.0f : (wrapped - delta);
            out[base + c] = prev + delta + correction;
        }
    }
    return out;
}

cusignal::cpu::spectral::SpectrogramData spectrogram_mode_from_stft(
    const cusignal::core::HostArray<Complex>& zxx,
    const std::string& mode) {
    const auto shape = zxx.shape();
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    std::vector<Complex> zxx_host;
    zxx.to_host(zxx_host);
    std::vector<float> out(zxx_host.size(), 0.0f);
    for (size_t i = 0; i < zxx_host.size(); ++i) {
        if (mode == "magnitude") {
            out[i] = cusignal::core::abs(zxx_host[i]);
        } else {
            out[i] = std::atan2(zxx_host[i].imag(), zxx_host[i].real());
        }
    }
    if (mode == "phase") {
        out = unwrap_phase_rows(out, rows, cols);
    }
    return cusignal::cpu::spectral::SpectrogramData{
        to_host_array_2d(out, rows, cols)};
}

int compute_num_segments(int Nx, int nperseg, int step) {
    return (Nx <= nperseg) ? 1 : (1 + (Nx - nperseg) / step);
}

float median_bias(int n) {
    if (n <= 1) {
        return 1.0f;
    }
    float bias = 1.0f;
    for (int k = 1; k <= (n - 1) / 2; ++k) {
        const float even = static_cast<float>(2 * k);
        bias += 1.0f / (even + 1.0f) - 1.0f / even;
    }
    return bias;
}

float vector_median(std::vector<float>& values) {
    if (values.empty()) {
        return 0.0f;
    }
    const size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    const float upper = values[mid];
    if (values.size() % 2 == 1) {
        return upper;
    }
    std::nth_element(values.begin(), values.begin() + mid - 1, values.begin() + mid);
    return 0.5f * (values[mid - 1] + upper);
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
    } else if (boundary == "constant") {
        const int pad = nperseg / 2;
        std::vector<float> extended(static_cast<size_t>(signal.size() + 2 * pad), 0.0f);
        const float left = signal.empty() ? 0.0f : signal.front();
        const float right = signal.empty() ? 0.0f : signal.back();
        std::fill(extended.begin(), extended.begin() + pad, left);
        std::copy(signal.begin(), signal.end(), extended.begin() + pad);
        std::fill(extended.end() - pad, extended.end(), right);
        signal = std::move(extended);
    } else if (!boundary.empty() && boundary != "none") {
        throw std::invalid_argument("stft boundary must be 'zeros', 'constant', or 'none'");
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

DetrendMode parse_detrend_mode(const std::string& detrend, const char* context) {
    if (detrend == "none" || detrend == "false" || detrend == "False") {
        return DetrendMode::None;
    }
    if (detrend == "constant" || detrend == "c") {
        return DetrendMode::Constant;
    }
    if (detrend == "linear" || detrend == "l") {
        return DetrendMode::Linear;
    }
    throw std::invalid_argument(std::string(context) + " unsupported detrend mode");
}

void apply_detrend_segment(std::vector<float>& values, int valid_count, DetrendMode mode) {
    if (mode == DetrendMode::None || valid_count <= 0) {
        return;
    }
    if (mode == DetrendMode::Constant) {
        float mean = 0.0f;
        for (int i = 0; i < valid_count; ++i) {
            mean += values[static_cast<size_t>(i)];
        }
        mean /= static_cast<float>(valid_count);
        for (int i = 0; i < valid_count; ++i) {
            values[static_cast<size_t>(i)] -= mean;
        }
        return;
    }

    if (valid_count == 1) {
        values[0] = 0.0f;
        return;
    }

    const double N = static_cast<double>(valid_count);
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xx = 0.0;
    double sum_xy = 0.0;
    for (int i = 0; i < valid_count; ++i) {
        const double x = static_cast<double>(i) / N;
        const double y = static_cast<double>(values[static_cast<size_t>(i)]);
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_xy += x * y;
    }
    const double denom = N * sum_xx - sum_x * sum_x;
    if (std::fabs(denom) <= 1e-12) {
        apply_detrend_segment(values, valid_count, DetrendMode::Constant);
        return;
    }
    const double m = (N * sum_xy - sum_x * sum_y) / denom;
    const double c = (sum_y * sum_xx - sum_x * sum_xy) / denom;
    for (int i = 0; i < valid_count; ++i) {
        const double x = static_cast<double>(i) / N;
        values[static_cast<size_t>(i)] =
            static_cast<float>(static_cast<double>(values[static_cast<size_t>(i)]) - (m * x + c));
    }
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace spectral {

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::cpu::spectral::SpectrogramData>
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
    const auto& input_shape = x.shape();
    const int resolved_axis = normalize_signal_axis(input_shape, axis, "spectrogram");
    if (input_shape.size() > 1) {
        const auto batch_shape = shape_without_axis(input_shape, resolved_axis);
        const size_t batch = product(batch_shape);
        cusignal::core::HostArray<float> freqs(std::vector<size_t>{0});
        cusignal::core::HostArray<float> times(std::vector<size_t>{0});
        std::vector<float> real_values;
        std::vector<Complex> complex_values;
        size_t num_freqs = 0;
        size_t num_times = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_real_signal(x, resolved_axis, batch_index);
            auto [local_freqs, local_times, local_sxx] = spectrogram(
                signal,
                fs,
                window,
                nperseg,
                noverlap,
                nfft,
                detrend,
                return_onesided,
                scaling,
                -1,
                mode);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                times = std::move(local_times);
                num_freqs = freqs.size();
                num_times = times.size();
                if (mode == "complex") {
                    complex_values.resize(batch * num_freqs * num_times, Complex(0.0f, 0.0f));
                } else {
                    real_values.resize(batch * num_freqs * num_times, 0.0f);
                }
            } else if (freqs.size() != local_freqs.size() || times.size() != local_times.size()) {
                throw std::runtime_error("spectrogram 2D batching produced inconsistent output grids");
            }
            if (mode == "complex") {
                const auto& local_complex = std::get<cusignal::core::HostArray<Complex>>(local_sxx);
                std::vector<Complex> host_complex;
                local_complex.to_host(host_complex);
                std::copy(
                    host_complex.begin(),
                    host_complex.end(),
                    complex_values.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
            } else {
                const auto& local_real = std::get<cusignal::core::HostArray<float>>(local_sxx);
                std::vector<float> host_real;
                local_real.to_host(host_real);
                std::copy(
                    host_real.begin(),
                    host_real.end(),
                    real_values.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
            }
        }
        if (mode == "complex") {
            return std::make_tuple(
                std::move(freqs),
                std::move(times),
                cusignal::cpu::spectral::SpectrogramData{
                    to_host_array_nd(complex_values, append_dims(batch_shape, {num_freqs, num_times}))});
        }
        return std::make_tuple(
            std::move(freqs),
            std::move(times),
            cusignal::cpu::spectral::SpectrogramData{
                to_host_array_nd(real_values, append_dims(batch_shape, {num_freqs, num_times}))});
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("spectrogram requires fs > 0");
    }
    const auto detrend_mode = parse_detrend_mode(detrend, "spectrogram");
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
    if (mode != "psd" && mode != "magnitude" && mode != "angle" && mode != "phase" && mode != "complex") {
        throw std::invalid_argument("spectrogram mode must be one of 'psd', 'complex', 'magnitude', 'angle', or 'phase'");
    }

    if (mode != "psd") {
        auto [freqs, times, zxx] = stft(
            x,
            fs,
            window,
            resolved_nperseg,
            resolved_noverlap,
            resolved_nfft,
            detrend,
            return_onesided,
            "none",
            false,
            -1);
        if (mode == "complex") {
            return std::make_tuple(
                std::move(freqs),
                std::move(times),
                cusignal::cpu::spectral::SpectrogramData{std::move(zxx)});
        }
        auto transformed = spectrogram_mode_from_stft(zxx, mode);
        return std::make_tuple(std::move(freqs), std::move(times), std::move(transformed));
    }

    const int step = resolved_nperseg - resolved_noverlap;
    const int num_segments = compute_num_segments(Nx, resolved_nperseg, step);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = build_window(window, resolved_nperseg);
    const float win_energy = compute_window_energy(win);
    const float win_sum_sq = compute_window_sum_squared(win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("spectrogram invalid window statistics");
    }
    const float scale = (scaling == "density")
                            ? (1.0f / (fs * win_energy))
                            : (1.0f / win_sum_sq);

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
        std::vector<float> segment_values(static_cast<size_t>(resolved_nperseg), 0.0f);
        int count = 0;
        for (int i = 0; i < resolved_nperseg; ++i) {
            if (start + i < Nx) {
                segment_values[static_cast<size_t>(i)] = x[static_cast<size_t>(start + i)];
                ++count;
            }
        }
        apply_detrend_segment(segment_values, count, detrend_mode);
        for (int i = 0; i < resolved_nperseg; ++i) {
            segment[static_cast<size_t>(i)] =
                Complex(segment_values[static_cast<size_t>(i)] * win[static_cast<size_t>(i)], 0.0f);
        }
        const auto fft = dft_complex(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            float power = cusignal::core::norm(fft[static_cast<size_t>(f)]) * scale;
            if (return_onesided && f > 0 && !(resolved_nfft % 2 == 0 && f == num_freqs - 1)) {
                power *= 2.0f;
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
        cusignal::cpu::spectral::SpectrogramData{std::move(sxx_array)});
}

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<Complex>>
stft(
    const cusignal::core::HostArray<float>& x,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    const std::string& detrend,
    bool return_onesided,
    const std::string& boundary,
    bool padded,
    int axis) {
    const auto& input_shape = x.shape();
    const int resolved_axis = normalize_signal_axis(input_shape, axis, "stft");
    if (input_shape.size() > 1) {
        const auto batch_shape = shape_without_axis(input_shape, resolved_axis);
        const size_t batch = product(batch_shape);
        cusignal::core::HostArray<float> freqs(std::vector<size_t>{0});
        cusignal::core::HostArray<float> times(std::vector<size_t>{0});
        std::vector<Complex> batched_zxx;
        size_t num_freqs = 0;
        size_t num_times = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_real_signal(x, resolved_axis, batch_index);
            auto [local_freqs, local_times, local_zxx] = stft(
                signal,
                fs,
                window,
                nperseg,
                noverlap,
                nfft,
                detrend,
                return_onesided,
                boundary,
                padded,
                -1);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                times = std::move(local_times);
                num_freqs = freqs.size();
                num_times = times.size();
                batched_zxx.resize(batch * num_freqs * num_times, Complex(0.0f, 0.0f));
            }
            std::vector<Complex> local_values;
            local_zxx.to_host(local_values);
            std::copy(
                local_values.begin(),
                local_values.end(),
                batched_zxx.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
        }
        return std::make_tuple(
            std::move(freqs),
            std::move(times),
            to_host_array_nd(batched_zxx, append_dims(batch_shape, {num_freqs, num_times})));
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("stft requires fs > 0");
    }
    const auto detrend_mode = parse_detrend_mode(detrend, "stft");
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
        std::vector<float> segment_values(static_cast<size_t>(resolved_nperseg), 0.0f);
        for (int i = 0; i < resolved_nperseg; ++i) {
            if (start + i < signal_len) {
                segment_values[static_cast<size_t>(i)] = signal[static_cast<size_t>(start + i)];
            }
        }
        apply_detrend_segment(segment_values, resolved_nperseg, detrend_mode);
        for (int i = 0; i < resolved_nperseg; ++i) {
            segment[static_cast<size_t>(i)] =
                Complex(segment_values[static_cast<size_t>(i)] * win[static_cast<size_t>(i)], 0.0f);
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
    cusignal::core::HostArray<Complex>>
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
    const auto& shape_x = x.shape();
    const auto& shape_y = y.shape();
    if (shape_x.size() != shape_y.size()) {
        throw std::invalid_argument("csd requires x and y to have the same number of dimensions");
    }
    const int resolved_axis = normalize_signal_axis(shape_x, axis, "csd");
    const int resolved_axis_y = normalize_signal_axis(shape_y, axis, "csd");
    if (resolved_axis != resolved_axis_y) {
        throw std::invalid_argument("csd requires x and y to share a compatible axis");
    }
    if (shape_without_axis(shape_x, resolved_axis) != shape_without_axis(shape_y, resolved_axis_y)) {
        throw std::invalid_argument("csd requires x and y to have matching non-axis shapes");
    }
    if (shape_x.size() > 1) {
        const auto batch_shape = shape_without_axis(shape_x, resolved_axis);
        const size_t batch = product(batch_shape);
        cusignal::core::HostArray<float> freqs(std::vector<size_t>{0});
        std::vector<Complex> batched_pxy;
        size_t num_freqs = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal_x = extract_real_signal(x, resolved_axis, batch_index);
            auto signal_y = extract_real_signal(y, resolved_axis, batch_index);
            auto [local_freqs, local_pxy] = csd(
                signal_x,
                signal_y,
                fs,
                window,
                nperseg,
                noverlap,
                nfft,
                detrend,
                return_onesided,
                scaling,
                -1,
                average);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                num_freqs = freqs.size();
                batched_pxy.resize(batch * num_freqs, Complex(0.0f, 0.0f));
            }
            std::vector<Complex> local_values;
            local_pxy.to_host(local_values);
            std::copy(
                local_values.begin(),
                local_values.end(),
                batched_pxy.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs));
        }
        return std::make_tuple(
            std::move(freqs),
            to_host_array_nd(batched_pxy, append_dims(batch_shape, {num_freqs})));
    }
    if (average != "mean" && average != "median") {
        throw std::invalid_argument("Only average='mean' and average='median' are supported.");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("csd requires fs > 0");
    }
    (void)parse_detrend_mode(detrend, "csd");
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    const auto win = build_window(window, resolved_nperseg);
    const float win_energy = compute_window_energy(win);
    const float win_sum_sq = compute_window_sum_squared(win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("csd invalid window statistics");
    }
    auto x_padded = x;
    auto y_padded = y;
    const size_t target_len = std::max(x.size(), y.size());
    if (x.size() != y.size()) {
        std::vector<float> x_values;
        std::vector<float> y_values;
        x.to_host(x_values);
        y.to_host(y_values);
        x_values.resize(target_len, 0.0f);
        y_values.resize(target_len, 0.0f);
        x_padded = to_host_array_1d(x_values);
        y_padded = to_host_array_1d(y_values);
    }
    auto [freqs, tx, zxx_x] = stft(
        x_padded, fs, window, nperseg, noverlap, nfft,
        detrend, return_onesided, "zeros", true, -1);
    auto [_, ty, zxx_y] = stft(
        y_padded, fs, window, nperseg, noverlap, nfft,
        detrend, return_onesided, "zeros", true, -1);
    (void)tx;
    (void)ty;

    const size_t num_freqs = zxx_x.shape()[0];
    const size_t num_segments = std::min(zxx_x.shape()[1], zxx_y.shape()[1]);
    std::vector<Complex> out(num_freqs, Complex(0.0f, 0.0f));
    const float med_bias = median_bias(static_cast<int>(num_segments));
    for (size_t f = 0; f < num_freqs; ++f) {
        Complex accum(0.0f, 0.0f);
        if (average == "mean") {
            for (size_t s = 0; s < num_segments; ++s) {
                accum += zxx_x[f * num_segments + s] * cusignal::core::conj(zxx_y[f * num_segments + s]);
            }
            accum /= static_cast<float>(num_segments);
        } else {
            std::vector<float> real_parts(num_segments, 0.0f);
            std::vector<float> imag_parts(num_segments, 0.0f);
            for (size_t s = 0; s < num_segments; ++s) {
                const auto cross = zxx_x[f * num_segments + s] * cusignal::core::conj(zxx_y[f * num_segments + s]);
                real_parts[s] = cross.real();
                imag_parts[s] = cross.imag();
            }
            accum = Complex(vector_median(real_parts), vector_median(imag_parts));
            if (med_bias > 1e-8f) {
                accum /= med_bias;
            }
        }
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
    const cusignal::core::HostArray<Complex>& Zxx,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    bool input_onesided,
    bool boundary,
    int time_axis,
    int freq_axis) {
    const auto& shape = Zxx.shape();
    if (shape.size() > 2) {
        const int rank = static_cast<int>(shape.size());
        const int resolved_time_axis = normalize_rank_axis(rank, time_axis, "istft");
        const int resolved_freq_axis = normalize_rank_axis(rank, freq_axis, "istft");
        if (resolved_time_axis == resolved_freq_axis) {
            throw std::invalid_argument("istft time_axis and freq_axis must be different");
        }
        const auto batch_shape = shape_without_axes(shape, resolved_freq_axis, resolved_time_axis);
        const size_t batch = product(batch_shape);
        cusignal::core::HostArray<float> t(std::vector<size_t>{0});
        std::vector<float> batched_signal;
        size_t final_length = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal_slice = extract_complex_signal_nd(
                Zxx, resolved_freq_axis, resolved_time_axis, batch_index);
            auto [local_t, local_x] = istft(
                signal_slice,
                fs,
                window,
                nperseg,
                noverlap,
                nfft,
                input_onesided,
                boundary,
                1,
                0);
            if (batch_index == 0) {
                t = std::move(local_t);
                final_length = t.size();
                batched_signal.resize(product(batch_shape) * final_length, 0.0f);
            }
            std::vector<float> local_values;
            local_x.to_host(local_values);
            assign_last_axis_slice(
                batched_signal, batch_shape, final_length, batch_index, local_values);
        }
        return std::make_tuple(
            std::move(t),
            to_host_array_nd(batched_signal, append_dims(batch_shape, {final_length})));
    }
    if (shape.size() != 2) {
        throw std::invalid_argument("istft requires Zxx rank >= 2");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("istft requires fs > 0");
    }
    const int resolved_time_axis = normalize_rank_axis(2, time_axis, "istft");
    const int resolved_freq_axis = normalize_rank_axis(2, freq_axis, "istft");
    if (resolved_time_axis == resolved_freq_axis) {
        throw std::invalid_argument("istft time_axis and freq_axis must be different");
    }
    if (resolved_time_axis == 0 && resolved_freq_axis == 1) {
        return istft(
            transpose_complex_2d(Zxx),
            fs,
            window,
            nperseg,
            noverlap,
            nfft,
            input_onesided,
            boundary,
            1,
            0);
    }
    if (!(resolved_time_axis == 1 && resolved_freq_axis == 0)) {
        throw std::invalid_argument("istft requires a valid permutation of (time_axis, freq_axis)");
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
                full_fft[static_cast<size_t>(resolved_nfft - f)] = cusignal::core::conj(full_fft[static_cast<size_t>(f)]);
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
    int final_offset = 0;
    int final_length = output_length;
    if (boundary) {
        const int trim = resolved_nperseg / 2;
        if (output_length > 2 * trim) {
            final_offset = trim;
            final_length = output_length - 2 * trim;
        }
    }
    std::vector<float> final_signal(static_cast<size_t>(final_length), 0.0f);
    std::copy(signal.begin() + final_offset, signal.begin() + final_offset + final_length, final_signal.begin());
    std::vector<float> times(static_cast<size_t>(final_length), 0.0f);
    for (int i = 0; i < final_length; ++i) {
        times[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }
    return std::make_tuple(to_host_array_1d(times), to_host_array_1d(final_signal));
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
