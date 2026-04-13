#include "cusignal/gpu/spectral.h"
#include "cusignal/cpu/spectral_cpu.h"
#include "cusignal/gpu/windows.h"
#include "cusignal/core/host_array.h"
#include <cufft.h>
#include <cmath>
#include <complex>
#include <algorithm>
#include <string>
#include <vector>
#include <stdexcept>
#include <variant>

namespace cusignal {
namespace gpu {
namespace spectral {

namespace {

using HostComplex = std::complex<float>;
using GpuComplex = cusignal::core::Complex64;

enum class DetrendMode {
    None,
    Constant,
    Linear,
};

template <typename T>
cusignal::core::HostArray<T> to_host_array(const cusignal::core::DeviceArray<T>& input)
{
    cusignal::core::HostArray<T> out(input.shape());
    std::vector<T> host(input.size());
    input.to_host(host);
    out.from_host(host);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array(const cusignal::core::HostArray<T>& input)
{
    cusignal::core::DeviceArray<T> out(input.shape());
    std::vector<T> host;
    input.to_host(host);
    out.to_device(host);
    return out;
}

cusignal::gpu::spectral::SpectrogramData to_device_spectrogram_data(
    const cusignal::cpu::spectral::SpectrogramData& input)
{
    if (std::holds_alternative<cusignal::core::HostArray<float>>(input)) {
        return cusignal::gpu::spectral::SpectrogramData{
            to_device_array(std::get<cusignal::core::HostArray<float>>(input))};
    }
    const auto& host_complex = std::get<cusignal::core::HostArray<std::complex<float>>>(input);
    std::vector<std::complex<float>> host_values;
    host_complex.to_host(host_values);
    std::vector<GpuComplex> device_values(host_values.size());
    for (size_t i = 0; i < host_values.size(); ++i) {
        device_values[i] = GpuComplex(host_values[i].real(), host_values[i].imag());
    }
    cusignal::core::DeviceArray<GpuComplex> out(host_complex.shape());
    out.to_device(device_values);
    return cusignal::gpu::spectral::SpectrogramData{std::move(out)};
}

cusignal::core::DeviceArray<float> get_window_array(const std::string& window, int M);

std::vector<HostComplex> dft_complex_host(
    const std::vector<HostComplex>& input,
    int nfft,
    bool inverse)
{
    std::vector<HostComplex> output(static_cast<size_t>(nfft), HostComplex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / static_cast<float>(nfft) : 1.0f;
    for (int k = 0; k < nfft; ++k) {
        HostComplex acc(0.0f, 0.0f);
        for (size_t n = 0; n < input.size(); ++n) {
            const float angle = sign * 2.0f * M_PI * static_cast<float>(k) * static_cast<float>(n) /
                                static_cast<float>(nfft);
            acc += input[n] * HostComplex(cosf(angle), sinf(angle));
        }
        output[static_cast<size_t>(k)] = acc * scale;
    }
    return output;
}

void fill_window_host(const std::string& window, int M, std::vector<float>& host_win)
{
    auto d_win = get_window_array(window, M);
    d_win.to_host(host_win);
}

std::vector<float> unwrap_phase_rows(
    const std::vector<float>& phase,
    size_t rows,
    size_t cols)
{
    std::vector<float> out = phase;
    constexpr float kPi = 3.14159265358979323846f;
    for (size_t r = 0; r < rows; ++r) {
        const size_t base = r * cols;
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

cusignal::gpu::spectral::SpectrogramData spectrogram_mode_from_stft_host(
    const cusignal::core::DeviceArray<GpuComplex>& zxx,
    const std::string& mode)
{
    const auto shape = zxx.shape();
    const size_t rows = shape[0];
    const size_t cols = shape[1];
    std::vector<GpuComplex> zxx_host(zxx.size());
    zxx.to_host(zxx_host);
    std::vector<float> out(zxx_host.size(), 0.0f);
    for (size_t i = 0; i < zxx_host.size(); ++i) {
        if (mode == "magnitude") {
            const float re = zxx_host[i].real();
            const float im = zxx_host[i].imag();
            out[i] = std::sqrt(re * re + im * im);
        } else {
            out[i] = std::atan2(zxx_host[i].imag(), zxx_host[i].real());
        }
    }
    if (mode == "phase") {
        out = unwrap_phase_rows(out, rows, cols);
    }
    cusignal::core::DeviceArray<float> transformed(std::vector<size_t>{rows, cols});
    transformed.to_device(out);
    return cusignal::gpu::spectral::SpectrogramData{std::move(transformed)};
}

std::vector<float> build_window_host(const std::string& window, int M)
{
    std::vector<float> host(static_cast<size_t>(M), 1.0f);
    if (M <= 1) {
        return host;
    }
    if (window == "boxcar" || window.empty()) {
        return host;
    }
    if (window == "parzen") {
        const float N_form = static_cast<float>(M - 1);
        for (int i = 0; i < M; ++i) {
            const float n = static_cast<float>(i) - N_form / 2.0f;
            const float n_norm = 2.0f * std::fabs(n) / static_cast<float>(M);
            if (n_norm <= 0.5f) {
                host[static_cast<size_t>(i)] = 1.0f - 6.0f * n_norm * n_norm + 6.0f * n_norm * n_norm * n_norm;
            } else if (n_norm <= 1.0f) {
                const float val = 1.0f - n_norm;
                host[static_cast<size_t>(i)] = 2.0f * val * val * val;
            } else {
                host[static_cast<size_t>(i)] = 0.0f;
            }
        }
        return host;
    }
    if (window == "tukey") {
        constexpr float alpha = 0.25f;
        const float denom = static_cast<float>(M - 1);
        for (int i = 0; i < M; ++i) {
            if (alpha <= 0.0f) {
                host[static_cast<size_t>(i)] = 1.0f;
                continue;
            }
            if (alpha >= 1.0f) {
                host[static_cast<size_t>(i)] =
                    0.5f - 0.5f * std::cos((2.0f * static_cast<float>(M_PI) * i) / denom);
                continue;
            }
            const float x = static_cast<float>(i) / denom;
            if (x < alpha * 0.5f) {
                host[static_cast<size_t>(i)] =
                    0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * ((2.0f * x / alpha) - 1.0f)));
            } else if (x <= 1.0f - alpha * 0.5f) {
                host[static_cast<size_t>(i)] = 1.0f;
            } else {
                host[static_cast<size_t>(i)] = 0.5f * (1.0f + std::cos(
                    static_cast<float>(M_PI) * ((2.0f * x / alpha) - (2.0f / alpha) + 1.0f)));
            }
        }
        return host;
    }
    if (window.rfind("tukey:", 0) == 0) {
        const float alpha = std::stof(window.substr(6));
        if (alpha < 0.0f || alpha > 1.0f) {
            throw std::invalid_argument("Unsupported window: " + window);
        }
        const float denom = static_cast<float>(M - 1);
        for (int i = 0; i < M; ++i) {
            if (alpha <= 0.0f) {
                host[static_cast<size_t>(i)] = 1.0f;
                continue;
            }
            if (alpha >= 1.0f) {
                host[static_cast<size_t>(i)] =
                    0.5f - 0.5f * std::cos((2.0f * static_cast<float>(M_PI) * i) / denom);
                continue;
            }
            const float x = static_cast<float>(i) / denom;
            if (x < alpha * 0.5f) {
                host[static_cast<size_t>(i)] =
                    0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * ((2.0f * x / alpha) - 1.0f)));
            } else if (x <= 1.0f - alpha * 0.5f) {
                host[static_cast<size_t>(i)] = 1.0f;
            } else {
                host[static_cast<size_t>(i)] = 0.5f * (1.0f + std::cos(
                    static_cast<float>(M_PI) * ((2.0f * x / alpha) - (2.0f / alpha) + 1.0f)));
            }
        }
        return host;
    }
    if (window.rfind("kaiser:", 0) == 0) {
        const float beta = std::stof(window.substr(7));
        const float N_form = static_cast<float>(M - 1);
        const float alpha = N_form / 2.0f;
        const float denom = static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(beta)));
        for (int i = 0; i < M; ++i) {
            const float n = static_cast<float>(i) - alpha;
            const float arg = beta * std::sqrt(std::max(1.0f - (n / alpha) * (n / alpha), 0.0f));
            host[static_cast<size_t>(i)] =
                static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(arg))) / denom;
        }
        return host;
    }
    throw std::invalid_argument("Unsupported window: " + window);
}

std::vector<float> prepare_stft_signal_host(
    const cusignal::core::DeviceArray<float>& x,
    int nperseg,
    int noverlap,
    const std::string& boundary,
    bool padded)
{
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
        throw std::invalid_argument("stft: boundary must be 'zeros', 'constant', or 'none'.");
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

DetrendMode parse_detrend_mode(const std::string& detrend, const char* context)
{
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

void apply_detrend_segment(std::vector<float>& values, int valid_count, DetrendMode mode)
{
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

std::vector<float> build_windowed_segments_host(
    const std::vector<float>& signal,
    const std::vector<float>& host_win,
    int nperseg,
    int nstep,
    int nfft,
    int num_segments,
    DetrendMode detrend_mode)
{
    std::vector<float> segments(static_cast<size_t>(num_segments * nfft), 0.0f);
    const int signal_len = static_cast<int>(signal.size());
    for (int seg = 0; seg < num_segments; ++seg) {
        const int start = seg * nstep;
        std::vector<float> segment_values(static_cast<size_t>(nperseg), 0.0f);
        int count = 0;
        for (int i = 0; i < nperseg; ++i) {
            if (start + i < signal_len) {
                segment_values[static_cast<size_t>(i)] = signal[static_cast<size_t>(start + i)];
                ++count;
            }
        }
        apply_detrend_segment(segment_values, count, detrend_mode);
        for (int i = 0; i < nperseg; ++i) {
            segments[static_cast<size_t>(seg * nfft + i)] =
                segment_values[static_cast<size_t>(i)] * host_win[static_cast<size_t>(i)];
        }
    }
    return segments;
}

int compute_num_segments(int Nx, int nperseg, int step)
{
    return (Nx <= nperseg) ? 1 : (1 + (Nx - nperseg) / step);
}

float median_bias(int n)
{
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

float vector_median(std::vector<float>& values)
{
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

float compute_window_energy(const std::vector<float>& host_win)
{
    float energy = 0.0f;
    for (float v : host_win) {
        energy += v * v;
    }
    return energy;
}

float compute_window_sum_squared(const std::vector<float>& host_win)
{
    float sum = 0.0f;
    for (float v : host_win) {
        sum += v;
    }
    return sum * sum;
}

cusignal::core::DeviceArray<float> get_window_array(const std::string& window, int M)
{
    if (window == "hann" || window == "hanning") {
        return cusignal::gpu::windows::hanning(M);
    }
    if (window == "hamming") {
        return cusignal::gpu::windows::hamming(M);
    }
    if (window == "blackman") {
        return cusignal::gpu::windows::blackman(M);
    }
    if (window == "triang" || window == "triangle" || window == "bartlett" || window == "bart") {
        return cusignal::gpu::windows::triang(M);
    }
    if (window == "parzen") {
        return cusignal::gpu::windows::parzen(M);
    }
    const auto host = build_window_host(window, M);
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
    out.to_device(host);
    return out;
}

} // namespace

// 公共 Kernel：计算 PSD 功率缩放 (用于 spectrogram)
__global__ void psd_scale_kernel(float* out_psd, const GpuComplex* in_fft, int num_segments, int num_freqs, float scale_factor, bool onesided, int nfft) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx < num_segments && freq_idx < num_freqs) {
        int flat_idx = seg_idx * num_freqs + freq_idx;
        GpuComplex val = in_fft[flat_idx];
        float power = val.real() * val.real() + val.imag() * val.imag();
        power *= scale_factor;
        if (onesided && freq_idx > 0 && !(nfft % 2 == 0 && freq_idx == num_freqs - 1)) {
            power *= 2.0f;
        }
        out_psd[flat_idx] = power;
    }
}

// 公共 Kernel：CSD 复数交叉乘积与平均 (用于 csd)
__global__ void csd_cross_average_kernel(GpuComplex* Pxy, const GpuComplex* Zxx_x, const GpuComplex* Zxx_y, int num_freqs, int num_segments, float scale_factor) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (freq_idx < num_freqs) {
        float sum_r = 0.0f, sum_i = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
            GpuComplex x_val = Zxx_x[i * num_freqs + freq_idx];
            GpuComplex y_val = Zxx_y[i * num_freqs + freq_idx];
            // 计算 cross spectrum: x * conj(y)
            float r = x_val.real() * y_val.real() + x_val.imag() * y_val.imag();
            float i_val = x_val.imag() * y_val.real() - x_val.real() * y_val.imag();
            sum_r += r; sum_i += i_val;
        }
        Pxy[freq_idx] = GpuComplex(
            (sum_r / num_segments) * scale_factor, 
            (sum_i / num_segments) * scale_factor
        );
    }
}

__global__ void fill_freqs_kernel(float* out_freqs, int num_freqs, float fs, int nfft, bool onesided) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_freqs) {
        float bin = static_cast<float>(idx);
        if (!onesided && idx > nfft / 2) {
            bin = static_cast<float>(idx - nfft);
        }
        out_freqs[idx] = bin * fs / static_cast<float>(nfft);
    }
}

__global__ void fill_times_kernel(float* out_times, int num_segments, int nstep, int nperseg, float fs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_segments) {
        out_times[idx] = (idx * nstep + nperseg / 2.0f) / fs;
    }
}

__global__ void transpose_psd_kernel(float* out, const float* in, int num_segments, int num_freqs) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx < num_segments && freq_idx < num_freqs) {
        out[freq_idx * num_segments + seg_idx] = in[seg_idx * num_freqs + freq_idx];
    }
}

__global__ void transpose_complex_kernel(
    GpuComplex* out,
    const GpuComplex* in,
    int num_segments,
    int num_freqs)
{
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx < num_segments && freq_idx < num_freqs) {
        out[freq_idx * num_segments + seg_idx] = in[seg_idx * num_freqs + freq_idx];
    }
}

// ==========================================
// 函数 1: spectrogram
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::gpu::spectral::SpectrogramData>
spectrogram(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& mode) {
    if (x.shape().size() == 2 || mode == "phase") {
        auto host_x = to_host_array(x);
        auto [host_freqs, host_times, host_data] = cusignal::cpu::spectral::spectrogram(
            host_x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, mode);
        return std::make_tuple(
            to_device_array(host_freqs),
            to_device_array(host_times),
            to_device_spectrogram_data(host_data));
    }
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D spectrogram is supported.");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("spectrogram: fs must be > 0");
    }
    const auto detrend_mode = parse_detrend_mode(detrend, "spectrogram");

    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("spectrogram: input must be non-empty.");
    }

    int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    int resolved_noverlap = (noverlap >= 0) ? noverlap : (resolved_nperseg / 8);
    int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    if (scaling != "density" && scaling != "spectrum") {
        throw std::invalid_argument("spectrogram scaling must be 'density' or 'spectrum'");
    }
    if (mode != "psd" && mode != "magnitude" && mode != "angle" && mode != "phase" && mode != "complex") {
        throw std::invalid_argument("spectrogram mode must be one of 'psd', 'complex', 'magnitude', 'angle', or 'phase'");
    }

    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("spectrogram: require nperseg > 0 and nfft >= nperseg.");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("spectrogram: noverlap must satisfy 0 <= noverlap < nperseg.");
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
            axis);
        if (mode == "complex") {
            return std::make_tuple(
                std::move(freqs),
                std::move(times),
                cusignal::gpu::spectral::SpectrogramData{std::move(zxx)});
        }
        auto transformed = spectrogram_mode_from_stft_host(zxx, mode);
        return std::make_tuple(std::move(freqs), std::move(times), std::move(transformed));
    }

    const int nstep = resolved_nperseg - resolved_noverlap;
    const int num_segments = compute_num_segments(Nx, resolved_nperseg, nstep);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = get_window_array(window, resolved_nperseg);
    std::vector<float> host_win(resolved_nperseg);
    win.to_host(host_win);

    float win_energy = 0.0f;
    for (float v : host_win) {
        win_energy += v * v;
    }
    if (win_energy <= 0.0f) {
        throw std::invalid_argument("spectrogram invalid window energy");
    }
    const float win_sum_sq = compute_window_sum_squared(host_win);
    if (win_sum_sq <= 0.0f) {
        throw std::invalid_argument("spectrogram invalid window statistics");
    }

    cusignal::core::DeviceArray<float> batched_segments(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});
    std::vector<float> host_signal;
    x.to_host(host_signal);
    auto host_segments = build_windowed_segments_host(
        host_signal,
        host_win,
        resolved_nperseg,
        nstep,
        resolved_nfft,
        num_segments,
        detrend_mode);
    batched_segments.to_device(host_segments);

    cusignal::core::DeviceArray<GpuComplex> fft_out(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft / 2 + 1)});

    cufftHandle plan;
    int rank = 1;
    int n[] = {resolved_nfft};
    int inembed[] = {resolved_nfft};
    int onembed[] = {resolved_nfft / 2 + 1};
    cufftPlanMany(&plan, rank, n, inembed, 1, resolved_nfft, onembed, 1, resolved_nfft / 2 + 1, CUFFT_R2C, num_segments);
    cufftExecR2C(plan, batched_segments.data(), reinterpret_cast<cufftComplex*>(fft_out.data()));
    cudaDeviceSynchronize();
    cufftDestroy(plan);

    cusignal::core::DeviceArray<float> psd_segment_major(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(num_freqs)});

    float scale_factor = (scaling == "density")
                             ? (1.0f / (fs * win_energy))
                             : (1.0f / win_sum_sq);
    dim3 block_psd(32, 8);
    dim3 grid_psd((num_freqs + block_psd.x - 1) / block_psd.x,
                  (num_segments + block_psd.y - 1) / block_psd.y);
    psd_scale_kernel<<<grid_psd, block_psd>>>(
        psd_segment_major.data(), fft_out.data(), num_segments, num_freqs, scale_factor, return_onesided, resolved_nfft);
    cudaDeviceSynchronize();

    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{static_cast<size_t>(num_freqs)});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{static_cast<size_t>(num_segments)});
    cusignal::core::DeviceArray<float> Sxx(
        std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});

    int block_1d = 256;
    fill_freqs_kernel<<<(num_freqs + block_1d - 1) / block_1d, block_1d>>>(
        freqs.data(), num_freqs, fs, resolved_nfft, return_onesided);
    fill_times_kernel<<<(num_segments + block_1d - 1) / block_1d, block_1d>>>(
        t.data(), num_segments, nstep, resolved_nperseg, fs);

    dim3 block_transpose(32, 8);
    dim3 grid_transpose((num_freqs + block_transpose.x - 1) / block_transpose.x,
                        (num_segments + block_transpose.y - 1) / block_transpose.y);
    transpose_psd_kernel<<<grid_transpose, block_transpose>>>(
        Sxx.data(), psd_segment_major.data(), num_segments, num_freqs);
    cudaDeviceSynchronize();

    return std::make_tuple(std::move(freqs), std::move(t), cusignal::gpu::spectral::SpectrogramData{std::move(Sxx)});
}

// ==========================================
// 函数 2: stft
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<GpuComplex>>
stft(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& boundary, bool padded, int axis) {
    if (x.shape().size() == 2) {
        auto host_x = to_host_array(x);
        auto [host_freqs, host_times, host_zxx] = cusignal::cpu::spectral::stft(
            host_x, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, boundary, padded, axis);
        std::vector<std::complex<float>> host_complex;
        host_zxx.to_host(host_complex);
        std::vector<GpuComplex> device_complex(host_complex.size());
        for (size_t i = 0; i < host_complex.size(); ++i) {
            device_complex[i] = GpuComplex(host_complex[i].real(), host_complex[i].imag());
        }
        cusignal::core::DeviceArray<GpuComplex> zxx(host_zxx.shape());
        zxx.to_device(device_complex);
        return std::make_tuple(
            to_device_array(host_freqs),
            to_device_array(host_times),
            std::move(zxx));
    }
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D stft is supported.");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("stft: fs must be > 0.");
    }
    const auto detrend_mode = parse_detrend_mode(detrend, "stft");

    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("stft: input must be non-empty.");
    }

    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : (resolved_nperseg / 2);
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("stft: require nperseg > 0 and nfft >= nperseg.");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("stft: noverlap must satisfy 0 <= noverlap < nperseg.");
    }

    const auto host_signal = prepare_stft_signal_host(x, resolved_nperseg, resolved_noverlap, boundary, padded);

    const int nstep = resolved_nperseg - resolved_noverlap;
    const int signal_len = static_cast<int>(host_signal.size());
    const int num_segments = compute_num_segments(signal_len, resolved_nperseg, nstep);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = get_window_array(window, resolved_nperseg);
    std::vector<float> host_win(resolved_nperseg, 0.0f);
    win.to_host(host_win);
    cusignal::core::DeviceArray<float> batched_segments(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});
    auto prepared_segments = build_windowed_segments_host(
        host_signal,
        host_win,
        resolved_nperseg,
        nstep,
        resolved_nfft,
        num_segments,
        detrend_mode);
    batched_segments.to_device(prepared_segments);

    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{static_cast<size_t>(num_freqs)});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{static_cast<size_t>(num_segments)});
    int block_1d = 256;
    fill_freqs_kernel<<<(num_freqs + block_1d - 1) / block_1d, block_1d>>>(
        freqs.data(), num_freqs, fs, resolved_nfft, return_onesided);
    fill_times_kernel<<<(num_segments + block_1d - 1) / block_1d, block_1d>>>(
        t.data(), num_segments, nstep, resolved_nperseg, fs);

    if (return_onesided) {
        cusignal::core::DeviceArray<GpuComplex> fft_segment_major(
            std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(num_freqs)});
        cufftHandle plan;
        int rank = 1;
        int dims[] = {resolved_nfft};
        int inembed[] = {resolved_nfft};
        int onembed[] = {num_freqs};
        cufftPlanMany(&plan, rank, dims, inembed, 1, resolved_nfft, onembed, 1, num_freqs, CUFFT_R2C, num_segments);
        cufftExecR2C(plan, batched_segments.data(), reinterpret_cast<cufftComplex*>(fft_segment_major.data()));
        cudaDeviceSynchronize();
        cufftDestroy(plan);

        cusignal::core::DeviceArray<GpuComplex> Zxx(
            std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});
        dim3 block_transpose(32, 8);
        dim3 grid_transpose((num_freqs + block_transpose.x - 1) / block_transpose.x,
                            (num_segments + block_transpose.y - 1) / block_transpose.y);
        transpose_complex_kernel<<<grid_transpose, block_transpose>>>(
            Zxx.data(), fft_segment_major.data(), num_segments, num_freqs);
        cudaDeviceSynchronize();
        return std::make_tuple(std::move(freqs), std::move(t), std::move(Zxx));
    }

    std::vector<float> host_segments;
    batched_segments.to_host(host_segments);
    std::vector<GpuComplex> host_zxx(static_cast<size_t>(num_freqs * num_segments));
    for (int seg = 0; seg < num_segments; ++seg) {
        std::vector<HostComplex> segment(static_cast<size_t>(resolved_nfft), HostComplex(0.0f, 0.0f));
        for (int i = 0; i < resolved_nfft; ++i) {
            segment[static_cast<size_t>(i)] = HostComplex(host_segments[static_cast<size_t>(seg * resolved_nfft + i)], 0.0f);
        }
        const auto fft = dft_complex_host(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            host_zxx[static_cast<size_t>(f * num_segments + seg)] =
                GpuComplex(fft[static_cast<size_t>(f)].real(), fft[static_cast<size_t>(f)].imag());
        }
    }
    cusignal::core::DeviceArray<GpuComplex> Zxx(
        std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});
    Zxx.to_device(host_zxx);
    return std::make_tuple(std::move(freqs), std::move(t), std::move(Zxx));
}

// ==========================================
// 函数 3: csd
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<GpuComplex>>
csd(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average) {
    auto host_x = to_host_array(x);
    auto host_y = to_host_array(y);
    auto [host_freqs, host_pxy] = cusignal::cpu::spectral::csd(
        host_x, host_y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average);
    std::vector<std::complex<float>> host_complex;
    host_pxy.to_host(host_complex);
    std::vector<GpuComplex> device_complex(host_complex.size());
    for (size_t i = 0; i < host_complex.size(); ++i) {
        device_complex[i] = GpuComplex(host_complex[i].real(), host_complex[i].imag());
    }
    cusignal::core::DeviceArray<GpuComplex> pxy(host_pxy.shape());
    pxy.to_device(device_complex);
    return std::make_tuple(to_device_array(host_freqs), std::move(pxy));
}

// ==========================================
// 函数 4: istft (非零重叠相加 NOLA)
// ==========================================
__global__ void istft_ola_kernel(float* x_out, float* norm_out, const float* xsubs, const float* win, int N_fft, int outputlength, int nstep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < outputlength) {
        float x_val = 0.0f;
        float norm_val = 0.0f;
        // 在信号长度内，找到所有覆盖了当前时间点 i 的时间切片
        int start_seg = (i < N_fft) ? 0 : (i - N_fft) / nstep + 1;
        int end_seg = i / nstep;
        
        for (int p = start_seg; p <= end_seg; ++p) {
            int win_idx = i - p * nstep;
            if (win_idx >= 0 && win_idx < N_fft) {
                x_val += xsubs[p * N_fft + win_idx] * win[win_idx];
                norm_val += win[win_idx] * win[win_idx];
            }
        }
        x_out[i] = x_val;
        norm_out[i] = norm_val;
    }
}

std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>>
istft(const cusignal::core::DeviceArray<GpuComplex>& Zxx, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool input_onesided, bool boundary, int time_axis, int freq_axis) {
    if (Zxx.shape().size() == 3) {
        std::vector<GpuComplex> device_values;
        Zxx.to_host(device_values);
        std::vector<std::complex<float>> host_values(device_values.size());
        for (size_t i = 0; i < device_values.size(); ++i) {
            host_values[i] = std::complex<float>(device_values[i].real(), device_values[i].imag());
        }
        cusignal::core::HostArray<std::complex<float>> host_zxx(Zxx.shape());
        host_zxx.from_host(host_values);
        auto [host_t, host_x] = cusignal::cpu::spectral::istft(
            host_zxx, fs, window, nperseg, noverlap, nfft, input_onesided, boundary, time_axis, freq_axis);
        return std::make_tuple(to_device_array(host_t), to_device_array(host_x));
    }
    if (Zxx.shape().size() != 2) {
        throw std::invalid_argument("istft: Zxx must be 2D.");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("istft: fs must be > 0.");
    }
    const bool valid_axes =
        ((time_axis == -1 || time_axis == 1) && (freq_axis == -2 || freq_axis == 0));
    if (!valid_axes) {
        throw std::invalid_argument("istft: currently supports only (time_axis, freq_axis) of (-1,-2) or (1,0).");
    }

    const int num_freqs = static_cast<int>(Zxx.shape()[0]);
    const int num_segments = static_cast<int>(Zxx.shape()[1]);
    const int resolved_nfft = (nfft > 0) ? nfft : (input_onesided ? (num_freqs - 1) * 2 : num_freqs);
    const int resolved_nperseg = (nperseg > 0) ? nperseg : resolved_nfft;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : (resolved_nperseg / 2);
    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("istft: require nperseg > 0 and nfft >= nperseg.");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("istft: noverlap must satisfy 0 <= noverlap < nperseg.");
    }
    const int nstep = resolved_nperseg - resolved_noverlap;
    const int outputlength = (num_segments - 1) * nstep + resolved_nperseg;

    std::vector<GpuComplex> host_zxx;
    Zxx.to_host(host_zxx);
    std::vector<float> host_win;
    fill_window_host(window, resolved_nperseg, host_win);
    std::vector<float> host_signal(static_cast<size_t>(outputlength), 0.0f);
    std::vector<float> host_norm(static_cast<size_t>(outputlength), 0.0f);

    for (int seg = 0; seg < num_segments; ++seg) {
        std::vector<HostComplex> full_fft(static_cast<size_t>(resolved_nfft), HostComplex(0.0f, 0.0f));
        for (int f = 0; f < num_freqs; ++f) {
            const auto v = host_zxx[static_cast<size_t>(f * num_segments + seg)];
            full_fft[static_cast<size_t>(f)] = HostComplex(v.real(), v.imag());
        }
        if (input_onesided) {
            for (int f = 1; f < num_freqs - ((resolved_nfft % 2 == 0) ? 1 : 0); ++f) {
                full_fft[static_cast<size_t>(resolved_nfft - f)] = std::conj(full_fft[static_cast<size_t>(f)]);
            }
        }
        const auto time_seg = dft_complex_host(full_fft, resolved_nfft, true);
        const int start = seg * nstep;
        for (int i = 0; i < resolved_nperseg; ++i) {
            host_signal[static_cast<size_t>(start + i)] +=
                static_cast<float>(time_seg[static_cast<size_t>(i)].real()) * host_win[static_cast<size_t>(i)];
            host_norm[static_cast<size_t>(start + i)] +=
                host_win[static_cast<size_t>(i)] * host_win[static_cast<size_t>(i)];
        }
    }

    for (int i = 0; i < outputlength; ++i) {
        if (host_norm[static_cast<size_t>(i)] > 1e-8f) {
            host_signal[static_cast<size_t>(i)] /= host_norm[static_cast<size_t>(i)];
        }
    }

    int final_offset = 0;
    int final_length = outputlength;
    if (boundary) {
        const int trim = resolved_nperseg / 2;
        if (outputlength > 2 * trim) {
            final_offset = trim;
            final_length = outputlength - 2 * trim;
        }
    }

    std::vector<float> final_signal(static_cast<size_t>(final_length), 0.0f);
    std::copy(host_signal.begin() + final_offset, host_signal.begin() + final_offset + final_length, final_signal.begin());
    std::vector<float> host_time(static_cast<size_t>(final_length), 0.0f);
    for (int i = 0; i < final_length; ++i) {
        host_time[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }

    cusignal::core::DeviceArray<float> t(std::vector<size_t>{(size_t)final_length});
    cusignal::core::DeviceArray<float> x_out(std::vector<size_t>{(size_t)final_length});
    t.to_device(host_time);
    x_out.to_device(final_signal);
    return std::make_tuple(std::move(t), std::move(x_out));
}

// ==========================================
// 函数 5: lombscargle 
// ==========================================
__global__ void lombscargle_kernel(float* pgram, const float* x, const float* y, const float* freqs, float y_dot, int Nx, int Nfreqs, bool normalize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < Nfreqs) {
        float f = freqs[idx], xc = 0.0f, xs = 0.0f, cc = 0.0f, ss = 0.0f, cs = 0.0f;
        for (int j = 0; j < Nx; ++j) {
            float c = cosf(f * x[j]);
            float s = sinf(f * x[j]);
            xc += y[j] * c; xs += y[j] * s;
            cc += c * c; ss += s * s; cs += c * s;
        }
        float tau = atan2f(2.0f * cs, cc - ss) / (2.0f * f);
        float c_tau = cosf(f * tau), s_tau = sinf(f * tau);
        float term1 = xc * c_tau + xs * s_tau, term2 = xc * s_tau - xs * c_tau;
        float den1 = cc * c_tau * c_tau + 2.0f * cs * c_tau * s_tau + ss * s_tau * s_tau;
        float den2 = cc * s_tau * s_tau - 2.0f * cs * c_tau * s_tau + ss * c_tau * c_tau;
        
        float p = 0.0f;
        if (den1 != 0.0f) p += (term1 * term1) / den1;
        if (den2 != 0.0f) p += (term2 * term2) / den2;
        pgram[idx] = normalize ? (p / y_dot) : (p * 0.5f);
    }
}

cusignal::core::DeviceArray<float> lombscargle(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, const cusignal::core::DeviceArray<float>& freqs, bool precenter, bool normalize) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("lombscargle: x/y size mismatch");
    }
    if (x.size() == 0 || freqs.size() == 0) {
        return cusignal::core::DeviceArray<float>(std::vector<size_t>{freqs.size()});
    }
    std::vector<float> host_y;
    y.to_host(host_y);
    float y_dot = 1.0f;
    if (precenter) {
        float mean = 0.0f;
        for (float v : host_y) {
            mean += v;
        }
        mean /= static_cast<float>(host_y.size());
        y_dot = 0.0f;
        for (float& v : host_y) {
            v -= mean;
            y_dot += v * v;
        }
    } else if (normalize) {
        y_dot = 0.0f;
        for (float v : host_y) {
            y_dot += v * v;
        }
    }

    cusignal::core::DeviceArray<float> y_use(y.shape());
    y_use.to_device(host_y);
    int Nfreqs = freqs.size();
    cusignal::core::DeviceArray<float> pgram(std::vector<size_t>{(size_t)Nfreqs});
    int blockSize = 256;
    const float y_dot_safe = (normalize && y_dot <= 1e-12f) ? 1.0f : y_dot;
    lombscargle_kernel<<<(Nfreqs + blockSize - 1) / blockSize, blockSize>>>(
        pgram.data(), x.data(), y_use.data(), freqs.data(), y_dot_safe, x.size(), Nfreqs, normalize);
    cudaDeviceSynchronize();
    if (normalize && y_dot <= 1e-12f) {
        std::vector<float> zeros(static_cast<size_t>(Nfreqs), 0.0f);
        pgram.to_device(zeros);
    }
    return pgram;
}

// ==========================================
// 函数 6: vectorstrength
// ==========================================
__global__ void vectorstrength_kernel(const float* events, float period, float* d_r, float* d_i, int N) {
    __shared__ float s_r[256]; __shared__ float s_i[256];
    int tid = threadIdx.x, idx = blockIdx.x * blockDim.x + threadIdx.x;
    s_r[tid] = (idx < N) ? cosf(2.0f * M_PI * events[idx] / period) : 0.0f;
    s_i[tid] = (idx < N) ? sinf(2.0f * M_PI * events[idx] / period) : 0.0f;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) { s_r[tid] += s_r[tid + s]; s_i[tid] += s_i[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { atomicAdd(d_r, s_r[0]); atomicAdd(d_i, s_i[0]); }
}

std::tuple<float, float> vectorstrength(const cusignal::core::DeviceArray<float>& events, float period) {
    if (period <= 0.0f) {
        throw std::invalid_argument("vectorstrength period must be > 0");
    }
    if (events.size() == 0) {
        throw std::invalid_argument("vectorstrength events must be non-empty");
    }
    float *d_r, *d_i, h_r, h_i;
    cudaMalloc(&d_r, sizeof(float)); cudaMalloc(&d_i, sizeof(float));
    cudaMemset(d_r, 0, sizeof(float)); cudaMemset(d_i, 0, sizeof(float));
    
    int N = events.size();
    vectorstrength_kernel<<<(N + 255) / 256, 256>>>(events.data(), period, d_r, d_i, N);
    cudaDeviceSynchronize();
    
    cudaMemcpy(&h_r, d_r, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_i, d_i, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_r); cudaFree(d_i);
    
    return std::make_tuple(hypotf(h_r / N, h_i / N), atan2f(h_i / N, h_r / N));
}

} // namespace spectral
} // namespace gpu
} // namespace cusignal
