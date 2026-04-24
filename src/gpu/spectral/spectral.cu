#include "cusignal/gpu/spectral.h"
#include "cusignal/gpu/windows.h"
#include <cufft.h>
#include <cmath>
#include <complex>
#include <algorithm>
#include <string>
#include <vector>
#include <stdexcept>
#include <variant>
#include <numeric>

namespace cusignal {
namespace gpu {
namespace spectral {

namespace {

using GpuComplex = cusignal::core::Complex64;

enum class DetrendMode {
    None,
    Constant,
    Linear,
};

cusignal::core::DeviceArray<float> get_window_array(const std::string& window, int M);

__global__ void fill_boxcar_kernel(float* out, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = 1.0f;
    }
}

__global__ void fill_tukey_kernel(float* out, int size, float alpha)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }
    if (size <= 1 || alpha <= 0.0f) {
        out[idx] = 1.0f;
        return;
    }
    if (alpha >= 1.0f) {
        out[idx] = 0.5f - 0.5f * cosf((2.0f * static_cast<float>(M_PI) * idx) / static_cast<float>(size - 1));
        return;
    }
    const float x = static_cast<float>(idx) / static_cast<float>(size - 1);
    if (x < alpha * 0.5f) {
        out[idx] = 0.5f * (1.0f + cosf(static_cast<float>(M_PI) * ((2.0f * x / alpha) - 1.0f)));
    } else if (x <= 1.0f - alpha * 0.5f) {
        out[idx] = 1.0f;
    } else {
        out[idx] = 0.5f * (1.0f + cosf(static_cast<float>(M_PI) * ((2.0f * x / alpha) - (2.0f / alpha) + 1.0f)));
    }
}

__global__ void window_stats_kernel(const float* window, float* stats, int size)
{
    __shared__ float shared_energy[256];
    __shared__ float shared_sum[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0.0f;
    if (idx < size) {
        value = window[idx];
    }
    shared_energy[tid] = value * value;
    shared_sum[tid] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_energy[tid] += shared_energy[tid + stride];
            shared_sum[tid] += shared_sum[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&stats[0], shared_energy[0]);
        atomicAdd(&stats[1], shared_sum[0]);
    }
}

std::pair<float, float> compute_window_stats(const cusignal::core::DeviceArray<float>& window)
{
    float* d_stats = nullptr;
    cudaMalloc(&d_stats, 2 * sizeof(float));
    cudaMemset(d_stats, 0, 2 * sizeof(float));
    const int block = 256;
    window_stats_kernel<<<(static_cast<int>(window.size()) + block - 1) / block, block>>>(
        window.data(), d_stats, static_cast<int>(window.size()));
    cudaDeviceSynchronize();
    float h_stats[2] = {0.0f, 0.0f};
    cudaMemcpy(h_stats, d_stats, 2 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_stats);
    return {h_stats[0], h_stats[1] * h_stats[1]};
}

std::vector<float> unwrap_phase_rows_host(
    const std::vector<float>& phase,
    size_t rows,
    size_t cols)
{
    std::vector<float> out = phase;
    const float kPi = static_cast<float>(M_PI);
    const float kTwoPi = 2.0f * kPi;
    for (size_t row = 0; row < rows; ++row) {
        const size_t base = row * cols;
        for (size_t col = 1; col < cols; ++col) {
            const float prev = out[base + col - 1];
            const float raw = phase[base + col];
            const float delta = raw - phase[base + col - 1];
            float wrapped = std::fmod(delta + kPi, kTwoPi);
            if (wrapped < 0.0f) {
                wrapped += kTwoPi;
            }
            wrapped -= kPi;
            if (wrapped == -kPi && delta > 0.0f) {
                wrapped = kPi;
            }
            const float correction = (std::fabs(delta) < kPi) ? 0.0f : (wrapped - delta);
            out[base + col] = prev + delta + correction;
        }
    }
    return out;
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

template <typename T>
cusignal::core::DeviceArray<T> to_device_array_1d(const std::vector<T>& values)
{
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array_nd(const std::vector<T>& values, const std::vector<size_t>& shape)
{
    cusignal::core::DeviceArray<T> out(shape);
    out.to_device(values);
    return out;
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

std::vector<size_t> shape_without_axes(const std::vector<size_t>& shape, int axis0, int axis1) {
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

std::vector<size_t> append_dims(const std::vector<size_t>& prefix, std::initializer_list<size_t> suffix) {
    auto out = prefix;
    out.insert(out.end(), suffix.begin(), suffix.end());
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

cusignal::core::DeviceArray<float> get_window_array(const std::string& window, int M)
{
    if (window == "boxcar" || window.empty()) {
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
        const int block = 256;
        fill_boxcar_kernel<<<(M + block - 1) / block, block>>>(out.data(), M);
        cudaDeviceSynchronize();
        return out;
    }
    if (window == "tukey" || window.rfind("tukey:", 0) == 0) {
        float alpha = 0.25f;
        if (window.rfind("tukey:", 0) == 0) {
            alpha = std::stof(window.substr(6));
            if (alpha < 0.0f || alpha > 1.0f) {
                throw std::invalid_argument("Unsupported window: " + window);
            }
        }
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
        const int block = 256;
        fill_tukey_kernel<<<(M + block - 1) / block, block>>>(out.data(), M, alpha);
        cudaDeviceSynchronize();
        return out;
    }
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
    if (window.rfind("kaiser:", 0) == 0) {
        return cusignal::gpu::windows::kaiser(M, std::stof(window.substr(7)));
    }
    throw std::invalid_argument("Unsupported window: " + window);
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

__global__ void copy_freq_subset_kernel(
    GpuComplex* out,
    const GpuComplex* in,
    int num_segments,
    int nfft,
    int num_freqs)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    int seg = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg < num_segments && f < num_freqs) {
        out[seg * num_freqs + f] = in[seg * nfft + f];
    }
}

__global__ void psd_from_zxx_kernel(
    float* out,
    const GpuComplex* in,
    int total,
    float scale,
    bool onesided,
    int nfft,
    int num_times,
    int num_freqs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int freq_idx = idx / num_times;
        float power = in[idx].real() * in[idx].real() + in[idx].imag() * in[idx].imag();
        power *= scale;
        if (onesided && freq_idx > 0 && !(nfft % 2 == 0 && freq_idx == num_freqs - 1)) {
            power *= 2.0f;
        }
        out[idx] = power;
    }
}

__global__ void build_windowed_segments_kernel(
    float* segments,
    const float* signal,
    const float* window,
    int signal_len,
    int nperseg,
    int nstep,
    int nfft,
    int num_segments,
    int detrend_mode)
{
    int fft_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg >= num_segments || fft_idx >= nfft) {
        return;
    }

    float value = 0.0f;
    if (fft_idx < nperseg) {
        const int start = seg * nstep;
        const int source_idx = start + fft_idx;
        const int valid_count = min(nperseg, max(0, signal_len - start));
        if (source_idx < signal_len) {
            value = signal[source_idx];
        }

        if (detrend_mode == 1 && valid_count > 0) {
            float sum = 0.0f;
            for (int i = 0; i < valid_count; ++i) {
                sum += signal[start + i];
            }
            value -= sum / static_cast<float>(valid_count);
        } else if (detrend_mode == 2 && valid_count > 1) {
            const float N = static_cast<float>(valid_count);
            float sum_x = 0.0f;
            float sum_y = 0.0f;
            float sum_xx = 0.0f;
            float sum_xy = 0.0f;
            for (int i = 0; i < valid_count; ++i) {
                const float x_pos = static_cast<float>(i) / N;
                const float y_val = signal[start + i];
                sum_x += x_pos;
                sum_y += y_val;
                sum_xx += x_pos * x_pos;
                sum_xy += x_pos * y_val;
            }
            const float denom = N * sum_xx - sum_x * sum_x;
            if (fabsf(denom) > 1e-12f) {
                const float m = (N * sum_xy - sum_x * sum_y) / denom;
                const float c = (sum_y * sum_xx - sum_x * sum_xy) / denom;
                value -= m * (static_cast<float>(fft_idx) / N) + c;
            } else {
                value -= sum_y / N;
            }
        } else if (detrend_mode == 2 && valid_count == 1) {
            value = 0.0f;
        }

        value *= window[fft_idx];
    }

    segments[seg * nfft + fft_idx] = value;
}

__global__ void build_windowed_segments_complex_kernel(
    GpuComplex* segments,
    const float* signal,
    const float* window,
    int signal_len,
    int nperseg,
    int nstep,
    int nfft,
    int num_segments,
    int detrend_mode)
{
    int fft_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg >= num_segments || fft_idx >= nfft) {
        return;
    }
    float value = 0.0f;
    if (fft_idx < nperseg) {
        const int start = seg * nstep;
        const int source_idx = start + fft_idx;
        const int valid_count = min(nperseg, max(0, signal_len - start));
        if (source_idx < signal_len) {
            value = signal[source_idx];
        }
        if (detrend_mode == 1 && valid_count > 0) {
            float sum = 0.0f;
            for (int i = 0; i < valid_count; ++i) {
                sum += signal[start + i];
            }
            value -= sum / static_cast<float>(valid_count);
        } else if (detrend_mode == 2 && valid_count > 1) {
            const float N = static_cast<float>(valid_count);
            float sum_x = 0.0f;
            float sum_y = 0.0f;
            float sum_xx = 0.0f;
            float sum_xy = 0.0f;
            for (int i = 0; i < valid_count; ++i) {
                const float x_pos = static_cast<float>(i) / N;
                const float y_val = signal[start + i];
                sum_x += x_pos;
                sum_y += y_val;
                sum_xx += x_pos * x_pos;
                sum_xy += x_pos * y_val;
            }
            const float denom = N * sum_xx - sum_x * sum_x;
            if (fabsf(denom) > 1e-12f) {
                const float m = (N * sum_xy - sum_x * sum_y) / denom;
                const float c = (sum_y * sum_xx - sum_x * sum_xy) / denom;
                value -= m * (static_cast<float>(fft_idx) / N) + c;
            } else {
                value -= sum_y / N;
            }
        } else if (detrend_mode == 2 && valid_count == 1) {
            value = 0.0f;
        }
        value *= window[fft_idx];
    }
    segments[seg * nfft + fft_idx] = GpuComplex(value, 0.0f);
}

__global__ void spectrogram_mode_kernel(
    float* out,
    const GpuComplex* zxx,
    int total,
    int mode_id)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const float real = zxx[idx].real();
    const float imag = zxx[idx].imag();
    if (mode_id == 0) {
        out[idx] = sqrtf(real * real + imag * imag);
    } else {
        out[idx] = atan2f(imag, real);
    }
}

__global__ void prepare_stft_signal_kernel(
    float* out,
    const float* in,
    int input_len,
    int output_len,
    int pad,
    int boundary_mode)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_len) {
        return;
    }
    const int source_idx = idx - pad;
    float value = 0.0f;
    if (source_idx >= 0 && source_idx < input_len) {
        value = in[source_idx];
    } else if (boundary_mode == 2 && input_len > 0) {
        value = (source_idx < 0) ? in[0] : in[input_len - 1];
    }
    out[idx] = value;
}

__global__ void unwrap_phase_rows_kernel(float* phase, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const int base = row * cols;
    float prev_unwrapped = phase[base];
    float prev_raw = phase[base];
    for (int c = 1; c < cols; ++c) {
        const float raw = phase[base + c];
        const float delta = raw - prev_raw;
        float wrapped = fmodf(delta + static_cast<float>(M_PI), 2.0f * static_cast<float>(M_PI));
        if (wrapped < 0.0f) {
            wrapped += 2.0f * static_cast<float>(M_PI);
        }
        wrapped -= static_cast<float>(M_PI);
        if (wrapped == -static_cast<float>(M_PI) && delta > 0.0f) {
            wrapped = static_cast<float>(M_PI);
        }
        const float correction = (fabsf(delta) < static_cast<float>(M_PI)) ? 0.0f : (wrapped - delta);
        prev_unwrapped += delta + correction;
        phase[base + c] = prev_unwrapped;
        prev_raw = raw;
    }
}

__global__ void direct_stft_matrix_kernel(
    GpuComplex* out,
    const float* signal,
    const float* window,
    int signal_len,
    int nperseg,
    int nstep,
    int nfft,
    int num_segments,
    int num_freqs,
    int detrend_mode)
{
    const int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx >= num_segments || freq_idx >= num_freqs) {
        return;
    }

    const int start = seg_idx * nstep;
    const int count = nperseg;

    float mean = 0.0f;
    float slope = 0.0f;
    float intercept = 0.0f;
    if (detrend_mode == 1 && count > 0) {
        for (int i = 0; i < count; ++i) {
            const float value = (start + i < signal_len) ? signal[start + i] : 0.0f;
            mean += value;
        }
        mean /= static_cast<float>(count);
    } else if (detrend_mode == 2 && count > 1) {
        const float N = static_cast<float>(count);
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_xx = 0.0f;
        float sum_xy = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float x_pos = static_cast<float>(i) / N;
            const float y_val = (start + i < signal_len) ? signal[start + i] : 0.0f;
            sum_x += x_pos;
            sum_y += y_val;
            sum_xx += x_pos * x_pos;
            sum_xy += x_pos * y_val;
        }
        const float denom = N * sum_xx - sum_x * sum_x;
        if (fabsf(denom) > 1e-12f) {
            slope = (N * sum_xy - sum_x * sum_y) / denom;
            intercept = (sum_y * sum_xx - sum_x * sum_xy) / denom;
        } else {
            mean = sum_y / N;
            detrend_mode = 1;
        }
    }

    float acc_real = 0.0f;
    float acc_imag = 0.0f;
    const float sign = -1.0f;
    for (int n = 0; n < nperseg; ++n) {
        float value = 0.0f;
        if (start + n < signal_len) {
            value = signal[start + n];
        }
        if (detrend_mode == 1 && count > 0) {
            value -= mean;
        } else if (detrend_mode == 2 && count > 1) {
            value -= slope * (static_cast<float>(n) / static_cast<float>(count)) + intercept;
        } else if (detrend_mode == 2 && count == 1) {
            value = 0.0f;
        }
        value *= window[n];
        const float angle =
            sign * 2.0f * static_cast<float>(M_PI) * static_cast<float>(freq_idx) * static_cast<float>(n) /
            static_cast<float>(nfft);
        acc_real += value * cosf(angle);
        acc_imag += value * sinf(angle);
    }
    out[freq_idx * num_segments + seg_idx] = GpuComplex(acc_real, acc_imag);
}

// ==========================================
// 函数 1: spectrogram
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::gpu::spectral::SpectrogramData>
spectrogram(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& mode) {
    const auto& input_shape = x.shape();
    const int resolved_axis = normalize_signal_axis(input_shape, axis, "spectrogram");
    if (input_shape.size() > 1) {
        const auto batch_shape = shape_without_axis(input_shape, resolved_axis);
        const size_t batch = product(batch_shape);
        std::vector<float> host_values(x.size(), 0.0f);
        x.to_host(host_values);
        cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{0});
        cusignal::core::DeviceArray<float> times(std::vector<size_t>{0});
        std::vector<float> batched_real;
        std::vector<GpuComplex> batched_complex;
        bool is_complex = false;
        auto strides = std::vector<size_t>(input_shape.size(), 1);
        size_t stride = 1;
        for (size_t i = input_shape.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= input_shape[i];
        }
        size_t num_freqs = 0;
        size_t num_times = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto batch_coords = unravel_index(batch_index, batch_shape);
            const size_t axis_len = input_shape[static_cast<size_t>(resolved_axis)];
            std::vector<float> signal(axis_len, 0.0f);
            for (size_t i = 0, batch_dim = 0; i < axis_len; ++i) {
                size_t linear = 0;
                batch_dim = 0;
                for (size_t dim = 0; dim < input_shape.size(); ++dim) {
                    const size_t coord =
                        (static_cast<int>(dim) == resolved_axis) ? i : batch_coords[batch_dim++];
                    linear += coord * strides[dim];
                }
                signal[i] = host_values[linear];
            }
            auto signal_dev = to_device_array_1d(signal);
            auto [local_freqs, local_times, local_variant] = spectrogram(
                signal_dev, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, -1, mode);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                times = std::move(local_times);
                num_freqs = freqs.size();
                num_times = times.size();
                is_complex = std::holds_alternative<cusignal::core::DeviceArray<GpuComplex>>(local_variant);
                if (is_complex) {
                    batched_complex.resize(batch * num_freqs * num_times, GpuComplex(0.0f, 0.0f));
                } else {
                    batched_real.resize(batch * num_freqs * num_times, 0.0f);
                }
            }
            if (is_complex) {
                std::vector<GpuComplex> local(std::get<cusignal::core::DeviceArray<GpuComplex>>(local_variant).size());
                std::get<cusignal::core::DeviceArray<GpuComplex>>(local_variant).to_host(local);
                std::copy(local.begin(), local.end(),
                          batched_complex.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
            } else {
                std::vector<float> local(std::get<cusignal::core::DeviceArray<float>>(local_variant).size());
                std::get<cusignal::core::DeviceArray<float>>(local_variant).to_host(local);
                std::copy(local.begin(), local.end(),
                          batched_real.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
            }
        }
        if (is_complex) {
            return std::make_tuple(
                std::move(freqs),
                std::move(times),
                cusignal::gpu::spectral::SpectrogramData{to_device_array_nd(
                    batched_complex, append_dims(batch_shape, {num_freqs, num_times}))});
        }
        return std::make_tuple(
            std::move(freqs),
            std::move(times),
            cusignal::gpu::spectral::SpectrogramData{to_device_array_nd(
                batched_real, append_dims(batch_shape, {num_freqs, num_times}))});
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("spectrogram: fs must be > 0");
    }
    (void)parse_detrend_mode(detrend, "spectrogram");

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
        if (mode == "phase") {
            const int step = resolved_nperseg - resolved_noverlap;
            const int nstep = step;
            const int pad = 0;
            const int boundary_mode = 0;
            int signal_len = static_cast<int>(x.size()) + 2 * pad;
            cusignal::core::DeviceArray<float> prepared_signal(std::vector<size_t>{static_cast<size_t>(signal_len)});
            prepare_stft_signal_kernel<<<(signal_len + 255) / 256, 256>>>(
                prepared_signal.data(),
                x.data(),
                static_cast<int>(x.size()),
                signal_len,
                pad,
                boundary_mode);
            cudaDeviceSynchronize();
            const int num_segments = compute_num_segments(signal_len, resolved_nperseg, nstep);
            const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;
            auto phase_window = get_window_array(window, resolved_nperseg);
            cusignal::core::DeviceArray<GpuComplex> phase_zxx(
                std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});
            dim3 phase_block(16, 16);
            dim3 phase_grid((num_freqs + phase_block.x - 1) / phase_block.x,
                            (num_segments + phase_block.y - 1) / phase_block.y);
            direct_stft_matrix_kernel<<<phase_grid, phase_block>>>(
                phase_zxx.data(),
                prepared_signal.data(),
                phase_window.data(),
                signal_len,
                resolved_nperseg,
                nstep,
                resolved_nfft,
                num_segments,
                num_freqs,
                static_cast<int>(parse_detrend_mode(detrend, "spectrogram")));
            cudaDeviceSynchronize();
            std::vector<GpuComplex> host_zxx(phase_zxx.size(), GpuComplex(0.0f, 0.0f));
            phase_zxx.to_host(host_zxx);
            std::vector<float> phase(host_zxx.size(), 0.0f);
            for (size_t i = 0; i < host_zxx.size(); ++i) {
                phase[i] = std::atan2(host_zxx[i].imag(), host_zxx[i].real());
            }
            phase = unwrap_phase_rows_host(
                phase,
                phase_zxx.shape().empty() ? 0 : phase_zxx.shape()[0],
                phase_zxx.shape().size() > 1 ? phase_zxx.shape()[1] : 0);
            cusignal::core::DeviceArray<float> transformed(phase_zxx.shape());
            transformed.to_device(phase);
            return std::make_tuple(
                std::move(freqs),
                std::move(times),
                cusignal::gpu::spectral::SpectrogramData{std::move(transformed)});
        }
        cusignal::core::DeviceArray<float> transformed(zxx.shape());
        const int total = static_cast<int>(zxx.size());
        const int block = 256;
        spectrogram_mode_kernel<<<(total + block - 1) / block, block>>>(
            transformed.data(), zxx.data(), total, mode == "magnitude" ? 0 : 1);
        cudaDeviceSynchronize();
        return std::make_tuple(std::move(freqs), std::move(times), std::move(transformed));
    }
    auto [freqs, times, zxx] = stft(
        x, fs, window, resolved_nperseg, resolved_noverlap, resolved_nfft, detrend, return_onesided, "none", false, -1);
    auto win = get_window_array(window, resolved_nperseg);
    auto [win_energy, win_sum_sq] = compute_window_stats(win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("spectrogram invalid window statistics");
    }
    cusignal::core::DeviceArray<float> transformed(zxx.shape());
    const int total = static_cast<int>(zxx.size());
    const float scale_factor = (scaling == "density") ? (1.0f / (fs * win_energy)) : (1.0f / win_sum_sq);
    psd_from_zxx_kernel<<<(total + 255) / 256, 256>>>(
        transformed.data(), zxx.data(), total, scale_factor, return_onesided, resolved_nfft,
        static_cast<int>(times.size()), static_cast<int>(freqs.size()));
    cudaDeviceSynchronize();
    return std::make_tuple(std::move(freqs), std::move(times), cusignal::gpu::spectral::SpectrogramData{std::move(transformed)});
}

// ==========================================
// 函数 2: stft
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<GpuComplex>>
stft(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& boundary, bool padded, int axis) {
    const auto& input_shape = x.shape();
    const int resolved_axis = normalize_signal_axis(input_shape, axis, "stft");
    if (input_shape.size() > 1) {
        const auto batch_shape = shape_without_axis(input_shape, resolved_axis);
        const size_t batch = product(batch_shape);
        std::vector<float> host_values(x.size(), 0.0f);
        x.to_host(host_values);
        cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{0});
        cusignal::core::DeviceArray<float> times(std::vector<size_t>{0});
        std::vector<GpuComplex> batched_zxx;
        size_t num_freqs = 0;
        size_t num_times = 0;
        auto strides = std::vector<size_t>(input_shape.size(), 1);
        size_t stride = 1;
        for (size_t i = input_shape.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= input_shape[i];
        }
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto batch_coords = unravel_index(batch_index, batch_shape);
            const size_t axis_len = input_shape[static_cast<size_t>(resolved_axis)];
            std::vector<float> signal(axis_len, 0.0f);
            for (size_t i = 0, batch_dim = 0; i < axis_len; ++i) {
                size_t linear = 0;
                batch_dim = 0;
                for (size_t dim = 0; dim < input_shape.size(); ++dim) {
                    const size_t coord =
                        (static_cast<int>(dim) == resolved_axis) ? i : batch_coords[batch_dim++];
                    linear += coord * strides[dim];
                }
                signal[i] = host_values[linear];
            }
            auto signal_dev = to_device_array_1d(signal);
            auto [local_freqs, local_times, local_zxx] = stft(
                signal_dev, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, boundary, padded, -1);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                times = std::move(local_times);
                num_freqs = freqs.size();
                num_times = times.size();
                batched_zxx.resize(batch * num_freqs * num_times, GpuComplex(0.0f, 0.0f));
            }
            std::vector<GpuComplex> local_values(local_zxx.size());
            local_zxx.to_host(local_values);
            std::copy(
                local_values.begin(),
                local_values.end(),
                batched_zxx.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs * num_times));
        }
        return std::make_tuple(
            std::move(freqs),
            std::move(times),
            to_device_array_nd(batched_zxx, append_dims(batch_shape, {num_freqs, num_times})));
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("stft: fs must be > 0.");
    }
    const auto detrend_mode = parse_detrend_mode(detrend, "stft");

    if (x.size() <= 0) {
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
    if (boundary != "zeros" && boundary != "constant" && boundary != "none") {
        throw std::invalid_argument("stft boundary must be 'zeros', 'constant', or 'none'");
    }

    const int nstep = resolved_nperseg - resolved_noverlap;
    int pad = 0;
    int boundary_mode = 0;
    if (boundary == "zeros") {
        pad = resolved_nperseg / 2;
        boundary_mode = 1;
    } else if (boundary == "constant") {
        pad = resolved_nperseg / 2;
        boundary_mode = 2;
    }
    int signal_len = static_cast<int>(x.size()) + 2 * pad;
    if (padded) {
        if (signal_len <= resolved_nperseg) {
            signal_len = resolved_nperseg;
        } else {
            const int rem = (signal_len - resolved_nperseg) % nstep;
            if (rem != 0) {
                signal_len += (nstep - rem);
            }
        }
    }
    cusignal::core::DeviceArray<float> prepared_signal(std::vector<size_t>{static_cast<size_t>(signal_len)});
    prepare_stft_signal_kernel<<<(signal_len + 255) / 256, 256>>>(
        prepared_signal.data(),
        x.data(),
        static_cast<int>(x.size()),
        signal_len,
        pad,
        boundary_mode);
    cudaDeviceSynchronize();
    const int num_segments = compute_num_segments(signal_len, resolved_nperseg, nstep);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = get_window_array(window, resolved_nperseg);
    cusignal::core::DeviceArray<GpuComplex> batched_segments(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});
    dim3 segment_block(32, 8);
    dim3 segment_grid((resolved_nfft + segment_block.x - 1) / segment_block.x,
                      (num_segments + segment_block.y - 1) / segment_block.y);
    build_windowed_segments_complex_kernel<<<segment_grid, segment_block>>>(
        batched_segments.data(),
        prepared_signal.data(),
        win.data(),
        signal_len,
        resolved_nperseg,
        nstep,
        resolved_nfft,
        num_segments,
        static_cast<int>(detrend_mode));
    cudaDeviceSynchronize();

    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{static_cast<size_t>(num_freqs)});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{static_cast<size_t>(num_segments)});
    int block_1d = 256;
    fill_freqs_kernel<<<(num_freqs + block_1d - 1) / block_1d, block_1d>>>(
        freqs.data(), num_freqs, fs, resolved_nfft, return_onesided);
    fill_times_kernel<<<(num_segments + block_1d - 1) / block_1d, block_1d>>>(
        t.data(), num_segments, nstep, resolved_nperseg, fs);

    cusignal::core::DeviceArray<GpuComplex> fft_segment_major_full(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});
    cufftHandle plan;
    int rank = 1;
    int dims[] = {resolved_nfft};
    int embed[] = {resolved_nfft};
    cufftPlanMany(&plan, rank, dims, embed, 1, resolved_nfft, embed, 1, resolved_nfft, CUFFT_C2C, num_segments);
    cufftExecC2C(
        plan,
        reinterpret_cast<cufftComplex*>(batched_segments.data()),
        reinterpret_cast<cufftComplex*>(fft_segment_major_full.data()),
        CUFFT_FORWARD);
    cudaDeviceSynchronize();
    cufftDestroy(plan);

    cusignal::core::DeviceArray<GpuComplex> fft_segment_major(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(num_freqs)});
    dim3 copy_block(32, 8);
    dim3 copy_grid((num_freqs + copy_block.x - 1) / copy_block.x,
                   (num_segments + copy_block.y - 1) / copy_block.y);
    copy_freq_subset_kernel<<<copy_grid, copy_block>>>(
        fft_segment_major.data(), fft_segment_major_full.data(), num_segments, resolved_nfft, num_freqs);
    cudaDeviceSynchronize();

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

// ==========================================
// 函数 3: csd
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<GpuComplex>>
csd(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average) {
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
        std::vector<float> hx(x.size(), 0.0f);
        std::vector<float> hy(y.size(), 0.0f);
        x.to_host(hx);
        y.to_host(hy);
        auto strides = std::vector<size_t>(shape_x.size(), 1);
        size_t stride = 1;
        for (size_t i = shape_x.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= shape_x[i];
        }
        cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{0});
        std::vector<GpuComplex> batched;
        size_t num_freqs = 0;
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto batch_coords = unravel_index(batch_index, batch_shape);
            const size_t axis_len = shape_x[static_cast<size_t>(resolved_axis)];
            std::vector<float> sx(axis_len, 0.0f), sy(axis_len, 0.0f);
            for (size_t i = 0, batch_dim = 0; i < axis_len; ++i) {
                size_t linear = 0;
                batch_dim = 0;
                for (size_t dim = 0; dim < shape_x.size(); ++dim) {
                    const size_t coord =
                        (static_cast<int>(dim) == resolved_axis) ? i : batch_coords[batch_dim++];
                    linear += coord * strides[dim];
                }
                sx[i] = hx[linear];
                sy[i] = hy[linear];
            }
            auto dx = to_device_array_1d(sx);
            auto dy = to_device_array_1d(sy);
            auto [local_freqs, local_vals] = csd(dx, dy, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, -1, average);
            if (batch_index == 0) {
                freqs = std::move(local_freqs);
                num_freqs = freqs.size();
                batched.resize(batch * num_freqs, GpuComplex(0.0f, 0.0f));
            }
            std::vector<GpuComplex> local(local_vals.size());
            local_vals.to_host(local);
            std::copy(local.begin(), local.end(), batched.begin() + static_cast<std::ptrdiff_t>(batch_index * num_freqs));
        }
        return std::make_tuple(std::move(freqs), to_device_array_nd(batched, append_dims(batch_shape, {num_freqs})));
    }
    if (average != "mean" && average != "median") {
        throw std::invalid_argument("Only average='mean' and average='median' are supported.");
    }
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("csd requires fs > 0");
    }
    (void)parse_detrend_mode(detrend, "csd");
    const cusignal::core::DeviceArray<float>* x_padded = &x;
    const cusignal::core::DeviceArray<float>* y_padded = &y;
    cusignal::core::DeviceArray<float> x_padded_storage(std::vector<size_t>{0});
    cusignal::core::DeviceArray<float> y_padded_storage(std::vector<size_t>{0});
    if (x.size() != y.size()) {
        std::vector<float> xv(x.size(), 0.0f);
        std::vector<float> yv(y.size(), 0.0f);
        x.to_host(xv);
        y.to_host(yv);
        const size_t target_len = std::max(x.size(), y.size());
        xv.resize(target_len, 0.0f);
        yv.resize(target_len, 0.0f);
        x_padded_storage = to_device_array_1d(xv);
        y_padded_storage = to_device_array_1d(yv);
        x_padded = &x_padded_storage;
        y_padded = &y_padded_storage;
    }
    auto [freqs, tx, zxx_x] = stft(*x_padded, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, "zeros", true, -1);
    auto [_, ty, zxx_y] = stft(*y_padded, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, "zeros", true, -1);
    (void)tx;
    (void)ty;
    std::vector<GpuComplex> hxv(zxx_x.size());
    std::vector<GpuComplex> hyv(zxx_y.size());
    zxx_x.to_host(hxv);
    zxx_y.to_host(hyv);
    const size_t num_freqs = zxx_x.shape()[0];
    const size_t num_segments = std::min(zxx_x.shape()[1], zxx_y.shape()[1]);
    auto win = get_window_array(window, (nperseg > 0) ? nperseg : 256);
    auto [win_energy, win_sum_sq] = compute_window_stats(win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("csd invalid window statistics");
    }
    const int resolved_nfft = (nfft > 0) ? nfft : ((nperseg > 0) ? nperseg : 256);
    const float med_bias = median_bias(static_cast<int>(num_segments));
    std::vector<GpuComplex> out(num_freqs, GpuComplex(0.0f, 0.0f));
    for (size_t f = 0; f < num_freqs; ++f) {
        float real_acc = 0.0f;
        float imag_acc = 0.0f;
        if (average == "mean") {
            for (size_t s = 0; s < num_segments; ++s) {
                const auto& xv = hxv[f * zxx_x.shape()[1] + s];
                const auto& yv = hyv[f * zxx_y.shape()[1] + s];
                real_acc += xv.real() * yv.real() + xv.imag() * yv.imag();
                imag_acc += xv.imag() * yv.real() - xv.real() * yv.imag();
            }
            real_acc /= static_cast<float>(num_segments);
            imag_acc /= static_cast<float>(num_segments);
        } else {
            std::vector<float> re(num_segments, 0.0f), im(num_segments, 0.0f);
            for (size_t s = 0; s < num_segments; ++s) {
                const auto& xv = hxv[f * zxx_x.shape()[1] + s];
                const auto& yv = hyv[f * zxx_y.shape()[1] + s];
                re[s] = xv.real() * yv.real() + xv.imag() * yv.imag();
                im[s] = xv.imag() * yv.real() - xv.real() * yv.imag();
            }
            auto median_host = [](std::vector<float> values) {
                const size_t mid = values.size() / 2;
                std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
                const float hi = values[mid];
                if (values.size() % 2 == 1) return hi;
                std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid - 1), values.begin() + static_cast<std::ptrdiff_t>(mid));
                return 0.5f * (values[mid - 1] + hi);
            };
            real_acc = median_host(re);
            imag_acc = median_host(im);
            if (med_bias > 1e-8f) {
                real_acc /= med_bias;
                imag_acc /= med_bias;
            }
        }
        float scale_factor = 1.0f / (fs * win_energy);
        if (scaling == "spectrum") {
            scale_factor = 1.0f / win_sum_sq;
        } else if (scaling != "density") {
            throw std::invalid_argument("csd scaling must be 'density' or 'spectrum'");
        }
        real_acc *= scale_factor;
        imag_acc *= scale_factor;
        if (return_onesided && f > 0) {
            const bool is_nyquist = (resolved_nfft % 2 == 0) && (f == num_freqs - 1);
            if (!is_nyquist) {
                real_acc *= 2.0f;
                imag_acc *= 2.0f;
            }
        }
        out[f] = GpuComplex(real_acc, imag_acc);
    }
    return std::make_tuple(std::move(freqs), to_device_array_1d(out));
}

// ==========================================
// 函数 4: istft (非零重叠相加 NOLA)
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>>
istft(const cusignal::core::DeviceArray<GpuComplex>& Zxx, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool input_onesided, bool boundary, int time_axis, int freq_axis) {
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
        std::vector<GpuComplex> host_values(Zxx.size());
        Zxx.to_host(host_values);
        cusignal::core::DeviceArray<float> t(std::vector<size_t>{0});
        std::vector<float> batched_signal;
        size_t final_length = 0;
        auto strides = std::vector<size_t>(shape.size(), 1);
        size_t stride = 1;
        for (size_t i = shape.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= shape[i];
        }
        const size_t num_freqs = shape[static_cast<size_t>(resolved_freq_axis)];
        const size_t num_times = shape[static_cast<size_t>(resolved_time_axis)];
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            const auto batch_coords = unravel_index(batch_index, batch_shape);
            std::vector<GpuComplex> slice(num_freqs * num_times, GpuComplex(0.0f, 0.0f));
            for (size_t f = 0; f < num_freqs; ++f) {
                for (size_t tt = 0; tt < num_times; ++tt) {
                    size_t linear = 0;
                    size_t batch_dim = 0;
                    for (size_t dim = 0; dim < shape.size(); ++dim) {
                        size_t coord = 0;
                        if (static_cast<int>(dim) == resolved_freq_axis) coord = f;
                        else if (static_cast<int>(dim) == resolved_time_axis) coord = tt;
                        else coord = batch_coords[batch_dim++];
                        linear += coord * strides[dim];
                    }
                    slice[f * num_times + tt] = host_values[linear];
                }
            }
            auto slice_dev = to_device_array_nd(slice, std::vector<size_t>{num_freqs, num_times});
            auto [local_t, local_x] = istft(slice_dev, fs, window, nperseg, noverlap, nfft, input_onesided, boundary, 1, 0);
            if (batch_index == 0) {
                t = std::move(local_t);
                final_length = t.size();
                batched_signal.resize(batch * final_length, 0.0f);
            }
            std::vector<float> local_values(local_x.size());
            local_x.to_host(local_values);
            std::copy(local_values.begin(), local_values.end(),
                      batched_signal.begin() + static_cast<std::ptrdiff_t>(batch_index * final_length));
        }
        return std::make_tuple(std::move(t), to_device_array_nd(batched_signal, append_dims(batch_shape, {final_length})));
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
    std::vector<GpuComplex> host_values(Zxx.size());
    Zxx.to_host(host_values);
    int rows = static_cast<int>(shape[0]);
    int cols = static_cast<int>(shape[1]);
    if (resolved_time_axis == 0 && resolved_freq_axis == 1) {
        std::vector<GpuComplex> transposed(host_values.size(), GpuComplex(0.0f, 0.0f));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                transposed[c * rows + r] = host_values[r * cols + c];
            }
        }
        auto transposed_dev = to_device_array_nd(transposed, std::vector<size_t>{static_cast<size_t>(cols), static_cast<size_t>(rows)});
        return istft(transposed_dev, fs, window, nperseg, noverlap, nfft, input_onesided, boundary, 1, 0);
    }
    if (!(resolved_time_axis == 1 && resolved_freq_axis == 0)) {
        throw std::invalid_argument("istft requires a valid permutation of (time_axis, freq_axis)");
    }
    const int num_freqs = rows;
    const int num_segments = cols;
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
    auto win = get_window_array(window, resolved_nperseg);
    std::vector<float> win_host(win.size());
    win.to_host(win_host);
    std::vector<float> signal(static_cast<size_t>(output_length), 0.0f);
    std::vector<float> norm(static_cast<size_t>(output_length), 0.0f);
    for (int seg = 0; seg < num_segments; ++seg) {
        std::vector<GpuComplex> full_fft(static_cast<size_t>(resolved_nfft), GpuComplex(0.0f, 0.0f));
        for (int f = 0; f < num_freqs; ++f) {
            full_fft[static_cast<size_t>(f)] = host_values[static_cast<size_t>(f * num_segments + seg)];
        }
        if (input_onesided) {
            for (int f = 1; f < num_freqs - (resolved_nfft % 2 == 0 ? 1 : 0); ++f) {
                const auto& v = full_fft[static_cast<size_t>(f)];
                full_fft[static_cast<size_t>(resolved_nfft - f)] = GpuComplex(v.real(), -v.imag());
            }
        }
        auto full_fft_dev = to_device_array_1d(full_fft);
        cufftHandle plan;
        cufftPlan1d(&plan, resolved_nfft, CUFFT_C2C, 1);
        cufftExecC2C(plan,
            reinterpret_cast<cufftComplex*>(full_fft_dev.data()),
            reinterpret_cast<cufftComplex*>(full_fft_dev.data()),
            CUFFT_INVERSE);
        cudaDeviceSynchronize();
        cufftDestroy(plan);
        std::vector<GpuComplex> time_seg(full_fft_dev.size());
        full_fft_dev.to_host(time_seg);
        const int start = seg * step;
        for (int i = 0; i < resolved_nperseg; ++i) {
            signal[static_cast<size_t>(start + i)] += (time_seg[static_cast<size_t>(i)].real() / static_cast<float>(resolved_nfft)) * win_host[static_cast<size_t>(i)];
            norm[static_cast<size_t>(start + i)] += win_host[static_cast<size_t>(i)] * win_host[static_cast<size_t>(i)];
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
    return std::make_tuple(to_device_array_1d(times), to_device_array_1d(final_signal));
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
    std::vector<float> x_host(x.size()), y_host(y.size()), freqs_host(freqs.size());
    x.to_host(x_host);
    y.to_host(y_host);
    freqs.to_host(freqs_host);
    float mean = 0.0f;
    if (precenter) {
        for (float v : y_host) {
            mean += v;
        }
        mean /= static_cast<float>(y_host.size());
    }
    for (float& v : y_host) {
        v -= mean;
    }
    float y_dot = 1.0f;
    if (normalize) {
        y_dot = 0.0f;
        for (float v : y_host) {
            y_dot += v * v;
        }
        if (y_dot <= 1e-12f) {
            y_dot = 1.0f;
        }
    }
    auto centered_y = to_device_array_1d(y_host);
    int Nfreqs = freqs.size();
    cusignal::core::DeviceArray<float> pgram(std::vector<size_t>{(size_t)Nfreqs});
    int blockSize = 256;
    lombscargle_kernel<<<(Nfreqs + blockSize - 1) / blockSize, blockSize>>>(
        pgram.data(), x.data(), centered_y.data(), freqs.data(), y_dot, x.size(), Nfreqs, normalize);
    cudaDeviceSynchronize();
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
