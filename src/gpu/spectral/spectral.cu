#include "cusignal/gpu/spectral.h"
#include "cusignal/gpu/windows.h"
#include <cufft.h>
#include <cmath>
#include <complex>
#include <vector>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace spectral {

namespace {

using HostComplex = std::complex<float>;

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

std::vector<float> build_window_host(const std::string& window, int M)
{
    std::vector<float> host(static_cast<size_t>(M), 1.0f);
    if (M <= 1) {
        return host;
    }
    if (window == "boxcar" || window.empty()) {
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
    } else if (!boundary.empty() && boundary != "none") {
        throw std::invalid_argument("stft: boundary must be 'zeros' or 'none'.");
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

int compute_num_segments(int Nx, int nperseg, int step)
{
    return (Nx <= nperseg) ? 1 : (1 + (Nx - nperseg) / step);
}

void apply_constant_detrend_segments_host(
    std::vector<float>& segments,
    int num_segments,
    int nperseg,
    int nfft)
{
    for (int seg = 0; seg < num_segments; ++seg) {
        float mean = 0.0f;
        for (int i = 0; i < nperseg; ++i) {
            mean += segments[static_cast<size_t>(seg * nfft + i)];
        }
        mean /= static_cast<float>(nperseg);
        for (int i = 0; i < nperseg; ++i) {
            segments[static_cast<size_t>(seg * nfft + i)] -= mean;
        }
    }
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
    if (window == "triang") {
        return cusignal::gpu::windows::triang(M);
    }
    const auto host = build_window_host(window, M);
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
    out.to_device(host);
    return out;
}

} // namespace

// ==========================================
// 公共 Kernel：滑窗与加窗 (用于 spectrogram/stft/csd)
// ==========================================
__global__ void window_stride_kernel(float* out_batched, const float* in_x, const float* win, int Nx, int nperseg, int nstep, int nfft, int num_segments) {
    int time_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx < num_segments && time_idx < nfft) {
        float val = 0.0f;
        if (time_idx < nperseg) {
            int signal_idx = seg_idx * nstep + time_idx;
            if (signal_idx < Nx) val = in_x[signal_idx] * win[time_idx];
        }
        out_batched[seg_idx * nfft + time_idx] = val;
    }
}

// 公共 Kernel：计算 PSD 功率缩放 (用于 spectrogram)
__global__ void psd_scale_kernel(float* out_psd, const thrust::complex<float>* in_fft, int num_segments, int num_freqs, float scale_factor, bool onesided, int nfft) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int seg_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (seg_idx < num_segments && freq_idx < num_freqs) {
        int flat_idx = seg_idx * num_freqs + freq_idx;
        thrust::complex<float> val = in_fft[flat_idx];
        float power = val.real() * val.real() + val.imag() * val.imag();
        power *= scale_factor;
        if (onesided && freq_idx > 0 && !(nfft % 2 == 0 && freq_idx == num_freqs - 1)) {
            power *= 2.0f;
        }
        out_psd[flat_idx] = power;
    }
}

// 公共 Kernel：CSD 复数交叉乘积与平均 (用于 csd)
__global__ void csd_cross_average_kernel(thrust::complex<float>* Pxy, const thrust::complex<float>* Zxx_x, const thrust::complex<float>* Zxx_y, int num_freqs, int num_segments, float scale_factor) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (freq_idx < num_freqs) {
        float sum_r = 0.0f, sum_i = 0.0f;
        for (int i = 0; i < num_segments; ++i) {
            thrust::complex<float> x_val = Zxx_x[i * num_freqs + freq_idx];
            thrust::complex<float> y_val = Zxx_y[i * num_freqs + freq_idx];
            // 计算 cross spectrum: x * conj(y)
            float r = x_val.real() * y_val.real() + x_val.imag() * y_val.imag();
            float i_val = x_val.imag() * y_val.real() - x_val.real() * y_val.imag();
            sum_r += r; sum_i += i_val;
        }
        Pxy[freq_idx] = thrust::complex<float>(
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
    thrust::complex<float>* out,
    const thrust::complex<float>* in,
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
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>>
spectrogram(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& mode) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D spectrogram is supported.");
    }
    if (mode != "psd") {
        throw std::invalid_argument("Only mode='psd' is supported.");
    }
    if (detrend != "constant" && detrend != "none" && detrend != "False" && detrend != "false") {
        throw std::invalid_argument("Unsupported detrend mode.");
    }

    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("spectrogram: input must be non-empty.");
    }

    int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    int resolved_noverlap = (noverlap >= 0) ? noverlap : (resolved_nperseg / 8);
    int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;

    if (resolved_nperseg <= 0 || resolved_nfft < resolved_nperseg) {
        throw std::invalid_argument("spectrogram: require nperseg > 0 and nfft >= nperseg.");
    }
    if (resolved_noverlap < 0 || resolved_noverlap >= resolved_nperseg) {
        throw std::invalid_argument("spectrogram: noverlap must satisfy 0 <= noverlap < nperseg.");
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

    cusignal::core::DeviceArray<float> batched_segments(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});

    dim3 block_stride(32, 8);
    dim3 grid_stride((resolved_nfft + block_stride.x - 1) / block_stride.x,
                     (num_segments + block_stride.y - 1) / block_stride.y);
    window_stride_kernel<<<grid_stride, block_stride>>>(
        batched_segments.data(), x.data(), win.data(), Nx, resolved_nperseg, nstep, resolved_nfft, num_segments);
    cudaDeviceSynchronize();

    if (detrend == "constant") {
        std::vector<float> host_segments;
        batched_segments.to_host(host_segments);
        apply_constant_detrend_segments_host(host_segments, num_segments, resolved_nperseg, resolved_nfft);
        batched_segments.to_device(host_segments);
    }

    cusignal::core::DeviceArray<thrust::complex<float>> fft_out(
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

    float scale_factor = 1.0f / (fs * win_energy);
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

    if (scaling != "density" && scaling != "spectrum") {
        throw std::invalid_argument("spectrogram scaling must be 'density' or 'spectrum'");
    }
    if (scaling == "spectrum") {
        std::vector<float> host_sxx(Sxx.size());
        Sxx.to_host(host_sxx);
        for (float& v : host_sxx) {
            v *= fs;
        }
        Sxx.to_device(host_sxx);
    }

    return std::make_tuple(std::move(freqs), std::move(t), std::move(Sxx));
}

// ==========================================
// 函数 2: stft
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<thrust::complex<float>>>
stft(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool detrend, bool return_onesided, const std::string& boundary, bool padded, int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D stft is supported.");
    }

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
    cusignal::core::DeviceArray<float> signal_dev(std::vector<size_t>{host_signal.size()});
    signal_dev.to_device(host_signal);

    const int nstep = resolved_nperseg - resolved_noverlap;
    const int signal_len = static_cast<int>(host_signal.size());
    const int num_segments = compute_num_segments(signal_len, resolved_nperseg, nstep);
    const int num_freqs = return_onesided ? (resolved_nfft / 2 + 1) : resolved_nfft;

    auto win = get_window_array(window, resolved_nperseg);
    cusignal::core::DeviceArray<float> batched_segments(
        std::vector<size_t>{static_cast<size_t>(num_segments), static_cast<size_t>(resolved_nfft)});
    dim3 block_stride(32, 8);
    dim3 grid_stride((resolved_nfft + block_stride.x - 1) / block_stride.x,
                     (num_segments + block_stride.y - 1) / block_stride.y);
    window_stride_kernel<<<grid_stride, block_stride>>>(
        batched_segments.data(), signal_dev.data(), win.data(), signal_len, resolved_nperseg, nstep, resolved_nfft, num_segments);
    cudaDeviceSynchronize();

    if (detrend) {
        std::vector<float> host_segments;
        batched_segments.to_host(host_segments);
        apply_constant_detrend_segments_host(host_segments, num_segments, resolved_nperseg, resolved_nfft);
        batched_segments.to_device(host_segments);
    }

    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{static_cast<size_t>(num_freqs)});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{static_cast<size_t>(num_segments)});
    int block_1d = 256;
    fill_freqs_kernel<<<(num_freqs + block_1d - 1) / block_1d, block_1d>>>(
        freqs.data(), num_freqs, fs, resolved_nfft, return_onesided);
    fill_times_kernel<<<(num_segments + block_1d - 1) / block_1d, block_1d>>>(
        t.data(), num_segments, nstep, resolved_nperseg, fs);

    if (return_onesided) {
        cusignal::core::DeviceArray<thrust::complex<float>> fft_segment_major(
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

        cusignal::core::DeviceArray<thrust::complex<float>> Zxx(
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
    std::vector<thrust::complex<float>> host_zxx(static_cast<size_t>(num_freqs * num_segments));
    for (int seg = 0; seg < num_segments; ++seg) {
        std::vector<HostComplex> segment(static_cast<size_t>(resolved_nfft), HostComplex(0.0f, 0.0f));
        for (int i = 0; i < resolved_nfft; ++i) {
            segment[static_cast<size_t>(i)] = HostComplex(host_segments[static_cast<size_t>(seg * resolved_nfft + i)], 0.0f);
        }
        const auto fft = dft_complex_host(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            host_zxx[static_cast<size_t>(f * num_segments + seg)] =
                thrust::complex<float>(fft[static_cast<size_t>(f)].real(), fft[static_cast<size_t>(f)].imag());
        }
    }
    cusignal::core::DeviceArray<thrust::complex<float>> Zxx(
        std::vector<size_t>{static_cast<size_t>(num_freqs), static_cast<size_t>(num_segments)});
    Zxx.to_device(host_zxx);
    return std::make_tuple(std::move(freqs), std::move(t), std::move(Zxx));
}

// ==========================================
// 函数 3: csd
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<thrust::complex<float>>>
csd(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average) {
    if (average != "mean") {
        throw std::invalid_argument("Only average='mean' is supported.");
    }
    const int resolved_nperseg = (nperseg > 0) ? nperseg : 256;
    const int resolved_nfft = (nfft > 0) ? nfft : resolved_nperseg;
    std::vector<float> host_win;
    fill_window_host(window, resolved_nperseg, host_win);
    const float win_energy = compute_window_energy(host_win);
    const float win_sum_sq = compute_window_sum_squared(host_win);
    if (win_energy <= 0.0f || win_sum_sq <= 0.0f) {
        throw std::invalid_argument("csd invalid window statistics");
    }

    auto [freqs, t_x, Zxx_x] = stft(x, fs, window, nperseg, noverlap, nfft, detrend == "constant", return_onesided, "zeros", true, axis);
    auto [_, t_y, Zxx_y] = stft(y, fs, window, nperseg, noverlap, nfft, detrend == "constant", return_onesided, "zeros", true, axis);
    (void)t_y;

    int num_freqs = static_cast<int>(freqs.size());
    int num_segments = static_cast<int>(t_x.size());
    cusignal::core::DeviceArray<thrust::complex<float>> Pxy(std::vector<size_t>{(size_t)num_freqs});
    float scale_factor = 1.0f / (fs * win_energy);
    if (scaling == "spectrum") {
        scale_factor = 1.0f / win_sum_sq;
    } else if (scaling != "density") {
        throw std::invalid_argument("csd scaling must be 'density' or 'spectrum'");
    }
    int blockSize = 256;
    int gridSize = (num_freqs + blockSize - 1) / blockSize;
    csd_cross_average_kernel<<<gridSize, blockSize>>>(Pxy.data(), Zxx_x.data(), Zxx_y.data(), num_freqs, num_segments, scale_factor);
    cudaDeviceSynchronize();

    if (return_onesided) {
        std::vector<thrust::complex<float>> host_pxy;
        Pxy.to_host(host_pxy);
        for (int f = 1; f < num_freqs; ++f) {
            const bool is_nyquist = (resolved_nfft % 2 == 0) && (f == num_freqs - 1);
            if (!is_nyquist) {
                host_pxy[static_cast<size_t>(f)] *= 2.0f;
            }
        }
        Pxy.to_device(host_pxy);
    }

    return std::make_tuple(std::move(freqs), std::move(Pxy));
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
istft(const cusignal::core::DeviceArray<thrust::complex<float>>& Zxx, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool input_onesided, bool boundary, int time_axis, int freq_axis) {
    (void)boundary;
    (void)time_axis;
    (void)freq_axis;
    if (Zxx.shape().size() != 2) {
        throw std::invalid_argument("istft: Zxx must be 2D.");
    }

    const int num_freqs = static_cast<int>(Zxx.shape()[0]);
    const int num_segments = static_cast<int>(Zxx.shape()[1]);
    const int resolved_nfft = (nfft > 0) ? nfft : (input_onesided ? (num_freqs - 1) * 2 : num_freqs);
    const int resolved_nperseg = (nperseg > 0) ? nperseg : resolved_nfft;
    const int resolved_noverlap = (noverlap >= 0) ? noverlap : (resolved_nperseg / 2);
    const int nstep = resolved_nperseg - resolved_noverlap;
    const int outputlength = (num_segments - 1) * nstep + resolved_nperseg;

    std::vector<thrust::complex<float>> host_zxx;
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

    std::vector<float> host_time(static_cast<size_t>(outputlength), 0.0f);
    for (int i = 0; i < outputlength; ++i) {
        host_time[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }

    cusignal::core::DeviceArray<float> t(std::vector<size_t>{(size_t)outputlength});
    cusignal::core::DeviceArray<float> x_out(std::vector<size_t>{(size_t)outputlength});
    t.to_device(host_time);
    x_out.to_device(host_signal);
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
