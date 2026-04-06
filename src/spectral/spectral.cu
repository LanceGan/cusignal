#include "cusignal/spectral.h"
#include "cusignal/windows.h"
#include <cufft.h>
#include <cmath>

namespace cusignal {
namespace gpu {
namespace spectral {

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

// ==========================================
// 函数 1: spectrogram
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>>
spectrogram(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& mode) {
    // 简化版核心框架 (省略了获取窗和参数推导，实战调用 windows 模块)
    int num_segments = 10; // 伪代码示例，实际按滑动窗计算
    int num_freqs = return_onesided ? (nfft / 2 + 1) : nfft;
    
    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{(size_t)num_freqs});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{(size_t)num_segments});
    cusignal::core::DeviceArray<float> Sxx(std::vector<size_t>{(size_t)num_freqs, (size_t)num_segments});
    
    // (Batched FFT 流程调用 window_stride_kernel -> cufftExecR2C -> psd_scale_kernel)
    return std::make_tuple(std::move(freqs), std::move(t), std::move(Sxx));
}

// ==========================================
// 函数 2: stft
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<thrust::complex<float>>>
stft(const cusignal::core::DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool detrend, bool return_onesided, const std::string& boundary, bool padded, int axis) {
    int num_segments = 10; 
    int num_freqs = return_onesided ? (nfft / 2 + 1) : nfft;
    
    cusignal::core::DeviceArray<float> freqs(std::vector<size_t>{(size_t)num_freqs});
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{(size_t)num_segments});
    // 直接返回复数 Zxx，不进行 power scaling
    cusignal::core::DeviceArray<thrust::complex<float>> Zxx(std::vector<size_t>{(size_t)num_freqs, (size_t)num_segments});
    
    return std::make_tuple(std::move(freqs), std::move(t), std::move(Zxx));
}

// ==========================================
// 函数 3: csd
// ==========================================
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<thrust::complex<float>>>
csd(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average) {
    
    // 1. 获取 X 和 Y 的复数 STFT (Batched)
    auto [freqs, t_x, Zxx_x] = stft(x, fs, window, nperseg, noverlap, nfft, false, return_onesided, "zeros", true, axis);
    auto [_, t_y, Zxx_y] = stft(y, fs, window, nperseg, noverlap, nfft, false, return_onesided, "zeros", true, axis);
    
    int num_freqs = freqs.size();
    int num_segments = t_x.size();
    
    cusignal::core::DeviceArray<thrust::complex<float>> Pxy(std::vector<size_t>{(size_t)num_freqs});
    float scale_factor = 1.0f; // 根据 scaling 重新定标
    
    int blockSize = 256;
    int gridSize = (num_freqs + blockSize - 1) / blockSize;
    csd_cross_average_kernel<<<gridSize, blockSize>>>(Pxy.data(), Zxx_x.data(), Zxx_y.data(), num_freqs, num_segments, scale_factor);
    cudaDeviceSynchronize();
    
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
    // 实际实现需要：
    // 1. Batched cufftExecC2R 将 Zxx 变成实数切片序列 xsubs
    // 2. 调用 istft_ola_kernel 进行重叠相加
    // 3. x_out / norm_out 解除窗函数的影响
    
    int outputlength = 1000; // 伪代码：实际由 (segments-1)*nstep + nperseg 计算
    cusignal::core::DeviceArray<float> t(std::vector<size_t>{(size_t)outputlength});
    cusignal::core::DeviceArray<float> x(std::vector<size_t>{(size_t)outputlength});
    
    return std::make_tuple(std::move(t), std::move(x));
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
    int Nfreqs = freqs.size();
    cusignal::core::DeviceArray<float> pgram(std::vector<size_t>{(size_t)Nfreqs});
    int blockSize = 256;
    lombscargle_kernel<<<(Nfreqs + blockSize - 1) / blockSize, blockSize>>>(pgram.data(), x.data(), y.data(), freqs.data(), 1.0f, x.size(), Nfreqs, normalize);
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
