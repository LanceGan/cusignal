#include "cusignal/gpu/filter_design.h"
#include "cusignal/gpu/windows.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <iostream>

namespace cusignal {
namespace gpu {
namespace filter_design {

namespace {

float resolve_nyquist(float nyq, float fs)
{
    const float nyquist = (fs > 0.0f) ? (fs / 2.0f) : ((nyq > 0.0f) ? nyq : 1.0f);
    if (nyquist <= 0.0f) {
        throw std::invalid_argument("filter design requires a positive nyquist frequency");
    }
    return nyquist;
}

float kaiser_beta(float attenuation)
{
    if (attenuation > 50.0f) {
        return 0.1102f * (attenuation - 8.7f);
    }
    if (attenuation >= 21.0f) {
        const float delta = attenuation - 21.0f;
        return 0.5842f * powf(delta, 0.4f) + 0.07886f * delta;
    }
    return 0.0f;
}

float kaiser_attenuation(int numtaps, float width_norm)
{
    return 2.285f * static_cast<float>(numtaps - 1) * static_cast<float>(M_PI) * width_norm + 7.95f;
}

float firwin_scale_frequency(const std::vector<float>& passbands)
{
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

float parse_kaiser_beta(const std::string& window)
{
    if (window.rfind("kaiser:", 0) != 0) {
        throw std::invalid_argument("Unsupported window: " + window);
    }
    return std::stof(window.substr(7));
}

bool resolve_pass_zero(const std::vector<float>& cutoff, const std::string& pass_zero)
{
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

__global__ void fill_ones_kernel(float* out, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = 1.0f;
    }
}

cusignal::core::DeviceArray<float> boxcar_window(int M)
{
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
    int block = 256;
    fill_ones_kernel<<<(M + block - 1) / block, block>>>(out.data(), M);
    cudaDeviceSynchronize();
    return out;
}

} // namespace

cusignal::core::DeviceArray<float> get_window(const std::string& window, int M) {
    if (M <= 0) {
        throw std::invalid_argument("get_window requires M > 0");
    }
    if (window == "boxcar" || window.empty()) return boxcar_window(M);
    if (window.rfind("kaiser:", 0) == 0) return cusignal::gpu::windows::kaiser(M, parse_kaiser_beta(window));
    if (window == "hamming") return cusignal::gpu::windows::hamming(M);
    if (window == "hanning" || window == "hann") return cusignal::gpu::windows::hanning(M);
    if (window == "blackman") return cusignal::gpu::windows::blackman(M);
    if (window == "triang") return cusignal::gpu::windows::triang(M);
    if (window == "parzen") return cusignal::gpu::windows::parzen(M);
    throw std::invalid_argument("Unsupported window: " + window);
}

__global__ void apply_window_kernel(float* taps, const float* win, int numtaps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) taps[idx] *= win[idx];
}

__global__ void scale_taps_kernel(float* taps, float scale_factor, int numtaps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) taps[idx] /= scale_factor;
}

__global__ void firwin_scale_reduce_kernel(
    const float* taps,
    float* scale_sum,
    int numtaps,
    float scale_freq)
{
    __shared__ float shared[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float alpha = (numtaps - 1) / 2.0f;
    float value = 0.0f;
    if (idx < numtaps) {
        const float m = static_cast<float>(idx) - alpha;
        value = taps[idx] * cosf(static_cast<float>(M_PI) * scale_freq * m);
    }
    shared[tid] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(scale_sum, shared[0]);
    }
}

// ==========================================
// 核心算子 1：firwin 的理想 Sinc 叠加 Kernel
// ==========================================
struct CutoffEdges { float edges[32]; int num_edges; };

__global__ void firwin_sinc_kernel(float* out, int numtaps, CutoffEdges coeffs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) {
        float alpha = (numtaps - 1) / 2.0f;
        float m = idx - alpha;
        float sum = 0.0f;
        int num_passbands = coeffs.num_edges / 2;
        
        for (int i = 0; i < num_passbands; ++i) {
            float left = coeffs.edges[2 * i];
            float right = coeffs.edges[2 * i + 1];
            if (m == 0.0f) {
                sum += (right - left);
            } else {
                sum += (sinf(M_PI * right * m) - sinf(M_PI * left * m)) / (M_PI * m);
            }
        }
        out[idx] = sum;
    }
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps, const std::vector<float>& cutoff, float width, 
    const std::string& window, bool pass_zero, bool scale, float nyq, float fs) 
{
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
    if (pass_zero) bands.push_back(0.0f);
    
    // 将真实物理频率转换为 0.0 ~ 1.0 的归一化频率
    for (float c : cutoff) {
        float norm_c = c / nyquist;
        if (norm_c <= 0.0f || norm_c >= 1.0f) {
            throw std::invalid_argument("firwin: Normalized cutoff frequency must be between 0 and 1.");
        }
        bands.push_back(norm_c);
    }
    for (size_t i = 1; i < bands.size(); ++i) {
        if (bands[i] <= bands[i - 1]) {
            throw std::invalid_argument("firwin cutoff frequencies must be strictly increasing");
        }
    }
    
    if (bands.size() % 2 != 0) bands.push_back(1.0f); 
    if (numtaps % 2 == 0) {
        for (size_t i = 1; i < bands.size(); i += 2) {
            if (fabsf(bands[i] - 1.0f) < 1e-8f) {
                throw std::invalid_argument("firwin with even numtaps must have zero response at nyquist");
            }
        }
    }
    if (bands.size() > 32) {
        throw std::invalid_argument("firwin supports at most 32 band edges in the current GPU implementation");
    }
    
    CutoffEdges coeffs;
    coeffs.num_edges = std::min((int)bands.size(), 32);
    for (int i = 0; i < coeffs.num_edges; ++i) coeffs.edges[i] = bands[i];
    
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)numtaps});
    int blockSize = 256;
    int gridSize = (numtaps + blockSize - 1) / blockSize;
    
    firwin_sinc_kernel<<<gridSize, blockSize>>>(out.data(), numtaps, coeffs);
    cudaDeviceSynchronize();
    
    auto win_array = use_width_kaiser ? cusignal::gpu::windows::kaiser(numtaps, beta) : get_window(window, numtaps);
    apply_window_kernel<<<gridSize, blockSize>>>(out.data(), win_array.data(), numtaps);
    cudaDeviceSynchronize();
    
    if (scale) {
        const float scale_freq = firwin_scale_frequency(bands);
        float* d_scale = nullptr;
        cudaMalloc(&d_scale, sizeof(float));
        cudaMemset(d_scale, 0, sizeof(float));
        firwin_scale_reduce_kernel<<<gridSize, blockSize>>>(out.data(), d_scale, numtaps, scale_freq);
        cudaDeviceSynchronize();
        float scale_factor = 0.0f;
        cudaMemcpy(&scale_factor, d_scale, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_scale);
        if (scale_factor != 0.0f) {
            scale_taps_kernel<<<gridSize, blockSize>>>(out.data(), scale_factor, numtaps);
            cudaDeviceSynchronize();
        }
    }
    return out;
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps, float cutoff, float width, 
    const std::string& window, bool pass_zero, bool scale, float nyq, float fs) 
{
    return firwin(numtaps, std::vector<float>{cutoff}, width, window, pass_zero, scale, nyq, fs);
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale,
    float nyq,
    float fs)
{
    return firwin(numtaps, cutoff, width, window, resolve_pass_zero(cutoff, pass_zero), scale, nyq, fs);
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale,
    float nyq,
    float fs)
{
    if (pass_zero == nullptr) {
        throw std::invalid_argument("firwin pass_zero string must not be null");
    }
    return firwin(numtaps, cutoff, width, window, std::string(pass_zero), scale, nyq, fs);
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale,
    float nyq,
    float fs)
{
    return firwin(numtaps, std::vector<float>{cutoff}, width, window, resolve_pass_zero(std::vector<float>{cutoff}, pass_zero), scale, nyq, fs);
}

cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale,
    float nyq,
    float fs)
{
    if (pass_zero == nullptr) {
        throw std::invalid_argument("firwin pass_zero string must not be null");
    }
    return firwin(numtaps, cutoff, width, window, std::string(pass_zero), scale, nyq, fs);
}


// ==========================================
// 核心算子 2：firwin2 频率采样法
// ==========================================
__global__ void firwin2_idft_kernel(float* out, const float* H, int numtaps, int nfft, int nfreqs, bool antisymmetric) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) {
        float alpha = (numtaps - 1) / 2.0f;
        float m = idx - alpha; 
        
        float sum = 0.0f;
        if (antisymmetric) {
            for (int k = 1; k < nfreqs - 1; ++k) {
                sum += 2.0f * H[k] * sinf(2.0f * M_PI * k * m / nfft);
            }
            if (nfft % 2 == 0) {
                sum += H[nfreqs - 1] * sinf(M_PI * m);
            }
        } else {
            sum = H[0] + H[nfreqs - 1] * cosf(M_PI * m);
            for (int k = 1; k < nfreqs - 1; ++k) {
                sum += 2.0f * H[k] * cosf(2.0f * M_PI * k * m / nfft);
            }
        }
        out[idx] = sum / (float)nfft;
    }
}

cusignal::core::DeviceArray<float> firwin2(
    int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, 
    int nfreqs, const std::string& window, float nyq, bool antisymmetric, float fs) 
{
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
    for (float f : freq) {
        if (f < 0.0f || f > nyquist) {
            throw std::invalid_argument("firwin2 frequencies must lie in [0, nyquist]");
        }
        norm_freq.push_back(f / nyquist);
    }

    if (norm_freq.empty() || norm_freq.front() != 0.0f || norm_freq.back() != 1.0f) {
        throw std::invalid_argument("firwin2: Normalized frequencies must start with 0.0 and end with 1.0.");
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
    if (type2 && fabsf(gain.back()) > 1e-8f) {
        throw std::invalid_argument("firwin2 type-II filters must have zero gain at nyquist");
    }
    if (type3 && (fabsf(gain.front()) > 1e-8f || fabsf(gain.back()) > 1e-8f)) {
        throw std::invalid_argument("firwin2 type-III filters must have zero gain at 0 and nyquist");
    }
    if (type4 && fabsf(gain.front()) > 1e-8f) {
        throw std::invalid_argument("firwin2 type-IV filters must have zero gain at 0");
    }

    // 默认的 FFT 密集网格尺寸
    int nfft_computed = (nfreqs > 0) ? (2 * (nfreqs - 1)) : (1 << ((int)ceilf(log2f((float)numtaps)) + 1));
    int num_freqs = nfft_computed / 2 + 1;
    
    std::vector<float> H_host(num_freqs, 0.0f);
    for (int k = 0; k < num_freqs; ++k) {
        float f_target = (float)k / (num_freqs - 1);
        auto it = std::lower_bound(norm_freq.begin(), norm_freq.end(), f_target);
        if (it == norm_freq.begin()) {
            H_host[k] = gain.front();
        } else if (it == norm_freq.end()) {
            H_host[k] = gain.back();
        } else {
            int right_idx = std::distance(norm_freq.begin(), it);
            int left_idx = right_idx - 1;
            const float f_left = norm_freq[static_cast<size_t>(left_idx)];
            const float f_right = norm_freq[static_cast<size_t>(right_idx)];
            if (fabsf(f_right - f_left) < 1e-12f) {
                H_host[k] = gain[static_cast<size_t>(right_idx)];
            } else {
                H_host[k] = gain[static_cast<size_t>(left_idx)] +
                            (f_target - f_left) * (gain[static_cast<size_t>(right_idx)] - gain[static_cast<size_t>(left_idx)]) /
                                (f_right - f_left);
            }
        }
    }

    if (antisymmetric) {
        H_host[0] = 0.0f;
        if (numtaps % 2 == 1) {
            H_host[static_cast<size_t>(num_freqs - 1)] = 0.0f;
        }
    }

    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)numtaps});
    cusignal::core::DeviceArray<float> H_device(std::vector<size_t>{static_cast<size_t>(num_freqs)});
    H_device.to_device(H_host);
    int blockSize = 256;
    int gridSize = (numtaps + blockSize - 1) / blockSize;
    firwin2_idft_kernel<<<gridSize, blockSize>>>(
        out.data(), H_device.data(), numtaps, nfft_computed, num_freqs, antisymmetric);
    cudaDeviceSynchronize();

    auto win_array = get_window(window, numtaps);
    apply_window_kernel<<<gridSize, blockSize>>>(out.data(), win_array.data(), numtaps);
    cudaDeviceSynchronize();
    
    return out;
}

} // namespace filter_design
} // namespace gpu
} // namespace cusignal
