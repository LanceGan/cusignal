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

std::vector<float> build_firwin2_taps_host(
    int numtaps,
    const std::vector<float>& H,
    int nfft,
    bool antisymmetric)
{
    const int num_freqs = static_cast<int>(H.size());
    const float center = (numtaps - 1) / 2.0f;
    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    for (int i = 0; i < numtaps; ++i) {
        const float m = static_cast<float>(i) - center;
        float value = 0.0f;
        if (antisymmetric) {
            for (int k = 1; k < num_freqs - 1; ++k) {
                value += 2.0f * H[static_cast<size_t>(k)] *
                         sinf(2.0f * M_PI * static_cast<float>(k) * m / static_cast<float>(nfft));
            }
            if (nfft % 2 == 0) {
                value += H[static_cast<size_t>(num_freqs - 1)] * sinf(M_PI * m);
            }
        } else {
            value = H[0] + H[static_cast<size_t>(num_freqs - 1)] * cosf(M_PI * m);
            for (int k = 1; k < num_freqs - 1; ++k) {
                value += 2.0f * H[static_cast<size_t>(k)] *
                         cosf(2.0f * M_PI * static_cast<float>(k) * m / static_cast<float>(nfft));
            }
        }
        taps[static_cast<size_t>(i)] = value / static_cast<float>(nfft);
    }
    return taps;
}

} // namespace

cusignal::core::DeviceArray<float> get_window(const std::string& window, int M) {
    if (window == "hamming") return cusignal::gpu::windows::hamming(M);
    if (window == "hanning" || window == "hann") return cusignal::gpu::windows::hanning(M);
    if (window == "blackman") return cusignal::gpu::windows::blackman(M);
    if (window == "triang") return cusignal::gpu::windows::triang(M);
    if (window == "parzen") return cusignal::gpu::windows::parzen(M);
    return cusignal::core::DeviceArray<float>(std::vector<size_t>{0});
}

__global__ void apply_window_kernel(float* taps, const float* win, int numtaps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) taps[idx] *= win[idx];
}

__global__ void scale_taps_kernel(float* taps, float scale_factor, int numtaps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) taps[idx] /= scale_factor;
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
    // 【架构级修正】：极其严谨的频率归一化 (Nyquist Scaling)
    float nyquist = 1.0f;
    if (fs > 0.0f) {
        nyquist = fs / 2.0f;
    } else if (nyq > 0.0f) {
        nyquist = nyq;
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
    
    if (bands.size() % 2 != 0) bands.push_back(1.0f); 
    
    CutoffEdges coeffs;
    coeffs.num_edges = std::min((int)bands.size(), 32);
    for (int i = 0; i < coeffs.num_edges; ++i) coeffs.edges[i] = bands[i];
    
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)numtaps});
    int blockSize = 256;
    int gridSize = (numtaps + blockSize - 1) / blockSize;
    
    firwin_sinc_kernel<<<gridSize, blockSize>>>(out.data(), numtaps, coeffs);
    cudaDeviceSynchronize();
    
    auto win_array = get_window(window, numtaps);
    if (win_array.size() > 0) { 
        apply_window_kernel<<<gridSize, blockSize>>>(out.data(), win_array.data(), numtaps);
        cudaDeviceSynchronize();
    }
    
    if (scale) {
        std::vector<float> host_taps(numtaps);
        cudaMemcpy(host_taps.data(), out.data(), numtaps * sizeof(float), cudaMemcpyDeviceToHost);
        float scale_factor = 0.0f;
        if (pass_zero) {
            for (int i = 0; i < numtaps; ++i) scale_factor += host_taps[i];
        } else {
            for (int i = 0; i < numtaps; ++i) {
                float sign = (i % 2 == 0) ? 1.0f : -1.0f;
                scale_factor += host_taps[i] * sign;
            }
        }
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


// ==========================================
// 核心算子 2：firwin2 频率采样法
// ==========================================
__global__ void firwin2_idft_kernel(float* out, const float* H, int numtaps, int nfft, int nfreqs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numtaps) {
        float alpha = (numtaps - 1) / 2.0f;
        float m = idx - alpha; 
        
        float sum = H[0];
        sum += H[nfreqs - 1] * cosf(M_PI * m); 
        for (int k = 1; k < nfreqs - 1; ++k) {
            sum += 2.0f * H[k] * cosf(2.0f * M_PI * k * m / nfft);
        }
        out[idx] = sum / (float)nfft;
    }
}

cusignal::core::DeviceArray<float> firwin2(
    int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, 
    int nfreqs, const std::string& window, float nyq, bool antisymmetric, float fs) 
{
    // 【架构级修正】：严谨的频率坐标归一化
    float nyquist = 1.0f;
    if (fs > 0.0f) {
        nyquist = fs / 2.0f;
    } else if (nyq > 0.0f) {
        nyquist = nyq;
    }

    std::vector<float> norm_freq;
    for (float f : freq) {
        norm_freq.push_back(f / nyquist);
    }

    if (norm_freq.empty() || norm_freq.front() != 0.0f || norm_freq.back() != 1.0f) {
        throw std::invalid_argument("firwin2: Normalized frequencies must start with 0.0 and end with 1.0.");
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
            H_host[k] = gain[left_idx] + (f_target - norm_freq[left_idx]) * (gain[right_idx] - gain[left_idx]) / (norm_freq[right_idx] - norm_freq[left_idx]);
        }
    }

    if (antisymmetric) {
        H_host[0] = 0.0f;
        if (numtaps % 2 == 1) {
            H_host[static_cast<size_t>(num_freqs - 1)] = 0.0f;
        }
    }

    auto taps_host = build_firwin2_taps_host(numtaps, H_host, nfft_computed, antisymmetric);
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)numtaps});
    out.to_device(taps_host);

    auto win_array = get_window(window, numtaps);
    if (win_array.size() > 0) {
        int blockSize = 256;
        int gridSize = (numtaps + blockSize - 1) / blockSize;
        apply_window_kernel<<<gridSize, blockSize>>>(out.data(), win_array.data(), numtaps);
        cudaDeviceSynchronize();
    }
    
    return out;
}

} // namespace filter_design
} // namespace gpu
} // namespace cusignal
