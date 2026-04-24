#include "cusignal/gpu/radartools.h"
#include "cusignal/gpu/windows.h"
#include <cufft.h>
#include <cmath>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cctype>

namespace cusignal {
namespace gpu {
namespace radartools {

using GpuComplex = cusignal::core::Complex64;

#define PI 3.14159265358979323846f

// ==========================================
// 窗函数类型枚举 (支持后续无限扩展)
// ==========================================
enum WindowType {
    WINDOW_NONE = 0,
    WINDOW_HAMMING = 1,
    WINDOW_HANN = 2,
    WINDOW_BLACKMAN = 3
};

// ==========================================
// Kernel 1: 融合转置、动态加窗与抗混叠补零
// ==========================================
// 因为在cpp中是行优先存储，即一行5000个数据是存储在一段连续地址中的
// 而多普勒处理需要我们按照行的方向，即纵向处理一列64个数据，而一列中的64个数据是在不连续的地址中存储的
// 因此我们需要作转置
__global__ void transpose_window_pad_kernel(
    GpuComplex* d_out_transposed, 
    const GpuComplex* d_in, 
    const float* d_window,
    int num_pulses, 
    int samples_per_pulse,
    int actual_nfft,
    int win_type) // 【核心修改】：传入枚举状态机
{
    int col = blockIdx.x * blockDim.x + threadIdx.x; 
    int row_nfft = blockIdx.y * blockDim.y + threadIdx.y; 

    if (col < samples_per_pulse && row_nfft < actual_nfft) {
        GpuComplex val(0.0f, 0.0f); // 默认补零

        if (row_nfft < num_pulses) {
            val = d_in[row_nfft * samples_per_pulse + col];
            
            if (d_window != nullptr || win_type != WINDOW_NONE) {
                float w = 1.0f;
                if (d_window != nullptr) {
                    w = d_window[row_nfft];
                } else {
                    float phase = (2.0f * PI * row_nfft) / num_pulses;
                    if (win_type == WINDOW_HAMMING) {
                        w = 0.54f - 0.46f * cosf(phase);
                    } else if (win_type == WINDOW_HANN) {
                        w = 0.5f - 0.5f * cosf(phase);
                    } else if (win_type == WINDOW_BLACKMAN) {
                        w = 0.42f - 0.5f * cosf(phase) + 0.08f * cosf(2.0f * phase);
                    }
                }
                val.x *= w;
                val.y *= w;
            }
        }

        // 写入转置矩阵
        int transposed_idx = col * actual_nfft + row_nfft;
        d_out_transposed[transposed_idx] = val;
    }
}

// ==========================================
// Kernel 2: 纯净转置恢复 (保持不变)
// ==========================================
__global__ void transpose_back_kernel(
    GpuComplex* d_out, 
    const GpuComplex* d_in_transposed, 
    int actual_nfft, 
    int samples_per_pulse)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x; 
    int row_nfft = blockIdx.y * blockDim.y + threadIdx.y; 

    if (col < samples_per_pulse && row_nfft < actual_nfft) {
        int transposed_idx = col * actual_nfft + row_nfft;
        int out_idx = row_nfft * samples_per_pulse + col;
        d_out[out_idx] = d_in_transposed[transposed_idx];
    }
}

// 辅助函数：字符串转小写，增加容错鲁棒性
std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return s;
}

// ==========================================
// Host 端调度逻辑
// ==========================================
cusignal::core::DeviceArray<GpuComplex> pulse_doppler(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    const std::string& window,
    int nfft)
{
    if (window.empty() || window == "none") {
        return pulse_doppler(x, static_cast<const cusignal::core::DeviceArray<float>*>(nullptr), nfft);
    }

    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    int num_pulses = x.shape()[0];
    std::string win_lower = to_lower(window);
    if (win_lower == "hamming") {
        auto window_values = cusignal::gpu::windows::hamming(num_pulses, false);
        return pulse_doppler(x, &window_values, nfft);
    }
    if (win_lower == "hann" || win_lower == "hanning") {
        auto window_values = cusignal::gpu::windows::hanning(num_pulses, false);
        return pulse_doppler(x, &window_values, nfft);
    }
    if (win_lower == "blackman") {
        auto window_values = cusignal::gpu::windows::blackman(num_pulses, false);
        return pulse_doppler(x, &window_values, nfft);
    }
    throw std::invalid_argument("Unsupported window type: " + window);
}

cusignal::core::DeviceArray<GpuComplex> pulse_doppler(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    const cusignal::core::DeviceArray<float>* window,
    int nfft)
{
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    int num_pulses = x.shape()[0];
    int samples_per_pulse = x.shape()[1];

    int actual_nfft = (nfft > 0) ? nfft : num_pulses;
    if (actual_nfft < num_pulses) {
        throw std::invalid_argument("nfft must be >= num_pulses");
    }

    WindowType win_type = WINDOW_NONE;
    const float* window_ptr = nullptr;
    if (window != nullptr) {
        if (static_cast<int>(window->size()) != num_pulses) {
            throw std::invalid_argument("window must have the same length as the pulse dimension");
        }
        window_ptr = window->data();
    }

    cusignal::core::DeviceArray<GpuComplex> d_transposed(
        std::vector<size_t>{(size_t)samples_per_pulse, (size_t)actual_nfft});

    dim3 block(16, 16);
    dim3 grid((samples_per_pulse + block.x - 1) / block.x, 
              (actual_nfft + block.y - 1) / block.y);

    // 将解析出的枚举直接推入 Kernel 参与物理计算
    transpose_window_pad_kernel<<<grid, block>>>(
        d_transposed.data(), x.data(), window_ptr,
        num_pulses, samples_per_pulse, actual_nfft, win_type
    );
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, actual_nfft, CUFFT_C2C, samples_per_pulse);
    cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(d_transposed.data()), reinterpret_cast<cufftComplex*>(d_transposed.data()), CUFFT_FORWARD);
    cufftDestroy(plan);
    cudaDeviceSynchronize();

    cusignal::core::DeviceArray<GpuComplex> out(
        std::vector<size_t>{(size_t)actual_nfft, (size_t)samples_per_pulse});

    transpose_back_kernel<<<grid, block>>>(
        out.data(), d_transposed.data(), 
        actual_nfft, samples_per_pulse
    );
    cudaDeviceSynchronize();

    return out;
}

} // namespace radartools
} // namespace gpu
} // namespace cusignal
