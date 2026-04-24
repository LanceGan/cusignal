#include "cusignal/gpu/radartools.h"
#include "cusignal/gpu/windows.h"
#include <cufft.h>
#include <cuComplex.h>
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace cusignal {
namespace gpu {
namespace radartools {

namespace {

using GpuComplex = cusignal::core::Complex64;

cusignal::core::DeviceArray<float> make_window_array(const std::string& window, int length) {
    if (window.empty() || window == "none") {
        return cusignal::core::DeviceArray<float>(std::vector<size_t>{0});
    }
    if (window == "hamming") {
        return cusignal::gpu::windows::hamming(length, false);
    }
    if (window == "hann" || window == "hanning") {
        return cusignal::gpu::windows::hanning(length, false);
    }
    if (window == "blackman") {
        return cusignal::gpu::windows::blackman(length, false);
    }
    throw std::invalid_argument("Unsupported window type: " + window);
}

}  // namespace

// ==========================================
// Kernel 1: 准备发射波形 (加窗、补零、计算能量)
// ==========================================
__global__ void prepare_template_kernel(
    GpuComplex* padded_waveform,
    const GpuComplex* waveform,
    const float* window,
    int waveform_len,
    float* d_energy) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < waveform_len) {
        GpuComplex val = waveform[idx];
        
        // 1. 如果传入了窗函数，执行旁瓣抑制
        if (window != nullptr) {
            float w = window[idx];
            val.x *= w;
            val.y *= w;
        }
        
        // 2. 写入显存 (外部已初始化为0，这里直接覆盖头部，等同于补零)
        padded_waveform[idx] = val;
        
        // 3. 如果需要归一化，使用原子加法 (atomicAdd) 在 GPU 上极速累加能量
        if (d_energy != nullptr) {
            float e = val.x * val.x + val.y * val.y;
            atomicAdd(d_energy, e);
        }
    }
}

// ==========================================
// Kernel 2: 回波矩阵动态补零 (解决循环卷积首尾串音)
// ==========================================
__global__ void pad_echo_kernel(
    GpuComplex* padded_echo,
    const GpuComplex* echo,
    int num_pulses,
    int samples_per_pulse,
    int actual_nfft)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < num_pulses && col < actual_nfft) {
        int out_idx = row * actual_nfft + col;
        if (col < samples_per_pulse) {
            padded_echo[out_idx] = echo[row * samples_per_pulse + col];
        } else {
            padded_echo[out_idx] = GpuComplex(0.0f, 0.0f); // 尾部补零
        }
    }
}

// ==========================================
// Kernel 3: 频域共轭相乘与终极缩放
// ==========================================
__global__ void complex_multiply_conjugate_kernel(
    GpuComplex* d_out, 
    const GpuComplex* d_echo_fft, 
    const GpuComplex* d_waveform_fft, 
    int actual_nfft, 
    int total_elements,
    float scale) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        int wf_idx = idx % actual_nfft; // 广播魔法
        
        GpuComplex a = d_echo_fft[idx];
        GpuComplex b = d_waveform_fft[wf_idx];
        
        // 频域共轭相乘
        GpuComplex res;
        res.x = (a.x * b.x) - (a.y * (-b.y)); 
        res.y = (a.x * (-b.y)) + (a.y * b.x);
        
        // 乘以 IFFT 缩放因子 (以及可能的归一化因子)
        res.x *= scale;
        res.y *= scale;
        
        d_out[idx] = res;
    }
}

// ==========================================
// Kernel 4: 结果截断 (从 nfft 大小恢复到原始物理尺寸)
// ==========================================
__global__ void truncate_output_kernel(
    GpuComplex* out,
    const GpuComplex* padded_out,
    int num_pulses,
    int samples_per_pulse,
    int actual_nfft)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < num_pulses && col < samples_per_pulse) {
        out[row * samples_per_pulse + col] = padded_out[row * actual_nfft + col];
    }
}

// ==========================================
// Host 端：完美对齐官方 API 的主调度函数
// ==========================================
cusignal::core::DeviceArray<GpuComplex> pulse_compression(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    const cusignal::core::DeviceArray<GpuComplex>& template_,
    bool normalize,
    const std::string& window,
    int nfft)
{
    if (window.empty() || window == "none") {
        return pulse_compression(x, template_, normalize, static_cast<const cusignal::core::DeviceArray<float>*>(nullptr), nfft);
    }

    auto window_values = make_window_array(window, static_cast<int>(template_.size()));
    return pulse_compression(x, template_, normalize, &window_values, nfft);
}

cusignal::core::DeviceArray<GpuComplex> pulse_compression(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    const cusignal::core::DeviceArray<GpuComplex>& template_,
    bool normalize,
    const cusignal::core::DeviceArray<float>* window,
    int nfft)
    //Parameters
    //-----------------------------------
    //x : 回波信号矩阵[num_pulses, sample_per_pulse]，一定要确保是二维
    //template_:发射波形，一定要确保是一维
    //out:输出参数，返回脉冲压缩后的结果
{

    // 1. 唤醒维度记忆，拒绝外部传参！
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    int num_pulses = x.shape()[0];
    int samples_per_pulse = x.shape()[1];
    int template_len = template_.size();

    // 2. 动态决定 FFT 物理网格大小
    int actual_nfft = (nfft > 0) ? nfft : samples_per_pulse;
    if (actual_nfft < samples_per_pulse || actual_nfft < template_len) {
        throw std::invalid_argument("nfft must be >= samples_per_pulse and template_len");
    }
    if (window != nullptr && static_cast<int>(window->size()) != template_len) {
        throw std::invalid_argument("window must have the same length as template");
    }

    cusignal::core::DeviceArray<GpuComplex> out(
        std::vector<size_t>{(size_t)num_pulses, (size_t)actual_nfft});

    // 3. 能量归一化准备
    float* d_energy = nullptr;
    if (normalize) {
        cudaMalloc((void**)&d_energy, sizeof(float));
        cudaMemset(d_energy, 0, sizeof(float));
    }

    // 4. 准备波形 (加窗、补零、算能量并线执行)
    cusignal::core::DeviceArray<GpuComplex> padded_waveform(std::vector<size_t>{(size_t)actual_nfft});
    cudaMemset(padded_waveform.data(), 0, actual_nfft * sizeof(GpuComplex));
    
    int blockSize = 256;
    int gridSize = (template_len + blockSize - 1) / blockSize;
    const float* win_ptr = (window != nullptr) ? window->data() : nullptr;
    
    prepare_template_kernel<<<gridSize, blockSize>>>(
        padded_waveform.data(), template_.data(), win_ptr, template_len, d_energy
    );

    // 5. 计算终极缩放因子
    float scale = 1.0f / actual_nfft; // 抵消 cuFFT 的 IFFT 放大效应
    if (normalize) {
        float h_energy = 0.0f;
        cudaMemcpy(&h_energy, d_energy, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_energy);
        if (h_energy > 0) {
            scale /= std::sqrt(h_energy); // L2 范数归一化
        }
    }

    // 6. 准备回波矩阵 (抗混叠扩展)
    GpuComplex* d_echo_ready = x.data();
    cusignal::core::DeviceArray<GpuComplex>* padded_echo_ptr = nullptr;
    
    if (actual_nfft > samples_per_pulse) {
        padded_echo_ptr = new cusignal::core::DeviceArray<GpuComplex>(std::vector<size_t>{(size_t)num_pulses, (size_t)actual_nfft});
        dim3 block(16, 16);
        dim3 grid((actual_nfft + block.x - 1) / block.x, (num_pulses + block.y - 1) / block.y);
        pad_echo_kernel<<<grid, block>>>(padded_echo_ptr->data(), x.data(), num_pulses, samples_per_pulse, actual_nfft);
        d_echo_ready = padded_echo_ptr->data();
    }

    // 7. 启动 cuFFT 算力引擎
    int total_elements = num_pulses * actual_nfft;
    cusignal::core::DeviceArray<GpuComplex> echo_fft(std::vector<size_t>{(size_t)total_elements});
    cusignal::core::DeviceArray<GpuComplex> waveform_fft(std::vector<size_t>{(size_t)actual_nfft});

    cufftHandle plan_1d, plan_batch;
    cufftPlan1d(&plan_1d, actual_nfft, CUFFT_C2C, 1);
    cufftPlan1d(&plan_batch, actual_nfft, CUFFT_C2C, num_pulses);

    cufftExecC2C(plan_batch, reinterpret_cast<cufftComplex*>(d_echo_ready), reinterpret_cast<cufftComplex*>(echo_fft.data()), CUFFT_FORWARD);
    cufftExecC2C(plan_1d, reinterpret_cast<cufftComplex*>(padded_waveform.data()), reinterpret_cast<cufftComplex*>(waveform_fft.data()), CUFFT_FORWARD);

    // 8. 频域暴力对撞
    gridSize = (total_elements + blockSize - 1) / blockSize;
    complex_multiply_conjugate_kernel<<<gridSize, blockSize>>>(
        echo_fft.data(), echo_fft.data(), waveform_fft.data(), actual_nfft, total_elements, scale
    );

    // 9. IFFT 回到时域
    cufftExecC2C(plan_batch, reinterpret_cast<cufftComplex*>(echo_fft.data()), reinterpret_cast<cufftComplex*>(echo_fft.data()), CUFFT_INVERSE);

    // 10. 结果回收与清理
    cudaMemcpy(out.data(), echo_fft.data(), total_elements * sizeof(GpuComplex), cudaMemcpyDeviceToDevice);
    if (padded_echo_ptr != nullptr) {
        delete padded_echo_ptr;
    }

    cufftDestroy(plan_1d);
    cufftDestroy(plan_batch);

    return out;
}

} // namespace radartools
} // namespace gpu
} // namespace cusignal
