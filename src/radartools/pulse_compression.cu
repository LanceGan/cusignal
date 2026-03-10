#include "cusignal/radartools.h"
#include <cufft.h>
#include <stdexcept>
#include <iostream>

namespace cusignal {
namespace radartools {

// ==========================================
// 1. 自定义 CUDA Kernel: 频域逐元素相乘与缩放
// ==========================================
__global__ void complex_multiply_conjugate_kernel(
    cuFloatComplex* d_out, 
    const cuFloatComplex* d_echo_fft, 
    const cuFloatComplex* d_waveform_fft, 
    int samples_per_pulse, 
    int total_elements,
    float scale) 
{
    // 获取当前线程负责计算的全局索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        // 利用取模运算，实现波形在不同脉冲(行)之间的“广播”
        int wf_idx = idx % samples_per_pulse; 
        
        cuFloatComplex a = d_echo_fft[idx];
        cuFloatComplex b = d_waveform_fft[wf_idx];
        
        // 频域相乘：回波 FFT * 波形 FFT 的共轭 (b.x - i*b.y)
        cuFloatComplex res;
        res.x = (a.x * b.x) - (a.y * (-b.y)); 
        res.y = (a.x * (-b.y)) + (a.y * b.x);
        
        // cuFFT 的 IFFT 不会自动除以 N，我们需要手动缩放
        res.x *= scale;
        res.y *= scale;
        
        d_out[idx] = res;
    }
}

// ==========================================
// 2. C++ Host 端控制逻辑: 调度 cuFFT 引擎
// ==========================================
void pulse_compression(
    const cusignal::core::DeviceArray<cuFloatComplex>& echo,
    const cusignal::core::DeviceArray<cuFloatComplex>& waveform,
    cusignal::core::DeviceArray<cuFloatComplex>& out,
    int num_pulses, 
    int samples_per_pulse, 
    int waveform_len)
{
    // 1. 准备补零后的波形显存 (与回波的快时间维度对齐)
    cusignal::core::DeviceArray<cuFloatComplex> padded_waveform(samples_per_pulse);
    // 初始化为 0 (cudaMemset)
    cudaMemset(padded_waveform.data(), 0, samples_per_pulse * sizeof(cuFloatComplex));
    // 将短波形拷贝到头部完成补零
    cudaMemcpy(padded_waveform.data(), waveform.data(), waveform_len * sizeof(cuFloatComplex), cudaMemcpyDeviceToDevice);

    // 2. 准备中间变量存放 FFT 结果
    int total_elements = num_pulses * samples_per_pulse;
    cusignal::core::DeviceArray<cuFloatComplex> echo_fft(total_elements);
    cusignal::core::DeviceArray<cuFloatComplex> waveform_fft(samples_per_pulse);

    // ==========================================
    // 3. 启动 cuFFT 引擎 (算力压榨开始)
    // ==========================================
    cufftHandle plan_1d;          // 用于处理单个波形
    cufftHandle plan_batch;       // 用于批量处理 64 个脉冲
    
    // 创建针对 5000 个点的 1D FFT 计划
    cufftPlan1d(&plan_1d, samples_per_pulse, CUFFT_C2C, 1);
    // 创建针对 5000 个点，批量执行 64 次的计划 (极大提升并行效率！)
    cufftPlan1d(&plan_batch, samples_per_pulse, CUFFT_C2C, num_pulses);

    // 执行正向 FFT (CUFFT_FORWARD)
    cufftExecC2C(plan_batch, echo.data(), echo_fft.data(), CUFFT_FORWARD);
    cufftExecC2C(plan_1d, padded_waveform.data(), waveform_fft.data(), CUFFT_FORWARD);

    // ==========================================
    // 4. 调用自定义 Kernel 执行频域共轭相乘
    // ==========================================
    // 典型的 CUDA 线程块划分：每块 256 个线程，计算出需要的网格数
    int blockSize = 256;
    int gridSize = (total_elements + blockSize - 1) / blockSize;
    float scale = 1.0f / samples_per_pulse; // IFFT 归一化系数

    // 发射 Kernel 到 GPU！
    complex_multiply_conjugate_kernel<<<gridSize, blockSize>>>(
        echo_fft.data(),      // 复用 echo_fft 显存存放相乘结果，节省内存
        echo_fft.data(), 
        waveform_fft.data(), 
        samples_per_pulse, 
        total_elements, 
        scale
    );
    // 强制 CPU 等待 GPU 算完
    cudaDeviceSynchronize();

    // ==========================================
    // 5. 执行逆向 FFT (CUFFT_INVERSE) 回到时域
    // ==========================================
    cufftExecC2C(plan_batch, echo_fft.data(), out.data(), CUFFT_INVERSE);

    // 6. 销毁执行计划，释放资源
    cufftDestroy(plan_1d);
    cufftDestroy(plan_batch);
}

} // namespace radartools
} // namespace cusignal