#include "cusignal/radartools.h"
#include <cufft.h>

namespace cusignal {
namespace radartools {

// 1. Kernel A: 延迟相乘 (Lagged Product)
// 负责计算波形与自身延迟副本的共轭乘积
__global__ void compute_lagged_product_kernel(
    cuFloatComplex* d_out, 
    const cuFloatComplex* d_in, 
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_delays = 2 * N - 1;
    int total_elements = num_delays * N;
    
    if (idx < total_elements) {
        int m_idx = idx / N; // 延迟维度索引 0 到 2N-2
        int n = idx % N;     // 时间维度索引 0 到 N-1
        
        // 映射到实际的延迟量: -(N-1) 到 (N-1)
        int m = m_idx - (N - 1); 
        int n_minus_m = n - m;
        
        // 如果延迟后的索引还在波形范围内，则相乘；否则补零
        if (n_minus_m >= 0 && n_minus_m < N) {
            cuFloatComplex x_n = d_in[n];
            cuFloatComplex x_n_m = d_in[n_minus_m];
            
            // 复数乘法: x[n] * conj(x[n-m])
            cuFloatComplex val;
            val.x = x_n.x * x_n_m.x + x_n.y * x_n_m.y;
            val.y = x_n.y * x_n_m.x - x_n.x * x_n_m.y;
            d_out[idx] = val;
        } else {
            d_out[idx] = {0.0f, 0.0f};
        }
    }
}

// 2. Kernel B: 零频移位 (FFT Shift)
// 将多普勒维度的零频移到矩阵中间
__global__ void fftshift_doppler_kernel(
    cuFloatComplex* d_out,
    const cuFloatComplex* d_in,
    int num_delays,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = num_delays * N;
    
    if (idx < total_elements) {
        int m_idx = idx / N;
        int k = idx % N;
        
        int shifted_k = (k + N / 2) % N;
        int original_idx = m_idx * N + k;
        int shifted_idx = m_idx * N + shifted_k;
        
        d_out[shifted_idx] = d_in[original_idx];
    }
}

// 3. 调度逻辑
void ambgfun(
    const cusignal::core::DeviceArray<cuFloatComplex>& input_waveform,
    cusignal::core::DeviceArray<cuFloatComplex>& out_ambg,
    int N)
{
    int num_delays = 2 * N - 1;
    int total_elements = num_delays * N;
    
    int blockSize = 256;
    int gridSize = (total_elements + blockSize - 1) / blockSize;

    // 申请临时显存
    cusignal::core::DeviceArray<cuFloatComplex> d_temp(total_elements);

    // 步骤一：计算延迟共轭相乘矩阵
    compute_lagged_product_kernel<<<gridSize, blockSize>>>(
        d_temp.data(), input_waveform.data(), N
    );
    cudaDeviceSynchronize();

    // 步骤二：沿着多普勒维度 (大小为 N) 执行批量 1D FFT
    cufftHandle plan;
    cufftPlan1d(&plan, N, CUFFT_C2C, num_delays);
    cufftExecC2C(plan, d_temp.data(), d_temp.data(), CUFFT_FORWARD);
    cufftDestroy(plan);
    cudaDeviceSynchronize();

    // 步骤三：执行 FFT Shift
    fftshift_doppler_kernel<<<gridSize, blockSize>>>(
        out_ambg.data(), d_temp.data(), num_delays, N
    );
    cudaDeviceSynchronize();
}

} // namespace radartools
} // namespace cusignal