#include "cusignal/radartools.h"
#include <cufft.h>
#include <cmath>

namespace cusignal {
namespace radartools {

#define PI 3.14159265358979323846f

// ==========================================
// 1. 转置 + 周期性 Hamming 窗 (精确对齐 fftbins=True)
// ==========================================
__global__ void transpose_and_window_kernel(
    cuFloatComplex* d_out, 
    const cuFloatComplex* d_in, 
    int num_pulses, 
    int samples_per_pulse)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_pulses * samples_per_pulse;
    
    if (idx < total) {
        int row = idx / samples_per_pulse; 
        int col = idx % samples_per_pulse; 

        // 【核心修复】：分母是 num_pulses，而不是 num_pulses - 1！
        float w = 0.54f - 0.46f * cosf((2.0f * PI * row) / num_pulses);
        
        cuFloatComplex val = d_in[idx];
        val.x *= w;
        val.y *= w;
        
        int transposed_idx = col * num_pulses + row;
        d_out[transposed_idx] = val;
    }
}

// ==========================================
// 2. 纯净转置回来 (彻底移除自作聪明的 fftshift)
// ==========================================
__global__ void transpose_back_kernel(
    cuFloatComplex* d_out, 
    const cuFloatComplex* d_in, 
    int num_pulses, 
    int samples_per_pulse)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_pulses * samples_per_pulse;
    
    if (idx < total) {
        int col = idx / num_pulses; 
        int row = idx % num_pulses; 

        int original_idx = row * samples_per_pulse + col;
        d_out[original_idx] = d_in[idx];
    }
}

// ==========================================
// 3. 控制逻辑
// ==========================================
void pulse_doppler(
    const cusignal::core::DeviceArray<cuFloatComplex>& input,
    cusignal::core::DeviceArray<cuFloatComplex>& out,
    int num_pulses,
    int samples_per_pulse)
{
    int total_elements = num_pulses * samples_per_pulse;
    int blockSize = 256;
    int gridSize = (total_elements + blockSize - 1) / blockSize;

    cusignal::core::DeviceArray<cuFloatComplex> d_transposed(total_elements);

    transpose_and_window_kernel<<<gridSize, blockSize>>>(
        d_transposed.data(), input.data(), num_pulses, samples_per_pulse
    );
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, num_pulses, CUFFT_C2C, samples_per_pulse);
    cufftExecC2C(plan, d_transposed.data(), d_transposed.data(), CUFFT_FORWARD);
    cufftDestroy(plan);
    cudaDeviceSynchronize();

    transpose_back_kernel<<<gridSize, blockSize>>>(
        out.data(), d_transposed.data(), num_pulses, samples_per_pulse
    );
    cudaDeviceSynchronize();
}

} // namespace radartools
} // namespace cusignal