#include "cusignal/gpu/waveforms.h"
#include <cmath>

namespace cusignal {
namespace gpu {
namespace waveforms {

// ==========================================
// Kernel 1: 线性调频波 (Chirp)
// ==========================================
__global__ void linspace_kernel(float* out, float start, float step, int num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num) {
        out[idx] = start + idx * step;
    }
}

cusignal::core::DeviceArray<float> linspace(float start, float stop, int num) {
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)num});
    float step = (stop - start) / (num - 1);
    int blockSize = 256;
    int gridSize = (num + blockSize - 1) / blockSize;
    linspace_kernel<<<gridSize, blockSize>>>(out.data(), start, step, num);
    cudaDeviceSynchronize();
    return out;
}

__global__ void chirp_linear_kernel(float* out, const float* t, float f0, float t1, float f1, float phi, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float time = t[idx];
        float beta = (f1 - f0) / t1;
        // 核心相位方程: 2 * pi * (f0 * t + 0.5 * beta * t^2)
        float phase = 2.0f * M_PI * (f0 * time + 0.5f * beta * time * time);
        out[idx] = cosf(phase + phi);
    }
}

cusignal::core::DeviceArray<float> chirp(const cusignal::core::DeviceArray<float>& t, float f0, float t1, float f1, const std::string& method, float phi) {
    int N = t.size();
    cusignal::core::DeviceArray<float> out(t.shape());
    float phi_rad = phi * M_PI / 180.0f; // 转弧度
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    chirp_linear_kernel<<<gridSize, blockSize>>>(out.data(), t.data(), f0, t1, f1, phi_rad, N);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// Kernel 2: 高斯脉冲 (Gauss Pulse)
// ==========================================
__global__ void gausspulse_kernel(float* out, const float* t, int N, float fc, float bw, float bwr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float time = t[idx];
        float ref = powf(10.0f, bwr / 20.0f);
        float a = -powf(M_PI * fc * bw, 2.0f) / (4.0f * logf(ref));
        float envelope = expf(-a * time * time);
        float carrier = cosf(2.0f * M_PI * fc * time);
        out[idx] = envelope * carrier;
    }
}

cusignal::core::DeviceArray<float> gausspulse(
    const cusignal::core::DeviceArray<float>& t, float fc, float bw, float bwr) 
{
    int N = t.size();
    cusignal::core::DeviceArray<float> out(t.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    gausspulse_kernel<<<gridSize, blockSize>>>(out.data(), t.data(), N, fc, bw, bwr);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// Kernel 3: 方波 (Square) 
// ==========================================
__global__ void square_kernel(float* out, const float* t_phase, int N, float duty) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float phase = t_phase[idx];
        float mod = fmodf(phase, 2.0f * M_PI);
        if (mod < 0.0f) mod += 2.0f * M_PI;
        // 如果在占空比周期内为1，否则为-1
        out[idx] = (mod < 2.0f * M_PI * duty) ? 1.0f : -1.0f;
    }
}

cusignal::core::DeviceArray<float> square(const cusignal::core::DeviceArray<float>& t, float duty) 
{
    int N = t.size();
    cusignal::core::DeviceArray<float> out(t.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    square_kernel<<<gridSize, blockSize>>>(out.data(), t.data(), N, duty);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// Kernel 4: 锯齿波/三角波 (Sawtooth)
// ==========================================
__global__ void sawtooth_kernel(float* out, const float* t_phase, int N, float width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float phase = t_phase[idx];
        float mod = fmodf(phase, 2.0f * M_PI);
        if (mod < 0.0f) mod += 2.0f * M_PI;
        
        float t_norm = mod / (2.0f * M_PI); // 归一化到 0.0 ~ 1.0
        
        // 绝对防止浮点除零爆炸
        if (t_norm < width) {
            out[idx] = (width <= 0.0f) ? 1.0f : -1.0f + 2.0f * t_norm / width;
        } else {
            out[idx] = (width >= 1.0f) ? -1.0f : 1.0f - 2.0f * (t_norm - width) / (1.0f - width);
        }
    }
}

cusignal::core::DeviceArray<float> sawtooth(const cusignal::core::DeviceArray<float>& t, float width) 
{
    int N = t.size();
    cusignal::core::DeviceArray<float> out(t.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    sawtooth_kernel<<<gridSize, blockSize>>>(out.data(), t.data(), N, width);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// Kernel 5: 单位脉冲 (Unit Pulse)
// ==========================================
__global__ void unit_pulse_kernel(float* out, int N, int target_idx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (idx == target_idx) ? 1.0f : 0.0f;
    }
}

cusignal::core::DeviceArray<float> unit_pulse(int num_samples, int target_idx) 
{
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)num_samples});
    int blockSize = 256;
    int gridSize = (num_samples + blockSize - 1) / blockSize;
    unit_pulse_kernel<<<gridSize, blockSize>>>(out.data(), num_samples, target_idx);
    cudaDeviceSynchronize();
    return out;
}

} // namespace waveforms
} // namespace gpu
} // namespace cusignal
