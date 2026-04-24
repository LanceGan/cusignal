#include "cusignal/gpu/waveforms.h"
#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace waveforms {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kEps = 1e-8f;

int resolve_chirp_method(const std::string& method) {
    if (method == "linear") {
        return 0;
    }
    if (method == "quadratic") {
        return 1;
    }
    if (method == "logarithmic") {
        return 2;
    }
    if (method == "hyperbolic") {
        return 3;
    }
    throw std::invalid_argument("chirp method must be 'linear', 'quadratic', 'logarithmic', or 'hyperbolic'");
}

void validate_chirp_parameters(float f0, float t1, float f1, int method_id) {
    if (t1 == 0.0f) {
        throw std::invalid_argument("chirp requires t1 != 0");
    }
    if (method_id == 2) {
        if (std::fabs(f0) < kEps || std::fabs(f1) < kEps || f0 * f1 < 0.0f) {
            throw std::invalid_argument("chirp logarithmic requires f0 and f1 to be nonzero and have the same sign");
        }
    }
    if (method_id == 3) {
        if (std::fabs(f0) < kEps || std::fabs(f1) < kEps) {
            throw std::invalid_argument("chirp hyperbolic requires f0 and f1 to be nonzero");
        }
    }
}

}  // namespace

// ==========================================
// Kernel 1: 线性调频波 (Chirp)
// ==========================================
__global__ void linspace_kernel(float* out, float start, float step, int num) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num) {
        out[idx] = start + idx * step;
    }
}

cusignal::core::DeviceArray<float> linspace(float start, float stop, int num, bool endpoint) {
    if (num <= 0) {
        throw std::invalid_argument("linspace requires num > 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)num});
    if (num == 1) {
        std::vector<float> host(1, start);
        out.to_device(host);
        return out;
    }
    float step = endpoint ? (stop - start) / static_cast<float>(num - 1)
                          : (stop - start) / static_cast<float>(num);
    int blockSize = 256;
    int gridSize = (num + blockSize - 1) / blockSize;
    linspace_kernel<<<gridSize, blockSize>>>(out.data(), start, step, num);
    cudaDeviceSynchronize();
    return out;
}

__global__ void chirp_kernel(
    float* out,
    const float* t,
    float f0,
    float t1,
    float f1,
    float phi,
    int method_id,
    bool vertex_zero,
    int N,
    int* error_flag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float time = t[idx];
        float phase_cycles = 0.0f;
        if (method_id == 0) {
            float beta = (f1 - f0) / t1;
            phase_cycles = f0 * time + 0.5f * beta * time * time;
        } else if (method_id == 1) {
            float beta = (f1 - f0) / (t1 * t1);
            if (vertex_zero) {
                phase_cycles = f0 * time + beta * time * time * time / 3.0f;
            } else {
                phase_cycles = f1 * time - beta * (t1 * t1 * time - t1 * time * time + time * time * time / 3.0f);
            }
        } else if (method_id == 2) {
            if (fabsf(f1 - f0) < kEps) {
                phase_cycles = f0 * time;
            } else {
                float ratio = f1 / f0;
                float beta = t1 / logf(ratio);
                phase_cycles = beta * f0 * (powf(ratio, time / t1) - 1.0f);
            }
        } else {
            if (fabsf(f1 - f0) < kEps) {
                phase_cycles = f0 * time;
            } else {
                float B = f0 - f1;
                float C = f1 * t1;
                float denom = B * time + C;
                phase_cycles = (fabsf(denom) < kEps || fabsf(C) < kEps)
                                   ? NAN
                                   : (f0 * f1 * t1 / B) * logf(fabsf(denom / C));
            }
        }
        float phase = 2.0f * M_PI * phase_cycles;
        const float value = cosf(phase + phi);
        if (!isfinite(value)) {
            atomicExch(error_flag, 1);
        }
        out[idx] = value;
    }
}

cusignal::core::DeviceArray<float> chirp(const cusignal::core::DeviceArray<float>& t, float f0, float t1, float f1, const std::string& method, float phi, bool vertex_zero) {
    const int method_id = resolve_chirp_method(method);
    validate_chirp_parameters(f0, t1, f1, method_id);
    int N = t.size();
    cusignal::core::DeviceArray<float> out(t.shape());
    float phi_rad = phi * kPi / 180.0f; // 转弧度
    int* d_error_flag = nullptr;
    cudaMalloc(&d_error_flag, sizeof(int));
    cudaMemset(d_error_flag, 0, sizeof(int));
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    chirp_kernel<<<gridSize, blockSize>>>(out.data(), t.data(), f0, t1, f1, phi_rad, method_id, vertex_zero, N, d_error_flag);
    cudaDeviceSynchronize();

    int h_error_flag = 0;
    cudaMemcpy(&h_error_flag, d_error_flag, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_error_flag);
    if (h_error_flag != 0) {
        throw std::invalid_argument("chirp encountered non-finite phase evaluation");
    }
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
    if (fc < 0.0f) {
        throw std::invalid_argument("gausspulse requires fc >= 0");
    }
    if (bw <= 0.0f) {
        throw std::invalid_argument("gausspulse requires bw > 0");
    }
    if (bwr >= 0.0f) {
        throw std::invalid_argument("gausspulse requires bwr < 0");
    }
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
    if (duty < 0.0f || duty > 1.0f) {
        throw std::invalid_argument("square duty must be in [0, 1]");
    }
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
    if (width < 0.0f || width > 1.0f) {
        throw std::invalid_argument("sawtooth width must be in [0, 1]");
    }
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
    if (num_samples <= 0) {
        throw std::invalid_argument("unit_pulse requires num_samples > 0");
    }
    if (target_idx < 0 || target_idx >= num_samples) {
        throw std::invalid_argument("unit_pulse idx out of range");
    }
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
