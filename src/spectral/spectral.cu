#include "cusignal/spectral.h"
#include <cufft.h>
#include <math.h>

namespace cusignal {
namespace spectral {

#define PI_F 3.14159265358979323846f

// 1. 提取滑窗、去直流均值 (detrend='constant')、乘以 Hann 窗
__global__ void stft_prepare_kernel(cufftReal* batched_frames, const float* in, int N, int nperseg, int step, int num_frames) {
    // 采用 1D Grid: blockIdx.x 为时间帧, threadIdx.x 为帧内偏移 (最大 128)
    int f_idx = blockIdx.x;
    int t_idx = threadIdx.x;

    if (f_idx < num_frames && t_idx < nperseg) {
        // SciPy spectrogram 默认无 boundary padding, 从原信号直接安全截取
        int sig_idx = f_idx * step + t_idx;

        float val = 0.0f;
        if (sig_idx < N) val = in[sig_idx];

        // 共享内存缓存当前帧的所有数据
        extern __shared__ float s_frame[];
        s_frame[t_idx] = val;
        __syncthreads();

        // 极其暴力的单线程均值求和 (128次循环对于单个 CUDA Core 来说仅需约1微秒, 足够快且避免了规约代码的复杂)
        __shared__ float s_mean;
        if (t_idx == 0) {
            float sum = 0.0f;
            for (int i = 0; i < nperseg; ++i) {
                sum += s_frame[i];
            }
            s_mean = sum / nperseg;
        }
        __syncthreads();

        // 去除均值 (Detrend) 并应用 Hann 窗
        float detrended = val - s_mean;
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * t_idx / nperseg);
        
        batched_frames[f_idx * nperseg + t_idx] = detrended * w;
    }
}

// 2. 将复数 FFT 结果转换为 PSD
__global__ void stft_power_kernel(float* out_matrix, const cufftComplex* fft_out, int num_frames, int n_freqs, float fs, float window_energy) {
    int freq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int f_idx = blockIdx.y;

    if (f_idx < num_frames && freq_idx < n_freqs) {
        cufftComplex c = fft_out[f_idx * n_freqs + freq_idx];
        float power = (c.x * c.x + c.y * c.y);

        power *= (1.0f / (fs * window_energy));

        if (freq_idx > 0 && freq_idx < n_freqs - 1) {
            power *= 2.0f;
        }

        // Row-Major: freq_idx * num_frames + f_idx
        out_matrix[freq_idx * num_frames + f_idx] = power;
    }
}

// ==========================================
// 调度控制层
// ==========================================
void spectrogram_power(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out_matrix,
    float fs, int nperseg, int noverlap)
{
    int N = in.size();
    int step = nperseg - noverlap;
    
    // 【核心修复】：严谨对齐 SciPy spectrogram 的帧数计算公式 (无 Padding)！
    int num_frames = (N - nperseg) / step + 1; // (2000 - 128) / 64 + 1 = 30 帧
    int n_freqs = nperseg / 2 + 1; // 128 / 2 + 1 = 65

    float window_energy = 0.0f;
    for (int i = 0; i < nperseg; ++i) {
        float w = 0.5f - 0.5f * cosf(2.0f * PI_F * i / nperseg);
        window_energy += w * w;
    }

    cufftReal* d_frames;
    cufftComplex* d_fft;
    cudaMalloc(&d_frames, num_frames * nperseg * sizeof(cufftReal));
    cudaMalloc(&d_fft, num_frames * n_freqs * sizeof(cufftComplex));

    // 使用一维 Grid，每一个 Block 处理一帧，完美贴合 Shared Memory
    dim3 prep_block(nperseg, 1);
    dim3 prep_grid(num_frames, 1);
    size_t shared_mem_size = nperseg * sizeof(float);
    stft_prepare_kernel<<<prep_grid, prep_block, shared_mem_size>>>(d_frames, in.data(), N, nperseg, step, num_frames);
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, nperseg, CUFFT_R2C, num_frames);
    cufftExecR2C(plan, d_frames, d_fft);
    cufftDestroy(plan);
    cudaDeviceSynchronize();

    dim3 pow_block(128, 1);
    dim3 pow_grid((n_freqs + pow_block.x - 1) / pow_block.x, num_frames);
    stft_power_kernel<<<pow_grid, pow_block>>>(out_matrix.data(), d_fft, num_frames, n_freqs, fs, window_energy);
    cudaDeviceSynchronize();

    cudaFree(d_frames);
    cudaFree(d_fft);
}

} // namespace spectral
} // namespace cusignal