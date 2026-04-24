#include "cusignal/gpu/wavelets.h"
#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace wavelets {

using GpuComplex = cusignal::core::Complex64;

template <typename T>
__device__ inline T wavelet_coeff(T value) {
    return value;
}

template <>
__device__ inline GpuComplex wavelet_coeff(GpuComplex value) {
    return cusignal::core::conj(value);
}

// ==========================================
// 1. cwt 连续小波变换 (并发算子)
// ==========================================
template <typename T>
__global__ void cwt_correlate_kernel(
    T* out_row, const float* data, const T* wavelet, 
    int N_data, int N_wavelet, int shift) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N_data) {
        T sum = T(0.0f); 
        // 使用滑动互相关代替 Python 中的 cp.conj(wavelet)[::-1] 后卷积
        for (int j = 0; j < N_wavelet; ++j) {
            int data_idx = idx + j - shift;
            if (data_idx >= 0 && data_idx < N_data) {
                sum += data[data_idx] * wavelet_coeff(wavelet[N_wavelet - 1 - j]); 
            }
        }
        out_row[idx] = sum;
    }
}

template<typename T>
cusignal::core::DeviceArray<T> cwt(
    const cusignal::core::DeviceArray<float>& data,
    std::function<cusignal::core::DeviceArray<T>(int, float)> wavelet_func,
    const cusignal::core::DeviceArray<float>& widths)
{
    if (!wavelet_func) {
        throw std::invalid_argument("cwt requires a valid wavelet function");
    }
    int N_data = data.size();
    int num_widths = widths.size();
    if (N_data <= 0) {
        throw std::invalid_argument("cwt requires non-empty input data");
    }
    if (num_widths <= 0) {
        throw std::invalid_argument("cwt requires at least one width");
    }
    cusignal::core::DeviceArray<T> output(std::vector<size_t>{(size_t)num_widths, (size_t)N_data});
    
    std::vector<float> h_widths(num_widths);
    cudaMemcpy(h_widths.data(), widths.data(), num_widths * sizeof(float), cudaMemcpyDeviceToHost);
    
    int blockSize = 256;
    int gridSize = (N_data + blockSize - 1) / blockSize;
    
    for (int ind = 0; ind < num_widths; ++ind) {
        float width = h_widths[ind];
        if (!(width > 0.0f)) {
            throw std::invalid_argument("cwt widths must be strictly positive");
        }
        // 严格对齐 Python 源码：N = min(10 * int(width), len(data))
        int N_wavelet = std::max(1, std::min((int)(10.0f * width), N_data));
        
        auto d_wavelet = wavelet_func(N_wavelet, width);
        if (d_wavelet.size() != static_cast<size_t>(N_wavelet)) {
            throw std::invalid_argument("cwt wavelet function returned unexpected length");
        }
        int shift = N_wavelet / 2; // mode="same" 的截断偏移
        
        T* out_row_ptr = output.data() + ind * N_data;
        
        cwt_correlate_kernel<T><<<gridSize, blockSize>>>(
            out_row_ptr, data.data(), d_wavelet.data(), 
            N_data, N_wavelet, shift);
            
        cudaDeviceSynchronize();
    }
    
    return output;
}

// 显式实例化 (支撑赛题可能要求的 float 和 complex 类型)
template cusignal::core::DeviceArray<float> cwt<float>(
    const cusignal::core::DeviceArray<float>&, 
    std::function<cusignal::core::DeviceArray<float>(int, float)>, 
    const cusignal::core::DeviceArray<float>&);

template cusignal::core::DeviceArray<GpuComplex> cwt<GpuComplex>(
    const cusignal::core::DeviceArray<float>&, 
    std::function<cusignal::core::DeviceArray<GpuComplex>(int, float)>, 
    const cusignal::core::DeviceArray<float>&);


// ==========================================
// 2. morlet 复小波
// ==========================================
__global__ void morlet_kernel(GpuComplex* out, int M, float w, float s, bool complete) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        if (M == 1) {
            GpuComplex temp(1.0f, 0.0f);
            if (complete) {
                temp -= GpuComplex(expf(-0.5f * w * w), 0.0f);
            }
            out[i] = temp * powf(M_PI, -0.25f);
            return;
        }
        // 严格对齐 cusignal 源码里的 ElementwiseKernel 边界
        float start = -s * 2.0f * M_PI;
        float end = s * 2.0f * M_PI;
        float delta = (end - start) / (float)(M - 1);
        float x = start + delta * i;

        GpuComplex temp(cosf(w * x), sinf(w * x));
        if (complete) {
            temp -= GpuComplex(expf(-0.5f * w * w), 0.0f);
        }
        
        float gauss = expf(-0.5f * x * x) * powf(M_PI, -0.25f);
        out[i] = GpuComplex(temp.real() * gauss, temp.imag() * gauss);
    }
}

cusignal::core::DeviceArray<GpuComplex> morlet(int M, float w, float s, bool complete) {
    if (M <= 0) {
        throw std::invalid_argument("morlet requires M > 0");
    }
    if (!(s > 0.0f)) {
        throw std::invalid_argument("morlet requires s > 0");
    }
    cusignal::core::DeviceArray<GpuComplex> out(std::vector<size_t>{(size_t)M});
    int blockSize = 256;
    int gridSize = (M + blockSize - 1) / blockSize;
    morlet_kernel<<<gridSize, blockSize>>>(out.data(), M, w, s, complete);
    cudaDeviceSynchronize();
    return out;
}


// ==========================================
// 3. qmoflet (实为 qmf)
// ==========================================
__global__ void qmf_kernel(float* out, const float* hk, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // 严格对齐 cusignal 源码：( _ind.size() - ( i + 1 ) ) * sign;
        float sign = (i & 1) ? -1.0f : 1.0f;
        out[i] = hk[N - 1 - i] * sign;
    }
}

cusignal::core::DeviceArray<float> qmoflet(const cusignal::core::DeviceArray<float>& hk) {
    int N = hk.size();
    if (N <= 0) {
        throw std::invalid_argument("qmoflet requires non-empty input");
    }
    cusignal::core::DeviceArray<float> out(hk.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    qmf_kernel<<<gridSize, blockSize>>>(out.data(), hk.data(), N);
    cudaDeviceSynchronize();
    return out;
}


// ==========================================
// 4. cwtlet
// ==========================================
__global__ void cwtlet_sum_kernel(float* sum, int M)
{
    __shared__ float shared[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float center = 0.5f * static_cast<float>(M - 1);
    const float scale = fmaxf(1.0f, static_cast<float>(M) / 8.0f);
    const float norm = 2.0f / (sqrtf(3.0f * scale) * powf(static_cast<float>(M_PI), 0.25f));
    float value = 0.0f;
    if (idx < M) {
        const float x = (static_cast<float>(idx) - center) / scale;
        value = norm * (1.0f - x * x) * expf(-0.5f * x * x);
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
        atomicAdd(sum, shared[0]);
    }
}

__global__ void cwtlet_fill_kernel(float* out, int M, float mean)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        const float center = 0.5f * static_cast<float>(M - 1);
        const float scale = fmaxf(1.0f, static_cast<float>(M) / 8.0f);
        const float norm = 2.0f / (sqrtf(3.0f * scale) * powf(static_cast<float>(M_PI), 0.25f));
        const float x = (static_cast<float>(idx) - center) / scale;
        out[idx] = norm * (1.0f - x * x) * expf(-0.5f * x * x) - mean;
    }
}

cusignal::core::DeviceArray<float> cwtlet(int M) {
    if (M <= 0) {
        throw std::invalid_argument("cwtlet requires M > 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(M)});
    const int blockSize = 256;
    const int gridSize = (M + blockSize - 1) / blockSize;
    float* d_sum = nullptr;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));
    cwtlet_sum_kernel<<<gridSize, blockSize>>>(d_sum, M);
    cudaDeviceSynchronize();
    float h_sum = 0.0f;
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_sum);
    cwtlet_fill_kernel<<<gridSize, blockSize>>>(out.data(), M, h_sum / static_cast<float>(M));
    cudaDeviceSynchronize();
    return out;
}

} // namespace wavelets
} // namespace gpu
} // namespace cusignal
