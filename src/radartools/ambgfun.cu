#include "cusignal/radartools.h"
#include <cufft.h>
#include <stdexcept>
#include <vector>
#include <string>
#include <algorithm>
#include <cctype>

namespace cusignal {
namespace gpu {
namespace radartools {

// 辅助函数：字符串转小写
std::string to_lower_ambg(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return s;
}

// ==========================================
// Kernel 1: 升级支持“互模糊” (Cross-Ambiguity)
// 物理意义：x[n] * conj(y[n - tau])
// ==========================================
__global__ void compute_lagged_product_kernel(
    cuFloatComplex* d_out, 
    const cuFloatComplex* d_x, 
    const cuFloatComplex* d_y, // 【新增】：独立的 y 阵列指针
    int N) 
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int tau_idx = blockIdx.y * blockDim.y + threadIdx.y; 

    int num_delays = 2 * N - 1;

    if (n < N && tau_idx < num_delays) {
        int tau = tau_idx - (N - 1); 
        int n_minus_tau = n - tau;
        
        cuFloatComplex val = make_cuFloatComplex(0.0f, 0.0f);

        if (n_minus_tau >= 0 && n_minus_tau < N) {
            cuFloatComplex x_n = d_x[n];
            // 【核心变更】：从 d_y 中读取延迟数据
            cuFloatComplex y_n_tau = d_y[n_minus_tau]; 
            
            // 复数乘法: x[n] * conj(y[n-tau])
            val.x = x_n.x * y_n_tau.x + x_n.y * y_n_tau.y;
            val.y = x_n.y * y_n_tau.x - x_n.x * y_n_tau.y;
        }

        int out_idx = tau_idx * N + n;
        d_out[out_idx] = val;
    }
}

// ==========================================
// Kernel 2: 二维矩阵的转置与多普勒 FFT Shift
// 将 (2N-1)xN 矩阵转置为 Nx(2N-1)，同时把零频拨回中心
// ==========================================
__global__ void transpose_and_fftshift_kernel(
    cuFloatComplex* d_out,
    const cuFloatComplex* d_in,
    int num_delays,
    int N)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // 对应原来的 n (长度 N)
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // 对应原来的 tau_idx (长度 num_delays)

    if (col < N && row < num_delays) {
        // 1. 读取执行过 FFT 后的原始数据
        int in_idx = row * N + col;
        cuFloatComplex val = d_in[in_idx];

        // 2. 执行 FFT Shift：把 0 频从边缘搬到中间
        // 在长度为 N 的多普勒频域上，把前半段和后半段对调
        int shifted_col = (col + N / 2) % N;

        // 3. 转置写入输出矩阵：输出形状为 (N 行，num_delays 列)
        // 这对应了 Python 中 (多普勒, 延迟) 的排列顺序
        int out_idx = shifted_col * num_delays + row;
        d_out[out_idx] = val;
    }
}

// ==========================================
// Host 端：100% 像素级对齐 cusignal 官方 API
// ==========================================
cusignal::core::DeviceArray<cuFloatComplex> ambgfun(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    float fs,                                                       // 删掉 = 1.0f
    float prf,                                                      // 删掉 = 1.0f
    const cusignal::core::DeviceArray<cuFloatComplex>* y,           // 删掉 = nullptr
    const std::string& cut,                                         // 删掉 = "2d"
    float cutValue)                                        // 剖面值
{
    int N = x.size();
    if (N == 0) {
        throw std::invalid_argument("Input waveform cannot be empty.");
    }

    // 1. 拦截未实现的 1D 切片请求 (防爆雷机制)
    std::string cut_lower = to_lower_ambg(cut);
    if (cut_lower != "2d") {
        throw std::invalid_argument("Currently only cut='2d' is supported in this C++ acceleration port.");
    }

    // 2. 互模糊逻辑路由
    // 如果没有传 y，那么 d_y 的指针就指向 x 的显存地址，自动回退到"自模糊"！
    const cuFloatComplex* d_y_ptr = (y != nullptr) ? y->data() : x.data();

    int num_delays = 2 * N - 1;
    cusignal::core::DeviceArray<cuFloatComplex> d_temp(
        std::vector<size_t>{(size_t)num_delays, (size_t)N});

    dim3 block_dim(16, 16);
    dim3 grid_dim((N + block_dim.x - 1) / block_dim.x, 
                  (num_delays + block_dim.y - 1) / block_dim.y);

    // 3. 将分离的 x 和 y 指针推入算力引擎
    compute_lagged_product_kernel<<<grid_dim, block_dim>>>(
        d_temp.data(), x.data(), d_y_ptr, N
    );
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, N, CUFFT_C2C, num_delays);
    cufftExecC2C(plan, d_temp.data(), d_temp.data(), CUFFT_FORWARD);
    cufftDestroy(plan);
    cudaDeviceSynchronize();

    cusignal::core::DeviceArray<cuFloatComplex> out_ambg(
        std::vector<size_t>{(size_t)N, (size_t)num_delays});

    transpose_and_fftshift_kernel<<<grid_dim, block_dim>>>(
        out_ambg.data(), d_temp.data(), num_delays, N
    );
    cudaDeviceSynchronize();

    return out_ambg;
}

} // namespace radartools
} // namespace gpu
} // namespace cusignal
