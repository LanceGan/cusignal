#include "cusignal/radartools.h"
#include <cmath>

namespace cusignal {
namespace radartools {

// 1. 强制使用 double 计算乘子，对齐 Python 的 float64
double cfar_alpha_double(double pfa, int n) {
    return n * (std::pow(pfa, -1.0 / n) - 1.0);
}

// 2. Kernel 内部使用 double 累加
__global__ void ca_cfar_kernel(
    float* d_threshold,
    const float* d_power,
    int total_elements,
    int num_guard,
    int num_train,
    double alpha) // 接收 double
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < total_elements) {
        int margin = num_guard + num_train;
        if (idx < margin || idx >= total_elements - margin) {
            d_threshold[idx] = 1e30f; 
            return;
        }

        // 【核心修复】：使用 double 累加，防止百万级数字导致 float32 尾数被截断！
        double noise_sum = 0.0;
        
        for (int i = 1; i <= num_train; ++i) {
            noise_sum += static_cast<double>(d_power[idx - num_guard - i]);
        }
        for (int i = 1; i <= num_train; ++i) {
            noise_sum += static_cast<double>(d_power[idx + num_guard + i]);
        }

        double noise_avg = noise_sum / (2.0 * num_train);
        
        // 算完后，强转回 float 存入显存
        d_threshold[idx] = static_cast<float>(alpha * noise_avg);
    }
}

// 3. 调度器更新
void ca_cfar(
    const cusignal::core::DeviceArray<float>& input_power,
    cusignal::core::DeviceArray<float>& out_threshold,
    int num_guard_cells,
    int num_train_cells,
    float pfa)
{
    int total_elements = input_power.size();
    int n_total = num_train_cells * 2; 
    
    // 【核心修复】：Host 端传 double 给 Kernel
    double alpha = cfar_alpha_double(static_cast<double>(pfa), n_total);

    int blockSize = 256;
    int gridSize = (total_elements + blockSize - 1) / blockSize;

    ca_cfar_kernel<<<gridSize, blockSize>>>(
        out_threshold.data(), input_power.data(), total_elements,
        num_guard_cells, num_train_cells, alpha
    );
    cudaDeviceSynchronize();
}

} // namespace radartools
} // namespace cusignal