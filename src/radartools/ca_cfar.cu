#include "cusignal/radartools.h"
#include <cmath>
#include <tuple>
#include <stdexcept>
#include <cstdint> // 引入 uint8_t

namespace cusignal {
namespace gpu {
namespace radartools {

inline float cfar_alpha(float pfa, int N) {
    return N * (std::pow(pfa, -1.0f / N) - 1.0f);
}

__global__ void ca_cfar_kernel(
    float* d_threshold,
    uint8_t* d_mask, // 【修改】: bool* -> uint8_t*
    const float* d_x,
    int size,
    int num_guard_cells,
    int num_train_cells,
    float alpha)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int margin = num_guard_cells + num_train_cells;

        if (idx < margin || idx >= size - margin) {
            d_threshold[idx] = 1e30f; 
            d_mask[idx] = 0;      // 【修改】: false -> 0
            return;
        }

        float sum = 0.0f;
        for (int i = 1; i <= num_train_cells; ++i) {
            sum += d_x[idx - num_guard_cells - i];
            sum += d_x[idx + num_guard_cells + i];
        }

        float avg = sum / (2.0f * num_train_cells);
        float threshold = avg * alpha;

        d_threshold[idx] = threshold;
        d_mask[idx] = (d_x[idx] > threshold) ? 1 : 0; // 【修改】: 赋值 1 或 0
    }
}

// 【修改】：返回类型中的 bool -> uint8_t
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa)
{
    int size = x.size(); 
    if (size == 0) {
        throw std::invalid_argument("Input array 'x' is empty.");
    }

    cusignal::core::DeviceArray<float> threshold(x.shape());
    cusignal::core::DeviceArray<uint8_t> mask(x.shape()); // 【修改】: bool -> uint8_t

    int N = 2 * num_train_cells;
    float alpha = cfar_alpha(pfa, N);

    int blockSize = 256;
    int gridSize = (size + blockSize - 1) / blockSize;

    ca_cfar_kernel<<<gridSize, blockSize>>>(
        threshold.data(),
        mask.data(),
        x.data(),
        size,
        num_guard_cells,
        num_train_cells,
        alpha
    );
    
    cudaDeviceSynchronize();

    return std::make_tuple(std::move(threshold), std::move(mask));
}

} // namespace radartools
} // namespace gpu
} // namespace cusignal
