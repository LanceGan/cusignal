#include "cusignal/gpu/radartools.h"
#include <cmath>
#include <vector>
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

std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa)
{
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }

    const int rows = static_cast<int>(x.shape()[0]);
    const int cols = static_cast<int>(x.shape()[1]);
    const int guard_x = guard_cells.first;
    const int guard_y = guard_cells.second;
    const int ref_x = reference_cells.first;
    const int ref_y = reference_cells.second;
    if (rows - 2 * guard_x - 2 * ref_x <= 0 || cols - 2 * guard_y - 2 * ref_y <= 0) {
        throw std::invalid_argument("Array dimensions are too small for given guard/reference cells.");
    }

    std::vector<float> host_x(rows * cols);
    x.to_host(host_x);
    std::vector<float> host_threshold(rows * cols, 1e30f);
    std::vector<uint8_t> host_mask(rows * cols, 0);

    const int training_count =
        2 * ref_x * (2 * ref_y + 2 * guard_y + 1) +
        2 * (2 * guard_x + 1) * ref_y;
    const float alpha = cfar_alpha(pfa, training_count);

    for (int row = ref_x + guard_x; row < rows - ref_x - guard_x; ++row) {
        for (int col = ref_y + guard_y; col < cols - ref_y - guard_y; ++col) {
            float sum = 0.0f;
            for (int dx = -(ref_x + guard_x); dx <= ref_x + guard_x; ++dx) {
                for (int dy = -(ref_y + guard_y); dy <= ref_y + guard_y; ++dy) {
                    const bool in_guard =
                        std::abs(dx) <= guard_x && std::abs(dy) <= guard_y;
                    if (in_guard) {
                        continue;
                    }
                    const int rr = row + dx;
                    const int cc = col + dy;
                    sum += host_x[rr * cols + cc];
                }
            }

            const int index = row * cols + col;
            host_threshold[index] = (sum / training_count) * alpha;
            host_mask[index] = host_x[index] > host_threshold[index] ? 1 : 0;
        }
    }

    cusignal::core::DeviceArray<float> threshold(x.shape());
    cusignal::core::DeviceArray<uint8_t> mask(x.shape());
    threshold.to_device(host_threshold);
    mask.to_device(host_mask);
    return std::make_tuple(std::move(threshold), std::move(mask));
}

} // namespace radartools
} // namespace gpu
} // namespace cusignal
