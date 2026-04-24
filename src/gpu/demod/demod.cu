#include "cusignal/gpu/demod.h"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace gpu {
namespace demod {

using GpuComplex = cusignal::core::Complex64;

namespace {

std::vector<int> to_int_shape(const std::vector<size_t>& shape)
{
    std::vector<int> out(shape.size(), 0);
    for (size_t i = 0; i < shape.size(); ++i) {
        out[i] = static_cast<int>(shape[i]);
    }
    return out;
}

std::vector<int> compute_strides(const std::vector<size_t>& shape)
{
    std::vector<int> strides(shape.size(), 1);
    int stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= static_cast<int>(shape[i]);
    }
    return strides;
}

cusignal::core::DeviceArray<int> to_device_ints(const std::vector<int>& values)
{
    cusignal::core::DeviceArray<int> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

int normalize_axis(const std::vector<size_t>& shape, int axis)
{
    if (shape.empty()) {
        throw std::invalid_argument("fm_demod requires at least 1D input");
    }
    const int rank = static_cast<int>(shape.size());
    const int resolved = (axis < 0) ? axis + rank : axis;
    if (resolved < 0 || resolved >= rank) {
        throw std::invalid_argument("fm_demod axis out of range");
    }
    return resolved;
}

size_t product_shape(const std::vector<size_t>& shape)
{
    return std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
}

} // namespace

// ==========================================
// 核心 Kernel：共轭相乘求相角 (彻底消灭 unwrap 和 diff)
// ==========================================
__global__ void fm_demod_kernel(float* out, const GpuComplex* x, int N_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N_out) {
        // x[idx+1] 对应当前采样，x[idx] 对应前一个采样
        GpuComplex curr = x[idx + 1];
        GpuComplex prev = x[idx];
        
        // 计算复数共轭乘法：curr * conj(prev)
        // (a + bi) * (c - di) = (ac + bd) + (bc - ad)i
        float real_part = curr.real() * prev.real() + curr.imag() * prev.imag();
        float imag_part = curr.imag() * prev.real() - curr.real() * prev.imag();
        
        // atan2f 自动处理四个象限，并天然限制在 [-pi, pi] 之间
        // 这在数学上等效于 Python 里的 unwrap + diff 常用路径。
        out[idx] = atan2f(imag_part, real_part);
    }
}

__global__ void fm_demod_nd_kernel(
    float* out,
    const GpuComplex* x,
    const int* in_strides,
    const int* out_shape,
    const int* out_strides,
    int rank,
    int axis,
    int total_out)
{
    int out_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_index >= total_out) {
        return;
    }
    int remaining = out_index;
    int input_offset = 0;
    for (int dim = 0; dim < rank; ++dim) {
        const int coord = (out_strides[dim] == 0) ? 0 : (remaining / out_strides[dim]);
        remaining = (out_strides[dim] == 0) ? 0 : (remaining % out_strides[dim]);
        input_offset += coord * in_strides[dim];
    }
    const int axis_stride = in_strides[axis];
    const GpuComplex curr = x[input_offset + axis_stride];
    const GpuComplex prev = x[input_offset];
    const float real_part = curr.real() * prev.real() + curr.imag() * prev.imag();
    const float imag_part = curr.imag() * prev.real() - curr.real() * prev.imag();
    out[out_index] = atan2f(imag_part, real_part);
}

cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    int axis)
{
    const auto& shape = x.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    std::vector<size_t> out_shape = shape;
    if (out_shape[static_cast<size_t>(resolved_axis)] > 0) {
        out_shape[static_cast<size_t>(resolved_axis)] -= 1;
    }
    const size_t out_size = product_shape(out_shape);
    if (out_size == 0) {
        return cusignal::core::DeviceArray<float>(out_shape);
    }

    if (shape.size() == 1) {
        const int N_out = static_cast<int>(out_size);
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(N_out)});
        const int blockSize = 256;
        const int gridSize = (N_out + blockSize - 1) / blockSize;
        fm_demod_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N_out);
        cudaDeviceSynchronize();
        return out;
    }

    cusignal::core::DeviceArray<float> out(out_shape);
    auto d_in_strides = to_device_ints(compute_strides(shape));
    auto d_out_shape = to_device_ints(to_int_shape(out_shape));
    auto d_out_strides = to_device_ints(compute_strides(out_shape));
    const int total_out = static_cast<int>(out_size);
    const int blockSize = 256;
    const int gridSize = (total_out + blockSize - 1) / blockSize;
    fm_demod_nd_kernel<<<gridSize, blockSize>>>(
        out.data(),
        x.data(),
        d_in_strides.data(),
        d_out_shape.data(),
        d_out_strides.data(),
        static_cast<int>(shape.size()),
        resolved_axis,
        total_out);
    cudaDeviceSynchronize();
    return out;
}

} // namespace demod
} // namespace gpu
} // namespace cusignal
