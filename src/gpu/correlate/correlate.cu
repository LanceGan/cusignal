#include "cusignal/gpu/correlate.h"
#include "cusignal/core/complex.h"
#include <cufft.h>
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cusignal {
namespace gpu {
namespace correlate {

namespace {

using GpuComplex = cusignal::core::Complex64;

enum class BoundaryMode {
    FILL = 0,
    SYMM = 1,
    WRAP = 2,
};

int next_power_of_two(int value)
{
    int out = 1;
    while (out < value) {
        out <<= 1;
    }
    return out;
}

bool should_use_fft(int N, int M, const std::string& method)
{
    if (method == "fft") {
        return true;
    }
    if (method == "direct") {
        return false;
    }
    return static_cast<long long>(N) * static_cast<long long>(M) >= 4096;
}

std::pair<int, int> resolve_correlation_geometry(int N, int M, const std::string& mode)
{
    if (mode == "full") {
        return {N + M - 1, M - 1};
    }
    if (mode == "same") {
        return {N, M / 2};
    }
    if (mode == "valid") {
        return {std::max(N, M) - std::min(N, M) + 1, (N >= M) ? 0 : (M - N)};
    }
    throw std::invalid_argument("correlate: mode must be 'full', 'valid', or 'same'");
}

__device__ int resolve_boundary_index(int idx, int size, BoundaryMode mode)
{
    if (mode == BoundaryMode::WRAP) {
        int wrapped = idx % size;
        return (wrapped < 0) ? (wrapped + size) : wrapped;
    }
    if (mode == BoundaryMode::SYMM) {
        if (size == 1) {
            return 0;
        }
        int mapped = idx;
        while (mapped < 0 || mapped >= size) {
            if (mapped < 0) {
                mapped = -mapped - 1;
            } else {
                mapped = 2 * size - mapped - 1;
            }
        }
        return mapped;
    }
    return idx;
}

__global__ void real_to_complex_pad_kernel(
    GpuComplex* out,
    const float* in,
    int len)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        out[idx] = GpuComplex(in[idx], 0.0f);
    }
}

__global__ void pointwise_multiply_kernel(
    GpuComplex* out,
    const GpuComplex* a,
    const GpuComplex* b,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] * b[idx];
    }
}

__global__ void normalize_ifft_kernel(GpuComplex* data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] /= static_cast<float>(n);
    }
}

__global__ void extract_real_kernel(float* out, const GpuComplex* in, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = in[idx].real();
    }
}

__global__ void slice_real_kernel(float* out, const float* in, int start, int out_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_size) {
        out[idx] = in[start + idx];
    }
}

__global__ void correlate_nd_direct_kernel(
    float* out,
    const float* in1,
    const float* in2,
    const int* shape1,
    const int* shape2,
    const int* out_shape,
    const int* stride1,
    const int* stride2,
    const int* out_stride,
    const int* shift,
    int rank,
    int out_size,
    int kernel_size)
{
    int out_flat = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_flat >= out_size) {
        return;
    }

    int out_coord[8];
    int remaining = out_flat;
    for (int axis = 0; axis < rank; ++axis) {
        out_coord[axis] = remaining / out_stride[axis];
        remaining %= out_stride[axis];
    }

    float sum = 0.0f;
    for (int kernel_flat = 0; kernel_flat < kernel_size; ++kernel_flat) {
        int kernel_remaining = kernel_flat;
        int in1_offset = 0;
        int in2_offset = 0;
        bool valid = true;

        for (int axis = 0; axis < rank; ++axis) {
            const int kernel_coord = kernel_remaining / stride2[axis];
            kernel_remaining %= stride2[axis];
            const int coord1 = out_coord[axis] + kernel_coord - shift[axis];
            if (coord1 < 0 || coord1 >= shape1[axis]) {
                valid = false;
                break;
            }
            in1_offset += coord1 * stride1[axis];
            in2_offset += (shape2[axis] - 1 - kernel_coord) * stride2[axis];
        }

        if (valid) {
            sum += in1[in1_offset] * in2[in2_offset];
        }
    }

    out[out_flat] = sum;
}

std::vector<int> make_strides(const std::vector<int>& shape)
{
    std::vector<int> strides(shape.size(), 1);
    for (int axis = static_cast<int>(shape.size()) - 2; axis >= 0; --axis) {
        strides[static_cast<size_t>(axis)] =
            strides[static_cast<size_t>(axis + 1)] * shape[static_cast<size_t>(axis + 1)];
    }
    return strides;
}

cusignal::core::DeviceArray<int> to_device_ints(const std::vector<int>& values)
{
    cusignal::core::DeviceArray<int> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

cusignal::core::DeviceArray<float> correlate_nd_direct(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode)
{
    const auto& shape1_size_t = in1.shape();
    const auto& shape2_size_t = in2.shape();
    if (shape1_size_t.size() != shape2_size_t.size()) {
        throw std::invalid_argument("correlate: N-D inputs must have matching ranks");
    }
    const int rank = static_cast<int>(shape1_size_t.size());
    if (rank <= 1 || rank > 8) {
        throw std::invalid_argument("correlate: native N-D GPU path supports ranks 2..8");
    }

    std::vector<int> shape1(static_cast<size_t>(rank));
    std::vector<int> shape2(static_cast<size_t>(rank));
    std::vector<int> out_shape_i(static_cast<size_t>(rank));
    std::vector<int> shift(static_cast<size_t>(rank));
    std::vector<size_t> out_shape(static_cast<size_t>(rank));
    int out_size = 1;
    int kernel_size = 1;
    for (int axis = 0; axis < rank; ++axis) {
        shape1[static_cast<size_t>(axis)] = static_cast<int>(shape1_size_t[static_cast<size_t>(axis)]);
        shape2[static_cast<size_t>(axis)] = static_cast<int>(shape2_size_t[static_cast<size_t>(axis)]);
        if (shape1[static_cast<size_t>(axis)] <= 0 || shape2[static_cast<size_t>(axis)] <= 0) {
            throw std::invalid_argument("correlate: inputs must be non-empty along every axis");
        }
        auto [axis_out, axis_shift] = resolve_correlation_geometry(
            shape1[static_cast<size_t>(axis)], shape2[static_cast<size_t>(axis)], mode);
        out_shape_i[static_cast<size_t>(axis)] = axis_out;
        shift[static_cast<size_t>(axis)] = axis_shift;
        out_shape[static_cast<size_t>(axis)] = static_cast<size_t>(axis_out);
        out_size *= axis_out;
        kernel_size *= shape2[static_cast<size_t>(axis)];
    }

    auto stride1 = make_strides(shape1);
    auto stride2 = make_strides(shape2);
    auto out_stride = make_strides(out_shape_i);
    auto d_shape1 = to_device_ints(shape1);
    auto d_shape2 = to_device_ints(shape2);
    auto d_out_shape = to_device_ints(out_shape_i);
    auto d_stride1 = to_device_ints(stride1);
    auto d_stride2 = to_device_ints(stride2);
    auto d_out_stride = to_device_ints(out_stride);
    auto d_shift = to_device_ints(shift);

    cusignal::core::DeviceArray<float> out(out_shape);
    const int block = 256;
    correlate_nd_direct_kernel<<<(out_size + block - 1) / block, block>>>(
        out.data(),
        in1.data(),
        in2.data(),
        d_shape1.data(),
        d_shape2.data(),
        d_out_shape.data(),
        d_stride1.data(),
        d_stride2.data(),
        d_out_stride.data(),
        d_shift.data(),
        rank,
        out_size,
        kernel_size);
    cudaDeviceSynchronize();
    return out;
}

cusignal::core::DeviceArray<float> correlate_fft_full(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2)
{
    const int N = static_cast<int>(in1.size());
    const int M = static_cast<int>(in2.size());
    const int full_size = N + M - 1;
    const int nfft = next_power_of_two(full_size);

    cusignal::core::DeviceArray<GpuComplex> a(std::vector<size_t>{static_cast<size_t>(nfft)});
    cusignal::core::DeviceArray<GpuComplex> b(std::vector<size_t>{static_cast<size_t>(nfft)});
    cusignal::core::DeviceArray<GpuComplex> c(std::vector<size_t>{static_cast<size_t>(nfft)});
    cudaMemset(a.data(), 0, static_cast<size_t>(nfft) * sizeof(GpuComplex));
    cudaMemset(b.data(), 0, static_cast<size_t>(nfft) * sizeof(GpuComplex));

    const int block = 256;
    real_to_complex_pad_kernel<<<(N + block - 1) / block, block>>>(a.data(), in1.data(), N);
    real_to_complex_pad_kernel<<<(M + block - 1) / block, block>>>(b.data(), in2.data(), M);
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, nfft, CUFFT_C2C, 1);
    cufftExecC2C(
        plan,
        reinterpret_cast<cufftComplex*>(a.data()),
        reinterpret_cast<cufftComplex*>(a.data()),
        CUFFT_FORWARD);
    cufftExecC2C(
        plan,
        reinterpret_cast<cufftComplex*>(b.data()),
        reinterpret_cast<cufftComplex*>(b.data()),
        CUFFT_FORWARD);

    pointwise_multiply_kernel<<<(nfft + block - 1) / block, block>>>(c.data(), a.data(), b.data(), nfft);
    cufftExecC2C(
        plan,
        reinterpret_cast<cufftComplex*>(c.data()),
        reinterpret_cast<cufftComplex*>(c.data()),
        CUFFT_INVERSE);
    normalize_ifft_kernel<<<(nfft + block - 1) / block, block>>>(c.data(), nfft);
    cudaDeviceSynchronize();
    cufftDestroy(plan);

    cusignal::core::DeviceArray<float> full(std::vector<size_t>{static_cast<size_t>(full_size)});
    extract_real_kernel<<<(full_size + block - 1) / block, block>>>(full.data(), c.data(), full_size);
    cudaDeviceSynchronize();
    return full;
}

} // namespace

// ==========================================
// 1. correlate (1D 互相关) 
// ==========================================
__global__ void correlate_1d_kernel(
    float* out, const float* in1, const float* in2, 
    int N, int M, int out_size, int shift) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_size) {
        float sum = 0.0f;
        // 互相关需要对第二个输入执行翻转；实数场景下共轭不改变数值
        for (int j = 0; j < M; ++j) {
            int in1_idx = idx + j - shift;
            if (in1_idx >= 0 && in1_idx < N) {
                sum += in1[in1_idx] * in2[M - 1 - j];
            }
        }
        out[idx] = sum;
    }
}

cusignal::core::DeviceArray<float> correlate(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode,
    const std::string& method)
{
    if (method != "auto" && method != "direct" && method != "fft") {
        throw std::invalid_argument("correlate: only method='auto', 'direct', or 'fft' is supported");
    }
    if (in1.shape().size() != 1 || in2.shape().size() != 1) {
        return correlate_nd_direct(in1, in2, mode);
    }
    int N = in1.size();
    int M = in2.size();
    if (N <= 0 || M <= 0) {
        throw std::invalid_argument("correlate: inputs must be non-empty");
    }
    
    const auto [out_size, shift] = resolve_correlation_geometry(N, M, mode);
    const int blockSize = 256;

    if (should_use_fft(N, M, method)) {
        auto full = correlate_fft_full(in1, in2);
        const int start = M - 1 - shift;
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(out_size)});
        slice_real_kernel<<<(out_size + blockSize - 1) / blockSize, blockSize>>>(
            out.data(), full.data(), start, out_size);
        cudaDeviceSynchronize();
        return out;
    }

    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(out_size)});
    correlate_1d_kernel<<<(out_size + blockSize - 1) / blockSize, blockSize>>>(
        out.data(), in1.data(), in2.data(), N, M, out_size, shift);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// 2. correlate2d (2D 互相关)
// ==========================================
__global__ void correlate_2d_kernel(
    float* out, const float* in1, const float* in2, 
    int N1, int N2, int M1, int M2, 
    int out_N1, int out_N2, 
    int shift1, int shift2, 
    float fillvalue,
    BoundaryMode boundary_mode) 
{
    int x = blockIdx.x * blockDim.x + threadIdx.x; // col
    int y = blockIdx.y * blockDim.y + threadIdx.y; // row
    
    if (x < out_N2 && y < out_N1) {
        float sum = 0.0f;
        for (int i = 0; i < M1; ++i) {
            for (int j = 0; j < M2; ++j) {
                int r = y + i - shift1;
                int c = x + j - shift2;
                
                float val1 = fillvalue; // 默认对齐 boundary="fill" 的逻辑
                if (r >= 0 && r < N1 && c >= 0 && c < N2) {
                    val1 = in1[r * N2 + c];
                } else if (boundary_mode != BoundaryMode::FILL) {
                    const int mapped_r = resolve_boundary_index(r, N1, boundary_mode);
                    const int mapped_c = resolve_boundary_index(c, N2, boundary_mode);
                    val1 = in1[mapped_r * N2 + mapped_c];
                }
                
                sum += val1 * in2[(M1 - 1 - i) * M2 + (M2 - 1 - j)];
            }
        }
        out[y * out_N2 + x] = sum;
    }
}

cusignal::core::DeviceArray<float> correlate2d(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode,
    const std::string& boundary,
    float fillvalue)
{
    BoundaryMode boundary_mode = BoundaryMode::FILL;
    if (boundary == "fill") {
        boundary_mode = BoundaryMode::FILL;
    } else if (boundary == "symm") {
        boundary_mode = BoundaryMode::SYMM;
    } else if (boundary == "wrap") {
        boundary_mode = BoundaryMode::WRAP;
    } else {
        throw std::invalid_argument("correlate2d boundary must be 'fill', 'symm', or 'wrap'");
    }
    if (in1.shape().size() != 2 || in2.shape().size() != 2) {
        throw std::invalid_argument("correlate2d requires 2D inputs");
    }
    
    int N1 = in1.shape()[0], N2 = in1.shape()[1];
    int M1 = in2.shape()[0], M2 = in2.shape()[1];
    
    int out_N1 = 0, shift1 = 0;
    int out_N2 = 0, shift2 = 0;
    
    // 对每个维度独立计算切片边界
    if (mode == "full") {
        out_N1 = N1 + M1 - 1; shift1 = M1 - 1;
        out_N2 = N2 + M2 - 1; shift2 = M2 - 1;
    } else if (mode == "same") {
        out_N1 = N1; shift1 = M1 / 2;
        out_N2 = N2; shift2 = M2 / 2;
    } else if (mode == "valid") {
        out_N1 = std::max(N1, M1) - std::min(N1, M1) + 1; shift1 = (N1 >= M1) ? 0 : (M1 - N1);
        out_N2 = std::max(N2, M2) - std::min(N2, M2) + 1; shift2 = (N2 >= M2) ? 0 : (M2 - N2);
    } else {
        throw std::invalid_argument("correlate2d: mode must be 'full', 'valid', or 'same'");
    }
    
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)out_N1, (size_t)out_N2});
    
    dim3 blockSize(16, 16);
    dim3 gridSize((out_N2 + 15) / 16, (out_N1 + 15) / 16);
    
    correlate_2d_kernel<<<gridSize, blockSize>>>(
        out.data(), in1.data(), in2.data(), 
        N1, N2, M1, M2, 
        out_N1, out_N2, shift1, shift2, fillvalue, boundary_mode);
    cudaDeviceSynchronize();
    
    return out;
}

// ==========================================
// 3. correlation_lags (获取相关性偏移坐标)
// ==========================================
cusignal::core::DeviceArray<int> correlation_lags(
    int in1_len, int in2_len, const std::string& mode)
{
    if (in1_len <= 0 || in2_len <= 0) {
        throw std::invalid_argument("correlation_lags: input lengths must be > 0");
    }
    // 利用 CPU 计算轻量级的偏移数组，然后一次性推入 GPU
    std::vector<int> host_lags;
    
    if (mode == "full") {
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            host_lags.push_back(i);
        }
    } else if (mode == "same") {
        // 严格复刻 Python 源码中围绕 full 数组的中心截取逻辑
        std::vector<int> full_lags;
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            full_lags.push_back(i);
        }
        int mid = full_lags.size() / 2;
        int lag_bound = in1_len / 2;
        
        int end_offset = (in1_len % 2 == 0) ? 0 : 1;
        for (int i = mid - lag_bound; i < mid + lag_bound + end_offset; ++i) {
            host_lags.push_back(full_lags[i]);
        }
    } else if (mode == "valid") {
        int lag_bound = in1_len - in2_len;
        if (lag_bound >= 0) {
            for (int i = 0; i <= lag_bound; ++i) host_lags.push_back(i);
        } else {
            for (int i = lag_bound; i <= 0; ++i) host_lags.push_back(i);
        }
    } else {
        throw std::invalid_argument("correlation_lags: Invalid mode");
    }
    
    cusignal::core::DeviceArray<int> out(std::vector<size_t>{host_lags.size()});
    cudaMemcpy(out.data(), host_lags.data(), host_lags.size() * sizeof(int), cudaMemcpyHostToDevice);
    
    return out;
}

} // namespace correlate
} // namespace gpu
} // namespace cusignal
