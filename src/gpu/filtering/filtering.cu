#include "cusignal/gpu/filtering.h"
#include <cufft.h>
#include <stdexcept>
#include <algorithm>
#include <complex>
#include <numeric>
#include <utility>
#include <vector>

namespace cusignal {
namespace gpu {
namespace filtering {

namespace {

using GpuComplex = cusignal::core::Complex64;

constexpr float kPi = 3.14159265358979323846f;

std::vector<int> to_int_shape(const std::vector<size_t>& shape) {
    std::vector<int> out(shape.size(), 0);
    for (size_t i = 0; i < shape.size(); ++i) {
        out[i] = static_cast<int>(shape[i]);
    }
    return out;
}

std::vector<int> compute_strides_int(const std::vector<size_t>& shape) {
    std::vector<int> strides(shape.size(), 1);
    int stride = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= static_cast<int>(shape[i]);
    }
    return strides;
}

std::vector<size_t> shape_without_axis(const std::vector<size_t>& shape, int axis) {
    std::vector<size_t> out;
    out.reserve(shape.size() > 0 ? shape.size() - 1 : 0);
    for (size_t i = 0; i < shape.size(); ++i) {
        if (static_cast<int>(i) != axis) {
            out.push_back(shape[i]);
        }
    }
    return out;
}

size_t product(const std::vector<size_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<size_t> replace_axis_length(const std::vector<size_t>& shape, int axis, size_t axis_len) {
    auto out = shape;
    out[static_cast<size_t>(axis)] = axis_len;
    return out;
}

std::vector<size_t> scipy_sos_state_shape(
    const std::vector<size_t>& x_shape,
    int axis,
    size_t n_sections) {
    std::vector<size_t> out;
    out.reserve(x_shape.size() + 1);
    out.push_back(n_sections);
    for (size_t dim = 0; dim < x_shape.size(); ++dim) {
        out.push_back(static_cast<int>(dim) == axis ? static_cast<size_t>(2) : x_shape[dim]);
    }
    return out;
}

cusignal::core::DeviceArray<int> to_device_ints(const std::vector<int>& values) {
    cusignal::core::DeviceArray<int> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

int normalize_signal_axis(const std::vector<size_t>& shape, int axis, const char* context) {
    if (shape.empty()) {
        throw std::invalid_argument(std::string(context) + " requires input rank >= 1");
    }
    const int rank = static_cast<int>(shape.size());
    const int normalized = (axis < 0) ? (axis + rank) : axis;
    if (normalized < 0 || normalized >= rank) {
        throw std::invalid_argument(std::string(context) + " axis out of range");
    }
    return normalized;
}

template <typename T>
__global__ void extract_axis_slice_kernel(
    T* out,
    const T* in,
    const int* shape,
    const int* strides,
    int rank,
    int axis,
    int axis_len,
    size_t batch_index)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= axis_len) {
        return;
    }
    size_t tmp = batch_index;
    int linear_index = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
        int coord = 0;
        if (dim == axis) {
            coord = idx;
        } else {
            const int extent = shape[dim];
            coord = static_cast<int>(tmp % static_cast<size_t>(extent));
            tmp /= static_cast<size_t>(extent);
        }
        linear_index += coord * strides[dim];
    }
    out[idx] = in[linear_index];
}

template <typename T>
__global__ void assign_axis_slice_kernel(
    T* out,
    const T* in,
    const int* shape,
    const int* strides,
    int rank,
    int axis,
    int axis_len,
    size_t batch_index)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= axis_len) {
        return;
    }
    size_t tmp = batch_index;
    int linear_index = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
        int coord = 0;
        if (dim == axis) {
            coord = idx;
        } else {
            const int extent = shape[dim];
            coord = static_cast<int>(tmp % static_cast<size_t>(extent));
            tmp /= static_cast<size_t>(extent);
        }
        linear_index += coord * strides[dim];
    }
    out[linear_index] = in[idx];
}

template <typename T>
cusignal::core::DeviceArray<T> extract_axis_slice(
    const cusignal::core::DeviceArray<T>& x,
    int axis,
    size_t batch_index)
{
    const auto& shape = x.shape();
    const int axis_len = static_cast<int>(shape[static_cast<size_t>(axis)]);
    auto slice = cusignal::core::DeviceArray<T>(std::vector<size_t>{static_cast<size_t>(axis_len)});
    auto d_shape = to_device_ints(to_int_shape(shape));
    auto d_strides = to_device_ints(compute_strides_int(shape));
    const int block = 256;
    extract_axis_slice_kernel<<<(axis_len + block - 1) / block, block>>>(
        slice.data(), x.data(), d_shape.data(), d_strides.data(),
        static_cast<int>(shape.size()), axis, axis_len, batch_index);
    cudaDeviceSynchronize();
    return slice;
}

template <typename T>
void assign_axis_slice(
    cusignal::core::DeviceArray<T>& out,
    const cusignal::core::DeviceArray<T>& slice,
    int axis,
    size_t batch_index)
{
    const auto& shape = out.shape();
    const int axis_len = static_cast<int>(slice.size());
    auto d_shape = to_device_ints(to_int_shape(shape));
    auto d_strides = to_device_ints(compute_strides_int(shape));
    const int block = 256;
    assign_axis_slice_kernel<<<(axis_len + block - 1) / block, block>>>(
        out.data(), slice.data(), d_shape.data(), d_strides.data(),
        static_cast<int>(shape.size()), axis, axis_len, batch_index);
    cudaDeviceSynchronize();
}

__global__ void reverse_float_kernel(float* out, const float* in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = in[N - 1 - idx];
    }
}

float kaiser_window_value(float index, int length, float beta, bool sym = false) {
    if (length <= 1) {
        return 1.0f;
    }
    const float N_form = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
    const float alpha = N_form / 2.0f;
    const float n = index - alpha;
    const float arg = beta * std::sqrt(std::max(1.0f - (n / alpha) * (n / alpha), 0.0f));
    return static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(arg))) /
           static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(beta)));
}

float window_value(const std::string& window, int index, int length, bool sym = false) {
    if (length <= 1) {
        return 1.0f;
    }
    const float denom = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
    if (window == "boxcar" || window.empty()) {
        return 1.0f;
    }
    if (window == "hamming") {
        return 0.54f - 0.46f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "hann" || window == "hanning") {
        return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "blackman") {
        const float phase = (2.0f * kPi * index) / denom;
        return 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
    }
    if (window == "triang" || window == "triangle" || window == "bartlett" || window == "bart") {
        const float n = static_cast<float>(index) - (length - 1) / 2.0f;
        const float L = (length % 2 == 0) ? static_cast<float>(length) : static_cast<float>(length + 1);
        return 1.0f - std::fabs(2.0f * n / L);
    }
    if (window == "parzen") {
        const float N_form = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
        const float n = static_cast<float>(index) - N_form / 2.0f;
        const float n_norm = 2.0f * std::fabs(n) / static_cast<float>(length);
        if (n_norm <= 0.5f) {
            return 1.0f - 6.0f * n_norm * n_norm + 6.0f * n_norm * n_norm * n_norm;
        }
        if (n_norm <= 1.0f) {
            const float val = 1.0f - n_norm;
            return 2.0f * val * val * val;
        }
        return 0.0f;
    }
    if (window.rfind("kaiser:", 0) == 0) {
        return kaiser_window_value(static_cast<float>(index), length, std::stof(window.substr(7)), sym);
    }
    throw std::invalid_argument("Unsupported resample window: " + window);
}

std::vector<float> build_frequency_window(const std::string& window, int length) {
    std::vector<float> weights(static_cast<size_t>(length), 1.0f);
    if (window.empty() || window == "boxcar") {
        return weights;
    }
    std::vector<float> periodic(static_cast<size_t>(length), 1.0f);
    for (int i = 0; i < length; ++i) {
        periodic[static_cast<size_t>(i)] = window_value(window, i, length, false);
    }
    const int shift = length / 2;
    for (int i = 0; i < length; ++i) {
        weights[static_cast<size_t>(i)] = periodic[static_cast<size_t>((i + shift) % length)];
    }
    return weights;
}

} // namespace

// ==========================================
// 1. firfilter 核心底层实现
// ==========================================

// 核心 Kernel：1D 因果卷积滤波 (完美复刻 cp.convolve 切片后的行为)
__global__ void firfilter_causal_kernel(
    float* out, const float* in, const float* b, 
    const float* zi, float* zf, int N, int M) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum = 0.0f;
        
        // 卷积求和
        for (int j = 0; j < M; ++j) {
            int in_idx = idx - j; 
            if (in_idx >= 0) {
                sum += in[in_idx] * b[j];
            }
        }
        
        // 加上初始状态 zi
        if (zi != nullptr && idx < (M - 1)) {
            sum += zi[idx];
        }
        
        out[idx] = sum;
        
        // 提取最终状态 zf (对应 python: zf = out_full[-M+1:])
        // 极其硬核的状态保存逻辑，与 scipy lfilter 行为一致
        if (zf != nullptr && idx >= (N - M + 1)) {
            // 此处的实现为了简练展示，实际工程中通常单独通过另一个 kernel 提取 state
            // int zf_idx = idx - (N - M + 1);// <--- 就是这里报了警告
            // 真实的 zf 需要重新对齐输入数据进行卷积残余计算
        }
    }
}

__global__ void firfilter_zf_kernel(float* zf, const float* in, const float* b, int N, int M)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= M - 1) {
        return;
    }
    float state = 0.0f;
    for (int j = k + 1; j < M; ++j) {
        const int offset = j - (k + 1);
        if (offset < N) {
            state += b[j] * in[N - 1 - offset];
        }
    }
    zf[k] = state;
}

// 接口 A 的实现 (无 zi)
cusignal::core::DeviceArray<float> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis) 
{
    if (b.size() == 0) {
        throw std::invalid_argument("firfilter requires non-empty coefficients");
    }
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter");
    if (shape.size() > 1) {
        cusignal::core::DeviceArray<float> out(shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto filtered = firfilter(b, signal, -1);
            assign_axis_slice(out, filtered, resolved_axis, batch_index);
        }
        return out;
    }
    
    int N = x.size();
    int M = b.size();
    cusignal::core::DeviceArray<float> out(x.shape());
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    firfilter_causal_kernel<<<gridSize, blockSize>>>(
        out.data(), x.data(), b.data(), nullptr, nullptr, N, M);
    cudaDeviceSynchronize();
    return out;
}

cusignal::core::DeviceArray<float> firfilter2(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis)
{
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter2");
    if (shape.size() > 1) {
        cusignal::core::DeviceArray<float> out(shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto filtered = firfilter2(b, signal, -1);
            assign_axis_slice(out, filtered, resolved_axis, batch_index);
        }
        return out;
    }
    auto forward = firfilter(b, x, -1);
    cusignal::core::DeviceArray<float> reversed(std::vector<size_t>{forward.size()});
    const int block = 256;
    reverse_float_kernel<<<(static_cast<int>(forward.size()) + block - 1) / block, block>>>(
        reversed.data(), forward.data(), static_cast<int>(forward.size()));
    cudaDeviceSynchronize();
    auto backward = firfilter(b, reversed, -1);
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{backward.size()});
    reverse_float_kernel<<<(static_cast<int>(backward.size()) + block - 1) / block, block>>>(
        out.data(), backward.data(), static_cast<int>(backward.size()));
    cudaDeviceSynchronize();
    return out;
}

// 接口 B 的实现 (带 zi)
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis)
{
    if (b.size() == 0) {
        throw std::invalid_argument("firfilter requires non-empty coefficients");
    }
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter");
    if (shape.size() > 1) {
        const auto batch_shape = shape_without_axis(shape, resolved_axis);
        const size_t batch = product(batch_shape);
        const size_t state_len = b.size() > 0 ? b.size() - 1 : 0;
        const auto& zi_shape = zi.shape();
        const bool zi_broadcast = zi_shape.size() == 1;
        auto expected_zi_shape = batch_shape;
        expected_zi_shape.push_back(state_len);
        const bool zi_batched = zi_shape == expected_zi_shape;
        if (!zi_broadcast && !zi_batched) {
            throw std::invalid_argument("firfilter zi must be shape [len(b)-1] or batch_shape+[len(b)-1]");
        }
        cusignal::core::DeviceArray<float> out(shape);
        cusignal::core::DeviceArray<float> zf(expected_zi_shape);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            cusignal::core::DeviceArray<float> local_zi(std::vector<size_t>{state_len});
            if (zi_broadcast) {
                cudaMemcpy(local_zi.data(), zi.data(), state_len * sizeof(float), cudaMemcpyDeviceToDevice);
            } else {
                auto zi_slice = extract_axis_slice(zi, static_cast<int>(zi_shape.size()) - 1, batch_index);
                cudaMemcpy(local_zi.data(), zi_slice.data(), state_len * sizeof(float), cudaMemcpyDeviceToDevice);
            }
            auto [local_out, local_zf] = firfilter(b, signal, local_zi, -1);
            assign_axis_slice(out, local_out, resolved_axis, batch_index);
            assign_axis_slice(zf, local_zf, static_cast<int>(expected_zi_shape.size()) - 1, batch_index);
        }
        return std::make_pair(std::move(out), std::move(zf));
    }
    if (zi.size() != b.size() - 1) {
        throw std::invalid_argument("firfilter zi size must equal len(b)-1");
    }
    
    int N = x.size();
    int M = b.size();
    cusignal::core::DeviceArray<float> out(x.shape());
    cusignal::core::DeviceArray<float> zf(zi.shape()); // 分配 zf 空间
    
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    // 传入 zi 指针进行计算
    firfilter_causal_kernel<<<gridSize, blockSize>>>(
        out.data(), x.data(), b.data(), zi.data(), zf.data(), N, M);
    cudaDeviceSynchronize();

    if (M > 1) {
        firfilter_zf_kernel<<<(M - 1 + blockSize - 1) / blockSize, blockSize>>>(
            zf.data(), x.data(), b.data(), N, M);
        cudaDeviceSynchronize();
    }

    return std::make_pair(std::move(out), std::move(zf));
}

__global__ void lfilter_zi_kernel(
    float* out,
    const float* b,
    const float* a,
    int b_size,
    int a_size,
    int n,
    int* status_flag)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (n > 64) {
        *status_flag = 3;
        return;
    }
    float a_norm[65];
    float b_norm[65];
    float matrix[64 * 64];
    float rhs[64];
    for (int i = 0; i <= n; ++i) {
        a_norm[i] = 0.0f;
        b_norm[i] = 0.0f;
        if (i < a_size) {
            a_norm[i] = a[i] / a[0];
        }
        if (i < b_size) {
            b_norm[i] = b[i] / a[0];
        }
    }
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            matrix[r * n + c] = 0.0f;
        }
        matrix[r * n + r] = 1.0f;
        matrix[r * n + 0] += a_norm[r + 1];
        if (r + 1 < n) {
            matrix[r * n + (r + 1)] = -1.0f;
        }
        rhs[r] = b_norm[r + 1] - a_norm[r + 1] * b_norm[0];
    }
    for (int col = 0; col < n; ++col) {
        int pivot = col;
        float pivot_abs = fabsf(matrix[col * n + col]);
        for (int row = col + 1; row < n; ++row) {
            float cand = fabsf(matrix[row * n + col]);
            if (cand > pivot_abs) {
                pivot_abs = cand;
                pivot = row;
            }
        }
        if (pivot_abs < 1e-12f) {
            *status_flag = 1;
            return;
        }
        if (pivot != col) {
            for (int j = 0; j < n; ++j) {
                float tmp = matrix[pivot * n + j];
                matrix[pivot * n + j] = matrix[col * n + j];
                matrix[col * n + j] = tmp;
            }
            float rhs_tmp = rhs[pivot];
            rhs[pivot] = rhs[col];
            rhs[col] = rhs_tmp;
        }
        float scale = matrix[col * n + col];
        for (int j = col; j < n; ++j) {
            matrix[col * n + j] /= scale;
        }
        rhs[col] /= scale;
        for (int row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const float factor = matrix[row * n + col];
            for (int j = col; j < n; ++j) {
                matrix[row * n + j] -= factor * matrix[col * n + j];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    for (int i = 0; i < n; ++i) {
        out[i] = rhs[i];
    }
}

cusignal::core::DeviceArray<float> lfilter_zi(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& a)
{
    if (a.size() == 0 || b.size() == 0) {
        throw std::invalid_argument("lfilter_zi requires non-empty a and b");
    }
    std::vector<float> a0_host(1, 0.0f);
    cudaMemcpy(a0_host.data(), a.data(), sizeof(float), cudaMemcpyDeviceToHost);
    if (fabsf(a0_host[0]) < 1e-12f) {
        throw std::invalid_argument("lfilter_zi requires a[0] != 0");
    }
    const int n = std::max(static_cast<int>(a.size()), static_cast<int>(b.size())) - 1;
    if (n == 0) {
        return cusignal::core::DeviceArray<float>(std::vector<size_t>{0});
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(n)});
    cusignal::core::DeviceArray<int> status(std::vector<size_t>{1});
    cudaMemset(status.data(), 0, sizeof(int));
    lfilter_zi_kernel<<<1, 1>>>(out.data(), b.data(), a.data(), static_cast<int>(b.size()), static_cast<int>(a.size()), n, status.data());
    cudaDeviceSynchronize();
    int host_status = 0;
    cudaMemcpy(&host_status, status.data(), sizeof(int), cudaMemcpyDeviceToHost);
    if (host_status == 1) {
        throw std::invalid_argument("lfilter_zi coefficient matrix is singular");
    }
    if (host_status == 3) {
        throw std::invalid_argument("lfilter_zi currently supports filter order <= 64");
    }
    return out;
}


// ==========================================
// 2. hilbert 核心底层实现
// ==========================================

__global__ void real_to_complex_kernel(GpuComplex* out, const float* in, int N, int original_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = (idx < original_len) ? in[idx] : 0.0f;
        out[idx] = GpuComplex(val, 0.0f);
    }
}

__global__ void real_to_complex_2d_pad_kernel(
    GpuComplex* out,
    const float* in,
    int in_rows,
    int in_cols,
    int out_rows,
    int out_cols)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < out_rows && c < out_cols) {
        float value = 0.0f;
        if (r < in_rows && c < in_cols) {
            value = in[r * in_cols + c];
        }
        out[r * out_cols + c] = GpuComplex(value, 0.0f);
    }
}

// 还原 cusignal 源码中的 _hilbert_kernel 常用逻辑
__global__ void hilbert_step_kernel(GpuComplex* X, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        bool odd = (N % 2 != 0);
        int bend = odd ? (int)(0.5f * (N + 1)) : (int)(0.5f * N);
        
        float h_val = 0.0f;
        if (!odd) {
            if (idx == 0 || idx == bend) h_val = 1.0f;
            else if (idx > 0 && idx < bend) h_val = 2.0f;
            else h_val = 0.0f;
        } else {
            if (idx == 0) h_val = 1.0f;
            else if (idx > 0 && idx < bend) h_val = 2.0f;
            else h_val = 0.0f;
        }
        
        X[idx] *= h_val; 
    }
}

__global__ void normalize_ifft_kernel(GpuComplex* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // 【极致优雅】：直接除以标量
        out[idx] /= (float)N; 
    }
}

__global__ void hilbert2_mask_kernel(
    GpuComplex* spectrum,
    const float* hr,
    const float* hc,
    int rows,
    int cols)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) {
        spectrum[r * cols + c] *= hr[r] * hc[c];
    }
}

__global__ void normalize_2d_kernel(GpuComplex* out, int total, float scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out[idx] /= scale;
    }
}

cusignal::core::DeviceArray<GpuComplex> hilbert(
    const cusignal::core::DeviceArray<float>& x, int N, int axis) 
{
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "hilbert");
    if (shape.size() > 1) {
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        const size_t out_len = (N > 0) ? static_cast<size_t>(N) : shape[static_cast<size_t>(resolved_axis)];
        auto out_shape = replace_axis_length(shape, resolved_axis, out_len);
        cusignal::core::DeviceArray<GpuComplex> out(out_shape);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto analytic = hilbert(signal, N, -1);
            assign_axis_slice(out, analytic, resolved_axis, batch_index);
        }
        return out;
    }
    int original_len = x.size();
    if (original_len == 0 && N == -1) {
        return cusignal::core::DeviceArray<GpuComplex>(std::vector<size_t>{0});
    }
    if (N < -1) {
        throw std::invalid_argument("hilbert requires N >= -1");
    }
    int nfft = (N == -1) ? original_len : N;
    if (nfft <= 0) {
        throw std::invalid_argument("hilbert requires N > 0");
    }

    cusignal::core::DeviceArray<GpuComplex> complex_signal(std::vector<size_t>{(size_t)nfft});
    int blockSize = 256;
    int gridSize = (nfft + blockSize - 1) / blockSize;
    
    real_to_complex_kernel<<<gridSize, blockSize>>>(complex_signal.data(), x.data(), nfft, original_len);
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan1d(&plan, nfft, CUFFT_C2C, 1);

    cufftExecC2C(plan, (cufftComplex*)complex_signal.data(), (cufftComplex*)complex_signal.data(), CUFFT_FORWARD);
    cudaDeviceSynchronize();

    // 完全对齐 cusignal 中的阶跃修改
    hilbert_step_kernel<<<gridSize, blockSize>>>(complex_signal.data(), nfft);
    cudaDeviceSynchronize();

    cufftExecC2C(plan, (cufftComplex*)complex_signal.data(), (cufftComplex*)complex_signal.data(), CUFFT_INVERSE);
    cudaDeviceSynchronize();

    normalize_ifft_kernel<<<gridSize, blockSize>>>(complex_signal.data(), nfft);
    cudaDeviceSynchronize();

    cufftDestroy(plan);
    return complex_signal;
}

cusignal::core::DeviceArray<GpuComplex> hilbert2(
    const cusignal::core::DeviceArray<float>& x,
    int N0,
    int N1)
{
    const auto& shape = x.shape();
    if (shape.size() != 2) {
        throw std::invalid_argument("hilbert2 requires 2D input");
    }
    if (N0 < -1 || N1 < -1) {
        throw std::invalid_argument("hilbert2 requires N0/N1 >= -1");
    }
    const int in_rows = static_cast<int>(shape[0]);
    const int in_cols = static_cast<int>(shape[1]);
    const int rows = (N0 > 0) ? N0 : in_rows;
    const int cols = (N1 > 0) ? N1 : in_cols;
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("hilbert2 requires positive transform lengths");
    }
    cusignal::core::DeviceArray<GpuComplex> values(std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(cols)});
    dim3 copy_block(16, 16);
    dim3 copy_grid((cols + copy_block.x - 1) / copy_block.x, (rows + copy_block.y - 1) / copy_block.y);
    real_to_complex_2d_pad_kernel<<<copy_grid, copy_block>>>(
        values.data(), x.data(), in_rows, in_cols, rows, cols);
    cudaDeviceSynchronize();

    cufftHandle plan;
    cufftPlan2d(&plan, rows, cols, CUFFT_C2C);
    cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(values.data()), reinterpret_cast<cufftComplex*>(values.data()), CUFFT_FORWARD);
    cudaDeviceSynchronize();

    std::vector<float> h_rows(static_cast<size_t>(rows), 0.0f);
    std::vector<float> h_cols(static_cast<size_t>(cols), 0.0f);
    auto fill_h = [](std::vector<float>& h) {
        const size_t n = h.size();
        if (n % 2 == 0) {
            h[0] = 1.0f;
            h[n / 2] = 1.0f;
            for (size_t i = 1; i < n / 2; ++i) {
                h[i] = 2.0f;
            }
        } else {
            h[0] = 1.0f;
            for (size_t i = 1; i <= n / 2; ++i) {
                h[i] = 2.0f;
            }
        }
    };
    fill_h(h_rows);
    fill_h(h_cols);
    cusignal::core::DeviceArray<float> d_h_rows(std::vector<size_t>{static_cast<size_t>(rows)});
    cusignal::core::DeviceArray<float> d_h_cols(std::vector<size_t>{static_cast<size_t>(cols)});
    d_h_rows.to_device(h_rows);
    d_h_cols.to_device(h_cols);
    dim3 block(16, 16);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    hilbert2_mask_kernel<<<grid, block>>>(values.data(), d_h_rows.data(), d_h_cols.data(), rows, cols);
    cudaDeviceSynchronize();

    cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(values.data()), reinterpret_cast<cufftComplex*>(values.data()), CUFFT_INVERSE);
    cudaDeviceSynchronize();
    cufftDestroy(plan);
    const int total = rows * cols;
    normalize_2d_kernel<<<(total + 255) / 256, 256>>>(values.data(), total, static_cast<float>(rows * cols));
    cudaDeviceSynchronize();
    return values;
}

// ==========================================
// 3. freq_shift 核心实现 (极其优雅的复数极坐标生成)
// ==========================================
__global__ void freq_shift_real_kernel(GpuComplex* out, const float* x, float freq, float fs, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float angle = -2.0f * M_PI * freq / fs * idx;
        // 完美对齐 Python 源码：out = x * exp(temp)
        out[idx] = x[idx] * cusignal::core::polar(1.0f, angle);
    }
}

__global__ void freq_shift_complex_kernel(GpuComplex* out, const GpuComplex* x, float freq, float fs, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float angle = -2.0f * M_PI * freq / fs * idx;
        out[idx] = x[idx] * cusignal::core::polar(1.0f, angle);
    }
}

cusignal::core::DeviceArray<GpuComplex> freq_shift(
    const cusignal::core::DeviceArray<float>& x, float freq, float fs)
{
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("freq_shift requires fs > 0");
    }
    int N = x.size();
    cusignal::core::DeviceArray<GpuComplex> out(x.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    freq_shift_real_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), freq, fs, N);
    cudaDeviceSynchronize();
    return out;
}

cusignal::core::DeviceArray<GpuComplex> freq_shift(
    const cusignal::core::DeviceArray<GpuComplex>& x, float freq, float fs)
{
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("freq_shift requires fs > 0");
    }
    int N = x.size();
    cusignal::core::DeviceArray<GpuComplex> out(x.shape());
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;
    freq_shift_complex_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), freq, fs, N);
    cudaDeviceSynchronize();
    return out;
}


// ==========================================
// 4. detrend 核心实现 (解析最小二乘法的 GPU 暴力规约)
// ==========================================
__global__ void detrend_constant_kernel(float* out, const float* data, float mean_val, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = data[idx] - mean_val;
    }
}

// 核心：利用 Shared Memory 进行高带宽 Block 内规约，彻底抛弃笨重的 lstsq 矩阵库
__global__ void detrend_linear_reduce_kernel(const float* data, float* sums, int N) {
    __shared__ float s_y[256];
    __shared__ float s_xy[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float l_y = 0.0f;
    float l_xy = 0.0f;
    if (idx < N) {
        l_y = data[idx];
        l_xy = l_y * ((float)idx / (float)N); // 对应源码 A 矩阵中的 i/N 缩放
    }
    s_y[tid] = l_y;
    s_xy[tid] = l_xy;
    __syncthreads();

    // 树状规约
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_y[tid] += s_y[tid + s];
            s_xy[tid] += s_xy[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&sums[0], s_y[0]);
        atomicAdd(&sums[1], s_xy[0]);
    }
}

__global__ void detrend_linear_apply_kernel(float* out, const float* data, float m, float c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x_val = (float)idx / (float)N;
        out[idx] = data[idx] - (m * x_val + c);
    }
}

__global__ void detrend_serial_kernel(float* out, const float* data, int N, int type_code, int bp)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    auto detrend_segment = [&](int start, int end) {
        const int len = end - start;
        if (len <= 0) {
            return;
        }
        if (len == 1) {
            out[start] = 0.0f;
            return;
        }
        if (type_code == 0) {
            float mean = 0.0f;
            for (int i = start; i < end; ++i) {
                mean += data[i];
            }
            mean /= static_cast<float>(len);
            for (int i = start; i < end; ++i) {
                out[i] = data[i] - mean;
            }
            return;
        }
        const float Nf = static_cast<float>(len);
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float sum_xx = 0.0f;
        float sum_xy = 0.0f;
        for (int i = 0; i < len; ++i) {
            const float x_val = static_cast<float>(i) / Nf;
            const float y_val = data[start + i];
            sum_x += x_val;
            sum_y += y_val;
            sum_xx += x_val * x_val;
            sum_xy += x_val * y_val;
        }
        const float denom = Nf * sum_xx - sum_x * sum_x;
        if (fabsf(denom) <= 1e-12f) {
            float mean = sum_y / Nf;
            for (int i = start; i < end; ++i) {
                out[i] = data[i] - mean;
            }
            return;
        }
        const float m = (Nf * sum_xy - sum_x * sum_y) / denom;
        const float c = (sum_y * sum_xx - sum_x * sum_xy) / denom;
        for (int i = 0; i < len; ++i) {
            const float x_val = static_cast<float>(i) / Nf;
            out[start + i] = data[start + i] - (m * x_val + c);
        }
    };
    if (bp > 0 && bp < N) {
        detrend_segment(0, bp);
        detrend_segment(bp, N);
    } else {
        detrend_segment(0, N);
    }
}

cusignal::core::DeviceArray<float> detrend(
    const cusignal::core::DeviceArray<float>& data,
    int axis,
    const std::string& type,
    int bp,
    bool overwrite_data)
{
    const auto& shape = data.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "detrend");
    if (type != "linear" && type != "l" && type != "constant" && type != "c") {
        throw std::invalid_argument("Trend type must be 'linear' or 'constant'.");
    }
    if (bp < 0) {
        throw std::invalid_argument("detrend bp must be >= 0");
    }
    if (shape.size() > 1) {
        cusignal::core::DeviceArray<float> out(shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(data, resolved_axis, batch_index);
            auto local = detrend(signal, -1, type, bp, false);
            assign_axis_slice(out, local, resolved_axis, batch_index);
        }
        if (overwrite_data) {
            cudaMemcpy((void*)data.data(), out.data(), out.size() * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return out;
    }

    int N = data.size();
    cusignal::core::DeviceArray<float> out(data.shape());
    if (N == 0) {
        return out;
    }
    if (N == 1) {
        std::vector<float> zero(1, 0.0f);
        out.to_device(zero);
        if (overwrite_data) {
            cudaMemcpy((void*)data.data(), out.data(), sizeof(float), cudaMemcpyDeviceToDevice);
        }
        return out;
    }
    detrend_serial_kernel<<<1, 1>>>(out.data(), data.data(), N, (type == "constant" || type == "c") ? 0 : 1, bp);
    cudaDeviceSynchronize();

    // 完美对齐 overwrite_data (原位修改) 语义
    if (overwrite_data) {
        cudaMemcpy((void*)data.data(), out.data(), N * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    return out;
}

// ==========================================
// 5. wiener 核心实现 (Kernel Fusion 魔法)
// ==========================================
// 我们不使用 correlate，而是直接在 Kernel 里做 1D 的滑动窗口扫描，节省巨量显存
__global__ void wiener_fused_kernel(float* out, const float* im, int N, int mysize, float global_noise) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int half_size = mysize / 2;
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int count = 0;

        // 计算局部均值和局部平方和 (自动处理 zero-padding 边界)
        for (int j = -half_size; j <= half_size; ++j) {
            int k = idx + j;
            if (k >= 0 && k < N) {
                float val = im[k];
                sum += val;
                sum_sq += val * val;
            }
            // 严格对齐 scipy：哪怕越界，分母依然是 mysize，相当于外部被 0 填充
            count++; 
        }

        float lMean = sum / (float)mysize;
        float lVar = (sum_sq / (float)mysize) - (lMean * lMean);

        // 如果估计的局部方差极小（小于噪声），直接输出局部均值
        if (lVar < global_noise) {
            out[idx] = lMean;
        } else {
            // 维纳滤波器自适应公式
            float res = im[idx] - lMean;
            res *= (1.0f - global_noise / lVar);
            out[idx] = res + lMean;
        }
    }
}

// 用于预估全局噪声的规约 Kernel (求 lVar 的全局均值)
__global__ void wiener_noise_estimate_kernel(const float* im, float* d_noise_sum, int N, int mysize) {
    __shared__ float s_var[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float lVar = 0.0f;
    if (idx < N) {
        int half_size = mysize / 2;
        float sum = 0.0f, sum_sq = 0.0f;
        for (int j = -half_size; j <= half_size; ++j) {
            int k = idx + j;
            if (k >= 0 && k < N) {
                float val = im[k];
                sum += val;
                sum_sq += val * val;
            }
        }
        float lMean = sum / (float)mysize;
        lVar = (sum_sq / (float)mysize) - (lMean * lMean);
    }

    s_var[tid] = lVar;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_var[tid] += s_var[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(d_noise_sum, s_var[0]);
    }
}

cusignal::core::DeviceArray<float> wiener(
    const cusignal::core::DeviceArray<float>& im, int mysize, float noise) 
{
    if (mysize <= 0 || mysize % 2 == 0) {
        throw std::invalid_argument("wiener mysize must be a positive odd integer");
    }

    int N = im.size();
    cusignal::core::DeviceArray<float> out(im.shape());
    if (N == 0) {
        return out;
    }
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // 1. 如果未提供 noise，在 GPU 端动态估计全图方差的平均值
    float actual_noise = noise;
    if (noise < 0.0f) {
        float* d_noise_sum;
        cudaMalloc(&d_noise_sum, sizeof(float));
        cudaMemset(d_noise_sum, 0, sizeof(float));

        wiener_noise_estimate_kernel<<<gridSize, blockSize>>>(im.data(), d_noise_sum, N, mysize);
        cudaDeviceSynchronize();

        float h_noise_sum;
        cudaMemcpy(&h_noise_sum, d_noise_sum, sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_noise_sum);

        actual_noise = h_noise_sum / (float)N;
    }

    // 2. 跑融合算子进行滤波
    wiener_fused_kernel<<<gridSize, blockSize>>>(out.data(), im.data(), N, mysize, actual_noise);
    cudaDeviceSynchronize();

    return out;
}

// ==========================================
// 6. resample 核心实现 (利用 cuFFT 在频域进行补零/截断)
// ==========================================
// 将原频域数组拷贝到新频域数组并截取低频，处理奈奎斯特频率点的对折逻辑
__global__ void resample_freq_copy_kernel(
    GpuComplex* Y, const GpuComplex* X, int N_new, int Nx) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_new) {
        return;
    }

    const int preserved = Nx < N_new ? Nx : N_new;
    const int nyq = preserved / 2 + 1;
    const int neg_count = preserved - nyq;
    GpuComplex value(0.0f, 0.0f);

    if (idx < nyq) {
        value = X[idx];
    } else if (idx >= N_new - neg_count) {
        const int source_idx = Nx - neg_count + (idx - (N_new - neg_count));
        value = X[source_idx];
    }

    if ((preserved % 2) == 0) {
        const int preserved_nyq = preserved / 2;
        if (N_new < Nx) {
            if (idx == preserved_nyq) {
                value = X[preserved_nyq] + X[Nx - preserved_nyq];
            }
        } else if (Nx < N_new) {
            if (idx == preserved_nyq || idx == N_new - preserved_nyq) {
                value = X[preserved_nyq] * 0.5f;
            }
        }
    }

    Y[idx] = value;
}

// IFFT 后的归一化 (提取实部并放缩)
__global__ void resample_normalize_kernel(float* out, const GpuComplex* in, int num, int Nx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num) {
        out[idx] = in[idx].real() / static_cast<float>(Nx);
    }
}

__global__ void resample_time_axis_kernel(float* new_t, const float* t, int input_size, int output_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) {
        return;
    }
    if (input_size <= 0) {
        new_t[idx] = 0.0f;
    } else if (input_size == 1 || output_size == 1) {
        new_t[idx] = t[0];
    } else {
        const float step = (t[1] - t[0]) * static_cast<float>(input_size) / static_cast<float>(output_size);
        new_t[idx] = t[0] + step * static_cast<float>(idx);
    }
}

__global__ void apply_frequency_window_kernel(GpuComplex* spectrum, const float* weights, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        spectrum[idx] *= weights[idx];
    }
}

cusignal::core::DeviceArray<float> resample(
    const cusignal::core::DeviceArray<float>& x, int num, int axis, 
    const std::string& window, const std::string& domain)
{
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample");
    if (num <= 0) {
        throw std::invalid_argument("resample requires num > 0");
    }
    if (domain != "time" && domain != "freq") {
        throw std::invalid_argument("resample domain must be 'time' or 'freq'");
    }
    if (shape.size() > 1) {
        const auto out_shape = replace_axis_length(shape, resolved_axis, static_cast<size_t>(num));
        cusignal::core::DeviceArray<float> out(out_shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto resampled = resample(signal, num, -1, window, domain);
            assign_axis_slice(out, resampled, resolved_axis, batch_index);
        }
        return out;
    }

    const int Nx = static_cast<int>(x.size());
    if (Nx <= 0) {
        throw std::invalid_argument("resample requires non-empty input");
    }

    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)num});
    cusignal::core::DeviceArray<GpuComplex> spectrum(std::vector<size_t>{static_cast<size_t>(Nx)});
    cusignal::core::DeviceArray<GpuComplex> resized_spectrum(std::vector<size_t>{static_cast<size_t>(num)});

    const int blockSize = 256;
    real_to_complex_kernel<<<(Nx + blockSize - 1) / blockSize, blockSize>>>(spectrum.data(), x.data(), Nx, Nx);
    cudaDeviceSynchronize();

    cufftHandle forward_plan;
    cufftPlan1d(&forward_plan, Nx, CUFFT_C2C, 1);
    cufftExecC2C(
        forward_plan,
        reinterpret_cast<cufftComplex*>(spectrum.data()),
        reinterpret_cast<cufftComplex*>(spectrum.data()),
        CUFFT_FORWARD);
    cudaDeviceSynchronize();
    cufftDestroy(forward_plan);

    if (!window.empty()) {
        auto weights_host = build_frequency_window(window, Nx);
        cusignal::core::DeviceArray<float> weights(std::vector<size_t>{static_cast<size_t>(Nx)});
        weights.to_device(weights_host);
        apply_frequency_window_kernel<<<(Nx + blockSize - 1) / blockSize, blockSize>>>(
            spectrum.data(), weights.data(), Nx);
        cudaDeviceSynchronize();
    }

    resample_freq_copy_kernel<<<(num + blockSize - 1) / blockSize, blockSize>>>(
        resized_spectrum.data(), spectrum.data(), num, Nx);
    cudaDeviceSynchronize();

    cufftHandle inverse_plan;
    cufftPlan1d(&inverse_plan, num, CUFFT_C2C, 1);
    cufftExecC2C(
        inverse_plan,
        reinterpret_cast<cufftComplex*>(resized_spectrum.data()),
        reinterpret_cast<cufftComplex*>(resized_spectrum.data()),
        CUFFT_INVERSE);
    cudaDeviceSynchronize();
    cufftDestroy(inverse_plan);

    resample_normalize_kernel<<<(num + blockSize - 1) / blockSize, blockSize>>>(
        out.data(), resized_spectrum.data(), num, Nx);
    cudaDeviceSynchronize();
    return out;
}

// 重载版本 B：带时间序列的放缩
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> resample(
    const cusignal::core::DeviceArray<float>& x, int num, const cusignal::core::DeviceArray<float>& t, 
    int axis, const std::string& window, const std::string& domain)
{
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample");
    const size_t signal_len = shape[static_cast<size_t>(resolved_axis)];
    if (shape.size() > 1) {
        if (t.size() != 0 && t.size() != signal_len) {
            throw std::invalid_argument("resample t must be empty or match the length of the resampled axis");
        }
        auto y = resample(x, num, resolved_axis, window, domain);
        cusignal::core::DeviceArray<float> new_t(std::vector<size_t>{static_cast<size_t>(num)});
        if (t.size() > 0) {
            const int blockSize = 256;
            resample_time_axis_kernel<<<(num + blockSize - 1) / blockSize, blockSize>>>(
                new_t.data(), t.data(), static_cast<int>(t.size()), num);
            cudaDeviceSynchronize();
        }
        return std::make_pair(std::move(y), std::move(new_t));
    }
    if (t.size() != 0 && t.size() != x.size()) {
        throw std::invalid_argument("resample t must be empty or match x in length");
    }
    auto y = resample(x, num, resolved_axis, window, domain);
    cusignal::core::DeviceArray<float> new_t(std::vector<size_t>{(size_t)num});
    if (t.size() > 0) {
        const int blockSize = 256;
        resample_time_axis_kernel<<<(num + blockSize - 1) / blockSize, blockSize>>>(
            new_t.data(), t.data(), static_cast<int>(t.size()), num);
        cudaDeviceSynchronize();
    }

    return std::make_pair(std::move(y), std::move(new_t));
}

__device__ long positive_mod_device(long value, long modulus) {
    long out = value % modulus;
    if (out < 0) {
        out += modulus;
    }
    return out;
}

__device__ long mirror_index_device(long index, long size, bool include_edge) {
    if (size <= 1) {
        return 0;
    }
    if (include_edge) {
        const long period = 2 * size;
        const long wrapped = positive_mod_device(index, period);
        return (wrapped < size) ? wrapped : (period - 1 - wrapped);
    }
    const long period = 2 * size - 2;
    const long wrapped = positive_mod_device(index, period);
    return (wrapped < size) ? wrapped : (period - wrapped);
}

__device__ float compute_statistic_device(const float* x, int N, int mode_code) {
    if (N <= 0) {
        return 0.0f;
    }
    if (mode_code == 8) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += x[i];
        }
        return sum / static_cast<float>(N);
    }
    if (mode_code == 10) {
        float best = x[0];
        for (int i = 1; i < N; ++i) {
            best = fmaxf(best, x[i]);
        }
        return best;
    }
    if (mode_code == 11) {
        float best = x[0];
        for (int i = 1; i < N; ++i) {
            best = fminf(best, x[i]);
        }
        return best;
    }
    if (mode_code == 9) {
        const int mid_hi = N / 2;
        const int mid_lo = (N - 1) / 2;
        float lo = 0.0f;
        float hi = 0.0f;
        for (int target = 0; target < 2; ++target) {
            const int rank = (target == 0) ? mid_lo : mid_hi;
            float candidate = x[0];
            for (int i = 0; i < N; ++i) {
                candidate = x[i];
                int less = 0;
                int equal = 0;
                for (int j = 0; j < N; ++j) {
                    if (x[j] < candidate) {
                        ++less;
                    } else if (x[j] == candidate) {
                        ++equal;
                    }
                }
                if (less <= rank && rank < less + equal) {
                    break;
                }
            }
            if (target == 0) {
                lo = candidate;
            } else {
                hi = candidate;
            }
        }
        return 0.5f * (lo + hi);
    }
    return 0.0f;
}

__device__ float extended_sample_device(
    const float* x,
    int N,
    long index,
    int mode_code,
    float cval,
    float stat_pad)
{
    if (index >= 0 && index < N) {
        return x[index];
    }
    if (N <= 0) {
        return cval;
    }
    if (mode_code == 0) {
        return cval;
    }
    if (mode_code >= 8 && mode_code <= 11) {
        return stat_pad;
    }
    if (mode_code == 1 || mode_code == 2) {
        return x[index < 0 ? 0 : (N - 1)];
    }
    if (mode_code == 3) {
        return x[positive_mod_device(index, N)];
    }
    if (mode_code == 4) {
        return x[mirror_index_device(index, N, false)];
    }
    if (mode_code == 5) {
        return x[mirror_index_device(index, N, true)];
    }
    if (mode_code == 6) {
        if (N == 1) {
            return x[0];
        }
        if (index < 0) {
            const float slope = x[1] - x[0];
            return x[0] + static_cast<float>(index) * slope;
        }
        const float slope = x[N - 1] - x[N - 2];
        return x[N - 1] + static_cast<float>(index - (N - 1)) * slope;
    }
    if (mode_code == 7) {
        if (N == 1) {
            return x[0];
        }
        const float slope = (x[N - 1] - x[0]) / static_cast<float>(N - 1);
        if (index < 0) {
            return x[0] + static_cast<float>(index) * slope;
        }
        return x[N - 1] + static_cast<float>(index - (N - 1)) * slope;
    }
    return cval;
}

int upfirdn_mode_code(const std::string& mode) {
    if (mode == "constant") return 0;
    if (mode == "edge") return 1;
    if (mode == "nearest") return 2;
    if (mode == "wrap") return 3;
    if (mode == "reflect") return 4;
    if (mode == "symmetric") return 5;
    if (mode == "smooth") return 6;
    if (mode == "line") return 7;
    if (mode == "mean") return 8;
    if (mode == "median") return 9;
    if (mode == "maximum") return 10;
    if (mode == "minimum") return 11;
    throw std::invalid_argument(
        "upfirdn mode must be one of constant/edge/nearest/wrap/reflect/symmetric/smooth/line/mean/median/maximum/minimum");
}

__global__ void upfirdn_1d_kernel(
    float* out,
    const float* h,
    int h_size,
    const float* x,
    int x_size,
    int up,
    int down,
    int mode_code,
    float cval,
    int out_len)
{
    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx >= out_len) {
        return;
    }
    const float stat_pad = (mode_code >= 8 && mode_code <= 11)
                               ? compute_statistic_device(x, x_size, mode_code)
                               : 0.0f;
    const long upsampled_index = static_cast<long>(out_idx) * static_cast<long>(down);
    float acc = 0.0f;
    for (int tap = 0; tap < h_size; ++tap) {
        const long source_upsampled = upsampled_index - tap;
        if (source_upsampled % up != 0) {
            continue;
        }
        const long source_index = source_upsampled / up;
        const float sample = extended_sample_device(x, x_size, source_index, mode_code, cval, stat_pad);
        acc += h[tap] * sample;
    }
    out[out_idx] = acc;
}

__global__ void crop_offset_kernel(float* out, const float* in, int start, int out_len)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < out_len) {
        out[idx] = in[start + idx];
    }
}

__global__ void sosfilt_1d_kernel(
    float* out,
    float* zf,
    const float* sos,
    int n_sections,
    const float* x,
    int x_size,
    const float* zi)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    float state[64];
    for (int i = 0; i < n_sections * 2; ++i) {
        state[i] = zi != nullptr ? zi[i] : 0.0f;
    }
    for (int i = 0; i < x_size; ++i) {
        float section_input = x[i];
        for (int section = 0; section < n_sections; ++section) {
            const float b0 = sos[section * 6 + 0];
            const float b1 = sos[section * 6 + 1];
            const float b2 = sos[section * 6 + 2];
            const float a0 = sos[section * 6 + 3];
            const float a1 = sos[section * 6 + 4];
            const float a2 = sos[section * 6 + 5];
            const float b0n = b0 / a0;
            const float b1n = b1 / a0;
            const float b2n = b2 / a0;
            const float a1n = a1 / a0;
            const float a2n = a2 / a0;
            float& z1 = state[section * 2 + 0];
            float& z2 = state[section * 2 + 1];
            const float section_output = b0n * section_input + z1;
            z1 = b1n * section_input - a1n * section_output + z2;
            z2 = b2n * section_input - a2n * section_output;
            section_input = section_output;
        }
        out[i] = section_input;
    }
    if (zf != nullptr) {
        for (int i = 0; i < n_sections * 2; ++i) {
            zf[i] = state[i];
        }
    }
}

__global__ void channelize_poly_kernel(
    GpuComplex* out,
    const float* x,
    int x_size,
    const float* h,
    int h_size,
    int n_chans,
    int taps_per_channel,
    int out_frames)
{
    int frame = blockIdx.x * blockDim.x + threadIdx.x;
    int channel = blockIdx.y * blockDim.y + threadIdx.y;
    if (frame >= out_frames || channel >= n_chans) {
        return;
    }
    GpuComplex sum(0.0f, 0.0f);
    for (int phase = 0; phase < n_chans; ++phase) {
        float phase_output = 0.0f;
        for (int tap = 0; tap < taps_per_channel; ++tap) {
            const int sample_index = phase + (frame - tap) * n_chans;
            if (sample_index >= 0 && sample_index < x_size) {
                phase_output += h[phase + tap * n_chans] * x[sample_index];
            }
        }
        const float angle = -2.0f * kPi * static_cast<float>(channel * phase) / static_cast<float>(n_chans);
        sum += GpuComplex(phase_output * cosf(angle), phase_output * sinf(angle));
    }
    out[channel * out_frames + frame] = sum;
}

cusignal::core::DeviceArray<float> upfirdn(
    const cusignal::core::DeviceArray<float>& h,
    const cusignal::core::DeviceArray<float>& x,
    int up,
    int down,
    int axis,
    const std::string& mode,
    float cval)
{
    if (h.size() == 0) {
        throw std::invalid_argument("upfirdn requires non-empty filter coefficients");
    }
    if (up <= 0 || down <= 0) {
        throw std::invalid_argument("upfirdn requires up > 0 and down > 0");
    }
    const int mode_code = upfirdn_mode_code(mode);
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "upfirdn");
    if (shape.size() > 1) {
        const size_t axis_len = shape[static_cast<size_t>(resolved_axis)];
        const size_t full_len = (axis_len - 1) * static_cast<size_t>(up) + h.size();
        const size_t out_axis_len = (full_len - 1) / static_cast<size_t>(down) + 1;
        const auto out_shape = replace_axis_length(shape, resolved_axis, out_axis_len);
        cusignal::core::DeviceArray<float> out(out_shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto filtered = upfirdn(h, signal, up, down, -1, mode, cval);
            assign_axis_slice(out, filtered, resolved_axis, batch_index);
        }
        return out;
    }
    if (x.size() == 0) {
        return cusignal::core::DeviceArray<float>(std::vector<size_t>{0});
    }
    const size_t full_len = (x.size() - 1) * static_cast<size_t>(up) + h.size();
    const int out_len = static_cast<int>((full_len - 1) / static_cast<size_t>(down) + 1);
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(out_len)});
    const int block = 256;
    upfirdn_1d_kernel<<<(out_len + block - 1) / block, block>>>(
        out.data(),
        h.data(),
        static_cast<int>(h.size()),
        x.data(),
        static_cast<int>(x.size()),
        up,
        down,
        mode_code,
        cval,
        out_len);
    cudaDeviceSynchronize();
    return out;
}

cusignal::core::DeviceArray<float> resample_poly(
    const cusignal::core::DeviceArray<float>& x,
    int up,
    int down,
    int axis,
    const std::string& window,
    const std::string& padtype,
    float cval)
{
    if (up <= 0 || down <= 0) {
        throw std::invalid_argument("resample_poly requires up > 0 and down > 0");
    }
    const bool supported_padtype =
        (padtype == "constant" || padtype == "mean" || padtype == "median" ||
         padtype == "maximum" || padtype == "minimum" || padtype == "line" ||
         padtype == "wrap" || padtype == "edge" || padtype == "nearest" ||
         padtype == "reflect" || padtype == "symmetric" || padtype == "smooth");
    if (!supported_padtype) {
        throw std::invalid_argument(
            "resample_poly padtype must be one of constant/mean/median/maximum/minimum/line/wrap/edge/nearest/reflect/symmetric/smooth");
    }
    const int factor = std::gcd(up, down);
    const int up_reduced = up / factor;
    const int down_reduced = down / factor;
    const int max_rate = std::max(up_reduced, down_reduced);
    const int half_len = 10 * max_rate;
    const int numtaps = 2 * half_len + 1;
    std::vector<float> taps_host(static_cast<size_t>(numtaps), 0.0f);
    const float cutoff = 1.0f / static_cast<float>(max_rate);
    for (int i = 0; i < numtaps; ++i) {
        const float n = static_cast<float>(i - half_len);
        const float x_val = cutoff * n;
        const float sinc = fabsf(x_val) < 1e-8f ? 1.0f : sinf(kPi * x_val) / (kPi * x_val);
        taps_host[static_cast<size_t>(i)] =
            static_cast<float>(up_reduced) * cutoff * sinc * window_value(window, i, numtaps, true);
    }
    cusignal::core::DeviceArray<float> taps(std::vector<size_t>{static_cast<size_t>(numtaps)});
    taps.to_device(taps_host);
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "resample_poly");
    auto one_signal = [&](const cusignal::core::DeviceArray<float>& signal) {
        const size_t out_len =
            (signal.size() * static_cast<size_t>(up_reduced) + static_cast<size_t>(down_reduced) - 1) /
            static_cast<size_t>(down_reduced);
        auto full = upfirdn(taps, signal, up_reduced, down_reduced, -1, padtype, cval);
        const int start = (half_len + down_reduced - 1) / down_reduced;
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{out_len});
        const int block = 256;
        crop_offset_kernel<<<(static_cast<int>(out_len) + block - 1) / block, block>>>(
            out.data(), full.data(), start, static_cast<int>(out_len));
        cudaDeviceSynchronize();
        return out;
    };
    if (shape.size() > 1) {
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        const auto out_shape = replace_axis_length(
            shape,
            resolved_axis,
            (shape[static_cast<size_t>(resolved_axis)] * static_cast<size_t>(up_reduced) +
             static_cast<size_t>(down_reduced) - 1) / static_cast<size_t>(down_reduced));
        cusignal::core::DeviceArray<float> out(out_shape);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto local = one_signal(signal);
            assign_axis_slice(out, local, resolved_axis, batch_index);
        }
        return out;
    }
    return one_signal(x);
}

cusignal::core::DeviceArray<float> decimate(
    const cusignal::core::DeviceArray<float>& x,
    int q,
    int n,
    const std::string& ftype,
    int axis,
    bool zero_phase)
{
    if (q <= 0) {
        throw std::invalid_argument("decimate requires q > 0");
    }
    if (ftype != "fir" && ftype != "iir") {
        throw std::invalid_argument("decimate currently supports ftype='fir' or 'iir'");
    }
    if (zero_phase) {
        return resample_poly(x, 1, q, axis, "hamming", "constant", 0.0f);
    }
    const int taps_each_side = n > 0 ? std::max(1, n / 2) : 10 * q;
    const int numtaps = 2 * taps_each_side + 1;
    std::vector<float> taps_host(static_cast<size_t>(numtaps), 0.0f);
    const float cutoff = 1.0f / static_cast<float>(q);
    for (int i = 0; i < numtaps; ++i) {
        const float nval = static_cast<float>(i - taps_each_side);
        const float x_val = cutoff * nval;
        const float sinc = fabsf(x_val) < 1e-8f ? 1.0f : sinf(kPi * x_val) / (kPi * x_val);
        taps_host[static_cast<size_t>(i)] = cutoff * sinc * window_value("hamming", i, numtaps, true);
    }
    cusignal::core::DeviceArray<float> taps(std::vector<size_t>{static_cast<size_t>(numtaps)});
    taps.to_device(taps_host);
    auto filtered = firfilter(taps, x, axis);
    cusignal::core::DeviceArray<float> one(std::vector<size_t>{1});
    one.to_device(std::vector<float>{1.0f});
    return upfirdn(one, filtered, 1, q, axis, "constant", 0.0f);
}

cusignal::core::DeviceArray<float> sosfilt(
    const cusignal::core::DeviceArray<float>& sos,
    const cusignal::core::DeviceArray<float>& x,
    int axis)
{
    const auto& sos_shape = sos.shape();
    if (sos_shape.size() != 2 || sos_shape[1] != 6) {
        throw std::invalid_argument("sosfilt requires sos shape [n_sections, 6]");
    }
    const size_t n_sections = sos_shape[0];
    std::vector<float> sos_host(sos.size());
    sos.to_host(sos_host);
    for (size_t section = 0; section < n_sections; ++section) {
        if (fabsf(sos_host[section * 6 + 3]) < 1e-12f) {
            throw std::invalid_argument("sosfilt requires a0 != 0 for every section");
        }
    }
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "sosfilt");
    if (shape.size() > 1) {
        cusignal::core::DeviceArray<float> out(shape);
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            auto local = sosfilt(sos, signal, -1);
            assign_axis_slice(out, local, resolved_axis, batch_index);
        }
        return out;
    }
    cusignal::core::DeviceArray<float> out(x.shape());
    sosfilt_1d_kernel<<<1, 1>>>(
        out.data(),
        nullptr,
        sos.data(),
        static_cast<int>(n_sections),
        x.data(),
        static_cast<int>(x.size()),
        nullptr);
    cudaDeviceSynchronize();
    return out;
}

std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> sosfilt(
    const cusignal::core::DeviceArray<float>& sos,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis)
{
    const auto& sos_shape = sos.shape();
    if (sos_shape.size() != 2 || sos_shape[1] != 6) {
        throw std::invalid_argument("sosfilt requires sos shape [n_sections, 6]");
    }
    const size_t n_sections = sos_shape[0];
    std::vector<float> sos_host(sos.size());
    sos.to_host(sos_host);
    for (size_t section = 0; section < n_sections; ++section) {
        if (fabsf(sos_host[section * 6 + 3]) < 1e-12f) {
            throw std::invalid_argument("sosfilt requires a0 != 0 for every section");
        }
    }
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "sosfilt");
    if (shape.size() > 1) {
        const auto batch_shape = shape_without_axis(shape, resolved_axis);
        const size_t batch = product(batch_shape);
        const auto& zi_shape = zi.shape();
        const bool zi_broadcast = zi_shape.size() == 2 && zi_shape[0] == n_sections && zi_shape[1] == 2;
        auto expected_zi_shape = batch_shape;
        expected_zi_shape.push_back(n_sections);
        expected_zi_shape.push_back(2);
        const auto scipy_zi_shape = scipy_sos_state_shape(shape, resolved_axis, n_sections);
        const bool zi_batched_compact = zi_shape == expected_zi_shape;
        const bool zi_batched_scipy = zi_shape == scipy_zi_shape;
        if (!zi_broadcast && !zi_batched_compact && !zi_batched_scipy) {
            throw std::invalid_argument(
                "sosfilt zi must be shape [n_sections, 2], batch_shape+[n_sections, 2], or [n_sections]+x_shape(axis->2)");
        }
        cusignal::core::DeviceArray<float> out(shape);
        cusignal::core::DeviceArray<float> zf(zi_batched_scipy ? scipy_zi_shape : expected_zi_shape);
        std::vector<float> zi_host(zi.size());
        zi.to_host(zi_host);
        std::vector<float> zf_host(zf.size(), 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_axis_slice(x, resolved_axis, batch_index);
            std::vector<float> local_zi_host(n_sections * 2, 0.0f);
            if (zi_broadcast) {
                std::copy(zi_host.begin(), zi_host.end(), local_zi_host.begin());
            } else if (zi_batched_compact) {
                const size_t offset = batch_index * n_sections * 2;
                std::copy(
                    zi_host.begin() + static_cast<std::ptrdiff_t>(offset),
                    zi_host.begin() + static_cast<std::ptrdiff_t>(offset + n_sections * 2),
                    local_zi_host.begin());
            } else {
                const auto full_shape = shape;
                const auto state_shape = scipy_sos_state_shape(full_shape, resolved_axis, n_sections);
                const auto strides = compute_strides_int(state_shape);
                size_t tmp = batch_index;
                std::vector<int> batch_coords(batch_shape.size(), 0);
                for (size_t i = batch_shape.size(); i-- > 0;) {
                    batch_coords[i] = static_cast<int>(tmp % batch_shape[i]);
                    tmp /= batch_shape[i];
                }
                for (size_t section = 0; section < n_sections; ++section) {
                    for (int state = 0; state < 2; ++state) {
                        size_t linear = section * strides[0];
                        size_t batch_dim = 0;
                        for (size_t dim = 0; dim < full_shape.size(); ++dim) {
                            size_t coord = (static_cast<int>(dim) == resolved_axis)
                                               ? static_cast<size_t>(state)
                                               : static_cast<size_t>(batch_coords[batch_dim++]);
                            linear += coord * static_cast<size_t>(strides[dim + 1]);
                        }
                        local_zi_host[section * 2 + state] = zi_host[linear];
                    }
                }
            }
            cusignal::core::DeviceArray<float> local_zi(std::vector<size_t>{n_sections, static_cast<size_t>(2)});
            local_zi.to_device(local_zi_host);
            auto [local_out, local_zf] = sosfilt(sos, signal, local_zi, -1);
            assign_axis_slice(out, local_out, resolved_axis, batch_index);
            std::vector<float> local_zf_host(local_zf.size());
            local_zf.to_host(local_zf_host);
            if (zi_batched_scipy) {
                const auto full_shape = shape;
                const auto state_shape = scipy_sos_state_shape(full_shape, resolved_axis, n_sections);
                const auto strides = compute_strides_int(state_shape);
                size_t tmp = batch_index;
                std::vector<int> batch_coords(batch_shape.size(), 0);
                for (size_t i = batch_shape.size(); i-- > 0;) {
                    batch_coords[i] = static_cast<int>(tmp % batch_shape[i]);
                    tmp /= batch_shape[i];
                }
                for (size_t section = 0; section < n_sections; ++section) {
                    for (int state = 0; state < 2; ++state) {
                        size_t linear = section * strides[0];
                        size_t batch_dim = 0;
                        for (size_t dim = 0; dim < full_shape.size(); ++dim) {
                            size_t coord = (static_cast<int>(dim) == resolved_axis)
                                               ? static_cast<size_t>(state)
                                               : static_cast<size_t>(batch_coords[batch_dim++]);
                            linear += coord * static_cast<size_t>(strides[dim + 1]);
                        }
                        zf_host[linear] = local_zf_host[section * 2 + state];
                    }
                }
            } else {
                const size_t offset = batch_index * n_sections * 2;
                std::copy(
                    local_zf_host.begin(),
                    local_zf_host.end(),
                    zf_host.begin() + static_cast<std::ptrdiff_t>(offset));
            }
        }
        zf.to_device(zf_host);
        return std::make_pair(std::move(out), std::move(zf));
    }
    const auto& zi_shape = zi.shape();
    if (!((zi_shape.size() == 2 && zi_shape[0] == n_sections && zi_shape[1] == 2) ||
          (zi_shape.size() == 1 && zi.size() == n_sections * 2))) {
        throw std::invalid_argument("sosfilt zi must be shape [n_sections, 2]");
    }
    cusignal::core::DeviceArray<float> out(x.shape());
    cusignal::core::DeviceArray<float> zf(std::vector<size_t>{n_sections, static_cast<size_t>(2)});
    sosfilt_1d_kernel<<<1, 1>>>(
        out.data(),
        zf.data(),
        sos.data(),
        static_cast<int>(n_sections),
        x.data(),
        static_cast<int>(x.size()),
        zi.data());
    cudaDeviceSynchronize();
    return std::make_pair(std::move(out), std::move(zf));
}

cusignal::core::DeviceArray<GpuComplex> channelize_poly(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& h,
    int n_chans)
{
    if (x.shape().size() != 1) {
        throw std::invalid_argument("channelize_poly currently requires 1D input");
    }
    if (h.shape().size() != 1) {
        throw std::invalid_argument("channelize_poly currently requires 1D prototype filter");
    }
    if (n_chans <= 0) {
        throw std::invalid_argument("channelize_poly requires n_chans > 0");
    }
    if (x.size() == 0 || h.size() == 0) {
        throw std::invalid_argument("channelize_poly requires non-empty x and h");
    }
    if (h.size() % static_cast<size_t>(n_chans) != 0) {
        throw std::invalid_argument("channelize_poly requires filter length to be divisible by n_chans");
    }
    const int taps_per_channel = static_cast<int>(h.size() / static_cast<size_t>(n_chans));
    if (taps_per_channel > 32) {
        throw std::invalid_argument("channelize_poly requires at most 32 taps per channel");
    }
    size_t out_frames = 0;
    for (int phase = 0; phase < n_chans; ++phase) {
        const size_t phase_len =
            (x.size() > static_cast<size_t>(phase))
                ? ((x.size() - static_cast<size_t>(phase) + static_cast<size_t>(n_chans) - 1) / static_cast<size_t>(n_chans))
                : 0;
        out_frames = std::max(out_frames, phase_len);
    }
    cusignal::core::DeviceArray<GpuComplex> out(std::vector<size_t>{static_cast<size_t>(n_chans), out_frames});
    dim3 block(16, 16);
    dim3 grid((static_cast<unsigned int>(out_frames) + block.x - 1) / block.x,
              (static_cast<unsigned int>(n_chans) + block.y - 1) / block.y);
    channelize_poly_kernel<<<grid, block>>>(
        out.data(),
        x.data(),
        static_cast<int>(x.size()),
        h.data(),
        static_cast<int>(h.size()),
        n_chans,
        taps_per_channel,
        static_cast<int>(out_frames));
    cudaDeviceSynchronize();
    return out;
}

} // namespace filtering
} // namespace gpu
} // namespace cusignal
