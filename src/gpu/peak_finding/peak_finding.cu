#include "cusignal/gpu/peak_finding.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace gpu {
namespace peak_finding {

// 定义用于底层的比较器枚举
enum class ComparatorOp {
    GREATER,
    LESS
};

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
        throw std::invalid_argument("argrelextrema requires at least 1D input");
    }
    const int rank = static_cast<int>(shape.size());
    const int resolved = (axis < 0) ? axis + rank : axis;
    if (resolved < 0 || resolved >= rank) {
        throw std::invalid_argument("argrelextrema axis out of range");
    }
    return resolved;
}

// ==========================================
// 核心寻峰 Kernel：无分支、单次扫描、原子写入
// ==========================================
__global__ void argrelextrema_kernel(
    int* out_indices, int* d_count, const float* data,
    int N, int order, ComparatorOp op, bool is_clip)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        float main_val = data[idx];
        bool is_extremum = true;

        // 严格对齐 Python 源码中的 for shift in range(1, order + 1)
        for (int shift = 1; shift <= order; ++shift) {
            int p_loc = idx + shift;
            int m_loc = idx - shift;

            // 严格对齐 mode="clip" 时的边界裁剪保护
            if (is_clip) {
                if (p_loc >= N) p_loc = N - 1;
                if (m_loc < 0) m_loc = 0;
            } else { 
                // 对应 "wrap" (周期边界)
                if (p_loc >= N) p_loc -= N;
                if (m_loc < 0) m_loc += N;
            }

            float plus_val = data[p_loc];
            float minus_val = data[m_loc];

            bool plus_cmp = false;
            bool minus_cmp = false;

            // 严格要求严格不等式 (> 或 <)，这对应 Python 源码中的 cp.greater/cp.less
            // 意味着遇到顶部平坦的峰（连续相等的值）将不会被判定为峰值
            if (op == ComparatorOp::GREATER) {
                plus_cmp = (main_val > plus_val);
                minus_cmp = (main_val > minus_val);
            } else {
                plus_cmp = (main_val < plus_val);
                minus_cmp = (main_val < minus_val);
            }

            // 任何一个不满足，立刻短路跳出
            if (!plus_cmp || !minus_cmp) {
                is_extremum = false;
                break;
            }
        }

        // 如果在给定 order 范围内确实是极值，通过原子操作写入结果数组
        if (is_extremum) {
            int pos = atomicAdd(d_count, 1);
            out_indices[pos] = idx;
        }
    }
}

__global__ void argrelextrema_nd_kernel(
    int* out_coords,
    int* d_count,
    const float* data,
    const int* shape,
    const int* strides,
    int rank,
    int axis,
    int order,
    ComparatorOp op,
    bool is_clip,
    int total_size)
{
    int flat_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (flat_index >= total_size) {
        return;
    }

    int tmp = flat_index;
    int axis_coord = 0;
    for (int dim = 0; dim < rank; ++dim) {
        const int coord = tmp / strides[dim];
        tmp %= strides[dim];
        if (dim == axis) {
            axis_coord = coord;
        }
    }

    const int axis_len = shape[axis];
    const float main_val = data[flat_index];
    bool is_extremum = true;
    for (int shift = 1; shift <= order; ++shift) {
        int left = axis_coord - shift;
        int right = axis_coord + shift;
        if (is_clip) {
            if (left < 0) {
                left = 0;
            }
            if (right >= axis_len) {
                right = axis_len - 1;
            }
        } else {
            left = (left % axis_len + axis_len) % axis_len;
            right %= axis_len;
        }
        const int left_index = flat_index + (left - axis_coord) * strides[axis];
        const int right_index = flat_index + (right - axis_coord) * strides[axis];
        const float left_val = data[left_index];
        const float right_val = data[right_index];
        const bool left_ok = (op == ComparatorOp::GREATER) ? (main_val > left_val) : (main_val < left_val);
        const bool right_ok = (op == ComparatorOp::GREATER) ? (main_val > right_val) : (main_val < right_val);
        if (!left_ok || !right_ok) {
            is_extremum = false;
            break;
        }
    }

    if (is_extremum) {
        const int pos = atomicAdd(d_count, 1);
        int coord_tmp = flat_index;
        for (int dim = 0; dim < rank; ++dim) {
            out_coords[pos * rank + dim] = coord_tmp / strides[dim];
            coord_tmp %= strides[dim];
        }
    }
}

// ==========================================
// argrelextrema 主接口
// ==========================================
cusignal::core::DeviceArray<int> argrelextrema(
    const cusignal::core::DeviceArray<float>& data,
    const std::string& comparator,
    int axis,
    int order,
    const std::string& mode)
{
    const auto& shape = data.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    if (order < 1) {
        throw std::invalid_argument("argrelextrema order must be >= 1");
    }

    bool is_clip = true;
    if (mode == "wrap") {
        is_clip = false;
    } else if (mode != "clip") {
        throw std::invalid_argument("Unsupported argrelextrema mode");
    }

    ComparatorOp op;
    if (comparator == "greater") {
        op = ComparatorOp::GREATER;
    } else if (comparator == "less") {
        op = ComparatorOp::LESS;
    } else {
        throw std::invalid_argument("argrelextrema comparator must be 'greater' or 'less'");
    }

    const int total_size = static_cast<int>(data.size());
    if (total_size == 0) {
        if (shape.size() == 1) {
            return cusignal::core::DeviceArray<int>(std::vector<size_t>{0});
        }
        return cusignal::core::DeviceArray<int>(std::vector<size_t>{0, shape.size()});
    }

    if (shape.size() == 1) {
        const int N = total_size;
    int* d_out_indices;
    cudaMalloc(&d_out_indices, N * sizeof(int));
    
    int* d_count;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));

    // 2. 发射 Kernel 进行极速探测
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    argrelextrema_kernel<<<gridSize, blockSize>>>(
        d_out_indices, d_count, data.data(), N, order, op, is_clip);
    cudaDeviceSynchronize();

    // 3. 取回实际探测到的峰值数量
    int h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);

    // 4. 精确分配最终输出数组
    cusignal::core::DeviceArray<int> final_out(std::vector<size_t>{(size_t)h_count});
    if (h_count > 0) {
        cudaMemcpy(final_out.data(), d_out_indices, h_count * sizeof(int), cudaMemcpyDeviceToDevice);
    }

    // 清理临时内存
    cudaFree(d_out_indices);
    cudaFree(d_count);

    return final_out;
    }

    const auto d_shape = to_device_ints(to_int_shape(shape));
    const auto d_strides = to_device_ints(compute_strides(shape));
    int* d_out_coords = nullptr;
    cudaMalloc(&d_out_coords, static_cast<size_t>(total_size * shape.size()) * sizeof(int));
    int* d_count = nullptr;
    cudaMalloc(&d_count, sizeof(int));
    cudaMemset(d_count, 0, sizeof(int));

    const int blockSize = 256;
    const int gridSize = (total_size + blockSize - 1) / blockSize;
    argrelextrema_nd_kernel<<<gridSize, blockSize>>>(
        d_out_coords,
        d_count,
        data.data(),
        d_shape.data(),
        d_strides.data(),
        static_cast<int>(shape.size()),
        resolved_axis,
        order,
        op,
        is_clip,
        total_size);
    cudaDeviceSynchronize();

    int h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    cusignal::core::DeviceArray<int> final_out(std::vector<size_t>{static_cast<size_t>(h_count), shape.size()});
    if (h_count > 0) {
        cudaMemcpy(
            final_out.data(),
            d_out_coords,
            static_cast<size_t>(h_count * static_cast<int>(shape.size())) * sizeof(int),
            cudaMemcpyDeviceToDevice);
    }
    cudaFree(d_out_coords);
    cudaFree(d_count);
    return final_out;
}

// ==========================================
// 极简包装接口：argrelmin 和 argrelmax
// ==========================================
cusignal::core::DeviceArray<int> argrelmin(
    const cusignal::core::DeviceArray<float>& data, int axis, int order, const std::string& mode)
{
    // 对齐 Python: return argrelextrema(data, cp.less, axis, order, mode)
    return argrelextrema(data, "less", axis, order, mode);
}

cusignal::core::DeviceArray<int> argrelmax(
    const cusignal::core::DeviceArray<float>& data, int axis, int order, const std::string& mode)
{
    // 对齐 Python: return argrelextrema(data, cp.greater, axis, order, mode)
    return argrelextrema(data, "greater", axis, order, mode);
}

} // namespace peak_finding
} // namespace gpu
} // namespace cusignal
