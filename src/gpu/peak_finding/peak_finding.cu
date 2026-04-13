#include "cusignal/gpu/peak_finding.h"
#include "cusignal/cpu/peak_finding_cpu.h"
#include "cusignal/core/host_array.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace gpu {
namespace peak_finding {

namespace {

cusignal::core::HostArray<float> to_host_array(const cusignal::core::DeviceArray<float>& input)
{
    cusignal::core::HostArray<float> out(input.shape());
    std::vector<float> host(input.size());
    input.to_host(host);
    out.from_host(host);
    return out;
}

cusignal::core::DeviceArray<int> to_device_array(const cusignal::core::HostArray<int>& input)
{
    cusignal::core::DeviceArray<int> out(input.shape());
    std::vector<int> host;
    input.to_host(host);
    out.to_device(host);
    return out;
}

}  // namespace

// 定义用于底层的比较器枚举
enum class ComparatorOp {
    GREATER,
    LESS
};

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
    if (data.shape().size() == 2) {
        auto host_out = cusignal::cpu::peak_finding::argrelextrema(
            to_host_array(data), comparator, axis, order, mode);
        return to_device_array(host_out);
    }
    if (axis != 0 && axis != -1) {
        throw std::invalid_argument("Only 1D argrelextrema is supported.");
    }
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

    int N = data.size();
    if (N == 0) {
        return cusignal::core::DeviceArray<int>(std::vector<size_t>{0});
    }

    // 1. 分配容量上限为 N 的临时索引数组和原子计数器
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
        std::vector<int> host_indices(static_cast<size_t>(h_count));
        cudaMemcpy(host_indices.data(), d_out_indices, h_count * sizeof(int), cudaMemcpyDeviceToHost);
        std::sort(host_indices.begin(), host_indices.end());
        final_out.to_device(host_indices);
    }

    // 清理临时内存
    cudaFree(d_out_indices);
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
