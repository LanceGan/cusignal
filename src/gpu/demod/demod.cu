#include "cusignal/gpu/demod.h"
#include "cusignal/cpu/demod_cpu.h"
#include "cusignal/core/host_array.h"
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace gpu {
namespace demod {

namespace {

using GpuComplex = cusignal::core::Complex64;

cusignal::core::HostArray<std::complex<float>> to_host_complex_array(
    const cusignal::core::DeviceArray<GpuComplex>& input)
{
    std::vector<GpuComplex> device_values(input.size());
    input.to_host(device_values);
    std::vector<std::complex<float>> host_values(device_values.size());
    for (size_t i = 0; i < device_values.size(); ++i) {
        host_values[i] = std::complex<float>(device_values[i].real(), device_values[i].imag());
    }
    cusignal::core::HostArray<std::complex<float>> out(input.shape());
    out.from_host(host_values);
    return out;
}

cusignal::core::DeviceArray<float> to_device_array(
    const cusignal::core::HostArray<float>& input)
{
    cusignal::core::DeviceArray<float> out(input.shape());
    std::vector<float> host;
    input.to_host(host);
    out.to_device(host);
    return out;
}

}  // namespace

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
        // 这在数学上 100% 等效于 Python 里的 unwrap + diff！
        out[idx] = atan2f(imag_part, real_part);
    }
}

cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    int axis)
{
    if (x.shape().size() == 2) {
        auto host_out = cusignal::cpu::demod::fm_demod(to_host_complex_array(x), axis);
        return to_device_array(host_out);
    }
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D fm_demod is supported.");
    }

    int N = x.size();
    if (N <= 1) {
        return cusignal::core::DeviceArray<float>(std::vector<size_t>{0});
    }

    // 严格对齐 Python 中的 cp.diff 行为，输出长度为 N-1
    int N_out = N - 1;
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)N_out});

    int blockSize = 256;
    int gridSize = (N_out + blockSize - 1) / blockSize;

    fm_demod_kernel<<<gridSize, blockSize>>>(out.data(), x.data(), N_out);
    cudaDeviceSynchronize();

    return out;
}

} // namespace demod
} // namespace gpu
} // namespace cusignal
