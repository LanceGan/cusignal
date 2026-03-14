#include "cusignal/filtering.h"

namespace cusignal {
namespace filtering {

// ==========================================
// 核心 Kernel: Shared Memory 优化的因果 1D 卷积
// 完美复刻 Python cusignal.firfilter (对标 MATLAB filter 行为)
// ==========================================
__global__ void firfilter_kernel(float* out, const float* in, const float* taps, int N, int numtaps) {
    extern __shared__ float s_mem[];
    
    // 共享内存布局：先存 numtaps 个系数，剩下的存信号历史数据
    float* s_taps = s_mem; 
    float* s_in = &s_mem[numtaps]; 

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int idx = bx * blockDim.x + tx;

    // 1. 协同加载：把滤波器系数搬进 L1 缓存
    if (tx < numtaps) {
        s_taps[tx] = taps[tx];
    }

    // 2. 协同加载：把当前 Block 的输入数据搬进 L1
    // s_in 数组的最后面对应当前数据，前面留给历史光晕
    int s_idx = tx + numtaps - 1;
    if (idx < N) {
        s_in[s_idx] = in[idx];
    } else {
        s_in[s_idx] = 0.0f;
    }

    // 3. 【核心逻辑】：加载左侧历史数据 (Left Halo)
    // 因果滤波器只需要看过去的数据，所以我们只搬运左边的光晕！
    if (tx < numtaps - 1) {
        int left_idx = bx * blockDim.x - (numtaps - 1) + tx;
        s_in[tx] = (left_idx >= 0) ? in[left_idx] : 0.0f;
    }

    // 等待所有线程搬运完毕！
    __syncthreads();

    // 4. 极速计算：因果卷积 sum(x[n-k] * h[k])
    if (idx < N) {
        float sum = 0.0f;
        for (int j = 0; j < numtaps; ++j) {
            // s_idx 是当前时刻，减去 j 就是历史时刻
            sum += s_in[s_idx - j] * s_taps[j];
        }
        out[idx] = sum;
    }
}

// ==========================================
// 调度控制层
// ==========================================
void firfilter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    const cusignal::core::DeviceArray<float>& taps)
{
    int N = in.size();
    int numtaps = taps.size();
    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    // 内存需求：系数(numtaps) + 当前块(blockSize) + 左光晕(numtaps - 1)
    size_t shared_mem_size = (blockSize + 2 * numtaps - 1) * sizeof(float);

    firfilter_kernel<<<gridSize, blockSize, shared_mem_size>>>(
        out.data(), in.data(), taps.data(), N, numtaps
    );
    cudaDeviceSynchronize();
}

} // namespace filtering
} // namespace cusignal