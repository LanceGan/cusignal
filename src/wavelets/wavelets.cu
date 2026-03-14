#include "cusignal/wavelets.h"
#include <math.h>

namespace cusignal {
namespace wavelets {

// ==========================================
// 核心 Kernel: 2D Grid 实时小波生成 + 零相位滑动卷积
// ==========================================
__global__ void cwt_ricker_kernel(float* out_matrix, const float* in_signal, int N, int num_widths) {
    int t_idx = blockIdx.x * blockDim.x + threadIdx.x; // X 轴：时间点
    int w_idx = blockIdx.y;                            // Y 轴：尺度 (Width)

    if (t_idx < N && w_idx < num_widths) {
        float width = (float)(w_idx + 1); // 尺度从 1 到 30
        
        // Python 基线逻辑：小波长度 M 为 10 * width 和 N 之间的较小值
        int M = (int)fminf(10.0f * width, (float)N);
        
        // 既然 Ricker 是偶对称的，我们继续沿用偶数长度的完美偏移量 M/2
        int shift = M / 2;
        
        // Ricker 小波振幅系数: A = 2 / (sqrt(3*a) * pi^0.25)
        // 提前算出常数 pi^0.25 ≈ 1.3313353638f 节省算力
        float pi_q = 1.3313353638f; 
        float A = 2.0f / (sqrtf(3.0f * width) * pi_q);
        
        float sum = 0.0f;
        float a_sq = width * width;

        // 执行滑动卷积，同时“实时生成”小波系数！
        for (int j = 0; j < M; ++j) {
            int sig_idx = t_idx + j - shift;
            
            if (sig_idx >= 0 && sig_idx < N) {
                // 1. 实时计算当前点的小波值 (Math over Memory!)
                float x = (float)j - (M - 1.0f) / 2.0f;
                float xsq = x * x;
                
                float mod = 1.0f - (xsq / a_sq);
                float gauss = expf(-xsq / (2.0f * a_sq));
                float wav_val = A * mod * gauss; // 最终的 Ricker 系数
                
                // 2. 乘加累积
                sum += in_signal[sig_idx] * wav_val;
            }
        }
        
        // 写入 2D 矩阵 (Row-Major 按行优先展开: 行索引 * 列数 + 列索引)
        out_matrix[w_idx * N + t_idx] = sum;
    }
}

// ==========================================
// 调度控制层
// ==========================================
void cwt_ricker(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out_matrix,
    int num_widths)
{
    int N = in.size();
    
    // 【架构精髓】：启动 2D Grid！
    // x 轴分块处理 2000 个时间点，y 轴直接映射 30 个尺度
    dim3 blockSize(256, 1);
    dim3 gridSize((N + blockSize.x - 1) / blockSize.x, num_widths);

    cwt_ricker_kernel<<<gridSize, blockSize>>>(out_matrix.data(), in.data(), N, num_widths);
    
    cudaDeviceSynchronize();
}

} // namespace wavelets
} // namespace cusignal