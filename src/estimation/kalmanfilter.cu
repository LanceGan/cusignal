#include "cusignal/estimation.h"

namespace cusignal {
namespace estimation {

// ==========================================
// 核心 Kernel: 显存驻留型单线程卡尔曼滤波
// ==========================================
__global__ void kalman_1d_kernel(float* out, const float* in, int N, float Q, float R) {
    // 【架构精髓】：只让 block 0 的 thread 0 工作，实现严格串行
    // 目的是避免 PCIe 传输，直接在显存内完成微秒级计算
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float x_est = 0.0f; // 初始状态
        float P = 1.0f;     // 初始协方差

        for (int k = 0; k < N; ++k) {
            // 1. 预测 (Predict)
            float x_pred = x_est;
            float P_pred = P + Q;

            // 2. 更新 (Update)
            float K = P_pred / (P_pred + R); // 卡尔曼增益
            x_est = x_pred + K * (in[k] - x_pred);
            P = (1.0f - K) * P_pred;

            // 写入输出
            out[k] = x_est;
        }
    }
}

// ==========================================
// 调度控制层
// ==========================================
void kalmanfilter(
    const cusignal::core::DeviceArray<float>& in,
    cusignal::core::DeviceArray<float>& out,
    float Q, float R)
{
    int N = in.size();
    
    // 【极其特殊】：启动参数为 <<<1, 1>>>
    // 只有 1 个 Block，1 个 Thread！
    kalman_1d_kernel<<<1, 1>>>(out.data(), in.data(), N, Q, R);
    
    cudaDeviceSynchronize();
}

} // namespace estimation
} // namespace cusignal