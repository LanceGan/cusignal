#pragma once
#include "cusignal/core/device_array.h"
#include <memory>

namespace cusignal {
namespace gpu {
namespace estimation {

// KalmanFilter
// 当前实现优先对齐任务二所需的单目标/小批量接口语义
class KalmanFilter {
public:
    int dim_x;  // 状态变量维度 (例如 x, y, vx, vy 则是 4)
    int dim_z;  // 测量变量维度 (例如只测 x, y 则是 2)
    int dim_u;  // 控制变量维度 (默认 0)
    int points; // 并发追踪的目标数量，`points == 1` 时优先采用单目标紧凑 shape

    // 单目标: x[dim_x], P/Q/F[dim_x, dim_x], B[dim_x, dim_u],
    // H[dim_z, dim_x], R[dim_z, dim_z], z[dim_z]
    // 批处理: [points, ...] 展平存储
    cusignal::core::DeviceArray<float> x; // 状态估计
    cusignal::core::DeviceArray<float> P; // 状态协方差
    cusignal::core::DeviceArray<float> Q; // 过程噪声
    cusignal::core::DeviceArray<float> F; // 状态转移矩阵
    cusignal::core::DeviceArray<float> B; // 控制矩阵
    cusignal::core::DeviceArray<float> H; // 测量矩阵
    cusignal::core::DeviceArray<float> R; // 测量噪声
    cusignal::core::DeviceArray<float> z; // 测量输入
    cusignal::core::DeviceArray<float> _alpha_sq; // 衰减记忆系数
    cusignal::core::DeviceArray<int> _status_flag; // 内部错误标志，避免重复 cudaMalloc/cudaFree

    // 构造函数
    KalmanFilter(int dim_x, int dim_z, int dim_u = 0, int points = 1);

    // 预测步骤 (先验估计)
    // 对应 Python: kf.predict(u=None, B=None, F=None, Q=None)
    void predict(
        const cusignal::core::DeviceArray<float>* u = nullptr,
        const cusignal::core::DeviceArray<float>* B = nullptr,
        const cusignal::core::DeviceArray<float>* F_override = nullptr,
        const cusignal::core::DeviceArray<float>* Q_override = nullptr);

    // 更新步骤 (后验估计)
    // 对应 Python: kf.update(z, R=None, H=None)
    void update(
        const cusignal::core::DeviceArray<float>& z_in,
        const cusignal::core::DeviceArray<float>* R_override = nullptr,
        const cusignal::core::DeviceArray<float>* H_override = nullptr);
};

} // namespace estimation
} // namespace gpu
} // namespace cusignal
