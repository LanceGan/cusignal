#pragma once
#include "cusignal/core/device_array.h"
#include <memory>

namespace cusignal {
namespace gpu {
namespace estimation {

// 100% 对齐 cusignal.estimation.filters.KalmanFilter
class KalmanFilter {
public:
    int dim_x;  // 状态变量维度 (例如 x, y, vx, vy 则是 4)
    int dim_z;  // 测量变量维度 (例如只测 x, y 则是 2)
    int dim_u;  // 控制变量维度 (默认 0)
    int points; // 并发追踪的目标数量

    // 核心状态矩阵 (维度统一为 [points, dim1, dim2] 展平存储)
    cusignal::core::DeviceArray<float> x; // 状态估计 [points, dim_x, 1]
    cusignal::core::DeviceArray<float> P; // 状态协方差 [points, dim_x, dim_x]
    cusignal::core::DeviceArray<float> Q; // 过程噪声 [points, dim_x, dim_x]
    cusignal::core::DeviceArray<float> F; // 状态转移矩阵 [points, dim_x, dim_x]
    cusignal::core::DeviceArray<float> H; // 测量矩阵 [points, dim_z, dim_x]
    cusignal::core::DeviceArray<float> R; // 测量噪声 [points, dim_z, dim_z]
    cusignal::core::DeviceArray<float> z; // 测量输入 [points, dim_z, 1]
    cusignal::core::DeviceArray<float> _alpha_sq; // 衰减记忆系数 [points, 1, 1]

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
