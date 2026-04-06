#include "cusignal/gpu/estimation.h"
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace cusignal {
namespace gpu {
namespace estimation {

// 辅助函数：生成批量的单位矩阵 (Identity)
void init_batched_identity(float* data, int points, int dim) {
    std::vector<float> host_data(points * dim * dim, 0.0f);
    for (int p = 0; p < points; ++p) {
        for (int i = 0; i < dim; ++i) {
            host_data[p * dim * dim + i * dim + i] = 1.0f; // 对角线为 1
        }
    }
    cudaMemcpy(data, host_data.data(), points * dim * dim * sizeof(float), cudaMemcpyHostToDevice);
}

void init_batched_ones(float* data, int points) {
    std::vector<float> host_data(points, 1.0f);
    cudaMemcpy(data, host_data.data(), points * sizeof(float), cudaMemcpyHostToDevice);
}

// 构造函数：初始化所有显存矩阵
KalmanFilter::KalmanFilter(int dim_x, int dim_z, int dim_u, int points)
    : dim_x(dim_x), dim_z(dim_z), dim_u(dim_u), points(points),
      x(std::vector<size_t>{(size_t)points, (size_t)dim_x, 1}),
      P(std::vector<size_t>{(size_t)points, (size_t)dim_x, (size_t)dim_x}),
      Q(std::vector<size_t>{(size_t)points, (size_t)dim_x, (size_t)dim_x}),
      F(std::vector<size_t>{(size_t)points, (size_t)dim_x, (size_t)dim_x}),
      H(std::vector<size_t>{(size_t)points, (size_t)dim_z, (size_t)dim_x}),
      R(std::vector<size_t>{(size_t)points, (size_t)dim_z, (size_t)dim_z}),
      z(std::vector<size_t>{(size_t)points, (size_t)dim_z, 1}),
      _alpha_sq(std::vector<size_t>{(size_t)points, 1, 1})
{
    if (dim_x < 1 || dim_z < 1 || dim_u < 0) {
        throw std::invalid_argument("Invalid dimensions for KalmanFilter");
    }

    // 严格对齐 Python 源码的初始化逻辑: cp.identity()
    cudaMemset(x.data(), 0, points * dim_x * sizeof(float));
    cudaMemset(H.data(), 0, points * dim_z * dim_x * sizeof(float));
    
    init_batched_identity(P.data(), points, dim_x);
    init_batched_identity(Q.data(), points, dim_x);
    init_batched_identity(F.data(), points, dim_x);
    init_batched_identity(R.data(), points, dim_z);
    
    init_batched_ones(_alpha_sq.data(), points);
}

// ==========================================
// 核心 Kernel: 批量 Predict (先验估计)
// ==========================================
__global__ void kf_predict_kernel(
    float* x, float* P, const float* F, const float* Q, const float* alpha_sq, 
    int points, int dim_x) 
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < points) {
        int x_offset = p * dim_x;
        int mat_offset = p * dim_x * dim_x;
        
        // 1. 状态预测: x = F * x
        float new_x[16]; // 假设 dim_x 最大不超过 16
        for (int i = 0; i < dim_x; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < dim_x; ++j) {
                sum += F[mat_offset + i * dim_x + j] * x[x_offset + j];
            }
            new_x[i] = sum;
        }
        for (int i = 0; i < dim_x; ++i) x[x_offset + i] = new_x[i];

        // 2. 协方差预测: P = alpha * F * P * F^T + Q
        float new_P[256]; // 16x16
        float alpha = alpha_sq[p];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                // 计算 (F * P * F^T)_{i,j} = sum_k sum_l F_{i,k} P_{k,l} F_{j,l}
                for (int k = 0; k < dim_x; ++k) {
                    for (int l = 0; l < dim_x; ++l) {
                        sum += F[mat_offset + i * dim_x + k] * P[mat_offset + k * dim_x + l] * F[mat_offset + j * dim_x + l]; // F^T 的体现
                    }
                }
                new_P[i * dim_x + j] = alpha * sum + Q[mat_offset + i * dim_x + j];
            }
        }
        for (int i = 0; i < dim_x * dim_x; ++i) P[mat_offset + i] = new_P[i];
    }
}

void KalmanFilter::predict(
    const cusignal::core::DeviceArray<float>* u,
    const cusignal::core::DeviceArray<float>* B,
    const cusignal::core::DeviceArray<float>* F_override,
    const cusignal::core::DeviceArray<float>* Q_override)
{
    if (u != nullptr || B != nullptr) {
        throw std::runtime_error("KalmanFilter::predict Control matrices (u, B) not yet supported.");
    }
    
    const float* curr_F = (F_override != nullptr) ? F_override->data() : F.data();
    const float* curr_Q = (Q_override != nullptr) ? Q_override->data() : Q.data();

    int blockSize = 256;
    int gridSize = (points + blockSize - 1) / blockSize;

    kf_predict_kernel<<<gridSize, blockSize>>>(
        x.data(), P.data(), curr_F, curr_Q, _alpha_sq.data(), points, dim_x);
    cudaDeviceSynchronize();
}

// ==========================================
// 核心 Kernel: 批量 Update (后验估计)
// ==========================================
// (注：为了保持精简，这里展示核心骨架。完整的卡尔曼更新需要求解 S 的逆矩阵。
// 在实际中，由于 dim_z 通常是 1 或 2 (例如雷达测距测角)，我们可以直接手写 1x1 或 2x2 的解析求逆法则)

__global__ void kf_update_kernel(
    float* x, float* P, const float* z, const float* H, const float* R,
    int points, int dim_x, int dim_z) 
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < points) {
        if (dim_x > 16 || dim_z > 16) {
            return;
        }

        int x_offset = p * dim_x;
        int z_offset = p * dim_z;
        int px_offset = p * dim_x * dim_x;
        int h_offset = p * dim_z * dim_x;
        int r_offset = p * dim_z * dim_z;

        // 1. y = z - H * x (计算残差/创新)
        float y[16];
        for (int i = 0; i < dim_z; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < dim_x; ++j) {
                sum += H[h_offset + i * dim_x + j] * x[x_offset + j];
            }
            y[i] = z[z_offset + i] - sum;
        }

        float PHt[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += P[px_offset + i * dim_x + k] * H[h_offset + j * dim_x + k];
                }
                PHt[i * dim_z + j] = sum;
            }
        }

        float S[256];
        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += H[h_offset + i * dim_x + k] * PHt[k * dim_z + j];
                }
                S[i * dim_z + j] = sum + R[r_offset + i * dim_z + j];
            }
        }

        float S_inv[256];
        float aug[512];
        bool invertible = true;

        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                aug[i * (2 * dim_z) + j] = S[i * dim_z + j];
                aug[i * (2 * dim_z) + dim_z + j] = (i == j) ? 1.0f : 0.0f;
            }
        }

        for (int col = 0; col < dim_z; ++col) {
            int pivot_row = col;
            float pivot_abs = fabsf(aug[col * (2 * dim_z) + col]);
            for (int row = col + 1; row < dim_z; ++row) {
                float candidate = fabsf(aug[row * (2 * dim_z) + col]);
                if (candidate > pivot_abs) {
                    pivot_abs = candidate;
                    pivot_row = row;
                }
            }

            if (pivot_abs < 1e-8f) {
                invertible = false;
                break;
            }

            if (pivot_row != col) {
                for (int j = 0; j < 2 * dim_z; ++j) {
                    float tmp = aug[col * (2 * dim_z) + j];
                    aug[col * (2 * dim_z) + j] = aug[pivot_row * (2 * dim_z) + j];
                    aug[pivot_row * (2 * dim_z) + j] = tmp;
                }
            }

            float pivot = aug[col * (2 * dim_z) + col];
            for (int j = 0; j < 2 * dim_z; ++j) {
                aug[col * (2 * dim_z) + j] /= pivot;
            }

            for (int row = 0; row < dim_z; ++row) {
                if (row == col) {
                    continue;
                }
                float factor = aug[row * (2 * dim_z) + col];
                for (int j = 0; j < 2 * dim_z; ++j) {
                    aug[row * (2 * dim_z) + j] -= factor * aug[col * (2 * dim_z) + j];
                }
            }
        }

        if (!invertible) {
            return;
        }

        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                S_inv[i * dim_z + j] = aug[i * (2 * dim_z) + dim_z + j];
            }
        }

        float K[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    sum += PHt[i * dim_z + k] * S_inv[k * dim_z + j];
                }
                K[i * dim_z + j] = sum;
            }
        }

        for (int i = 0; i < dim_x; ++i) {
            float correction = 0.0f;
            for (int j = 0; j < dim_z; ++j) {
                correction += K[i * dim_z + j] * y[j];
            }
            x[x_offset + i] += correction;
        }

        float I_minus_KH[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = (i == j) ? 1.0f : 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    sum -= K[i * dim_z + k] * H[h_offset + k * dim_x + j];
                }
                I_minus_KH[i * dim_x + j] = sum;
            }
        }

        float new_P[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += I_minus_KH[i * dim_x + k] * P[px_offset + k * dim_x + j];
                }
                new_P[i * dim_x + j] = sum;
            }
        }

        for (int i = 0; i < dim_x * dim_x; ++i) {
            P[px_offset + i] = new_P[i];
        }
    }
}

void KalmanFilter::update(
    const cusignal::core::DeviceArray<float>& z_in,
    const cusignal::core::DeviceArray<float>* R_override,
    const cusignal::core::DeviceArray<float>* H_override)
{
    if (dim_x > 16 || dim_z > 16) {
        throw std::runtime_error("KalmanFilter::update currently supports dim_x <= 16 and dim_z <= 16.");
    }
    if (z_in.size() != static_cast<size_t>(points * dim_z)) {
        throw std::invalid_argument("KalmanFilter::update input z has incompatible shape.");
    }

    const float* curr_R = (R_override != nullptr) ? R_override->data() : R.data();
    const float* curr_H = (H_override != nullptr) ? H_override->data() : H.data();

    int blockSize = 256;
    int gridSize = (points + blockSize - 1) / blockSize;

    kf_update_kernel<<<gridSize, blockSize>>>(
        x.data(), P.data(), z_in.data(), curr_H, curr_R, points, dim_x, dim_z);
    cudaDeviceSynchronize();
}

} // namespace estimation
} // namespace gpu
} // namespace cusignal
