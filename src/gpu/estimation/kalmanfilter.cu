#include "cusignal/gpu/estimation.h"
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace {

bool invert_matrix(std::vector<float>& matrix, int dim) {
    std::vector<float> aug(static_cast<size_t>(dim * 2 * dim), 0.0f);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            aug[static_cast<size_t>(i * 2 * dim + j)] = matrix[static_cast<size_t>(i * dim + j)];
            aug[static_cast<size_t>(i * 2 * dim + dim + j)] = (i == j) ? 1.0f : 0.0f;
        }
    }

    for (int col = 0; col < dim; ++col) {
        int pivot_row = col;
        float pivot_abs = std::fabs(aug[static_cast<size_t>(col * 2 * dim + col)]);
        for (int row = col + 1; row < dim; ++row) {
            const float cand = std::fabs(aug[static_cast<size_t>(row * 2 * dim + col)]);
            if (cand > pivot_abs) {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if (pivot_abs < 1e-8f) {
            return false;
        }
        if (pivot_row != col) {
            for (int j = 0; j < 2 * dim; ++j) {
                std::swap(aug[static_cast<size_t>(col * 2 * dim + j)],
                          aug[static_cast<size_t>(pivot_row * 2 * dim + j)]);
            }
        }
        const float pivot = aug[static_cast<size_t>(col * 2 * dim + col)];
        for (int j = 0; j < 2 * dim; ++j) {
            aug[static_cast<size_t>(col * 2 * dim + j)] /= pivot;
        }
        for (int row = 0; row < dim; ++row) {
            if (row == col) {
                continue;
            }
            const float factor = aug[static_cast<size_t>(row * 2 * dim + col)];
            for (int j = 0; j < 2 * dim; ++j) {
                aug[static_cast<size_t>(row * 2 * dim + j)] -=
                    factor * aug[static_cast<size_t>(col * 2 * dim + j)];
            }
        }
    }

    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            matrix[static_cast<size_t>(i * dim + j)] = aug[static_cast<size_t>(i * 2 * dim + dim + j)];
        }
    }
    return true;
}

template <typename T>
std::vector<T> to_host_vector(const cusignal::core::DeviceArray<T>& arr) {
    std::vector<T> host(arr.size());
    if (!host.empty()) {
        arr.to_host(host);
    }
    return host;
}

}  // namespace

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
      x(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_x > 0 ? dim_x : 1), 1}),
      P(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_x > 0 ? dim_x : 1), (size_t)(dim_x > 0 ? dim_x : 1)}),
      Q(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_x > 0 ? dim_x : 1), (size_t)(dim_x > 0 ? dim_x : 1)}),
      F(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_x > 0 ? dim_x : 1), (size_t)(dim_x > 0 ? dim_x : 1)}),
      H(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_z > 0 ? dim_z : 1), (size_t)(dim_x > 0 ? dim_x : 1)}),
      R(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_z > 0 ? dim_z : 1), (size_t)(dim_z > 0 ? dim_z : 1)}),
      z(std::vector<size_t>{(size_t)(points > 0 ? points : 1), (size_t)(dim_z > 0 ? dim_z : 1), 1}),
      _alpha_sq(std::vector<size_t>{(size_t)(points > 0 ? points : 1), 1, 1})
{
    if (dim_x < 1 || dim_z < 1 || dim_u < 0 || points < 1) {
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
    float* x,
    float* P,
    const float* F,
    const float* Q,
    const float* alpha_sq,
    const float* u,
    const float* B,
    int points,
    int dim_x,
    int dim_u)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < points) {
        int x_offset = p * dim_x;
        int mat_offset = p * dim_x * dim_x;
        int control_offset = p * dim_u;
        int control_mat_offset = p * dim_x * dim_u;
        
        // 1. 状态预测: x = F * x + B * u
        float new_x[16]; // 假设 dim_x 最大不超过 16
        for (int i = 0; i < dim_x; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < dim_x; ++j) {
                sum += F[mat_offset + i * dim_x + j] * x[x_offset + j];
            }
            if (u != nullptr && B != nullptr) {
                for (int j = 0; j < dim_u; ++j) {
                    sum += B[control_mat_offset + i * dim_u + j] * u[control_offset + j];
                }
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
    const bool has_control = (u != nullptr || B != nullptr);
    if ((u == nullptr) != (B == nullptr)) {
        throw std::invalid_argument("KalmanFilter::predict requires both u and B when using control input.");
    }
    if (has_control && dim_u <= 0) {
        throw std::invalid_argument("KalmanFilter::predict received control input but dim_u == 0.");
    }

    const float* curr_F = (F_override != nullptr) ? F_override->data() : F.data();
    const float* curr_Q = (Q_override != nullptr) ? Q_override->data() : Q.data();
    const size_t expected_mat = static_cast<size_t>(points * dim_x * dim_x);
    if (F_override != nullptr && F_override->size() != expected_mat) {
        throw std::invalid_argument("KalmanFilter::predict F has incompatible shape.");
    }
    if (Q_override != nullptr && Q_override->size() != expected_mat) {
        throw std::invalid_argument("KalmanFilter::predict Q has incompatible shape.");
    }
    if (has_control) {
        if (u->size() != static_cast<size_t>(points * dim_u)) {
            throw std::invalid_argument("KalmanFilter::predict u has incompatible shape.");
        }
        if (B->size() != static_cast<size_t>(points * dim_x * dim_u)) {
            throw std::invalid_argument("KalmanFilter::predict B has incompatible shape.");
        }
    }

    if (dim_x > 16) {
        auto x_host = to_host_vector(x);
        auto P_host = to_host_vector(P);
        const auto alpha_host = to_host_vector(_alpha_sq);
        const auto F_host = (F_override != nullptr) ? to_host_vector(*F_override) : to_host_vector(F);
        const auto Q_host = (Q_override != nullptr) ? to_host_vector(*Q_override) : to_host_vector(Q);
        std::vector<float> u_host;
        std::vector<float> B_host;
        if (has_control) {
            u_host = to_host_vector(*u);
            B_host = to_host_vector(*B);
        }

        for (int p = 0; p < points; ++p) {
            std::vector<float> new_x(static_cast<size_t>(dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    new_x[static_cast<size_t>(i)] +=
                        F_host[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + j)] *
                        x_host[static_cast<size_t>(p * dim_x + j)];
                }
                if (has_control) {
                    for (int j = 0; j < dim_u; ++j) {
                        new_x[static_cast<size_t>(i)] +=
                            B_host[static_cast<size_t>(p * dim_x * dim_u + i * dim_u + j)] *
                            u_host[static_cast<size_t>(p * dim_u + j)];
                    }
                }
            }
            for (int i = 0; i < dim_x; ++i) {
                x_host[static_cast<size_t>(p * dim_x + i)] = new_x[static_cast<size_t>(i)];
            }

            std::vector<float> FP(static_cast<size_t>(dim_x * dim_x), 0.0f);
            std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
            const float alpha = alpha_host[static_cast<size_t>(p)];
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        FP[static_cast<size_t>(i * dim_x + j)] +=
                            F_host[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + k)] *
                            P_host[static_cast<size_t>(p * dim_x * dim_x + k * dim_x + j)];
                    }
                }
            }
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        new_P[static_cast<size_t>(i * dim_x + j)] +=
                            FP[static_cast<size_t>(i * dim_x + k)] *
                            F_host[static_cast<size_t>(p * dim_x * dim_x + j * dim_x + k)];
                    }
                    new_P[static_cast<size_t>(i * dim_x + j)] *= alpha;
                    new_P[static_cast<size_t>(i * dim_x + j)] +=
                        Q_host[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + j)];
                }
            }
            for (int i = 0; i < dim_x * dim_x; ++i) {
                P_host[static_cast<size_t>(p * dim_x * dim_x + i)] = new_P[static_cast<size_t>(i)];
            }
        }

        x.to_device(x_host);
        P.to_device(P_host);
        return;
    }

    int blockSize = 256;
    int gridSize = (points + blockSize - 1) / blockSize;

    kf_predict_kernel<<<gridSize, blockSize>>>(
        x.data(),
        P.data(),
        curr_F,
        curr_Q,
        _alpha_sq.data(),
        has_control ? u->data() : nullptr,
        has_control ? B->data() : nullptr,
        points,
        dim_x,
        dim_u);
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

        float temp_P[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += I_minus_KH[i * dim_x + k] * P[px_offset + k * dim_x + j];
                }
                temp_P[i * dim_x + j] = sum;
            }
        }

        float new_P[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += temp_P[i * dim_x + k] * I_minus_KH[j * dim_x + k];
                }
                new_P[i * dim_x + j] = sum;
            }
        }

        float KR[256];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    sum += K[i * dim_z + k] * R[r_offset + k * dim_z + j];
                }
                KR[i * dim_z + j] = sum;
            }
        }

        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    sum += KR[i * dim_z + k] * K[j * dim_z + k];
                }
                new_P[i * dim_x + j] += sum;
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
    if (z_in.size() != static_cast<size_t>(points * dim_z)) {
        throw std::invalid_argument("KalmanFilter::update input z has incompatible shape.");
    }

    if (R_override != nullptr && R_override->size() != static_cast<size_t>(points * dim_z * dim_z)) {
        throw std::invalid_argument("KalmanFilter::update R has incompatible shape.");
    }
    if (H_override != nullptr && H_override->size() != static_cast<size_t>(points * dim_z * dim_x)) {
        throw std::invalid_argument("KalmanFilter::update H has incompatible shape.");
    }

    if (dim_x > 16 || dim_z > 16) {
        auto x_host = to_host_vector(x);
        auto P_host = to_host_vector(P);
        const auto z_host = to_host_vector(z_in);
        const auto R_host = (R_override != nullptr) ? to_host_vector(*R_override) : to_host_vector(R);
        const auto H_host = (H_override != nullptr) ? to_host_vector(*H_override) : to_host_vector(H);
        z.to_device(z_host);

        for (int p = 0; p < points; ++p) {
            std::vector<float> yv(static_cast<size_t>(dim_z), 0.0f);
            for (int i = 0; i < dim_z; ++i) {
                float hx = 0.0f;
                for (int j = 0; j < dim_x; ++j) {
                    hx += H_host[static_cast<size_t>(p * dim_z * dim_x + i * dim_x + j)] *
                          x_host[static_cast<size_t>(p * dim_x + j)];
                }
                yv[static_cast<size_t>(i)] = z_host[static_cast<size_t>(p * dim_z + i)] - hx;
            }

            std::vector<float> PHt(static_cast<size_t>(dim_x * dim_z), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        PHt[static_cast<size_t>(i * dim_z + j)] +=
                            P_host[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + k)] *
                            H_host[static_cast<size_t>(p * dim_z * dim_x + j * dim_x + k)];
                    }
                }
            }

            std::vector<float> S(static_cast<size_t>(dim_z * dim_z), 0.0f);
            for (int i = 0; i < dim_z; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        S[static_cast<size_t>(i * dim_z + j)] +=
                            H_host[static_cast<size_t>(p * dim_z * dim_x + i * dim_x + k)] *
                            PHt[static_cast<size_t>(k * dim_z + j)];
                    }
                    S[static_cast<size_t>(i * dim_z + j)] +=
                        R_host[static_cast<size_t>(p * dim_z * dim_z + i * dim_z + j)];
                }
            }

            std::vector<float> S_inv = S;
            if (!invert_matrix(S_inv, dim_z)) {
                throw std::runtime_error("Kalman update singular S");
            }

            std::vector<float> K(static_cast<size_t>(dim_x * dim_z), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_z; ++k) {
                        K[static_cast<size_t>(i * dim_z + j)] +=
                            PHt[static_cast<size_t>(i * dim_z + k)] *
                            S_inv[static_cast<size_t>(k * dim_z + j)];
                    }
                }
            }

            for (int i = 0; i < dim_x; ++i) {
                float correction = 0.0f;
                for (int j = 0; j < dim_z; ++j) {
                    correction += K[static_cast<size_t>(i * dim_z + j)] * yv[static_cast<size_t>(j)];
                }
                x_host[static_cast<size_t>(p * dim_x + i)] += correction;
            }

            std::vector<float> I_KH(static_cast<size_t>(dim_x * dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    float val = (i == j) ? 1.0f : 0.0f;
                    for (int k = 0; k < dim_z; ++k) {
                        val -= K[static_cast<size_t>(i * dim_z + k)] *
                               H_host[static_cast<size_t>(p * dim_z * dim_x + k * dim_x + j)];
                    }
                    I_KH[static_cast<size_t>(i * dim_x + j)] = val;
                }
            }

            std::vector<float> temp(static_cast<size_t>(dim_x * dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        temp[static_cast<size_t>(i * dim_x + j)] +=
                            I_KH[static_cast<size_t>(i * dim_x + k)] *
                            P_host[static_cast<size_t>(p * dim_x * dim_x + k * dim_x + j)];
                    }
                }
            }

            std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        new_P[static_cast<size_t>(i * dim_x + j)] +=
                            temp[static_cast<size_t>(i * dim_x + k)] *
                            I_KH[static_cast<size_t>(j * dim_x + k)];
                    }
                }
            }

            std::vector<float> KR(static_cast<size_t>(dim_x * dim_z), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_z; ++k) {
                        KR[static_cast<size_t>(i * dim_z + j)] +=
                            K[static_cast<size_t>(i * dim_z + k)] *
                            R_host[static_cast<size_t>(p * dim_z * dim_z + k * dim_z + j)];
                    }
                }
            }
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_z; ++k) {
                        new_P[static_cast<size_t>(i * dim_x + j)] +=
                            KR[static_cast<size_t>(i * dim_z + k)] *
                            K[static_cast<size_t>(j * dim_z + k)];
                    }
                }
            }

            for (int i = 0; i < dim_x * dim_x; ++i) {
                P_host[static_cast<size_t>(p * dim_x * dim_x + i)] = new_P[static_cast<size_t>(i)];
            }
        }

        x.to_device(x_host);
        P.to_device(P_host);
        return;
    }

    cudaMemcpy(z.data(), z_in.data(), z_in.size() * sizeof(float), cudaMemcpyDeviceToDevice);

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
