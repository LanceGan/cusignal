#include "cusignal/gpu/estimation.h"
#include <stdexcept>
#include <iostream>
#include <cmath>

namespace {

std::vector<size_t> state_shape(int points, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), 1};
}

std::vector<size_t> process_shape(int points, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)};
}

std::vector<size_t> control_shape(int points, int dim_x, int dim_u) {
    return (points == 1)
               ? std::vector<size_t>{static_cast<size_t>(dim_x), static_cast<size_t>(dim_u > 0 ? dim_u : 1)}
               : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_u > 0 ? dim_u : 1)};
}

std::vector<size_t> measurement_shape(int points, int dim_z, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_z), static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), static_cast<size_t>(dim_x)};
}

std::vector<size_t> covariance_z_shape(int points, int dim_z) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_z), static_cast<size_t>(dim_z)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), static_cast<size_t>(dim_z)};
}

std::vector<size_t> measurement_vector_shape(int points, int dim_z) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_z)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), 1};
}

size_t expected_process_size(int points, int dim_x) {
    return static_cast<size_t>(points * dim_x * dim_x);
}

size_t expected_control_matrix_size(int points, int dim_x, int dim_u) {
    return static_cast<size_t>(points * dim_x * dim_u);
}

size_t expected_measurement_matrix_size(int points, int dim_z, int dim_x) {
    return static_cast<size_t>(points * dim_z * dim_x);
}

size_t expected_measurement_cov_size(int points, int dim_z) {
    return static_cast<size_t>(points * dim_z * dim_z);
}

size_t expected_measurement_vector_size(int points, int dim_z) {
    return static_cast<size_t>(points * dim_z);
}

bool matches_compact_or_batched(size_t actual, size_t batched_size, bool allow_compact, size_t compact_size) {
    return actual == batched_size || (allow_compact && actual == compact_size);
}

size_t state_offset(int points, int point_index, int dim_x) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_x);
}

size_t process_offset(int points, int point_index, int dim_x) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_x * dim_x);
}

size_t control_offset(int points, int point_index, int dim_u) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_u);
}

size_t control_matrix_offset(int points, int point_index, int dim_x, int dim_u) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_x * dim_u);
}

size_t measurement_matrix_offset(int points, int point_index, int dim_z, int dim_x) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_z * dim_x);
}

size_t measurement_cov_offset(int points, int point_index, int dim_z) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_z * dim_z);
}

size_t measurement_vector_offset(int points, int point_index, int dim_z) {
    return (points == 1) ? 0U : static_cast<size_t>(point_index * dim_z);
}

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
      x(state_shape(points > 0 ? points : 1, dim_x > 0 ? dim_x : 1)),
      P(process_shape(points > 0 ? points : 1, dim_x > 0 ? dim_x : 1)),
      Q(process_shape(points > 0 ? points : 1, dim_x > 0 ? dim_x : 1)),
      F(process_shape(points > 0 ? points : 1, dim_x > 0 ? dim_x : 1)),
      B(control_shape(points > 0 ? points : 1, dim_x > 0 ? dim_x : 1, dim_u)),
      H(measurement_shape(points > 0 ? points : 1, dim_z > 0 ? dim_z : 1, dim_x > 0 ? dim_x : 1)),
      R(covariance_z_shape(points > 0 ? points : 1, dim_z > 0 ? dim_z : 1)),
      z(measurement_vector_shape(points > 0 ? points : 1, dim_z > 0 ? dim_z : 1)),
      _alpha_sq(std::vector<size_t>{(size_t)(points > 0 ? points : 1)}),
      _status_flag(std::vector<size_t>{1})
{
    if (dim_x < 1 || dim_z < 1 || dim_u < 0 || points < 1) {
        throw std::invalid_argument("Invalid dimensions for KalmanFilter");
    }

    // `points == 1` 时数组 shape 已经收紧为单目标紧凑形式，这里只按展平大小初始化。
    cudaMemset(x.data(), 0, points * dim_x * sizeof(float));
    cudaMemset(B.data(), 0, points * dim_x * (dim_u > 0 ? dim_u : 1) * sizeof(float));
    cudaMemset(H.data(), 0, points * dim_z * dim_x * sizeof(float));
    
    init_batched_identity(P.data(), points, dim_x);
    init_batched_identity(Q.data(), points, dim_x);
    init_batched_identity(F.data(), points, dim_x);
    init_batched_identity(R.data(), points, dim_z);
    
    init_batched_ones(_alpha_sq.data(), points);
    cudaMemset(_status_flag.data(), 0, sizeof(int));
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
    if (u == nullptr && B != nullptr) {
        throw std::invalid_argument("KalmanFilter::predict received B without control input u.");
    }
    if (has_control && dim_u <= 0) {
        throw std::invalid_argument("KalmanFilter::predict received control input but dim_u == 0.");
    }

    const auto& Fm = (F_override != nullptr) ? *F_override : F;
    const auto& Qm = (Q_override != nullptr) ? *Q_override : Q;
    const auto& Bm = (B != nullptr) ? *B : this->B;
    const float* curr_F = Fm.data();
    const float* curr_Q = Qm.data();
    const float* curr_B = Bm.data();
    const size_t expected_mat = expected_process_size(points, dim_x);
    if (!matches_compact_or_batched(Fm.size(), expected_mat, points == 1, static_cast<size_t>(dim_x * dim_x))) {
        throw std::invalid_argument("KalmanFilter::predict F has incompatible shape.");
    }
    if (!matches_compact_or_batched(Qm.size(), expected_mat, points == 1, static_cast<size_t>(dim_x * dim_x))) {
        throw std::invalid_argument("KalmanFilter::predict Q has incompatible shape.");
    }
    if (has_control) {
        if (!matches_compact_or_batched(u->size(), expected_measurement_vector_size(points, dim_u), points == 1, static_cast<size_t>(dim_u))) {
            throw std::invalid_argument("KalmanFilter::predict u has incompatible shape.");
        }
        if (!matches_compact_or_batched(Bm.size(),
                                        expected_control_matrix_size(points, dim_x, dim_u),
                                        points == 1,
                                        static_cast<size_t>(dim_x * dim_u))) {
            throw std::invalid_argument("KalmanFilter::predict B has incompatible shape.");
        }
    }

    if (dim_x > 16) {
        auto x_host = to_host_vector(x);
        auto P_host = to_host_vector(P);
        const auto alpha_host = to_host_vector(_alpha_sq);
        const auto F_host = to_host_vector(Fm);
        const auto Q_host = to_host_vector(Qm);
        std::vector<float> u_host;
        std::vector<float> B_host;
        if (has_control) {
            u_host = to_host_vector(*u);
            B_host = to_host_vector(Bm);
        }

        for (int p = 0; p < points; ++p) {
            const size_t x_off = state_offset(points, p, dim_x);
            const size_t proc_off = process_offset(points, p, dim_x);
            const size_t alpha_off = static_cast<size_t>(p);
            const size_t u_off = has_control ? control_offset(points, p, dim_u) : 0U;
            const size_t b_off = has_control ? control_matrix_offset(points, p, dim_x, dim_u) : 0U;
            std::vector<float> new_x(static_cast<size_t>(dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    new_x[static_cast<size_t>(i)] +=
                        F_host[proc_off + static_cast<size_t>(i * dim_x + j)] *
                        x_host[x_off + static_cast<size_t>(j)];
                }
                if (has_control) {
                    for (int j = 0; j < dim_u; ++j) {
                        new_x[static_cast<size_t>(i)] +=
                            B_host[b_off + static_cast<size_t>(i * dim_u + j)] *
                            u_host[u_off + static_cast<size_t>(j)];
                    }
                }
            }
            for (int i = 0; i < dim_x; ++i) {
                x_host[x_off + static_cast<size_t>(i)] = new_x[static_cast<size_t>(i)];
            }

            std::vector<float> FP(static_cast<size_t>(dim_x * dim_x), 0.0f);
            std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
            const float alpha = alpha_host[alpha_off];
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        FP[static_cast<size_t>(i * dim_x + j)] +=
                            F_host[proc_off + static_cast<size_t>(i * dim_x + k)] *
                            P_host[proc_off + static_cast<size_t>(k * dim_x + j)];
                    }
                }
            }
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        new_P[static_cast<size_t>(i * dim_x + j)] +=
                            FP[static_cast<size_t>(i * dim_x + k)] *
                            F_host[proc_off + static_cast<size_t>(j * dim_x + k)];
                    }
                    new_P[static_cast<size_t>(i * dim_x + j)] *= alpha;
                    new_P[static_cast<size_t>(i * dim_x + j)] +=
                        Q_host[proc_off + static_cast<size_t>(i * dim_x + j)];
                }
            }
            for (int i = 0; i < dim_x * dim_x; ++i) {
                P_host[proc_off + static_cast<size_t>(i)] = new_P[static_cast<size_t>(i)];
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
        has_control ? curr_B : nullptr,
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
    int points, int dim_x, int dim_z, int* error_flag) 
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < points) {
        if (dim_x > 16 || dim_z > 16) {
            atomicExch(error_flag, 2);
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
            atomicExch(error_flag, 1);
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
    const auto& Rm = (R_override != nullptr) ? *R_override : R;
    const auto& Hm = (H_override != nullptr) ? *H_override : H;
    if (!matches_compact_or_batched(z_in.size(), expected_measurement_vector_size(points, dim_z), points == 1, static_cast<size_t>(dim_z))) {
        throw std::invalid_argument("KalmanFilter::update input z has incompatible shape.");
    }

    if (!matches_compact_or_batched(Rm.size(), expected_measurement_cov_size(points, dim_z), points == 1, static_cast<size_t>(dim_z * dim_z))) {
        throw std::invalid_argument("KalmanFilter::update R has incompatible shape.");
    }
    if (!matches_compact_or_batched(Hm.size(), expected_measurement_matrix_size(points, dim_z, dim_x), points == 1, static_cast<size_t>(dim_z * dim_x))) {
        throw std::invalid_argument("KalmanFilter::update H has incompatible shape.");
    }

    if (dim_x > 16 || dim_z > 16) {
        auto x_host = to_host_vector(x);
        auto P_host = to_host_vector(P);
        const auto z_host = to_host_vector(z_in);
        const auto R_host = to_host_vector(Rm);
        const auto H_host = to_host_vector(Hm);
        z.to_device(z_host);

        for (int p = 0; p < points; ++p) {
            const size_t x_off = state_offset(points, p, dim_x);
            const size_t p_off = process_offset(points, p, dim_x);
            const size_t h_off = measurement_matrix_offset(points, p, dim_z, dim_x);
            const size_t r_off = measurement_cov_offset(points, p, dim_z);
            const size_t z_off = measurement_vector_offset(points, p, dim_z);
            std::vector<float> yv(static_cast<size_t>(dim_z), 0.0f);
            for (int i = 0; i < dim_z; ++i) {
                float hx = 0.0f;
                for (int j = 0; j < dim_x; ++j) {
                    hx += H_host[h_off + static_cast<size_t>(i * dim_x + j)] *
                          x_host[x_off + static_cast<size_t>(j)];
                }
                yv[static_cast<size_t>(i)] = z_host[z_off + static_cast<size_t>(i)] - hx;
            }

            std::vector<float> PHt(static_cast<size_t>(dim_x * dim_z), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        PHt[static_cast<size_t>(i * dim_z + j)] +=
                            P_host[p_off + static_cast<size_t>(i * dim_x + k)] *
                            H_host[h_off + static_cast<size_t>(j * dim_x + k)];
                    }
                }
            }

            std::vector<float> S(static_cast<size_t>(dim_z * dim_z), 0.0f);
            for (int i = 0; i < dim_z; ++i) {
                for (int j = 0; j < dim_z; ++j) {
                    for (int k = 0; k < dim_x; ++k) {
                        S[static_cast<size_t>(i * dim_z + j)] +=
                            H_host[h_off + static_cast<size_t>(i * dim_x + k)] *
                            PHt[static_cast<size_t>(k * dim_z + j)];
                    }
                    S[static_cast<size_t>(i * dim_z + j)] +=
                        R_host[r_off + static_cast<size_t>(i * dim_z + j)];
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
                x_host[x_off + static_cast<size_t>(i)] += correction;
            }

            std::vector<float> I_KH(static_cast<size_t>(dim_x * dim_x), 0.0f);
            for (int i = 0; i < dim_x; ++i) {
                for (int j = 0; j < dim_x; ++j) {
                    float val = (i == j) ? 1.0f : 0.0f;
                    for (int k = 0; k < dim_z; ++k) {
                        val -= K[static_cast<size_t>(i * dim_z + k)] *
                               H_host[h_off + static_cast<size_t>(k * dim_x + j)];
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
                            P_host[p_off + static_cast<size_t>(k * dim_x + j)];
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
                            R_host[r_off + static_cast<size_t>(k * dim_z + j)];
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
                P_host[p_off + static_cast<size_t>(i)] = new_P[static_cast<size_t>(i)];
            }
        }

        x.to_device(x_host);
        P.to_device(P_host);
        return;
    }

    cudaMemcpy(z.data(), z_in.data(), z_in.size() * sizeof(float), cudaMemcpyDeviceToDevice);

    const float* curr_R = Rm.data();
    const float* curr_H = Hm.data();

    int blockSize = 256;
    int gridSize = (points + blockSize - 1) / blockSize;
    int h_error_flag = 0;
    cudaMemset(_status_flag.data(), 0, sizeof(int));

    kf_update_kernel<<<gridSize, blockSize>>>(
        x.data(), P.data(), z_in.data(), curr_H, curr_R, points, dim_x, dim_z, _status_flag.data());
    cudaDeviceSynchronize();
    cudaMemcpy(&h_error_flag, _status_flag.data(), sizeof(int), cudaMemcpyDeviceToHost);
    if (h_error_flag == 1) {
        throw std::runtime_error("Kalman update singular S");
    }
    if (h_error_flag == 2) {
        throw std::runtime_error("Kalman update kernel received unsupported dimensions");
    }
}

} // namespace estimation
} // namespace gpu
} // namespace cusignal
