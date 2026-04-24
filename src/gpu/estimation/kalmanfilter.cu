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
    int dim_u,
    float* workspace,
    int workspace_stride)
{
    int p = blockIdx.x;
    if (p < points && threadIdx.x == 0) {
        const int x_offset = p * dim_x;
        const int mat_offset = p * dim_x * dim_x;
        const int control_offset = p * dim_u;
        const int control_mat_offset = p * dim_x * dim_u;
        float* local = workspace + static_cast<size_t>(p) * static_cast<size_t>(workspace_stride);
        float* new_x = local;
        float* new_P = new_x + dim_x;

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
        for (int i = 0; i < dim_x; ++i) {
            x[x_offset + i] = new_x[i];
        }

        const float alpha = alpha_sq[p];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    for (int l = 0; l < dim_x; ++l) {
                        sum += F[mat_offset + i * dim_x + k] *
                               P[mat_offset + k * dim_x + l] *
                               F[mat_offset + j * dim_x + l];
                    }
                }
                new_P[i * dim_x + j] = alpha * sum + Q[mat_offset + i * dim_x + j];
            }
        }
        for (int i = 0; i < dim_x * dim_x; ++i) {
            P[mat_offset + i] = new_P[i];
        }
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

    const int predict_workspace_stride = dim_x + dim_x * dim_x;
    cusignal::core::DeviceArray<float> predict_workspace(
        std::vector<size_t>{static_cast<size_t>(points * predict_workspace_stride)});

    kf_predict_kernel<<<points, 1>>>(
        x.data(),
        P.data(),
        curr_F,
        curr_Q,
        _alpha_sq.data(),
        has_control ? u->data() : nullptr,
        has_control ? curr_B : nullptr,
        points,
        dim_x,
        dim_u,
        predict_workspace.data(),
        predict_workspace_stride);
    cudaDeviceSynchronize();
}

// ==========================================
// 核心 Kernel: 批量 Update (后验估计)
// ==========================================
// (注：为了保持精简，这里展示核心骨架。完整的卡尔曼更新需要求解 S 的逆矩阵。
// 在实际中，由于 dim_z 通常是 1 或 2 (例如雷达测距测角)，我们可以直接手写 1x1 或 2x2 的解析求逆法则)

__global__ void kf_update_kernel(
    float* x, float* P, const float* z, const float* H, const float* R,
    int points, int dim_x, int dim_z, int* error_flag, float* workspace, int workspace_stride) 
{
    int p = blockIdx.x;
    if (p < points && threadIdx.x == 0) {
        const int x_offset = p * dim_x;
        const int z_offset = p * dim_z;
        const int px_offset = p * dim_x * dim_x;
        const int h_offset = p * dim_z * dim_x;
        const int r_offset = p * dim_z * dim_z;
        float* local = workspace + static_cast<size_t>(p) * static_cast<size_t>(workspace_stride);
        float* y = local;
        float* PHt = y + dim_z;
        float* S = PHt + dim_x * dim_z;
        float* S_inv = S + dim_z * dim_z;
        float* aug = S_inv + dim_z * dim_z;
        float* K = aug + 2 * dim_z * dim_z;
        float* I_minus_KH = K + dim_x * dim_z;
        float* temp_P = I_minus_KH + dim_x * dim_x;
        float* new_P = temp_P + dim_x * dim_x;
        float* KR = new_P + dim_x * dim_x;

        for (int i = 0; i < dim_z; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < dim_x; ++j) {
                sum += H[h_offset + i * dim_x + j] * x[x_offset + j];
            }
            y[i] = z[z_offset + i] - sum;
        }

        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += P[px_offset + i * dim_x + k] * H[h_offset + j * dim_x + k];
                }
                PHt[i * dim_z + j] = sum;
            }
        }

        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += H[h_offset + i * dim_x + k] * PHt[k * dim_z + j];
                }
                S[i * dim_z + j] = sum + R[r_offset + i * dim_z + j];
            }
        }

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
                    const float tmp = aug[col * (2 * dim_z) + j];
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

        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = (i == j) ? 1.0f : 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    sum -= K[i * dim_z + k] * H[h_offset + k * dim_x + j];
                }
                I_minus_KH[i * dim_x + j] = sum;
            }
        }

        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += I_minus_KH[i * dim_x + k] * P[px_offset + k * dim_x + j];
                }
                temp_P[i * dim_x + j] = sum;
            }
        }

        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < dim_x; ++k) {
                    sum += temp_P[i * dim_x + k] * I_minus_KH[j * dim_x + k];
                }
                new_P[i * dim_x + j] = sum;
            }
        }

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

    cudaMemcpy(z.data(), z_in.data(), z_in.size() * sizeof(float), cudaMemcpyDeviceToDevice);

    const float* curr_R = Rm.data();
    const float* curr_H = Hm.data();

    int h_error_flag = 0;
    cudaMemset(_status_flag.data(), 0, sizeof(int));
    const int update_workspace_stride =
        dim_z + 3 * dim_x * dim_z + 4 * dim_z * dim_z + 3 * dim_x * dim_x;
    cusignal::core::DeviceArray<float> update_workspace(
        std::vector<size_t>{static_cast<size_t>(points * update_workspace_stride)});

    kf_update_kernel<<<points, 1>>>(
        x.data(), P.data(), z_in.data(), curr_H, curr_R, points, dim_x, dim_z,
        _status_flag.data(), update_workspace.data(), update_workspace_stride);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_error_flag, _status_flag.data(), sizeof(int), cudaMemcpyDeviceToHost);
    if (h_error_flag == 1) {
        throw std::runtime_error("Kalman update singular S");
    }
}

} // namespace estimation
} // namespace gpu
} // namespace cusignal
