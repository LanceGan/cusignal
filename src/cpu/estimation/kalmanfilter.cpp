#include "cusignal/cpu/estimation_cpu.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

std::vector<size_t> state_shape(int points, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), 1};
}

std::vector<size_t> process_shape(int points, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)};
}

std::vector<size_t> measurement_shape(int points, int dim_z, int dim_x) {
    return (points == 1) ? std::vector<size_t>{static_cast<size_t>(dim_z), static_cast<size_t>(dim_x)}
                         : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), static_cast<size_t>(dim_x)};
}

std::vector<size_t> control_shape(int points, int dim_x, int dim_u) {
    return (points == 1)
               ? std::vector<size_t>{static_cast<size_t>(dim_x), static_cast<size_t>(dim_u > 0 ? dim_u : 1)}
               : std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_u > 0 ? dim_u : 1)};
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

size_t expected_measurement_matrix_size(int points, int dim_z, int dim_x) {
    return static_cast<size_t>(points * dim_z * dim_x);
}

size_t expected_control_matrix_size(int points, int dim_x, int dim_u) {
    return static_cast<size_t>(points * dim_x * dim_u);
}

size_t expected_measurement_cov_size(int points, int dim_z) {
    return static_cast<size_t>(points * dim_z * dim_z);
}

size_t expected_measurement_vector_size(int points, int dim_z) {
    return static_cast<size_t>(points * dim_z);
}

bool matches_compact_or_batched(size_t actual, size_t compact_or_batched, bool allow_compact, size_t compact_size) {
    return actual == compact_or_batched || (allow_compact && actual == compact_size);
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
namespace cpu {
namespace estimation {

KalmanFilter::KalmanFilter(int dim_x_in, int dim_z_in, int dim_u_in, int points_in)
    : dim_x(dim_x_in),
      dim_z(dim_z_in),
      dim_u(dim_u_in),
      points(points_in),
      x(state_shape(points_in > 0 ? points_in : 1, dim_x_in > 0 ? dim_x_in : 1)),
      P(process_shape(points_in > 0 ? points_in : 1, dim_x_in > 0 ? dim_x_in : 1)),
      Q(process_shape(points_in > 0 ? points_in : 1, dim_x_in > 0 ? dim_x_in : 1)),
      F(process_shape(points_in > 0 ? points_in : 1, dim_x_in > 0 ? dim_x_in : 1)),
      B(control_shape(points_in > 0 ? points_in : 1, dim_x_in > 0 ? dim_x_in : 1, dim_u_in)),
      H(measurement_shape(points_in > 0 ? points_in : 1, dim_z_in > 0 ? dim_z_in : 1, dim_x_in > 0 ? dim_x_in : 1)),
      R(covariance_z_shape(points_in > 0 ? points_in : 1, dim_z_in > 0 ? dim_z_in : 1)),
      z(measurement_vector_shape(points_in > 0 ? points_in : 1, dim_z_in > 0 ? dim_z_in : 1)),
      _alpha_sq(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1)}) {
    if (dim_x < 1 || dim_z < 1 || dim_u < 0 || points < 1) {
        throw std::invalid_argument("Invalid dimensions for KalmanFilter");
    }
    for (int p = 0; p < points; ++p) {
        _alpha_sq[static_cast<size_t>(p)] = 1.0f;
        for (int i = 0; i < dim_x; ++i) {
            P[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + i)] = 1.0f;
            Q[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + i)] = 1.0f;
            F[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + i)] = 1.0f;
        }
        for (int i = 0; i < dim_z; ++i) {
            R[static_cast<size_t>(p * dim_z * dim_z + i * dim_z + i)] = 1.0f;
        }
    }
}

void KalmanFilter::predict(
    const cusignal::core::HostArray<float>* u,
    const cusignal::core::HostArray<float>* B,
    const cusignal::core::HostArray<float>* F_override,
    const cusignal::core::HostArray<float>* Q_override) {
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
    if (!matches_compact_or_batched(Fm.size(), expected_process_size(points, dim_x), points == 1, static_cast<size_t>(dim_x * dim_x))) {
        throw std::invalid_argument("KalmanFilter::predict F has incompatible shape.");
    }
    if (!matches_compact_or_batched(Qm.size(), expected_process_size(points, dim_x), points == 1, static_cast<size_t>(dim_x * dim_x))) {
        throw std::invalid_argument("KalmanFilter::predict Q has incompatible shape.");
    }
    if (has_control) {
        if (!matches_compact_or_batched(u->size(), expected_measurement_vector_size(points, dim_u), points == 1, static_cast<size_t>(dim_u))) {
            throw std::invalid_argument("KalmanFilter::predict u has incompatible shape.");
        }
        if (!matches_compact_or_batched(Bm.size(), expected_control_matrix_size(points, dim_x, dim_u), points == 1, static_cast<size_t>(dim_x * dim_u))) {
            throw std::invalid_argument("KalmanFilter::predict B has incompatible shape.");
        }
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
                    Fm[proc_off + static_cast<size_t>(i * dim_x + j)] *
                    x[x_off + static_cast<size_t>(j)];
            }
            if (has_control) {
                for (int j = 0; j < dim_u; ++j) {
                    new_x[static_cast<size_t>(i)] +=
                        Bm[b_off + static_cast<size_t>(i * dim_u + j)] *
                        (*u)[u_off + static_cast<size_t>(j)];
                }
            }
        }
        for (int i = 0; i < dim_x; ++i) {
            x[x_off + static_cast<size_t>(i)] = new_x[static_cast<size_t>(i)];
        }

        std::vector<float> FP(static_cast<size_t>(dim_x * dim_x), 0.0f);
        std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
        const float alpha = _alpha_sq[alpha_off];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    FP[static_cast<size_t>(i * dim_x + j)] +=
                        Fm[proc_off + static_cast<size_t>(i * dim_x + k)] *
                        P[proc_off + static_cast<size_t>(k * dim_x + j)];
                }
            }
        }
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    new_P[static_cast<size_t>(i * dim_x + j)] +=
                        FP[static_cast<size_t>(i * dim_x + k)] *
                        Fm[proc_off + static_cast<size_t>(j * dim_x + k)];
                }
                new_P[static_cast<size_t>(i * dim_x + j)] *= alpha;
                new_P[static_cast<size_t>(i * dim_x + j)] +=
                    Qm[proc_off + static_cast<size_t>(i * dim_x + j)];
            }
        }
        for (int i = 0; i < dim_x * dim_x; ++i) {
            P[proc_off + static_cast<size_t>(i)] = new_P[static_cast<size_t>(i)];
        }
    }
}

void KalmanFilter::update(
    const cusignal::core::HostArray<float>& z_in,
    const cusignal::core::HostArray<float>* R_override,
    const cusignal::core::HostArray<float>* H_override) {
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
    std::vector<float> z_host;
    z_in.to_host(z_host);
    z.from_host(z_host);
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
                hx += Hm[h_off + static_cast<size_t>(i * dim_x + j)] *
                      x[x_off + static_cast<size_t>(j)];
            }
            yv[static_cast<size_t>(i)] = z_in[z_off + static_cast<size_t>(i)] - hx;
        }

        std::vector<float> PHt(static_cast<size_t>(dim_x * dim_z), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    PHt[static_cast<size_t>(i * dim_z + j)] +=
                        P[p_off + static_cast<size_t>(i * dim_x + k)] *
                        Hm[h_off + static_cast<size_t>(j * dim_x + k)];
                }
            }
        }

        std::vector<float> S(static_cast<size_t>(dim_z * dim_z), 0.0f);
        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    S[static_cast<size_t>(i * dim_z + j)] +=
                        Hm[h_off + static_cast<size_t>(i * dim_x + k)] *
                        PHt[static_cast<size_t>(k * dim_z + j)];
                }
                S[static_cast<size_t>(i * dim_z + j)] +=
                    Rm[r_off + static_cast<size_t>(i * dim_z + j)];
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
                        PHt[static_cast<size_t>(i * dim_z + k)] * S_inv[static_cast<size_t>(k * dim_z + j)];
                }
            }
        }

        for (int i = 0; i < dim_x; ++i) {
            float correction = 0.0f;
            for (int j = 0; j < dim_z; ++j) {
                correction += K[static_cast<size_t>(i * dim_z + j)] * yv[static_cast<size_t>(j)];
            }
            x[x_off + static_cast<size_t>(i)] += correction;
        }

        std::vector<float> I_KH(static_cast<size_t>(dim_x * dim_x), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float val = (i == j) ? 1.0f : 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    val -= K[static_cast<size_t>(i * dim_z + k)] *
                           Hm[h_off + static_cast<size_t>(k * dim_x + j)];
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
                        P[p_off + static_cast<size_t>(k * dim_x + j)];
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
                        Rm[r_off + static_cast<size_t>(k * dim_z + j)];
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
            P[p_off + static_cast<size_t>(i)] = new_P[static_cast<size_t>(i)];
        }
    }
}

}  // namespace estimation
}  // namespace cpu
}  // namespace cusignal
