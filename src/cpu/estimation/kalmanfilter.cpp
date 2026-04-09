#include "cusignal/cpu/estimation_cpu.h"

#include <cmath>
#include <stdexcept>
#include <vector>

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

}  // namespace

namespace cusignal {
namespace cpu {
namespace estimation {

KalmanFilter::KalmanFilter(int dim_x_in, int dim_z_in, int dim_u_in, int points_in)
    : dim_x(dim_x_in),
      dim_z(dim_z_in),
      dim_u(dim_u_in),
      points(points_in),
      x(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1), 1}),
      P(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1)}),
      Q(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1)}),
      F(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1)}),
      H(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_z_in > 0 ? dim_z_in : 1),
                            static_cast<size_t>(dim_x_in > 0 ? dim_x_in : 1)}),
      R(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_z_in > 0 ? dim_z_in : 1),
                            static_cast<size_t>(dim_z_in > 0 ? dim_z_in : 1)}),
      z(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1),
                            static_cast<size_t>(dim_z_in > 0 ? dim_z_in : 1), 1}),
      _alpha_sq(std::vector<size_t>{static_cast<size_t>(points_in > 0 ? points_in : 1), 1, 1}) {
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
    if ((u == nullptr) != (B == nullptr)) {
        throw std::invalid_argument("KalmanFilter::predict requires both u and B when using control input.");
    }
    if (has_control && dim_u <= 0) {
        throw std::invalid_argument("KalmanFilter::predict received control input but dim_u == 0.");
    }
    const auto& Fm = (F_override != nullptr) ? *F_override : F;
    const auto& Qm = (Q_override != nullptr) ? *Q_override : Q;
    if (Fm.size() != static_cast<size_t>(points * dim_x * dim_x)) {
        throw std::invalid_argument("KalmanFilter::predict F has incompatible shape.");
    }
    if (Qm.size() != static_cast<size_t>(points * dim_x * dim_x)) {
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
    for (int p = 0; p < points; ++p) {
        std::vector<float> new_x(static_cast<size_t>(dim_x), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                new_x[static_cast<size_t>(i)] +=
                    Fm[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + j)] *
                    x[static_cast<size_t>(p * dim_x + j)];
            }
            if (has_control) {
                for (int j = 0; j < dim_u; ++j) {
                    new_x[static_cast<size_t>(i)] +=
                        (*B)[static_cast<size_t>(p * dim_x * dim_u + i * dim_u + j)] *
                        (*u)[static_cast<size_t>(p * dim_u + j)];
                }
            }
        }
        for (int i = 0; i < dim_x; ++i) {
            x[static_cast<size_t>(p * dim_x + i)] = new_x[static_cast<size_t>(i)];
        }

        std::vector<float> FP(static_cast<size_t>(dim_x * dim_x), 0.0f);
        std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
        const float alpha = _alpha_sq[static_cast<size_t>(p)];
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    FP[static_cast<size_t>(i * dim_x + j)] +=
                        Fm[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + k)] *
                        P[static_cast<size_t>(p * dim_x * dim_x + k * dim_x + j)];
                }
            }
        }
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    new_P[static_cast<size_t>(i * dim_x + j)] +=
                        FP[static_cast<size_t>(i * dim_x + k)] *
                        Fm[static_cast<size_t>(p * dim_x * dim_x + j * dim_x + k)];
                }
                new_P[static_cast<size_t>(i * dim_x + j)] *= alpha;
                new_P[static_cast<size_t>(i * dim_x + j)] +=
                    Qm[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + j)];
            }
        }
        for (int i = 0; i < dim_x * dim_x; ++i) {
            P[static_cast<size_t>(p * dim_x * dim_x + i)] = new_P[static_cast<size_t>(i)];
        }
    }
}

void KalmanFilter::update(
    const cusignal::core::HostArray<float>& z_in,
    const cusignal::core::HostArray<float>* R_override,
    const cusignal::core::HostArray<float>* H_override) {
    if (z_in.size() != static_cast<size_t>(points * dim_z)) {
        throw std::invalid_argument("KalmanFilter::update input z has incompatible shape.");
    }
    const auto& Rm = (R_override != nullptr) ? *R_override : R;
    const auto& Hm = (H_override != nullptr) ? *H_override : H;
    if (Rm.size() != static_cast<size_t>(points * dim_z * dim_z)) {
        throw std::invalid_argument("KalmanFilter::update R has incompatible shape.");
    }
    if (Hm.size() != static_cast<size_t>(points * dim_z * dim_x)) {
        throw std::invalid_argument("KalmanFilter::update H has incompatible shape.");
    }
    std::vector<float> z_host;
    z_in.to_host(z_host);
    z.from_host(z_host);
    for (int p = 0; p < points; ++p) {
        std::vector<float> yv(static_cast<size_t>(dim_z), 0.0f);
        for (int i = 0; i < dim_z; ++i) {
            float hx = 0.0f;
            for (int j = 0; j < dim_x; ++j) {
                hx += Hm[static_cast<size_t>(p * dim_z * dim_x + i * dim_x + j)] *
                      x[static_cast<size_t>(p * dim_x + j)];
            }
            yv[static_cast<size_t>(i)] = z_in[static_cast<size_t>(p * dim_z + i)] - hx;
        }

        std::vector<float> PHt(static_cast<size_t>(dim_x * dim_z), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    PHt[static_cast<size_t>(i * dim_z + j)] +=
                        P[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + k)] *
                        Hm[static_cast<size_t>(p * dim_z * dim_x + j * dim_x + k)];
                }
            }
        }

        std::vector<float> S(static_cast<size_t>(dim_z * dim_z), 0.0f);
        for (int i = 0; i < dim_z; ++i) {
            for (int j = 0; j < dim_z; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    S[static_cast<size_t>(i * dim_z + j)] +=
                        Hm[static_cast<size_t>(p * dim_z * dim_x + i * dim_x + k)] *
                        PHt[static_cast<size_t>(k * dim_z + j)];
                }
                S[static_cast<size_t>(i * dim_z + j)] +=
                    Rm[static_cast<size_t>(p * dim_z * dim_z + i * dim_z + j)];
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
            x[static_cast<size_t>(p * dim_x + i)] += correction;
        }

        std::vector<float> I_KH(static_cast<size_t>(dim_x * dim_x), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                float val = (i == j) ? 1.0f : 0.0f;
                for (int k = 0; k < dim_z; ++k) {
                    val -= K[static_cast<size_t>(i * dim_z + k)] *
                           Hm[static_cast<size_t>(p * dim_z * dim_x + k * dim_x + j)];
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
                        P[static_cast<size_t>(p * dim_x * dim_x + k * dim_x + j)];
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
                        Rm[static_cast<size_t>(p * dim_z * dim_z + k * dim_z + j)];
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
            P[static_cast<size_t>(p * dim_x * dim_x + i)] = new_P[static_cast<size_t>(i)];
        }
    }
}

}  // namespace estimation
}  // namespace cpu
}  // namespace cusignal
