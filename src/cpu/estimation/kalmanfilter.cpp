#include "cusignal/cpu/estimation_cpu.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace cpu {
namespace estimation {

KalmanFilter::KalmanFilter(int dim_x_in, int dim_z_in, int dim_u_in, int points_in)
    : dim_x(dim_x_in),
      dim_z(dim_z_in),
      dim_u(dim_u_in),
      points(points_in),
      x(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), 1}),
      P(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)}),
      Q(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)}),
      F(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_x), static_cast<size_t>(dim_x)}),
      H(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), static_cast<size_t>(dim_x)}),
      R(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), static_cast<size_t>(dim_z)}),
      z(std::vector<size_t>{static_cast<size_t>(points), static_cast<size_t>(dim_z), 1}),
      _alpha_sq(std::vector<size_t>{static_cast<size_t>(points), 1, 1}) {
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
    if (u != nullptr || B != nullptr) {
        throw std::runtime_error("Control input is not supported.");
    }
    const auto& Fm = (F_override != nullptr) ? *F_override : F;
    const auto& Qm = (Q_override != nullptr) ? *Q_override : Q;
    for (int p = 0; p < points; ++p) {
        std::vector<float> new_x(static_cast<size_t>(dim_x), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                new_x[static_cast<size_t>(i)] +=
                    Fm[static_cast<size_t>(p * dim_x * dim_x + i * dim_x + j)] *
                    x[static_cast<size_t>(p * dim_x + j)];
            }
        }
        for (int i = 0; i < dim_x; ++i) {
            x[static_cast<size_t>(p * dim_x + i)] = new_x[static_cast<size_t>(i)];
        }

        std::vector<float> FP(static_cast<size_t>(dim_x * dim_x), 0.0f);
        std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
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
    const auto& Rm = (R_override != nullptr) ? *R_override : R;
    const auto& Hm = (H_override != nullptr) ? *H_override : H;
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

        std::vector<float> S_inv(static_cast<size_t>(dim_z * dim_z), 0.0f);
        if (dim_z == 1) {
            S_inv[0] = 1.0f / S[0];
        } else {
            const float det = S[0] * S[3] - S[1] * S[2];
            if (std::fabs(det) < 1e-8f) {
                throw std::runtime_error("Kalman update singular S");
            }
            S_inv[0] = S[3] / det;
            S_inv[1] = -S[1] / det;
            S_inv[2] = -S[2] / det;
            S_inv[3] = S[0] / det;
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

        std::vector<float> new_P(static_cast<size_t>(dim_x * dim_x), 0.0f);
        for (int i = 0; i < dim_x; ++i) {
            for (int j = 0; j < dim_x; ++j) {
                for (int k = 0; k < dim_x; ++k) {
                    new_P[static_cast<size_t>(i * dim_x + j)] +=
                        I_KH[static_cast<size_t>(i * dim_x + k)] *
                        P[static_cast<size_t>(p * dim_x * dim_x + k * dim_x + j)];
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
