#pragma once

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace estimation {

class KalmanFilter {
public:
    int dim_x;
    int dim_z;
    int dim_u;
    int points;

    cusignal::core::HostArray<float> x;
    cusignal::core::HostArray<float> P;
    cusignal::core::HostArray<float> Q;
    cusignal::core::HostArray<float> F;
    cusignal::core::HostArray<float> H;
    cusignal::core::HostArray<float> R;
    cusignal::core::HostArray<float> z;
    cusignal::core::HostArray<float> _alpha_sq;

    KalmanFilter(int dim_x, int dim_z, int dim_u = 0, int points = 1);

    void predict(
        const cusignal::core::HostArray<float>* u = nullptr,
        const cusignal::core::HostArray<float>* B = nullptr,
        const cusignal::core::HostArray<float>* F_override = nullptr,
        const cusignal::core::HostArray<float>* Q_override = nullptr);

    void update(
        const cusignal::core::HostArray<float>& z_in,
        const cusignal::core::HostArray<float>* R_override = nullptr,
        const cusignal::core::HostArray<float>* H_override = nullptr);
};

}  // namespace estimation
}  // namespace cpu
}  // namespace cusignal

