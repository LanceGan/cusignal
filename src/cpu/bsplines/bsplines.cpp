#include "cusignal/cpu/bsplines_cpu.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace bsplines {

cusignal::core::HostArray<float> cubic(
    const cusignal::core::HostArray<float>& x) {
    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        const float abs_x = std::fabs(x[i]);
        if (abs_x <= 1.0f) {
            out[i] = 2.0f / 3.0f - abs_x * abs_x + 0.5f * abs_x * abs_x * abs_x;
        } else if (abs_x <= 2.0f) {
            const float val = 2.0f - abs_x;
            out[i] = (1.0f / 6.0f) * val * val * val;
        }
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> quadratic(
    const cusignal::core::HostArray<float>& x) {
    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        const float abs_x = std::fabs(x[i]);
        if (abs_x <= 0.5f) {
            out[i] = 0.75f - abs_x * abs_x;
        } else if (abs_x <= 1.5f) {
            const float val = 1.5f - abs_x;
            out[i] = 0.5f * val * val;
        }
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> gauss_spline(
    const cusignal::core::HostArray<float>& x,
    int n) {
    if (n < 0) {
        throw std::invalid_argument("gauss_spline requires n >= 0");
    }
    std::vector<float> out(x.size(), 0.0f);
    const float sigma_sq = (n + 1.0f) / 12.0f;
    const float norm = 1.0f / std::sqrt(2.0f * kPi * sigma_sq);
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = norm * std::exp(-(x[i] * x[i]) / (2.0f * sigma_sq));
    }
    return to_host_array_1d(out);
}

}  // namespace bsplines
}  // namespace cpu
}  // namespace cusignal
