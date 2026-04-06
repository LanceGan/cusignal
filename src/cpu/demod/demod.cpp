#include "cusignal/cpu/demod_cpu.h"

#include <complex>
#include <stdexcept>
#include <vector>

namespace {

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace demod {

cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<std::complex<float>>& x,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D fm_demod is supported.");
    }
    if (x.size() < 2) {
        throw std::invalid_argument("fm_demod requires at least 2 samples.");
    }
    std::vector<float> out(x.size() - 1, 0.0f);
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        const auto curr = x[i + 1];
        const auto prev = x[i];
        const auto product = curr * std::conj(prev);
        out[i] = std::atan2(product.imag(), product.real());
    }
    return to_host_array_1d(out);
}

}  // namespace demod
}  // namespace cpu
}  // namespace cusignal
