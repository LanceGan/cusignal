#include "cusignal/cpu/demod_cpu.h"

#include <cmath>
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

template <typename T>
cusignal::core::HostArray<T> to_host_array_2d(
    const std::vector<T>& values,
    size_t rows,
    size_t cols) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{rows, cols});
    out.from_host(values);
    return out;
}

int normalize_axis(const std::vector<size_t>& shape, int axis) {
    if (shape.size() == 1 && (axis == -1 || axis == 0)) {
        return 0;
    }
    if (shape.size() == 2) {
        if (axis == -1) {
            return 1;
        }
        if (axis == 0 || axis == 1) {
            return axis;
        }
    }
    throw std::invalid_argument("fm_demod currently supports only 1D/2D input with axis in {0, 1, -1}");
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace demod {

cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<std::complex<float>>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        if ((resolved_axis == 0 && rows <= 1) || (resolved_axis == 1 && cols <= 1)) {
            return to_host_array_2d(
                std::vector<float>{},
                resolved_axis == 0 ? 0 : rows,
                resolved_axis == 1 ? 0 : cols);
        }
        const size_t out_rows = (resolved_axis == 0) ? rows - 1 : rows;
        const size_t out_cols = (resolved_axis == 1) ? cols - 1 : cols;
        std::vector<float> out(out_rows * out_cols, 0.0f);
        if (resolved_axis == 1) {
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c + 1 < cols; ++c) {
                    const auto curr = x[r * cols + c + 1];
                    const auto prev = x[r * cols + c];
                    const auto product = curr * std::conj(prev);
                    out[r * out_cols + c] = std::atan2(product.imag(), product.real());
                }
            }
        } else {
            for (size_t r = 0; r + 1 < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    const auto curr = x[(r + 1) * cols + c];
                    const auto prev = x[r * cols + c];
                    const auto product = curr * std::conj(prev);
                    out[r * out_cols + c] = std::atan2(product.imag(), product.real());
                }
            }
        }
        return to_host_array_2d(out, out_rows, out_cols);
    }
    if (x.size() <= 1) {
        return to_host_array_1d(std::vector<float>{});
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
