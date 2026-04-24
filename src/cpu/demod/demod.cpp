#include "cusignal/cpu/demod_cpu.h"

#include <cmath>
#include <functional>
#include <numeric>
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
    if (shape.empty()) {
        throw std::invalid_argument("fm_demod requires at least 1D input");
    }
    const int rank = static_cast<int>(shape.size());
    const int resolved = (axis < 0) ? axis + rank : axis;
    if (resolved < 0 || resolved >= rank) {
        throw std::invalid_argument("fm_demod axis out of range");
    }
    return resolved;
}

std::vector<size_t> compute_strides(const std::vector<size_t>& shape) {
    std::vector<size_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

size_t product_shape(const std::vector<size_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), static_cast<size_t>(1), std::multiplies<size_t>());
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace demod {

cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    std::vector<size_t> out_shape = shape;
    if (out_shape[static_cast<size_t>(resolved_axis)] > 0) {
        out_shape[static_cast<size_t>(resolved_axis)] -= 1;
    }
    const size_t out_size = product_shape(out_shape);
    std::vector<float> out(out_size, 0.0f);
    if (out_size == 0) {
        cusignal::core::HostArray<float> empty(out_shape);
        empty.from_host(out);
        return empty;
    }

    const auto in_strides = compute_strides(shape);
    const auto out_strides = compute_strides(out_shape);
    const size_t axis_stride = in_strides[static_cast<size_t>(resolved_axis)];
    for (size_t out_index = 0; out_index < out_size; ++out_index) {
        size_t remaining = out_index;
        size_t input_offset = 0;
        for (size_t dim = 0; dim < out_shape.size(); ++dim) {
            const size_t coord = out_strides[dim] == 0 ? 0 : remaining / out_strides[dim];
            remaining = out_strides[dim] == 0 ? 0 : remaining % out_strides[dim];
            input_offset += coord * in_strides[dim];
        }
        const auto curr = x[input_offset + axis_stride];
        const auto prev = x[input_offset];
        const auto product = curr * cusignal::core::conj(prev);
        out[out_index] = std::atan2(product.imag(), product.real());
    }
    cusignal::core::HostArray<float> result(out_shape);
    result.from_host(out);
    return result;
}

}  // namespace demod
}  // namespace cpu
}  // namespace cusignal
