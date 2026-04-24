#include "cusignal/cpu/peak_finding_cpu.h"

#include <algorithm>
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
        throw std::invalid_argument("argrelextrema requires at least 1D input");
    }
    const int rank = static_cast<int>(shape.size());
    const int resolved = (axis < 0) ? axis + rank : axis;
    if (resolved < 0 || resolved >= rank) {
        throw std::invalid_argument("argrelextrema axis out of range");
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

std::vector<size_t> unravel_index(size_t flat_index, const std::vector<size_t>& shape, const std::vector<size_t>& strides) {
    std::vector<size_t> coords(shape.size(), 0);
    for (size_t dim = 0; dim < shape.size(); ++dim) {
        coords[dim] = strides[dim] == 0 ? 0 : flat_index / strides[dim];
        flat_index = strides[dim] == 0 ? 0 : flat_index % strides[dim];
    }
    return coords;
}

bool compare_values(float center, float other, const std::string& comparator) {
    if (comparator == "greater") {
        return center > other;
    }
    if (comparator == "less") {
        return center < other;
    }
    throw std::invalid_argument("argrelextrema comparator must be 'greater' or 'less'");
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace peak_finding {

cusignal::core::HostArray<int> argrelextrema(
    const cusignal::core::HostArray<float>& data,
    const std::string& comparator,
    int axis,
    int order,
    const std::string& mode) {
    const auto& shape = data.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    if (order < 1) {
        throw std::invalid_argument("argrelextrema order must be >= 1");
    }
    if (mode != "clip" && mode != "wrap") {
        throw std::invalid_argument("Unsupported argrelextrema mode");
    }
    const size_t rank = shape.size();
    const int axis_len = static_cast<int>(shape[static_cast<size_t>(resolved_axis)]);
    if (data.size() == 0 || axis_len == 0) {
        if (rank == 1) {
            return to_host_array_1d(std::vector<int>{});
        }
        return to_host_array_2d(std::vector<int>{}, 0, rank);
    }

    const auto strides = compute_strides(shape);
    const size_t axis_stride = strides[static_cast<size_t>(resolved_axis)];
    std::vector<int> indices_or_coordinates;
    for (size_t flat_index = 0; flat_index < data.size(); ++flat_index) {
        const auto coords = unravel_index(flat_index, shape, strides);
        const int idx = static_cast<int>(coords[static_cast<size_t>(resolved_axis)]);
        bool ok = true;
        for (int shift = 1; shift <= order; ++shift) {
            int left = idx - shift;
            int right = idx + shift;
            if (mode == "clip") {
                left = std::max(left, 0);
                right = std::min(right, axis_len - 1);
            } else if (mode == "wrap") {
                left = (left % axis_len + axis_len) % axis_len;
                right = right % axis_len;
            } else {
                throw std::invalid_argument("Unsupported argrelextrema mode");
            }
            const long base_index = static_cast<long>(flat_index);
            const long stride = static_cast<long>(axis_stride);
            const size_t left_index =
                static_cast<size_t>(base_index + (static_cast<long>(left) - idx) * stride);
            const size_t right_index =
                static_cast<size_t>(base_index + (static_cast<long>(right) - idx) * stride);
            ok = ok &&
                 compare_values(data[flat_index], data[left_index], comparator) &&
                 compare_values(data[flat_index], data[right_index], comparator);
            if (!ok) {
                break;
            }
        }
        if (ok) {
            if (rank == 1) {
                indices_or_coordinates.push_back(idx);
            } else {
                for (size_t dim = 0; dim < rank; ++dim) {
                    indices_or_coordinates.push_back(static_cast<int>(coords[dim]));
                }
            }
        }
    }
    if (rank == 1) {
        return to_host_array_1d(indices_or_coordinates);
    }
    return to_host_array_2d(indices_or_coordinates, indices_or_coordinates.size() / rank, rank);
}

cusignal::core::HostArray<int> argrelmin(
    const cusignal::core::HostArray<float>& data,
    int axis,
    int order,
    const std::string& mode) {
    return argrelextrema(data, "less", axis, order, mode);
}

cusignal::core::HostArray<int> argrelmax(
    const cusignal::core::HostArray<float>& data,
    int axis,
    int order,
    const std::string& mode) {
    return argrelextrema(data, "greater", axis, order, mode);
}

}  // namespace peak_finding
}  // namespace cpu
}  // namespace cusignal
