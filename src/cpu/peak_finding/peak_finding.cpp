#include "cusignal/cpu/peak_finding_cpu.h"

#include <algorithm>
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
    throw std::invalid_argument("argrelextrema currently supports only 1D/2D input with axis in {0, 1, -1}");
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
    if (shape.size() == 2) {
        const size_t rows = shape[0];
        const size_t cols = shape[1];
        std::vector<int> coordinates;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                bool ok = true;
                const int axis_len = static_cast<int>((resolved_axis == 0) ? rows : cols);
                const int idx = static_cast<int>((resolved_axis == 0) ? r : c);
                const float center = data[r * cols + c];
                for (int shift = 1; shift <= order; ++shift) {
                    int left = idx - shift;
                    int right = idx + shift;
                    if (mode == "clip") {
                        left = std::max(left, 0);
                        right = std::min(right, axis_len - 1);
                    } else {
                        left = (left % axis_len + axis_len) % axis_len;
                        right = right % axis_len;
                    }
                    const float left_val = (resolved_axis == 0)
                                               ? data[static_cast<size_t>(left) * cols + c]
                                               : data[r * cols + static_cast<size_t>(left)];
                    const float right_val = (resolved_axis == 0)
                                                ? data[static_cast<size_t>(right) * cols + c]
                                                : data[r * cols + static_cast<size_t>(right)];
                    ok = ok && compare_values(center, left_val, comparator) &&
                         compare_values(center, right_val, comparator);
                    if (!ok) {
                        break;
                    }
                }
                if (ok) {
                    coordinates.push_back(static_cast<int>(r));
                    coordinates.push_back(static_cast<int>(c));
                }
            }
        }
        return to_host_array_2d(coordinates, coordinates.size() / 2, 2);
    }
    std::vector<int> indices;
    const int N = static_cast<int>(data.size());
    if (N == 0) {
        return to_host_array_1d(indices);
    }
    for (int idx = 0; idx < N; ++idx) {
        bool ok = true;
        for (int shift = 1; shift <= order; ++shift) {
            int left = idx - shift;
            int right = idx + shift;
            if (mode == "clip") {
                left = std::max(left, 0);
                right = std::min(right, N - 1);
            } else if (mode == "wrap") {
                left = (left % N + N) % N;
                right = right % N;
            } else {
                throw std::invalid_argument("Unsupported argrelextrema mode");
            }
            if (comparator == "greater") {
                ok = ok && (data[static_cast<size_t>(idx)] > data[static_cast<size_t>(left)]) &&
                     (data[static_cast<size_t>(idx)] > data[static_cast<size_t>(right)]);
            } else if (comparator == "less") {
                ok = ok && (data[static_cast<size_t>(idx)] < data[static_cast<size_t>(left)]) &&
                     (data[static_cast<size_t>(idx)] < data[static_cast<size_t>(right)]);
            } else {
                throw std::invalid_argument("argrelextrema comparator must be 'greater' or 'less'");
            }
            if (!ok) {
                break;
            }
        }
        if (ok) {
            indices.push_back(idx);
        }
    }
    return to_host_array_1d(indices);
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
