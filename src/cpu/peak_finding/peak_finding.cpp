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
    if (axis != 0 && axis != -1) {
        throw std::invalid_argument("Only 1D argrelextrema is supported.");
    }
    if (order < 1) {
        throw std::invalid_argument("argrelextrema order must be >= 1");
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
