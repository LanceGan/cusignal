#include "cusignal/cpu/correlate_cpu.h"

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
namespace correlate {

cusignal::core::HostArray<float> correlate(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode,
    const std::string& method) {
    (void)method;
    const int N = static_cast<int>(in1.size());
    const int M = static_cast<int>(in2.size());
    int out_size = 0;
    int shift = 0;
    if (mode == "full") {
        out_size = N + M - 1;
        shift = M - 1;
    } else if (mode == "same") {
        out_size = N;
        shift = M / 2;
    } else if (mode == "valid") {
        out_size = std::max(N, M) - std::min(N, M) + 1;
        shift = (N >= M) ? 0 : (M - N);
    } else {
        throw std::invalid_argument("Invalid correlate mode");
    }
    std::vector<float> out(static_cast<size_t>(out_size), 0.0f);
    for (int idx = 0; idx < out_size; ++idx) {
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            const int src = idx + j - shift;
            if (src >= 0 && src < N) {
                sum += in1[static_cast<size_t>(src)] * in2[static_cast<size_t>(j)];
            }
        }
        out[static_cast<size_t>(idx)] = sum;
    }
    return to_host_array_1d(out);
}

}  // namespace correlate
}  // namespace cpu
}  // namespace cusignal
