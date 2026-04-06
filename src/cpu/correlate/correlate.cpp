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
                sum += in1[static_cast<size_t>(src)] * in2[static_cast<size_t>(M - 1 - j)];
            }
        }
        out[static_cast<size_t>(idx)] = sum;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> correlate2d(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode,
    const std::string& boundary,
    float fillvalue) {
    if (in1.shape().size() != 2 || in2.shape().size() != 2) {
        throw std::invalid_argument("correlate2d requires 2D inputs");
    }
    if (boundary != "fill") {
        throw std::invalid_argument("Only boundary='fill' is supported");
    }
    const int N1 = static_cast<int>(in1.shape()[0]);
    const int N2 = static_cast<int>(in1.shape()[1]);
    const int M1 = static_cast<int>(in2.shape()[0]);
    const int M2 = static_cast<int>(in2.shape()[1]);
    int out_N1 = 0, out_N2 = 0, shift1 = 0, shift2 = 0;
    if (mode == "full") {
        out_N1 = N1 + M1 - 1;
        out_N2 = N2 + M2 - 1;
        shift1 = M1 - 1;
        shift2 = M2 - 1;
    } else if (mode == "same") {
        out_N1 = N1;
        out_N2 = N2;
        shift1 = M1 / 2;
        shift2 = M2 / 2;
    } else if (mode == "valid") {
        out_N1 = std::max(N1, M1) - std::min(N1, M1) + 1;
        out_N2 = std::max(N2, M2) - std::min(N2, M2) + 1;
        shift1 = (N1 >= M1) ? 0 : (M1 - N1);
        shift2 = (N2 >= M2) ? 0 : (M2 - N2);
    } else {
        throw std::invalid_argument("Invalid correlate2d mode");
    }
    std::vector<float> out(static_cast<size_t>(out_N1 * out_N2), 0.0f);
    for (int y = 0; y < out_N1; ++y) {
        for (int x = 0; x < out_N2; ++x) {
            float sum = 0.0f;
            for (int i = 0; i < M1; ++i) {
                for (int j = 0; j < M2; ++j) {
                    const int r = y + i - shift1;
                    const int c = x + j - shift2;
                    float val = fillvalue;
                    if (r >= 0 && r < N1 && c >= 0 && c < N2) {
                        val = in1[static_cast<size_t>(r * N2 + c)];
                    }
                    sum += val * in2[static_cast<size_t>((M1 - 1 - i) * M2 + (M2 - 1 - j))];
                }
            }
            out[static_cast<size_t>(y * out_N2 + x)] = sum;
        }
    }
    cusignal::core::HostArray<float> out_array(
        std::vector<size_t>{static_cast<size_t>(out_N1), static_cast<size_t>(out_N2)});
    out_array.from_host(out);
    return out_array;
}

cusignal::core::HostArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode) {
    std::vector<int> host_lags;
    if (mode == "full") {
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            host_lags.push_back(i);
        }
    } else if (mode == "same") {
        std::vector<int> full_lags;
        for (int i = -in2_len + 1; i < in1_len; ++i) {
            full_lags.push_back(i);
        }
        const int mid = static_cast<int>(full_lags.size() / 2);
        const int lag_bound = in1_len / 2;
        const int end_offset = (in1_len % 2 == 0) ? 0 : 1;
        for (int i = mid - lag_bound; i < mid + lag_bound + end_offset; ++i) {
            host_lags.push_back(full_lags[static_cast<size_t>(i)]);
        }
    } else if (mode == "valid") {
        const int lag_bound = in1_len - in2_len;
        if (lag_bound >= 0) {
            for (int i = 0; i <= lag_bound; ++i) {
                host_lags.push_back(i);
            }
        } else {
            for (int i = lag_bound; i <= 0; ++i) {
                host_lags.push_back(i);
            }
        }
    } else {
        throw std::invalid_argument("Invalid correlation_lags mode");
    }
    return to_host_array_1d(host_lags);
}

}  // namespace correlate
}  // namespace cpu
}  // namespace cusignal
