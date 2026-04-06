#include "cusignal/cpu/windows_cpu.h"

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

float window_value(const std::string& window, int index, int length, bool sym = true) {
    if (length <= 1) {
        return 1.0f;
    }
    const float denom = sym ? static_cast<float>(length - 1) : static_cast<float>(length);
    if (window == "boxcar" || window.empty()) {
        return 1.0f;
    }
    if (window == "hamming") {
        return 0.54f - 0.46f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "hann" || window == "hanning") {
        return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / denom);
    }
    if (window == "blackman") {
        const float phase = (2.0f * kPi * index) / denom;
        return 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
    }
    if (window == "triang") {
        const float n = static_cast<float>(index) - (length - 1) / 2.0f;
        const float L = (length % 2 == 0) ? static_cast<float>(length) : static_cast<float>(length + 1);
        return 1.0f - std::fabs(2.0f * n / L);
    }
    throw std::invalid_argument("Unsupported window: " + window);
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace windows {

cusignal::core::HostArray<float> hamming(int M, bool sym) {
    std::vector<float> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = window_value("hamming", i, M, sym);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> hanning(int M, bool sym) {
    std::vector<float> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = window_value("hann", i, M, sym);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> blackman(int M, bool sym) {
    std::vector<float> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = window_value("blackman", i, M, sym);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> triang(int M, bool sym) {
    std::vector<float> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = window_value("triang", i, M, sym);
    }
    return to_host_array_1d(out);
}

}  // namespace windows
}  // namespace cpu
}  // namespace cusignal
