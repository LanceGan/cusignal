#include "cusignal/cpu/wavelets_cpu.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
using Complex = cusignal::core::Complex64;

template <typename T>
std::vector<T> to_vector(const cusignal::core::HostArray<T>& array) {
    std::vector<T> out;
    array.to_host(out);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

inline float wavelet_coeff(float value) {
    return value;
}

inline Complex wavelet_coeff(const Complex& value) {
    return cusignal::core::conj(value);
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace wavelets {

cusignal::core::HostArray<Complex> morlet(
    int M,
    float w,
    float s,
    bool complete) {
    if (M <= 0) {
        throw std::invalid_argument("morlet requires M > 0");
    }
    if (!(s > 0.0f)) {
        throw std::invalid_argument("morlet requires s > 0");
    }
    std::vector<Complex> out(static_cast<size_t>(M), Complex(0.0f, 0.0f));
    const float start = -s * 2.0f * kPi;
    const float end = s * 2.0f * kPi;
    const float delta = (M > 1) ? (end - start) / static_cast<float>(M - 1) : 0.0f;
    for (int i = 0; i < M; ++i) {
        const float x = start + delta * i;
        Complex temp(std::cos(w * x), std::sin(w * x));
        if (complete) {
            temp -= Complex(std::exp(-0.5f * w * w), 0.0f);
        }
        out[static_cast<size_t>(i)] = temp * std::exp(-0.5f * x * x) * std::pow(kPi, -0.25f);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> qmoflet(
    const cusignal::core::HostArray<float>& hk) {
    if (hk.size() == 0) {
        throw std::invalid_argument("qmoflet requires non-empty input");
    }
    std::vector<float> out(hk.size(), 0.0f);
    for (size_t i = 0; i < hk.size(); ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        out[i] = hk[hk.size() - 1 - i] * sign;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> cwtlet(int M) {
    if (M <= 0) {
        throw std::invalid_argument("cwtlet requires M > 0");
    }
    std::vector<float> out(static_cast<size_t>(M), 0.0f);
    const float center = 0.5f * static_cast<float>(M - 1);
    const float scale = std::max(1.0f, static_cast<float>(M) / 8.0f);
    const float norm = 2.0f / (std::sqrt(3.0f * scale) * std::pow(kPi, 0.25f));
    float mean = 0.0f;
    for (int i = 0; i < M; ++i) {
        const float x = (static_cast<float>(i) - center) / scale;
        out[static_cast<size_t>(i)] = norm * (1.0f - x * x) * std::exp(-0.5f * x * x);
        mean += out[static_cast<size_t>(i)];
    }
    mean /= static_cast<float>(M);
    for (float& value : out) {
        value -= mean;
    }
    return to_host_array_1d(out);
}

template <typename T>
cusignal::core::HostArray<T> cwt(
    const cusignal::core::HostArray<float>& data,
    std::function<cusignal::core::HostArray<T>(int, float)> wavelet,
    const cusignal::core::HostArray<float>& widths) {
    if (!wavelet) {
        throw std::invalid_argument("cwt requires a valid wavelet function");
    }
    const size_t num_widths = widths.size();
    const size_t N = data.size();
    if (N == 0) {
        throw std::invalid_argument("cwt requires non-empty input data");
    }
    if (num_widths == 0) {
        throw std::invalid_argument("cwt requires at least one width");
    }
    cusignal::core::HostArray<T> out(std::vector<size_t>{num_widths, N});
    std::vector<T> out_vec(num_widths * N, T{});
    for (size_t wi = 0; wi < num_widths; ++wi) {
        const float width = widths[wi];
        if (!(width > 0.0f)) {
            throw std::invalid_argument("cwt widths must be strictly positive");
        }
        const int M = std::max(1, std::min(static_cast<int>(10.0f * width), static_cast<int>(N)));
        const auto wav = wavelet(M, width);
        const auto wav_vec = to_vector(wav);
        if (wav_vec.size() != static_cast<size_t>(M)) {
            throw std::invalid_argument("cwt wavelet function returned unexpected length");
        }
        const int shift = M / 2;
        for (size_t idx = 0; idx < N; ++idx) {
            T acc{};
            for (int j = 0; j < M; ++j) {
                const int src = static_cast<int>(idx) + j - shift;
                if (src >= 0 && src < static_cast<int>(N)) {
                    acc += static_cast<T>(data[static_cast<size_t>(src)] *
                                          wavelet_coeff(wav_vec[static_cast<size_t>(M - 1 - j)]));
                }
            }
            out_vec[wi * N + idx] = acc;
        }
    }
    out.from_host(out_vec);
    return out;
}

template cusignal::core::HostArray<Complex> cwt<Complex>(
    const cusignal::core::HostArray<float>&,
    std::function<cusignal::core::HostArray<Complex>(int, float)>,
    const cusignal::core::HostArray<float>&);

}  // namespace wavelets
}  // namespace cpu
}  // namespace cusignal
