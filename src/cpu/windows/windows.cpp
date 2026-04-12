#include "cusignal/cpu/windows_cpu.h"

#include <algorithm>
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

cusignal::core::HostArray<float> general_cosine(int M, const std::vector<float>& a, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("general_cosine requires M >= 0");
    }
    if (a.size() > 16) {
        throw std::invalid_argument("general_cosine supports at most 16 coefficients in the current implementation");
    }
    std::vector<float> out(static_cast<size_t>(M), 0.0f);
    if (M == 0) {
        return to_host_array_1d(out);
    }
    if (M == 1) {
        out[0] = 1.0f;
        return to_host_array_1d(out);
    }
    const float denom = sym ? static_cast<float>(M - 1) : static_cast<float>(M);
    for (int n = 0; n < M; ++n) {
        float value = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            value += a[i] * std::cos(static_cast<float>(i) * 2.0f * kPi * n / denom);
        }
        out[static_cast<size_t>(n)] = value;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> hamming(int M, bool sym) {
    return general_cosine(M, {0.54f, -0.46f}, sym);
}

cusignal::core::HostArray<float> hanning(int M, bool sym) {
    return general_cosine(M, {0.5f, -0.5f}, sym);
}

cusignal::core::HostArray<float> blackman(int M, bool sym) {
    return general_cosine(M, {0.42f, -0.5f, 0.08f}, sym);
}

cusignal::core::HostArray<float> taylor(int M, int nbar, float sll, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("taylor requires M >= 0");
    }
    if (nbar < 1) {
        throw std::invalid_argument("taylor requires nbar >= 1");
    }
    if (!(sll > 0.0f)) {
        throw std::invalid_argument("taylor requires sll > 0");
    }
    std::vector<float> a(static_cast<size_t>(nbar), 0.0f);
    a[0] = 1.0f;
    const float B = std::pow(10.0f, sll / 20.0f);
    const float A = std::log(B + std::sqrt(B * B - 1.0f)) / kPi;
    const float s2 = (nbar * nbar) / (A * A + (nbar - 0.5f) * (nbar - 0.5f));
    for (int m = 1; m < nbar; ++m) {
        float num = 1.0f;
        float den = 1.0f;
        for (int i = 1; i < nbar; ++i) {
            num *= (1.0f - (m * m / s2) / (A * A + (i - 0.5f) * (i - 0.5f)));
        }
        for (int j = 1; j < nbar; ++j) {
            if (j != m) {
                den *= (1.0f - static_cast<float>(m * m) / static_cast<float>(j * j));
            }
        }
        a[static_cast<size_t>(m)] = -num / den;
    }
    return general_cosine(M, a, sym);
}

cusignal::core::HostArray<float> general_gaussian(int M, float p, float sig, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("general_gaussian requires M >= 0");
    }
    if (!(p > 0.0f)) {
        throw std::invalid_argument("general_gaussian requires p > 0");
    }
    if (!(sig > 0.0f)) {
        throw std::invalid_argument("general_gaussian requires sig > 0");
    }
    std::vector<float> out(static_cast<size_t>(M), 0.0f);
    if (M == 0) {
        return to_host_array_1d(out);
    }
    if (M == 1) {
        out[0] = 1.0f;
        return to_host_array_1d(out);
    }
    const float N_form = sym ? static_cast<float>(M - 1) : static_cast<float>(M);
    for (int i = 0; i < M; ++i) {
        const float n = i - N_form / 2.0f;
        out[static_cast<size_t>(i)] = std::exp(-0.5f * std::pow(std::fabs(n / sig), 2.0f * p));
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> kaiser(int M, float beta, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("kaiser requires M >= 0");
    }
    std::vector<float> out(static_cast<size_t>(M), 0.0f);
    if (M == 0) {
        return to_host_array_1d(out);
    }
    if (M == 1) {
        out[0] = 1.0f;
        return to_host_array_1d(out);
    }
    const float N_form = sym ? static_cast<float>(M - 1) : static_cast<float>(M);
    const float alpha = N_form / 2.0f;
    const float denom = static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(beta)));
    for (int i = 0; i < M; ++i) {
        const float n = i - alpha;
        const float x = beta * std::sqrt(std::max(1.0f - (n / alpha) * (n / alpha), 0.0f));
        out[static_cast<size_t>(i)] =
            static_cast<float>(std::cyl_bessel_i(0.0, static_cast<double>(x))) / denom;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> parzen(int M, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("parzen requires M >= 0");
    }
    std::vector<float> out(static_cast<size_t>(M), 0.0f);
    if (M == 0) {
        return to_host_array_1d(out);
    }
    if (M == 1) {
        out[0] = 1.0f;
        return to_host_array_1d(out);
    }
    const float N_form = sym ? static_cast<float>(M - 1) : static_cast<float>(M);
    for (int i = 0; i < M; ++i) {
        const float n = i - N_form / 2.0f;
        const float n_norm = 2.0f * std::fabs(n) / static_cast<float>(M);
        if (n_norm <= 0.5f) {
            out[static_cast<size_t>(i)] = 1.0f - 6.0f * n_norm * n_norm + 6.0f * n_norm * n_norm * n_norm;
        } else if (n_norm <= 1.0f) {
            const float val = 1.0f - n_norm;
            out[static_cast<size_t>(i)] = 2.0f * val * val * val;
        }
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> triang(int M, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("triang requires M >= 0");
    }
    std::vector<float> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = window_value("triang", i, M, sym);
    }
    return to_host_array_1d(out);
}

}  // namespace windows
}  // namespace cpu
}  // namespace cusignal
