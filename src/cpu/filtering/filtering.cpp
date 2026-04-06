#include "cusignal/cpu/filtering_cpu.h"

#include <complex>
#include <stdexcept>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
using Complex = std::complex<float>;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

std::vector<Complex> dft_complex(const std::vector<Complex>& input, int nfft, bool inverse) {
    std::vector<Complex> output(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / static_cast<float>(nfft) : 1.0f;
    for (int k = 0; k < nfft; ++k) {
        Complex acc(0.0f, 0.0f);
        for (size_t n = 0; n < input.size(); ++n) {
            const float angle = sign * 2.0f * kPi * static_cast<float>(k) * static_cast<float>(n) /
                                static_cast<float>(nfft);
            acc += input[n] * Complex(std::cos(angle), std::sin(angle));
        }
        output[static_cast<size_t>(k)] = acc * scale;
    }
    return output;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace filtering {

cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D firfilter is supported.");
    }
    std::vector<float> out(x.size(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        float sum = 0.0f;
        for (size_t j = 0; j < b.size(); ++j) {
            if (i >= j) {
                sum += x[i - j] * b[j];
            }
        }
        out[i] = sum;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<std::complex<float>> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N,
    int axis) {
    if (axis != -1 && axis != 0) {
        throw std::invalid_argument("Only 1D hilbert is supported.");
    }
    const int nfft = (N > 0) ? N : static_cast<int>(x.size());
    std::vector<Complex> input(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    for (size_t i = 0; i < x.size() && static_cast<int>(i) < nfft; ++i) {
        input[i] = Complex(x[i], 0.0f);
    }
    auto spectrum = dft_complex(input, nfft, false);
    std::vector<float> h(static_cast<size_t>(nfft), 0.0f);
    if (nfft % 2 == 0) {
        h[0] = 1.0f;
        h[static_cast<size_t>(nfft / 2)] = 1.0f;
        for (int i = 1; i < nfft / 2; ++i) {
            h[static_cast<size_t>(i)] = 2.0f;
        }
    } else {
        h[0] = 1.0f;
        for (int i = 1; i <= nfft / 2; ++i) {
            h[static_cast<size_t>(i)] = 2.0f;
        }
    }
    for (int i = 0; i < nfft; ++i) {
        spectrum[static_cast<size_t>(i)] *= h[static_cast<size_t>(i)];
    }
    auto analytic = dft_complex(spectrum, nfft, true);
    return to_host_array_1d(analytic);
}

}  // namespace filtering
}  // namespace cpu
}  // namespace cusignal
