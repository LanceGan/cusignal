#include "cusignal/cpu/correlate_cpu.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Complex = std::complex<float>;
constexpr float kPi = 3.14159265358979323846f;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

int next_power_of_two(int value) {
    int out = 1;
    while (out < value) {
        out <<= 1;
    }
    return out;
}

void fft_inplace(std::vector<Complex>& values, bool inverse) {
    const size_t n = values.size();
    size_t j = 0;
    for (size_t i = 1; i < n; ++i) {
        size_t bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(values[i], values[j]);
        }
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        const float angle = (inverse ? 2.0f : -2.0f) * kPi / static_cast<float>(len);
        const Complex wlen(std::cos(angle), std::sin(angle));
        for (size_t i = 0; i < n; i += len) {
            Complex w(1.0f, 0.0f);
            for (size_t j2 = 0; j2 < len / 2; ++j2) {
                const Complex u = values[i + j2];
                const Complex v = values[i + j2 + len / 2] * w;
                values[i + j2] = u + v;
                values[i + j2 + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (inverse) {
        const float scale = 1.0f / static_cast<float>(n);
        for (auto& v : values) {
            v *= scale;
        }
    }
}

std::vector<Complex> dft_complex(const std::vector<Complex>& input, bool inverse) {
    const int n = static_cast<int>(input.size());
    std::vector<Complex> output(static_cast<size_t>(n), Complex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / static_cast<float>(n) : 1.0f;
    for (int k = 0; k < n; ++k) {
        Complex accum(0.0f, 0.0f);
        for (int t = 0; t < n; ++t) {
            const float angle = sign * 2.0f * kPi * static_cast<float>(k * t) / static_cast<float>(n);
            accum += input[static_cast<size_t>(t)] * Complex(std::cos(angle), std::sin(angle));
        }
        output[static_cast<size_t>(k)] = accum * scale;
    }
    return output;
}

std::vector<Complex> fft_dispatch(std::vector<Complex> values, bool inverse) {
    if (values.empty()) {
        return values;
    }
    if ((values.size() & (values.size() - 1)) == 0) {
        fft_inplace(values, inverse);
        return values;
    }
    return dft_complex(values, inverse);
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace correlate {

namespace {

int resolve_boundary_index(int idx, int size, const std::string& boundary) {
    if (boundary == "wrap") {
        const int wrapped = idx % size;
        return (wrapped < 0) ? (wrapped + size) : wrapped;
    }
    if (boundary == "symm") {
        if (size == 1) {
            return 0;
        }
        int mapped = idx;
        while (mapped < 0 || mapped >= size) {
            if (mapped < 0) {
                mapped = -mapped - 1;
            } else {
                mapped = 2 * size - mapped - 1;
            }
        }
        return mapped;
    }
    return idx;
}

std::pair<int, int> resolve_correlation_geometry(int N, int M, const std::string& mode) {
    if (mode == "full") {
        return {N + M - 1, M - 1};
    }
    if (mode == "same") {
        return {N, M / 2};
    }
    if (mode == "valid") {
        return {std::max(N, M) - std::min(N, M) + 1, (N >= M) ? 0 : (M - N)};
    }
    throw std::invalid_argument("Invalid correlate mode");
}

std::vector<float> correlate_direct_full(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2) {
    const int N = static_cast<int>(in1.size());
    const int M = static_cast<int>(in2.size());
    const int full_size = N + M - 1;
    std::vector<float> out(static_cast<size_t>(full_size), 0.0f);
    for (int idx = 0; idx < full_size; ++idx) {
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            const int src = idx + j - (M - 1);
            if (src >= 0 && src < N) {
                sum += in1[static_cast<size_t>(src)] * in2[static_cast<size_t>(M - 1 - j)];
            }
        }
        out[static_cast<size_t>(idx)] = sum;
    }
    return out;
}

std::vector<float> correlate_fft_full(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2) {
    const int N = static_cast<int>(in1.size());
    const int M = static_cast<int>(in2.size());
    const int full_size = N + M - 1;
    const int nfft = next_power_of_two(full_size);

    std::vector<Complex> a(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    std::vector<Complex> b(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    for (int i = 0; i < N; ++i) {
        a[static_cast<size_t>(i)] = Complex(in1[static_cast<size_t>(i)], 0.0f);
    }
    for (int i = 0; i < M; ++i) {
        b[static_cast<size_t>(i)] = Complex(in2[static_cast<size_t>(i)], 0.0f);
    }

    auto fa = fft_dispatch(std::move(a), false);
    auto fb = fft_dispatch(std::move(b), false);
    for (int i = 0; i < nfft; ++i) {
        fa[static_cast<size_t>(i)] *= fb[static_cast<size_t>(i)];
    }
    auto conv = fft_dispatch(std::move(fa), true);

    std::vector<float> out(static_cast<size_t>(full_size), 0.0f);
    for (int i = 0; i < full_size; ++i) {
        out[static_cast<size_t>(i)] = conv[static_cast<size_t>(i)].real();
    }
    return out;
}

bool should_use_fft(int N, int M, const std::string& method) {
    if (method == "fft") {
        return true;
    }
    if (method == "direct") {
        return false;
    }
    return static_cast<long long>(N) * static_cast<long long>(M) >= 4096;
}

}  // namespace

cusignal::core::HostArray<float> correlate(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode,
    const std::string& method) {
    if (method != "auto" && method != "direct" && method != "fft") {
        throw std::invalid_argument("correlate: only method='auto', 'direct', or 'fft' is supported");
    }
    const int N = static_cast<int>(in1.size());
    const int M = static_cast<int>(in2.size());
    if (N <= 0 || M <= 0) {
        throw std::invalid_argument("correlate: inputs must be non-empty");
    }
    const auto [out_size, shift] = resolve_correlation_geometry(N, M, mode);
    const auto full = should_use_fft(N, M, method)
                          ? correlate_fft_full(in1, in2)
                          : correlate_direct_full(in1, in2);
    const int start = M - 1 - shift;
    std::vector<float> out(static_cast<size_t>(out_size), 0.0f);
    std::copy(
        full.begin() + start,
        full.begin() + start + out_size,
        out.begin());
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
    if (boundary != "fill" && boundary != "symm" && boundary != "wrap") {
        throw std::invalid_argument("correlate2d boundary must be 'fill', 'symm', or 'wrap'");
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
                    } else if (boundary == "symm" || boundary == "wrap") {
                        const int mapped_r = resolve_boundary_index(r, N1, boundary);
                        const int mapped_c = resolve_boundary_index(c, N2, boundary);
                        val = in1[static_cast<size_t>(mapped_r * N2 + mapped_c)];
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
    if (in1_len <= 0 || in2_len <= 0) {
        throw std::invalid_argument("correlation_lags: input lengths must be > 0");
    }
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
