#include "cusignal/cpu/radartools_cpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace cusignal {
namespace cpu {
namespace radartools {

namespace {

constexpr float kPi = 3.14159265358979323846f;

int next_power_of_two(int value) {
    int n = 1;
    while (n < value) {
        n <<= 1;
    }
    return n;
}

std::string to_lower(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

float norm(const cusignal::core::HostArray<Complex>& values) {
    double energy = 0.0;
    for (size_t index = 0; index < values.size(); ++index) {
        energy += cusignal::core::norm(values[index]);
    }
    return energy > 0.0 ? std::sqrt(static_cast<float>(energy)) : 0.0f;
}

std::vector<Complex> dft(const std::vector<Complex>& input, int nfft, bool inverse) {
    std::vector<Complex> output(static_cast<size_t>(nfft), Complex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / nfft : 1.0f;
    for (int k = 0; k < nfft; ++k) {
        Complex acc(0.0f, 0.0f);
        for (size_t n = 0; n < input.size(); ++n) {
            const float angle = sign * 2.0f * kPi * k * static_cast<float>(n) / nfft;
            acc += input[n] * Complex(std::cos(angle), std::sin(angle));
        }
        output[static_cast<size_t>(k)] = acc * scale;
    }
    return output;
}

std::vector<float> fftshift_abs(const std::vector<Complex>& values, float scale) {
    const int n = static_cast<int>(values.size());
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int index = 0; index < n; ++index) {
        const int shifted = (index + n / 2) % n;
        out[static_cast<size_t>(shifted)] = scale * cusignal::core::abs(values[static_cast<size_t>(index)]);
    }
    return out;
}

std::vector<float> ifftshift_abs(const std::vector<Complex>& values, float scale) {
    const int n = static_cast<int>(values.size());
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int index = 0; index < n; ++index) {
        const int shifted = (index + (n + 1) / 2) % n;
        out[static_cast<size_t>(shifted)] = scale * cusignal::core::abs(values[static_cast<size_t>(index)]);
    }
    return out;
}

}  // namespace

cusignal::core::HostArray<float> ambgfun(
    const cusignal::core::HostArray<Complex>& x,
    float fs,
    float prf,
    const cusignal::core::HostArray<Complex>* y,
    const std::string& cut,
    float cutValue) {
    (void)fs;
    (void)prf;
    (void)cutValue;

    const std::string cut_lower = to_lower(cut);
    if (x.shape().size() != 1) {
        throw std::invalid_argument("Input waveform must be a 1D array.");
    }

    const auto& ref = (y != nullptr) ? *y : x;
    if (ref.shape().size() != 1) {
        throw std::invalid_argument("Input 'y' must be a 1D array.");
    }

    const int xlen = static_cast<int>(x.size());
    const int ylen = static_cast<int>(ref.size());
    const int num_delays = xlen + ylen - 1;
    const int nfreq = next_power_of_two(num_delays);
    const float x_scale = norm(x);
    const float y_scale = norm(ref);
    if (x_scale <= 0.0f || y_scale <= 0.0f) {
        throw std::invalid_argument("Input waveform norm must be non-zero.");
    }

    std::vector<Complex> xnorm(static_cast<size_t>(xlen));
    std::vector<Complex> ynorm(static_cast<size_t>(ylen));
    for (int index = 0; index < xlen; ++index) {
        xnorm[static_cast<size_t>(index)] = x[index] / x_scale;
    }
    for (int index = 0; index < ylen; ++index) {
        ynorm[static_cast<size_t>(index)] = ref[index] / y_scale;
    }

    if (cut_lower == "2d") {
        cusignal::core::HostArray<float> out(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
        for (int tau_idx = 0; tau_idx < num_delays; ++tau_idx) {
            const int tau = tau_idx - (ylen - 1);
            std::vector<Complex> row(static_cast<size_t>(xlen), Complex(0.0f, 0.0f));
            for (int sample = 0; sample < xlen; ++sample) {
                const int shifted = sample - tau;
                if (shifted >= 0 && shifted < ylen) {
                    row[static_cast<size_t>(sample)] = xnorm[static_cast<size_t>(sample)] * cusignal::core::conj(ynorm[static_cast<size_t>(shifted)]);
                }
            }
            const auto row_ifft = dft(row, nfreq, true);
            const auto shifted = fftshift_abs(row_ifft, static_cast<float>(nfreq));
            for (int freq = 0; freq < nfreq; ++freq) {
                out[tau_idx * nfreq + freq] = shifted[static_cast<size_t>(freq)];
            }
        }
        return out;
    }

    if (cut_lower == "delay") {
        std::vector<Complex> fftx = dft(xnorm, nfreq, false);
        for (int index = 0; index < nfreq; ++index) {
            const float fd = -fs / 2.0f + index * (fs / nfreq);
            const float angle = 2.0f * kPi * fd * cutValue;
            fftx[static_cast<size_t>(index)] *= Complex(std::cos(angle), std::sin(angle));
        }
        const auto xshift = dft(fftx, nfreq, true);

        std::vector<Complex> ynorm_pad(static_cast<size_t>(nfreq), Complex(0.0f, 0.0f));
        for (int index = 0; index < ylen; ++index) {
            ynorm_pad[static_cast<size_t>(index)] = ynorm[static_cast<size_t>(index)];
        }

        std::vector<Complex> product(static_cast<size_t>(nfreq), Complex(0.0f, 0.0f));
        for (int index = 0; index < nfreq; ++index) {
            product[static_cast<size_t>(index)] = ynorm_pad[static_cast<size_t>(index)] * cusignal::core::conj(xshift[static_cast<size_t>(index)]);
        }
        const auto amf = dft(product, nfreq, true);
        const auto shifted = ifftshift_abs(amf, static_cast<float>(nfreq));
        cusignal::core::HostArray<float> out(std::vector<size_t>{static_cast<size_t>(nfreq)});
        for (int index = 0; index < nfreq; ++index) {
            out[static_cast<size_t>(index)] = shifted[static_cast<size_t>(index)];
        }
        return out;
    }

    if (cut_lower == "doppler") {
        const int seq_len = num_delays;
        std::vector<Complex> ypad(static_cast<size_t>(seq_len), Complex(0.0f, 0.0f));
        std::vector<Complex> xpad(static_cast<size_t>(seq_len), Complex(0.0f, 0.0f));
        for (int index = 0; index < ylen; ++index) {
            ypad[static_cast<size_t>(index)] = ynorm[static_cast<size_t>(index)];
        }
        for (int index = 0; index < xlen; ++index) {
            const float time = static_cast<float>(index) / fs;
            const float angle = 2.0f * kPi * cutValue * time;
            xpad[static_cast<size_t>(index)] = xnorm[static_cast<size_t>(index)] * Complex(std::cos(angle), std::sin(angle));
        }

        const auto ffty = dft(ypad, seq_len, false);
        const auto fftx = dft(xpad, seq_len, false);
        std::vector<Complex> product(static_cast<size_t>(seq_len), Complex(0.0f, 0.0f));
        for (int index = 0; index < seq_len; ++index) {
            product[static_cast<size_t>(index)] = ffty[static_cast<size_t>(index)] * cusignal::core::conj(fftx[static_cast<size_t>(index)]);
        }
        const auto amf = dft(product, seq_len, true);
        const auto shifted = fftshift_abs(amf, 1.0f);
        cusignal::core::HostArray<float> out(std::vector<size_t>{static_cast<size_t>(seq_len)});
        for (int index = 0; index < seq_len; ++index) {
            out[static_cast<size_t>(index)] = shifted[static_cast<size_t>(index)];
        }
        return out;
    }

    throw std::invalid_argument("2d, delay, and doppler are the only cut values allowed");
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
