#include "cusignal/gpu/radartools.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cufft.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <complex>

namespace cusignal {
namespace gpu {
namespace radartools {

namespace {

int next_power_of_two(int value) {
    int n = 1;
    while (n < value) {
        n <<= 1;
    }
    return n;
}

using HostComplex = std::complex<float>;

std::string to_lower(std::string value) {
    std::transform(
        value.begin(),
        value.end(),
        value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

__global__ void normalize_kernel(cuFloatComplex* out, const cuFloatComplex* in, float scale, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx].x = in[idx].x * scale;
        out[idx].y = in[idx].y * scale;
    }
}

__global__ void compute_lagged_product_kernel(
    cuFloatComplex* out,
    const cuFloatComplex* x,
    const cuFloatComplex* y,
    int xlen,
    int ylen,
    int num_delays) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    const int tau_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample < xlen && tau_idx < num_delays) {
        const int tau = tau_idx - (ylen - 1);
        const int shifted = sample - tau;

        cuFloatComplex value = make_cuFloatComplex(0.0f, 0.0f);
        if (shifted >= 0 && shifted < ylen) {
            const cuFloatComplex x_val = x[sample];
            const cuFloatComplex y_val = y[shifted];
            value.x = x_val.x * y_val.x + x_val.y * y_val.y;
            value.y = x_val.y * y_val.x - x_val.x * y_val.y;
        }

        out[tau_idx * xlen + sample] = value;
    }
}

__global__ void pad_rows_kernel(
    cuFloatComplex* out,
    const cuFloatComplex* in,
    int rows,
    int cols,
    int padded_cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < padded_cols) {
        const int out_idx = row * padded_cols + col;
        if (col < cols) {
            out[out_idx] = in[row * cols + col];
        } else {
            out[out_idx] = make_cuFloatComplex(0.0f, 0.0f);
        }
    }
}

__global__ void magnitude_fftshift_kernel(
    float* out,
    const cuFloatComplex* in,
    int rows,
    int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        const int shifted_col = (col + cols / 2) % cols;
        const cuFloatComplex value = in[row * cols + col];
        out[row * cols + shifted_col] = cols * sqrtf(value.x * value.x + value.y * value.y);
    }
}

float compute_norm(const cusignal::core::DeviceArray<cuFloatComplex>& values) {
    std::vector<cuFloatComplex> host(values.size());
    values.to_host(host);
    double energy = 0.0;
    for (const auto& value : host) {
        energy += static_cast<double>(value.x) * value.x + static_cast<double>(value.y) * value.y;
    }
    return energy > 0.0 ? std::sqrt(static_cast<float>(energy)) : 0.0f;
}

std::vector<HostComplex> dft(const std::vector<HostComplex>& input, int nfft, bool inverse) {
    std::vector<HostComplex> output(static_cast<size_t>(nfft), HostComplex(0.0f, 0.0f));
    const float sign = inverse ? 1.0f : -1.0f;
    const float scale = inverse ? 1.0f / nfft : 1.0f;
    for (int k = 0; k < nfft; ++k) {
        HostComplex acc(0.0f, 0.0f);
        for (size_t n = 0; n < input.size(); ++n) {
            const float angle = sign * 2.0f * static_cast<float>(M_PI) * k * static_cast<float>(n) / nfft;
            acc += input[n] * HostComplex(std::cos(angle), std::sin(angle));
        }
        output[static_cast<size_t>(k)] = acc * scale;
    }
    return output;
}

std::vector<float> fftshift_abs(const std::vector<HostComplex>& values, float scale) {
    const int n = static_cast<int>(values.size());
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int index = 0; index < n; ++index) {
        const int shifted = (index + n / 2) % n;
        out[static_cast<size_t>(shifted)] = scale * std::abs(values[static_cast<size_t>(index)]);
    }
    return out;
}

std::vector<float> ifftshift_abs(const std::vector<HostComplex>& values, float scale) {
    const int n = static_cast<int>(values.size());
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int index = 0; index < n; ++index) {
        const int shifted = (index + (n + 1) / 2) % n;
        out[static_cast<size_t>(shifted)] = scale * std::abs(values[static_cast<size_t>(index)]);
    }
    return out;
}

}  // namespace

cusignal::core::DeviceArray<float> ambgfun(
    const cusignal::core::DeviceArray<cuFloatComplex>& x,
    float fs,
    float prf,
    const cusignal::core::DeviceArray<cuFloatComplex>* y,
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

    const float x_norm = compute_norm(x);
    const float y_norm = compute_norm(ref);
    if (x_norm <= 0.0f || y_norm <= 0.0f) {
        throw std::invalid_argument("Input waveform norm must be non-zero.");
    }

    if (cut_lower == "2d") {
        cusignal::core::DeviceArray<cuFloatComplex> x_normed(std::vector<size_t>{static_cast<size_t>(xlen)});
        cusignal::core::DeviceArray<cuFloatComplex> y_normed(std::vector<size_t>{static_cast<size_t>(ylen)});

        const int block_size = 256;
        normalize_kernel<<<(xlen + block_size - 1) / block_size, block_size>>>(
            x_normed.data(), x.data(), 1.0f / x_norm, xlen);
        normalize_kernel<<<(ylen + block_size - 1) / block_size, block_size>>>(
            y_normed.data(), ref.data(), 1.0f / y_norm, ylen);

        cusignal::core::DeviceArray<cuFloatComplex> lagged(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(xlen)});
        dim3 block(16, 16);
        dim3 grid((xlen + block.x - 1) / block.x, (num_delays + block.y - 1) / block.y);
        compute_lagged_product_kernel<<<grid, block>>>(
            lagged.data(), x_normed.data(), y_normed.data(), xlen, ylen, num_delays);

        cusignal::core::DeviceArray<cuFloatComplex> fft_input(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
        dim3 pad_grid((nfreq + block.x - 1) / block.x, (num_delays + block.y - 1) / block.y);
        pad_rows_kernel<<<pad_grid, block>>>(fft_input.data(), lagged.data(), num_delays, xlen, nfreq);

        cufftHandle plan;
        cufftPlan1d(&plan, nfreq, CUFFT_C2C, num_delays);
        cufftExecC2C(plan, fft_input.data(), fft_input.data(), CUFFT_INVERSE);
        cufftDestroy(plan);

        cusignal::core::DeviceArray<float> out(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
        magnitude_fftshift_kernel<<<pad_grid, block>>>(out.data(), fft_input.data(), num_delays, nfreq);
        cudaDeviceSynchronize();

        return out;
    }

    std::vector<cuFloatComplex> host_x_raw(x.size());
    std::vector<cuFloatComplex> host_y_raw(ref.size());
    x.to_host(host_x_raw);
    ref.to_host(host_y_raw);

    std::vector<HostComplex> xnorm(static_cast<size_t>(xlen));
    std::vector<HostComplex> ynorm(static_cast<size_t>(ylen));
    for (int index = 0; index < xlen; ++index) {
        xnorm[static_cast<size_t>(index)] = HostComplex(host_x_raw[static_cast<size_t>(index)].x, host_x_raw[static_cast<size_t>(index)].y) / x_norm;
    }
    for (int index = 0; index < ylen; ++index) {
        ynorm[static_cast<size_t>(index)] = HostComplex(host_y_raw[static_cast<size_t>(index)].x, host_y_raw[static_cast<size_t>(index)].y) / y_norm;
    }

    if (cut_lower == "delay") {
        auto fftx = dft(xnorm, nfreq, false);
        for (int index = 0; index < nfreq; ++index) {
            const float fd = -fs / 2.0f + index * (fs / nfreq);
            const float angle = 2.0f * static_cast<float>(M_PI) * fd * cutValue;
            fftx[static_cast<size_t>(index)] *= HostComplex(std::cos(angle), std::sin(angle));
        }
        const auto xshift = dft(fftx, nfreq, true);
        std::vector<HostComplex> ynorm_pad(static_cast<size_t>(nfreq), HostComplex(0.0f, 0.0f));
        for (int index = 0; index < ylen; ++index) {
            ynorm_pad[static_cast<size_t>(index)] = ynorm[static_cast<size_t>(index)];
        }
        std::vector<HostComplex> product(static_cast<size_t>(nfreq), HostComplex(0.0f, 0.0f));
        for (int index = 0; index < nfreq; ++index) {
            product[static_cast<size_t>(index)] = ynorm_pad[static_cast<size_t>(index)] * std::conj(xshift[static_cast<size_t>(index)]);
        }
        const auto amf = dft(product, nfreq, true);
        const auto shifted = ifftshift_abs(amf, static_cast<float>(nfreq));
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(nfreq)});
        out.to_device(shifted);
        return out;
    }

    if (cut_lower == "doppler") {
        const int seq_len = num_delays;
        std::vector<HostComplex> ypad(static_cast<size_t>(seq_len), HostComplex(0.0f, 0.0f));
        std::vector<HostComplex> xpad(static_cast<size_t>(seq_len), HostComplex(0.0f, 0.0f));
        for (int index = 0; index < ylen; ++index) {
            ypad[static_cast<size_t>(index)] = ynorm[static_cast<size_t>(index)];
        }
        for (int index = 0; index < xlen; ++index) {
            const float time = static_cast<float>(index) / fs;
            const float angle = 2.0f * static_cast<float>(M_PI) * cutValue * time;
            xpad[static_cast<size_t>(index)] = xnorm[static_cast<size_t>(index)] * HostComplex(std::cos(angle), std::sin(angle));
        }
        const auto ffty = dft(ypad, seq_len, false);
        const auto fftx = dft(xpad, seq_len, false);
        std::vector<HostComplex> product(static_cast<size_t>(seq_len), HostComplex(0.0f, 0.0f));
        for (int index = 0; index < seq_len; ++index) {
            product[static_cast<size_t>(index)] = ffty[static_cast<size_t>(index)] * std::conj(fftx[static_cast<size_t>(index)]);
        }
        const auto amf = dft(product, seq_len, true);
        const auto shifted = fftshift_abs(amf, 1.0f);
        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(seq_len)});
        out.to_device(shifted);
        return out;
    }

    throw std::invalid_argument("2d, delay, and doppler are the only cut values allowed");
}

}  // namespace radartools
}  // namespace gpu
}  // namespace cusignal
