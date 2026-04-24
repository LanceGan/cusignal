#include "cusignal/gpu/radartools.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cufft.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace cusignal {
namespace gpu {
namespace radartools {

namespace {

using GpuComplex = cusignal::core::Complex64;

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

__global__ void normalize_kernel(GpuComplex* out, const GpuComplex* in, float scale, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx].x = in[idx].x * scale;
        out[idx].y = in[idx].y * scale;
    }
}

__global__ void compute_lagged_product_kernel(
    GpuComplex* out,
    const GpuComplex* x,
    const GpuComplex* y,
    int xlen,
    int ylen,
    int num_delays) {
    const int sample = blockIdx.x * blockDim.x + threadIdx.x;
    const int tau_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample < xlen && tau_idx < num_delays) {
        const int tau = tau_idx - (ylen - 1);
        const int shifted = sample - tau;

        GpuComplex value(0.0f, 0.0f);
        if (shifted >= 0 && shifted < ylen) {
            const GpuComplex x_val = x[sample];
            const GpuComplex y_val = y[shifted];
            value.x = x_val.x * y_val.x + x_val.y * y_val.y;
            value.y = x_val.y * y_val.x - x_val.x * y_val.y;
        }

        out[tau_idx * xlen + sample] = value;
    }
}

__global__ void pad_rows_kernel(
    GpuComplex* out,
    const GpuComplex* in,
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
            out[out_idx] = GpuComplex(0.0f, 0.0f);
        }
    }
}

__global__ void magnitude_fftshift_kernel(
    float* out,
    const GpuComplex* in,
    int rows,
    int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        const int shifted_col = (col + cols / 2) % cols;
        const GpuComplex value = in[row * cols + col];
        out[row * cols + shifted_col] = sqrtf(value.x * value.x + value.y * value.y);
    }
}

__global__ void normalize_complex_kernel(GpuComplex* values, float scale, int size)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        values[idx].x *= scale;
        values[idx].y *= scale;
    }
}

__global__ void pad_complex_kernel(
    GpuComplex* out,
    const GpuComplex* in,
    int input_len,
    int output_len)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_len) {
        out[idx] = (idx < input_len) ? in[idx] : GpuComplex(0.0f, 0.0f);
    }
}

__global__ void apply_delay_phase_kernel(
    GpuComplex* spectrum,
    float fs,
    float cut_value,
    int nfreq)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nfreq) {
        const float fd = -0.5f * fs + static_cast<float>(idx) * (fs / static_cast<float>(nfreq));
        const float angle = 2.0f * static_cast<float>(M_PI) * fd * cut_value;
        const float c = cosf(angle);
        const float s = sinf(angle);
        const GpuComplex value = spectrum[idx];
        spectrum[idx] = GpuComplex(
            value.x * c - value.y * s,
            value.x * s + value.y * c);
    }
}

__global__ void pointwise_mul_conj_kernel(
    GpuComplex* out,
    const GpuComplex* a,
    const GpuComplex* b,
    int size)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        const GpuComplex av = a[idx];
        const GpuComplex bv = b[idx];
        out[idx] = GpuComplex(
            av.x * bv.x + av.y * bv.y,
            av.y * bv.x - av.x * bv.y);
    }
}

__global__ void pad_modulate_kernel(
    GpuComplex* out,
    const GpuComplex* in,
    int input_len,
    int output_len,
    float fs,
    float doppler)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_len) {
        if (idx < input_len) {
            const float time = static_cast<float>(idx) / fs;
            const float angle = 2.0f * static_cast<float>(M_PI) * doppler * time;
            const float c = cosf(angle);
            const float s = sinf(angle);
            const GpuComplex value = in[idx];
            out[idx] = GpuComplex(
                value.x * c - value.y * s,
                value.x * s + value.y * c);
        } else {
            out[idx] = GpuComplex(0.0f, 0.0f);
        }
    }
}

__global__ void magnitude_shift_kernel(
    float* out,
    const GpuComplex* in,
    int size,
    bool fftshift_mode,
    float scale)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        const int shifted = fftshift_mode ? ((idx + size / 2) % size) : ((idx + (size + 1) / 2) % size);
        const GpuComplex value = in[idx];
        out[shifted] = scale * sqrtf(value.x * value.x + value.y * value.y);
    }
}

__global__ void norm_reduce_kernel(const GpuComplex* values, float* sum, int size)
{
    __shared__ float shared[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local = 0.0f;
    if (idx < size) {
        const GpuComplex value = values[idx];
        local = value.x * value.x + value.y * value.y;
    }
    shared[tid] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sum, shared[0]);
    }
}

float compute_norm(const cusignal::core::DeviceArray<GpuComplex>& values) {
    float* d_sum = nullptr;
    cudaMalloc(&d_sum, sizeof(float));
    cudaMemset(d_sum, 0, sizeof(float));
    const int block = 256;
    norm_reduce_kernel<<<(static_cast<int>(values.size()) + block - 1) / block, block>>>(
        values.data(), d_sum, static_cast<int>(values.size()));
    cudaDeviceSynchronize();
    float h_sum = 0.0f;
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_sum);
    return h_sum > 0.0f ? std::sqrt(h_sum) : 0.0f;
}


}  // namespace

cusignal::core::DeviceArray<float> ambgfun(
    const cusignal::core::DeviceArray<GpuComplex>& x,
    float fs,
    float prf,
    const cusignal::core::DeviceArray<GpuComplex>* y,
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
        cusignal::core::DeviceArray<GpuComplex> x_normed(std::vector<size_t>{static_cast<size_t>(xlen)});
        cusignal::core::DeviceArray<GpuComplex> y_normed(std::vector<size_t>{static_cast<size_t>(ylen)});

        const int block_size = 256;
        normalize_kernel<<<(xlen + block_size - 1) / block_size, block_size>>>(
            x_normed.data(), x.data(), 1.0f / x_norm, xlen);
        normalize_kernel<<<(ylen + block_size - 1) / block_size, block_size>>>(
            y_normed.data(), ref.data(), 1.0f / y_norm, ylen);

        cusignal::core::DeviceArray<GpuComplex> lagged(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(xlen)});
        dim3 block(16, 16);
        dim3 grid((xlen + block.x - 1) / block.x, (num_delays + block.y - 1) / block.y);
        compute_lagged_product_kernel<<<grid, block>>>(
            lagged.data(), x_normed.data(), y_normed.data(), xlen, ylen, num_delays);

        cusignal::core::DeviceArray<GpuComplex> fft_input(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
        dim3 pad_grid((nfreq + block.x - 1) / block.x, (num_delays + block.y - 1) / block.y);
        pad_rows_kernel<<<pad_grid, block>>>(fft_input.data(), lagged.data(), num_delays, xlen, nfreq);

        cufftHandle plan;
        cufftPlan1d(&plan, nfreq, CUFFT_C2C, num_delays);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(fft_input.data()), reinterpret_cast<cufftComplex*>(fft_input.data()), CUFFT_INVERSE);
        cufftDestroy(plan);

        cusignal::core::DeviceArray<float> out(
            std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
        magnitude_fftshift_kernel<<<pad_grid, block>>>(out.data(), fft_input.data(), num_delays, nfreq);
        cudaDeviceSynchronize();

        return out;
    }

    const int block_size = 256;

    if (cut_lower == "delay") {
        cusignal::core::DeviceArray<GpuComplex> x_normed(std::vector<size_t>{static_cast<size_t>(xlen)});
        cusignal::core::DeviceArray<GpuComplex> y_normed(std::vector<size_t>{static_cast<size_t>(ylen)});
        normalize_kernel<<<(xlen + block_size - 1) / block_size, block_size>>>(
            x_normed.data(), x.data(), 1.0f / x_norm, xlen);
        normalize_kernel<<<(ylen + block_size - 1) / block_size, block_size>>>(
            y_normed.data(), ref.data(), 1.0f / y_norm, ylen);

        cusignal::core::DeviceArray<GpuComplex> x_fft(std::vector<size_t>{static_cast<size_t>(nfreq)});
        pad_complex_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            x_fft.data(), x_normed.data(), xlen, nfreq);

        cufftHandle plan;
        cufftPlan1d(&plan, nfreq, CUFFT_C2C, 1);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(x_fft.data()), reinterpret_cast<cufftComplex*>(x_fft.data()), CUFFT_FORWARD);
        apply_delay_phase_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            x_fft.data(), fs, cutValue, nfreq);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(x_fft.data()), reinterpret_cast<cufftComplex*>(x_fft.data()), CUFFT_INVERSE);
        normalize_complex_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            x_fft.data(), 1.0f / static_cast<float>(nfreq), nfreq);

        cusignal::core::DeviceArray<GpuComplex> y_pad(std::vector<size_t>{static_cast<size_t>(nfreq)});
        pad_complex_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            y_pad.data(), y_normed.data(), ylen, nfreq);

        cusignal::core::DeviceArray<GpuComplex> product(std::vector<size_t>{static_cast<size_t>(nfreq)});
        pointwise_mul_conj_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            product.data(), y_pad.data(), x_fft.data(), nfreq);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(product.data()), reinterpret_cast<cufftComplex*>(product.data()), CUFFT_INVERSE);
        cufftDestroy(plan);

        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(nfreq)});
        magnitude_shift_kernel<<<(nfreq + block_size - 1) / block_size, block_size>>>(
            out.data(), product.data(), nfreq, false, 1.0f);
        cudaDeviceSynchronize();
        return out;
    }

    if (cut_lower == "doppler") {
        const int seq_len = num_delays;
        cusignal::core::DeviceArray<GpuComplex> x_normed(std::vector<size_t>{static_cast<size_t>(xlen)});
        cusignal::core::DeviceArray<GpuComplex> y_normed(std::vector<size_t>{static_cast<size_t>(ylen)});
        normalize_kernel<<<(xlen + block_size - 1) / block_size, block_size>>>(
            x_normed.data(), x.data(), 1.0f / x_norm, xlen);
        normalize_kernel<<<(ylen + block_size - 1) / block_size, block_size>>>(
            y_normed.data(), ref.data(), 1.0f / y_norm, ylen);

        cusignal::core::DeviceArray<GpuComplex> y_pad(std::vector<size_t>{static_cast<size_t>(seq_len)});
        cusignal::core::DeviceArray<GpuComplex> x_mod(std::vector<size_t>{static_cast<size_t>(seq_len)});
        pad_complex_kernel<<<(seq_len + block_size - 1) / block_size, block_size>>>(
            y_pad.data(), y_normed.data(), ylen, seq_len);
        pad_modulate_kernel<<<(seq_len + block_size - 1) / block_size, block_size>>>(
            x_mod.data(), x_normed.data(), xlen, seq_len, fs, cutValue);

        cufftHandle plan;
        cufftPlan1d(&plan, seq_len, CUFFT_C2C, 1);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(y_pad.data()), reinterpret_cast<cufftComplex*>(y_pad.data()), CUFFT_FORWARD);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(x_mod.data()), reinterpret_cast<cufftComplex*>(x_mod.data()), CUFFT_FORWARD);

        cusignal::core::DeviceArray<GpuComplex> product(std::vector<size_t>{static_cast<size_t>(seq_len)});
        pointwise_mul_conj_kernel<<<(seq_len + block_size - 1) / block_size, block_size>>>(
            product.data(), y_pad.data(), x_mod.data(), seq_len);
        cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(product.data()), reinterpret_cast<cufftComplex*>(product.data()), CUFFT_INVERSE);
        normalize_complex_kernel<<<(seq_len + block_size - 1) / block_size, block_size>>>(
            product.data(), 1.0f / static_cast<float>(seq_len), seq_len);
        cufftDestroy(plan);

        cusignal::core::DeviceArray<float> out(std::vector<size_t>{static_cast<size_t>(seq_len)});
        magnitude_shift_kernel<<<(seq_len + block_size - 1) / block_size, block_size>>>(
            out.data(), product.data(), seq_len, true, 1.0f);
        cudaDeviceSynchronize();
        return out;
    }

    throw std::invalid_argument("2d, delay, and doppler are the only cut values allowed");
}

}  // namespace radartools
}  // namespace gpu
}  // namespace cusignal
