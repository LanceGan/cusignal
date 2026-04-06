#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cuComplex.h>

#include "cusignal/core/device_array.h"
#include "cusignal/core/host_array.h"
#include "cusignal/gpu/radartools.h"
#include "cusignal/cpu/radartools_cpu.h"

namespace {

using HostComplex = std::complex<float>;

cuFloatComplex to_cu(const HostComplex& value) {
    return make_cuFloatComplex(value.real(), value.imag());
}

HostComplex to_host(const cuFloatComplex& value) {
    return HostComplex(value.x, value.y);
}

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double rmse_complex(
    const std::vector<HostComplex>& lhs,
    const std::vector<HostComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_complex size mismatch");
    double accum = 0.0;
    for (size_t index = 0; index < lhs.size(); ++index) {
        const auto diff = lhs[index] - rhs[index];
        accum += std::norm(diff);
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double rmse_real(
    const std::vector<float>& lhs,
    const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_real size mismatch");
    double accum = 0.0;
    for (size_t index = 0; index < lhs.size(); ++index) {
        const double diff = static_cast<double>(lhs[index]) - rhs[index];
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

std::vector<HostComplex> make_test_echo(int num_pulses, int samples_per_pulse) {
    std::vector<HostComplex> values(static_cast<size_t>(num_pulses * samples_per_pulse));
    for (int row = 0; row < num_pulses; ++row) {
        for (int col = 0; col < samples_per_pulse; ++col) {
            const float real = 0.1f * (row + 1) + 0.01f * col;
            const float imag = 0.05f * (col + 1) - 0.02f * row;
            values[static_cast<size_t>(row * samples_per_pulse + col)] = HostComplex(real, imag);
        }
    }
    return values;
}

std::vector<HostComplex> make_test_waveform(int length) {
    std::vector<HostComplex> values(static_cast<size_t>(length));
    for (int index = 0; index < length; ++index) {
        values[static_cast<size_t>(index)] = HostComplex(1.0f - 0.1f * index, 0.05f * index);
    }
    return values;
}

void test_pulse_compression() {
    constexpr int num_pulses = 3;
    constexpr int samples_per_pulse = 8;
    constexpr int waveform_len = 4;
    constexpr int nfft = 16;

    const auto echo = make_test_echo(num_pulses, samples_per_pulse);
    const auto waveform = make_test_waveform(waveform_len);

    cusignal::core::HostArray<HostComplex> cpu_echo(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cusignal::core::HostArray<HostComplex> cpu_waveform(
        std::vector<size_t>{waveform_len});
    cpu_echo.from_host(echo);
    cpu_waveform.from_host(waveform);

    cusignal::core::DeviceArray<cuFloatComplex> gpu_echo(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cusignal::core::DeviceArray<cuFloatComplex> gpu_waveform(
        std::vector<size_t>{waveform_len});

    std::vector<cuFloatComplex> echo_gpu(echo.size());
    std::vector<cuFloatComplex> waveform_gpu(waveform.size());
    for (size_t index = 0; index < echo.size(); ++index) {
        echo_gpu[index] = to_cu(echo[index]);
    }
    for (size_t index = 0; index < waveform.size(); ++index) {
        waveform_gpu[index] = to_cu(waveform[index]);
    }
    gpu_echo.to_device(echo_gpu);
    gpu_waveform.to_device(waveform_gpu);

    auto cpu_default = cusignal::cpu::radartools::pulse_compression(cpu_echo, cpu_waveform);
    auto gpu_default = cusignal::gpu::radartools::pulse_compression(gpu_echo, gpu_waveform);
    expect(cpu_default.shape()[0] == static_cast<size_t>(num_pulses), "CPU pulse_compression default row mismatch");
    expect(cpu_default.shape()[1] == static_cast<size_t>(samples_per_pulse), "CPU pulse_compression default nfft mismatch");
    expect(gpu_default.shape()[0] == static_cast<size_t>(num_pulses), "GPU pulse_compression default row mismatch");
    expect(gpu_default.shape()[1] == static_cast<size_t>(samples_per_pulse), "GPU pulse_compression default nfft mismatch");

    auto cpu_padded = cusignal::cpu::radartools::pulse_compression(cpu_echo, cpu_waveform, false, "", nfft);
    auto gpu_padded = cusignal::gpu::radartools::pulse_compression(gpu_echo, gpu_waveform, false, "", nfft);
    expect(cpu_padded.shape()[1] == static_cast<size_t>(nfft), "CPU pulse_compression padded shape mismatch");
    expect(gpu_padded.shape()[1] == static_cast<size_t>(nfft), "GPU pulse_compression padded shape mismatch");

    std::vector<HostComplex> cpu_out;
    cpu_padded.to_host(cpu_out);
    std::vector<cuFloatComplex> gpu_out_raw;
    gpu_padded.to_host(gpu_out_raw);
    std::vector<HostComplex> gpu_out(gpu_out_raw.size());
    for (size_t index = 0; index < gpu_out_raw.size(); ++index) {
        gpu_out[index] = to_host(gpu_out_raw[index]);
    }
    expect(rmse_complex(cpu_out, gpu_out) < 1e-3, "pulse_compression GPU/CPU mismatch");
}

void test_pulse_doppler() {
    constexpr int num_pulses = 4;
    constexpr int samples_per_pulse = 6;
    constexpr int nfft = 8;
    const auto compressed = make_test_echo(num_pulses, samples_per_pulse);

    cusignal::core::HostArray<HostComplex> cpu_input(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cpu_input.from_host(compressed);

    cusignal::core::DeviceArray<cuFloatComplex> gpu_input(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    std::vector<cuFloatComplex> gpu_values(compressed.size());
    for (size_t index = 0; index < compressed.size(); ++index) {
        gpu_values[index] = to_cu(compressed[index]);
    }
    gpu_input.to_device(gpu_values);

    auto cpu_default = cusignal::cpu::radartools::pulse_doppler(cpu_input);
    auto gpu_default = cusignal::gpu::radartools::pulse_doppler(gpu_input);
    expect(cpu_default.shape()[0] == static_cast<size_t>(num_pulses), "CPU pulse_doppler default nfft mismatch");
    expect(gpu_default.shape()[0] == static_cast<size_t>(num_pulses), "GPU pulse_doppler default nfft mismatch");

    auto cpu_windowed = cusignal::cpu::radartools::pulse_doppler(cpu_input, "hamming", nfft);
    auto gpu_windowed = cusignal::gpu::radartools::pulse_doppler(gpu_input, "hamming", nfft);
    expect(cpu_windowed.shape()[0] == static_cast<size_t>(nfft), "CPU pulse_doppler padded shape mismatch");
    expect(gpu_windowed.shape()[0] == static_cast<size_t>(nfft), "GPU pulse_doppler padded shape mismatch");

    std::vector<HostComplex> cpu_out;
    cpu_windowed.to_host(cpu_out);
    std::vector<cuFloatComplex> gpu_out_raw;
    gpu_windowed.to_host(gpu_out_raw);
    std::vector<HostComplex> gpu_out(gpu_out_raw.size());
    for (size_t index = 0; index < gpu_out_raw.size(); ++index) {
        gpu_out[index] = to_host(gpu_out_raw[index]);
    }
    expect(rmse_complex(cpu_out, gpu_out) < 1e-3, "pulse_doppler GPU/CPU mismatch");
}

void test_ca_cfar() {
    std::vector<float> signal = {0.2f, 0.1f, 0.3f, 1.5f, 0.2f, 0.1f, 0.4f, 0.2f};
    cusignal::core::HostArray<float> cpu_signal(std::vector<size_t>{signal.size()});
    cpu_signal.from_host(signal);
    cusignal::core::DeviceArray<float> gpu_signal(std::vector<size_t>{signal.size()});
    gpu_signal.to_device(signal);

    auto [cpu_threshold, cpu_mask] = cusignal::cpu::radartools::ca_cfar(cpu_signal, 1, 2);
    auto [gpu_threshold, gpu_mask] = cusignal::gpu::radartools::ca_cfar(gpu_signal, 1, 2);

    std::vector<float> cpu_threshold_host;
    std::vector<float> gpu_threshold_host;
    std::vector<uint8_t> cpu_mask_host;
    std::vector<uint8_t> gpu_mask_host;
    cpu_threshold.to_host(cpu_threshold_host);
    gpu_threshold.to_host(gpu_threshold_host);
    cpu_mask.to_host(cpu_mask_host);
    gpu_mask.to_host(gpu_mask_host);
    expect(rmse_real(cpu_threshold_host, gpu_threshold_host) < 1e-6, "ca_cfar 1D threshold mismatch");
    expect(cpu_mask_host == gpu_mask_host, "ca_cfar 1D mask mismatch");

    std::vector<float> matrix = {
        0.1f, 0.2f, 0.1f, 0.3f, 0.2f,
        0.2f, 0.4f, 0.3f, 0.2f, 0.1f,
        0.1f, 0.3f, 2.0f, 0.3f, 0.1f,
        0.2f, 0.2f, 0.3f, 0.4f, 0.2f,
        0.1f, 0.2f, 0.1f, 0.2f, 0.1f
    };
    cusignal::core::HostArray<float> cpu_matrix(std::vector<size_t>{5, 5});
    cpu_matrix.from_host(matrix);
    cusignal::core::DeviceArray<float> gpu_matrix(std::vector<size_t>{5, 5});
    gpu_matrix.to_device(matrix);
    auto [cpu_threshold_2d, cpu_mask_2d] = cusignal::cpu::radartools::ca_cfar(cpu_matrix, {0, 0}, {1, 1});
    auto [gpu_threshold_2d, gpu_mask_2d] = cusignal::gpu::radartools::ca_cfar(gpu_matrix, {0, 0}, {1, 1});
    cpu_threshold_2d.to_host(cpu_threshold_host);
    gpu_threshold_2d.to_host(gpu_threshold_host);
    cpu_mask_2d.to_host(cpu_mask_host);
    gpu_mask_2d.to_host(gpu_mask_host);
    expect(rmse_real(cpu_threshold_host, gpu_threshold_host) < 1e-6, "ca_cfar 2D threshold mismatch");
    expect(cpu_mask_host == gpu_mask_host, "ca_cfar 2D mask mismatch");
}

void test_ambgfun() {
    const auto waveform = make_test_waveform(4);
    std::vector<cuFloatComplex> waveform_gpu(waveform.size());
    for (size_t index = 0; index < waveform.size(); ++index) {
        waveform_gpu[index] = to_cu(waveform[index]);
    }

    cusignal::core::HostArray<HostComplex> cpu_waveform(std::vector<size_t>{waveform.size()});
    cpu_waveform.from_host(waveform);
    cusignal::core::DeviceArray<cuFloatComplex> gpu_waveform(std::vector<size_t>{waveform.size()});
    gpu_waveform.to_device(waveform_gpu);

    auto cpu_2d = cusignal::cpu::radartools::ambgfun(cpu_waveform, 10.0f, 5.0f, nullptr, "2d", 0.0f);
    auto gpu_2d = cusignal::gpu::radartools::ambgfun(gpu_waveform, 10.0f, 5.0f, nullptr, "2d", 0.0f);
    expect(cpu_2d.shape()[0] == waveform.size() * 2 - 1, "CPU ambgfun 2d delay dimension mismatch");
    expect(gpu_2d.shape()[0] == waveform.size() * 2 - 1, "GPU ambgfun 2d delay dimension mismatch");

    auto cpu_delay = cusignal::cpu::radartools::ambgfun(cpu_waveform, 10.0f, 5.0f, nullptr, "delay", 0.1f);
    auto gpu_delay = cusignal::gpu::radartools::ambgfun(gpu_waveform, 10.0f, 5.0f, nullptr, "delay", 0.1f);
    expect(cpu_delay.shape().size() == 1, "CPU ambgfun delay must be 1D");
    expect(gpu_delay.shape().size() == 1, "GPU ambgfun delay must be 1D");

    auto cpu_doppler = cusignal::cpu::radartools::ambgfun(cpu_waveform, 10.0f, 5.0f, nullptr, "doppler", 1.0f);
    auto gpu_doppler = cusignal::gpu::radartools::ambgfun(gpu_waveform, 10.0f, 5.0f, nullptr, "doppler", 1.0f);
    expect(cpu_doppler.shape().size() == 1, "CPU ambgfun doppler must be 1D");
    expect(gpu_doppler.shape().size() == 1, "GPU ambgfun doppler must be 1D");
}

}  // namespace

int main() {
    try {
        test_pulse_compression();
        std::cout << "[PASS] pulse_compression" << std::endl;
        test_pulse_doppler();
        std::cout << "[PASS] pulse_doppler" << std::endl;
        test_ca_cfar();
        std::cout << "[PASS] ca_cfar" << std::endl;
        test_ambgfun();
        std::cout << "[PASS] ambgfun" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << std::endl;
        return 1;
    }

    std::cout << "All task1 operator consistency checks passed." << std::endl;
    return 0;
}
