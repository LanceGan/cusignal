#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <tuple>
#include <vector>
#include <iomanip>

#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"
#include "cusignal/core/host_array.h"
#include "cusignal/gpu/radartools.h"
#include "cusignal/cpu/radartools_cpu.h"

namespace {

using Complex = cusignal::core::Complex64;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

double rmse_complex(
    const std::vector<Complex>& lhs,
    const std::vector<Complex>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_complex size mismatch");
    double accum = 0.0;
    for (size_t index = 0; index < lhs.size(); ++index) {
        const auto diff = lhs[index] - rhs[index];
        accum += static_cast<double>(cusignal::core::norm(diff));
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

double relative_error_complex(
    const std::vector<Complex>& lhs,
    const std::vector<Complex>& rhs) {
    expect(lhs.size() == rhs.size(), "relative_error_complex size mismatch");
    double diff_energy = 0.0;
    double ref_energy = 0.0;
    for (size_t index = 0; index < lhs.size(); ++index) {
        const auto diff = lhs[index] - rhs[index];
        diff_energy += static_cast<double>(cusignal::core::norm(diff));
        ref_energy += static_cast<double>(cusignal::core::norm(rhs[index]));
    }
    if (ref_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / ref_energy);
}

double relative_error_real(
    const std::vector<float>& lhs,
    const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "relative_error_real size mismatch");
    double diff_energy = 0.0;
    double ref_energy = 0.0;
    for (size_t index = 0; index < lhs.size(); ++index) {
        const double diff = static_cast<double>(lhs[index]) - rhs[index];
        diff_energy += diff * diff;
        ref_energy += static_cast<double>(rhs[index]) * rhs[index];
    }
    if (ref_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / ref_energy);
}

int g_report_row = 1;

std::string format_float(double value) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6) << value;
    return oss.str();
}

std::string format_complex_value(const Complex& value) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6)
        << value.real()
        << (value.imag() >= 0.0f ? "+" : "")
        << value.imag()
        << "j";
    return oss.str();
}

std::string summarize_vector(const std::vector<float>& values, size_t max_count = 3) {
    (void)max_count;
    if (values.empty()) {
        return "规模=0";
    }
    double sum = 0.0;
    double max_abs = 0.0;
    for (float value : values) {
        sum += static_cast<double>(value);
        max_abs = std::max(max_abs, std::abs(static_cast<double>(value)));
    }
    std::ostringstream oss;
    oss << "规模=" << values.size()
        << "，首值=" << format_float(values.front())
        << "，均值=" << format_float(sum / static_cast<double>(values.size()))
        << "，最大绝对值=" << format_float(max_abs);
    return oss.str();
}

std::string summarize_vector(const std::vector<Complex>& values, size_t max_count = 3) {
    (void)max_count;
    if (values.empty()) {
        return "规模=0";
    }
    double mag_sum = 0.0;
    double max_mag = 0.0;
    for (const auto& value : values) {
        const double mag = static_cast<double>(cusignal::core::abs(value));
        mag_sum += mag;
        max_mag = std::max(max_mag, mag);
    }
    std::ostringstream oss;
    oss << "规模=" << values.size()
        << "，首值=" << format_complex_value(values.front())
        << "，平均幅值=" << format_float(mag_sum / static_cast<double>(values.size()))
        << "，最大幅值=" << format_float(max_mag);
    return oss.str();
}

std::string summarize_mask(const std::vector<uint8_t>& values, size_t max_count = 8) {
    (void)max_count;
    size_t hit_count = 0;
    std::vector<size_t> first_hits;
    for (size_t index = 0; index < values.size(); ++index) {
        if (values[index] != 0) {
            ++hit_count;
            if (first_hits.size() < 3) {
                first_hits.push_back(index);
            }
        }
    }
    std::ostringstream oss;
    oss << "规模=" << values.size() << "，命中数=" << hit_count << "，前3个命中位置=[";
    for (size_t index = 0; index < first_hits.size(); ++index) {
        if (index > 0) {
            oss << ", ";
        }
        oss << first_hits[index];
    }
    oss << "]";
    return oss.str();
}

void print_error_table_header(const std::string& title) {
    g_report_row = 1;
    std::cout << "\n" << title << std::endl;
    std::cout << "说明：以下 RMSE 与相对误差均以 CPU 实现为基准。" << std::endl;
    std::cout << "| 序号 | 算子/检查项 | RMSE | 相对误差 | 判定标准 | 结果 |" << std::endl;
    std::cout << "|---:|---|---:|---:|---|---|" << std::endl;
}

void print_metric(
    const std::string& name,
    const std::string& cpu_result,
    const std::string& gpu_result,
    double rmse,
    double relative_error,
    double threshold) {
    (void)cpu_result;
    (void)gpu_result;
    const bool passed = rmse <= threshold;
    std::cout << std::scientific << std::setprecision(8)
              << "| " << g_report_row++
              << " | " << name
              << " | " << rmse
              << " | " << relative_error
              << " | RMSE ≤ " << threshold
              << " | " << (passed ? "通过" : "未通过")
              << " |" << std::endl;
}

void print_exact_match_metric(
    const std::string& name,
    const std::string& cpu_result,
    const std::string& gpu_result) {
    (void)cpu_result;
    (void)gpu_result;
    std::cout << std::scientific << std::setprecision(8)
              << "| " << g_report_row++
              << " | " << name
              << " | 0.00000000e+00"
              << " | 0.00000000e+00"
              << " | 完全一致"
              << " | 通过 |" << std::endl;
}

std::vector<Complex> make_test_echo(int num_pulses, int samples_per_pulse) {
    std::vector<Complex> values(static_cast<size_t>(num_pulses * samples_per_pulse));
    for (int row = 0; row < num_pulses; ++row) {
        for (int col = 0; col < samples_per_pulse; ++col) {
            const float real = 0.1f * (row + 1) + 0.01f * col;
            const float imag = 0.05f * (col + 1) - 0.02f * row;
            values[static_cast<size_t>(row * samples_per_pulse + col)] = Complex(real, imag);
        }
    }
    return values;
}

std::vector<Complex> make_test_waveform(int length) {
    std::vector<Complex> values(static_cast<size_t>(length));
    for (int index = 0; index < length; ++index) {
        values[static_cast<size_t>(index)] = Complex(1.0f - 0.1f * index, 0.05f * index);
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

    cusignal::core::HostArray<Complex> cpu_echo(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cusignal::core::HostArray<Complex> cpu_waveform(
        std::vector<size_t>{waveform_len});
    cpu_echo.from_host(echo);
    cpu_waveform.from_host(waveform);

    cusignal::core::DeviceArray<Complex> gpu_echo(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cusignal::core::DeviceArray<Complex> gpu_waveform(
        std::vector<size_t>{waveform_len});
    gpu_echo.to_device(echo);
    gpu_waveform.to_device(waveform);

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

    std::vector<Complex> cpu_out;
    cpu_padded.to_host(cpu_out);
    std::vector<Complex> gpu_out;
    gpu_padded.to_host(gpu_out);
    const double rmse = rmse_complex(cpu_out, gpu_out);
    const double rel = relative_error_complex(gpu_out, cpu_out);
    print_metric(
        "pulse_compression",
        summarize_vector(cpu_out),
        summarize_vector(gpu_out),
        rmse,
        rel,
        1e-3);
    expect(rmse < 1e-3, "pulse_compression GPU/CPU mismatch");
}

void test_pulse_doppler() {
    constexpr int num_pulses = 4;
    constexpr int samples_per_pulse = 6;
    constexpr int nfft = 8;
    const auto compressed = make_test_echo(num_pulses, samples_per_pulse);

    cusignal::core::HostArray<Complex> cpu_input(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    cpu_input.from_host(compressed);

    cusignal::core::DeviceArray<Complex> gpu_input(
        std::vector<size_t>{num_pulses, samples_per_pulse});
    gpu_input.to_device(compressed);

    auto cpu_default = cusignal::cpu::radartools::pulse_doppler(cpu_input);
    auto gpu_default = cusignal::gpu::radartools::pulse_doppler(gpu_input);
    expect(cpu_default.shape()[0] == static_cast<size_t>(num_pulses), "CPU pulse_doppler default nfft mismatch");
    expect(gpu_default.shape()[0] == static_cast<size_t>(num_pulses), "GPU pulse_doppler default nfft mismatch");

    auto cpu_windowed = cusignal::cpu::radartools::pulse_doppler(cpu_input, "hamming", nfft);
    auto gpu_windowed = cusignal::gpu::radartools::pulse_doppler(gpu_input, "hamming", nfft);
    expect(cpu_windowed.shape()[0] == static_cast<size_t>(nfft), "CPU pulse_doppler padded shape mismatch");
    expect(gpu_windowed.shape()[0] == static_cast<size_t>(nfft), "GPU pulse_doppler padded shape mismatch");

    std::vector<Complex> cpu_out;
    cpu_windowed.to_host(cpu_out);
    std::vector<Complex> gpu_out;
    gpu_windowed.to_host(gpu_out);
    const double rmse = rmse_complex(cpu_out, gpu_out);
    const double rel = relative_error_complex(gpu_out, cpu_out);
    print_metric(
        "pulse_doppler",
        summarize_vector(cpu_out),
        summarize_vector(gpu_out),
        rmse,
        rel,
        1e-3);
    expect(rmse < 1e-3, "pulse_doppler GPU/CPU mismatch");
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
    const double rmse_1d = rmse_real(cpu_threshold_host, gpu_threshold_host);
    const double rel_1d = relative_error_real(gpu_threshold_host, cpu_threshold_host);
    print_metric(
        "ca_cfar.threshold(1D)",
        summarize_vector(cpu_threshold_host),
        summarize_vector(gpu_threshold_host),
        rmse_1d,
        rel_1d,
        1e-6);
    expect(rmse_1d < 1e-6, "ca_cfar 1D threshold mismatch");
    expect(cpu_mask_host == gpu_mask_host, "ca_cfar 1D mask mismatch");
    print_exact_match_metric(
        "ca_cfar.mask(1D)",
        summarize_mask(cpu_mask_host),
        summarize_mask(gpu_mask_host));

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
    const double rmse = rmse_real(cpu_threshold_host, gpu_threshold_host);
    const double rel = relative_error_real(gpu_threshold_host, cpu_threshold_host);
    print_metric(
        "ca_cfar.threshold(2D)",
        summarize_vector(cpu_threshold_host),
        summarize_vector(gpu_threshold_host),
        rmse,
        rel,
        1e-6);
    expect(rmse < 1e-6, "ca_cfar 2D threshold mismatch");
    expect(cpu_mask_host == gpu_mask_host, "ca_cfar 2D mask mismatch");
    print_exact_match_metric(
        "ca_cfar.mask(2D)",
        summarize_mask(cpu_mask_host),
        summarize_mask(gpu_mask_host));
}

void test_ambgfun() {
    const auto waveform = make_test_waveform(4);

    cusignal::core::HostArray<Complex> cpu_waveform(std::vector<size_t>{waveform.size()});
    cpu_waveform.from_host(waveform);
    cusignal::core::DeviceArray<Complex> gpu_waveform(std::vector<size_t>{waveform.size()});
    gpu_waveform.to_device(waveform);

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

    std::vector<float> cpu_delay_host;
    std::vector<float> gpu_delay_host;
    cpu_delay.to_host(cpu_delay_host);
    gpu_delay.to_host(gpu_delay_host);
    print_metric(
        "ambgfun.delay",
        summarize_vector(cpu_delay_host),
        summarize_vector(gpu_delay_host),
        rmse_real(cpu_delay_host, gpu_delay_host),
        relative_error_real(gpu_delay_host, cpu_delay_host),
        1e-5);

    std::vector<float> cpu_doppler_host;
    std::vector<float> gpu_doppler_host;
    cpu_doppler.to_host(cpu_doppler_host);
    gpu_doppler.to_host(gpu_doppler_host);
    print_metric(
        "ambgfun.doppler",
        summarize_vector(cpu_doppler_host),
        summarize_vector(gpu_doppler_host),
        rmse_real(cpu_doppler_host, gpu_doppler_host),
        relative_error_real(gpu_doppler_host, cpu_doppler_host),
        1e-5);

    std::vector<float> cpu_2d_host;
    std::vector<float> gpu_2d_host;
    cpu_2d.to_host(cpu_2d_host);
    gpu_2d.to_host(gpu_2d_host);
    const double rmse = rmse_real(cpu_2d_host, gpu_2d_host);
    const double rel = relative_error_real(gpu_2d_host, cpu_2d_host);
    print_metric(
        "ambgfun.2d",
        summarize_vector(cpu_2d_host),
        summarize_vector(gpu_2d_host),
        rmse,
        rel,
        1e-5);
    expect(rmse < 1e-5, "ambgfun 2d mismatch");
}

}  // namespace

int main() {
    try {
        std::cout << "================ 任务一算子一致性检查 ================" << std::endl;
        print_error_table_header("一、GPU 与 CPU 结果对比摘要");

        test_pulse_compression();
        std::cout << "[通过] pulse_compression" << std::endl;
        test_pulse_doppler();
        std::cout << "[通过] pulse_doppler" << std::endl;
        test_ca_cfar();
        std::cout << "[通过] ca_cfar" << std::endl;
        test_ambgfun();
        std::cout << "[通过] ambgfun" << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "[失败] " << error.what() << std::endl;
        return 1;
    }

    std::cout << "======================================================" << std::endl;
    std::cout << "任务一算子一致性检查全部通过。" << std::endl;
    return 0;
}
