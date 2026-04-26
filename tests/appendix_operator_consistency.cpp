#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"
#include "cusignal/core/host_array.h"
#include "cusignal/cpu/bsplines_cpu.h"
#include "cusignal/cpu/correlate_cpu.h"
#include "cusignal/cpu/filter_design_cpu.h"
#include "cusignal/cpu/filtering_cpu.h"
#include "cusignal/cpu/peak_finding_cpu.h"
#include "cusignal/cpu/spectral_cpu.h"
#include "cusignal/cpu/waveforms_cpu.h"
#include "cusignal/cpu/wavelets_cpu.h"
#include "cusignal/cpu/windows_cpu.h"
#include "cusignal/gpu/bsplines.h"
#include "cusignal/gpu/correlate.h"
#include "cusignal/gpu/filter_design.h"
#include "cusignal/gpu/filtering.h"
#include "cusignal/gpu/peak_finding.h"
#include "cusignal/gpu/spectral.h"
#include "cusignal/gpu/waveforms.h"
#include "cusignal/gpu/wavelets.h"
#include "cusignal/gpu/windows.h"

namespace {

using CpuComplex = cusignal::core::Complex64;
using GpuComplex = cusignal::core::Complex64;
int g_report_row = 1;
int g_check_total = 0;
int g_check_passed = 0;

struct ModuleTiming {
    std::string module;
    double elapsed_ms;
    bool passed;
};

std::vector<ModuleTiming> g_module_timings;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Func>
void expect_throw(Func&& fn, const std::string& message) {
    bool thrown = false;
    try {
        fn();
    } catch (const std::exception&) {
        thrown = true;
    }
    expect(thrown, message);
}

template <typename T>
cusignal::core::HostArray<T> host_array(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> host_array_2d(const std::vector<T>& values, size_t rows, size_t cols) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{rows, cols});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> device_array(const std::vector<T>& values) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> device_array_2d(const std::vector<T>& values, size_t rows, size_t cols) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{rows, cols});
    out.to_device(values);
    return out;
}

cusignal::core::DeviceArray<GpuComplex> device_complex_array(const std::vector<CpuComplex>& values) {
    std::vector<GpuComplex> converted(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        converted[i] = GpuComplex(values[i].real(), values[i].imag());
    }
    return device_array(converted);
}

template <typename T>
std::vector<T> to_vector(const cusignal::core::HostArray<T>& array) {
    std::vector<T> out;
    array.to_host(out);
    return out;
}

template <typename T>
std::vector<T> to_vector(const cusignal::core::DeviceArray<T>& array) {
    std::vector<T> out(array.size());
    array.to_host(out);
    return out;
}

std::vector<float> signal_vector(size_t n = 64) {
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i) {
        const float t = static_cast<float>(i);
        values[i] = std::sin(0.17f * t) + 0.35f * std::cos(0.43f * t) + 0.01f * t;
    }
    return values;
}

double rmse_real(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "real rmse size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(std::max<size_t>(lhs.size(), 1)));
}

double rmse_int(const std::vector<int>& lhs, const std::vector<int>& rhs) {
    expect(lhs.size() == rhs.size(), "int rmse size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff = static_cast<double>(lhs[i] - rhs[i]);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(std::max<size_t>(lhs.size(), 1)));
}

double rmse_complex(const std::vector<CpuComplex>& lhs, const std::vector<GpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "complex rmse size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff_r = static_cast<double>(lhs[i].real()) - static_cast<double>(rhs[i].real());
        const double diff_i = static_cast<double>(lhs[i].imag()) - static_cast<double>(rhs[i].imag());
        accum += diff_r * diff_r + diff_i * diff_i;
    }
    return std::sqrt(accum / static_cast<double>(std::max<size_t>(lhs.size(), 1)));
}

double rmse_complex_cpu(const std::vector<CpuComplex>& lhs, const std::vector<CpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "cpu complex rmse size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff_r = static_cast<double>(lhs[i].real()) - static_cast<double>(rhs[i].real());
        const double diff_i = static_cast<double>(lhs[i].imag()) - static_cast<double>(rhs[i].imag());
        accum += diff_r * diff_r + diff_i * diff_i;
    }
    return std::sqrt(accum / static_cast<double>(std::max<size_t>(lhs.size(), 1)));
}

double rmse_wrapped_phase(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "wrapped phase rmse size mismatch");
    constexpr double two_pi = 2.0 * M_PI;
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        double diff = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        diff = std::remainder(diff, two_pi);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(std::max<size_t>(lhs.size(), 1)));
}

void check_shape(
    const std::vector<size_t>& cpu_shape,
    const std::vector<size_t>& gpu_shape,
    const std::string& label) {
    expect(cpu_shape == gpu_shape, label + " shape mismatch");
}

std::string format_metric(double value) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(8) << value;
    return oss.str();
}

std::string module_name_from_label(const std::string& label) {
    const auto pos = label.find("::");
    if (pos == std::string::npos) {
        return "appendix";
    }
    return label.substr(0, pos);
}

void print_check_row(
    const std::string& module,
    const std::string& label,
    const std::string& metric,
    const std::string& threshold,
    bool passed,
    const std::string& note = "-") {
    ++g_check_total;
    if (passed) {
        ++g_check_passed;
    }
    std::cout << "| " << g_report_row++
              << " | " << module
              << " | " << label
              << " | " << metric
              << " | " << threshold
              << " | " << (passed ? "通过" : "未通过")
              << " | " << note
              << " |" << std::endl;
}

void check_real(
    const std::string& label,
    const cusignal::core::HostArray<float>& cpu,
    const cusignal::core::DeviceArray<float>& gpu,
    double tolerance = 1e-5) {
    check_shape(cpu.shape(), gpu.shape(), label);
    const double rmse = rmse_real(to_vector(cpu), to_vector(gpu));
    const bool passed = rmse <= tolerance;
    print_check_row(
        module_name_from_label(label),
        label,
        "RMSE=" + format_metric(rmse),
        "≤ " + format_metric(tolerance),
        passed);
    expect(passed, label + " mismatch, rmse=" + std::to_string(rmse));
}

void check_wrapped_phase(
    const std::string& label,
    const cusignal::core::HostArray<float>& cpu,
    const cusignal::core::DeviceArray<float>& gpu,
    double tolerance = 1e-4) {
    check_shape(cpu.shape(), gpu.shape(), label);
    const double rmse = rmse_wrapped_phase(to_vector(cpu), to_vector(gpu));
    const bool passed = rmse <= tolerance;
    print_check_row(
        module_name_from_label(label),
        label,
        "wrapped_RMSE=" + format_metric(rmse),
        "≤ " + format_metric(tolerance),
        passed);
    expect(passed, label + " mismatch, wrapped_rmse=" + std::to_string(rmse));
}

void check_int(
    const std::string& label,
    const cusignal::core::HostArray<int>& cpu,
    const cusignal::core::DeviceArray<int>& gpu,
    double tolerance = 0.0) {
    check_shape(cpu.shape(), gpu.shape(), label);
    const double rmse = rmse_int(to_vector(cpu), to_vector(gpu));
    const bool passed = rmse <= tolerance;
    print_check_row(
        module_name_from_label(label),
        label,
        "RMSE=" + format_metric(rmse),
        "≤ " + format_metric(tolerance),
        passed);
    expect(passed, label + " mismatch, rmse=" + std::to_string(rmse));
}

void check_complex(
    const std::string& label,
    const cusignal::core::HostArray<CpuComplex>& cpu,
    const cusignal::core::DeviceArray<GpuComplex>& gpu,
    double tolerance = 1e-4) {
    check_shape(cpu.shape(), gpu.shape(), label);
    const double rmse = rmse_complex(to_vector(cpu), to_vector(gpu));
    const bool passed = rmse <= tolerance;
    print_check_row(
        module_name_from_label(label),
        label,
        "RMSE=" + format_metric(rmse),
        "≤ " + format_metric(tolerance),
        passed);
    expect(passed, label + " mismatch, rmse=" + std::to_string(rmse));
}

void check_scalar(const std::string& label, float cpu, float gpu, double tolerance = 1e-5) {
    const double diff = std::fabs(static_cast<double>(cpu) - static_cast<double>(gpu));
    const bool passed = diff <= tolerance;
    print_check_row(
        module_name_from_label(label),
        label,
        "abs_diff=" + format_metric(diff),
        "≤ " + format_metric(tolerance),
        passed);
    expect(passed, label + " mismatch, diff=" + std::to_string(diff));
}

void print_summary_header(const std::string& title) {
    g_report_row = 1;
    g_check_total = 0;
    g_check_passed = 0;
    g_module_timings.clear();
    std::cout << "\n" << title << std::endl;
    std::cout << "说明：本程序用于验证附录已实现但未进入主链路的算子，重点检查 CPU/GPU 一致性与异常输入保护。" << std::endl;
    std::cout << "| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |" << std::endl;
    std::cout << "|---:|---|---|---:|---|---|---|" << std::endl;
}

template <typename Func>
bool run_module(
    const std::string& module,
    Func&& fn) {
    const int checks_before = g_check_total;
    const auto start = std::chrono::steady_clock::now();
    try {
        fn();
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        g_module_timings.push_back({module, elapsed_ms, true});
        return true;
    } catch (const std::exception& ex) {
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        if (g_check_total == checks_before) {
            print_check_row(
                module,
                module + "::module_execution",
                "-",
                "-",
                false,
                ex.what());
        }
        g_module_timings.push_back({module, elapsed_ms, false});
        return false;
    }
}

void print_timing_summary() {
    double total_ms = 0.0;
    std::cout << "\n二、附录算子模块耗时统计" << std::endl;
    std::cout << "| 模块 | 耗时(ms) | 结果 |" << std::endl;
    std::cout << "|---|---:|---|" << std::endl;
    for (const auto& item : g_module_timings) {
        total_ms += item.elapsed_ms;
        std::cout << "| " << item.module
                  << " | " << std::scientific << std::setprecision(8) << item.elapsed_ms
                  << " | " << (item.passed ? "通过" : "未通过")
                  << " |" << std::endl;
    }
    std::cout << "| total | " << std::scientific << std::setprecision(8) << total_ms
              << " | - |" << std::endl;
}

template <typename Func>
void check_throws(const std::string& label, Func&& fn, const std::string& message) {
    bool thrown = false;
    try {
        fn();
    } catch (const std::exception&) {
        thrown = true;
    }
    print_check_row(
        "invalid_argument_guards",
        label,
        thrown ? "已抛出异常" : "未抛出异常",
        "必须抛出异常",
        thrown);
    expect(thrown, message);
}

void test_filtering_appendix() {
    const auto x = signal_vector();
    const std::vector<float> taps{0.10f, 0.25f, 0.30f, 0.25f, 0.10f};
    const std::vector<float> a{1.0f, -0.22f, 0.08f};

    check_real(
        "filtering::lfilter_zi",
        cusignal::cpu::filtering::lfilter_zi(host_array(taps), host_array(a)),
        cusignal::gpu::filtering::lfilter_zi(device_array(taps), device_array(a)));

    check_real(
        "filtering::firfilter2",
        cusignal::cpu::filtering::firfilter2(host_array(taps), host_array(x)),
        cusignal::gpu::filtering::firfilter2(device_array(taps), device_array(x)),
        1e-4);

    const auto zi = host_array(std::vector<float>(taps.size() - 1, 0.05f));
    const auto gpu_zi = device_array(std::vector<float>(taps.size() - 1, 0.05f));
    auto [cpu_fir_zi, cpu_fir_zf] = cusignal::cpu::filtering::firfilter(host_array(taps), host_array(x), zi);
    auto [gpu_fir_zi, gpu_fir_zf] = cusignal::gpu::filtering::firfilter(device_array(taps), device_array(x), gpu_zi);
    check_real("filtering::firfilter(zi).out", cpu_fir_zi, gpu_fir_zi, 1e-4);
    check_real("filtering::firfilter(zi).zf", cpu_fir_zf, gpu_fir_zf, 1e-4);

    check_complex(
        "filtering::freq_shift(real)",
        cusignal::cpu::filtering::freq_shift(host_array(x), 5.0f, 128.0f),
        cusignal::gpu::filtering::freq_shift(device_array(x), 5.0f, 128.0f),
        1e-5);

    std::vector<CpuComplex> complex_x(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        complex_x[i] = CpuComplex(x[i], 0.2f * x[(i + 3) % x.size()]);
    }
    check_complex(
        "filtering::freq_shift(complex)",
        cusignal::cpu::filtering::freq_shift(host_array(complex_x), 7.0f, 128.0f),
        cusignal::gpu::filtering::freq_shift(device_complex_array(complex_x), 7.0f, 128.0f),
        1e-5);

    check_real(
        "filtering::wiener",
        cusignal::cpu::filtering::wiener(host_array(x), 5),
        cusignal::gpu::filtering::wiener(device_array(x), 5),
        2e-3);

    check_real(
        "filtering::detrend(bp)",
        cusignal::cpu::filtering::detrend(host_array(x), -1, "linear", 24),
        cusignal::gpu::filtering::detrend(device_array(x), -1, "linear", 24),
        1e-5);

    const std::vector<float> matrix{
        0.1f, 0.4f, 0.7f, 0.9f, 0.6f, 0.3f, 0.0f, -0.2f,
        0.2f, 0.1f, -0.1f, -0.4f, -0.6f, -0.2f, 0.3f, 0.5f,
        0.0f, 0.3f, 0.6f, 0.4f, 0.2f, -0.1f, -0.3f, -0.5f,
        0.5f, 0.7f, 0.4f, 0.1f, -0.2f, -0.4f, -0.1f, 0.2f,
    };
    check_complex(
        "filtering::hilbert2",
        cusignal::cpu::filtering::hilbert2(host_array_2d(matrix, 4, 8)),
        cusignal::gpu::filtering::hilbert2(device_array_2d(matrix, 4, 8)),
        1e-4);

    check_real(
        "filtering::upfirdn(reflect)",
        cusignal::cpu::filtering::upfirdn(host_array(taps), host_array(x), 3, 2, -1, "reflect"),
        cusignal::gpu::filtering::upfirdn(device_array(taps), device_array(x), 3, 2, -1, "reflect"),
        1e-5);

    check_real(
        "filtering::resample_poly(line)",
        cusignal::cpu::filtering::resample_poly(host_array(x), 3, 2, 0, "hann", "line"),
        cusignal::gpu::filtering::resample_poly(device_array(x), 3, 2, 0, "hann", "line"),
        1e-5);

    check_real(
        "filtering::decimate",
        cusignal::cpu::filtering::decimate(host_array(x), 3, -1, "fir"),
        cusignal::gpu::filtering::decimate(device_array(x), 3, -1, "fir"),
        1e-5);

    const std::vector<float> sos{
        1.0f, 0.2f, 0.05f, 1.0f, -0.25f, 0.08f,
        0.9f, -0.1f, 0.02f, 1.0f, 0.18f, 0.04f,
    };
    check_real(
        "filtering::sosfilt",
        cusignal::cpu::filtering::sosfilt(host_array_2d(sos, 2, 6), host_array(x)),
        cusignal::gpu::filtering::sosfilt(device_array_2d(sos, 2, 6), device_array(x)),
        1e-5);

    const auto sos_zi = host_array_2d(std::vector<float>{0.1f, -0.02f, 0.04f, 0.03f}, 2, 2);
    const auto gpu_sos_zi = device_array_2d(std::vector<float>{0.1f, -0.02f, 0.04f, 0.03f}, 2, 2);
    auto [cpu_sos_zi_out, cpu_sos_zf] =
        cusignal::cpu::filtering::sosfilt(host_array_2d(sos, 2, 6), host_array(x), sos_zi);
    auto [gpu_sos_zi_out, gpu_sos_zf] =
        cusignal::gpu::filtering::sosfilt(device_array_2d(sos, 2, 6), device_array(x), gpu_sos_zi);
    check_real("filtering::sosfilt(zi).out", cpu_sos_zi_out, gpu_sos_zi_out, 1e-5);
    check_real("filtering::sosfilt(zi).zf", cpu_sos_zf, gpu_sos_zf, 1e-5);

    const std::vector<float> channel_taps{
        0.05f, 0.10f, 0.15f, 0.20f,
        0.20f, 0.15f, 0.10f, 0.05f,
        -0.03f, -0.02f, 0.02f, 0.03f,
        0.01f, -0.01f, 0.01f, -0.01f,
    };
    check_complex(
        "filtering::channelize_poly",
        cusignal::cpu::filtering::channelize_poly(host_array(x), host_array(channel_taps), 4),
        cusignal::gpu::filtering::channelize_poly(device_array(x), device_array(channel_taps), 4),
        1e-4);
}

void test_bsplines_appendix() {
    const std::vector<float> x{-2.0f, -1.25f, -0.5f, 0.0f, 0.5f, 1.25f, 2.0f};
    check_real(
        "bsplines::cubic",
        cusignal::cpu::bsplines::cubic(host_array(x)),
        cusignal::gpu::bsplines::cubic(device_array(x)),
        1e-6);
    check_real(
        "bsplines::quadratic",
        cusignal::cpu::bsplines::quadratic(host_array(x)),
        cusignal::gpu::bsplines::quadratic(device_array(x)),
        1e-6);
    check_real(
        "bsplines::gauss_spline",
        cusignal::cpu::bsplines::gauss_spline(host_array(x), 4),
        cusignal::gpu::bsplines::gauss_spline(device_array(x), 4),
        1e-6);
}

void test_filter_design_appendix() {
    const std::vector<float> freq{0.0f, 0.18f, 0.32f, 1.0f};
    const std::vector<float> gain{1.0f, 1.0f, 0.0f, 0.0f};
    check_real(
        "filter_design::firwin2",
        cusignal::cpu::filter_design::firwin2(17, freq, gain, 65, "hann", 1.0f, false, 2.0f),
        cusignal::gpu::filter_design::firwin2(17, freq, gain, 65, "hann", 1.0f, false, 2.0f),
        1e-4);
}

void test_waveforms_appendix() {
    check_real(
        "waveforms::linspace",
        cusignal::cpu::waveforms::linspace(-1.0f, 1.0f, 9, true),
        cusignal::gpu::waveforms::linspace(-1.0f, 1.0f, 9, true),
        1e-6);

    auto cpu_t = cusignal::cpu::waveforms::linspace(0.0f, 1.0f, 16, false);
    auto gpu_t = cusignal::gpu::waveforms::linspace(0.0f, 1.0f, 16, false);
    check_real(
        "waveforms::sawtooth",
        cusignal::cpu::waveforms::sawtooth(cpu_t, 0.5f),
        cusignal::gpu::waveforms::sawtooth(gpu_t, 0.5f),
        1e-6);
    check_real(
        "waveforms::unit_pulse",
        cusignal::cpu::waveforms::unit_pulse(16, 5),
        cusignal::gpu::waveforms::unit_pulse(16, 5),
        1e-6);
}

void test_peak_finding_appendix() {
    const std::vector<float> x{0.0f, 2.0f, 1.0f, -1.0f, 0.5f, 3.0f, 0.2f, -0.8f, 0.1f};
    check_int(
        "peak_finding::argrelmin",
        cusignal::cpu::peak_finding::argrelmin(host_array(x), 0, 1, "clip"),
        cusignal::gpu::peak_finding::argrelmin(device_array(x), 0, 1, "clip"));
    check_int(
        "peak_finding::argrelmax",
        cusignal::cpu::peak_finding::argrelmax(host_array(x), 0, 1, "clip"),
        cusignal::gpu::peak_finding::argrelmax(device_array(x), 0, 1, "clip"));
}

void test_windows_appendix() {
    check_real("windows::blackman", cusignal::cpu::windows::blackman(16), cusignal::gpu::windows::blackman(16), 1e-6);
    check_real("windows::general_cosine", cusignal::cpu::windows::general_cosine(16, {0.5f, -0.5f}), cusignal::gpu::windows::general_cosine(16, {0.5f, -0.5f}), 1e-6);
    check_real("windows::general_gaussian", cusignal::cpu::windows::general_gaussian(16, 1.5f, 2.0f), cusignal::gpu::windows::general_gaussian(16, 1.5f, 2.0f), 1e-6);
    check_real("windows::hanning", cusignal::cpu::windows::hanning(16), cusignal::gpu::windows::hanning(16), 1e-6);
    check_real("windows::kaiser", cusignal::cpu::windows::kaiser(16, 5.0f), cusignal::gpu::windows::kaiser(16, 5.0f), 1e-6);
    check_real("windows::parzen", cusignal::cpu::windows::parzen(16), cusignal::gpu::windows::parzen(16), 1e-6);
    check_real("windows::taylor", cusignal::cpu::windows::taylor(16, 4, 30.0f), cusignal::gpu::windows::taylor(16, 4, 30.0f), 1e-5);
    check_real("windows::triang", cusignal::cpu::windows::triang(16), cusignal::gpu::windows::triang(16), 1e-6);
}

void test_correlate_appendix() {
    const std::vector<float> x{1.0f, 2.0f, -1.0f, 0.5f, 3.0f, -0.25f};
    const std::vector<float> y{0.5f, -1.0f, 0.75f};
    check_real(
        "correlate::correlate(method=fft)",
        cusignal::cpu::correlate::correlate(host_array(x), host_array(y), "same", "fft"),
        cusignal::gpu::correlate::correlate(device_array(x), device_array(y), "same", "fft"),
        1e-4);

    check_int(
        "correlate::correlation_lags",
        cusignal::cpu::correlate::correlation_lags(static_cast<int>(x.size()), static_cast<int>(y.size()), "same"),
        cusignal::gpu::correlate::correlation_lags(static_cast<int>(x.size()), static_cast<int>(y.size()), "same"));

    const std::vector<float> in1{
        1.0f, 2.0f, 0.0f,
        -1.0f, 0.5f, 3.0f,
        2.0f, -0.5f, 1.0f,
    };
    const std::vector<float> in2{
        1.0f, -0.5f,
        0.25f, 0.75f,
    };
    for (const std::string& boundary : {"fill", "symm", "wrap"}) {
        check_real(
            "correlate::correlate2d(" + boundary + ")",
            cusignal::cpu::correlate::correlate2d(host_array_2d(in1, 3, 3), host_array_2d(in2, 2, 2), "same", boundary, 0.2f),
            cusignal::gpu::correlate::correlate2d(device_array_2d(in1, 3, 3), device_array_2d(in2, 2, 2), "same", boundary, 0.2f),
            1e-5);
    }
}

void test_spectral_appendix() {
    const auto x = signal_vector();
    std::vector<float> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = 0.8f * x[i] + 0.2f * std::sin(0.31f * static_cast<float>(i));
    }

    auto [cpu_stft_freqs, cpu_stft_times, cpu_zxx] =
        cusignal::cpu::spectral::stft(host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true);
    auto [gpu_stft_freqs, gpu_stft_times, gpu_zxx] =
        cusignal::gpu::spectral::stft(device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true);
    check_real("spectral::stft.freqs", cpu_stft_freqs, gpu_stft_freqs, 1e-6);
    check_real("spectral::stft.times", cpu_stft_times, gpu_stft_times, 1e-6);
    check_complex("spectral::stft.matrix", cpu_zxx, gpu_zxx, 1e-4);

    auto [cpu_csd_freqs, cpu_csd_vals] =
        cusignal::cpu::spectral::csd(host_array(x), host_array(y), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "median");
    auto [gpu_csd_freqs, gpu_csd_vals] =
        cusignal::gpu::spectral::csd(device_array(x), device_array(y), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "median");
    check_real("spectral::csd.freqs", cpu_csd_freqs, gpu_csd_freqs, 1e-6);
    check_complex("spectral::csd.values", cpu_csd_vals, gpu_csd_vals, 1e-4);

    auto [cpu_istft_t, cpu_istft_x] =
        cusignal::cpu::spectral::istft(cpu_zxx, 64.0f, "hann", 16, 8, 16, true, true);
    auto [gpu_istft_t, gpu_istft_x] =
        cusignal::gpu::spectral::istft(gpu_zxx, 64.0f, "hann", 16, 8, 16, true, true);
    check_real("spectral::istft.times", cpu_istft_t, gpu_istft_t, 1e-6);
    check_real("spectral::istft.signal", cpu_istft_x, gpu_istft_x, 1e-4);

    auto [cpu_phase_freqs, cpu_phase_times, cpu_phase_variant] =
        cusignal::cpu::spectral::spectrogram(host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "phase");
    auto [gpu_phase_freqs, gpu_phase_times, gpu_phase_variant] =
        cusignal::gpu::spectral::spectrogram(device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "phase");
    check_real("spectral::spectrogram(phase).freqs", cpu_phase_freqs, gpu_phase_freqs, 1e-6);
    check_real("spectral::spectrogram(phase).times", cpu_phase_times, gpu_phase_times, 1e-6);
    check_wrapped_phase(
        "spectral::spectrogram(phase).matrix",
        std::get<cusignal::core::HostArray<float>>(cpu_phase_variant),
        std::get<cusignal::core::DeviceArray<float>>(gpu_phase_variant),
        1e-4);

    auto [cpu_complex_freqs, cpu_complex_times, cpu_complex_variant] =
        cusignal::cpu::spectral::spectrogram(host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "complex");
    auto [gpu_complex_freqs, gpu_complex_times, gpu_complex_variant] =
        cusignal::gpu::spectral::spectrogram(device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "complex");
    check_real("spectral::spectrogram(complex).freqs", cpu_complex_freqs, gpu_complex_freqs, 1e-6);
    check_real("spectral::spectrogram(complex).times", cpu_complex_times, gpu_complex_times, 1e-6);
    check_complex(
        "spectral::spectrogram(complex).matrix",
        std::get<cusignal::core::HostArray<CpuComplex>>(cpu_complex_variant),
        std::get<cusignal::core::DeviceArray<GpuComplex>>(gpu_complex_variant),
        1e-4);

    std::vector<float> sample_x{0.0f, 0.2f, 0.7f, 1.3f, 2.0f, 3.1f};
    std::vector<float> sample_y{0.1f, 0.4f, -0.2f, 0.5f, -0.1f, 0.3f};
    std::vector<float> freqs{0.5f, 1.0f, 1.5f, 2.0f};
    check_real(
        "spectral::lombscargle",
        cusignal::cpu::spectral::lombscargle(host_array(sample_x), host_array(sample_y), host_array(freqs), true, true),
        cusignal::gpu::spectral::lombscargle(device_array(sample_x), device_array(sample_y), device_array(freqs), true, true),
        1e-4);

    auto [cpu_strength, cpu_phase] = cusignal::cpu::spectral::vectorstrength(host_array(sample_x), 1.0f);
    auto [gpu_strength, gpu_phase] = cusignal::gpu::spectral::vectorstrength(device_array(sample_x), 1.0f);
    check_scalar("spectral::vectorstrength.strength", cpu_strength, gpu_strength, 1e-5);
    check_scalar("spectral::vectorstrength.phase", cpu_phase, gpu_phase, 1e-5);
}

void test_wavelets_appendix() {
    const std::vector<float> hk{1.0f, 2.0f, -1.0f, 0.5f, -0.25f};
    check_real(
        "wavelets::qmoflet",
        cusignal::cpu::wavelets::qmoflet(host_array(hk)),
        cusignal::gpu::wavelets::qmoflet(device_array(hk)),
        1e-6);

    check_real(
        "wavelets::cwtlet",
        cusignal::cpu::wavelets::cwtlet(33),
        cusignal::gpu::wavelets::cwtlet(33),
        1e-6);

    const auto cwtlet = to_vector(cusignal::cpu::wavelets::cwtlet(33));
    const float sum = std::accumulate(cwtlet.begin(), cwtlet.end(), 0.0f);
    const bool zero_mean_passed = std::fabs(sum) < 1e-3f;
    print_check_row(
        "wavelets",
        "wavelets::cwtlet.zero_mean",
        "|sum|=" + format_metric(std::fabs(sum)),
        "< 0.00100000",
        zero_mean_passed);
    expect(zero_mean_passed, "wavelets::cwtlet zero-mean check failed");
}

void test_appendix_invalid_arguments() {
    check_throws(
        "filtering::wiener.invalid_window",
        []() { (void)cusignal::cpu::filtering::wiener(host_array(std::vector<float>{1.0f, 2.0f}), 2); },
        "cpu wiener must reject even window");
    check_throws(
        "filtering::wiener.gpu_invalid_window",
        []() { (void)cusignal::gpu::filtering::wiener(device_array(std::vector<float>{1.0f, 2.0f}), 2); },
        "gpu wiener must reject even window");
    check_throws(
        "filtering::upfirdn.invalid_up",
        []() { (void)cusignal::cpu::filtering::upfirdn(host_array(std::vector<float>{1.0f}), host_array(std::vector<float>{1.0f}), 0, 1); },
        "cpu upfirdn must reject up <= 0");
    check_throws(
        "filtering::upfirdn.gpu_invalid_up",
        []() { (void)cusignal::gpu::filtering::upfirdn(device_array(std::vector<float>{1.0f}), device_array(std::vector<float>{1.0f}), 0, 1); },
        "gpu upfirdn must reject up <= 0");
    check_throws(
        "filtering::channelize_poly.invalid_filter_length",
        []() { (void)cusignal::cpu::filtering::channelize_poly(host_array(std::vector<float>{1.0f}), host_array(std::vector<float>{1.0f, 2.0f, 3.0f}), 2); },
        "cpu channelize_poly must reject non-divisible filter length");
    check_throws(
        "filtering::channelize_poly.gpu_invalid_filter_length",
        []() { (void)cusignal::gpu::filtering::channelize_poly(device_array(std::vector<float>{1.0f}), device_array(std::vector<float>{1.0f, 2.0f, 3.0f}), 2); },
        "gpu channelize_poly must reject non-divisible filter length");
    check_throws(
        "spectral::vectorstrength.invalid_period",
        []() { (void)cusignal::cpu::spectral::vectorstrength(host_array(std::vector<float>{0.0f}), 0.0f); },
        "cpu vectorstrength must reject period <= 0");
    check_throws(
        "spectral::vectorstrength.gpu_invalid_period",
        []() { (void)cusignal::gpu::spectral::vectorstrength(device_array(std::vector<float>{0.0f}), 0.0f); },
        "gpu vectorstrength must reject period <= 0");
    check_throws(
        "wavelets::cwtlet.invalid_length",
        []() { (void)cusignal::cpu::wavelets::cwtlet(0); },
        "cpu cwtlet must reject non-positive length");
    check_throws(
        "wavelets::cwtlet.gpu_invalid_length",
        []() { (void)cusignal::gpu::wavelets::cwtlet(0); },
        "gpu cwtlet must reject non-positive length");
}

}  // namespace

int main() {
    std::cout << "================ 附录算子一致性检查 ================" << std::endl;
    print_summary_header("一、附录算子检查摘要");

    run_module(
        "appendix_filtering",
        test_filtering_appendix);

    run_module(
        "appendix_bsplines",
        test_bsplines_appendix);

    run_module(
        "appendix_filter_design",
        test_filter_design_appendix);

    run_module(
        "appendix_correlate",
        test_correlate_appendix);

    run_module(
        "appendix_spectral",
        test_spectral_appendix);

    run_module(
        "appendix_wavelets",
        test_wavelets_appendix);

    run_module(
        "appendix_waveforms",
        test_waveforms_appendix);

    run_module(
        "appendix_peak_finding",
        test_peak_finding_appendix);

    run_module(
        "appendix_windows",
        test_windows_appendix);

    run_module(
        "appendix_invalid_argument_guards",
        test_appendix_invalid_arguments);

    print_timing_summary();

    std::cout << "======================================================" << std::endl;
    std::cout << "检查项通过情况: " << g_check_passed << "/" << g_check_total << std::endl;
    if (g_check_passed == g_check_total) {
        std::cout << "附录算子一致性检查全部通过。" << std::endl;
        return 0;
    }

    std::cout.flush();
    std::cerr << "[失败] 附录算子一致性检查存在未通过检查项。" << std::endl;
    return 1;
}
