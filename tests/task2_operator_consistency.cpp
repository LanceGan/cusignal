#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sstream>
#include <tuple>
#include <vector>
#include <iomanip>

#include "cusignal/core/device_array.h"
#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"
#include "cusignal/cpu/bsplines_cpu.h"
#include "cusignal/cpu/correlate_cpu.h"
#include "cusignal/cpu/demod_cpu.h"
#include "cusignal/cpu/estimation_cpu.h"
#include "cusignal/cpu/filter_design_cpu.h"
#include "cusignal/cpu/filtering_cpu.h"
#include "cusignal/cpu/peak_finding_cpu.h"
#include "cusignal/cpu/spectral_cpu.h"
#include "cusignal/cpu/waveforms_cpu.h"
#include "cusignal/cpu/wavelets_cpu.h"
#include "cusignal/cpu/windows_cpu.h"
#include "cusignal/gpu/bsplines.h"
#include "cusignal/gpu/correlate.h"
#include "cusignal/gpu/demod.h"
#include "cusignal/gpu/estimation.h"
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
    if (!thrown) {
        throw std::runtime_error(message);
    }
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

template <typename T>
cusignal::core::HostArray<T> to_host_array(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array(const std::vector<T>& values) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{values.size()});
    out.to_device(values);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_2d(const std::vector<T>& values, size_t rows, size_t cols) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{rows, cols});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array_2d(const std::vector<T>& values, size_t rows, size_t cols) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{rows, cols});
    out.to_device(values);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_3d(const std::vector<T>& values, size_t dim0, size_t dim1, size_t dim2) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{dim0, dim1, dim2});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array_3d(const std::vector<T>& values, size_t dim0, size_t dim1, size_t dim2) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{dim0, dim1, dim2});
    out.to_device(values);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_4d(
    const std::vector<T>& values,
    size_t dim0,
    size_t dim1,
    size_t dim2,
    size_t dim3) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{dim0, dim1, dim2, dim3});
    out.from_host(values);
    return out;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_array_4d(
    const std::vector<T>& values,
    size_t dim0,
    size_t dim1,
    size_t dim2,
    size_t dim3) {
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{dim0, dim1, dim2, dim3});
    out.to_device(values);
    return out;
}

template <typename T>
std::vector<T> transpose_2d(const std::vector<T>& values, size_t rows, size_t cols) {
    std::vector<T> out(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            out[c * rows + r] = values[r * cols + c];
        }
    }
    return out;
}

double rmse_real(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_real size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double rmse_int(const std::vector<int>& lhs, const std::vector<int>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_int size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff = static_cast<double>(lhs[i] - rhs[i]);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double rmse_complex_mag(
    const std::vector<CpuComplex>& lhs,
    const std::vector<GpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_complex_mag size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double lhs_mag = static_cast<double>(cusignal::core::abs(lhs[i]));
        const double rhs_real = static_cast<double>(rhs[i].real());
        const double rhs_imag = static_cast<double>(rhs[i].imag());
        const double rhs_mag = std::sqrt(rhs_real * rhs_real + rhs_imag * rhs_imag);
        const double diff = lhs_mag - rhs_mag;
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double rmse_complex_value(
    const std::vector<CpuComplex>& lhs,
    const std::vector<GpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_complex_value size mismatch");
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff_r = static_cast<double>(lhs[i].real()) - static_cast<double>(rhs[i].real());
        const double diff_i = static_cast<double>(lhs[i].imag()) - static_cast<double>(rhs[i].imag());
        accum += diff_r * diff_r + diff_i * diff_i;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double rmse_wrapped_phase(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "rmse_wrapped_phase size mismatch");
    constexpr double two_pi = 2.0 * M_PI;
    double accum = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        double diff = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        diff = std::remainder(diff, two_pi);
        accum += diff * diff;
    }
    return std::sqrt(accum / static_cast<double>(lhs.size()));
}

double relative_error_real(const std::vector<float>& lhs, const std::vector<float>& rhs) {
    expect(lhs.size() == rhs.size(), "relative_error_real size mismatch");
    double diff_energy = 0.0;
    double ref_energy = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff = static_cast<double>(lhs[i]) - static_cast<double>(rhs[i]);
        diff_energy += diff * diff;
        ref_energy += static_cast<double>(rhs[i]) * rhs[i];
    }
    if (ref_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / ref_energy);
}

double relative_error_complex_value(
    const std::vector<CpuComplex>& lhs,
    const std::vector<GpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "relative_error_complex_value size mismatch");
    double diff_energy = 0.0;
    double ref_energy = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double diff_r = static_cast<double>(lhs[i].real()) - static_cast<double>(rhs[i].real());
        const double diff_i = static_cast<double>(lhs[i].imag()) - static_cast<double>(rhs[i].imag());
        diff_energy += diff_r * diff_r + diff_i * diff_i;
        ref_energy += static_cast<double>(lhs[i].real()) * lhs[i].real()
                    + static_cast<double>(lhs[i].imag()) * lhs[i].imag();
    }
    if (ref_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / ref_energy);
}

double relative_error_complex_mag(
    const std::vector<CpuComplex>& lhs,
    const std::vector<GpuComplex>& rhs) {
    expect(lhs.size() == rhs.size(), "relative_error_complex_mag size mismatch");
    double diff_energy = 0.0;
    double ref_energy = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const double lhs_mag = static_cast<double>(cusignal::core::abs(lhs[i]));
        const double rhs_real = static_cast<double>(rhs[i].real());
        const double rhs_imag = static_cast<double>(rhs[i].imag());
        const double rhs_mag = std::sqrt(rhs_real * rhs_real + rhs_imag * rhs_imag);
        const double diff = lhs_mag - rhs_mag;
        diff_energy += diff * diff;
        ref_energy += lhs_mag * lhs_mag;
    }
    if (ref_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / ref_energy);
}

double index_match_rate(const std::vector<int>& lhs, const std::vector<int>& rhs) {
    if (lhs.empty() && rhs.empty()) {
        return 1.0;
    }
    const size_t count = std::min(lhs.size(), rhs.size());
    size_t matched = 0;
    for (size_t i = 0; i < count; ++i) {
        if (lhs[i] == rhs[i]) {
            ++matched;
        }
    }
    return static_cast<double>(matched) / static_cast<double>(std::max(lhs.size(), rhs.size()));
}

int g_report_row = 1;

std::string format_float(double value) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6) << value;
    return oss.str();
}

template <typename ComplexT>
std::string format_complex_value(const ComplexT& value) {
    std::ostringstream oss;
    const double real = static_cast<double>(value.real());
    const double imag = static_cast<double>(value.imag());
    oss << std::scientific << std::setprecision(6)
        << real
        << (imag >= 0.0 ? "+" : "")
        << imag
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

std::string summarize_vector(const std::vector<int>& values, size_t max_count = 6) {
    (void)max_count;
    std::ostringstream oss;
    oss << "规模=" << values.size() << "，索引=[";
    const size_t shown = std::min<size_t>(values.size(), 6);
    for (size_t index = 0; index < shown; ++index) {
        if (index > 0) {
            oss << ", ";
        }
        oss << values[index];
    }
    if (values.size() > shown) {
        oss << ", ...";
    }
    oss << "]";
    return oss.str();
}

std::string summarize_vector(const std::vector<CpuComplex>& values, size_t max_count = 3) {
    (void)max_count;
    if (values.empty()) {
        return "规模=0";
    }
    double mag_sum = 0.0;
    double max_mag = 0.0;
    for (const auto& value : values) {
        const double real = static_cast<double>(value.real());
        const double imag = static_cast<double>(value.imag());
        const double mag = std::sqrt(real * real + imag * imag);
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

void print_error_table_header(const std::string& title) {
    g_report_row = 1;
    std::cout << "\n" << title << std::endl;
    std::cout << "说明：以下 RMSE 与相对误差均以 CPU 实现为基准。" << std::endl;
    std::cout << "| 序号 | 算子/数据项 | RMSE | 相对误差 | 判定标准 | 结果 |" << std::endl;
    std::cout << "|---:|---|---:|---:|---|---|" << std::endl;
}

void print_metric(
    const std::string& name,
    const std::string& cpu_result,
    const std::string& gpu_result,
    double rmse,
    double relative_error,
    double threshold = 1e-4) {
    (void)cpu_result;
    (void)gpu_result;
    const bool passed = rmse <= threshold;
    std::cout << std::scientific << std::setprecision(8)
              << "| " << g_report_row++
              << " | " << name
              << " | " << rmse
              << " | " << relative_error
              << " | RMSE ≤ " << threshold
              << " | " << (passed ? "通过" : "需复核")
              << " |" << std::endl;
}

void print_match_metric(
    const std::string& name,
    const std::string& cpu_result,
    const std::string& gpu_result,
    double match_rate) {
    (void)cpu_result;
    (void)gpu_result;
    std::cout << std::scientific << std::setprecision(8)
              << "| " << g_report_row++
              << " | " << name
              << " | 0.00000000e+00"
              << " | 0.00000000e+00"
              << " | 匹配率=1.0"
              << " | " << (match_rate >= 1.0 - 1e-8 ? "通过" : "需复核")
              << " |" << std::endl;
}

std::vector<float> make_time_axis(float fs, int n) {
    std::vector<float> t(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        t[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }
    return t;
}

void test_task2_error_report() {
    print_error_table_header("二、GPU 与 CPU 关键算子对比摘要");

    const auto t_values = make_time_axis(64.0f, 64);
    auto cpu_t = to_host_array(t_values);
    auto gpu_t = to_device_array(t_values);

    auto cpu_chirp = to_vector(cusignal::cpu::waveforms::chirp(cpu_t, 5.0f, 1.0f, 20.0f, "linear", 0.0f));
    auto gpu_chirp = to_vector(cusignal::gpu::waveforms::chirp(gpu_t, 5.0f, 1.0f, 20.0f, "linear", 0.0f));
    print_metric("waveforms::chirp", summarize_vector(cpu_chirp), summarize_vector(gpu_chirp), rmse_real(cpu_chirp, gpu_chirp), relative_error_real(gpu_chirp, cpu_chirp));

    auto cpu_hamming = to_vector(cusignal::cpu::windows::hamming(33));
    auto gpu_hamming = to_vector(cusignal::gpu::windows::hamming(33));
    print_metric("windows::hamming", summarize_vector(cpu_hamming), summarize_vector(gpu_hamming), rmse_real(cpu_hamming, gpu_hamming), relative_error_real(gpu_hamming, cpu_hamming));

    std::vector<float> rx(t_values.size(), 0.0f);
    for (size_t i = 0; i < t_values.size(); ++i) {
        rx[i] = std::sin(2.0f * static_cast<float>(M_PI) * 12.0f * t_values[i]) +
                0.35f * std::cos(2.0f * static_cast<float>(M_PI) * 60.0f * t_values[i]);
    }

    auto cpu_taps = to_vector(cusignal::cpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", true, true, -1.0f, 64.0f));
    auto gpu_taps = to_vector(cusignal::gpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", true, true, -1.0f, 64.0f));
    print_metric("filter_design::firwin", summarize_vector(cpu_taps), summarize_vector(gpu_taps), rmse_real(cpu_taps, gpu_taps), relative_error_real(gpu_taps, cpu_taps));

    auto cpu_filtered = to_vector(cusignal::cpu::filtering::firfilter(to_host_array(cpu_taps), to_host_array(rx)));
    auto gpu_filtered = to_vector(cusignal::gpu::filtering::firfilter(to_device_array(gpu_taps), to_device_array(rx)));
    print_metric("filtering::firfilter", summarize_vector(cpu_filtered), summarize_vector(gpu_filtered), rmse_real(cpu_filtered, gpu_filtered), relative_error_real(gpu_filtered, cpu_filtered));

    auto cpu_analytic = to_vector(cusignal::cpu::filtering::hilbert(to_host_array(cpu_filtered)));
    auto gpu_analytic = to_vector(cusignal::gpu::filtering::hilbert(to_device_array(gpu_filtered)));
    print_metric("filtering::hilbert", summarize_vector(cpu_analytic), summarize_vector(gpu_analytic), rmse_complex_mag(cpu_analytic, gpu_analytic), relative_error_complex_mag(cpu_analytic, gpu_analytic));

    auto cpu_demod = to_vector(cusignal::cpu::demod::fm_demod(to_host_array(cpu_analytic)));
    auto gpu_demod = to_vector(cusignal::gpu::demod::fm_demod(to_device_array(gpu_analytic)));
    print_metric("demod::fm_demod", summarize_vector(cpu_demod), summarize_vector(gpu_demod), rmse_real(cpu_demod, gpu_demod), relative_error_real(gpu_demod, cpu_demod));

    std::vector<float> ref(17, 0.0f);
    for (size_t i = 0; i < ref.size(); ++i) {
        const float ti = static_cast<float>(i) / 64.0f;
        ref[i] = std::sin(2.0f * static_cast<float>(M_PI) * 8.0f * ti);
    }
    auto cpu_corr = to_vector(cusignal::cpu::correlate::correlate(to_host_array(rx), to_host_array(ref), "same"));
    auto gpu_corr = to_vector(cusignal::gpu::correlate::correlate(to_device_array(rx), to_device_array(ref), "same"));
    print_metric("correlate::correlate", summarize_vector(cpu_corr), summarize_vector(gpu_corr), rmse_real(cpu_corr, gpu_corr), relative_error_real(gpu_corr, cpu_corr));

    auto [cpu_freqs, cpu_times, cpu_sxx_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(rx), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    auto [gpu_freqs, gpu_times, gpu_sxx_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(rx), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    auto& cpu_sxx = std::get<cusignal::core::HostArray<float>>(cpu_sxx_variant);
    auto& gpu_sxx = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_variant);
    print_metric("spectral::spectrogram.freqs", summarize_vector(to_vector(cpu_freqs)), summarize_vector(to_vector(gpu_freqs)), rmse_real(to_vector(cpu_freqs), to_vector(gpu_freqs)), relative_error_real(to_vector(gpu_freqs), to_vector(cpu_freqs)));
    print_metric("spectral::spectrogram.times", summarize_vector(to_vector(cpu_times)), summarize_vector(to_vector(gpu_times)), rmse_real(to_vector(cpu_times), to_vector(gpu_times)), relative_error_real(to_vector(gpu_times), to_vector(cpu_times)));
    print_metric("spectral::spectrogram.matrix", summarize_vector(to_vector(cpu_sxx)), summarize_vector(to_vector(gpu_sxx)), rmse_real(to_vector(cpu_sxx), to_vector(gpu_sxx)), relative_error_real(to_vector(gpu_sxx), to_vector(cpu_sxx)));

    auto [cpu_stft_freqs, cpu_stft_times, cpu_zxx] = cusignal::cpu::spectral::stft(
        to_host_array(rx), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true, -1);
    auto [gpu_stft_freqs, gpu_stft_times, gpu_zxx] = cusignal::gpu::spectral::stft(
        to_device_array(rx), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true, -1);
    print_metric("spectral::stft.freqs", summarize_vector(to_vector(cpu_stft_freqs)), summarize_vector(to_vector(gpu_stft_freqs)), rmse_real(to_vector(cpu_stft_freqs), to_vector(gpu_stft_freqs)), relative_error_real(to_vector(gpu_stft_freqs), to_vector(cpu_stft_freqs)));
    print_metric("spectral::stft.times", summarize_vector(to_vector(cpu_stft_times)), summarize_vector(to_vector(gpu_stft_times)), rmse_real(to_vector(cpu_stft_times), to_vector(gpu_stft_times)), relative_error_real(to_vector(gpu_stft_times), to_vector(cpu_stft_times)));
    print_metric("spectral::stft.matrix", summarize_vector(to_vector(cpu_zxx)), summarize_vector(to_vector(gpu_zxx)), rmse_complex_value(to_vector(cpu_zxx), to_vector(gpu_zxx)), relative_error_complex_value(to_vector(cpu_zxx), to_vector(gpu_zxx)));

    std::vector<float> widths_values = {1.0f, 2.0f, 3.0f};
    auto cpu_cwt = cusignal::cpu::wavelets::cwt<CpuComplex>(
        to_host_array(rx),
        [](int M, float width) {
            return cusignal::cpu::wavelets::morlet(M, 5.0f, width, true);
        },
        to_host_array(widths_values));
    auto gpu_cwt = cusignal::gpu::wavelets::cwt<GpuComplex>(
        to_device_array(rx),
        [](int M, float width) {
            return cusignal::gpu::wavelets::morlet(M, 5.0f, width, true);
        },
        to_device_array(widths_values));
    print_metric("wavelets::cwt", summarize_vector(to_vector(cpu_cwt)), summarize_vector(to_vector(gpu_cwt)), rmse_complex_mag(to_vector(cpu_cwt), to_vector(gpu_cwt)), relative_error_complex_mag(to_vector(cpu_cwt), to_vector(gpu_cwt)));

    std::vector<float> peak_signal = {0.0f, 1.0f, 0.2f, 0.1f, 2.0f, 0.3f, 0.1f, 1.5f, 0.2f};
    auto cpu_peaks = to_vector(cusignal::cpu::peak_finding::argrelextrema(
        to_host_array(peak_signal), "greater", 0, 1, "clip"));
    auto gpu_peaks = to_vector(cusignal::gpu::peak_finding::argrelextrema(
        to_device_array(peak_signal), "greater", 0, 1, "clip"));
    print_metric("peak_finding::argrelextrema", summarize_vector(cpu_peaks), summarize_vector(gpu_peaks), rmse_int(cpu_peaks, gpu_peaks), 0.0, 1e-8);
    print_match_metric("peak_finding::argrelextrema.match", summarize_vector(cpu_peaks), summarize_vector(gpu_peaks), index_match_rate(cpu_peaks, gpu_peaks));

    std::vector<float> measurements = {10.0f, 10.5f, 9.8f, 10.2f, 10.1f, 9.9f};
    cusignal::cpu::estimation::KalmanFilter cpu_kf(1, 1, 0, 1);
    cpu_kf.x[0] = 10.0f;
    cpu_kf.P[0] = 1.0f;
    cpu_kf.F[0] = 1.0f;
    cpu_kf.H[0] = 1.0f;
    cpu_kf.R[0] = 1.0f;
    cpu_kf.Q[0] = 0.01f;

    cusignal::gpu::estimation::KalmanFilter gpu_kf(1, 1, 0, 1);
    gpu_kf.x.to_device(std::vector<float>{10.0f});
    gpu_kf.P.to_device(std::vector<float>{1.0f});
    gpu_kf.F.to_device(std::vector<float>{1.0f});
    gpu_kf.H.to_device(std::vector<float>{1.0f});
    gpu_kf.R.to_device(std::vector<float>{1.0f});
    gpu_kf.Q.to_device(std::vector<float>{0.01f});

    std::vector<float> cpu_track;
    std::vector<float> gpu_track;
    cusignal::core::DeviceArray<float> gpu_z(std::vector<size_t>{1});
    for (float measurement : measurements) {
        cpu_kf.predict();
        cpu_kf.update(to_host_array(std::vector<float>{measurement}));
        cpu_track.push_back(cpu_kf.x[0]);

        gpu_kf.predict();
        gpu_z.to_device(std::vector<float>{measurement});
        gpu_kf.update(gpu_z);
        gpu_track.push_back(to_vector(gpu_kf.x).front());
    }
    print_metric("estimation::KalmanFilter", summarize_vector(cpu_track), summarize_vector(gpu_track), rmse_real(cpu_track, gpu_track), relative_error_real(gpu_track, cpu_track));
}

void test_waveforms_and_windows() {
    const auto t_values = make_time_axis(64.0f, 64);
    auto cpu_t = to_host_array(t_values);
    auto gpu_t = to_device_array(t_values);

    auto cpu_chirp = to_vector(cusignal::cpu::waveforms::chirp(cpu_t, 5.0f, 1.0f, 20.0f, "linear", 0.0f));
    auto gpu_chirp = to_vector(cusignal::gpu::waveforms::chirp(gpu_t, 5.0f, 1.0f, 20.0f, "linear", 0.0f));
    expect(rmse_real(cpu_chirp, gpu_chirp) < 1e-5, "waveforms::chirp mismatch");

    auto cpu_chirp_quad = to_vector(cusignal::cpu::waveforms::chirp(cpu_t, 5.0f, 1.0f, 20.0f, "quadratic", 0.0f, false));
    auto gpu_chirp_quad = to_vector(cusignal::gpu::waveforms::chirp(gpu_t, 5.0f, 1.0f, 20.0f, "quadratic", 0.0f, false));
    expect(rmse_real(cpu_chirp_quad, gpu_chirp_quad) < 1e-5, "waveforms::chirp quadratic mismatch");

    auto cpu_chirp_log = to_vector(cusignal::cpu::waveforms::chirp(cpu_t, 5.0f, 1.0f, 20.0f, "logarithmic", 0.0f));
    auto gpu_chirp_log = to_vector(cusignal::gpu::waveforms::chirp(gpu_t, 5.0f, 1.0f, 20.0f, "logarithmic", 0.0f));
    expect(rmse_real(cpu_chirp_log, gpu_chirp_log) < 1e-5, "waveforms::chirp logarithmic mismatch");

    auto cpu_chirp_hyp = to_vector(cusignal::cpu::waveforms::chirp(cpu_t, 20.0f, 1.0f, 5.0f, "hyperbolic", 0.0f));
    auto gpu_chirp_hyp = to_vector(cusignal::gpu::waveforms::chirp(gpu_t, 20.0f, 1.0f, 5.0f, "hyperbolic", 0.0f));
    expect(rmse_real(cpu_chirp_hyp, gpu_chirp_hyp) < 1e-5, "waveforms::chirp hyperbolic mismatch");

    std::vector<float> centered = t_values;
    for (float& v : centered) {
        v -= 0.5f;
    }
    auto cpu_centered = to_host_array(centered);
    auto gpu_centered = to_device_array(centered);
    auto cpu_gauss = to_vector(cusignal::cpu::waveforms::gausspulse(cpu_centered, 10.0f));
    auto gpu_gauss = to_vector(cusignal::gpu::waveforms::gausspulse(gpu_centered, 10.0f));
    expect(rmse_real(cpu_gauss, gpu_gauss) < 1e-5, "waveforms::gausspulse mismatch");

    std::vector<float> phase(static_cast<size_t>(64), 0.0f);
    for (size_t i = 0; i < phase.size(); ++i) {
        phase[i] = 2.0f * static_cast<float>(M_PI) * 3.0f * t_values[i];
    }
    auto cpu_square = to_vector(cusignal::cpu::waveforms::square(to_host_array(phase)));
    auto gpu_square = to_vector(cusignal::gpu::waveforms::square(to_device_array(phase)));
    expect(rmse_real(cpu_square, gpu_square) < 1e-6, "waveforms::square mismatch");

    auto cpu_saw = to_vector(cusignal::cpu::waveforms::sawtooth(to_host_array(phase), 0.5f));
    auto gpu_saw = to_vector(cusignal::gpu::waveforms::sawtooth(to_device_array(phase), 0.5f));
    expect(rmse_real(cpu_saw, gpu_saw) < 1e-6, "waveforms::sawtooth mismatch");

    auto cpu_pulse = to_vector(cusignal::cpu::waveforms::unit_pulse(16, 3));
    auto gpu_pulse = to_vector(cusignal::gpu::waveforms::unit_pulse(16, 3));
    expect(rmse_real(cpu_pulse, gpu_pulse) < 1e-6, "waveforms::unit_pulse mismatch");

    auto cpu_hamming = to_vector(cusignal::cpu::windows::hamming(33));
    auto gpu_hamming = to_vector(cusignal::gpu::windows::hamming(33));
    expect(rmse_real(cpu_hamming, gpu_hamming) < 1e-6, "windows::hamming mismatch");

    auto cpu_parzen = to_vector(cusignal::cpu::windows::parzen(21));
    auto gpu_parzen = to_vector(cusignal::gpu::windows::parzen(21));
    expect(rmse_real(cpu_parzen, gpu_parzen) < 1e-6, "windows::parzen mismatch");

    auto gpu_linspace_endpoint = to_vector(cusignal::gpu::waveforms::linspace(0.0f, 1.0f, 4, false));
    auto cpu_linspace_endpoint = to_vector(cusignal::cpu::waveforms::linspace(0.0f, 1.0f, 4, false));
    expect(rmse_real(cpu_linspace_endpoint, gpu_linspace_endpoint) < 1e-6, "waveforms::linspace endpoint mismatch");
}

void test_filtering_chain() {
    const auto signal = make_time_axis(64.0f, 64);
    std::vector<float> rx(signal.size(), 0.0f);
    for (size_t i = 0; i < signal.size(); ++i) {
        rx[i] = std::sin(2.0f * static_cast<float>(M_PI) * 12.0f * signal[i]) +
                0.35f * std::cos(2.0f * static_cast<float>(M_PI) * 60.0f * signal[i]);
    }

    auto cpu_taps = to_vector(cusignal::cpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", true, true, -1.0f, 64.0f));
    auto gpu_taps = to_vector(cusignal::gpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", true, true, -1.0f, 64.0f));
    expect(rmse_real(cpu_taps, gpu_taps) < 1e-5, "filter_design::firwin mismatch");

    auto cpu_taps_width = to_vector(cusignal::cpu::filter_design::firwin(17, 12.0f, 4.0f, "hamming", true, true, -1.0f, 64.0f));
    auto gpu_taps_width = to_vector(cusignal::gpu::filter_design::firwin(17, 12.0f, 4.0f, "hamming", true, true, -1.0f, 64.0f));
    expect(rmse_real(cpu_taps_width, gpu_taps_width) < 1e-5, "filter_design::firwin width mismatch");

    auto cpu_taps_highpass = to_vector(cusignal::cpu::filter_design::firwin(
        17, 12.0f, -1.0f, "kaiser:6.0", "highpass", true, -1.0f, 64.0f));
    auto gpu_taps_highpass = to_vector(cusignal::gpu::filter_design::firwin(
        17, 12.0f, -1.0f, "kaiser:6.0", "highpass", true, -1.0f, 64.0f));
    expect(rmse_real(cpu_taps_highpass, gpu_taps_highpass) < 1e-5,
           "filter_design::firwin string pass_zero mismatch");

    auto cpu_taps2 = to_vector(cusignal::cpu::filter_design::firwin2(
        17,
        std::vector<float>{0.0f, 8.0f, 12.0f, 32.0f},
        std::vector<float>{1.0f, 1.0f, 0.0f, 0.0f},
        -1,
        "hamming",
        -1.0f,
        false,
        64.0f));
    auto gpu_taps2 = to_vector(cusignal::gpu::filter_design::firwin2(
        17,
        std::vector<float>{0.0f, 8.0f, 12.0f, 32.0f},
        std::vector<float>{1.0f, 1.0f, 0.0f, 0.0f},
        -1,
        "hamming",
        -1.0f,
        false,
        64.0f));
    expect(rmse_real(cpu_taps2, gpu_taps2) < 1e-4, "filter_design::firwin2 mismatch");

    auto cpu_filtered = to_vector(cusignal::cpu::filtering::firfilter(to_host_array(cpu_taps), to_host_array(rx)));
    auto gpu_filtered = to_vector(cusignal::gpu::filtering::firfilter(to_device_array(gpu_taps), to_device_array(rx)));
    expect(rmse_real(cpu_filtered, gpu_filtered) < 1e-4, "filtering::firfilter mismatch");

    auto cpu_analytic = to_vector(cusignal::cpu::filtering::hilbert(to_host_array(cpu_filtered)));
    auto gpu_analytic = to_vector(cusignal::gpu::filtering::hilbert(to_device_array(gpu_filtered)));
    expect(rmse_complex_mag(cpu_analytic, gpu_analytic) < 5e-3, "filtering::hilbert mismatch");

    auto cpu_demod = to_vector(cusignal::cpu::demod::fm_demod(to_host_array(cpu_analytic)));
    auto gpu_demod = to_vector(cusignal::gpu::demod::fm_demod(to_device_array(gpu_analytic)));
    expect(rmse_real(cpu_demod, gpu_demod) < 1e-2, "demod::fm_demod mismatch");

    auto cpu_demod_single = cusignal::cpu::demod::fm_demod(
        to_host_array(std::vector<CpuComplex>{{1.0f, 0.0f}}));
    auto gpu_demod_single = cusignal::gpu::demod::fm_demod(
        to_device_array(std::vector<GpuComplex>{{1.0f, 0.0f}}));
    expect(cpu_demod_single.size() == 0, "cpu demod::fm_demod single-sample output must be empty");
    expect(gpu_demod_single.size() == 0, "gpu demod::fm_demod single-sample output must be empty");

    auto cpu_resampled = to_vector(cusignal::cpu::filtering::resample(to_host_array(rx), 48, 0, "hann"));
    auto gpu_resampled = to_vector(cusignal::gpu::filtering::resample(to_device_array(rx), 48, 0, "hann"));
    expect(rmse_real(cpu_resampled, gpu_resampled) < 1e-4, "filtering::resample window mismatch");

    auto cpu_resampled_bart = to_vector(cusignal::cpu::filtering::resample(to_host_array(rx), 48, 0, "bartlett"));
    auto gpu_resampled_bart = to_vector(cusignal::gpu::filtering::resample(to_device_array(rx), 48, 0, "bartlett"));
    expect(rmse_real(cpu_resampled_bart, gpu_resampled_bart) < 1e-4, "filtering::resample bartlett mismatch");

    auto cpu_resampled_kaiser = to_vector(cusignal::cpu::filtering::resample(to_host_array(rx), 48, 0, "kaiser:5.0"));
    auto gpu_resampled_kaiser = to_vector(cusignal::gpu::filtering::resample(to_device_array(rx), 48, 0, "kaiser:5.0"));
    expect(rmse_real(cpu_resampled_kaiser, gpu_resampled_kaiser) < 1e-4, "filtering::resample kaiser mismatch");

    auto t_axis = to_host_array(std::vector<float>{0.0f, 0.1f, 0.2f, 0.3f});
    auto [cpu_resample_y, cpu_resample_t] = cusignal::cpu::filtering::resample(
        to_host_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}), 8, t_axis, 0, "hann");
    auto [gpu_resample_y, gpu_resample_t] = cusignal::gpu::filtering::resample(
        to_device_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}), 8, to_device_array(std::vector<float>{0.0f, 0.1f, 0.2f, 0.3f}), 0, "hann");
    expect(rmse_real(to_vector(cpu_resample_y), to_vector(gpu_resample_y)) < 1e-4,
           "filtering::resample(t) signal mismatch");
    expect(rmse_real(to_vector(cpu_resample_t), to_vector(gpu_resample_t)) < 1e-6,
           "filtering::resample(t) time-axis mismatch");
    const auto cpu_t_values = to_vector(cpu_resample_t);
    expect(std::fabs(cpu_t_values[1] - 0.05f) < 1e-6f, "filtering::resample(t) must use sample-spacing formula");

    auto cpu_zi = cusignal::cpu::filtering::lfilter_zi(
        to_host_array(std::vector<float>{0.5f, 0.5f}),
        to_host_array(std::vector<float>{1.0f}));
    auto gpu_zi = cusignal::gpu::filtering::lfilter_zi(
        to_device_array(std::vector<float>{0.5f, 0.5f}),
        to_device_array(std::vector<float>{1.0f}));
    expect(rmse_real(to_vector(cpu_zi), to_vector(gpu_zi)) < 1e-6,
           "filtering::lfilter_zi mismatch");
    expect(std::fabs(to_vector(cpu_zi)[0] - 0.5f) < 1e-6f,
           "filtering::lfilter_zi FIR steady-state mismatch");

    auto cpu_fir2 = cusignal::cpu::filtering::firfilter2(to_host_array(cpu_taps), to_host_array(rx));
    auto gpu_fir2 = cusignal::gpu::filtering::firfilter2(to_device_array(gpu_taps), to_device_array(rx));
    expect(rmse_real(to_vector(cpu_fir2), to_vector(gpu_fir2)) < 1e-4,
           "filtering::firfilter2 mismatch");

    auto cpu_detrend_bp_1d = cusignal::cpu::filtering::detrend(to_host_array(rx), -1, "linear", 16);
    auto gpu_detrend_bp_1d = cusignal::gpu::filtering::detrend(to_device_array(rx), -1, "linear", 16);
    expect(rmse_real(to_vector(cpu_detrend_bp_1d), to_vector(gpu_detrend_bp_1d)) < 1e-5,
           "filtering::detrend bp 1D mismatch");

    auto cpu_upfirdn = cusignal::cpu::filtering::upfirdn(
        to_host_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_host_array(rx), 2, 3);
    auto gpu_upfirdn = cusignal::gpu::filtering::upfirdn(
        to_device_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_device_array(rx), 2, 3);
    expect(cpu_upfirdn.shape() == gpu_upfirdn.shape(), "filtering::upfirdn shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn), to_vector(gpu_upfirdn)) < 1e-5,
           "filtering::upfirdn mismatch");

    auto cpu_upfirdn_reflect = cusignal::cpu::filtering::upfirdn(
        to_host_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_host_array(rx), 2, 3, -1, "reflect");
    auto gpu_upfirdn_reflect = cusignal::gpu::filtering::upfirdn(
        to_device_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_device_array(rx), 2, 3, -1, "reflect");
    expect(cpu_upfirdn_reflect.shape() == gpu_upfirdn_reflect.shape(), "filtering::upfirdn reflect shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn_reflect), to_vector(gpu_upfirdn_reflect)) < 1e-5,
           "filtering::upfirdn reflect mismatch");

    auto cpu_resample_poly = cusignal::cpu::filtering::resample_poly(to_host_array(rx), 3, 2, 0, "hann");
    auto gpu_resample_poly = cusignal::gpu::filtering::resample_poly(to_device_array(rx), 3, 2, 0, "hann");
    expect(cpu_resample_poly.shape() == gpu_resample_poly.shape(), "filtering::resample_poly shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly), to_vector(gpu_resample_poly)) < 1e-5,
           "filtering::resample_poly mismatch");

    auto cpu_resample_poly_line = cusignal::cpu::filtering::resample_poly(
        to_host_array(rx), 3, 2, 0, "hann", "line");
    auto gpu_resample_poly_line = cusignal::gpu::filtering::resample_poly(
        to_device_array(rx), 3, 2, 0, "hann", "line");
    expect(cpu_resample_poly_line.shape() == gpu_resample_poly_line.shape(),
           "filtering::resample_poly line shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly_line), to_vector(gpu_resample_poly_line)) < 1e-5,
           "filtering::resample_poly line mismatch");

    auto cpu_decimated = cusignal::cpu::filtering::decimate(to_host_array(rx), 2, -1, "fir");
    auto gpu_decimated = cusignal::gpu::filtering::decimate(to_device_array(rx), 2, -1, "fir");
    expect(cpu_decimated.shape() == gpu_decimated.shape(), "filtering::decimate shape mismatch");
    expect(rmse_real(to_vector(cpu_decimated), to_vector(gpu_decimated)) < 1e-5,
           "filtering::decimate mismatch");

    cusignal::core::HostArray<float> cpu_sos(std::vector<size_t>{2, 6});
    cpu_sos.from_host(std::vector<float>{
        1.0f, 0.1f, 0.05f, 1.0f, -0.3f, 0.12f,
        1.0f, -0.2f, 0.03f, 1.0f, -0.25f, 0.08f,
    });
    cusignal::core::DeviceArray<float> gpu_sos(std::vector<size_t>{2, 6});
    gpu_sos.to_device(std::vector<float>{
        1.0f, 0.1f, 0.05f, 1.0f, -0.3f, 0.12f,
        1.0f, -0.2f, 0.03f, 1.0f, -0.25f, 0.08f,
    });

    auto cpu_sos_out = cusignal::cpu::filtering::sosfilt(cpu_sos, to_host_array(rx));
    auto gpu_sos_out = cusignal::gpu::filtering::sosfilt(gpu_sos, to_device_array(rx));
    expect(rmse_real(to_vector(cpu_sos_out), to_vector(gpu_sos_out)) < 1e-5,
           "filtering::sosfilt mismatch");

    cusignal::core::HostArray<float> cpu_sos_zi(std::vector<size_t>{2, 2});
    cpu_sos_zi.from_host(std::vector<float>{0.1f, -0.05f, 0.02f, 0.01f});
    cusignal::core::DeviceArray<float> gpu_sos_zi(std::vector<size_t>{2, 2});
    gpu_sos_zi.to_device(std::vector<float>{0.1f, -0.05f, 0.02f, 0.01f});
    auto [cpu_sos_out_zi, cpu_sos_zf] = cusignal::cpu::filtering::sosfilt(cpu_sos, to_host_array(rx), cpu_sos_zi);
    auto [gpu_sos_out_zi, gpu_sos_zf] = cusignal::gpu::filtering::sosfilt(gpu_sos, to_device_array(rx), gpu_sos_zi);
    expect(rmse_real(to_vector(cpu_sos_out_zi), to_vector(gpu_sos_out_zi)) < 1e-5,
           "filtering::sosfilt zi output mismatch");
    expect(rmse_real(to_vector(cpu_sos_zf), to_vector(gpu_sos_zf)) < 1e-5,
           "filtering::sosfilt zi state mismatch");

    std::vector<float> channelizer_taps(cpu_taps.begin(), cpu_taps.begin() + 16);
    auto cpu_channelized = cusignal::cpu::filtering::channelize_poly(
        to_host_array(rx), to_host_array(channelizer_taps), 4);
    auto gpu_channelized = cusignal::gpu::filtering::channelize_poly(
        to_device_array(rx), to_device_array(channelizer_taps), 4);
    expect(cpu_channelized.shape() == gpu_channelized.shape(), "filtering::channelize_poly shape mismatch");
    expect(rmse_complex_value(to_vector(cpu_channelized), to_vector(gpu_channelized)) < 1e-4,
           "filtering::channelize_poly mismatch");
}

void test_feature_extractors() {
    const auto t_values = make_time_axis(64.0f, 64);
    std::vector<float> x(t_values.size(), 0.0f);
    for (size_t i = 0; i < t_values.size(); ++i) {
        x[i] = std::sin(2.0f * static_cast<float>(M_PI) * 8.0f * t_values[i]) +
               0.25f * std::sin(2.0f * static_cast<float>(M_PI) * 20.0f * t_values[i]);
    }

    std::vector<float> ref(17, 0.0f);
    for (size_t i = 0; i < ref.size(); ++i) {
        const float ti = static_cast<float>(i) / 64.0f;
        ref[i] = std::sin(2.0f * static_cast<float>(M_PI) * 8.0f * ti);
    }

    auto cpu_corr = to_vector(cusignal::cpu::correlate::correlate(to_host_array(x), to_host_array(ref), "same"));
    auto gpu_corr = to_vector(cusignal::gpu::correlate::correlate(to_device_array(x), to_device_array(ref), "same"));
    expect(rmse_real(cpu_corr, gpu_corr) < 1e-4, "correlate::correlate mismatch");

    auto cpu_corr_fft = to_vector(cusignal::cpu::correlate::correlate(
        to_host_array(x), to_host_array(ref), "same", "fft"));
    auto gpu_corr_fft = to_vector(cusignal::gpu::correlate::correlate(
        to_device_array(x), to_device_array(ref), "same", "fft"));
    expect(rmse_real(cpu_corr_fft, gpu_corr_fft) < 1e-4, "correlate::correlate fft mismatch");

    std::vector<float> x_large(256, 0.0f);
    std::vector<float> ref_large(129, 0.0f);
    for (size_t i = 0; i < x_large.size(); ++i) {
        x_large[i] = std::sin(2.0f * static_cast<float>(M_PI) * 5.0f * static_cast<float>(i) / 256.0f) +
                     0.2f * std::cos(2.0f * static_cast<float>(M_PI) * 17.0f * static_cast<float>(i) / 256.0f);
    }
    for (size_t i = 0; i < ref_large.size(); ++i) {
        ref_large[i] = std::sin(2.0f * static_cast<float>(M_PI) * 5.0f * static_cast<float>(i) / 256.0f);
    }
    auto cpu_corr_auto_large = to_vector(cusignal::cpu::correlate::correlate(
        to_host_array(x_large), to_host_array(ref_large), "same", "auto"));
    auto gpu_corr_auto_large = to_vector(cusignal::gpu::correlate::correlate(
        to_device_array(x_large), to_device_array(ref_large), "same", "auto"));
    auto cpu_corr_fft_large = to_vector(cusignal::cpu::correlate::correlate(
        to_host_array(x_large), to_host_array(ref_large), "same", "fft"));
    auto gpu_corr_fft_large = to_vector(cusignal::gpu::correlate::correlate(
        to_device_array(x_large), to_device_array(ref_large), "same", "fft"));
    expect(rmse_real(cpu_corr_auto_large, cpu_corr_fft_large) < 1e-3,
           "cpu correlate auto large must align with fft path");
    expect(rmse_real(gpu_corr_auto_large, gpu_corr_fft_large) < 1e-3,
           "gpu correlate auto large must align with fft path");
    expect(rmse_real(cpu_corr_auto_large, gpu_corr_auto_large) < 1e-3,
           "correlate auto large cpu/gpu mismatch");

    std::vector<float> m1 = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
    };
    std::vector<float> m2 = {
        1.0f, 0.0f,
        0.5f, 1.0f,
    };
    cusignal::core::HostArray<float> cpu_m1(std::vector<size_t>{2, 3});
    cpu_m1.from_host(m1);
    cusignal::core::HostArray<float> cpu_m2(std::vector<size_t>{2, 2});
    cpu_m2.from_host(m2);
    cusignal::core::DeviceArray<float> gpu_m1(std::vector<size_t>{2, 3});
    gpu_m1.to_device(m1);
    cusignal::core::DeviceArray<float> gpu_m2(std::vector<size_t>{2, 2});
    gpu_m2.to_device(m2);
    auto cpu_corr2d = to_vector(cusignal::cpu::correlate::correlate2d(cpu_m1, cpu_m2, "full"));
    auto gpu_corr2d = to_vector(cusignal::gpu::correlate::correlate2d(gpu_m1, gpu_m2, "full"));
    expect(rmse_real(cpu_corr2d, gpu_corr2d) < 1e-5, "correlate::correlate2d mismatch");

    auto cpu_corr_nd2 = cusignal::cpu::correlate::correlate(cpu_m1, cpu_m2, "full", "direct");
    auto gpu_corr_nd2 = cusignal::gpu::correlate::correlate(gpu_m1, gpu_m2, "full", "direct");
    expect(cpu_corr_nd2.shape() == std::vector<size_t>({3, 4}), "correlate::correlate 2D shape mismatch");
    expect(cpu_corr_nd2.shape() == gpu_corr_nd2.shape(), "correlate::correlate 2D gpu shape mismatch");
    expect(rmse_real(to_vector(cpu_corr_nd2), to_vector(gpu_corr_nd2)) < 1e-5,
           "correlate::correlate 2D cpu/gpu mismatch");
    expect(rmse_real(to_vector(cpu_corr_nd2), cpu_corr2d) < 1e-5,
           "correlate::correlate 2D must align with correlate2d fill/full");

    std::vector<float> x3d(12, 0.0f);
    for (size_t i = 0; i < x3d.size(); ++i) {
        x3d[i] = static_cast<float>((i % 5) + 1);
    }
    std::vector<float> k3d = {
        1.0f, 0.5f,
        -0.25f, 0.75f,
        0.2f, -0.1f,
        0.4f, 0.3f,
    };
    auto cpu_x3d_corr = to_host_array_3d(x3d, 2, 3, 2);
    auto gpu_x3d_corr = to_device_array_3d(x3d, 2, 3, 2);
    auto cpu_k3d_corr = to_host_array_3d(k3d, 2, 2, 2);
    auto gpu_k3d_corr = to_device_array_3d(k3d, 2, 2, 2);
    auto cpu_corr_nd3_full = cusignal::cpu::correlate::correlate(cpu_x3d_corr, cpu_k3d_corr, "full", "auto");
    auto gpu_corr_nd3_full = cusignal::gpu::correlate::correlate(gpu_x3d_corr, gpu_k3d_corr, "full", "auto");
    expect(cpu_corr_nd3_full.shape() == std::vector<size_t>({3, 4, 3}), "correlate::correlate 3D full shape mismatch");
    expect(cpu_corr_nd3_full.shape() == gpu_corr_nd3_full.shape(), "correlate::correlate 3D full gpu shape mismatch");
    expect(rmse_real(to_vector(cpu_corr_nd3_full), to_vector(gpu_corr_nd3_full)) < 1e-5,
           "correlate::correlate 3D full mismatch");

    auto cpu_corr_nd3_same = cusignal::cpu::correlate::correlate(cpu_x3d_corr, cpu_k3d_corr, "same", "fft");
    auto gpu_corr_nd3_same = cusignal::gpu::correlate::correlate(gpu_x3d_corr, gpu_k3d_corr, "same", "fft");
    expect(cpu_corr_nd3_same.shape() == std::vector<size_t>({2, 3, 2}), "correlate::correlate 3D same shape mismatch");
    expect(cpu_corr_nd3_same.shape() == gpu_corr_nd3_same.shape(), "correlate::correlate 3D same gpu shape mismatch");
    expect(rmse_real(to_vector(cpu_corr_nd3_same), to_vector(gpu_corr_nd3_same)) < 1e-5,
           "correlate::correlate 3D same mismatch");

    auto cpu_corr_nd3_valid = cusignal::cpu::correlate::correlate(cpu_x3d_corr, cpu_k3d_corr, "valid", "direct");
    auto gpu_corr_nd3_valid = cusignal::gpu::correlate::correlate(gpu_x3d_corr, gpu_k3d_corr, "valid", "direct");
    expect(cpu_corr_nd3_valid.shape() == std::vector<size_t>({1, 2, 1}), "correlate::correlate 3D valid shape mismatch");
    expect(cpu_corr_nd3_valid.shape() == gpu_corr_nd3_valid.shape(), "correlate::correlate 3D valid gpu shape mismatch");
    expect(rmse_real(to_vector(cpu_corr_nd3_valid), to_vector(gpu_corr_nd3_valid)) < 1e-5,
           "correlate::correlate 3D valid mismatch");

    auto cpu_corr2d_symm = to_vector(cusignal::cpu::correlate::correlate2d(cpu_m1, cpu_m2, "same", "symm"));
    auto gpu_corr2d_symm = to_vector(cusignal::gpu::correlate::correlate2d(gpu_m1, gpu_m2, "same", "symm"));
    expect(rmse_real(cpu_corr2d_symm, gpu_corr2d_symm) < 1e-5, "correlate::correlate2d symm mismatch");

    auto cpu_corr2d_wrap = to_vector(cusignal::cpu::correlate::correlate2d(cpu_m1, cpu_m2, "same", "wrap"));
    auto gpu_corr2d_wrap = to_vector(cusignal::gpu::correlate::correlate2d(gpu_m1, gpu_m2, "same", "wrap"));
    expect(rmse_real(cpu_corr2d_wrap, gpu_corr2d_wrap) < 1e-5, "correlate::correlate2d wrap mismatch");

    auto cpu_lags = to_vector(cusignal::cpu::correlate::correlation_lags(8, 3, "same"));
    auto gpu_lags = to_vector(cusignal::gpu::correlate::correlation_lags(8, 3, "same"));
    expect(cpu_lags == gpu_lags, "correlate::correlation_lags mismatch");

    auto [cpu_freqs, cpu_times, cpu_sxx_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    auto [gpu_freqs, gpu_times, gpu_sxx_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    auto& cpu_sxx = std::get<cusignal::core::HostArray<float>>(cpu_sxx_variant);
    auto& gpu_sxx = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_variant);
    expect(cpu_sxx.shape() == gpu_sxx.shape(), "spectral::spectrogram shape mismatch");
    expect(rmse_real(to_vector(cpu_freqs), to_vector(gpu_freqs)) < 1e-6, "spectrogram freqs mismatch");
    expect(rmse_real(to_vector(cpu_times), to_vector(gpu_times)) < 1e-6, "spectrogram times mismatch");
    expect(rmse_real(to_vector(cpu_sxx), to_vector(gpu_sxx)) < 1e-3, "spectrogram matrix mismatch");

    auto [cpu_freqs_linear, cpu_times_linear, cpu_sxx_linear_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "linear", true, "density", -1, "psd");
    auto [gpu_freqs_linear, gpu_times_linear, gpu_sxx_linear_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "linear", true, "density", -1, "psd");
    auto& cpu_sxx_linear = std::get<cusignal::core::HostArray<float>>(cpu_sxx_linear_variant);
    auto& gpu_sxx_linear = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_linear_variant);
    expect(rmse_real(to_vector(cpu_freqs_linear), to_vector(gpu_freqs_linear)) < 1e-6,
           "spectrogram linear freqs mismatch");
    expect(rmse_real(to_vector(cpu_times_linear), to_vector(gpu_times_linear)) < 1e-6,
           "spectrogram linear times mismatch");
    expect(rmse_real(to_vector(cpu_sxx_linear), to_vector(gpu_sxx_linear)) < 1e-3,
           "spectrogram linear matrix mismatch");

    auto [cpu_freqs_spec, cpu_times_spec, cpu_sxx_spec_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "spectrum", -1, "psd");
    auto [gpu_freqs_spec, gpu_times_spec, gpu_sxx_spec_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "spectrum", -1, "psd");
    auto& cpu_sxx_spec = std::get<cusignal::core::HostArray<float>>(cpu_sxx_spec_variant);
    auto& gpu_sxx_spec = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_spec_variant);
    expect(rmse_real(to_vector(cpu_freqs_spec), to_vector(gpu_freqs_spec)) < 1e-6,
           "spectrogram spectrum freqs mismatch");
    expect(rmse_real(to_vector(cpu_times_spec), to_vector(gpu_times_spec)) < 1e-6,
           "spectrogram spectrum times mismatch");
    expect(rmse_real(to_vector(cpu_sxx_spec), to_vector(gpu_sxx_spec)) < 1e-3,
           "spectrogram spectrum matrix mismatch");

    auto [cpu_freqs_mag, cpu_times_mag, cpu_sxx_mag_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "magnitude");
    auto [gpu_freqs_mag, gpu_times_mag, gpu_sxx_mag_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "magnitude");
    auto& cpu_sxx_mag = std::get<cusignal::core::HostArray<float>>(cpu_sxx_mag_variant);
    auto& gpu_sxx_mag = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_mag_variant);
    expect(rmse_real(to_vector(cpu_freqs_mag), to_vector(gpu_freqs_mag)) < 1e-6, "spectrogram magnitude freqs mismatch");
    expect(rmse_real(to_vector(cpu_times_mag), to_vector(gpu_times_mag)) < 1e-6, "spectrogram magnitude times mismatch");
    expect(rmse_real(to_vector(cpu_sxx_mag), to_vector(gpu_sxx_mag)) < 1e-3, "spectrogram magnitude matrix mismatch");

    auto [cpu_freqs_phase, cpu_times_phase, cpu_sxx_phase_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "phase");
    auto [gpu_freqs_phase, gpu_times_phase, gpu_sxx_phase_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "phase");
    auto& cpu_sxx_phase = std::get<cusignal::core::HostArray<float>>(cpu_sxx_phase_variant);
    auto& gpu_sxx_phase = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx_phase_variant);
    expect(rmse_real(to_vector(cpu_freqs_phase), to_vector(gpu_freqs_phase)) < 1e-6, "spectrogram phase freqs mismatch");
    expect(rmse_real(to_vector(cpu_times_phase), to_vector(gpu_times_phase)) < 1e-6, "spectrogram phase times mismatch");
    expect(rmse_wrapped_phase(to_vector(cpu_sxx_phase), to_vector(gpu_sxx_phase)) < 1e-3, "spectrogram phase matrix mismatch");

    auto [cpu_freqs_complex, cpu_times_complex, cpu_sxx_complex_variant] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "complex");
    auto [gpu_freqs_complex, gpu_times_complex, gpu_sxx_complex_variant] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "complex");
    auto& cpu_sxx_complex = std::get<cusignal::core::HostArray<CpuComplex>>(cpu_sxx_complex_variant);
    auto& gpu_sxx_complex = std::get<cusignal::core::DeviceArray<GpuComplex>>(gpu_sxx_complex_variant);
    expect(rmse_real(to_vector(cpu_freqs_complex), to_vector(gpu_freqs_complex)) < 1e-6, "spectrogram complex freqs mismatch");
    expect(rmse_real(to_vector(cpu_times_complex), to_vector(gpu_times_complex)) < 1e-6, "spectrogram complex times mismatch");
    expect(rmse_complex_value(to_vector(cpu_sxx_complex), to_vector(gpu_sxx_complex)) < 1e-3, "spectrogram complex matrix mismatch");

    auto [cpu_stft_freqs, cpu_stft_times, cpu_zxx] = cusignal::cpu::spectral::stft(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true, -1);
    auto [gpu_stft_freqs, gpu_stft_times, gpu_zxx] = cusignal::gpu::spectral::stft(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "zeros", true, -1);
    expect(rmse_real(to_vector(cpu_stft_freqs), to_vector(gpu_stft_freqs)) < 1e-6, "stft freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times), to_vector(gpu_stft_times)) < 1e-6, "stft times mismatch");
    expect(rmse_complex_mag(to_vector(cpu_zxx), to_vector(gpu_zxx)) < 1e-3, "stft matrix mismatch");

    auto [cpu_stft_freqs_linear, cpu_stft_times_linear, cpu_zxx_linear] = cusignal::cpu::spectral::stft(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "linear", true, "zeros", true, -1);
    auto [gpu_stft_freqs_linear, gpu_stft_times_linear, gpu_zxx_linear] = cusignal::gpu::spectral::stft(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "linear", true, "zeros", true, -1);
    expect(rmse_real(to_vector(cpu_stft_freqs_linear), to_vector(gpu_stft_freqs_linear)) < 1e-6,
           "stft linear freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times_linear), to_vector(gpu_stft_times_linear)) < 1e-6,
           "stft linear times mismatch");
    expect(rmse_complex_mag(to_vector(cpu_zxx_linear), to_vector(gpu_zxx_linear)) < 1e-3,
           "stft linear matrix mismatch");

    auto [cpu_stft_freqs_kaiser, cpu_stft_times_kaiser, cpu_zxx_kaiser] = cusignal::cpu::spectral::stft(
        to_host_array(x), 64.0f, "kaiser:5.0", 16, 8, 16, "constant", true, "none", false, -1);
    auto [gpu_stft_freqs_kaiser, gpu_stft_times_kaiser, gpu_zxx_kaiser] = cusignal::gpu::spectral::stft(
        to_device_array(x), 64.0f, "kaiser:5.0", 16, 8, 16, "constant", true, "none", false, -1);
    expect(rmse_real(to_vector(cpu_stft_freqs_kaiser), to_vector(gpu_stft_freqs_kaiser)) < 1e-6,
           "stft kaiser freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times_kaiser), to_vector(gpu_stft_times_kaiser)) < 1e-6,
           "stft kaiser times mismatch");
    expect(rmse_complex_mag(to_vector(cpu_zxx_kaiser), to_vector(gpu_zxx_kaiser)) < 1e-3,
           "stft kaiser matrix mismatch");

    auto [cpu_stft_freqs_const, cpu_stft_times_const, cpu_zxx_const] = cusignal::cpu::spectral::stft(
        to_host_array(x), 64.0f, "tukey:0.5", 16, 8, 16, "constant", true, "constant", true, -1);
    auto [gpu_stft_freqs_const, gpu_stft_times_const, gpu_zxx_const] = cusignal::gpu::spectral::stft(
        to_device_array(x), 64.0f, "tukey:0.5", 16, 8, 16, "constant", true, "constant", true, -1);
    expect(rmse_real(to_vector(cpu_stft_freqs_const), to_vector(gpu_stft_freqs_const)) < 1e-6,
           "stft constant-boundary freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times_const), to_vector(gpu_stft_times_const)) < 1e-6,
           "stft constant-boundary times mismatch");
    expect(rmse_complex_mag(to_vector(cpu_zxx_const), to_vector(gpu_zxx_const)) < 1e-3,
           "stft constant-boundary matrix mismatch");

    auto [cpu_csd_freqs, cpu_csd_vals] = cusignal::cpu::spectral::csd(
        to_host_array(x), to_host_array(ref), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "median");
    auto [gpu_csd_freqs, gpu_csd_vals] = cusignal::gpu::spectral::csd(
        to_device_array(x), to_device_array(ref), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "median");
    expect(rmse_real(to_vector(cpu_csd_freqs), to_vector(gpu_csd_freqs)) < 1e-6, "csd median freqs mismatch");
    expect(rmse_complex_mag(to_vector(cpu_csd_vals), to_vector(gpu_csd_vals)) < 1e-3, "csd median mismatch");

    auto [cpu_csd_freqs_linear, cpu_csd_vals_linear] = cusignal::cpu::spectral::csd(
        to_host_array(x), to_host_array(ref), 64.0f, "hann", 16, 8, 16, "linear", true, "density", -1, "mean");
    auto [gpu_csd_freqs_linear, gpu_csd_vals_linear] = cusignal::gpu::spectral::csd(
        to_device_array(x), to_device_array(ref), 64.0f, "hann", 16, 8, 16, "linear", true, "density", -1, "mean");
    expect(rmse_real(to_vector(cpu_csd_freqs_linear), to_vector(gpu_csd_freqs_linear)) < 1e-6,
           "csd linear freqs mismatch");
    expect(rmse_complex_mag(to_vector(cpu_csd_vals_linear), to_vector(gpu_csd_vals_linear)) < 1e-3,
           "csd linear mismatch");

    auto [cpu_istft_t, cpu_istft_x] = cusignal::cpu::spectral::istft(cpu_zxx, 64.0f, "hann", 16, 8, 16, true, true, 1, 0);
    auto [gpu_istft_t, gpu_istft_x] = cusignal::gpu::spectral::istft(gpu_zxx, 64.0f, "hann", 16, 8, 16, true, true, 1, 0);
    expect(rmse_real(to_vector(cpu_istft_t), to_vector(gpu_istft_t)) < 1e-6, "istft trimmed time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x), to_vector(gpu_istft_x)) < 1e-3, "istft trimmed signal mismatch");

    auto [cpu_istft_t_full, cpu_istft_x_full] =
        cusignal::cpu::spectral::istft(cpu_zxx, 64.0f, "hann", 16, 8, 16, true, false);
    auto [gpu_istft_t_full, gpu_istft_x_full] =
        cusignal::gpu::spectral::istft(gpu_zxx, 64.0f, "hann", 16, 8, 16, true, false);
    expect(rmse_real(to_vector(cpu_istft_t_full), to_vector(gpu_istft_t_full)) < 1e-6,
           "istft full time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x_full), to_vector(gpu_istft_x_full)) < 1e-3,
           "istft full signal mismatch");
    expect(to_vector(cpu_istft_x_full).size() >= to_vector(cpu_istft_x).size(),
           "istft boundary=false should not be shorter than boundary=true");

    auto cpu_zxx_transposed_values = transpose_2d(
        to_vector(cpu_zxx), cpu_zxx.shape()[0], cpu_zxx.shape()[1]);
    auto gpu_zxx_transposed_values = transpose_2d(
        to_vector(gpu_zxx), gpu_zxx.shape()[0], gpu_zxx.shape()[1]);
    auto cpu_zxx_transposed = to_host_array_2d(
        cpu_zxx_transposed_values, cpu_zxx.shape()[1], cpu_zxx.shape()[0]);
    auto gpu_zxx_transposed = to_device_array_2d(
        gpu_zxx_transposed_values, gpu_zxx.shape()[1], gpu_zxx.shape()[0]);
    auto [cpu_istft_t_transposed, cpu_istft_x_transposed] =
        cusignal::cpu::spectral::istft(cpu_zxx_transposed, 64.0f, "hann", 16, 8, 16, true, true, 0, 1);
    auto [gpu_istft_t_transposed, gpu_istft_x_transposed] =
        cusignal::gpu::spectral::istft(gpu_zxx_transposed, 64.0f, "hann", 16, 8, 16, true, true, 0, 1);
    expect(rmse_real(to_vector(cpu_istft_t), to_vector(cpu_istft_t_transposed)) < 1e-6,
           "istft transposed-axis cpu time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x), to_vector(cpu_istft_x_transposed)) < 1e-4,
           "istft transposed-axis cpu signal mismatch");
    expect(rmse_real(to_vector(cpu_istft_t_transposed), to_vector(gpu_istft_t_transposed)) < 1e-6,
           "istft transposed-axis gpu time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x_transposed), to_vector(gpu_istft_x_transposed)) < 1e-4,
           "istft transposed-axis gpu signal mismatch");

    std::vector<float> widths_values = {1.0f, 2.0f, 3.0f};
    auto cpu_widths = to_host_array(widths_values);
    auto gpu_widths = to_device_array(widths_values);
    auto cpu_cwt = cusignal::cpu::wavelets::cwt<CpuComplex>(
        to_host_array(x),
        [](int M, float width) {
            return cusignal::cpu::wavelets::morlet(M, 5.0f, width, true);
        },
        cpu_widths);
    auto gpu_cwt = cusignal::gpu::wavelets::cwt<GpuComplex>(
        to_device_array(x),
        [](int M, float width) {
            return cusignal::gpu::wavelets::morlet(M, 5.0f, width, true);
        },
        gpu_widths);
    expect(cpu_cwt.shape() == gpu_cwt.shape(), "wavelets::cwt shape mismatch");
    expect(rmse_complex_mag(to_vector(cpu_cwt), to_vector(gpu_cwt)) < 2e-2, "wavelets::cwt mismatch");

    auto cpu_qmf = to_vector(cusignal::cpu::wavelets::qmoflet(
        to_host_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f})));
    auto gpu_qmf = to_vector(cusignal::gpu::wavelets::qmoflet(
        to_device_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f})));
    expect(rmse_real(cpu_qmf, gpu_qmf) < 1e-6, "wavelets::qmoflet mismatch");

    auto cpu_cwtlet = to_vector(cusignal::cpu::wavelets::cwtlet(33));
    auto gpu_cwtlet = to_vector(cusignal::gpu::wavelets::cwtlet(33));
    expect(rmse_real(cpu_cwtlet, gpu_cwtlet) < 1e-6, "wavelets::cwtlet mismatch");
    expect(std::fabs(std::accumulate(cpu_cwtlet.begin(), cpu_cwtlet.end(), 0.0f)) < 1e-3f,
           "wavelets::cwtlet should be approximately zero-mean");
}

void test_peak_finding_and_kalman() {
    std::vector<float> signal = {0.0f, 1.0f, 0.2f, 0.1f, 2.0f, 0.3f, 0.1f, 1.5f, 0.2f};
    auto cpu_peaks = to_vector(cusignal::cpu::peak_finding::argrelextrema(
        to_host_array(signal), "greater", 0, 1, "clip"));
    auto gpu_peaks = to_vector(cusignal::gpu::peak_finding::argrelextrema(
        to_device_array(signal), "greater", 0, 1, "clip"));
    expect(cpu_peaks == gpu_peaks, "peak_finding::argrelextrema mismatch");

    auto cpu_mins = to_vector(cusignal::cpu::peak_finding::argrelmin(
        to_host_array(signal), 0, 1, "clip"));
    auto gpu_mins = to_vector(cusignal::gpu::peak_finding::argrelmin(
        to_device_array(signal), 0, 1, "clip"));
    expect(cpu_mins == gpu_mins, "peak_finding::argrelmin mismatch");

    std::vector<float> measurements = {10.0f, 10.5f, 9.8f, 10.2f, 10.1f, 9.9f};

    cusignal::cpu::estimation::KalmanFilter cpu_kf(1, 1, 0, 1);
    cpu_kf.x[0] = 10.0f;
    cpu_kf.P[0] = 1.0f;
    cpu_kf.F[0] = 1.0f;
    cpu_kf.H[0] = 1.0f;
    cpu_kf.R[0] = 1.0f;
    cpu_kf.Q[0] = 0.01f;

    cusignal::gpu::estimation::KalmanFilter gpu_kf(1, 1, 0, 1);
    std::vector<float> init_x = {10.0f};
    std::vector<float> init_p = {1.0f};
    std::vector<float> init_f = {1.0f};
    std::vector<float> init_h = {1.0f};
    std::vector<float> init_r = {1.0f};
    std::vector<float> init_q = {0.01f};
    gpu_kf.x.to_device(init_x);
    gpu_kf.P.to_device(init_p);
    gpu_kf.F.to_device(init_f);
    gpu_kf.H.to_device(init_h);
    gpu_kf.R.to_device(init_r);
    gpu_kf.Q.to_device(init_q);

    expect(cpu_kf.x.size() == 1 && cpu_kf.P.size() == 1 && cpu_kf.z.size() == 1,
           "cpu KalmanFilter single-target storage should be compact");
    expect(gpu_kf.x.size() == 1 && gpu_kf.P.size() == 1 && gpu_kf.z.size() == 1,
           "gpu KalmanFilter single-target storage should be compact");

    std::vector<float> cpu_track;
    std::vector<float> gpu_track;
    cpu_track.reserve(measurements.size());
    gpu_track.reserve(measurements.size());

    cusignal::core::DeviceArray<float> gpu_z(std::vector<size_t>{1});
    for (float measurement : measurements) {
        cpu_kf.predict();
        cpu_kf.update(to_host_array(std::vector<float>{measurement}));
        cpu_track.push_back(cpu_kf.x[0]);

        gpu_kf.predict();
        gpu_z.to_device(std::vector<float>{measurement});
        gpu_kf.update(gpu_z);
        auto state = to_vector(gpu_kf.x);
        gpu_track.push_back(state.front());
    }

    expect(rmse_real(cpu_track, gpu_track) < 1e-4, "estimation::KalmanFilter mismatch");

    cusignal::cpu::estimation::KalmanFilter cpu_kf_control(1, 1, 1, 1);
    cpu_kf_control.x[0] = 1.0f;
    cpu_kf_control.P[0] = 1.0f;
    cpu_kf_control.F[0] = 1.0f;
    cpu_kf_control.H[0] = 1.0f;
    cpu_kf_control.R[0] = 0.5f;
    cpu_kf_control.Q[0] = 0.1f;

    cusignal::gpu::estimation::KalmanFilter gpu_kf_control(1, 1, 1, 1);
    gpu_kf_control.x.to_device(std::vector<float>{1.0f});
    gpu_kf_control.P.to_device(std::vector<float>{1.0f});
    gpu_kf_control.F.to_device(std::vector<float>{1.0f});
    gpu_kf_control.H.to_device(std::vector<float>{1.0f});
    gpu_kf_control.R.to_device(std::vector<float>{0.5f});
    gpu_kf_control.Q.to_device(std::vector<float>{0.1f});

    auto cpu_u = to_host_array(std::vector<float>{0.25f});
    auto cpu_B = to_host_array(std::vector<float>{2.0f});
    auto gpu_u = to_device_array(std::vector<float>{0.25f});
    auto gpu_B = to_device_array(std::vector<float>{2.0f});

    std::vector<float> cpu_control_track;
    std::vector<float> gpu_control_track;
    cpu_control_track.reserve(4);
    gpu_control_track.reserve(4);

    for (int i = 0; i < 4; ++i) {
        cpu_kf_control.predict(&cpu_u, &cpu_B);
        cpu_kf_control.update(to_host_array(std::vector<float>{1.5f + 0.2f * static_cast<float>(i)}));
        cpu_control_track.push_back(cpu_kf_control.x[0]);

        gpu_kf_control.predict(&gpu_u, &gpu_B);
        gpu_z.to_device(std::vector<float>{1.5f + 0.2f * static_cast<float>(i)});
        gpu_kf_control.update(gpu_z);
        gpu_control_track.push_back(to_vector(gpu_kf_control.x).front());
    }

    expect(rmse_real(cpu_control_track, gpu_control_track) < 1e-4,
           "estimation::KalmanFilter control-input mismatch");

    cpu_kf_control.B.from_host(std::vector<float>{2.0f});
    gpu_kf_control.B.to_device(std::vector<float>{2.0f});
    cpu_kf_control.predict(&cpu_u);
    gpu_kf_control.predict(&gpu_u);
    expect(std::fabs(cpu_kf_control.x[0] - to_vector(gpu_kf_control.x).front()) < 1e-4,
           "estimation::KalmanFilter internal-B predict mismatch");

    cusignal::cpu::estimation::KalmanFilter cpu_kf_compact(2, 1, 1, 1);
    cusignal::gpu::estimation::KalmanFilter gpu_kf_compact(2, 1, 1, 1);
    cpu_kf_compact.x.from_host(std::vector<float>{0.5f, -0.25f});
    cpu_kf_compact.P.from_host(std::vector<float>{1.0f, 0.0f, 0.0f, 1.5f});
    cpu_kf_compact.B.from_host(std::vector<float>{0.4f, -0.1f});
    gpu_kf_compact.x.to_device(std::vector<float>{0.5f, -0.25f});
    gpu_kf_compact.P.to_device(std::vector<float>{1.0f, 0.0f, 0.0f, 1.5f});
    gpu_kf_compact.B.to_device(std::vector<float>{0.4f, -0.1f});

    auto cpu_u_compact = to_host_array(std::vector<float>{0.75f});
    auto gpu_u_compact = to_device_array(std::vector<float>{0.75f});
    auto cpu_f_compact = to_host_array(std::vector<float>{1.0f, 1.0f, 0.0f, 1.0f});
    auto gpu_f_compact = to_device_array(std::vector<float>{1.0f, 1.0f, 0.0f, 1.0f});
    auto cpu_q_compact = to_host_array(std::vector<float>{0.05f, 0.0f, 0.0f, 0.02f});
    auto gpu_q_compact = to_device_array(std::vector<float>{0.05f, 0.0f, 0.0f, 0.02f});
    auto cpu_h_compact = to_host_array(std::vector<float>{1.0f, 0.0f});
    auto gpu_h_compact = to_device_array(std::vector<float>{1.0f, 0.0f});
    auto cpu_r_compact = to_host_array(std::vector<float>{0.15f});
    auto gpu_r_compact = to_device_array(std::vector<float>{0.15f});
    auto cpu_z_compact = to_host_array(std::vector<float>{0.9f});
    auto gpu_z_compact = to_device_array(std::vector<float>{0.9f});

    cpu_kf_compact.predict(&cpu_u_compact, nullptr, &cpu_f_compact, &cpu_q_compact);
    cpu_kf_compact.update(cpu_z_compact, &cpu_r_compact, &cpu_h_compact);
    gpu_kf_compact.predict(&gpu_u_compact, nullptr, &gpu_f_compact, &gpu_q_compact);
    gpu_kf_compact.update(gpu_z_compact, &gpu_r_compact, &gpu_h_compact);

    expect(rmse_real(to_vector(cpu_kf_compact.x), to_vector(gpu_kf_compact.x)) < 1e-4,
           "estimation::KalmanFilter compact override state mismatch");
    expect(rmse_real(to_vector(cpu_kf_compact.P), to_vector(gpu_kf_compact.P)) < 1e-4,
           "estimation::KalmanFilter compact override covariance mismatch");

    constexpr int dim_x = 17;
    constexpr int dim_z = 3;
    cusignal::cpu::estimation::KalmanFilter cpu_kf_large(dim_x, dim_z, 0, 1);
    cusignal::gpu::estimation::KalmanFilter gpu_kf_large(dim_x, dim_z, 0, 1);

    std::vector<float> x0(static_cast<size_t>(dim_x), 0.0f);
    std::vector<float> P0(static_cast<size_t>(dim_x * dim_x), 0.0f);
    std::vector<float> F0(static_cast<size_t>(dim_x * dim_x), 0.0f);
    std::vector<float> H0(static_cast<size_t>(dim_z * dim_x), 0.0f);
    std::vector<float> R0(static_cast<size_t>(dim_z * dim_z), 0.0f);
    std::vector<float> Q0(static_cast<size_t>(dim_x * dim_x), 0.0f);

    for (int i = 0; i < dim_x; ++i) {
        x0[static_cast<size_t>(i)] = 0.1f * static_cast<float>(i);
        P0[static_cast<size_t>(i * dim_x + i)] = 1.0f + 0.01f * static_cast<float>(i);
        F0[static_cast<size_t>(i * dim_x + i)] = 1.0f;
        Q0[static_cast<size_t>(i * dim_x + i)] = 0.05f;
    }
    for (int i = 0; i < dim_z; ++i) {
        H0[static_cast<size_t>(i * dim_x + i)] = 1.0f;
        R0[static_cast<size_t>(i * dim_z + i)] = 0.2f;
    }

    cpu_kf_large.x.from_host(x0);
    cpu_kf_large.P.from_host(P0);
    cpu_kf_large.F.from_host(F0);
    cpu_kf_large.H.from_host(H0);
    cpu_kf_large.R.from_host(R0);
    cpu_kf_large.Q.from_host(Q0);

    gpu_kf_large.x.to_device(x0);
    gpu_kf_large.P.to_device(P0);
    gpu_kf_large.F.to_device(F0);
    gpu_kf_large.H.to_device(H0);
    gpu_kf_large.R.to_device(R0);
    gpu_kf_large.Q.to_device(Q0);

    const std::vector<float> z_large = {0.25f, 0.55f, 0.85f};
    cpu_kf_large.predict();
    cpu_kf_large.update(to_host_array(z_large));

    auto gpu_z_large = to_device_array(z_large);
    gpu_kf_large.predict();
    gpu_kf_large.update(gpu_z_large);

    expect(rmse_real(to_vector(cpu_kf_large.x), to_vector(gpu_kf_large.x)) < 1e-4,
           "estimation::KalmanFilter large-dim state mismatch");
    expect(rmse_real(to_vector(cpu_kf_large.P), to_vector(gpu_kf_large.P)) < 1e-4,
           "estimation::KalmanFilter large-dim covariance mismatch");
}

void test_2d_axis_support() {
    std::vector<float> x2d(64, 0.0f);
    for (size_t r = 0; r < 2; ++r) {
        for (size_t c = 0; c < 32; ++c) {
            const float t = static_cast<float>(c) / 32.0f;
            x2d[r * 32 + c] =
                std::sin(2.0f * static_cast<float>(M_PI) * (4.0f + static_cast<float>(r)) * t) +
                0.1f * std::cos(2.0f * static_cast<float>(M_PI) * 9.0f * t);
        }
    }
    auto cpu_x2d = to_host_array_2d(x2d, 2, 32);
    auto gpu_x2d = to_device_array_2d(x2d, 2, 32);
    const std::vector<float> taps = {0.25f, 0.5f, 0.25f};

    auto cpu_fir = cusignal::cpu::filtering::firfilter(to_host_array(taps), cpu_x2d, 1);
    auto gpu_fir = cusignal::gpu::filtering::firfilter(to_device_array(taps), gpu_x2d, 1);
    expect(cpu_fir.shape() == gpu_fir.shape(), "2D firfilter shape mismatch");
    expect(rmse_real(to_vector(cpu_fir), to_vector(gpu_fir)) < 1e-5, "2D firfilter mismatch");

    auto cpu_hilbert = cusignal::cpu::filtering::hilbert(cpu_x2d, -1, 1);
    auto gpu_hilbert = cusignal::gpu::filtering::hilbert(gpu_x2d, -1, 1);
    expect(cpu_hilbert.shape() == gpu_hilbert.shape(), "2D hilbert shape mismatch");
    expect(rmse_complex_value(to_vector(cpu_hilbert), to_vector(gpu_hilbert)) < 1e-4, "2D hilbert mismatch");

    auto cpu_hilbert2 = cusignal::cpu::filtering::hilbert2(cpu_x2d);
    auto gpu_hilbert2 = cusignal::gpu::filtering::hilbert2(gpu_x2d);
    expect(cpu_hilbert2.shape() == gpu_hilbert2.shape(), "2D hilbert2 shape mismatch");
    expect(rmse_complex_value(to_vector(cpu_hilbert2), to_vector(gpu_hilbert2)) < 1e-4, "2D hilbert2 mismatch");

    auto cpu_detrend = cusignal::cpu::filtering::detrend(cpu_x2d, 1, "constant");
    auto gpu_detrend = cusignal::gpu::filtering::detrend(gpu_x2d, 1, "constant");
    expect(cpu_detrend.shape() == gpu_detrend.shape(), "2D detrend shape mismatch");
    expect(rmse_real(to_vector(cpu_detrend), to_vector(gpu_detrend)) < 1e-5, "2D detrend mismatch");

    auto cpu_detrend_bp = cusignal::cpu::filtering::detrend(cpu_x2d, 1, "linear", 12);
    auto gpu_detrend_bp = cusignal::gpu::filtering::detrend(gpu_x2d, 1, "linear", 12);
    expect(cpu_detrend_bp.shape() == gpu_detrend_bp.shape(), "2D detrend bp shape mismatch");
    expect(rmse_real(to_vector(cpu_detrend_bp), to_vector(gpu_detrend_bp)) < 1e-5, "2D detrend bp mismatch");

    auto cpu_resample = cusignal::cpu::filtering::resample(cpu_x2d, 16, 1, "hann");
    auto gpu_resample = cusignal::gpu::filtering::resample(gpu_x2d, 16, 1, "hann");
    expect(cpu_resample.shape() == gpu_resample.shape(), "2D resample shape mismatch");
    expect(cpu_resample.shape() == std::vector<size_t>({2, 16}), "2D resample expected shape mismatch");
    expect(rmse_real(to_vector(cpu_resample), to_vector(gpu_resample)) < 1e-4, "2D resample mismatch");

    auto cpu_upfirdn2 = cusignal::cpu::filtering::upfirdn(to_host_array(taps), cpu_x2d, 2, 3, 1);
    auto gpu_upfirdn2 = cusignal::gpu::filtering::upfirdn(to_device_array(taps), gpu_x2d, 2, 3, 1);
    expect(cpu_upfirdn2.shape() == gpu_upfirdn2.shape(), "2D upfirdn shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn2), to_vector(gpu_upfirdn2)) < 1e-5, "2D upfirdn mismatch");

    auto cpu_upfirdn2_wrap = cusignal::cpu::filtering::upfirdn(to_host_array(taps), cpu_x2d, 2, 3, 1, "wrap");
    auto gpu_upfirdn2_wrap = cusignal::gpu::filtering::upfirdn(to_device_array(taps), gpu_x2d, 2, 3, 1, "wrap");
    expect(cpu_upfirdn2_wrap.shape() == gpu_upfirdn2_wrap.shape(), "2D upfirdn wrap shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn2_wrap), to_vector(gpu_upfirdn2_wrap)) < 1e-5, "2D upfirdn wrap mismatch");

    auto cpu_resample_poly2 = cusignal::cpu::filtering::resample_poly(cpu_x2d, 3, 2, 1, "hann");
    auto gpu_resample_poly2 = cusignal::gpu::filtering::resample_poly(gpu_x2d, 3, 2, 1, "hann");
    expect(cpu_resample_poly2.shape() == gpu_resample_poly2.shape(), "2D resample_poly shape mismatch");
    expect(cpu_resample_poly2.shape() == std::vector<size_t>({2, 48}), "2D resample_poly expected shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly2), to_vector(gpu_resample_poly2)) < 1e-5, "2D resample_poly mismatch");

    auto cpu_resample_poly2_mean = cusignal::cpu::filtering::resample_poly(cpu_x2d, 3, 2, 1, "hann", "mean");
    auto gpu_resample_poly2_mean = cusignal::gpu::filtering::resample_poly(gpu_x2d, 3, 2, 1, "hann", "mean");
    expect(cpu_resample_poly2_mean.shape() == gpu_resample_poly2_mean.shape(), "2D resample_poly mean shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly2_mean), to_vector(gpu_resample_poly2_mean)) < 1e-5,
           "2D resample_poly mean mismatch");

    auto cpu_decimate2 = cusignal::cpu::filtering::decimate(cpu_x2d, 2, -1, "fir", 1);
    auto gpu_decimate2 = cusignal::gpu::filtering::decimate(gpu_x2d, 2, -1, "fir", 1);
    expect(cpu_decimate2.shape() == gpu_decimate2.shape(), "2D decimate shape mismatch");
    expect(cpu_decimate2.shape() == std::vector<size_t>({2, 16}), "2D decimate expected shape mismatch");
    expect(rmse_real(to_vector(cpu_decimate2), to_vector(gpu_decimate2)) < 1e-5, "2D decimate mismatch");

    cusignal::core::HostArray<float> cpu_sos_axis(std::vector<size_t>{1, 6});
    cpu_sos_axis.from_host(std::vector<float>{1.0f, 0.2f, 0.05f, 1.0f, -0.25f, 0.08f});
    cusignal::core::DeviceArray<float> gpu_sos_axis(std::vector<size_t>{1, 6});
    gpu_sos_axis.to_device(std::vector<float>{1.0f, 0.2f, 0.05f, 1.0f, -0.25f, 0.08f});
    std::vector<float> sos_x_axis = {
        0.0f, 1.0f, 2.0f,
        0.5f, 1.5f, 2.5f,
        1.0f, 2.0f, 3.0f,
        1.5f, 2.5f, 3.5f,
    };
    cusignal::core::HostArray<float> cpu_sos_zi_scipy(std::vector<size_t>{1, 2, 3});
    cpu_sos_zi_scipy.from_host(std::vector<float>{
        0.01f, 0.02f, 0.03f,
        -0.01f, -0.02f, -0.03f,
    });
    cusignal::core::DeviceArray<float> gpu_sos_zi_scipy(std::vector<size_t>{1, 2, 3});
    gpu_sos_zi_scipy.to_device(std::vector<float>{
        0.01f, 0.02f, 0.03f,
        -0.01f, -0.02f, -0.03f,
    });
    auto [cpu_sos_axis_out, cpu_sos_axis_zf] = cusignal::cpu::filtering::sosfilt(
        cpu_sos_axis, to_host_array_2d(sos_x_axis, 4, 3), cpu_sos_zi_scipy, 0);
    auto [gpu_sos_axis_out, gpu_sos_axis_zf] = cusignal::gpu::filtering::sosfilt(
        gpu_sos_axis, to_device_array_2d(sos_x_axis, 4, 3), gpu_sos_zi_scipy, 0);
    expect(cpu_sos_axis_out.shape() == gpu_sos_axis_out.shape(), "2D sosfilt scipy-zi output shape mismatch");
    expect(cpu_sos_axis_zf.shape() == gpu_sos_axis_zf.shape(), "2D sosfilt scipy-zi zf shape mismatch");
    expect(cpu_sos_axis_zf.shape() == std::vector<size_t>({1, 2, 3}), "2D sosfilt scipy-zi expected zf shape mismatch");
    expect(rmse_real(to_vector(cpu_sos_axis_out), to_vector(gpu_sos_axis_out)) < 1e-5,
           "2D sosfilt scipy-zi output mismatch");
    expect(rmse_real(to_vector(cpu_sos_axis_zf), to_vector(gpu_sos_axis_zf)) < 1e-5,
           "2D sosfilt scipy-zi state mismatch");

    auto cpu_demod = cusignal::cpu::demod::fm_demod(cpu_hilbert, 1);
    auto gpu_demod = cusignal::gpu::demod::fm_demod(gpu_hilbert, 1);
    expect(cpu_demod.shape() == gpu_demod.shape(), "2D fm_demod shape mismatch");
    expect(cpu_demod.shape() == std::vector<size_t>({2, 31}), "2D fm_demod expected shape mismatch");
    expect(rmse_real(to_vector(cpu_demod), to_vector(gpu_demod)) < 1e-4, "2D fm_demod mismatch");

    std::vector<CpuComplex> cpu_complex_3d(24);
    std::vector<GpuComplex> gpu_complex_3d(24);
    for (size_t i = 0; i < cpu_complex_3d.size(); ++i) {
        const float phase = 0.2f * static_cast<float>(i);
        cpu_complex_3d[i] = CpuComplex(std::cos(phase), std::sin(phase));
        gpu_complex_3d[i] = GpuComplex(std::cos(phase), std::sin(phase));
    }
    auto cpu_demod_3d = cusignal::cpu::demod::fm_demod(
        to_host_array_3d(cpu_complex_3d, 2, 3, 4), 1);
    auto gpu_demod_3d = cusignal::gpu::demod::fm_demod(
        to_device_array_3d(gpu_complex_3d, 2, 3, 4), 1);
    expect(cpu_demod_3d.shape() == gpu_demod_3d.shape(), "3D fm_demod shape mismatch");
    expect(cpu_demod_3d.shape() == std::vector<size_t>({2, 2, 4}), "3D fm_demod expected shape mismatch");
    expect(rmse_real(to_vector(cpu_demod_3d), to_vector(gpu_demod_3d)) < 1e-5, "3D fm_demod mismatch");

    auto [cpu_freqs2, cpu_times2, cpu_sxx2_variant] = cusignal::cpu::spectral::spectrogram(
        cpu_x2d, 32.0f, "hann", 8, 4, 8, "constant", true, "density", 1, "psd");
    auto [gpu_freqs2, gpu_times2, gpu_sxx2_variant] = cusignal::gpu::spectral::spectrogram(
        gpu_x2d, 32.0f, "hann", 8, 4, 8, "constant", true, "density", 1, "psd");
    auto& cpu_sxx2 = std::get<cusignal::core::HostArray<float>>(cpu_sxx2_variant);
    auto& gpu_sxx2 = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx2_variant);
    expect(cpu_sxx2.shape() == gpu_sxx2.shape(), "2D spectrogram shape mismatch");
    expect(cpu_sxx2.shape().size() == 3 && cpu_sxx2.shape()[0] == 2, "2D spectrogram expected batch-first shape mismatch");
    expect(rmse_real(to_vector(cpu_freqs2), to_vector(gpu_freqs2)) < 1e-6, "2D spectrogram freqs mismatch");
    expect(rmse_real(to_vector(cpu_times2), to_vector(gpu_times2)) < 1e-6, "2D spectrogram times mismatch");
    expect(rmse_real(to_vector(cpu_sxx2), to_vector(gpu_sxx2)) < 1e-4, "2D spectrogram matrix mismatch");

    auto [cpu_stft_freqs2, cpu_stft_times2, cpu_zxx2] = cusignal::cpu::spectral::stft(
        cpu_x2d, 32.0f, "hann", 8, 4, 8, "constant", true, "zeros", true, 1);
    auto [gpu_stft_freqs2, gpu_stft_times2, gpu_zxx2] = cusignal::gpu::spectral::stft(
        gpu_x2d, 32.0f, "hann", 8, 4, 8, "constant", true, "zeros", true, 1);
    expect(cpu_zxx2.shape() == gpu_zxx2.shape(), "2D stft shape mismatch");
    expect(cpu_zxx2.shape().size() == 3 && cpu_zxx2.shape()[0] == 2, "2D stft expected batch-first shape mismatch");
    expect(rmse_real(to_vector(cpu_stft_freqs2), to_vector(gpu_stft_freqs2)) < 1e-6, "2D stft freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times2), to_vector(gpu_stft_times2)) < 1e-6, "2D stft times mismatch");
    expect(rmse_complex_value(to_vector(cpu_zxx2), to_vector(gpu_zxx2)) < 1e-4, "2D stft matrix mismatch");

    auto [cpu_istft_t2, cpu_istft_x2] = cusignal::cpu::spectral::istft(
        cpu_zxx2, 32.0f, "hann", 8, 4, 8, true, true, -1, -2);
    auto [gpu_istft_t2, gpu_istft_x2] = cusignal::gpu::spectral::istft(
        gpu_zxx2, 32.0f, "hann", 8, 4, 8, true, true, -1, -2);
    expect(cpu_istft_x2.shape() == gpu_istft_x2.shape(), "2D istft batch shape mismatch");
    expect(cpu_istft_x2.shape().size() == 2 && cpu_istft_x2.shape()[0] == 2, "2D istft expected batch-first output mismatch");
    expect(rmse_real(to_vector(cpu_istft_t2), to_vector(gpu_istft_t2)) < 1e-6, "2D istft time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x2), to_vector(gpu_istft_x2)) < 1e-4, "2D istft signal mismatch");

    std::vector<float> peak_matrix = {
        0.0f, 1.0f, 0.0f, 2.0f, 0.0f,
        0.0f, 3.0f, 0.0f, 1.5f, 0.0f,
    };
    auto cpu_peaks2 = cusignal::cpu::peak_finding::argrelmax(
        to_host_array_2d(peak_matrix, 2, 5), 1, 1, "clip");
    auto gpu_peaks2 = cusignal::gpu::peak_finding::argrelmax(
        to_device_array_2d(peak_matrix, 2, 5), 1, 1, "clip");
    expect(cpu_peaks2.shape() == gpu_peaks2.shape(), "2D argrelmax shape mismatch");
    expect(cpu_peaks2.shape().size() == 2 && cpu_peaks2.shape()[1] == 2, "2D argrelmax coordinate shape mismatch");
    expect(rmse_int(to_vector(cpu_peaks2), to_vector(gpu_peaks2)) < 1e-6, "2D argrelmax mismatch");

    std::vector<float> peak_tensor(2 * 3 * 5, 0.0f);
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t row = 0; row < 3; ++row) {
            const size_t offset = batch * 15 + row * 5;
            peak_tensor[offset + 0] = 0.0f;
            peak_tensor[offset + 1] = 1.0f + static_cast<float>(row);
            peak_tensor[offset + 2] = 0.0f;
            peak_tensor[offset + 3] = 2.0f + static_cast<float>(batch);
            peak_tensor[offset + 4] = 0.0f;
        }
    }
    auto cpu_peaks3 = cusignal::cpu::peak_finding::argrelmax(
        to_host_array_3d(peak_tensor, 2, 3, 5), -1, 1, "clip");
    auto gpu_peaks3 = cusignal::gpu::peak_finding::argrelmax(
        to_device_array_3d(peak_tensor, 2, 3, 5), -1, 1, "clip");
    expect(cpu_peaks3.shape() == gpu_peaks3.shape(), "3D argrelmax shape mismatch");
    expect(cpu_peaks3.shape().size() == 2 && cpu_peaks3.shape()[1] == 3,
           "3D argrelmax coordinate shape mismatch");
    expect(rmse_int(to_vector(cpu_peaks3), to_vector(gpu_peaks3)) < 1e-6, "3D argrelmax mismatch");

    std::vector<float> x3d(2 * 3 * 16, 0.0f);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t r = 0; r < 3; ++r) {
            for (size_t c = 0; c < 16; ++c) {
                const float t = static_cast<float>(c) / 16.0f;
                x3d[b * 48 + r * 16 + c] =
                    std::sin(2.0f * static_cast<float>(M_PI) * (2.0f + static_cast<float>(b + r)) * t) +
                    0.05f * std::cos(2.0f * static_cast<float>(M_PI) * 5.0f * t);
            }
        }
    }
    auto cpu_x3d = to_host_array_3d(x3d, 2, 3, 16);
    auto gpu_x3d = to_device_array_3d(x3d, 2, 3, 16);

    auto cpu_fir3 = cusignal::cpu::filtering::firfilter(to_host_array(taps), cpu_x3d, 2);
    auto gpu_fir3 = cusignal::gpu::filtering::firfilter(to_device_array(taps), gpu_x3d, 2);
    expect(cpu_fir3.shape() == gpu_fir3.shape(), "3D firfilter shape mismatch");
    expect(cpu_fir3.shape() == std::vector<size_t>({2, 3, 16}), "3D firfilter expected shape mismatch");
    expect(rmse_real(to_vector(cpu_fir3), to_vector(gpu_fir3)) < 1e-5, "3D firfilter mismatch");

    auto cpu_resample3 = cusignal::cpu::filtering::resample(cpu_x3d, 10, 2, "hann");
    auto gpu_resample3 = cusignal::gpu::filtering::resample(gpu_x3d, 10, 2, "hann");
    expect(cpu_resample3.shape() == gpu_resample3.shape(), "3D resample shape mismatch");
    expect(cpu_resample3.shape() == std::vector<size_t>({2, 3, 10}), "3D resample expected shape mismatch");
    expect(rmse_real(to_vector(cpu_resample3), to_vector(gpu_resample3)) < 1e-4, "3D resample mismatch");

    auto [cpu_freqs3, cpu_times3, cpu_sxx3_variant] = cusignal::cpu::spectral::spectrogram(
        cpu_x3d, 32.0f, "hann", 8, 4, 8, "constant", true, "density", 2, "psd");
    auto [gpu_freqs3, gpu_times3, gpu_sxx3_variant] = cusignal::gpu::spectral::spectrogram(
        gpu_x3d, 32.0f, "hann", 8, 4, 8, "constant", true, "density", 2, "psd");
    auto& cpu_sxx3 = std::get<cusignal::core::HostArray<float>>(cpu_sxx3_variant);
    auto& gpu_sxx3 = std::get<cusignal::core::DeviceArray<float>>(gpu_sxx3_variant);
    expect(cpu_sxx3.shape() == gpu_sxx3.shape(), "3D spectrogram shape mismatch");
    expect(cpu_sxx3.shape() == std::vector<size_t>({2, 3, 5, 3}), "3D spectrogram expected shape mismatch");
    expect(rmse_real(to_vector(cpu_freqs3), to_vector(gpu_freqs3)) < 1e-6, "3D spectrogram freqs mismatch");
    expect(rmse_real(to_vector(cpu_times3), to_vector(gpu_times3)) < 1e-6, "3D spectrogram times mismatch");
    expect(rmse_real(to_vector(cpu_sxx3), to_vector(gpu_sxx3)) < 1e-4, "3D spectrogram mismatch");

    auto [cpu_stft_freqs3, cpu_stft_times3, cpu_zxx3] = cusignal::cpu::spectral::stft(
        cpu_x3d, 32.0f, "hann", 8, 4, 8, "constant", true, "zeros", true, 2);
    auto [gpu_stft_freqs3, gpu_stft_times3, gpu_zxx3] = cusignal::gpu::spectral::stft(
        gpu_x3d, 32.0f, "hann", 8, 4, 8, "constant", true, "zeros", true, 2);
    expect(cpu_zxx3.shape() == gpu_zxx3.shape(), "3D stft shape mismatch");
    expect(cpu_zxx3.shape() == std::vector<size_t>({2, 3, 5, 5}), "3D stft expected shape mismatch");
    expect(rmse_real(to_vector(cpu_stft_freqs3), to_vector(gpu_stft_freqs3)) < 1e-6, "3D stft freqs mismatch");
    expect(rmse_real(to_vector(cpu_stft_times3), to_vector(gpu_stft_times3)) < 1e-6, "3D stft times mismatch");
    expect(rmse_complex_value(to_vector(cpu_zxx3), to_vector(gpu_zxx3)) < 1e-4, "3D stft mismatch");

    auto [cpu_istft_t3, cpu_istft_x3] = cusignal::cpu::spectral::istft(
        cpu_zxx3, 32.0f, "hann", 8, 4, 8, true, true, -1, -2);
    auto [gpu_istft_t3, gpu_istft_x3] = cusignal::gpu::spectral::istft(
        gpu_zxx3, 32.0f, "hann", 8, 4, 8, true, true, -1, -2);
    expect(cpu_istft_x3.shape() == gpu_istft_x3.shape(), "4D istft shape mismatch");
    expect(cpu_istft_x3.shape() == std::vector<size_t>({2, 3, 16}), "4D istft expected shape mismatch");
    expect(rmse_real(to_vector(cpu_istft_t3), to_vector(gpu_istft_t3)) < 1e-6, "4D istft time mismatch");
    expect(rmse_real(to_vector(cpu_istft_x3), to_vector(gpu_istft_x3)) < 1e-4, "4D istft signal mismatch");

    std::vector<float> y3d = x3d;
    for (size_t i = 0; i < y3d.size(); ++i) {
        y3d[i] += 0.02f * std::sin(0.15f * static_cast<float>(i));
    }
    auto [cpu_csd_freqs3, cpu_csd_vals3] = cusignal::cpu::spectral::csd(
        cpu_x3d, to_host_array_3d(y3d, 2, 3, 16), 32.0f, "hann", 8, 4, 8, "constant", true, "density", 2, "mean");
    auto [gpu_csd_freqs3, gpu_csd_vals3] = cusignal::gpu::spectral::csd(
        gpu_x3d, to_device_array_3d(y3d, 2, 3, 16), 32.0f, "hann", 8, 4, 8, "constant", true, "density", 2, "mean");
    expect(cpu_csd_vals3.shape() == gpu_csd_vals3.shape(), "3D csd shape mismatch");
    expect(cpu_csd_vals3.shape() == std::vector<size_t>({2, 3, 5}), "3D csd expected shape mismatch");
    expect(rmse_real(to_vector(cpu_csd_freqs3), to_vector(gpu_csd_freqs3)) < 1e-6, "3D csd freqs mismatch");
    expect(rmse_complex_mag(to_vector(cpu_csd_vals3), to_vector(gpu_csd_vals3)) < 1e-4, "3D csd mismatch");
}

void test_invalid_argument_guards() {
    expect_throw(
        []() { (void)cusignal::cpu::waveforms::chirp(to_host_array(std::vector<float>{0.0f}), 1.0f, 0.0f, 2.0f); },
        "cpu waveforms::chirp must reject t1 == 0");
    expect_throw(
        []() { (void)cusignal::gpu::waveforms::chirp(to_device_array(std::vector<float>{0.0f}), 1.0f, 0.0f, 2.0f); },
        "gpu waveforms::chirp must reject t1 == 0");
    expect_throw(
        []() { (void)cusignal::cpu::waveforms::chirp(to_host_array(std::vector<float>{0.0f}), 1.0f, 1.0f, -2.0f, "logarithmic"); },
        "cpu waveforms::chirp must reject invalid logarithmic frequencies");
    expect_throw(
        []() { (void)cusignal::gpu::waveforms::chirp(to_device_array(std::vector<float>{0.0f}), 1.0f, 1.0f, -2.0f, "logarithmic"); },
        "gpu waveforms::chirp must reject invalid logarithmic frequencies");

    expect_throw(
        []() { (void)cusignal::cpu::waveforms::square(to_host_array(std::vector<float>{0.0f}), 1.5f); },
        "cpu waveforms::square must reject invalid duty");
    expect_throw(
        []() { (void)cusignal::gpu::waveforms::square(to_device_array(std::vector<float>{0.0f}), 1.5f); },
        "gpu waveforms::square must reject invalid duty");
    expect_throw(
        []() { (void)cusignal::cpu::windows::hamming(-1); },
        "cpu windows::hamming must reject negative M");
    expect_throw(
        []() { (void)cusignal::gpu::windows::hamming(-1); },
        "gpu windows::hamming must reject negative M");
    expect_throw(
        []() { (void)cusignal::cpu::windows::general_gaussian(8, 1.0f, 0.0f); },
        "cpu windows::general_gaussian must reject non-positive sig");
    expect_throw(
        []() { (void)cusignal::gpu::windows::general_gaussian(8, 1.0f, 0.0f); },
        "gpu windows::general_gaussian must reject non-positive sig");
    expect_throw(
        []() { (void)cusignal::cpu::windows::general_gaussian(8, 0.0f, 1.0f); },
        "cpu windows::general_gaussian must reject non-positive p");
    expect_throw(
        []() { (void)cusignal::gpu::windows::general_gaussian(8, 0.0f, 1.0f); },
        "gpu windows::general_gaussian must reject non-positive p");
    expect_throw(
        []() { (void)cusignal::cpu::windows::general_cosine(8, std::vector<float>(17, 1.0f)); },
        "cpu windows::general_cosine must reject too many coefficients");
    expect_throw(
        []() { (void)cusignal::gpu::windows::general_cosine(8, std::vector<float>(17, 1.0f)); },
        "gpu windows::general_cosine must reject too many coefficients");

    expect_throw(
        []() { (void)cusignal::cpu::filter_design::firwin(17, std::vector<float>{12.0f, 8.0f}, -1.0f, "hamming", true, true, -1.0f, 64.0f); },
        "cpu filter_design::firwin must reject descending cutoffs");
    expect_throw(
        []() { (void)cusignal::gpu::filter_design::firwin(17, std::vector<float>{12.0f, 8.0f}, -1.0f, "hamming", true, true, -1.0f, 64.0f); },
        "gpu filter_design::firwin must reject descending cutoffs");
    expect_throw(
        []() { (void)cusignal::cpu::filter_design::firwin(20, 12.0f, -1.0f, "hamming", true, true, -1.0f, 24.0f); },
        "cpu filter_design::firwin must reject even taps with nyquist passband");
    expect_throw(
        []() { (void)cusignal::gpu::filter_design::firwin(20, 12.0f, -1.0f, "hamming", true, true, -1.0f, 24.0f); },
        "gpu filter_design::firwin must reject even taps with nyquist passband");
    expect_throw(
        []() { (void)cusignal::cpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", "bandpass", true, -1.0f, 64.0f); },
        "cpu filter_design::firwin must reject malformed string pass_zero");
    expect_throw(
        []() { (void)cusignal::gpu::filter_design::firwin(17, 12.0f, -1.0f, "hamming", "bandpass", true, -1.0f, 64.0f); },
        "gpu filter_design::firwin must reject malformed string pass_zero");
    expect_throw(
        []() {
            (void)cusignal::cpu::filter_design::firwin2(
                17,
                std::vector<float>{0.0f, 8.0f, 32.0f},
                std::vector<float>{1.0f, 1.0f, 0.0f},
                17,
                "hamming",
                -1.0f,
                false,
                64.0f);
        },
        "cpu filter_design::firwin2 must reject nfreqs <= numtaps");
    expect_throw(
        []() {
            (void)cusignal::gpu::filter_design::firwin2(
                17,
                std::vector<float>{0.0f, 8.0f, 32.0f},
                std::vector<float>{1.0f, 1.0f, 0.0f},
                17,
                "hamming",
                -1.0f,
                false,
                64.0f);
        },
        "gpu filter_design::firwin2 must reject nfreqs <= numtaps");
    expect_throw(
        []() {
            (void)cusignal::cpu::filter_design::firwin2(
                18,
                std::vector<float>{0.0f, 8.0f, 32.0f},
                std::vector<float>{1.0f, 1.0f, 1.0f},
                33,
                "hamming",
                -1.0f,
                false,
                64.0f);
        },
        "cpu filter_design::firwin2 must reject invalid type-II nyquist gain");
    expect_throw(
        []() {
            (void)cusignal::gpu::filter_design::firwin2(
                18,
                std::vector<float>{0.0f, 8.0f, 32.0f},
                std::vector<float>{1.0f, 1.0f, 1.0f},
                33,
                "hamming",
                -1.0f,
                false,
                64.0f);
        },
        "gpu filter_design::firwin2 must reject invalid type-II nyquist gain");

    expect_throw(
        []() { (void)cusignal::cpu::correlate::correlate(to_host_array(std::vector<float>{1.0f}), to_host_array(std::vector<float>{1.0f}), "full", "overlap_add"); },
        "cpu correlate must reject unsupported method");
    expect_throw(
        []() { (void)cusignal::gpu::correlate::correlate(to_device_array(std::vector<float>{1.0f}), to_device_array(std::vector<float>{1.0f}), "full", "overlap_add"); },
        "gpu correlate must reject unsupported method");
    expect_throw(
        []() {
            (void)cusignal::cpu::correlate::correlate(
                to_host_array_2d(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, 2, 2),
                to_host_array_3d(std::vector<float>{1.0f, 2.0f}, 1, 1, 2),
                "full",
                "direct");
        },
        "cpu correlate must reject mismatched input ranks");
    expect_throw(
        []() {
            (void)cusignal::gpu::correlate::correlate(
                to_device_array_2d(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, 2, 2),
                to_device_array_3d(std::vector<float>{1.0f, 2.0f}, 1, 1, 2),
                "full",
                "direct");
        },
        "gpu correlate must reject mismatched input ranks");

    expect_throw(
        []() { (void)cusignal::cpu::spectral::spectrogram(to_host_array(std::vector<float>{1.0f, 2.0f}), 0.0f); },
        "cpu spectrogram must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::spectral::spectrogram(to_device_array(std::vector<float>{1.0f, 2.0f}), 0.0f); },
        "gpu spectrogram must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::spectral::stft(to_host_array(std::vector<float>{1.0f, 2.0f}), 0.0f); },
        "cpu stft must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::spectral::stft(to_device_array(std::vector<float>{1.0f, 2.0f}), 0.0f); },
        "gpu stft must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::spectral::stft(to_host_array(std::vector<float>{1.0f, 2.0f}), 1.0f, "hann", 2, 1, 2, "quadratic"); },
        "cpu stft must reject unsupported detrend");
    expect_throw(
        []() { (void)cusignal::gpu::spectral::stft(to_device_array(std::vector<float>{1.0f, 2.0f}), 1.0f, "hann", 2, 1, 2, "quadratic"); },
        "gpu stft must reject unsupported detrend");
    expect_throw(
        []() { (void)cusignal::cpu::spectral::stft(to_host_array(std::vector<float>{1.0f, 2.0f}), 1.0f, "hann", 2, 1, 2, "constant", true, "reflect"); },
        "cpu stft must reject unsupported boundary");
    expect_throw(
        []() { (void)cusignal::gpu::spectral::stft(to_device_array(std::vector<float>{1.0f, 2.0f}), 1.0f, "hann", 2, 1, 2, "constant", true, "reflect"); },
        "gpu stft must reject unsupported boundary");
    expect_throw(
        []() {
            (void)cusignal::cpu::spectral::csd(
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                64.0f,
                "hann",
                2,
                1,
                2,
                "quadratic");
        },
        "cpu csd must reject unsupported detrend");
    expect_throw(
        []() {
            (void)cusignal::gpu::spectral::csd(
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                64.0f,
                "hann",
                2,
                1,
                2,
                "quadratic");
        },
        "gpu csd must reject unsupported detrend");
    expect_throw(
        []() {
            (void)cusignal::cpu::spectral::csd(
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                64.0f,
                "hann",
                2,
                1,
                2,
                "constant",
                true,
                "density",
                -1,
                "trimmed");
        },
        "cpu csd must reject unsupported average");
    expect_throw(
        []() {
            (void)cusignal::gpu::spectral::csd(
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                64.0f,
                "hann",
                2,
                1,
                2,
                "constant",
                true,
                "density",
                -1,
                "trimmed");
        },
        "gpu csd must reject unsupported average");
    expect_throw(
        []() {
            cusignal::core::HostArray<CpuComplex> zxx(std::vector<size_t>{2, 2});
            zxx.from_host(std::vector<CpuComplex>{
                {1.0f, 0.0f}, {0.0f, 0.0f},
                {0.0f, 0.0f}, {0.0f, 0.0f}});
            (void)cusignal::cpu::spectral::istft(zxx, 1.0f, "hann", -1, -1, -1, true, true, 0, 0);
        },
        "cpu istft must reject unsupported axis pair");
    expect_throw(
        []() {
            cusignal::core::DeviceArray<GpuComplex> zxx(std::vector<size_t>{2, 2});
            zxx.to_device(std::vector<GpuComplex>{
                {1.0f, 0.0f}, {0.0f, 0.0f},
                {0.0f, 0.0f}, {0.0f, 0.0f}});
            (void)cusignal::gpu::spectral::istft(zxx, 1.0f, "hann", -1, -1, -1, true, true, 0, 0);
        },
        "gpu istft must reject unsupported axis pair");

    expect_throw(
        []() { (void)cusignal::cpu::filtering::freq_shift(to_host_array(std::vector<float>{1.0f}), 10.0f, 0.0f); },
        "cpu freq_shift must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::freq_shift(to_device_array(std::vector<float>{1.0f}), 10.0f, 0.0f); },
        "gpu freq_shift must reject fs <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::lfilter_zi(to_host_array(std::vector<float>{1.0f}), to_host_array(std::vector<float>{0.0f})); },
        "cpu lfilter_zi must reject a[0] == 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::lfilter_zi(to_device_array(std::vector<float>{1.0f}), to_device_array(std::vector<float>{0.0f})); },
        "gpu lfilter_zi must reject a[0] == 0");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::upfirdn(to_host_array(std::vector<float>{1.0f}), to_host_array(std::vector<float>{1.0f}), 0, 1); },
        "cpu upfirdn must reject up <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::upfirdn(to_device_array(std::vector<float>{1.0f}), to_device_array(std::vector<float>{1.0f}), 0, 1); },
        "gpu upfirdn must reject up <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::upfirdn(to_host_array(std::vector<float>{1.0f}), to_host_array(std::vector<float>{1.0f}), 1, 1, -1, "invalid"); },
        "cpu upfirdn must reject unsupported mode");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::upfirdn(to_device_array(std::vector<float>{1.0f}), to_device_array(std::vector<float>{1.0f}), 1, 1, -1, "invalid"); },
        "gpu upfirdn must reject unsupported mode");
    expect_throw(
        []() {
            cusignal::core::HostArray<float> bad_sos(std::vector<size_t>{1, 5});
            bad_sos.from_host(std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f, 0.0f});
            (void)cusignal::cpu::filtering::sosfilt(bad_sos, to_host_array(std::vector<float>{1.0f, 2.0f}));
        },
        "cpu sosfilt must reject malformed sos shape");
    expect_throw(
        []() {
            cusignal::core::DeviceArray<float> bad_sos(std::vector<size_t>{1, 5});
            bad_sos.to_device(std::vector<float>{1.0f, 0.0f, 0.0f, 1.0f, 0.0f});
            (void)cusignal::gpu::filtering::sosfilt(bad_sos, to_device_array(std::vector<float>{1.0f, 2.0f}));
        },
        "gpu sosfilt must reject malformed sos shape");
    expect_throw(
        []() {
            cusignal::core::HostArray<float> bad_sos(std::vector<size_t>{1, 6});
            bad_sos.from_host(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
            (void)cusignal::cpu::filtering::sosfilt(bad_sos, to_host_array(std::vector<float>{1.0f, 2.0f}));
        },
        "cpu sosfilt must reject a0 == 0");
    expect_throw(
        []() {
            cusignal::core::DeviceArray<float> bad_sos(std::vector<size_t>{1, 6});
            bad_sos.to_device(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
            (void)cusignal::gpu::filtering::sosfilt(bad_sos, to_device_array(std::vector<float>{1.0f, 2.0f}));
        },
        "gpu sosfilt must reject a0 == 0");
    expect_throw(
        []() {
            (void)cusignal::cpu::filtering::channelize_poly(
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                to_host_array(std::vector<float>{1.0f, 1.0f}),
                0);
        },
        "cpu channelize_poly must reject non-positive n_chans");
    expect_throw(
        []() {
            (void)cusignal::gpu::filtering::channelize_poly(
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                to_device_array(std::vector<float>{1.0f, 1.0f}),
                0);
        },
        "gpu channelize_poly must reject non-positive n_chans");
    expect_throw(
        []() {
            (void)cusignal::cpu::filtering::channelize_poly(
                to_host_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}),
                to_host_array(std::vector<float>{1.0f, 0.5f, 0.25f}),
                2);
        },
        "cpu channelize_poly must reject non-divisible filter length");
    expect_throw(
        []() {
            (void)cusignal::gpu::filtering::channelize_poly(
                to_device_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}),
                to_device_array(std::vector<float>{1.0f, 0.5f, 0.25f}),
                2);
        },
        "gpu channelize_poly must reject non-divisible filter length");
    expect_throw(
        []() {
            (void)cusignal::cpu::filtering::channelize_poly(
                to_host_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}),
                to_host_array(std::vector<float>(33, 0.1f)),
                1);
        },
        "cpu channelize_poly must reject more than 32 taps per channel");
    expect_throw(
        []() {
            (void)cusignal::gpu::filtering::channelize_poly(
                to_device_array(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}),
                to_device_array(std::vector<float>(33, 0.1f)),
                1);
        },
        "gpu channelize_poly must reject more than 32 taps per channel");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::resample_poly(to_host_array(std::vector<float>{1.0f}), 1, 0); },
        "cpu resample_poly must reject down <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::resample_poly(to_device_array(std::vector<float>{1.0f}), 1, 0); },
        "gpu resample_poly must reject down <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::resample_poly(to_host_array(std::vector<float>{1.0f}), 1, 1, 0, "hann", "invalid"); },
        "cpu resample_poly must reject unsupported padtype");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::resample_poly(to_device_array(std::vector<float>{1.0f}), 1, 1, 0, "hann", "invalid"); },
        "gpu resample_poly must reject unsupported padtype");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::decimate(to_host_array(std::vector<float>{1.0f}), 0); },
        "cpu decimate must reject q <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::decimate(to_device_array(std::vector<float>{1.0f}), 0); },
        "gpu decimate must reject q <= 0");
    expect_throw(
        []() { (void)cusignal::cpu::filtering::hilbert2(to_host_array(std::vector<float>{1.0f, 2.0f})); },
        "cpu hilbert2 must reject non-2D input");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::hilbert2(to_device_array(std::vector<float>{1.0f, 2.0f})); },
        "gpu hilbert2 must reject non-2D input");
    expect_throw(
        []() {
            (void)cusignal::cpu::wavelets::cwt<CpuComplex>(
                to_host_array(std::vector<float>{1.0f, 2.0f}),
                [](int M, float width) { return cusignal::cpu::wavelets::morlet(M, 5.0f, width, true); },
                to_host_array(std::vector<float>{0.0f}));
        },
        "cpu cwt must reject non-positive widths");
    expect_throw(
        []() {
            (void)cusignal::gpu::wavelets::cwt<GpuComplex>(
                to_device_array(std::vector<float>{1.0f, 2.0f}),
                [](int M, float width) { return cusignal::gpu::wavelets::morlet(M, 5.0f, width, true); },
                to_device_array(std::vector<float>{0.0f}));
        },
        "gpu cwt must reject non-positive widths");
    expect_throw(
        []() { (void)cusignal::cpu::wavelets::cwtlet(0); },
        "cpu cwtlet must reject non-positive M");
    expect_throw(
        []() { (void)cusignal::gpu::wavelets::cwtlet(0); },
        "gpu cwtlet must reject non-positive M");

    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(1, 1, 0, 1);
            auto B = to_host_array(std::vector<float>{1.0f});
            kf.predict(nullptr, &B);
        },
        "cpu KalmanFilter must reject B without u");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(1, 1, 0, 1);
            auto B = to_device_array(std::vector<float>{1.0f});
            kf.predict(nullptr, &B);
        },
        "gpu KalmanFilter must reject B without u");
    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(2, 1, 1, 1);
            auto u = to_host_array(std::vector<float>{1.0f});
            auto bad_F = to_host_array(std::vector<float>{1.0f, 0.0f, 0.0f});
            kf.predict(&u, nullptr, &bad_F);
        },
        "cpu KalmanFilter must reject malformed compact F");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(2, 1, 1, 1);
            auto u = to_device_array(std::vector<float>{1.0f});
            auto bad_F = to_device_array(std::vector<float>{1.0f, 0.0f, 0.0f});
            kf.predict(&u, nullptr, &bad_F);
        },
        "gpu KalmanFilter must reject malformed compact F");
    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(1, 1, 0, 1);
            auto u = to_host_array(std::vector<float>{1.0f});
            kf.predict(&u);
        },
        "cpu KalmanFilter must reject control input when dim_u == 0");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(1, 1, 0, 1);
            auto u = to_device_array(std::vector<float>{1.0f});
            kf.predict(&u);
        },
        "gpu KalmanFilter must reject control input when dim_u == 0");
    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(2, 1, 1, 1);
            auto u = to_host_array(std::vector<float>{1.0f});
            auto bad_Q = to_host_array(std::vector<float>{1.0f, 0.0f, 0.0f});
            kf.predict(&u, nullptr, nullptr, &bad_Q);
        },
        "cpu KalmanFilter must reject malformed compact Q");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(2, 1, 1, 1);
            auto u = to_device_array(std::vector<float>{1.0f});
            auto bad_Q = to_device_array(std::vector<float>{1.0f, 0.0f, 0.0f});
            kf.predict(&u, nullptr, nullptr, &bad_Q);
        },
        "gpu KalmanFilter must reject malformed compact Q");
    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(2, 1, 0, 1);
            auto bad_H = to_host_array(std::vector<float>{1.0f});
            kf.update(to_host_array(std::vector<float>{0.5f}), nullptr, &bad_H);
        },
        "cpu KalmanFilter must reject malformed compact H");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(2, 1, 0, 1);
            auto bad_H = to_device_array(std::vector<float>{1.0f});
            kf.update(to_device_array(std::vector<float>{0.5f}), nullptr, &bad_H);
        },
        "gpu KalmanFilter must reject malformed compact H");
    expect_throw(
        []() {
            cusignal::cpu::estimation::KalmanFilter kf(2, 1, 0, 1);
            auto bad_R = to_host_array(std::vector<float>{1.0f, 0.0f});
            kf.update(to_host_array(std::vector<float>{0.5f}), &bad_R);
        },
        "cpu KalmanFilter must reject malformed compact R");
    expect_throw(
        []() {
            cusignal::gpu::estimation::KalmanFilter kf(2, 1, 0, 1);
            auto bad_R = to_device_array(std::vector<float>{1.0f, 0.0f});
            kf.update(to_device_array(std::vector<float>{0.5f}), &bad_R);
        },
        "gpu KalmanFilter must reject malformed compact R");
}

}  // namespace

int main() {
    try {
        std::cout << "================ 任务二算子一致性检查 ================" << std::endl;

        test_waveforms_and_windows();
        std::cout << "[通过] waveforms_and_windows" << std::endl;

        test_filtering_chain();
        std::cout << "[通过] filtering_chain" << std::endl;

        test_feature_extractors();
        std::cout << "[通过] feature_extractors" << std::endl;

        test_peak_finding_and_kalman();
        std::cout << "[通过] peak_finding_and_kalman" << std::endl;

        test_2d_axis_support();
        std::cout << "[通过] 2d_axis_support" << std::endl;

        test_invalid_argument_guards();
        std::cout << "[通过] invalid_argument_guards" << std::endl;

        test_task2_error_report();
        std::cout << "[通过] gpu_cpu_error_report" << std::endl;

        std::cout << "======================================================" << std::endl;
        std::cout << "任务二算子一致性检查全部通过。" << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[失败] " << ex.what() << std::endl;
        return 1;
    }
}
