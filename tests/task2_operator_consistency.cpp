#include <cmath>
#include <complex>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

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

using CpuComplex = std::complex<float>;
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
        const double lhs_mag = std::abs(lhs[i]);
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

std::vector<float> make_time_axis(float fs, int n) {
    std::vector<float> t(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        t[static_cast<size_t>(i)] = static_cast<float>(i) / fs;
    }
    return t;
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

    auto cpu_upfirdn = cusignal::cpu::filtering::upfirdn(
        to_host_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_host_array(rx), 2, 3);
    auto gpu_upfirdn = cusignal::gpu::filtering::upfirdn(
        to_device_array(std::vector<float>{0.25f, 0.5f, 0.25f}), to_device_array(rx), 2, 3);
    expect(cpu_upfirdn.shape() == gpu_upfirdn.shape(), "filtering::upfirdn shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn), to_vector(gpu_upfirdn)) < 1e-5,
           "filtering::upfirdn mismatch");

    auto cpu_resample_poly = cusignal::cpu::filtering::resample_poly(to_host_array(rx), 3, 2, 0, "hann");
    auto gpu_resample_poly = cusignal::gpu::filtering::resample_poly(to_device_array(rx), 3, 2, 0, "hann");
    expect(cpu_resample_poly.shape() == gpu_resample_poly.shape(), "filtering::resample_poly shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly), to_vector(gpu_resample_poly)) < 1e-5,
           "filtering::resample_poly mismatch");

    auto cpu_decimated = cusignal::cpu::filtering::decimate(to_host_array(rx), 2, -1, "fir");
    auto gpu_decimated = cusignal::gpu::filtering::decimate(to_device_array(rx), 2, -1, "fir");
    expect(cpu_decimated.shape() == gpu_decimated.shape(), "filtering::decimate shape mismatch");
    expect(rmse_real(to_vector(cpu_decimated), to_vector(gpu_decimated)) < 1e-5,
           "filtering::decimate mismatch");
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

    auto cpu_resample = cusignal::cpu::filtering::resample(cpu_x2d, 16, 1, "hann");
    auto gpu_resample = cusignal::gpu::filtering::resample(gpu_x2d, 16, 1, "hann");
    expect(cpu_resample.shape() == gpu_resample.shape(), "2D resample shape mismatch");
    expect(cpu_resample.shape() == std::vector<size_t>({2, 16}), "2D resample expected shape mismatch");
    expect(rmse_real(to_vector(cpu_resample), to_vector(gpu_resample)) < 1e-4, "2D resample mismatch");

    auto cpu_upfirdn2 = cusignal::cpu::filtering::upfirdn(to_host_array(taps), cpu_x2d, 2, 3, 1);
    auto gpu_upfirdn2 = cusignal::gpu::filtering::upfirdn(to_device_array(taps), gpu_x2d, 2, 3, 1);
    expect(cpu_upfirdn2.shape() == gpu_upfirdn2.shape(), "2D upfirdn shape mismatch");
    expect(rmse_real(to_vector(cpu_upfirdn2), to_vector(gpu_upfirdn2)) < 1e-5, "2D upfirdn mismatch");

    auto cpu_resample_poly2 = cusignal::cpu::filtering::resample_poly(cpu_x2d, 3, 2, 1, "hann");
    auto gpu_resample_poly2 = cusignal::gpu::filtering::resample_poly(gpu_x2d, 3, 2, 1, "hann");
    expect(cpu_resample_poly2.shape() == gpu_resample_poly2.shape(), "2D resample_poly shape mismatch");
    expect(cpu_resample_poly2.shape() == std::vector<size_t>({2, 48}), "2D resample_poly expected shape mismatch");
    expect(rmse_real(to_vector(cpu_resample_poly2), to_vector(gpu_resample_poly2)) < 1e-5, "2D resample_poly mismatch");

    auto cpu_decimate2 = cusignal::cpu::filtering::decimate(cpu_x2d, 2, -1, "fir", 1);
    auto gpu_decimate2 = cusignal::gpu::filtering::decimate(gpu_x2d, 2, -1, "fir", 1);
    expect(cpu_decimate2.shape() == gpu_decimate2.shape(), "2D decimate shape mismatch");
    expect(cpu_decimate2.shape() == std::vector<size_t>({2, 16}), "2D decimate expected shape mismatch");
    expect(rmse_real(to_vector(cpu_decimate2), to_vector(gpu_decimate2)) < 1e-5, "2D decimate mismatch");

    auto cpu_demod = cusignal::cpu::demod::fm_demod(cpu_hilbert, 1);
    auto gpu_demod = cusignal::gpu::demod::fm_demod(gpu_hilbert, 1);
    expect(cpu_demod.shape() == gpu_demod.shape(), "2D fm_demod shape mismatch");
    expect(cpu_demod.shape() == std::vector<size_t>({2, 31}), "2D fm_demod expected shape mismatch");
    expect(rmse_real(to_vector(cpu_demod), to_vector(gpu_demod)) < 1e-4, "2D fm_demod mismatch");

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
            cusignal::core::HostArray<std::complex<float>> zxx(std::vector<size_t>{2, 2});
            zxx.from_host(std::vector<std::complex<float>>{
                {1.0f, 0.0f}, {0.0f, 0.0f},
                {0.0f, 0.0f}, {0.0f, 0.0f}});
            (void)cusignal::cpu::spectral::istft(zxx, 1.0f, "hann", -1, -1, -1, true, true, 0, 1);
        },
        "cpu istft must reject unsupported axis pair");
    expect_throw(
        []() {
            cusignal::core::DeviceArray<GpuComplex> zxx(std::vector<size_t>{2, 2});
            zxx.to_device(std::vector<GpuComplex>{
                {1.0f, 0.0f}, {0.0f, 0.0f},
                {0.0f, 0.0f}, {0.0f, 0.0f}});
            (void)cusignal::gpu::spectral::istft(zxx, 1.0f, "hann", -1, -1, -1, true, true, 0, 1);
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
        []() { (void)cusignal::cpu::filtering::resample_poly(to_host_array(std::vector<float>{1.0f}), 1, 0); },
        "cpu resample_poly must reject down <= 0");
    expect_throw(
        []() { (void)cusignal::gpu::filtering::resample_poly(to_device_array(std::vector<float>{1.0f}), 1, 0); },
        "gpu resample_poly must reject down <= 0");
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
        test_waveforms_and_windows();
        std::cout << "[PASS] waveforms_and_windows" << std::endl;

        test_filtering_chain();
        std::cout << "[PASS] filtering_chain" << std::endl;

        test_feature_extractors();
        std::cout << "[PASS] feature_extractors" << std::endl;

        test_peak_finding_and_kalman();
        std::cout << "[PASS] peak_finding_and_kalman" << std::endl;

        test_2d_axis_support();
        std::cout << "[PASS] 2d_axis_support" << std::endl;

        test_invalid_argument_guards();
        std::cout << "[PASS] invalid_argument_guards" << std::endl;

        std::cout << "All task2 operator consistency checks passed." << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << std::endl;
        return 1;
    }
}
