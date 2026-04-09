#include <cmath>
#include <complex>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <thrust/complex.h>

#include "cusignal/core/device_array.h"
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
using GpuComplex = thrust::complex<float>;

void expect(bool condition, const std::string& message) {
    if (!condition) {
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

    auto cpu_lags = to_vector(cusignal::cpu::correlate::correlation_lags(8, 3, "same"));
    auto gpu_lags = to_vector(cusignal::gpu::correlate::correlation_lags(8, 3, "same"));
    expect(cpu_lags == gpu_lags, "correlate::correlation_lags mismatch");

    auto [cpu_freqs, cpu_times, cpu_sxx] = cusignal::cpu::spectral::spectrogram(
        to_host_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    auto [gpu_freqs, gpu_times, gpu_sxx] = cusignal::gpu::spectral::spectrogram(
        to_device_array(x), 64.0f, "hann", 16, 8, 16, "constant", true, "density", -1, "psd");
    expect(cpu_sxx.shape() == gpu_sxx.shape(), "spectral::spectrogram shape mismatch");
    expect(rmse_real(to_vector(cpu_freqs), to_vector(gpu_freqs)) < 1e-6, "spectrogram freqs mismatch");
    expect(rmse_real(to_vector(cpu_times), to_vector(gpu_times)) < 1e-6, "spectrogram times mismatch");
    expect(rmse_real(to_vector(cpu_sxx), to_vector(gpu_sxx)) < 1e-3, "spectrogram matrix mismatch");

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

    std::vector<float> cpu_track;
    std::vector<float> gpu_track;
    cpu_track.reserve(measurements.size());
    gpu_track.reserve(measurements.size());

    cusignal::core::DeviceArray<float> gpu_z(std::vector<size_t>{1, 1, 1});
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

        std::cout << "All task2 operator consistency checks passed." << std::endl;
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << std::endl;
        return 1;
    }
}
