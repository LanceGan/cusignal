#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "cnpy.h"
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

namespace {

using Complex = std::complex<float>;

template <typename T>
std::vector<T> to_vector(const cusignal::core::HostArray<T>& array) {
    std::vector<T> out;
    array.to_host(out);
    return out;
}

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

std::vector<float> add_three_signals(const std::vector<float>& a,
                                     const std::vector<float>& b,
                                     const std::vector<float>& c) {
    std::vector<float> out(a.size(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + 2.0f * b[i] + 0.5f * c[i];
    }
    return out;
}

std::vector<float> add_interference_and_noise(const std::vector<float>& target,
                                              const std::vector<float>& t,
                                              float interference_freq) {
    std::vector<float> out(target.size(), 0.0f);
    for (size_t i = 0; i < target.size(); ++i) {
        const float deterministic_noise =
            0.35f * std::sin(2.0f * static_cast<float>(M_PI) * 37.0f * t[i]) +
            0.20f * std::cos(2.0f * static_cast<float>(M_PI) * 73.0f * t[i]);
        const float interference = 3.0f * std::sin(2.0f * static_cast<float>(M_PI) * interference_freq * t[i]);
        out[i] = target[i] + interference + deterministic_noise;
    }
    return out;
}

std::vector<float> convolve_same(const std::vector<float>& x, const std::vector<float>& h) {
    const int N = static_cast<int>(x.size());
    const int M = static_cast<int>(h.size());
    const int center = M / 2;
    std::vector<float> out(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            const int xi = i + j - center;
            if (xi >= 0 && xi < N) {
                sum += x[static_cast<size_t>(xi)] * h[static_cast<size_t>(M - 1 - j)];
            }
        }
        out[static_cast<size_t>(i)] = sum;
    }
    return out;
}

std::vector<float> pad_last_sample(const std::vector<float>& in, size_t target_size) {
    std::vector<float> out = in;
    if (out.empty()) {
        out.resize(target_size, 0.0f);
        return out;
    }
    while (out.size() < target_size) {
        out.push_back(out.back());
    }
    return out;
}

std::vector<float> clamp_finite(const std::vector<float>& in, float lo, float hi, float fallback) {
    std::vector<float> out = in;
    for (float& v : out) {
        if (!std::isfinite(v)) {
            v = fallback;
        }
        v = std::min(std::max(v, lo), hi);
    }
    return out;
}

std::vector<double> complex_magnitude_matrix(const std::vector<Complex>& matrix) {
    std::vector<double> out(matrix.size(), 0.0);
    for (size_t i = 0; i < matrix.size(); ++i) {
        out[i] = std::abs(matrix[i]);
    }
    return out;
}

}  // namespace

int main() {
    std::cout << "========== [TASK 2][CPU] 多域特征提取与定位系统启动 ==========" << std::endl;

    const float fs = 1000.0f;
    const float T = 2.0f;
    const int N = static_cast<int>(fs * T);
    const float dt = 1.0f / fs;

    auto t = cusignal::cpu::waveforms::linspace(0.0f, T, N, false);
    auto t_host = to_vector(t);

    auto total_start = std::chrono::steady_clock::now();

    std::cout << "[1/6] 正在生成三波形组合回波..." << std::endl;
    auto stage_start = std::chrono::steady_clock::now();
    auto sig_chirp = cusignal::cpu::waveforms::chirp(t, 10.0f, T, 50.0f, "linear", 0.0f);
    std::vector<float> t_centered = t_host;
    for (float& v : t_centered) {
        v -= 1.0f;
    }
    auto t_shifted = to_host_array_1d(t_centered);
    auto sig_gauss = cusignal::cpu::waveforms::gausspulse(t_shifted, 5.0f);

    std::vector<float> square_phase(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        square_phase[static_cast<size_t>(i)] = 2.0f * static_cast<float>(M_PI) * 2.0f * t_host[static_cast<size_t>(i)];
    }
    auto sig_square = cusignal::cpu::waveforms::square(to_host_array_1d(square_phase));

    auto target_signal = add_three_signals(to_vector(sig_chirp), to_vector(sig_gauss), to_vector(sig_square));
    auto rx_signal = add_interference_and_noise(target_signal, t_host, 150.0f);
    const auto t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    std::cout << "[2/6] 正在执行窗函数 + FIR 设计 + 去噪滤波..." << std::endl;
    stage_start = std::chrono::steady_clock::now();
    const int numtaps = 51;
    auto win_hamming = cusignal::cpu::windows::hamming(numtaps);
    auto taps_ideal = cusignal::cpu::filter_design::firwin(numtaps, 80.0f, -1.0f, "boxcar", true, true, -1.0f, fs);
    auto taps_host = to_vector(taps_ideal);
    auto win_host = to_vector(win_hamming);
    for (int i = 0; i < numtaps; ++i) {
        taps_host[static_cast<size_t>(i)] *= win_host[static_cast<size_t>(i)];
    }
    auto taps = to_host_array_1d(taps_host);
    auto filtered_signal = cusignal::cpu::filtering::firfilter(taps, to_host_array_1d(rx_signal));
    auto filtered_host = to_vector(filtered_signal);
    const auto t2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    std::cout << "[3/6] 正在执行 B 样条平滑..." << std::endl;
    stage_start = std::chrono::steady_clock::now();
    std::vector<float> spline_axis_host(21);
    for (int i = 0; i < 21; ++i) {
        spline_axis_host[static_cast<size_t>(i)] = static_cast<float>(i - 10);
    }
    auto spline_kernel = cusignal::cpu::bsplines::gauss_spline(to_host_array_1d(spline_axis_host), 3);
    auto spline_kernel_host = to_vector(spline_kernel);
    const float kernel_sum = std::accumulate(spline_kernel_host.begin(), spline_kernel_host.end(), 0.0f);
    for (float& v : spline_kernel_host) {
        v /= kernel_sum;
    }
    auto smoothed_host = convolve_same(filtered_host, spline_kernel_host);
    auto smoothed_signal = to_host_array_1d(smoothed_host);
    const auto t3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    std::cout << "[4/6] 正在提取多域联合特征..." << std::endl;
    stage_start = std::chrono::steady_clock::now();
    auto [freqs, times, sxx] = cusignal::cpu::spectral::spectrogram(
        smoothed_signal, fs, "hann", 128, 64, 128, "constant", true, "density", -1, "psd");
    auto analytic_signal = cusignal::cpu::filtering::hilbert(smoothed_signal);
    auto demod_signal = cusignal::cpu::demod::fm_demod(analytic_signal);
    auto demod_host = pad_last_sample(to_vector(demod_signal), smoothed_host.size());
    for (float& v : demod_host) {
        v *= fs / (2.0f * static_cast<float>(M_PI));
    }
    auto corr_signal = cusignal::cpu::correlate::correlate(smoothed_signal, to_host_array_1d(target_signal), "same");

    std::vector<float> widths_host(30);
    for (int i = 0; i < 30; ++i) {
        widths_host[static_cast<size_t>(i)] = static_cast<float>(i + 1);
    }
    auto widths = to_host_array_1d(widths_host);
    auto cwt_matrix = cusignal::cpu::wavelets::cwt<Complex>(
        smoothed_signal,
        [](int M, float width) {
            return cusignal::cpu::wavelets::morlet(M, 5.0f, width, true);
        },
        widths);
    const auto t4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    std::cout << "[5/6] 正在基于互相关特征定位关键峰值..." << std::endl;
    stage_start = std::chrono::steady_clock::now();
    auto local_max_indices = cusignal::cpu::peak_finding::argrelextrema(corr_signal, "greater", 0, 50, "clip");
    auto corr_host = to_vector(corr_signal);
    auto local_max_host = to_vector(local_max_indices);
    const float peak_threshold = corr_host.empty() ? 0.0f : (*std::max_element(corr_host.begin(), corr_host.end()) * 0.5f);
    std::vector<int> peak_indices;
    for (int idx : local_max_host) {
        if (idx >= 0 && idx < static_cast<int>(corr_host.size()) && corr_host[static_cast<size_t>(idx)] > peak_threshold) {
            peak_indices.push_back(idx);
        }
    }
    const auto t5 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    std::cout << "[6/6] 正在执行 Kalman 参数估计..." << std::endl;
    stage_start = std::chrono::steady_clock::now();
    auto clean_demod_host = clamp_finite(demod_host, 0.0f, 100.0f, 10.0f);
    cusignal::cpu::estimation::KalmanFilter kf(1, 1, 0, 1);
    kf.x[0] = 10.0f;
    kf.P[0] = 1.0f;
    kf.F[0] = 1.0f;
    kf.H[0] = 1.0f;
    kf.R[0] = 1.0f;
    kf.Q[0] = 0.01f;

    std::vector<float> estimated_freq(clean_demod_host.size(), 0.0f);
    for (size_t i = 0; i < clean_demod_host.size(); ++i) {
        kf.predict();
        auto z = to_host_array_1d(std::vector<float>{clean_demod_host[i]});
        kf.update(z);
        estimated_freq[i] = kf.x[0];
    }
    const auto t6 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stage_start).count();

    auto freqs_host = to_vector(freqs);
    auto times_host = to_vector(times);
    auto sxx_host = to_vector(sxx);
    auto sxx_shape = sxx.shape();
    auto cwt_host = to_vector(cwt_matrix);
    auto cwt_shape = cwt_matrix.shape();

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - total_start).count();

    const float tracked_mean = estimated_freq.empty()
                                   ? 0.0f
                                   : std::accumulate(estimated_freq.begin(), estimated_freq.end(), 0.0f) /
                                         static_cast<float>(estimated_freq.size());
    const float first_peak_time = peak_indices.empty() ? -1.0f : peak_indices.front() * dt;
    const float sxx_peak = sxx_host.empty() ? 0.0f : *std::max_element(sxx_host.begin(), sxx_host.end());

    std::vector<float> cwt_mag(cwt_host.size(), 0.0f);
    for (size_t i = 0; i < cwt_host.size(); ++i) {
        cwt_mag[i] = std::abs(cwt_host[i]);
    }
    const float cwt_peak = cwt_mag.empty() ? 0.0f : *std::max_element(cwt_mag.begin(), cwt_mag.end());

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n================ TASK2 CPU 对账报告 ================" << std::endl;
    std::cout << "显著峰值个数: " << peak_indices.size() << std::endl;
    if (first_peak_time >= 0.0f) {
        std::cout << "首个显著特征点位置: " << peak_indices.front() << " (t=" << first_peak_time << " s)" << std::endl;
    }
    std::cout << "频谱图尺寸: " << sxx_shape[0] << " x " << sxx_shape[1] << std::endl;
    std::cout << "小波矩阵尺寸: " << cwt_shape[0] << " x " << cwt_shape[1] << std::endl;
    std::cout << "Kalman 跟踪均值: " << tracked_mean << " Hz" << std::endl;
    std::cout << "Spectrogram 最大能量: " << sxx_peak << std::endl;
    std::cout << "CWT 最大响应幅值: " << cwt_peak << std::endl;
    std::cout << "===================================================" << std::endl;

    std::cout << "\n================ [TASK 2][CPU] 阶段耗时统计 ================" << std::endl;
    std::cout << "波形生成与回波模拟: " << t1 << " ms" << std::endl;
    std::cout << "滤波器设计与去噪: " << t2 << " ms" << std::endl;
    std::cout << "B 样条平滑: " << t3 << " ms" << std::endl;
    std::cout << "多域特征提取: " << t4 << " ms" << std::endl;
    std::cout << "峰值定位: " << t5 << " ms" << std::endl;
    std::cout << "Kalman 参数估计: " << t6 << " ms" << std::endl;
    std::cout << "总耗时: " << total_ms << " ms" << std::endl;
    std::cout << "===========================================================" << std::endl;

    std::filesystem::create_directories("../datas/task2");
    cnpy::npy_save("../datas/task2/cpu_target_signal.npy", target_signal.data(), {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpu_rx_signal.npy", rx_signal.data(), {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpu_filtered_signal.npy", filtered_host.data(), {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpu_smoothed_signal.npy", smoothed_host.data(), {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpu_demod_signal.npy", clean_demod_host.data(), {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpu_corr_signal.npy", corr_host.data(), {corr_host.size()}, "w");
    cnpy::npy_save("../datas/task2/cpu_estimated_freq.npy", estimated_freq.data(), {estimated_freq.size()}, "w");
    cnpy::npy_save("../datas/task2/cpu_peak_indices.npy", peak_indices.data(), {peak_indices.size()}, "w");
    cnpy::npy_save("../datas/task2/cpu_sxx_freqs.npy", freqs_host.data(), {freqs_host.size()}, "w");
    cnpy::npy_save("../datas/task2/cpu_sxx_times.npy", times_host.data(), {times_host.size()}, "w");
    cnpy::npy_save("../datas/task2/cpu_sxx_matrix.npy", sxx_host.data(), {sxx_shape[0], sxx_shape[1]}, "w");
    cnpy::npy_save("../datas/task2/cpu_cwt_abs_matrix.npy", cwt_mag.data(), {cwt_shape[0], cwt_shape[1]}, "w");

    std::cout << "任务二 CPU 中间结果已导出到 ../datas/task2" << std::endl;
    return 0;
}
