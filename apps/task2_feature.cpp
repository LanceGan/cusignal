#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <limits>
#include <filesystem>
#include <iomanip>
#include <thrust/complex.h>
#include "cnpy.h"

// 引入我们的基础库
#include "cusignal/gpu/waveforms.h"
#include "cusignal/gpu/windows.h"
#include "cusignal/gpu/filter_design.h"
#include "cusignal/gpu/filtering.h"
#include "cusignal/gpu/bsplines.h"
#include "cusignal/gpu/demod.h"
#include "cusignal/gpu/correlate.h"
#include "cusignal/gpu/spectral.h"
#include "cusignal/gpu/wavelets.h"
#include "cusignal/gpu/peak_finding.h"
#include "cusignal/gpu/estimation.h"
#include "cusignal/core/device_array.h"
#include "cusignal/gpu/utility.h"

namespace {

template <typename T>
std::vector<T> to_host(const cusignal::core::DeviceArray<T>& arr)
{
    std::vector<T> host(arr.size());
    arr.to_host(host);
    return host;
}

template <typename T>
cusignal::core::DeviceArray<T> to_device_1d(const std::vector<T>& host)
{
    cusignal::core::DeviceArray<T> out(std::vector<size_t>{host.size()});
    out.to_device(host);
    return out;
}

std::vector<float> build_time_axis(float fs, int N)
{
    std::vector<float> t(N);
    for (int i = 0; i < N; ++i) {
        t[i] = static_cast<float>(i) / fs;
    }
    return t;
}

std::vector<float> add_three_signals(const std::vector<float>& a,
                                     const std::vector<float>& b,
                                     const std::vector<float>& c)
{
    std::vector<float> out(a.size(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + 2.0f * b[i] + 0.5f * c[i];
    }
    return out;
}

std::vector<float> add_interference_and_noise(const std::vector<float>& target,
                                              const std::vector<float>& t,
                                              float interference_freq)
{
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

std::vector<float> normalize_kernel(std::vector<float> kernel)
{
    float sum = std::accumulate(kernel.begin(), kernel.end(), 0.0f);
    if (std::fabs(sum) > 1e-8f) {
        for (float& v : kernel) {
            v /= sum;
        }
    }
    return kernel;
}

std::vector<float> convolve_same(const std::vector<float>& x, const std::vector<float>& h)
{
    const int N = static_cast<int>(x.size());
    const int M = static_cast<int>(h.size());
    const int center = M / 2;
    std::vector<float> out(N, 0.0f);
    for (int i = 0; i < N; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < M; ++j) {
            const int xi = i + j - center;
            if (xi >= 0 && xi < N) {
                sum += x[xi] * h[M - 1 - j];
            }
        }
        out[i] = sum;
    }
    return out;
}

std::vector<float> magnitude_matrix_column_max(
    const std::vector<thrust::complex<float>>& matrix,
    size_t rows,
    size_t cols)
{
    std::vector<float> out(cols, 0.0f);
    for (size_t c = 0; c < cols; ++c) {
        float best = 0.0f;
        for (size_t r = 0; r < rows; ++r) {
            const auto& v = matrix[r * cols + c];
            best = std::max(best, std::sqrt(v.real() * v.real() + v.imag() * v.imag()));
        }
        out[c] = best;
    }
    return out;
}

std::vector<double> magnitude_matrix(
    const std::vector<thrust::complex<float>>& matrix)
{
    std::vector<double> out(matrix.size(), 0.0);
    for (size_t i = 0; i < matrix.size(); ++i) {
        const auto& v = matrix[i];
        out[i] = std::sqrt(static_cast<double>(v.real()) * static_cast<double>(v.real()) +
                           static_cast<double>(v.imag()) * static_cast<double>(v.imag()));
    }
    return out;
}

std::vector<float> pad_last_sample(const std::vector<float>& in, size_t target_size)
{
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

std::vector<float> clamp_finite(const std::vector<float>& in, float lo, float hi, float fallback)
{
    std::vector<float> out = in;
    for (float& v : out) {
        if (!std::isfinite(v)) {
            v = fallback;
        }
        v = std::min(std::max(v, lo), hi);
    }
    return out;
}

} // namespace

int main() {
    std::cout << "========== [TASK 2] 多域特征提取与定位系统启动 ==========" << std::endl;

    const float fs = 1000.0f;
    const float T = 2.0f;
    const int N = static_cast<int>(fs * T);
    const float dt = 1.0f / fs;

    const auto t_host = build_time_axis(fs, N);
    auto t = to_device_1d(t_host);

    auto tic_total = std::chrono::steady_clock::now();

    std::cout << "[1/6] 正在生成三波形组合回波..." << std::endl;
    auto tic = std::chrono::steady_clock::now();
    auto sig_chirp = cusignal::gpu::waveforms::chirp(t, 10.0f, T, 50.0f, "linear", 0.0f);

    std::vector<float> t_centered = t_host;
    for (float& v : t_centered) {
        v -= 1.0f;
    }
    auto t_shifted = to_device_1d(t_centered);
    auto sig_gauss = cusignal::gpu::waveforms::gausspulse(t_shifted, 5.0f);

    std::vector<float> square_phase(N);
    for (int i = 0; i < N; ++i) {
        square_phase[i] = 2.0f * static_cast<float>(M_PI) * 2.0f * t_host[i];
    }
    auto square_phase_dev = to_device_1d(square_phase);
    auto sig_square = cusignal::gpu::waveforms::square(square_phase_dev);

    auto target_signal_host = add_three_signals(to_host(sig_chirp), to_host(sig_gauss), to_host(sig_square));
    auto rx_signal_host = add_interference_and_noise(target_signal_host, t_host, 150.0f);
    auto rx_signal = to_device_1d(rx_signal_host);
    auto t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    std::cout << "[2/6] 正在执行窗函数 + FIR 设计 + 去噪滤波..." << std::endl;
    tic = std::chrono::steady_clock::now();
    const int numtaps = 51;
    auto win_hamming = cusignal::gpu::windows::hamming(numtaps);
    auto taps_ideal = cusignal::gpu::filter_design::firwin(numtaps, 80.0f, -1.0f, "boxcar", true, true, -1.0f, fs);
    auto taps_host = to_host(taps_ideal);
    auto win_host = to_host(win_hamming);
    for (int i = 0; i < numtaps; ++i) {
        taps_host[i] *= win_host[i];
    }
    auto taps = to_device_1d(taps_host);
    auto filtered_signal = cusignal::gpu::filtering::firfilter(taps, rx_signal);
    auto t2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    std::cout << "[3/6] 正在执行 B 样条平滑..." << std::endl;
    tic = std::chrono::steady_clock::now();
    std::vector<float> spline_axis_host(21);
    for (int i = 0; i < 21; ++i) {
        spline_axis_host[i] = static_cast<float>(i - 10);
    }
    auto spline_axis = to_device_1d(spline_axis_host);
    auto spline_kernel = cusignal::gpu::bsplines::gauss_spline(spline_axis, 3);
    auto spline_kernel_host = normalize_kernel(to_host(spline_kernel));
    auto filtered_host = to_host(filtered_signal);
    auto smoothed_host = convolve_same(filtered_host, spline_kernel_host);
    auto smoothed_signal = to_device_1d(smoothed_host);
    auto t3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    std::cout << "[4/6] 正在提取多域联合特征..." << std::endl;
    tic = std::chrono::steady_clock::now();
    auto [freqs, stft_times, Sxx] = cusignal::gpu::spectral::spectrogram(
        smoothed_signal, fs, "hann", 128, 64, 128, "constant", true, "density", -1, "psd");

    auto analytic_signal = cusignal::gpu::filtering::hilbert(smoothed_signal);
    auto demod_signal = cusignal::gpu::demod::fm_demod(analytic_signal);
    auto demod_host = pad_last_sample(to_host(demod_signal), smoothed_host.size());
    for (float& v : demod_host) {
        v *= fs / (2.0f * static_cast<float>(M_PI));
    }

    auto target_signal = to_device_1d(target_signal_host);
    auto corr_signal = cusignal::gpu::correlate::correlate(smoothed_signal, target_signal, "same");

    std::vector<float> widths_host(30);
    for (int i = 0; i < 30; ++i) {
        widths_host[i] = static_cast<float>(i + 1);
    }
    auto widths = to_device_1d(widths_host);
    auto cwt_matrix = cusignal::gpu::wavelets::cwt<thrust::complex<float>>(
        smoothed_signal,
        [](int M, float width) {
            return cusignal::gpu::wavelets::morlet(M, 5.0f, width, true);
        },
        widths);
    auto t4 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    std::cout << "[5/6] 正在基于互相关特征定位关键峰值..." << std::endl;
    tic = std::chrono::steady_clock::now();
    auto local_max_indices = cusignal::gpu::peak_finding::argrelextrema(corr_signal, "greater", 0, 50, "clip");
    auto corr_host = to_host(corr_signal);
    auto local_max_host = to_host(local_max_indices);
    float peak_threshold = 0.0f;
    if (!corr_host.empty()) {
        peak_threshold = *std::max_element(corr_host.begin(), corr_host.end()) * 0.5f;
    }
    std::vector<int> peak_indices_host;
    for (int idx : local_max_host) {
        if (idx >= 0 && idx < static_cast<int>(corr_host.size()) && corr_host[idx] > peak_threshold) {
            peak_indices_host.push_back(idx);
        }
    }
    auto t5 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    std::cout << "[6/6] 正在执行 Kalman 参数估计..." << std::endl;
    tic = std::chrono::steady_clock::now();
    auto clean_demod_host = clamp_finite(demod_host, 0.0f, 100.0f, 10.0f);
    cusignal::gpu::estimation::KalmanFilter kf(1, 1, 0, 1);
    std::vector<float> h_x = {10.0f};
    std::vector<float> h_P = {1.0f};
    std::vector<float> h_F = {1.0f};
    std::vector<float> h_H = {1.0f};
    std::vector<float> h_R = {1.0f};
    std::vector<float> h_Q = {0.01f};
    cudaMemcpy(kf.x.data(), h_x.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(kf.P.data(), h_P.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(kf.F.data(), h_F.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(kf.H.data(), h_H.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(kf.R.data(), h_R.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(kf.Q.data(), h_Q.data(), sizeof(float), cudaMemcpyHostToDevice);

    cusignal::core::DeviceArray<float> measurement(std::vector<size_t>{1, 1, 1});
    std::vector<float> estimated_freq_host(clean_demod_host.size(), 0.0f);
    for (size_t k = 0; k < clean_demod_host.size(); ++k) {
        kf.predict();
        float z = clean_demod_host[k];
        cudaMemcpy(measurement.data(), &z, sizeof(float), cudaMemcpyHostToDevice);
        kf.update(measurement);
        cudaMemcpy(&estimated_freq_host[k], kf.x.data(), sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto t6 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

    auto cwt_host = to_host(cwt_matrix);
    auto cwt_shape = cwt_matrix.shape();
    auto cwt_column_max = magnitude_matrix_column_max(cwt_host, cwt_shape[0], cwt_shape[1]);
    auto sxx_host = to_host(Sxx);
    auto sxx_shape = Sxx.shape();

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic_total).count();

    float peak_time_s = peak_indices_host.empty() ? -1.0f : peak_indices_host.front() * dt;
    float tracked_mean = 0.0f;
    if (!estimated_freq_host.empty()) {
        tracked_mean = std::accumulate(estimated_freq_host.begin(), estimated_freq_host.end(), 0.0f) /
                       static_cast<float>(estimated_freq_host.size());
    }
    float cwt_peak = cwt_column_max.empty() ? 0.0f : *std::max_element(cwt_column_max.begin(), cwt_column_max.end());
    float sxx_peak = sxx_host.empty() ? 0.0f : *std::max_element(sxx_host.begin(), sxx_host.end());

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n================ TASK2 GPU 对账报告 ================" << std::endl;
    std::cout << "显著峰值个数: " << peak_indices_host.size() << std::endl;
    if (peak_time_s >= 0.0f) {
        std::cout << "首个显著特征点位置: " << peak_indices_host.front()
                  << " (t=" << peak_time_s << " s)" << std::endl;
    }
    std::cout << "频谱图尺寸: " << sxx_shape[0] << " x " << sxx_shape[1] << std::endl;
    std::cout << "小波矩阵尺寸: " << cwt_shape[0] << " x " << cwt_shape[1] << std::endl;
    std::cout << "Kalman 跟踪均值: " << tracked_mean << " Hz" << std::endl;
    std::cout << "Spectrogram 最大能量: " << sxx_peak << std::endl;
    std::cout << "CWT 最大响应幅值: " << cwt_peak << std::endl;
    std::cout << "===================================================" << std::endl;

    std::cout << "\n================ [TASK 2][GPU] 阶段耗时统计 ================" << std::endl;
    std::cout << "波形生成与回波模拟: " << t1 << " ms" << std::endl;
    std::cout << "滤波器设计与去噪: " << t2 << " ms" << std::endl;
    std::cout << "B 样条平滑: " << t3 << " ms" << std::endl;
    std::cout << "多域特征提取: " << t4 << " ms" << std::endl;
    std::cout << "峰值定位: " << t5 << " ms" << std::endl;
    std::cout << "Kalman 参数估计: " << t6 << " ms" << std::endl;
    std::cout << "总耗时: " << total_ms << " ms" << std::endl;
    std::cout << "===========================================================" << std::endl;

    std::filesystem::create_directories("../datas/task2");
    auto sxx_freqs_host = to_host(freqs);
    auto sxx_times_host = to_host(stft_times);
    auto cwt_mag_host = magnitude_matrix(cwt_host);

    cnpy::npy_save("../datas/task2/cpp_target_signal.npy", target_signal_host.data(),
                   {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpp_rx_signal.npy", rx_signal_host.data(),
                   {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpp_filtered_signal.npy", filtered_host.data(),
                   {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpp_smoothed_signal.npy", smoothed_host.data(),
                   {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpp_demod_signal.npy", clean_demod_host.data(),
                   {static_cast<size_t>(N)}, "w");
    cnpy::npy_save("../datas/task2/cpp_corr_signal.npy", corr_host.data(),
                   {static_cast<size_t>(corr_host.size())}, "w");
    cnpy::npy_save("../datas/task2/cpp_estimated_freq.npy", estimated_freq_host.data(),
                   {static_cast<size_t>(estimated_freq_host.size())}, "w");
    cnpy::npy_save("../datas/task2/cpp_peak_indices.npy", peak_indices_host.data(),
                   {static_cast<size_t>(peak_indices_host.size())}, "w");
    cnpy::npy_save("../datas/task2/cpp_sxx_freqs.npy", sxx_freqs_host.data(),
                   {static_cast<size_t>(sxx_freqs_host.size())}, "w");
    cnpy::npy_save("../datas/task2/cpp_sxx_times.npy", sxx_times_host.data(),
                   {static_cast<size_t>(sxx_times_host.size())}, "w");
    cnpy::npy_save("../datas/task2/cpp_sxx_matrix.npy", sxx_host.data(),
                   {sxx_shape[0], sxx_shape[1]}, "w");
    cnpy::npy_save("../datas/task2/cpp_cwt_abs_matrix.npy", cwt_mag_host.data(),
                   {cwt_shape[0], cwt_shape[1]}, "w");

    std::cout << "任务二中间结果已导出到 ../datas/task2" << std::endl;

    std::cout << "========== 任务 2 主链路执行完毕 ==========" << std::endl;
    return 0;
}
