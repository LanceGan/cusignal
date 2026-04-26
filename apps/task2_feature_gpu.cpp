#include <iostream>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <limits>
#include <filesystem>
#include <iomanip>
#include "cnpy.h"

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
#include "cusignal/core/complex.h"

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

std::vector<float> magnitude_matrix_column_max(
    const std::vector<cusignal::core::Complex64>& matrix,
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

std::vector<float> matrix_column_max(const std::vector<float>& matrix, size_t rows, size_t cols)
{
    std::vector<float> out(cols, 0.0f);
    for (size_t c = 0; c < cols; ++c) {
        float best = 0.0f;
        for (size_t r = 0; r < rows; ++r) {
            best = std::max(best, std::fabs(matrix[r * cols + c]));
        }
        out[c] = best;
    }
    return out;
}

std::vector<float> resample_to_size(const std::vector<float>& in, size_t target_size)
{
    std::vector<float> out(target_size, 0.0f);
    if (in.empty() || target_size == 0) {
        return out;
    }
    if (in.size() == 1) {
        std::fill(out.begin(), out.end(), in.front());
        return out;
    }
    if (target_size == 1) {
        out.front() = in.front();
        return out;
    }

    const float scale = static_cast<float>(in.size() - 1) / static_cast<float>(target_size - 1);
    for (size_t i = 0; i < target_size; ++i) {
        const float pos = static_cast<float>(i) * scale;
        const size_t left = static_cast<size_t>(std::floor(pos));
        const size_t right = std::min(left + 1, in.size() - 1);
        const float alpha = pos - static_cast<float>(left);
        out[i] = (1.0f - alpha) * in[left] + alpha * in[right];
    }
    return out;
}

std::vector<float> normalize_feature(const std::vector<float>& in, bool use_abs)
{
    std::vector<float> out(in.size(), 0.0f);
    if (in.empty()) {
        return out;
    }
    for (size_t i = 0; i < in.size(); ++i) {
        const float v = std::isfinite(in[i]) ? in[i] : 0.0f;
        out[i] = use_abs ? std::fabs(v) : v;
    }
    const auto [min_it, max_it] = std::minmax_element(out.begin(), out.end());
    const float min_value = *min_it;
    const float max_value = *max_it;
    const float span = max_value - min_value;
    if (span <= 1e-12f) {
        std::fill(out.begin(), out.end(), 0.0f);
        return out;
    }
    for (float& v : out) {
        v = (v - min_value) / span;
    }
    return out;
}

std::vector<float> fuse_multidomain_features(const std::vector<float>& corr,
                                             const std::vector<float>& demod,
                                             const std::vector<float>& spectrogram_energy,
                                             const std::vector<float>& cwt_energy,
                                             size_t target_size)
{
    auto corr_n = normalize_feature(resample_to_size(corr, target_size), true);
    auto demod_n = normalize_feature(resample_to_size(demod, target_size), true);
    auto spec_n = normalize_feature(resample_to_size(spectrogram_energy, target_size), true);
    auto cwt_n = normalize_feature(resample_to_size(cwt_energy, target_size), true);

    std::vector<float> fused(target_size, 0.0f);
    for (size_t i = 0; i < target_size; ++i) {
        fused[i] = 0.40f * corr_n[i] + 0.20f * demod_n[i] + 0.20f * spec_n[i] + 0.20f * cwt_n[i];
    }
    return normalize_feature(fused, false);
}

std::vector<float> magnitude_matrix(const std::vector<cusignal::core::Complex64>& matrix)
{
    std::vector<float> out(matrix.size(), 0.0f);
    for (size_t i = 0; i < matrix.size(); ++i) {
        const auto& v = matrix[i];
        out[i] = std::sqrt(v.real() * v.real() + v.imag() * v.imag());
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

std::vector<float> build_peak_measurements(
    const std::vector<float>& signal,
    const std::vector<int>& peak_indices,
    int radius)
{
    std::vector<float> out;
    out.reserve(peak_indices.size());
    for (int peak_index : peak_indices) {
        if (peak_index < 0 || peak_index >= static_cast<int>(signal.size())) {
            continue;
        }
        const int begin = std::max(0, peak_index - radius);
        const int end = std::min(static_cast<int>(signal.size()) - 1, peak_index + radius);
        float sum = 0.0f;
        int count = 0;
        for (int idx = begin; idx <= end; ++idx) {
            sum += signal[static_cast<size_t>(idx)];
            ++count;
        }
        out.push_back(count > 0 ? (sum / static_cast<float>(count)) : signal[static_cast<size_t>(peak_index)]);
    }
    return out;
}

} // namespace

int main() {
    std::cout << "========== 任务二 [GPU] 多域特征提取与定位系统启动 ==========" << std::endl;

    const float fs = 1000.0f;
    const float T = 2.0f;
    const int N = static_cast<int>(fs * T);
    const float dt = 1.0f / fs;

    auto vector_min_max = [](const std::vector<float>& values) {
        if (values.empty()) {
            return std::pair<float, float>{0.0f, 0.0f};
        }
        const auto [min_it, max_it] = std::minmax_element(values.begin(), values.end());
        return std::pair<float, float>{*min_it, *max_it};
    };

    const auto t_host = build_time_axis(fs, N);
    auto t = to_device_1d(t_host);

    auto tic_total = std::chrono::steady_clock::now();

    std::cout << "[1/6] 正在生成三波形组合回波..." << std::endl;
    std::cout << "   - 当前输入配置: 采样率=" << fs << " Hz, 时长=" << T
              << " s, 样本数=" << N << std::endl;
    std::cout << "   - 正在叠加 Chirp、Gaussian Pulse、Square Wave，并注入固定频率干扰和确定性噪声。" << std::endl;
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
    const auto [target_min, target_max] = vector_min_max(target_signal_host);
    const auto [rx_min, rx_max] = vector_min_max(rx_signal_host);
    std::cout << "   - 波形生成完成: 目标信号幅值范围=[" << target_min << ", " << target_max
              << "], 含干扰回波幅值范围=[" << rx_min << ", " << rx_max << "]" << std::endl;

    std::cout << "[2/6] 正在执行窗函数 + FIR 设计 + 去噪滤波..." << std::endl;
    tic = std::chrono::steady_clock::now();
    const int numtaps = 51;
    std::cout << "   - 正在设计 " << numtaps << " 阶低通 FIR，并对含噪回波执行时域滤波。" << std::endl;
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
    auto filtered_host = to_host(filtered_signal);
    const auto [filtered_min, filtered_max] = vector_min_max(filtered_host);
    std::cout << "   - 去噪完成: FIR taps=" << numtaps
              << ", 前 3 个系数=[" << taps_host[0] << ", " << taps_host[1] << ", " << taps_host[2] << "]"
              << ", 滤波后幅值范围=[" << filtered_min << ", " << filtered_max << "]" << std::endl;

    std::cout << "[3/6] 正在执行 B 样条平滑..." << std::endl;
    std::cout << "   - 正在构造 21 点高斯样条核，并对滤波结果做相关平滑。" << std::endl;
    tic = std::chrono::steady_clock::now();
    std::vector<float> spline_axis_host(21);
    for (int i = 0; i < 21; ++i) {
        spline_axis_host[i] = static_cast<float>(i - 10);
    }
    auto spline_axis = to_device_1d(spline_axis_host);
    auto spline_kernel_raw = cusignal::gpu::bsplines::gauss_spline(spline_axis, 3);
    auto spline_kernel_host = normalize_kernel(to_host(spline_kernel_raw));
    auto spline_kernel = to_device_1d(spline_kernel_host);
    auto smoothed_signal = cusignal::gpu::correlate::correlate(filtered_signal, spline_kernel, "same");
    auto t3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();
    auto smoothed_host = to_host(smoothed_signal);
    const auto [smooth_min, smooth_max] = vector_min_max(smoothed_host);
    std::cout << "   - 平滑完成: 样条核长度=" << spline_kernel_host.size()
              << ", 核和=" << std::accumulate(spline_kernel_host.begin(), spline_kernel_host.end(), 0.0f)
              << ", 平滑后幅值范围=[" << smooth_min << ", " << smooth_max << "]" << std::endl;

    std::cout << "[4/6] 正在提取多域联合特征..." << std::endl;
    std::cout << "   - 正在并行提取频谱图、Hilbert+FM 解调、互相关以及连续小波变换特征。" << std::endl;
    cudaDeviceSynchronize();
    tic = std::chrono::steady_clock::now();

    auto op_tic = std::chrono::steady_clock::now();
    auto [freqs, stft_times, Sxx_variant] = cusignal::gpu::spectral::spectrogram(
        smoothed_signal, fs, "hann", 128, 64, 128, "constant", true, "density", -1, "psd");
    cudaDeviceSynchronize();
    const auto t4_spectrogram = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();
    auto& Sxx = std::get<cusignal::core::DeviceArray<float>>(Sxx_variant);

    op_tic = std::chrono::steady_clock::now();
    auto analytic_signal = cusignal::gpu::filtering::hilbert(smoothed_signal);
    cudaDeviceSynchronize();
    const auto t4_hilbert = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();

    op_tic = std::chrono::steady_clock::now();
    auto demod_signal = cusignal::gpu::demod::fm_demod(analytic_signal);
    cudaDeviceSynchronize();
    const auto t4_fm_demod = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();
    auto demod_host = pad_last_sample(to_host(demod_signal), smoothed_signal.size());
    for (float& v : demod_host) {
        v *= fs / (2.0f * static_cast<float>(M_PI));
    }

    auto target_signal = to_device_1d(target_signal_host);
    op_tic = std::chrono::steady_clock::now();
    auto corr_signal = cusignal::gpu::correlate::correlate(smoothed_signal, target_signal, "same");
    cudaDeviceSynchronize();
    const auto t4_correlate = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();

    std::vector<float> widths_host(30);
    for (int i = 0; i < 30; ++i) {
        widths_host[i] = static_cast<float>(i + 1);
    }
    auto widths = to_device_1d(widths_host);
    op_tic = std::chrono::steady_clock::now();
    auto cwt_matrix = cusignal::gpu::wavelets::cwt<cusignal::core::Complex64>(
        smoothed_signal,
        [](int M, float width) {
            return cusignal::gpu::wavelets::morlet(M, 5.0f, width, true);
        },
        widths);
    cudaDeviceSynchronize();
    const auto t4_cwt = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();
    auto corr_host = to_host(corr_signal);
    auto sxx_host = to_host(Sxx);
    auto sxx_shape = Sxx.shape();
    auto cwt_host = to_host(cwt_matrix);
    auto cwt_shape = cwt_matrix.shape();
    const auto [demod_min, demod_max] = vector_min_max(demod_host);
    const auto [corr_min, corr_max] = vector_min_max(corr_host);
    op_tic = std::chrono::steady_clock::now();
    auto clean_demod_host = clamp_finite(demod_host, 0.0f, 100.0f, 10.0f);
    auto sxx_column_max = matrix_column_max(sxx_host, sxx_shape[0], sxx_shape[1]);
    auto cwt_column_max = magnitude_matrix_column_max(cwt_host, cwt_shape[0], cwt_shape[1]);
    auto fused_feature_host = fuse_multidomain_features(
        corr_host, clean_demod_host, sxx_column_max, cwt_column_max, smoothed_signal.size());
    const auto t4_fusion = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - op_tic).count();
    const auto t4 = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tic).count();
    const auto [fused_min, fused_max] = vector_min_max(fused_feature_host);
    std::cout << "   - 多域特征提取完成: 频谱图尺寸=" << sxx_shape[0] << " x " << sxx_shape[1]
              << ", 小波矩阵尺寸=" << cwt_shape[0] << " x " << cwt_shape[1] << std::endl;
    std::cout << "   - 解调频率范围=[" << demod_min << ", " << demod_max
              << "] Hz, 互相关范围=[" << corr_min << ", " << corr_max << "]" << std::endl;
    std::cout << "   - 融合特征已生成: 长度=" << fused_feature_host.size()
              << ", 归一化范围=[" << fused_min << ", " << fused_max << "]" << std::endl;

    std::cout << "[5/6] 正在基于多域融合特征定位关键峰值..." << std::endl;
    std::cout << "   - 正在对融合后的统一特征序列筛选局部极大值，并使用最大峰值 50% 作为显著峰门限。" << std::endl;
    tic = std::chrono::steady_clock::now();
    auto fused_feature = to_device_1d(fused_feature_host);
    auto local_max_indices = cusignal::gpu::peak_finding::argrelextrema(fused_feature, "greater", 0, 50, "clip");
    auto local_max_host = to_host(local_max_indices);
    float peak_threshold = 0.0f;
    if (!fused_feature_host.empty()) {
        peak_threshold = *std::max_element(fused_feature_host.begin(), fused_feature_host.end()) * 0.5f;
    }
    std::vector<int> peak_indices_host;
    for (int idx : local_max_host) {
        if (idx >= 0 && idx < static_cast<int>(fused_feature_host.size()) && fused_feature_host[idx] > peak_threshold) {
            peak_indices_host.push_back(idx);
        }
    }
    if (peak_indices_host.empty() && !fused_feature_host.empty()) {
        const auto best_it = std::max_element(fused_feature_host.begin(), fused_feature_host.end());
        peak_indices_host.push_back(static_cast<int>(std::distance(fused_feature_host.begin(), best_it)));
    }
    auto t5 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();
    std::cout << "   - 峰值定位完成: 原始局部峰数量=" << local_max_host.size()
              << ", 显著峰数量=" << peak_indices_host.size();
    if (!peak_indices_host.empty()) {
        std::cout << ", 首个峰位置=" << peak_indices_host.front()
                  << " (t=" << peak_indices_host.front() * dt << " s)";
    }
    std::cout << std::endl;

    std::cout << "[6/6] 正在执行 Kalman 参数估计..." << std::endl;
    std::cout << "   - 正在使用完整 FM 解调频率序列作为观测，输出逐采样点 Kalman 平滑轨迹。" << std::endl;
    tic = std::chrono::steady_clock::now();
    auto kalman_measurements_host = clean_demod_host;
    if (kalman_measurements_host.empty()) {
        kalman_measurements_host.push_back(10.0f);
    }
    cusignal::gpu::estimation::KalmanFilter kf(1, 1, 0, 1);
    std::vector<float> h_x = {kalman_measurements_host.front()};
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

    cusignal::core::DeviceArray<float> measurement(std::vector<size_t>{1});
    std::vector<float> estimated_freq_host(kalman_measurements_host.size(), 0.0f);
    for (size_t k = 0; k < kalman_measurements_host.size(); ++k) {
        kf.predict();
        float z = kalman_measurements_host[k];
        cudaMemcpy(measurement.data(), &z, sizeof(float), cudaMemcpyHostToDevice);
        kf.update(measurement);
        cudaMemcpy(&estimated_freq_host[k], kf.x.data(), sizeof(float), cudaMemcpyDeviceToHost);
    }
    auto t6 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tic).count();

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
    std::cout << "   - Kalman 完成: 有效测量数=" << kalman_measurements_host.size()
              << ", 跟踪均值=" << tracked_mean << " Hz" << std::endl;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n================ 任务二 GPU 对账报告 ================" << std::endl;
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

    std::cout << "\n================ 任务二 [GPU] 阶段耗时统计 ================" << std::endl;
    std::cout << "波形生成与回波模拟: " << t1 << " ms" << std::endl;
    std::cout << "滤波器设计与去噪: " << t2 << " ms" << std::endl;
    std::cout << "B 样条平滑: " << t3 << " ms" << std::endl;
    std::cout << "多域特征提取合计: " << t4 << " ms" << std::endl;
    std::cout << "  - Spectrogram 时频分析: " << t4_spectrogram << " ms" << std::endl;
    std::cout << "  - Hilbert 解析信号: " << t4_hilbert << " ms" << std::endl;
    std::cout << "  - FM 解调: " << t4_fm_demod << " ms" << std::endl;
    std::cout << "  - 互相关: " << t4_correlate << " ms" << std::endl;
    std::cout << "  - CWT 连续小波变换: " << t4_cwt << " ms" << std::endl;
    std::cout << "  - 特征归一化与融合: " << t4_fusion << " ms" << std::endl;
    std::cout << "峰值定位: " << t5 << " ms" << std::endl;
    std::cout << "Kalman 参数估计: " << t6 << " ms" << std::endl;
    std::cout << "总耗时: " << total_ms << " ms" << std::endl;
    std::cout << "===========================================================" << std::endl;

    std::filesystem::create_directories("../datas/task2");
    auto sxx_freqs_host = to_host(freqs);
    auto sxx_times_host = to_host(stft_times);
    auto cwt_mag_host = magnitude_matrix(cwt_host);
    auto save_gpu_array = [](const std::filesystem::path& dir,
                             const std::string& name,
                             const auto* data,
                             const std::vector<size_t>& shape) {
        cnpy::npy_save((dir / ("gpu_" + name + ".npy")).string(), data, shape, "w");
    };

    const std::filesystem::path out_dir = "../datas/task2";
    save_gpu_array(out_dir, "target_signal", target_signal_host.data(), {static_cast<size_t>(N)});
    save_gpu_array(out_dir, "rx_signal", rx_signal_host.data(), {static_cast<size_t>(N)});
    save_gpu_array(out_dir, "filtered_signal", filtered_host.data(), {static_cast<size_t>(N)});
    save_gpu_array(out_dir, "smoothed_signal", smoothed_host.data(), {static_cast<size_t>(N)});
    save_gpu_array(out_dir, "demod_signal", clean_demod_host.data(), {static_cast<size_t>(N)});
    save_gpu_array(out_dir, "corr_signal", corr_host.data(), {static_cast<size_t>(corr_host.size())});
    save_gpu_array(out_dir, "fused_feature", fused_feature_host.data(), {static_cast<size_t>(fused_feature_host.size())});
    save_gpu_array(out_dir, "estimated_freq", estimated_freq_host.data(), {static_cast<size_t>(estimated_freq_host.size())});
    save_gpu_array(out_dir, "peak_indices", peak_indices_host.data(), {static_cast<size_t>(peak_indices_host.size())});
    save_gpu_array(out_dir, "sxx_freqs", sxx_freqs_host.data(), {static_cast<size_t>(sxx_freqs_host.size())});
    save_gpu_array(out_dir, "sxx_times", sxx_times_host.data(), {static_cast<size_t>(sxx_times_host.size())});
    save_gpu_array(out_dir, "sxx_matrix", sxx_host.data(), {sxx_shape[0], sxx_shape[1]});
    save_gpu_array(out_dir, "cwt_abs_matrix", cwt_mag_host.data(), {cwt_shape[0], cwt_shape[1]});

    std::cout << "任务二 GPU 中间结果已导出到 ../datas/task2" << std::endl;
    return 0;
}
