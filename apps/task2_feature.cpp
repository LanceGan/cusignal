#include <iostream>
#include <vector>
#include <algorithm>

// 引入我们的基础库
#include "cusignal/waveforms.h"
#include "cusignal/filtering.h"
#include "cusignal/spectral.h"
#include "cusignal/peak_finding.h"
#include "cusignal/estimation.h"
#include "cusignal/core/device_array.h"

// 引入你提出的 utility 封装
#include "cusignal/utility.h"

int main() {
    std::cout << "========== [TASK 2] 多域特征提取与定位系统启动 ==========" << std::endl;

    // 1. 生成波形
    std::cout << "[1/6] 正在初始化时间轴与 LFM 雷达波形..." << std::endl;
    float fs = 1000.0f;       
    float T = 2.0f;           
    int N = (int)(fs * T);    

    auto t = cusignal::gpu::waveforms::linspace(0.0f, T, N);
    auto clean_sig = cusignal::gpu::waveforms::chirp(t, 10.0f, T, 100.0f, "linear", 0.0f);

    // 2. 注入干扰信号 (调用极其干净的 C++ 接口)
    std::cout << "[2/6] 调用 utility 模块注入 150Hz 窄带干扰噪声..." << std::endl;
    cusignal::gpu::utility::add_noise(clean_sig, t, 150.0f);

    // 3. 时域滤波 (滤除 150Hz 干扰)
    std::cout << "[3/6] 执行 FIR 低通滤波 (调用 filtering 模块)..." << std::endl;
    std::vector<float> h_taps(31, 0.032f); 
    cusignal::core::DeviceArray<float> d_taps(std::vector<size_t>{31});
    cudaMemcpy(d_taps.data(), h_taps.data(), 31 * sizeof(float), cudaMemcpyHostToDevice);
    
    auto filtered_sig = cusignal::gpu::filtering::firfilter(d_taps, clean_sig);

    // 4. 时频域联合分析
    std::cout << "[4/6] 运行 Batched cuFFT 提取时频特征矩阵..." << std::endl;
    int nperseg = 256;
    int noverlap = 128;
    auto [freqs, stft_times, Sxx] = cusignal::gpu::spectral::spectrogram(
        filtered_sig, fs, "hann", nperseg, noverlap, nperseg, "constant", true, "density", -1, "psd");

    // 5. 峰值查找
    std::cout << "[5/6] 运用极值探测算法锁定目标特征坐标..." << std::endl;
    auto peaks_indices = cusignal::gpu::peak_finding::argrelmax(filtered_sig, 0, 5, "clip");
    int num_peaks = peaks_indices.size();
    std::cout << "      -> 成功锁定 " << num_peaks << " 个关键特征点！" << std::endl;

    // 6. 卡尔曼滤波轨迹跟踪
    std::cout << "[6/6] 唤醒 Kalman Filter 进行运动状态估计..." << std::endl;
    cusignal::gpu::estimation::KalmanFilter kf(2, 1, 0, 1);
    
    float dt = 1.0f / fs;
    std::vector<float> h_F = {1.0f, dt, 0.0f, 1.0f};
    cudaMemcpy(kf.F.data(), h_F.data(), 4 * sizeof(float), cudaMemcpyHostToDevice);
    
    std::vector<float> h_H = {1.0f, 0.0f};
    cudaMemcpy(kf.H.data(), h_H.data(), 2 * sizeof(float), cudaMemcpyHostToDevice);

    cusignal::core::DeviceArray<float> measurement(std::vector<size_t>{1, 1, 1}); 
    
    int tracking_steps = std::min(num_peaks, 5);
    for (int i = 0; i < tracking_steps; ++i) {
        kf.predict();
        int peak_idx;
        cudaMemcpy(&peak_idx, peaks_indices.data() + i, sizeof(int), cudaMemcpyDeviceToHost);
        float measured_val = peak_idx * dt; 
        
        cudaMemcpy(measurement.data(), &measured_val, sizeof(float), cudaMemcpyHostToDevice);
        kf.update(measurement);
    }
    std::cout << "      -> 滤波器迭代完毕，目标轨迹锁定！" << std::endl;

    std::cout << "========== 任务 2 成功执行完毕 ==========" << std::endl;
    return 0;
}
