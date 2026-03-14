#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include "cnpy.h"
#include "cusignal/filtering.h"    
#include "cusignal/bsplines.h"
#include "cusignal/estimation.h"
#include "cusignal/demod.h"
#include <complex>
#include "cusignal/correlate.h"
#include "cusignal/wavelets.h"
#include "cusignal/spectral.h"

#define PI_F 3.14159265358979323846f

double calc_rmse(const std::vector<float>& out, const std::vector<float>& gt, int size) {
    double mse_sum = 0.0;
    double gt_energy_sum = 0.0;
    for (int i = 0; i < size; ++i) {
        float diff = out[i] - gt[i];
        mse_sum += diff * diff;
        gt_energy_sum += gt[i] * gt[i];
    }
    if (gt_energy_sum < 1e-6) return std::sqrt(mse_sum / size);
    return std::sqrt(mse_sum / size) / std::sqrt(gt_energy_sum / size);
}

// 终极防错加载器：自动识别 float32 和 float64
std::vector<float> safe_load_npy(const std::string& path, int size) {
    cnpy::NpyArray arr = cnpy::npy_load(path);
    std::vector<float> res(size);
    if (arr.word_size == 8) { // double (float64)
        const double* d = arr.data<double>();
        for(int i=0; i<size; ++i) res[i] = static_cast<float>(d[i]);
    } else if (arr.word_size == 4) { // float (float32)
        const float* f = arr.data<float>();
        for(int i=0; i<size; ++i) res[i] = f[i];
    } else {
        std::cerr << "警告: 无法识别的字节长度 " << arr.word_size << std::endl;
    }
    return res;
}

// 复数安全加载器：自动适配 complex64 和 complex128
std::vector<cuFloatComplex> safe_load_complex_npy(const std::string& path, int size) {
    cnpy::NpyArray arr = cnpy::npy_load(path);
    std::vector<cuFloatComplex> res(size);
    if (arr.word_size == 16) { // complex128
        const std::complex<double>* d = arr.data<std::complex<double>>();
        for(int i=0; i<size; ++i) res[i] = make_cuFloatComplex(static_cast<float>(d[i].real()), static_cast<float>(d[i].imag()));
    } else if (arr.word_size == 8) { // complex64
        const std::complex<float>* f = arr.data<std::complex<float>>();
        for(int i=0; i<size; ++i) res[i] = make_cuFloatComplex(f[i].real(), f[i].imag());
    }
    return res;
}

// 完美复刻 Python SciPy 的两步计算法逻辑 (保留其未归一化的特性)
std::vector<float> design_fir_lowpass(int numtaps, float cutoff, float fs) {
    std::vector<float> taps(numtaps);
    float omega_c = 2.0f * PI_F * cutoff / fs;
    float alpha = (numtaps - 1) / 2.0f;
    
    // 步骤 1: 模拟 window='boxcar' 的 ideal 滤波器，并强制自身归一化为 1.0
    float sum_ideal = 0.0f;
    for (int i = 0; i < numtaps; ++i) {
        float m = i - alpha;
        taps[i] = (m == 0.0f) ? (omega_c / PI_F) : (std::sin(omega_c * m) / (PI_F * m));
        sum_ideal += taps[i];
    }
    for (int i = 0; i < numtaps; ++i) taps[i] /= sum_ideal; 

    // 步骤 2: 模拟 taps_ideal * win_hamming (不进行第二次归一化！)
    for (int i = 0; i < numtaps; ++i) {
        float w = 0.54f - 0.46f * std::cos(2.0f * PI_F * i / (numtaps - 1));
        taps[i] *= w;
    }
    return taps;
}

int main() {
    std::cout << "========== 🚀 任务二: 多域特征提取与智能检测流水线 ==========\n" << std::endl;

    int fs = 1000;
    float t_total = 2.0f;
    int N = static_cast<int>(fs * t_total); // 2000 个采样点

    std::cout << "[1/6] 正在从 Python 加载任务二基准数据 (.npy)..." << std::endl;
    // 使用自动适配字节宽度的安全读取器
    std::vector<float> h_rx = safe_load_npy("../datas/task2/data_rx_signal.npy", N);
    std::vector<float> h_filtered_gt_f = safe_load_npy("../datas/task2/data_filtered_signal.npy", N);
    std::vector<float> h_smoothed_gt_f = safe_load_npy("../datas/task2/data_smoothed_signal.npy", N);
    std::vector<float> h_estimated_gt_f = safe_load_npy("../datas/task2/data_estimated_signal.npy", N);
    // 【新增】：加载 Python 设计好的 51 阶 FIR 滤波器权重
    std::vector<float> h_taps = safe_load_npy("../datas/task2/data_taps.npy", 51);

    std::vector<float> h_filtered_out(N, 0.0f);
    std::vector<float> h_smoothed_out(N, 0.0f);
    std::vector<float> h_estimated_out(N, 0.0f);

    // ==========================================
    // 执行 FIR 滤波
    // ==========================================
    std::cout << "[2/6] 🚀 执行 FIR 滤波算子 (基于 Shared Memory 极速卷积)..." << std::endl;
    
    // 1. 初始化显存并搬运输入信号
    cusignal::core::DeviceArray<float> d_rx(N);
    cusignal::core::DeviceArray<float> d_filtered_out(N);
    d_rx.to_device(h_rx);

    // 2. 直接使用读取到的黄金权重，消除一切系统误差！
    cusignal::core::DeviceArray<float> d_taps(51);
    d_taps.to_device(h_taps);

    // 3. 启动极速 Shared Memory 卷积 Kernel！
    cusignal::filtering::firfilter(d_rx, d_filtered_out, d_taps);
    
    // 4. 将结果拉回主机对账
    d_filtered_out.to_host(h_filtered_out);


    // ==========================================
    // 执行 B-Splines 平滑
    // ==========================================
    std::cout << "[3/6] 🚀 执行 B-Splines 平滑算子 (动态制核 + 零相位卷积)..." << std::endl;
    
    cusignal::core::DeviceArray<float> d_smoothed_out(N);
    // 直接把算子 1 输出的 d_filtered_out 喂给算子 2！
    cusignal::bsplines::gauss_spline_filter(d_filtered_out, d_smoothed_out, 3, 10);
    
    // 拉回主机对账
    d_smoothed_out.to_host(h_smoothed_out);


    // ==========================================
    // 特征提取部分
    // ==========================================
    std::cout << "[4/6] 加载特征提取算子 " << std::endl;

    // ==========================================
    // 大满贯 1: FM 解调 (Demod) - 提取瞬时频率特征
    // ==========================================

    // 加载黄金数据
    std::vector<cuFloatComplex> h_analytic = safe_load_complex_npy("../datas/task2/data_analytic_signal.npy", N);
    // 【核心修复】：由于差分丢失 1 个点，Python 生成的真值实际上只有 N-1 个元素！
    std::vector<float> h_demod_gt = safe_load_npy("../datas/task2/data_demod_signal.npy", N - 1);
    std::vector<float> h_demod_out(N, 0.0f);

    std::cout << "\n🚀 执行 Demod FM 解调算子 (复数共轭差分)..." << std::endl;
    cusignal::core::DeviceArray<cuFloatComplex> d_analytic(N);
    cusignal::core::DeviceArray<float> d_demod_out(N);
    d_analytic.to_device(h_analytic);
    
    cusignal::demod::fm_demod(d_analytic, d_demod_out);
    d_demod_out.to_host(h_demod_out);

    // 【核心修复】：强制只对齐前面 N-1 个发生过真实计算的有效点！
    double rmse_demod = calc_rmse(h_demod_out, h_demod_gt, N - 1);
    std::cout << ">> [大满贯 1] FM 解调算子 (demod.h)" << std::endl;
    std::cout << "   - 状态: " << (rmse_demod < 1e-4 ? "✅ PASS" : "❌ FAIL") << " (RMSE: " << rmse_demod << ")" << std::endl;

    // ==========================================
    // 大满贯 2：时域互相关 (匹配滤波)
    // ==========================================
    std::vector<float> h_target = safe_load_npy("../datas/task2/data_target_signal.npy", N);
    std::vector<float> h_corr_gt = safe_load_npy("../datas/task2/data_corr_signal.npy", N);
    std::vector<float> h_corr_out(N, 0.0f);

    std::cout << "\n🚀 执行 Correlate 互相关算子 (时域匹配滤波)..." << std::endl;
    cusignal::core::DeviceArray<float> d_target(N);
    cusignal::core::DeviceArray<float> d_corr_out(N);
    d_target.to_device(h_target);
    
    // 执行 GPU 算力！(用平滑后的信号和目标波形进行匹配)
    cusignal::correlate::correlate_same(d_smoothed_out, d_target, d_corr_out);
    d_corr_out.to_host(h_corr_out);

    double rmse_corr = calc_rmse(h_corr_out, h_corr_gt, N);
    std::cout << ">> [大满贯 2] 互相关算子 (correlate.h)" << std::endl;
    std::cout << "   - 状态: " << (rmse_corr < 1e-4 ? "✅ PASS" : "❌ FAIL") << " (RMSE: " << rmse_corr << ")" << std::endl;

    // ==========================================
    // 大满贯 3：连续小波变换 (CWT)
    // ==========================================
    // 注意：输出是 30 行 * 2000 列的巨型矩阵！
    std::vector<float> h_cwt_gt = safe_load_npy("../datas/task2/data_cwt_matrix.npy", 30 * N);
    std::vector<float> h_cwt_out(30 * N, 0.0f);

    std::cout << "\n🚀 执行 CWT 连续小波变换 (二维时频联合矩阵硬解)..." << std::endl;
    cusignal::core::DeviceArray<float> d_cwt_out(30 * N);
    
    // 用平滑后的信号提取多尺度特征
    cusignal::wavelets::cwt_ricker(d_smoothed_out, d_cwt_out, 30);
    d_cwt_out.to_host(h_cwt_out);

    double rmse_cwt = calc_rmse(h_cwt_out, h_cwt_gt, 30 * N);
    std::cout << ">> [大满贯 3] CWT 小波变换 (wavelets.h)" << std::endl;
    std::cout << "   - 状态: " << (rmse_cwt < 1e-4 ? "✅ PASS" : "❌ FAIL") << " (RMSE: " << rmse_cwt << ")" << std::endl;

    // ==========================================
    // 大满贯 4：谱分析 (Spectrogram / Batched STFT)
    // ==========================================
    int nperseg = 128;
    int noverlap = 64;
    
    // 【核心修复】：帧数计算必须是不带 padding 的 30 帧！
    int num_frames = (N - nperseg) / (nperseg - noverlap) + 1; // 30
    int n_freqs = nperseg / 2 + 1; // 65
    
    // 读取 Sxx 矩阵 (65 * 30 = 1950 个点)
    std::vector<float> h_sxx_gt = safe_load_npy("../datas/task2/data_sxx_matrix.npy", n_freqs * num_frames);
    std::vector<float> h_sxx_out(n_freqs * num_frames, 0.0f);

    std::cout << "\n🚀 执行 Spectral 谱分析算子 (cuFFT 批量加速 + Detrend)..." << std::endl;
    cusignal::core::DeviceArray<float> d_sxx_out(n_freqs * num_frames);
    
    // 执行 GPU 算力
    cusignal::spectral::spectrogram_power(d_smoothed_out, d_sxx_out, 1000.0f, nperseg, noverlap);
    d_sxx_out.to_host(h_sxx_out);

    // RMSE 对账长度改为 1950
    double rmse_sxx = calc_rmse(h_sxx_out, h_sxx_gt, n_freqs * num_frames);
    std::cout << ">> [大满贯 4] Spectral 谱分析 (spectral.h)" << std::endl;
    std::cout << "   - 状态: " << (rmse_sxx < 1e-4 ? "✅ PASS" : "❌ FAIL") << " (RMSE: " << rmse_sxx << ")" << std::endl;
    
    // ==========================================
    // 执行 Kalman Filter
    // ==========================================
    std::cout << "[5/6] 🚀 执行 Kalman Filter 跟踪算子 (单线程显存内极速递推)..." << std::endl;
    
    // 【核心修复】：为卡尔曼滤波的输出预先分配 GPU 显存空间！
    cusignal::core::DeviceArray<float> d_estimated_out(N);
    
    // 把算子 2 的输出 d_smoothed_out 直接喂给卡尔曼滤波器，实现显存零拷贝流转！
    cusignal::estimation::kalmanfilter(d_smoothed_out, d_estimated_out, 0.01f, 0.5f);
    
    // 拉回主机对账
    d_estimated_out.to_host(h_estimated_out);

    // ==========================================
    // 终极对账单
    // ==========================================
    std::cout << "\n================ 🏆 任务二: 进度对账单 🏆 ================" << std::endl;
    std::cout << std::fixed << std::setprecision(8);
    
    double rmse_fir = calc_rmse(h_filtered_out, h_filtered_gt_f, N);
    std::cout << ">> [算子 1] FIR 滤波去噪 (filtering.h)" << std::endl;
    std::cout << "   - 当前状态: " << (rmse_fir < 1e-4 ? "✅ PASS" : "❌ 未实装 / FAIL (RMSE: " + std::to_string(rmse_fir) + ")") << std::endl;
    std::cout << "具体 FIR_RMSE 数值: " << rmse_fir << std::endl;

    double rmse_bspline = calc_rmse(h_smoothed_out, h_smoothed_gt_f, N);
    std::cout << "\n>> [算子 2] B 样条平滑 (bsplines.h)" << std::endl;
    std::cout << "   - 当前状态: " << (rmse_bspline < 1e-4 ? "✅ PASS" : "❌ 未实装 / FAIL") << std::endl;
    std::cout << "具体 B-Spline_RMSE 数值: " << rmse_bspline << std::endl;

    double rmse_kalman = calc_rmse(h_estimated_out, h_estimated_gt_f, N);
    std::cout << "\n>> [算子 3] Kalman 滤波跟踪 (estimation.h)" << std::endl;
    std::cout << "   - 当前状态: " << (rmse_kalman < 1e-4 ? "✅ PASS" : "❌ 未实装 / FAIL") << std::endl;
    std::cout << "具体 Kalman_RMSE 数值: " << rmse_kalman << std::endl;
    std::cout << "==============================================================" << std::endl;

    return 0;
}