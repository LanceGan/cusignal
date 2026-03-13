#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include "cnpy.h"
#include <cuComplex.h>
#include "cusignal/core/device_array.h"
#include "cusignal/radartools.h"


// ==========================================
// 辅助对账函数
// ==========================================
// 1. 复数矩阵 RMSE (用于脉压和多普勒)
double calc_rmse_complex(const std::vector<cuFloatComplex>& out, const std::vector<cuFloatComplex>& gt, int total_elements) {
    double mse_sum = 0.0;
    for (int i = 0; i < total_elements; ++i) {
        float dx = out[i].x - gt[i].x;
        float dy = out[i].y - gt[i].y;
        mse_sum += (dx * dx + dy * dy);
    }
    return std::sqrt(mse_sum / total_elements);
}

// 2. 实数数组 相对均方根误差 (Relative RMSE，专门针对百万级功率数据)
double calc_rmse_cfar(const std::vector<float>& out, const std::vector<float>& gt, int size, int margin) {
    double mse_sum = 0.0;
    double gt_energy_sum = 0.0; // 用于计算真值的能量底数
    int valid_count = 0;
    
    for (int i = margin; i < size - margin; ++i) {
        float diff = out[i] - gt[i];
        mse_sum += diff * diff;
        gt_energy_sum += gt[i] * gt[i];
        valid_count++;
    }
    
    double rmse = std::sqrt(mse_sum / valid_count);
    double rms_gt = std::sqrt(gt_energy_sum / valid_count);
    
    // 返回相对误差 (绝对误差 / 真值平均幅度)
    return rmse / rms_gt; 
}

int main() {
    std::cout << "========== 任务一: 核心流水线终极三连杀对账 ==========\n" << std::endl;

    // 1. 物理参数定义
    int num_pulses = 64;
    int samples_per_pulse = 5000;
    int waveform_len = 500;
    int total_elements = num_pulses * samples_per_pulse;

    // CFAR 参数
    int num_guard_cells = 20;
    int num_train_cells = 20;
    float pfa = 1e-6f;
    int margin = num_guard_cells + num_train_cells;

    // ==========================================
    // 2. 一次性加载所有“黄金标准”
    // ==========================================
    std::cout << "[1/5] 正在从 Python 加载所有基准数据 (.npy)..." << std::endl;
    cnpy::NpyArray arr_echo       = cnpy::npy_load("../datas/task1/data_echo_matrix.npy");
    cnpy::NpyArray arr_wf         = cnpy::npy_load("../datas/task1/data_waveform.npy");
    cnpy::NpyArray arr_pc_gt      = cnpy::npy_load("../datas/task1/data_compressed_matrix.npy");
    cnpy::NpyArray arr_doppler_gt = cnpy::npy_load("../datas/task1/data_doppler_matrix.npy");
    cnpy::NpyArray arr_cfar_gt    = cnpy::npy_load("../datas/task1/data_cfar_threshold.npy"); // CFAR 真值
    std::vector<cuFloatComplex> h_echo(arr_echo.data<cuFloatComplex>(), arr_echo.data<cuFloatComplex>() + total_elements);
    std::vector<cuFloatComplex> h_wf(arr_wf.data<cuFloatComplex>(), arr_wf.data<cuFloatComplex>() + waveform_len);
    std::vector<cuFloatComplex> h_pc_gt(arr_pc_gt.data<cuFloatComplex>(), arr_pc_gt.data<cuFloatComplex>() + total_elements);
    std::vector<cuFloatComplex> h_doppler_gt(arr_doppler_gt.data<cuFloatComplex>(), arr_doppler_gt.data<cuFloatComplex>() + total_elements);
    std::vector<float> h_cfar_gt(arr_cfar_gt.data<float>(), arr_cfar_gt.data<float>() + samples_per_pulse);

    // ==========================================
    // 3. GPU 阶段一：二维频域矩阵狂飙
    // ==========================================
    std::cout << "[2/5] 启动 GPU 算子 1: 脉冲压缩..." << std::endl;
    cusignal::core::DeviceArray<cuFloatComplex> d_echo(total_elements);
    cusignal::core::DeviceArray<cuFloatComplex> d_wf(waveform_len);
    cusignal::core::DeviceArray<cuFloatComplex> d_pc_out(total_elements);
    cusignal::core::DeviceArray<cuFloatComplex> d_doppler_out(total_elements);

    d_echo.to_device(h_echo);
    d_wf.to_device(h_wf);

    cusignal::radartools::pulse_compression(d_echo, d_wf, d_pc_out, num_pulses, samples_per_pulse, waveform_len);

    std::cout << "[3/5] 启动 GPU 算子 2: 脉冲多普勒处理..." << std::endl;
    cusignal::radartools::pulse_doppler(d_pc_out, d_doppler_out, num_pulses, samples_per_pulse);

    // ==========================================
    // 4. CPU 阶段：调度与逻辑判断 (寻找最强通道)
    // ==========================================
    std::cout << "[4/5] 正在 CPU 提取目标多普勒通道功率..." << std::endl;
    std::vector<cuFloatComplex> h_doppler_out(total_elements);
    d_doppler_out.to_host(h_doppler_out);

    int target_doppler_bin = 0;
    float max_power_global = -1.0f;
    std::vector<float> h_power_matrix(total_elements);

    // 计算整个矩阵的功率，并找出能量最高的那一行
    for (int i = 0; i < num_pulses; ++i) {
        for (int j = 0; j < samples_per_pulse; ++j) {
            int idx = i * samples_per_pulse + j;
            
            // 【核心修复】：放弃精确的 x*x+y*y，改用 cuCabsf 完美复刻 Python 的 cp.abs()**2 误差
            float mag = cuCabsf(h_doppler_out[idx]); 
            float pwr = mag * mag;
            
            h_power_matrix[idx] = pwr;
            if (pwr > max_power_global) {
                max_power_global = pwr;
                target_doppler_bin = i;
            }
        }
    }

    // 提取那一行的 1D 信号
    std::vector<float> h_signal_to_detect(samples_per_pulse);
    for(int j = 0; j < samples_per_pulse; ++j) {
        h_signal_to_detect[j] = h_power_matrix[target_doppler_bin * samples_per_pulse + j];
    }

    // ==========================================
    // 5.1 GPU 阶段二：恒虚警检测
    // ==========================================
    std::cout << "[5/5] 启动 GPU 算子 3: CA-CFAR 动态滑窗检测..." << std::endl;
    cusignal::core::DeviceArray<float> d_signal_to_detect(samples_per_pulse);
    cusignal::core::DeviceArray<float> d_cfar_thresh_out(samples_per_pulse);

    d_signal_to_detect.to_device(h_signal_to_detect);
    
    // 发射纯手工 Kernel
    cusignal::radartools::ca_cfar(
        d_signal_to_detect, d_cfar_thresh_out, num_guard_cells, num_train_cells, pfa
    );

    std::vector<float> h_cfar_out(samples_per_pulse);
    d_cfar_thresh_out.to_host(h_cfar_out);


    // ==========================================
    // 5.2GPU 阶段三：模糊函数 (Ambiguity Function) 评估
    // ==========================================
    std::cout << "[5.5/6] 启动 GPU 算子 4: 模糊函数 (AF) 评估计算..." << std::endl;
    int num_delays = 2 * waveform_len - 1;
    cusignal::core::DeviceArray<cuFloatComplex> d_ambg_out(num_delays * waveform_len);
    
    cusignal::radartools::ambgfun(d_wf, d_ambg_out, waveform_len);

    std::vector<cuFloatComplex> h_ambg_out(num_delays * waveform_len);
    d_ambg_out.to_host(h_ambg_out);

    // 提取幅度并转存为 dB，供 Python 画等高线图
    std::vector<double> ambg_db(num_delays * waveform_len);
    for(int i = 0; i < num_delays * waveform_len; ++i) {
        float mag = cuCabsf(h_ambg_out[i]);
        ambg_db[i] = mag; // 模糊函数通常直接看幅度或幅度的平方
    }
    
    

    // ==========================================
    // 6. 终极对账结果打印
    // ==========================================
    std::vector<cuFloatComplex> h_pc_out(total_elements);
    d_pc_out.to_host(h_pc_out);

    double rmse_pc = calc_rmse_complex(h_pc_out, h_pc_gt, total_elements);
    double rmse_doppler = calc_rmse_complex(h_doppler_out, h_doppler_gt, total_elements);
    double rmse_cfar = calc_rmse_cfar(h_cfar_out, h_cfar_gt, samples_per_pulse, margin);

    std::cout << "\n================ 🏆 任务一: 终极通关报告 🏆 ================" << std::endl;
    std::cout << std::fixed << std::setprecision(8);
    
    std::cout << ">> [算子 1] 脉冲压缩 (cuFFT 加速)" << std::endl;
    std::cout << "   - 精度对齐 (RMSE): " << rmse_pc << "  " << (rmse_pc < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;

    std::cout << "\n>> [算子 2] 多普勒处理 (跨距内存转置)" << std::endl;
    std::cout << "   - 精度对齐 (RMSE): " << rmse_doppler << "  " << (rmse_doppler < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;

    std::cout << "\n>> [算子 3] CA-CFAR 恒虚警 (原生 Kernel 极速滑窗)" << std::endl;
    std::cout << "   - 锁定目标通道: 行索引 [" << target_doppler_bin << "]" << std::endl;
    std::cout << "   - 精度对齐 (RMSE): " << rmse_cfar << "  " << (rmse_cfar < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;
    std::cout << "==============================================================" << std::endl;

    // ==========================================
    // 7. C++ 算力结果导出 (供 Python 渲染，完美对齐基线 4 图)
    // ==========================================
    std::cout << "\n[6/6] 正在导出 C++ 计算结果为 .npy 文件..." << std::endl;

    // --- 图 1: 脉冲压缩距离像 (取第 0 个脉冲) ---
    std::vector<double> pc_profile_db(samples_per_pulse);
    for(int i = 0; i < samples_per_pulse; ++i) {
        float mag = cuCabsf(h_pc_out[i]); 
        pc_profile_db[i] = 20.0 * std::log10(mag + 1e-10);
    }
    cnpy::npy_save("../datas/task1/cpp_pc_profile_db.npy", &pc_profile_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");

    // --- 图 2: 完整 Range-Doppler 功率矩阵 (用于热力图) ---
    // 我们在步骤 4 已经在 CPU 计算了功率矩阵 h_power_matrix，直接导出即可
    cnpy::npy_save("../datas/task1/cpp_doppler_power_matrix.npy", &h_power_matrix[0], {static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)}, "w");
    // --- 图 3: CFAR 信号与阈值 + 目标通道索引 ---
    std::vector<double> sig_db(samples_per_pulse);
    std::vector<double> thresh_db(samples_per_pulse);
    for(int i = 0; i < samples_per_pulse; ++i) {
        sig_db[i] = 10.0 * std::log10(h_signal_to_detect[i] + 1e-10);
        thresh_db[i] = 10.0 * std::log10(h_cfar_out[i] + 1e-10);
    }
    cnpy::npy_save("../datas/task1/cpp_cfar_signal_db.npy", &sig_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpp_cfar_thresh_db.npy", &thresh_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");

    // 保存 target_doppler_bin 标量，cnpy 保存为长度为1的数组
    int t_bin_arr[1] = {target_doppler_bin};
    cnpy::npy_save("../datas/task1/cpp_target_doppler_bin.npy", t_bin_arr, {1}, "w");

    // --- 图 4: 模糊函数 (之前已经实现) ---
    cnpy::npy_save("../datas/task1/cpp_ambg_matrix.npy", &ambg_db[0], {static_cast<size_t>(num_delays), static_cast<size_t>(waveform_len)}, "w");

    std::cout << ">> 💾 完美对齐的雷达数据已成功导出！" << std::endl;
    

    return 0;
}