#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <cstdint> 
#include "cnpy.h"
#include <cuComplex.h>
#include "cusignal/core/device_array.h"
#include "cusignal/gpu/radartools.h"

// ==========================================
// 辅助后处理函数：目标凝聚 (NMS)
// ==========================================
std::vector<int> apply_nms(
    const std::vector<uint8_t>& mask,
    const std::vector<float>& power,
    int cluster_tol,
    float min_peak_ratio = 0.01f) {
    struct ClusterPeak {
        int index;
        float power;
    };

    std::vector<ClusterPeak> cluster_peaks;
    std::vector<int> current_cluster;
    
    auto push_cluster_peak = [&]() {
        if (current_cluster.empty()) {
            return;
        }
        int peak_idx = current_cluster[0];
        float max_pwr = power[peak_idx];
        for (int idx : current_cluster) {
            if (power[idx] > max_pwr) {
                max_pwr = power[idx];
                peak_idx = idx;
            }
        }
        cluster_peaks.push_back({peak_idx, max_pwr});
        current_cluster.clear();
    };

    for (int i = 0; i < mask.size(); ++i) {
        if (mask[i]) {
            if (current_cluster.empty() || (i - current_cluster.back() <= cluster_tol)) {
                current_cluster.push_back(i);
            } else {
                push_cluster_peak();
                current_cluster.push_back(i);
            }
        }
    }
    push_cluster_peak();

    if (cluster_peaks.empty()) {
        return {};
    }

    float strongest_power = 0.0f;
    for (const auto& peak : cluster_peaks) {
        strongest_power = std::max(strongest_power, peak.power);
    }

    std::vector<int> target_indices;
    for (const auto& peak : cluster_peaks) {
        if (peak.power >= strongest_power * min_peak_ratio) {
            target_indices.push_back(peak.index);
        }
    }
    return target_indices;
}

// ==========================================
// 辅助对账函数 (计算 RMSE)
// ==========================================
double calc_rmse_complex(const std::vector<cuFloatComplex>& out, const std::vector<cuFloatComplex>& gt, int total_elements) {
    double mse_sum = 0.0;
    for (int i = 0; i < total_elements; ++i) {
        float dx = out[i].x - gt[i].x;
        float dy = out[i].y - gt[i].y;
        mse_sum += (dx * dx + dy * dy);
    }
    return std::sqrt(mse_sum / total_elements);
}

double calc_rmse_cfar(const std::vector<float>& out, const std::vector<float>& gt, int size, int margin) {
    double mse_sum = 0.0;
    double gt_energy_sum = 0.0; 
    int valid_count = 0;
    for (int i = margin; i < size - margin; ++i) {
        float diff = out[i] - gt[i];
        mse_sum += diff * diff;
        gt_energy_sum += gt[i] * gt[i];
        valid_count++;
    }
    return std::sqrt(mse_sum / valid_count) / std::sqrt(gt_energy_sum / valid_count); 
}

int main() {
    std::cout << "========== 任务一: 核心流水线终极三连杀对账 ==========\n" << std::endl;

    // 1. 物理参数定义
    int num_pulses = 64;
    int samples_per_pulse = 5000;
    int waveform_len = 500;
    int total_elements = num_pulses * samples_per_pulse;
    float fs = 50e6f;
    float prf = 10e3f;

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
    cnpy::NpyArray arr_cfar_gt    = cnpy::npy_load("../datas/task1/data_cfar_threshold.npy");

    std::vector<cuFloatComplex> h_echo(arr_echo.data<cuFloatComplex>(), arr_echo.data<cuFloatComplex>() + total_elements);
    std::vector<cuFloatComplex> h_wf(arr_wf.data<cuFloatComplex>(), arr_wf.data<cuFloatComplex>() + waveform_len);
    std::vector<cuFloatComplex> h_pc_gt(arr_pc_gt.data<cuFloatComplex>(), arr_pc_gt.data<cuFloatComplex>() + total_elements);
    std::vector<cuFloatComplex> h_doppler_gt(arr_doppler_gt.data<cuFloatComplex>(), arr_doppler_gt.data<cuFloatComplex>() + total_elements);
    std::vector<float> h_cfar_gt(arr_cfar_gt.data<float>(), arr_cfar_gt.data<float>() + samples_per_pulse);

    // ==========================================
    // 3. GPU 阶段一：二维频域矩阵狂飙
    // ==========================================
    std::cout << "[2/5] 启动 GPU 算子 1: 脉冲压缩..." << std::endl;
    const auto pulse_start = std::chrono::steady_clock::now();
    // 【全新架构】：显式声明二维结构，唤醒 DeviceArray 维度记忆
    cusignal::core::DeviceArray<cuFloatComplex> d_echo(std::vector<size_t>{(size_t)num_pulses, (size_t)samples_per_pulse});
    cusignal::core::DeviceArray<cuFloatComplex> d_wf(std::vector<size_t>{(size_t)waveform_len});
    
    d_echo.to_device(h_echo);
    d_wf.to_device(h_wf);

    // 【全新接口】：告别外部传参，函数式完美调用，移动语义零拷贝返回！
    auto d_pc_out = cusignal::gpu::radartools::pulse_compression(d_echo, d_wf);
    const auto pulse_end = std::chrono::steady_clock::now();

    std::cout << "[3/5] 启动 GPU 算子 2: 脉冲多普勒处理..." << std::endl;
    const auto doppler_start = std::chrono::steady_clock::now();
    auto d_doppler_out = cusignal::gpu::radartools::pulse_doppler(d_pc_out, "hamming");
    const auto doppler_end = std::chrono::steady_clock::now();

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
    const auto cfar_start = std::chrono::steady_clock::now();
    cusignal::core::DeviceArray<float> d_signal_to_detect(std::vector<size_t>{(size_t)samples_per_pulse});
    d_signal_to_detect.to_device(h_signal_to_detect);//搬运到GPU

    auto [d_cfar_thresh_out, d_cfar_mask] = cusignal::gpu::radartools::ca_cfar(d_signal_to_detect, num_guard_cells, num_train_cells, pfa);

    std::vector<float> h_cfar_out(samples_per_pulse);
    d_cfar_thresh_out.to_host(h_cfar_out);
    
    std::vector<uint8_t> h_cfar_mask(samples_per_pulse);
    d_cfar_mask.to_host(h_cfar_mask);

    // ==========================================
    // 5.2 CPU 阶段：执行目标凝聚 (NMS)
    // ==========================================
    int cluster_tol = waveform_len / 2;
    std::vector<int> final_targets = apply_nms(h_cfar_mask, h_signal_to_detect, cluster_tol);
    const auto cfar_end = std::chrono::steady_clock::now();
    std::cout << "   >> [雷达警报] NMS 目标凝聚完成，检测到目标数量: " << final_targets.size() << std::endl;
    for (int t_idx : final_targets) {
        // 假设采样率 50MHz
        std::cout << "      - 发现目标！距离索引: " << t_idx << " | 物理距离: " << t_idx * (3e8 / (2 * 50e6)) << " 米" << std::endl;
    }

    // ==========================================
    // 5.3 GPU 阶段三：模糊函数 (Ambiguity Function) 评估
    // ==========================================
    std::cout << "[5.5/6] 启动 GPU 算子 4: 模糊函数 (AF) 评估计算..." << std::endl;
    const auto ambg_start = std::chrono::steady_clock::now();
    // 【全新接口】：极简调用，动态 NMS 数组申请在内部完成
    auto d_ambg_out = cusignal::gpu::radartools::ambgfun(d_wf, fs, prf);

    int total_ambg_elements = d_ambg_out.size();
    std::vector<float> h_ambg_out(total_ambg_elements);
    d_ambg_out.to_host(h_ambg_out);
    const auto ambg_end = std::chrono::steady_clock::now();

    // ==========================================
    // 6. 终极对账结果打印
    // ==========================================
    std::vector<cuFloatComplex> h_pc_out(total_elements);
    d_pc_out.to_host(h_pc_out);

    double rmse_pc = calc_rmse_complex(h_pc_out, h_pc_gt, total_elements);
    double rmse_doppler = calc_rmse_complex(h_doppler_out, h_doppler_gt, total_elements);
    double rmse_cfar = calc_rmse_cfar(h_cfar_out, h_cfar_gt, samples_per_pulse, margin);

    const auto pulse_ms = std::chrono::duration_cast<std::chrono::milliseconds>(pulse_end - pulse_start).count();
    const auto doppler_ms = std::chrono::duration_cast<std::chrono::milliseconds>(doppler_end - doppler_start).count();
    const auto cfar_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cfar_end - cfar_start).count();
    const auto ambg_ms = std::chrono::duration_cast<std::chrono::milliseconds>(ambg_end - ambg_start).count();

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

    std::cout << "\n================ GPU 对账报告 ================" << std::endl;
    std::cout << "脉冲压缩 RMSE: " << rmse_pc << std::endl;
    std::cout << "多普勒处理 RMSE: " << rmse_doppler << std::endl;
    std::cout << "CA-CFAR RMSE: " << rmse_cfar << std::endl;
    std::cout << "目标通道索引: " << target_doppler_bin << std::endl;
    std::cout << "检测目标数量: " << final_targets.size() << std::endl;
    for (int target_index : final_targets) {
        std::cout << "  - 距离索引: " << target_index
                  << " | 物理距离: " << target_index * (3e8 / (2 * fs))
                  << " 米" << std::endl;
    }
    std::cout << "=============================================" << std::endl;

    std::cout << "\nGPU 耗时统计(ms):"
              << " pulse_compression=" << pulse_ms
              << ", pulse_doppler=" << doppler_ms
              << ", ca_cfar+nms=" << cfar_ms
              << ", ambgfun=" << ambg_ms
              << std::endl;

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

    int t_bin_arr[1] = {target_doppler_bin};
    cnpy::npy_save("../datas/task1/cpp_target_doppler_bin.npy", t_bin_arr, {1}, "w");

    // --- 图 4: 模糊函数 ---
    const auto& ambg_shape = d_ambg_out.shape();
    cnpy::npy_save("../datas/task1/cpp_ambg_matrix.npy", h_ambg_out.data(), {ambg_shape[0], ambg_shape[1]}, "w");

    std::cout << ">> 💾 完美对齐的雷达数据已成功导出！" << std::endl;
    return 0;
}
