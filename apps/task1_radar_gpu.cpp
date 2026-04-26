#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include "cnpy.h"
#include "cusignal/core/complex.h"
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

    for (int i = 0; i < static_cast<int>(mask.size()); ++i) {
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
// 辅助对账函数
// ==========================================
using Complex = cusignal::core::Complex64;

double elapsed_ms(std::chrono::steady_clock::time_point begin,
                  std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::vector<Complex> load_complex_npy(const cnpy::NpyArray& array, size_t expected_count) {
    if (array.word_size != sizeof(Complex)) {
        throw std::runtime_error("task1 gpu: complex npy word size mismatch");
    }
    if (array.num_vals != expected_count) {
        throw std::runtime_error("task1 gpu: complex npy element count mismatch");
    }
    const Complex* data = array.data<Complex>();
    return std::vector<Complex>(data, data + expected_count);
}

double calc_rmse_complex(const std::vector<Complex>& out, const std::vector<Complex>& gt, int total_elements) {
    double mse_sum = 0.0;
    for (int i = 0; i < total_elements; ++i) {
        float dx = out[i].x - gt[i].x;
        float dy = out[i].y - gt[i].y;
        mse_sum += (dx * dx + dy * dy);
    }
    return std::sqrt(mse_sum / total_elements);
}

double calc_relative_error_complex(const std::vector<Complex>& out, const std::vector<Complex>& gt, int total_elements) {
    double diff_energy = 0.0;
    double gt_energy = 0.0;
    for (int i = 0; i < total_elements; ++i) {
        const double dx = static_cast<double>(out[i].x) - gt[i].x;
        const double dy = static_cast<double>(out[i].y) - gt[i].y;
        diff_energy += dx * dx + dy * dy;
        gt_energy += static_cast<double>(gt[i].x) * gt[i].x + static_cast<double>(gt[i].y) * gt[i].y;
    }
    if (gt_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / gt_energy);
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

double calc_relative_error_cfar(const std::vector<float>& out, const std::vector<float>& gt, int size, int margin) {
    double diff_energy = 0.0;
    double gt_energy = 0.0;
    for (int i = margin; i < size - margin; ++i) {
        const double diff = static_cast<double>(out[i]) - gt[i];
        diff_energy += diff * diff;
        gt_energy += static_cast<double>(gt[i]) * gt[i];
    }
    if (gt_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / gt_energy);
}

int main() {
    std::cout << "========== 开始执行任务一GPU版本 ==========\n" << std::endl;

    int num_pulses = 64;
    int samples_per_pulse = 5000;
    int waveform_len = 500;
    int total_elements = num_pulses * samples_per_pulse;
    float fs = 50e6f;
    float prf = 10e3f;

    int num_guard_cells = 20;
    int num_train_cells = 20;
    float pfa = 1e-6f;
    int margin = num_guard_cells + num_train_cells;
    const float range_resolution = 3e8f / (2.0f * fs);

    auto complex_abs = [](const Complex& value) {
        return std::sqrt(value.x * value.x + value.y * value.y);
    };

    auto vector_max = [](const std::vector<float>& values) {
        return values.empty() ? 0.0f : *std::max_element(values.begin(), values.end());
    };

    std::cout << "[1/5] 正在从 Python 加载所有基准数据 (.npy)..." << std::endl;
    cnpy::NpyArray arr_echo       = cnpy::npy_load("../datas/task1/data_echo_matrix.npy");
    cnpy::NpyArray arr_wf         = cnpy::npy_load("../datas/task1/data_waveform.npy");
    cnpy::NpyArray arr_pc_gt      = cnpy::npy_load("../datas/task1/data_compressed_matrix.npy");
    cnpy::NpyArray arr_doppler_gt = cnpy::npy_load("../datas/task1/data_doppler_matrix.npy");
    cnpy::NpyArray arr_cfar_gt    = cnpy::npy_load("../datas/task1/data_cfar_threshold.npy");

    std::vector<Complex> h_echo = load_complex_npy(arr_echo, total_elements);
    std::vector<Complex> h_wf = load_complex_npy(arr_wf, waveform_len);
    std::vector<Complex> h_pc_gt = load_complex_npy(arr_pc_gt, total_elements);
    std::vector<Complex> h_doppler_gt = load_complex_npy(arr_doppler_gt, total_elements);
    std::vector<float> h_cfar_gt(arr_cfar_gt.data<float>(), arr_cfar_gt.data<float>() + samples_per_pulse);
    std::cout << "   - 数据规模: 脉冲数=" << num_pulses
              << ", 每脉冲采样点=" << samples_per_pulse
              << ", 波形长度=" << waveform_len << std::endl;
    std::cout << "   - CFAR 参数: guard=" << num_guard_cells
              << ", train=" << num_train_cells
              << ", Pfa=" << pfa
              << ", 有效检测区间=[" << margin << ", " << (samples_per_pulse - margin - 1) << "]" << std::endl;
    std::cout << "   - 数据加载完成: 回波矩阵/脉压真值/多普勒真值尺寸均为 "
              << num_pulses << " x " << samples_per_pulse << std::endl;

    std::cout << "[2/5] 启动 GPU 算子 1: 脉冲压缩..." << std::endl;
    std::cout << "   - 正在将二维回波矩阵和参考发射波形搬运到 GPU，并执行逐脉冲匹配滤波。" << std::endl;
    const auto pulse_start = std::chrono::steady_clock::now();
    cusignal::core::DeviceArray<Complex> d_echo(std::vector<size_t>{(size_t)num_pulses, (size_t)samples_per_pulse});
    cusignal::core::DeviceArray<Complex> d_wf(std::vector<size_t>{(size_t)waveform_len});
    d_echo.to_device(h_echo);
    d_wf.to_device(h_wf);
    auto d_pc_out = cusignal::gpu::radartools::pulse_compression(d_echo, d_wf);
    const auto pulse_end = std::chrono::steady_clock::now();
    std::vector<Complex> h_pc_out(total_elements);
    d_pc_out.to_host(h_pc_out);
    const float pc_first_mag = h_pc_out.empty() ? 0.0f : complex_abs(h_pc_out.front());
    std::cout << "   - 脉冲压缩完成: 输出矩阵尺寸=" << num_pulses << " x " << samples_per_pulse
              << ", 首样本幅值=" << pc_first_mag << std::endl;

    std::cout << "[3/5] 启动 GPU 算子 2: 脉冲多普勒处理..." << std::endl;
    std::cout << "   - 正在沿慢时间维加窗并做频域积累，形成距离-多普勒矩阵。" << std::endl;
    const auto doppler_start = std::chrono::steady_clock::now();
    auto d_doppler_out = cusignal::gpu::radartools::pulse_doppler(d_pc_out, "hamming");
    const auto doppler_end = std::chrono::steady_clock::now();

    std::cout << "   - 正在 CPU 提取目标多普勒通道功率..." << std::endl;
    std::vector<Complex> h_doppler_out(total_elements);
    d_doppler_out.to_host(h_doppler_out);

    int target_doppler_bin = 0;
    float max_power_global = -1.0f;
    std::vector<float> h_power_matrix(total_elements);
    for (int i = 0; i < num_pulses; ++i) {
        for (int j = 0; j < samples_per_pulse; ++j) {
            int idx = i * samples_per_pulse + j;
            float mag = complex_abs(h_doppler_out[idx]);
            float pwr = mag * mag;
            h_power_matrix[idx] = pwr;
            if (pwr > max_power_global) {
                max_power_global = pwr;
                target_doppler_bin = i;
            }
        }
    }

    std::vector<float> h_signal_to_detect(samples_per_pulse);
    for (int j = 0; j < samples_per_pulse; ++j) {
        h_signal_to_detect[j] = h_power_matrix[target_doppler_bin * samples_per_pulse + j];
    }
    auto row_begin = h_power_matrix.begin() + target_doppler_bin * samples_per_pulse;
    auto row_end = row_begin + samples_per_pulse;
    const auto best_range_it = std::max_element(row_begin, row_end);
    const int strongest_range_bin = static_cast<int>(std::distance(row_begin, best_range_it));
    std::cout << "   - 多普勒处理完成: 输出矩阵尺寸=" << num_pulses << " x " << samples_per_pulse << std::endl;
    std::cout << "   - 当前最强目标通道=第 " << target_doppler_bin
              << " 行, 峰值距离单元=" << strongest_range_bin
              << ", 峰值功率=" << (best_range_it == row_end ? 0.0f : *best_range_it) << std::endl;

    std::cout << "[4/5] 启动 GPU 算子 3: CA-CFAR 动态滑窗检测..." << std::endl;
    std::cout << "   - 正在对最强多普勒通道做一维 CA-CFAR 门限估计，并回传检测掩码。" << std::endl;
    const auto cfar_start = std::chrono::steady_clock::now();
    cusignal::core::DeviceArray<float> d_signal_to_detect(std::vector<size_t>{(size_t)samples_per_pulse});
    d_signal_to_detect.to_device(h_signal_to_detect);

    auto [d_cfar_thresh_out, d_cfar_mask] = cusignal::gpu::radartools::ca_cfar(
        d_signal_to_detect, num_guard_cells, num_train_cells, pfa);

    std::vector<float> h_cfar_out(samples_per_pulse);
    d_cfar_thresh_out.to_host(h_cfar_out);

    std::vector<uint8_t> h_cfar_mask(samples_per_pulse);
    d_cfar_mask.to_host(h_cfar_mask);
    const int raw_detection_count = static_cast<int>(std::count(h_cfar_mask.begin(), h_cfar_mask.end(), static_cast<uint8_t>(1)));
    std::cout << "   - CFAR 完成: 原始超门限点数=" << raw_detection_count
              << ", 最大门限值=" << vector_max(h_cfar_out) << std::endl;

    int cluster_tol = waveform_len / 2;
    std::vector<int> final_targets = apply_nms(h_cfar_mask, h_signal_to_detect, cluster_tol);
    const auto cfar_end = std::chrono::steady_clock::now();
    std::cout << "   >> [雷达警报] NMS 目标凝聚完成，检测到目标数量: " << final_targets.size() << std::endl;
    for (int t_idx : final_targets) {
        std::cout << "      - 发现目标！距离索引: " << t_idx
                  << " | 物理距离: " << t_idx * range_resolution << " 米" << std::endl;
    }

    std::cout << "[5/5] 启动 GPU 算子 4: 模糊函数 (AF) 评估计算..." << std::endl;
    std::cout << "   - 正在评估参考发射波形的距离-多普勒耦合特性。" << std::endl;
    const auto ambg_start = std::chrono::steady_clock::now();
    auto d_ambg_out = cusignal::gpu::radartools::ambgfun(d_wf, fs, prf);
    int total_ambg_elements = d_ambg_out.size();
    std::vector<float> h_ambg_out(total_ambg_elements);
    d_ambg_out.to_host(h_ambg_out);
    const auto ambg_end = std::chrono::steady_clock::now();
    const auto& ambg_shape = d_ambg_out.shape();
    std::cout << "   - 模糊函数计算完成: 矩阵尺寸=" << ambg_shape[0]
              << " x " << ambg_shape[1]
              << ", 最大响应=" << vector_max(h_ambg_out) << std::endl;

    double rmse_pc = calc_rmse_complex(h_pc_out, h_pc_gt, total_elements);
    double rmse_doppler = calc_rmse_complex(h_doppler_out, h_doppler_gt, total_elements);
    double rmse_cfar = calc_rmse_cfar(h_cfar_out, h_cfar_gt, samples_per_pulse, margin);
    double rel_pc = calc_relative_error_complex(h_pc_out, h_pc_gt, total_elements);
    double rel_doppler = calc_relative_error_complex(h_doppler_out, h_doppler_gt, total_elements);
    double rel_cfar = calc_relative_error_cfar(h_cfar_out, h_cfar_gt, samples_per_pulse, margin);

    const double pulse_ms = elapsed_ms(pulse_start, pulse_end);
    const double doppler_ms = elapsed_ms(doppler_start, doppler_end);
    const double cfar_ms = elapsed_ms(cfar_start, cfar_end);
    const double ambg_ms = elapsed_ms(ambg_start, ambg_end);

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n================ 任务一GPU版本结果报告(以python代码得到的npy数据为基准进行对比)  ================" << std::endl;
    // std::cout << std::fixed << std::setprecision(8);
    // std::cout << "说明：我们将以python代码得到的npy数据为基准进行对比" << std::endl;

    std::cout << ">> [算子 1] 脉冲压缩" << std::endl;
    std::cout << "   - RMSE: " << rmse_pc << "  " << (rmse_pc < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;
    std::cout << "   - 相对误差: " << rel_pc << std::endl;

    std::cout << "\n>> [算子 2] 多普勒处理" << std::endl;
    std::cout << "   - RMSE: " << rmse_doppler << "  " << (rmse_doppler < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;
    std::cout << "   - 相对误差: " << rel_doppler << std::endl;

    std::cout << "\n>> [算子 3] CA-CFAR 恒虚警" << std::endl;
    std::cout << "   - 锁定目标通道: 行索引 [" << target_doppler_bin << "]" << std::endl;
    std::cout << "   - RMSE: " << rmse_cfar << "  " << (rmse_cfar < 1e-4 ? "✅ PASS" : "❌ FAIL") << std::endl;
    std::cout << "   - 相对误差: " << rel_cfar << std::endl;
    // std::cout << "==============================================================" << std::endl;

    std::cout << "\n================ GPU 对账摘要 ================" << std::endl;
    std::cout << "脉冲压缩 RMSE: " << rmse_pc << std::endl;
    std::cout << "脉冲压缩 相对误差: " << rel_pc << std::endl;
    std::cout << "多普勒处理 RMSE: " << rmse_doppler << std::endl;
    std::cout << "多普勒处理 相对误差: " << rel_doppler << std::endl;
    std::cout << "CA-CFAR RMSE: " << rmse_cfar << std::endl;
    std::cout << "CA-CFAR 相对误差: " << rel_cfar << std::endl;
    std::cout << "目标通道索引: " << target_doppler_bin << std::endl;
    std::cout << "检测目标数量: " << final_targets.size() << std::endl;
    for (int target_index : final_targets) {
        std::cout << "  - 距离索引: " << target_index
                  << " | 物理距离: " << target_index * range_resolution
                  << " 米" << std::endl;
    }
    std::cout << "======================= 任务一GPU版本各阶段耗时报告 ======================" << std::endl;

    std::cout << "\n GPU 耗时统计(ms):"<< std::endl;
    std::cout << " pulse_compression=" << pulse_ms<<std::endl;
    std::cout << " pulse_doppler=" << doppler_ms<<std::endl;
    std::cout  << " ca_cfar+nms=" << cfar_ms<<std::endl;
    std::cout  << " ambgfun=" << ambg_ms<<std::endl;
    std::cout  << std::endl;

    
    std::cout << "==============================================================" << std::endl;

    std::cout << "\n正在导出GPU计算结果..." << std::endl;

    std::vector<double> pc_profile_db(samples_per_pulse);
    for (int i = 0; i < samples_per_pulse; ++i) {
        float mag = complex_abs(h_pc_out[i]);
        pc_profile_db[i] = 20.0 * std::log10(mag + 1e-10);
    }
    cnpy::npy_save("../datas/task1/gpu_pc_profile_db.npy", &pc_profile_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");

    cnpy::npy_save("../datas/task1/gpu_doppler_power_matrix.npy", &h_power_matrix[0], {static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)}, "w");

    std::vector<double> sig_db(samples_per_pulse);
    std::vector<double> thresh_db(samples_per_pulse);
    for (int i = 0; i < samples_per_pulse; ++i) {
        sig_db[i] = 10.0 * std::log10(h_signal_to_detect[i] + 1e-10);
        thresh_db[i] = 10.0 * std::log10(h_cfar_out[i] + 1e-10);
    }
    cnpy::npy_save("../datas/task1/gpu_cfar_signal_db.npy", &sig_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/gpu_cfar_thresh_db.npy", &thresh_db[0], {static_cast<size_t>(samples_per_pulse)}, "w");

    int t_bin_arr[1] = {target_doppler_bin};
    cnpy::npy_save("../datas/task1/gpu_target_doppler_bin.npy", t_bin_arr, {1}, "w");

    cnpy::npy_save("../datas/task1/gpu_ambg_matrix.npy", h_ambg_out.data(), std::vector<size_t>{ambg_shape[0], ambg_shape[1]}, "w");

    std::cout << ">> GPU数据成功导出！" << std::endl;
    return 0;
}
