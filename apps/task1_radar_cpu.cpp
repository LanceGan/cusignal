#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cnpy.h"
#include "cusignal/core/complex.h"
#include "cusignal/core/host_array.h"
#include "cusignal/cpu/radartools_cpu.h"

namespace {

using Complex = cusignal::core::Complex64;

double elapsed_ms(std::chrono::steady_clock::time_point begin,
                  std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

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
        float max_power = power[peak_idx];
        for (int candidate : current_cluster) {
            if (power[candidate] > max_power) {
                max_power = power[candidate];
                peak_idx = candidate;
            }
        }
        cluster_peaks.push_back({peak_idx, max_power});
        current_cluster.clear();
    };

    for (int index = 0; index < static_cast<int>(mask.size()); ++index) {
        if (!mask[index]) {
            continue;
        }

        if (current_cluster.empty() || (index - current_cluster.back() <= cluster_tol)) {
            current_cluster.push_back(index);
            continue;
        }

        push_cluster_peak();
        current_cluster = {index};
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

double calc_rmse_complex(const std::vector<Complex>& out, const std::vector<Complex>& gt) {
    double mse_sum = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
        const float dx = out[index].real() - gt[index].real();
        const float dy = out[index].imag() - gt[index].imag();
        mse_sum += static_cast<double>(dx) * dx + static_cast<double>(dy) * dy;
    }
    return std::sqrt(mse_sum / static_cast<double>(out.size()));
}

double calc_relative_error_complex(const std::vector<Complex>& out, const std::vector<Complex>& gt) {
    double diff_energy = 0.0;
    double gt_energy = 0.0;
    for (size_t index = 0; index < out.size(); ++index) {
        const double dx = static_cast<double>(out[index].real()) - gt[index].real();
        const double dy = static_cast<double>(out[index].imag()) - gt[index].imag();
        diff_energy += dx * dx + dy * dy;
        gt_energy += static_cast<double>(gt[index].real()) * gt[index].real()
                   + static_cast<double>(gt[index].imag()) * gt[index].imag();
    }
    if (gt_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / gt_energy);
}

double calc_rmse_cfar(const std::vector<float>& out, const std::vector<float>& gt, int margin) {
    double mse_sum = 0.0;
    double gt_energy_sum = 0.0;
    int valid_count = 0;

    for (int index = margin; index < static_cast<int>(out.size()) - margin; ++index) {
        const double diff = static_cast<double>(out[index]) - gt[index];
        mse_sum += diff * diff;
        gt_energy_sum += static_cast<double>(gt[index]) * gt[index];
        ++valid_count;
    }

    return std::sqrt(mse_sum / valid_count) / std::sqrt(gt_energy_sum / valid_count);
}

double calc_relative_error_cfar(const std::vector<float>& out, const std::vector<float>& gt, int margin) {
    double diff_energy = 0.0;
    double gt_energy = 0.0;
    for (int index = margin; index < static_cast<int>(out.size()) - margin; ++index) {
        const double diff = static_cast<double>(out[index]) - gt[index];
        diff_energy += diff * diff;
        gt_energy += static_cast<double>(gt[index]) * gt[index];
    }
    if (gt_energy <= 1e-20) {
        return 0.0;
    }
    return std::sqrt(diff_energy / gt_energy);
}

std::vector<Complex> load_complex_npy(const cnpy::NpyArray& array, size_t expected_count) {
    if (array.word_size != sizeof(Complex)) {
        throw std::runtime_error("task1 cpu: complex npy word size mismatch");
    }
    if (array.num_vals != expected_count) {
        throw std::runtime_error("task1 cpu: complex npy element count mismatch");
    }
    const Complex* data = array.data<Complex>();
    return std::vector<Complex>(data, data + expected_count);
}

}  // namespace

int main() {
    std::cout << "========== 开始执行任务一CPU版本 ==========\n" << std::endl;

    const int num_pulses = 64;
    const int samples_per_pulse = 5000;
    const int waveform_len = 500;
    const int total_elements = num_pulses * samples_per_pulse;
    const float fs = 50e6f;
    const float prf = 10e3f;

    const int num_guard_cells = 20;
    const int num_train_cells = 20;
    const float pfa = 1e-6f;
    const int margin = num_guard_cells + num_train_cells;
    const float range_resolution = 3e8f / (2.0f * fs);

    auto vector_max = [](const std::vector<float>& values) {
        return values.empty() ? 0.0f : *std::max_element(values.begin(), values.end());
    };

    std::cout << "[1/5] 加载 Python 基准数据..." << std::endl;
    const cnpy::NpyArray arr_echo = cnpy::npy_load("../datas/task1/data_echo_matrix.npy");
    const cnpy::NpyArray arr_wf = cnpy::npy_load("../datas/task1/data_waveform.npy");
    const cnpy::NpyArray arr_pc_gt = cnpy::npy_load("../datas/task1/data_compressed_matrix.npy");
    const cnpy::NpyArray arr_doppler_gt = cnpy::npy_load("../datas/task1/data_doppler_matrix.npy");
    const cnpy::NpyArray arr_cfar_gt = cnpy::npy_load("../datas/task1/data_cfar_threshold.npy");

    const std::vector<Complex> echo = load_complex_npy(arr_echo, total_elements);
    const std::vector<Complex> waveform = load_complex_npy(arr_wf, waveform_len);
    const std::vector<Complex> pc_gt = load_complex_npy(arr_pc_gt, total_elements);
    const std::vector<Complex> doppler_gt = load_complex_npy(arr_doppler_gt, total_elements);
    const std::vector<float> cfar_gt(arr_cfar_gt.data<float>(), arr_cfar_gt.data<float>() + samples_per_pulse);
    std::cout << "   - 数据规模: 脉冲数=" << num_pulses
              << ", 每脉冲采样点=" << samples_per_pulse
              << ", 波形长度=" << waveform_len << std::endl;
    std::cout << "   - CFAR 参数: guard=" << num_guard_cells
              << ", train=" << num_train_cells
              << ", Pfa=" << pfa
              << ", 有效检测区间=[" << margin << ", " << (samples_per_pulse - margin - 1) << "]" << std::endl;
    std::cout << "   - 数据加载完成: 回波矩阵/脉压真值/多普勒真值尺寸均为 "
              << num_pulses << " x " << samples_per_pulse << std::endl;

    cusignal::core::HostArray<Complex> echo_array(
        std::vector<size_t>{static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)});
    cusignal::core::HostArray<Complex> waveform_array(std::vector<size_t>{static_cast<size_t>(waveform_len)});
    echo_array.from_host(echo);
    waveform_array.from_host(waveform);

    std::cout << "[2/5] CPU 脉冲压缩..." << std::endl;
    std::cout << "   - 正在逐脉冲执行匹配滤波，生成距离压缩结果。" << std::endl;
    const auto pulse_start = std::chrono::steady_clock::now();
    auto compressed_array = cusignal::cpu::radartools::pulse_compression(echo_array, waveform_array);
    const auto pulse_end = std::chrono::steady_clock::now();
    std::vector<Complex> compressed;
    compressed_array.to_host(compressed);
    std::cout << "   - 脉冲压缩完成: 输出矩阵尺寸=" << num_pulses << " x " << samples_per_pulse
              << ", 首样本幅值=" << (compressed.empty() ? 0.0f : cusignal::core::abs(compressed.front())) << std::endl;

    std::cout << "[3/5] CPU 多普勒处理..." << std::endl;
    std::cout << "   - 正在沿慢时间维加窗并做多普勒 FFT，形成距离-多普勒矩阵。" << std::endl;
    const auto doppler_start = std::chrono::steady_clock::now();
    auto doppler_array = cusignal::cpu::radartools::pulse_doppler(compressed_array, "hamming");
    const auto doppler_end = std::chrono::steady_clock::now();
    std::vector<Complex> doppler;
    doppler_array.to_host(doppler);

    std::vector<float> power_matrix(total_elements, 0.0f);
    int target_doppler_bin = 0;
    float max_power = -1.0f;
    for (int row = 0; row < num_pulses; ++row) {
        for (int col = 0; col < samples_per_pulse; ++col) {
            const int index = row * samples_per_pulse + col;
            const float power = cusignal::core::norm(doppler[index]);
            power_matrix[index] = power;
            if (power > max_power) {
                max_power = power;
                target_doppler_bin = row;
            }
        }
    }

    std::vector<float> signal_to_detect(samples_per_pulse, 0.0f);
    for (int col = 0; col < samples_per_pulse; ++col) {
        signal_to_detect[col] = power_matrix[target_doppler_bin * samples_per_pulse + col];
    }
    auto row_begin = power_matrix.begin() + target_doppler_bin * samples_per_pulse;
    auto row_end = row_begin + samples_per_pulse;
    const auto best_range_it = std::max_element(row_begin, row_end);
    const int strongest_range_bin = static_cast<int>(std::distance(row_begin, best_range_it));
    std::cout << "   - 多普勒处理完成: 输出矩阵尺寸=" << num_pulses << " x " << samples_per_pulse << std::endl;
    std::cout << "   - 当前最强目标通道=第 " << target_doppler_bin
              << " 行, 峰值距离单元=" << strongest_range_bin
              << ", 峰值功率=" << (best_range_it == row_end ? 0.0f : *best_range_it) << std::endl;

    std::cout << "[4/5] CPU CA-CFAR + NMS..." << std::endl;
    std::cout << "   - 正在对最强多普勒通道执行 CA-CFAR 检测，并进行目标凝聚。" << std::endl;
    cusignal::core::HostArray<float> signal_array(std::vector<size_t>{static_cast<size_t>(samples_per_pulse)});
    signal_array.from_host(signal_to_detect);
    const auto cfar_start = std::chrono::steady_clock::now();
    auto [cfar_threshold_array, cfar_mask_array] = cusignal::cpu::radartools::ca_cfar(
        signal_array, num_guard_cells, num_train_cells, pfa);
    const auto cfar_end = std::chrono::steady_clock::now();
    std::vector<float> cfar_threshold;
    std::vector<uint8_t> cfar_mask;
    cfar_threshold_array.to_host(cfar_threshold);
    cfar_mask_array.to_host(cfar_mask);
    const int raw_detection_count = static_cast<int>(std::count(cfar_mask.begin(), cfar_mask.end(), static_cast<uint8_t>(1)));
    std::cout << "   - CFAR 完成: 原始超门限点数=" << raw_detection_count
              << ", 最大门限值=" << vector_max(cfar_threshold) << std::endl;
    const std::vector<int> final_targets = apply_nms(cfar_mask, signal_to_detect, waveform_len / 2);
    std::cout << "   - NMS 完成: 目标数量=" << final_targets.size() << std::endl;
    for (int target_index : final_targets) {
        std::cout << "      - 目标距离索引=" << target_index
                  << ", 物理距离=" << target_index * range_resolution << " 米" << std::endl;
    }

    std::cout << "[5/5] CPU 模糊函数..." << std::endl;
    std::cout << "   - 正在评估参考发射波形的距离-多普勒耦合特性。" << std::endl;
    const auto ambg_start = std::chrono::steady_clock::now();
    auto ambg_array = cusignal::cpu::radartools::ambgfun(waveform_array, fs, prf);
    const auto ambg_end = std::chrono::steady_clock::now();
    std::vector<float> ambg;
    ambg_array.to_host(ambg);
    const auto& ambg_shape = ambg_array.shape();
    std::cout << "   - 模糊函数计算完成: 矩阵尺寸=" << ambg_shape[0]
              << " x " << ambg_shape[1]
              << ", 最大响应=" << vector_max(ambg) << std::endl;

    const double rmse_pc = calc_rmse_complex(compressed, pc_gt);
    const double rmse_doppler = calc_rmse_complex(doppler, doppler_gt);
    const double rmse_cfar = calc_rmse_cfar(cfar_threshold, cfar_gt, margin);
    const double rel_pc = calc_relative_error_complex(compressed, pc_gt);
    const double rel_doppler = calc_relative_error_complex(doppler, doppler_gt);
    const double rel_cfar = calc_relative_error_cfar(cfar_threshold, cfar_gt, margin);

    std::cout << "\n================ 任务一CPU版本结果报告(以python代码得到的npy数据为基准进行对比) ================" << std::endl;
    // std::cout << std::fixed << std::setprecision(8);
    // std::cout << "本次运行说明: 已完成脉冲压缩、多普勒处理、CA-CFAR 检测和模糊函数评估四个关键阶段。" << std::endl;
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
    std::cout << "=============================================" << std::endl;

    const double pulse_ms = elapsed_ms(pulse_start, pulse_end);
    const double doppler_ms = elapsed_ms(doppler_start, doppler_end);
    const double cfar_ms = elapsed_ms(cfar_start, cfar_end);
    const double ambg_ms = elapsed_ms(ambg_start, ambg_end);

    std::cout << "\nCPU 耗时统计(ms):"<< std::endl;
    std::cout << " pulse_compression=" << pulse_ms<< std::endl;
    std::cout << " pulse_doppler=" << doppler_ms<< std::endl;
    std::cout << " ca_cfar+nms=" << cfar_ms<< std::endl;
    std::cout << " ambgfun=" << ambg_ms<< std::endl;
    std::cout << std::endl;

    std::cout << "\n正在导出CPU计算结果..." << std::endl;
    std::vector<double> pc_profile_db(samples_per_pulse);
    for (int index = 0; index < samples_per_pulse; ++index) {
        pc_profile_db[index] = 20.0 * std::log10(cusignal::core::abs(compressed[index]) + 1e-10f);
    }

    std::vector<double> signal_db(samples_per_pulse);
    std::vector<double> threshold_db(samples_per_pulse);
    for (int index = 0; index < samples_per_pulse; ++index) {
        signal_db[index] = 10.0 * std::log10(signal_to_detect[index] + 1e-10f);
        threshold_db[index] = 10.0 * std::log10(cfar_threshold[index] + 1e-10f);
    }

    std::vector<double> ambg_abs(ambg.size());
    for (size_t index = 0; index < ambg.size(); ++index) {
        ambg_abs[index] = ambg[index];
    }

    cnpy::npy_save("../datas/task1/cpu_compressed_matrix.npy", compressed.data(),
                   {static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_doppler_matrix.npy", doppler.data(),
                   {static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_cfar_threshold.npy", cfar_threshold.data(),
                   {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_pc_profile_db.npy", pc_profile_db.data(),
                   {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_doppler_power_matrix.npy", power_matrix.data(),
                   {static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_cfar_signal_db.npy", signal_db.data(),
                   {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_cfar_thresh_db.npy", threshold_db.data(),
                   {static_cast<size_t>(samples_per_pulse)}, "w");
    cnpy::npy_save("../datas/task1/cpu_target_doppler_bin.npy", &target_doppler_bin, {1}, "w");
    cnpy::npy_save("../datas/task1/cpu_ambg_matrix.npy", ambg_abs.data(),
                   std::vector<size_t>{ambg_shape[0], ambg_shape[1]}, "w");

    std::cout << ">> CPU数据成功导出！" << std::endl;
    return 0;
}
