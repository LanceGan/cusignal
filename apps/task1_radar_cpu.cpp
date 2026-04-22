#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

#include "cnpy.h"
#include "cusignal/core/host_array.h"
#include "cusignal/cpu/radartools_cpu.h"

namespace {

using Complex = std::complex<float>;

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

std::vector<Complex> to_complex_vector(const Complex* data, size_t count) {
    std::vector<Complex> out(count);
    for (size_t index = 0; index < count; ++index) {
        out[index] = data[index];
    }
    return out;
}

}  // namespace

int main() {
    std::cout << "========== 任务一 CPU 基线版本 ==========\n" << std::endl;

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

    std::cout << "[1/5] 加载 Python 基准数据..." << std::endl;
    const cnpy::NpyArray arr_echo = cnpy::npy_load("../datas/task1/data_echo_matrix.npy");
    const cnpy::NpyArray arr_wf = cnpy::npy_load("../datas/task1/data_waveform.npy");
    const cnpy::NpyArray arr_pc_gt = cnpy::npy_load("../datas/task1/data_compressed_matrix.npy");
    const cnpy::NpyArray arr_doppler_gt = cnpy::npy_load("../datas/task1/data_doppler_matrix.npy");
    const cnpy::NpyArray arr_cfar_gt = cnpy::npy_load("../datas/task1/data_cfar_threshold.npy");

    const std::vector<Complex> echo = to_complex_vector(arr_echo.data<Complex>(), total_elements);
    const std::vector<Complex> waveform = to_complex_vector(arr_wf.data<Complex>(), waveform_len);
    const std::vector<Complex> pc_gt = to_complex_vector(arr_pc_gt.data<Complex>(), total_elements);
    const std::vector<Complex> doppler_gt = to_complex_vector(arr_doppler_gt.data<Complex>(), total_elements);
    const std::vector<float> cfar_gt(arr_cfar_gt.data<float>(), arr_cfar_gt.data<float>() + samples_per_pulse);

    cusignal::core::HostArray<Complex> echo_array(
        std::vector<size_t>{static_cast<size_t>(num_pulses), static_cast<size_t>(samples_per_pulse)});
    cusignal::core::HostArray<Complex> waveform_array(std::vector<size_t>{static_cast<size_t>(waveform_len)});
    echo_array.from_host(echo);
    waveform_array.from_host(waveform);

    std::cout << "[2/5] CPU 脉冲压缩..." << std::endl;
    const auto pulse_start = std::chrono::steady_clock::now();
    auto compressed_array = cusignal::cpu::radartools::pulse_compression(echo_array, waveform_array);
    const auto pulse_end = std::chrono::steady_clock::now();
    std::vector<Complex> compressed;
    compressed_array.to_host(compressed);

    std::cout << "[3/5] CPU 多普勒处理..." << std::endl;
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
            const float power = std::norm(doppler[index]);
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

    std::cout << "[4/5] CPU CA-CFAR + NMS..." << std::endl;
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
    const std::vector<int> final_targets = apply_nms(cfar_mask, signal_to_detect, waveform_len / 2);

    std::cout << "[5/5] CPU 模糊函数..." << std::endl;
    const auto ambg_start = std::chrono::steady_clock::now();
    auto ambg_array = cusignal::cpu::radartools::ambgfun(waveform_array, fs, prf);
    const auto ambg_end = std::chrono::steady_clock::now();
    std::vector<float> ambg;
    ambg_array.to_host(ambg);

    const double rmse_pc = calc_rmse_complex(compressed, pc_gt);
    const double rmse_doppler = calc_rmse_complex(doppler, doppler_gt);
    const double rmse_cfar = calc_rmse_cfar(cfar_threshold, cfar_gt, margin);

    std::cout << "\n================ CPU 对账报告 ================" << std::endl;
    std::cout << std::fixed << std::setprecision(8);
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

    const auto pulse_ms = std::chrono::duration_cast<std::chrono::milliseconds>(pulse_end - pulse_start).count();
    const auto doppler_ms = std::chrono::duration_cast<std::chrono::milliseconds>(doppler_end - doppler_start).count();
    const auto cfar_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cfar_end - cfar_start).count();
    const auto ambg_ms = std::chrono::duration_cast<std::chrono::milliseconds>(ambg_end - ambg_start).count();

    std::cout << "\nCPU 耗时统计(ms):"
              << " pulse_compression=" << pulse_ms
              << ", pulse_doppler=" << doppler_ms
              << ", ca_cfar+nms=" << cfar_ms
              << ", ambgfun=" << ambg_ms
              << std::endl;

    std::cout << "\n导出 CPU 结果..." << std::endl;
    std::vector<double> pc_profile_db(samples_per_pulse);
    for (int index = 0; index < samples_per_pulse; ++index) {
        pc_profile_db[index] = 20.0 * std::log10(std::abs(compressed[index]) + 1e-10f);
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
    const auto& ambg_shape = ambg_array.shape();
    cnpy::npy_save("../datas/task1/cpu_ambg_matrix.npy", ambg_abs.data(),
                   {ambg_shape[0], ambg_shape[1]}, "w");

    return 0;
}
