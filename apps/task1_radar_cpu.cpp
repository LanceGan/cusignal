#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cnpy.h"

namespace {

using Complex = std::complex<float>;

constexpr float kPi = 3.14159265358979323846f;

std::vector<int> apply_nms(const std::vector<uint8_t>& mask, const std::vector<float>& power, int cluster_tol) {
    std::vector<int> target_indices;
    std::vector<int> current_cluster;

    for (int index = 0; index < static_cast<int>(mask.size()); ++index) {
        if (!mask[index]) {
            continue;
        }

        if (current_cluster.empty() || (index - current_cluster.back() <= cluster_tol)) {
            current_cluster.push_back(index);
            continue;
        }

        int peak_idx = current_cluster[0];
        float max_power = power[peak_idx];
        for (int candidate : current_cluster) {
            if (power[candidate] > max_power) {
                max_power = power[candidate];
                peak_idx = candidate;
            }
        }
        target_indices.push_back(peak_idx);
        current_cluster = {index};
    }

    if (!current_cluster.empty()) {
        int peak_idx = current_cluster[0];
        float max_power = power[peak_idx];
        for (int candidate : current_cluster) {
            if (power[candidate] > max_power) {
                max_power = power[candidate];
                peak_idx = candidate;
            }
        }
        target_indices.push_back(peak_idx);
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

std::vector<Complex> pulse_compression_cpu(
    const std::vector<Complex>& echo,
    const std::vector<Complex>& waveform,
    int num_pulses,
    int samples_per_pulse) {
    const int waveform_len = static_cast<int>(waveform.size());
    std::vector<Complex> out(static_cast<size_t>(num_pulses) * samples_per_pulse, Complex(0.0f, 0.0f));

    for (int pulse = 0; pulse < num_pulses; ++pulse) {
        const int row_offset = pulse * samples_per_pulse;
        for (int sample = 0; sample < samples_per_pulse; ++sample) {
            Complex acc(0.0f, 0.0f);
            for (int tap = 0; tap < waveform_len; ++tap) {
                const int echo_idx = row_offset + ((sample + tap) % samples_per_pulse);
                acc += echo[echo_idx] * std::conj(waveform[tap]);
            }
            out[row_offset + sample] = acc;
        }
    }

    return out;
}

float window_value(const std::string& window, int index, int num_pulses) {
    if (window == "hamming") {
        return 0.54f - 0.46f * std::cos((2.0f * kPi * index) / num_pulses);
    }
    if (window == "hann" || window == "hanning") {
        return 0.5f - 0.5f * std::cos((2.0f * kPi * index) / num_pulses);
    }
    if (window == "blackman") {
        const float phase = (2.0f * kPi * index) / num_pulses;
        return 0.42f - 0.5f * std::cos(phase) + 0.08f * std::cos(2.0f * phase);
    }
    return 1.0f;
}

std::vector<Complex> pulse_doppler_cpu(
    const std::vector<Complex>& compressed,
    int num_pulses,
    int samples_per_pulse,
    const std::string& window) {
    std::vector<Complex> out(static_cast<size_t>(num_pulses) * samples_per_pulse, Complex(0.0f, 0.0f));

    for (int sample = 0; sample < samples_per_pulse; ++sample) {
        for (int freq_bin = 0; freq_bin < num_pulses; ++freq_bin) {
            Complex acc(0.0f, 0.0f);
            for (int pulse = 0; pulse < num_pulses; ++pulse) {
                const float w = window_value(window, pulse, num_pulses);
                const float angle = -2.0f * kPi * freq_bin * pulse / num_pulses;
                const Complex twiddle(std::cos(angle), std::sin(angle));
                acc += compressed[pulse * samples_per_pulse + sample] * w * twiddle;
            }
            out[freq_bin * samples_per_pulse + sample] = acc;
        }
    }

    return out;
}

std::pair<std::vector<float>, std::vector<uint8_t>> ca_cfar_cpu(
    const std::vector<float>& signal,
    int num_guard_cells,
    int num_train_cells,
    float pfa) {
    const int size = static_cast<int>(signal.size());
    const int margin = num_guard_cells + num_train_cells;
    const int train_count = 2 * num_train_cells;
    const float alpha = train_count * (std::pow(pfa, -1.0f / train_count) - 1.0f);

    std::vector<float> threshold(size, 1e30f);
    std::vector<uint8_t> mask(size, 0);

    for (int index = margin; index < size - margin; ++index) {
        float sum = 0.0f;
        for (int offset = 1; offset <= num_train_cells; ++offset) {
            sum += signal[index - num_guard_cells - offset];
            sum += signal[index + num_guard_cells + offset];
        }
        threshold[index] = (sum / train_count) * alpha;
        mask[index] = signal[index] > threshold[index] ? 1 : 0;
    }

    return {threshold, mask};
}

std::vector<Complex> ambgfun_cpu(const std::vector<Complex>& waveform) {
    const int n = static_cast<int>(waveform.size());
    const int num_delays = 2 * n - 1;
    std::vector<Complex> out(static_cast<size_t>(n) * num_delays, Complex(0.0f, 0.0f));

    for (int tau_idx = 0; tau_idx < num_delays; ++tau_idx) {
        const int tau = tau_idx - (n - 1);
        for (int doppler = 0; doppler < n; ++doppler) {
            Complex acc(0.0f, 0.0f);
            for (int sample = 0; sample < n; ++sample) {
                const int shifted = sample - tau;
                if (shifted < 0 || shifted >= n) {
                    continue;
                }
                const Complex lagged = waveform[sample] * std::conj(waveform[shifted]);
                const float angle = -2.0f * kPi * doppler * sample / n;
                const Complex twiddle(std::cos(angle), std::sin(angle));
                acc += lagged * twiddle;
            }
            const int shifted_doppler = (doppler + n / 2) % n;
            out[shifted_doppler * num_delays + tau_idx] = acc;
        }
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

    std::cout << "[2/5] CPU 脉冲压缩..." << std::endl;
    const auto pulse_start = std::chrono::steady_clock::now();
    const std::vector<Complex> compressed = pulse_compression_cpu(echo, waveform, num_pulses, samples_per_pulse);
    const auto pulse_end = std::chrono::steady_clock::now();

    std::cout << "[3/5] CPU 多普勒处理..." << std::endl;
    const auto doppler_start = std::chrono::steady_clock::now();
    const std::vector<Complex> doppler = pulse_doppler_cpu(compressed, num_pulses, samples_per_pulse, "hamming");
    const auto doppler_end = std::chrono::steady_clock::now();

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
    const auto cfar_start = std::chrono::steady_clock::now();
    const auto [cfar_threshold, cfar_mask] = ca_cfar_cpu(signal_to_detect, num_guard_cells, num_train_cells, pfa);
    const std::vector<int> final_targets = apply_nms(cfar_mask, signal_to_detect, waveform_len / 2);
    const auto cfar_end = std::chrono::steady_clock::now();

    std::cout << "[5/5] CPU 模糊函数..." << std::endl;
    const auto ambg_start = std::chrono::steady_clock::now();
    const std::vector<Complex> ambg = ambgfun_cpu(waveform);
    const auto ambg_end = std::chrono::steady_clock::now();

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
                  << " | 物理距离: " << target_index * (3e8 / (2 * 50e6))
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
        ambg_abs[index] = std::abs(ambg[index]);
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
                   {static_cast<size_t>(waveform_len), static_cast<size_t>(2 * waveform_len - 1)}, "w");

    return 0;
}
