#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include "cnpy.h"
#include <cuComplex.h>
#include <cufft.h>
#include "cusignal/core/device_array.h"
#include "cusignal/radartools.h"

// 辅助函数：安全检查 NaN
bool is_complex_nan(cuFloatComplex c) {
    return std::isnan(cuCrealf(c)) || std::isnan(cuCimagf(c));
}

int main() {
    std::cout << "========== 侦探模式: C++ 数据安检启动 ==========" << std::endl;

    int num_pulses = 64;
    int samples_per_pulse = 5000;
    int waveform_len = 500;
    int total_elements = num_pulses * samples_per_pulse;

    // 1. 加载数据
    cnpy::NpyArray arr_echo     = cnpy::npy_load("../datas/task1/data_echo_matrix.npy");
    cnpy::NpyArray arr_waveform = cnpy::npy_load("../datas/task1/data_waveform.npy");
    cnpy::NpyArray arr_gt       = cnpy::npy_load("../datas/task1/data_compressed_matrix.npy");

    // ==========================================
    // 【安检口 1】：检查每个元素占用的字节数 (Word Size)
    // ==========================================
    std::cout << "\n[安检 1] 检查数据类型 (单精度复数应为 8 bytes):" << std::endl;
    std::cout << "  Echo 矩阵 word_size: " << arr_echo.word_size << std::endl;
    std::cout << "  Waveform  word_size: " << arr_waveform.word_size << std::endl;
    std::cout << "  GT 标准答案 word_size: " << arr_gt.word_size << std::endl;

    if (arr_echo.word_size != 8 || arr_waveform.word_size != 8 || arr_gt.word_size != 8) {
        std::cerr << ">> [致命错误] 数据类型不对齐！有数据是 complex128 (16字节)。" << std::endl;
        std::cerr << ">> 请回到 Python，用 .astype(cp.complex64) 强制转换后再保存！" << std::endl;
        return -1;
    }

    // ==========================================
    // 【安检口 2】：检查矩阵维度 (Shape)
    // ==========================================
    std::cout << "\n[安检 2] 检查 GT 标准答案维度 (应为 64 x 5000):" << std::endl;
    std::cout << "  GT Shape: ";
    for(auto s : arr_gt.shape) std::cout << s << " ";
    std::cout << std::endl;

    cuFloatComplex* ptr_echo = arr_echo.data<cuFloatComplex>();
    cuFloatComplex* ptr_wf   = arr_waveform.data<cuFloatComplex>();
    cuFloatComplex* ptr_gt   = arr_gt.data<cuFloatComplex>();

    std::vector<cuFloatComplex> h_echo(ptr_echo, ptr_echo + total_elements);
    std::vector<cuFloatComplex> h_waveform(ptr_wf, ptr_wf + waveform_len);
    std::vector<cuFloatComplex> h_ground_truth(ptr_gt, ptr_gt + total_elements);

    // ==========================================
    // 【安检口 3】：抽查首个元素是否已经是 NaN
    // ==========================================
    std::cout << "\n[安检 3] 抽查输入数据首个元素:" << std::endl;
    std::cout << "  Echo[0]: " << cuCrealf(h_echo[0]) << " + " << cuCimagf(h_echo[0]) << "i" << std::endl;
    std::cout << "  Waveform[0]: " << cuCrealf(h_waveform[0]) << " + " << cuCimagf(h_waveform[0]) << "i" << std::endl;
    std::cout << "  GT[0]: " << cuCrealf(h_ground_truth[0]) << " + " << cuCimagf(h_ground_truth[0]) << "i" << std::endl;

    if (is_complex_nan(h_echo[0]) || is_complex_nan(h_waveform[0])) {
        std::cerr << ">> [致命错误] 还没进 GPU，输入数据里就已经有 NaN 了！" << std::endl;
        return -1;
    }

    std::cout << "\n>> [安检通过] 数据一切正常，开始发射 GPU 算力！\n" << std::endl;

    // 显存搬运与计算
    cusignal::core::DeviceArray<cuFloatComplex> d_echo(total_elements);
    cusignal::core::DeviceArray<cuFloatComplex> d_waveform(waveform_len);
    cusignal::core::DeviceArray<cuFloatComplex> d_out(total_elements);

    d_echo.to_device(h_echo);
    d_waveform.to_device(h_waveform);

    cusignal::radartools::pulse_compression(
        d_echo, d_waveform, d_out, num_pulses, samples_per_pulse, waveform_len
    );

    std::vector<cuFloatComplex> h_out(total_elements);
    d_out.to_host(h_out);

    // 计算 RMSE
    double mse_sum = 0.0;
    for (int i = 0; i < total_elements; ++i) {
        float dx = cuCrealf(h_out[i]) - cuCrealf(h_ground_truth[i]);
        float dy = cuCimagf(h_out[i]) - cuCimagf(h_ground_truth[i]);
        mse_sum += (dx * dx + dy * dy);
    }
    double rmse = std::sqrt(mse_sum / total_elements);

    std::cout << "================ 测试结果 ================" << std::endl;
    std::cout << std::fixed << std::setprecision(8);
    std::cout << ">> 均方根误差 (RMSE): " << rmse << std::endl;
    std::cout << "==========================================" << std::endl;

    return 0;
}