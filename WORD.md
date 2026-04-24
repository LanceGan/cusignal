# 重要内容预览页

本作品围绕“GPU 芯片的信号处理加速库及算法开发”这一主题，完成了面向任务一、任务二以及附录额外算子的 C++/CUDA 信号处理算子库开发，并构建了与 GPU 算子严格对应的 CPU 验证版本。整体工作并非只完成两个演示程序，而是以两个任务为牵引，沉淀出一套接口统一、结构清晰、可独立验证的 `cuSignal` 风格 C++ 算子库。

本作品的核心亮点概括如下：

1. **CPU/GPU 双实现严格对应**  
   任务一、任务二涉及的核心算子均同时提供 CPU 与 GPU 版本，调用接口保持一致，满足“以 CPU 实现作为误差对比基准”的验证要求。

2. **统一的数据与复数抽象**  
   项目采用 `HostArray`、`DeviceArray` 与 `Complex64` 统一 CPU/GPU 的数组和复数接口，在公共头文件、实现层、测试层均保持同构设计。

3. **主链路与算子库分离**  
   任务一、任务二的应用程序只负责组织处理流程，具体计算逻辑全部由底层算子库完成，便于独立测试、独立计时和后续扩展。

4. **验证闭环完整**  
   项目同时提供主链路 GPU/CPU 对比报告、算子一致性检验程序和附录额外算子的独立验证入口，使评审可以从“任务结果”“算子精度”“异常行为”三个层面进行检查。

5. **GPU 原生实现导向明确**  
   关键 GPU 算子采用 CUDA Kernel 与 `cuFFT` 实现，遵守比赛中“禁止使用 `thrust`”的约束，避免出现“GPU 仅做外层封装、CPU 执行实际计算”的实现风险。

6. **结果正确且指标明确**  
   任务一最终稳定检测到单目标，距离索引为 `2666`，物理距离为 `7998 m`；任务二成功完成多域特征提取、峰值定位与 Kalman 参数估计，两条主链路均具备完整的 CPU/GPU 对照结果。

---

# 一、赛题任务分析

## 1.1 赛题背景理解

本赛题面向国产 GPU 在工程信号处理场景中的应用需求，目标是构建一套能够直接服务于复杂信号处理任务的 GPU 加速库。与通用 AI 计算不同，信号处理任务往往具有如下特点：

1. 算法链路长，包含滤波、谱分析、相关、小波、参数估计等多个阶段；
2. 中间结果具有明确物理含义，需要保证每一步都可验证；
3. 很多算子天然适合并行化，但若缺乏系统化算子库，实际开发成本仍然较高；
4. 最终评价不仅看程序是否“能跑”，更看算子是否可复用、接口是否清晰、结果是否可信。

因此，本赛题的核心不只是“完成两个应用”，而是围绕两个应用任务，建设一套具有工程可复用价值的 C++/CUDA 信号处理算子体系。

## 1.2 任务要求重述

本作品对赛题要求的理解归纳如下：

1. **必须完成两个核心任务**  
   - 任务一：雷达目标检测与多普勒分析算法  
   - 任务二：多域特征提取定位算法

2. **GPU 与 CPU 版本都必须给出**  
   CPU 版本不是临时脚本，而应当与 GPU 算子一一对应，用于结果对比和精度验证。

3. **接口风格应尽量贴近 `cuSignal`**  
   因此项目在命名、参数设计、默认值与返回结构上尽量向原库接口靠齐，并保证 CPU/GPU 两套实现的接口严格一致。

4. **验证工作必须体系化完成**  
   赛题要求不仅是任务结果正确，还要求能够说明误差、耗时与异常输入行为。因此项目同时建设：
   - 主链路 GPU/CPU 报告
   - 算子一致性检验
   - 附录额外算子独立验证

5. **异常输入必须有明确反馈**  
   本项目统一采用显式抛出 C++ 标准异常的方式处理输入错误、形状错误和参数错误。

6. **附录中的额外算子属于重要加分项**  
   因此本作品在完成任务一、任务二主链路所需算子后，继续补充实现了多项附录算子，并为其提供单独的测试入口。

## 1.3 本作品的实现策略

为了同时满足“开发完整度”“接口清晰度”“验证可说明性”三个目标，本项目采用以下策略：

1. 先按算子模块搭建 CPU/GPU 对称接口；
2. 再用这些算子拼装任务一和任务二主链路；
3. 对每一个关键步骤输出中间结果、误差指标与阶段耗时；
4. 对主链路之外的附录算子单独编写一致性检验程序；
5. 在技术文档中不仅说明“做了什么”，还说明“接口是什么、源码如何实现、输入输出含义是什么”。

---

# 二、算子库整体架构说明

## 2.1 整体架构

本项目采用“**核心数据层—CPU 算子层—GPU 算子层—应用层—测试层**”五层结构。

### （1）核心数据层

位于 `include/cusignal/core/`，负责定义全项目统一的数据类型：

- `Complex64`：公共复数接口类型
- `HostArray<T>`：CPU 侧数组封装
- `DeviceArray<T>`：GPU 侧数组封装

这一层的作用是让 CPU/GPU 两侧在接口形式上尽量同构，从而降低迁移和验证成本。

### （2）CPU 算子层

位于 `include/cusignal/cpu/` 与 `src/cpu/`，主要承担三项任务：

1. 作为纯 CPU 参考实现；
2. 构建 CPU 主链路；
3. 作为 GPU 精度对比基准。

### （3）GPU 算子层

位于 `include/cusignal/gpu/` 与 `src/gpu/`，承担真正的 CUDA 并行实现工作。  
关键实现方式包括：

- 自定义 CUDA Kernel
- `cuFFT`
- 设备端批处理与并行内存布局

### （4）应用层

位于 `apps/`，包括四个主程序：

- `apps/task1_radar_gpu.cpp`
- `apps/task1_radar_cpu.cpp`
- `apps/task2_feature_gpu.cpp`
- `apps/task2_feature_cpu.cpp`

应用层不重复实现算子逻辑，而是只做“数据准备—算子调用—结果导出—指标打印”。

### （5）测试与报告层

位于 `tests/`，包括：

- `tests/task1_operator_consistency.cpp`
- `tests/task2_operator_consistency.cpp`
- `tests/appendix_operator_consistency.cpp`
- `tests/task1_compare_report.py`
- `tests/task2_compare_report.py`
- `tests/appendix_compare_report.py`

## 2.2 软件栈

本项目采用的软件栈如下：

- **语言**：C++ / CUDA C++
- **GPU 基础库**：CUDA Runtime、`cuFFT`
- **CPU 基础库**：C++ 标准库
- **数据读写**：`cnpy`
- **构建系统**：CMake
- **报告自动化脚本**：Python（仅做报告汇总，不参与 CPU/GPU 实际计算）

## 2.3 统一复数与数组设计

### `Complex64`

项目统一使用 `Complex64` 作为公共复数接口类型，其设计动机如下：

1. 避免 CPU 使用 `std::complex<float>`、GPU 使用 `cuFloatComplex` 后导致公共接口割裂；
2. 使公共头文件中的 CPU/GPU 算子签名能够严格一致；
3. 便于在主机端与设备端共享同一套复数运算逻辑；
4. 有利于测试与导出流程直接复用。

### `HostArray` / `DeviceArray`

两类数组抽象的价值在于：

1. 保留 shape 信息，便于做 1D/2D/N 维处理；
2. 统一输入输出风格；
3. 便于一致性检验程序自动构造镜像输入；
4. 主链路代码可以更专注于算子拼装而不是底层数据组织。

## 2.4 项目文件组织

从文档和评审友好性出发，项目按功能分类组织，而不是按单个任务临时堆叠源码。典型文件如下：

- 雷达工具：`include/cusignal/gpu/radartools.h`、`include/cusignal/cpu/radartools_cpu.h`
- 滤波器：`include/cusignal/gpu/filtering.h`、`include/cusignal/cpu/filtering_cpu.h`
- 谱分析：`include/cusignal/gpu/spectral.h`、`include/cusignal/cpu/spectral_cpu.h`
- 波形：`include/cusignal/gpu/waveforms.h`、`include/cusignal/cpu/waveforms_cpu.h`

这种组织方式使文档章节能够与源码结构直接对应，评委在阅读时可以很快定位到每个算子。

---

# 三、任务一：雷达目标检测与多普勒分析算法

任务一构建的是一个典型雷达处理闭环：

**回波输入 → 脉冲压缩 → 多普勒处理 → CA-CFAR 检测 → 模糊函数评估**

本项目分别实现了 GPU 与 CPU 版本，两条主链路均通过底层同名算子拼装完成。

## 发射波形及回波信号模拟

任务一采用预生成 `.npy` 数据作为输入，主链路负责读取并处理这些数据。这样可以把实现重点放在雷达工具类算子本身，而不是前置数据构造过程。

输入数据包括：

- 回波矩阵：`datas/task1/data_echo_matrix.npy`
- 参考波形：`datas/task1/data_waveform.npy`
- 脉冲压缩真值：`datas/task1/data_compressed_matrix.npy`
- 多普勒矩阵真值：`datas/task1/data_doppler_matrix.npy`
- CFAR 阈值真值：`datas/task1/data_cfar_threshold.npy`

## pulse_compression

### 3.1 功能说明

`pulse_compression` 用于对二维雷达回波矩阵执行匹配滤波，把宽脉冲能量压缩到更窄的距离单元中，从而提升距离分辨率。

### 3.2 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize = false,
    const std::string& window = "",
    int nfft = 0);
```

### 3.3 重载接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);
```

### 3.4 输入参数与输出结果

- `x`：二维复数回波矩阵，形状为 `[num_pulses, samples_per_pulse]`
- `template_`：一维复数参考发射波形
- `normalize`：是否做能量归一化
- `window`：窗函数名称
- `nfft`：FFT 长度，取 `0` 时使用默认长度

输出为二维复数矩阵，表示脉冲压缩后的距离向结果。

### 3.5 代表性源码（CPU 参考实现）

文件：`src/cpu/radartools/pulse_compression.cpp`

```cpp
cusignal::core::HostArray<Complex> pulse_compression(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<Complex>& template_,
    bool normalize,
    const cusignal::core::HostArray<float>* window,
    int nfft) {
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    if (template_.shape().size() != 1) {
        throw std::invalid_argument("Input 'template_' must be a 1D array.");
    }

    const int num_pulses = static_cast<int>(x.shape()[0]);
    const int samples_per_pulse = static_cast<int>(x.shape()[1]);
    const int template_len = static_cast<int>(template_.size());
    const int actual_nfft = (nfft > 0) ? nfft : samples_per_pulse;

    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(num_pulses), static_cast<size_t>(actual_nfft)});

    for (int pulse = 0; pulse < num_pulses; ++pulse) {
        for (int sample = 0; sample < actual_nfft; ++sample) {
            Complex acc(0.0f, 0.0f);
            for (int tap = 0; tap < template_len; ++tap) {
                Complex waveform_value = template_[tap];
                if (window != nullptr) waveform_value *= (*window)[tap];
                const int padded_index = (sample + tap) % actual_nfft;
                if (padded_index < samples_per_pulse) {
                    acc += x[pulse * samples_per_pulse + padded_index]
                         * cusignal::core::conj(waveform_value);
                }
            }
            out[pulse * actual_nfft + sample] = acc;
        }
    }
    return out;
}
```

### 3.6 在任务一中的作用

该算子是任务一的第一步核心算子，输出结果直接作为 `pulse_doppler` 的输入。

### 3.6 与 cuSignal 对齐情况

- 已对齐部分：常用接口 `x + template_ + normalize + window + nfft` 已在 CPU/GPU 两侧统一实现，支持字符串窗函数和显式窗数组两种调用方式。
- 当前完成度判断：对于任务一主链和一致性测试所需能力，已经可以认为对齐完成。
- 尚未完全展开的部分：当前实现重点面向“二维回波矩阵 + 一维参考波形”的雷达场景，尚未继续扩展到更宽的数据类型集合与更高维通用批处理输入。

## pulse_doppler

### 3.7 功能说明

`pulse_doppler` 对脉冲压缩结果沿慢时间维执行加窗和 FFT，得到距离—多普勒矩阵，用于提取目标的多普勒频移信息。

### 3.8 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const std::string& window = "",
    int nfft = 0);
```

### 3.9 重载接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);
```

### 3.10 输入参数与输出结果

- `x`：二维复数矩阵，一般为脉冲压缩输出
- `window`：慢时间维窗函数
- `nfft`：多普勒 FFT 长度

输出为二维复数距离—多普勒矩阵。

### 3.11 代表性源码（CPU 参考实现）

文件：`src/cpu/radartools/pulse_doppler.cpp`

```cpp
cusignal::core::HostArray<Complex> pulse_doppler(
    const cusignal::core::HostArray<Complex>& x,
    const cusignal::core::HostArray<float>* window,
    int nfft) {
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }
    const int num_pulses = static_cast<int>(x.shape()[0]);
    const int samples_per_pulse = static_cast<int>(x.shape()[1]);
    const int actual_nfft = (nfft > 0) ? nfft : num_pulses;

    cusignal::core::HostArray<Complex> out(
        std::vector<size_t>{static_cast<size_t>(actual_nfft), static_cast<size_t>(samples_per_pulse)});

    for (int sample = 0; sample < samples_per_pulse; ++sample) {
        for (int freq_bin = 0; freq_bin < actual_nfft; ++freq_bin) {
            Complex acc(0.0f, 0.0f);
            for (int pulse = 0; pulse < num_pulses; ++pulse) {
                const float weight = (window != nullptr) ? (*window)[pulse] : 1.0f;
                const float angle = -2.0f * kPi * freq_bin * pulse / actual_nfft;
                const Complex twiddle(std::cos(angle), std::sin(angle));
                acc += x[pulse * samples_per_pulse + sample] * weight * twiddle;
            }
            out[freq_bin * samples_per_pulse + sample] = acc;
        }
    }
    return out;
}
```

### 3.12 在任务一中的作用

该算子输出的距离—多普勒矩阵经过功率提取后，用于确定最强目标所在多普勒通道。

### 3.12 与 cuSignal 对齐情况

- 已对齐部分：`window` 与 `nfft` 的常用接口、CPU/GPU 同名调用形式以及任务一所需的二维输入语义均已对齐。
- 当前完成度判断：任务一所需接口已对齐完成。
- 尚未完全展开的部分：尚未进一步扩展为更一般的任意轴慢时间处理接口，当前实现以比赛任务所需的典型二维雷达矩阵为主。

## ca_cfar

### 3.13 功能说明

`ca_cfar` 用于动态估计检测门限并输出检测掩码，是任务一中完成目标自动检测的核心步骤。

### 3.14 常用接口

```cpp
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa = 1e-3f);
```

### 3.15 重载接口

```cpp
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa = 1e-3f);
```

### 3.16 输入参数与输出结果

- `x`：输入功率序列或功率矩阵
- `num_guard_cells`：保护单元数
- `num_train_cells`：训练单元数
- `pfa`：目标虚警率

输出：

- `threshold`：门限数组
- `mask`：检测掩码

### 3.17 代表性源码（CPU 参考实现）

文件：`src/cpu/radartools/ca_cfar.cpp`

```cpp
float cfar_alpha(float pfa, int n) {
    return n * (std::pow(pfa, -1.0f / n) - 1.0f);
}

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa) {
    const int size = static_cast<int>(x.size());
    const int margin = num_guard_cells + num_train_cells;
    const int train_count = 2 * num_train_cells;
    const float alpha = cfar_alpha(pfa, train_count);

    cusignal::core::HostArray<float> threshold(std::vector<size_t>{static_cast<size_t>(size)});
    cusignal::core::HostArray<uint8_t> mask(std::vector<size_t>{static_cast<size_t>(size)});

    for (int index = 0; index < size; ++index) {
        if (index < margin || index >= size - margin) {
            threshold[index] = 1e30f;
            mask[index] = 0;
            continue;
        }
        float sum = 0.0f;
        for (int offset = 1; offset <= num_train_cells; ++offset) {
            sum += x[index - num_guard_cells - offset];
            sum += x[index + num_guard_cells + offset];
        }
        threshold[index] = (sum / train_count) * alpha;
        mask[index] = x[index] > threshold[index] ? 1 : 0;
    }
    return std::make_tuple(std::move(threshold), std::move(mask));
}
```

### 3.18 在任务一中的作用

在本项目中，`ca_cfar` 作用于“最强多普勒通道”的距离向功率序列，随后再结合 NMS 完成目标凝聚。

### 3.18 与 cuSignal 对齐情况

- 已对齐部分：一维 CA-CFAR 常用接口、二维 guard/reference 重载接口、`pfa` 门限缩放逻辑以及 CPU/GPU 一致性输出均已实现。
- 当前完成度判断：任务一使用的 CA-CFAR 接口已对齐完成。
- 尚未完全展开的部分：当前只实现了题目实际需要的 CA-CFAR 族接口，未继续扩展到 OS-CFAR、GO-CFAR 等其他恒虚警变体。

## cfar_alpha

### 3.19 功能说明

`cfar_alpha` 根据虚警率和训练单元数计算 CA-CFAR 门限缩放系数，是 `ca_cfar` 的关键数学基础。

### 3.20 常用接口

```cpp
float cfar_alpha(float pfa, int n);
```

### 3.21 输入参数与输出结果

- `pfa`：虚警概率
- `n`：训练单元数量

输出为一个浮点标量 `alpha`。

### 3.22 代表性源码

文件：`src/cpu/radartools/ca_cfar.cpp`

```cpp
float cfar_alpha(float pfa, int n) {
    return n * (std::pow(pfa, -1.0f / n) - 1.0f);
}
```

### 3.22 与 cuSignal 对齐情况

- 已对齐部分：`cfar_alpha(pfa, n)` 的数学接口和返回语义已经直接对齐主链所需形式。
- 当前完成度判断：该辅助算子已对齐完成。
- 尚未完全展开的部分：无主链阻塞缺口，其功能本身较为单纯。

## ambgfun

### 3.23 功能说明

`ambgfun` 用于评估雷达发射波形的模糊函数，分析波形在距离延迟与多普勒频移两个维度上的分辨能力和耦合关系。

### 3.24 常用接口

```cpp
cusignal::core::DeviceArray<float> ambgfun(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    float fs,
    float prf,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);
```

### 3.25 输入参数与输出结果

- `x`：输入参考波形
- `fs`：采样率
- `prf`：脉冲重复频率
- `y`：可选第二路波形
- `cut`：输出模式，可取 `"2d"`、`"delay"`、`"doppler"`
- `cutValue`：切片位置

输出为一维或二维浮点数组，具体取决于 `cut` 模式。

### 3.26 代表性源码（CPU 参考实现，2D 模式）

文件：`src/cpu/radartools/ambgfun.cpp`

```cpp
if (cut_lower == "2d") {
    cusignal::core::HostArray<float> out(
        std::vector<size_t>{static_cast<size_t>(num_delays), static_cast<size_t>(nfreq)});
    for (int tau_idx = 0; tau_idx < num_delays; ++tau_idx) {
        const int tau = tau_idx - (ylen - 1);
        std::vector<Complex> row(static_cast<size_t>(xlen), Complex(0.0f, 0.0f));
        for (int sample = 0; sample < xlen; ++sample) {
            const int shifted = sample - tau;
            if (shifted >= 0 && shifted < ylen) {
                row[static_cast<size_t>(sample)] =
                    xnorm[static_cast<size_t>(sample)] *
                    cusignal::core::conj(ynorm[static_cast<size_t>(shifted)]);
            }
        }
        const auto row_ifft = dft(row, nfreq, true);
        const auto shifted = fftshift_abs(row_ifft, static_cast<float>(nfreq));
        for (int freq = 0; freq < nfreq; ++freq) {
            out[tau_idx * nfreq + freq] = shifted[static_cast<size_t>(freq)];
        }
    }
    return out;
}
```

### 3.27 在任务一中的作用

任务一最终使用 `ambgfun` 对参考发射波形进行评估，并把结果导出为 `.npy` 文件，便于绘图与分析。

### 3.27 与 cuSignal 对齐情况

- 已对齐部分：`x/fs/prf/y/cut/cutValue` 的常用接口、`2d / delay / doppler` 三种输出模式以及 CPU/GPU 一致性语义均已实现。
- 当前完成度判断：任务一实际使用的 `ambgfun` 能力已对齐完成。
- 尚未完全展开的部分：尚未继续封装更丰富的辅助坐标输出、显示层接口和更细粒度的归一化控制，但这不影响比赛主链。

## 算法结果分析

### 3.28 结果正确性

任务一 GPU 与 CPU 主链路均成功运行，且最终检测结果完全一致：

- 目标通道索引：`21`
- 检测目标数量：`1`
- 目标距离索引：`2666`
- 物理距离：`7998 m`

### 3.29 误差分析

以 CPU 实现为基准，任务一 GPU 结果的关键误差如下：

- 脉冲压缩 RMSE：`1.6598e-06`
- 多普勒处理 RMSE：`1.00079e-05`
- CA-CFAR RMSE：`9.53908e-07`
- 模糊函数矩阵 RMSE：`6.10e-07`

这些结果说明 GPU 实现与 CPU 实现在数值上保持了较高一致性。

### 3.30 性能分析

任务一中 GPU 加速最明显的算子主要是 FFT 或批处理结构占主导的模块：

- `pulse_compression`：GPU `291 ms`，CPU `7005 ms`
- `ambgfun`：GPU `3 ms`，CPU `21006 ms`

### 3.31 建议插入截图

建议在 Word 正文中插入以下图表：

1. 任务一 GPU 结果图：`figs/task1_gpu_results.png`
2. 任务一 CPU 结果图：`figs/task1_cpu_results.png`
3. 任务一对比报告表格截图：来源 `tests/task1_comparison_report.md`

---

# 四、任务二：多域特征提取定位算法

任务二构建的是一个典型的多域联合信号处理链路：

**三波形组合回波 → FIR 滤波去噪 → B 样条平滑 → 多域特征提取 → 峰值定位 → Kalman 参数估计**

任务二比任务一覆盖的算子类别更多，更能体现算子库的系统性。

## waveforms

任务二在波形生成阶段实际使用了三种波形：

- `chirp`
- `gausspulse`
- `square`

### 4.1 常用接口

```cpp
cusignal::core::DeviceArray<float> chirp(
    const cusignal::core::DeviceArray<float>& t,
    float f0, float t1, float f1,
    const std::string& method = "linear",
    float phi = 0.0f,
    bool vertex_zero = true);

cusignal::core::DeviceArray<float> gausspulse(
    const cusignal::core::DeviceArray<float>& t,
    float fc,
    float bw = 0.5f,
    float bwr = -6.0f);

cusignal::core::DeviceArray<float> square(
    const cusignal::core::DeviceArray<float>& t,
    float duty = 0.5f);
```

### 4.2 代表性源码（CPU 参考实现）

文件：`src/cpu/waveforms/waveforms.cpp`

```cpp
cusignal::core::HostArray<float> chirp(
    const cusignal::core::HostArray<float>& t,
    float f0, float t1, float f1,
    const std::string& method,
    float phi, bool vertex_zero) {
    std::vector<float> out(t.size(), 0.0f);
    const float phi_rad = phi * kPi / 180.0f;
    for (size_t i = 0; i < t.size(); ++i) {
        const float time = t[i];
        const float phase =
            2.0f * kPi * chirp_phase_cycles(time, f0, t1, f1, method, vertex_zero);
        out[i] = std::cos(phase + phi_rad);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> gausspulse(
    const cusignal::core::HostArray<float>& t,
    float fc, float bw, float bwr) {
    std::vector<float> out(t.size(), 0.0f);
    const float ref = std::pow(10.0f, bwr / 20.0f);
    const float a = -std::pow(kPi * fc * bw, 2.0f) / (4.0f * std::log(ref));
    for (size_t i = 0; i < t.size(); ++i) {
        out[i] = std::exp(-a * t[i] * t[i]) * std::cos(2.0f * kPi * fc * t[i]);
    }
    return to_host_array_1d(out);
}
```

### 4.3 输入输出说明

- 输入：时间轴 `t` 及对应波形参数
- 输出：一维浮点信号

### 4.4 在任务二中的作用

这三种波形叠加形成目标信号，再叠加干扰与噪声构成接收回波。

### 4.4 与 cuSignal 对齐情况

- 已对齐部分：`chirp`、`gausspulse`、`square` 的常用生成接口在 CPU/GPU 两侧保持一致，足以支持任务二信号模拟。
- 当前完成度判断：任务二主链所需波形接口已对齐完成。
- 尚未完全展开的部分：`gausspulse` 的附加返回形式（如包络或正交分量）未继续扩展，当前实现聚焦比赛所需的实值主输出。

## filter_design

任务二在滤波器设计阶段使用 `firwin` 生成 FIR 系数。

### 4.5 常用接口

```cpp
cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    float cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);
```

### 4.6 重载接口

```cpp
cusignal::core::DeviceArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);
```

### 4.7 代表性源码（CPU 参考实现）

文件：`src/cpu/filter_design/fir_filter_design.cpp`

```cpp
cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    bool pass_zero,
    bool scale,
    float nyq,
    float fs) {
    const float nyquist = resolve_nyquist(nyq, fs);
    std::vector<float> bands;
    if (pass_zero) bands.push_back(0.0f);
    for (float c : cutoff) {
        const float cutoff_norm = c / nyquist;
        bands.push_back(cutoff_norm);
    }
    if (bands.size() % 2 != 0) bands.push_back(1.0f);

    std::vector<float> taps(static_cast<size_t>(numtaps), 0.0f);
    const float alpha = (numtaps - 1) / 2.0f;
    for (int i = 0; i < numtaps; ++i) {
        const float m = i - alpha;
        float value = 0.0f;
        const int num_passbands = static_cast<int>(bands.size() / 2);
        for (int band = 0; band < num_passbands; ++band) {
            const float left = bands[2 * band];
            const float right = bands[2 * band + 1];
            value += (std::fabs(m) < 1e-8f)
                   ? (right - left)
                   : (std::sin(kPi * right * m) - std::sin(kPi * left * m)) / (kPi * m);
        }
        taps[i] = value * window_value(window, i, numtaps, true);
    }
    return to_host_array_1d(taps);
}
```

### 4.8 输入输出说明

- 输入：滤波器抽头数、截止频率、窗函数、采样率等
- 输出：一维 FIR 系数数组

### 4.8 与 cuSignal 对齐情况

- 已对齐部分：`firwin` 的常用单截止频率/多截止频率形式、`window`、`pass_zero`、`scale`、`nyq/fs` 接口均已提供。
- 当前完成度判断：任务二主链所需 `firwin` 能力已对齐完成。
- 尚未完全展开的部分：极少数罕见带边组合与更宽数据类型支持仍可继续扩展；`firwin2` 已单独放入附录模块实现。

## windows

任务二在窗口函数阶段使用 `hamming`。

### 4.9 常用接口

```cpp
cusignal::core::DeviceArray<float> hamming(int M, bool sym = true);
```

### 4.10 重载接口保留

```cpp
cusignal::core::DeviceArray<float> general_cosine(
    int M,
    const std::vector<float>& a,
    bool sym = true);
```

### 4.11 代表性源码

文件：`src/cpu/windows/windows.cpp`

```cpp
cusignal::core::HostArray<float> hamming(int M, bool sym) {
    return general_cosine(M, {0.54f, -0.46f}, sym);
}
```

### 4.12 输入输出说明

- 输入：窗长 `M`，是否对称 `sym`
- 输出：一维窗函数数组

### 4.12 与 cuSignal 对齐情况

- 已对齐部分：`hamming` 及同模块通用窗函数调用方式已统一，任务二主链使用完全对齐。
- 当前完成度判断：任务二所需窗口接口已对齐完成。
- 尚未完全展开的部分：GPU 侧 `general_cosine` 对系数个数保留工程上限，这一限制不影响任务二当前使用的 `hamming`。

## filtering

任务二在该模块中主要使用：

- `firfilter`
- `hilbert`

### 4.13 常用接口

```cpp
cusignal::core::DeviceArray<float> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);

cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert(
    const cusignal::core::DeviceArray<float>& x,
    int N = -1,
    int axis = -1);
```

### 4.14 重载接口保留

```cpp
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis = -1);
```

### 4.15 代表性源码（CPU 参考实现）

文件：`src/cpu/filtering/filtering.cpp`

```cpp
cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "firfilter");
    if (shape.size() > 1) {
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        std::vector<float> values(x.size(), 0.0f);
        for (size_t batch_index = 0; batch_index < batch; ++batch_index) {
            auto signal = extract_signal(x, resolved_axis, batch_index);
            auto filtered = firfilter(b, signal, -1);
            std::vector<float> local;
            filtered.to_host(local);
            assign_signal(values, shape, resolved_axis, batch_index, local);
        }
        return to_host_array_nd(values, shape);
    }
    return to_host_array_1d(estimate_firfilter_with_state(b, x, nullptr, nullptr));
}
```

```cpp
cusignal::core::HostArray<Complex> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_signal_axis(shape, axis, "hilbert");
    if (shape.size() > 1) {
        const size_t batch = product(shape_without_axis(shape, resolved_axis));
        std::vector<Complex> values(batch * shape[resolved_axis], Complex(0.0f, 0.0f));
        ...
    }
    ...
}
```

### 4.16 输入输出说明

- `firfilter` 输入：滤波器系数 `b` 与输入信号 `x`
- `firfilter` 输出：滤波后信号
- `hilbert` 输入：实数信号
- `hilbert` 输出：复数解析信号

### 4.16 与 cuSignal 对齐情况

- 已对齐部分：`firfilter`、带 `zi` 的重载、`hilbert` 的常用接口，以及 1D/2D/ND 的 `axis` 语义均已统一。
- 当前完成度判断：任务二主链所需 filtering 接口已对齐完成。
- 尚未完全展开的部分：更大范围的 filtering 家族接口放在附录中继续扩展；个别扩展路径仍以“语义严格一致”优先于“绝对最优性能”。

## bsplines

任务二在该模块中使用 `gauss_spline` 构造平滑核。

### 4.17 常用接口

```cpp
cusignal::core::DeviceArray<float> gauss_spline(
    const cusignal::core::DeviceArray<float>& x,
    int n);
```

### 4.18 重载/同模块接口保留

```cpp
cusignal::core::DeviceArray<float> cubic(const cusignal::core::DeviceArray<float>& x);
cusignal::core::DeviceArray<float> quadratic(const cusignal::core::DeviceArray<float>& x);
```

### 4.19 代表性源码

文件：`src/cpu/bsplines/bsplines.cpp`

```cpp
cusignal::core::HostArray<float> gauss_spline(
    const cusignal::core::HostArray<float>& x,
    int n) {
    if (n < 0) {
        throw std::invalid_argument("gauss_spline requires n >= 0");
    }
    std::vector<float> out(x.size(), 0.0f);
    const float sigma = std::sqrt((n + 1.0f) / 12.0f);
    const float coeff = 1.0f / (sigma * std::sqrt(2.0f * kPi));
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = x[i] / sigma;
        out[i] = coeff * std::exp(-0.5f * v * v);
    }
    return to_host_array_1d(out);
}
```

### 4.19 与 cuSignal 对齐情况

- 已对齐部分：`gauss_spline(x, n)` 的接口和输出语义已经完成，`cubic`、`quadratic` 也已补齐。
- 当前完成度判断：任务二主链所需 B 样条平滑接口已对齐完成。
- 尚未完全展开的部分：当前聚焦于比赛涉及的样条核构造与基础样条函数，未继续扩展更复杂样条拟合工具链。

## demod

任务二使用 `fm_demod` 提取调制域特征。

### 4.20 常用接口

```cpp
cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    int axis = -1);
```

### 4.21 代表性源码

文件：`src/cpu/demod/demod.cpp`

```cpp
cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<Complex>& x,
    int axis) {
    const auto& shape = x.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    ...
}
```

其核心思想是对解析信号相邻采样点进行相位差分，从而得到瞬时频率变化特征。

### 4.21 与 cuSignal 对齐情况

- 已对齐部分：`fm_demod` 的常用接口、`axis` 语义以及 CPU/GPU 一致性行为已完成。
- 当前完成度判断：任务二主链所需 demod 接口已对齐完成。
- 尚未完全展开的部分：当前 demod 模块重点是 `fm_demod`，未继续扩展更多调制解调家族接口。

## correlate

任务二在时域特征提取中使用 `correlate`。

### 4.22 常用接口

```cpp
cusignal::core::DeviceArray<float> correlate(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode = "full",
    const std::string& method = "auto");
```

### 4.23 重载接口保留

```cpp
cusignal::core::DeviceArray<float> correlate2d(...);
cusignal::core::DeviceArray<int> correlation_lags(...);
```

### 4.24 代表性源码

文件：`src/cpu/correlate/correlate.cpp`

```cpp
cusignal::core::HostArray<float> correlate(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode,
    const std::string& method) {
    if (method != "auto" && method != "direct" && method != "fft") {
        throw std::invalid_argument("correlate: only method='auto', 'direct', or 'fft' is supported");
    }
    ...
}
```

任务二中采用 `mode="same"`，使输出长度与输入保持一致，便于后续峰值定位。

### 4.24 与 cuSignal 对齐情况

- 已对齐部分：`correlate` 的 `mode` / `method` 常用接口、`correlate2d`、`correlation_lags` 以及 N 维输入语义均已补齐。
- 当前完成度判断：任务二主链与一致性测试所需的相关接口已对齐完成。
- 尚未完全展开的部分：GPU 侧 N 维 `method="fft"` 目前接受相同接口，但内部优先走严格一致的直接相关语义，而不是单独实现真正的 N 维 FFT 加速路径。

## spectral

任务二在频域与时频特征提取中使用 `spectrogram`。

### 4.25 常用接口

```cpp
std::tuple<
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<float>,
    SpectrogramData>
spectrogram(
    const cusignal::core::DeviceArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "tukey",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& mode = "psd");
```

### 4.26 重载/同模块接口保留

```cpp
stft(...)
csd(...)
istft(...)
lombscargle(...)
vectorstrength(...)
```

### 4.27 代表性源码（CPU 参考实现）

文件：`src/cpu/spectral/spectral.cpp`

```cpp
spectrogram(
    const cusignal::core::HostArray<float>& x,
    float fs,
    const std::string& window,
    int nperseg,
    int noverlap,
    int nfft,
    const std::string& detrend,
    bool return_onesided,
    const std::string& scaling,
    int axis,
    const std::string& mode) {
    if (!(fs > 0.0f)) {
        throw std::invalid_argument("spectrogram requires fs > 0");
    }
    ...
    for (int seg = 0; seg < num_segments; ++seg) {
        ...
        const auto fft = dft_complex(segment, resolved_nfft, false);
        for (int f = 0; f < num_freqs; ++f) {
            float power = cusignal::core::norm(fft[f]) * scale;
            ...
            sxx[f * num_segments + seg] = power;
        }
    }
    ...
}
```

### 4.28 输入输出说明

输出包括：

- 频率轴 `freqs`
- 时间轴 `times`
- 时频矩阵 `Sxx`

### 4.28 与 cuSignal 对齐情况

- 已对齐部分：`spectrogram` 的常用参数、`stft/csd/istft/lombscargle/vectorstrength` 接口，以及 2D/ND `axis` 行为均已补齐。
- 当前完成度判断：任务二主链所需频谱分析接口已对齐完成。
- 尚未完全展开的部分：为保证 CPU/GPU 数值严格一致，GPU 侧 `spectrogram(phase)` 与部分 `csd` 扩展路径当前优先采用参考语义收紧，后续仍可继续优化其纯 GPU 性能实现。

## wavelets

任务二在时频联合特征提取中使用 `morlet` 与 `cwt`。

### 4.29 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> morlet(
    int M, float w = 5.0f, float s = 1.0f, bool complete = true);

template<typename T>
cusignal::core::DeviceArray<T> cwt(
    const cusignal::core::DeviceArray<float>& data,
    std::function<cusignal::core::DeviceArray<T>(int, float)> wavelet,
    const cusignal::core::DeviceArray<float>& widths);
```

### 4.30 重载/同模块接口保留

```cpp
cusignal::core::DeviceArray<float> qmoflet(...);
cusignal::core::DeviceArray<float> cwtlet(int M);
```

### 4.31 代表性源码（CPU 参考实现）

文件：`src/cpu/wavelets/wavelets.cpp`

```cpp
cusignal::core::HostArray<Complex> morlet(
    int M, float w, float s, bool complete) {
    std::vector<Complex> out(static_cast<size_t>(M), Complex(0.0f, 0.0f));
    const float start = -s * 2.0f * kPi;
    const float end = s * 2.0f * kPi;
    const float delta = (M > 1) ? (end - start) / static_cast<float>(M - 1) : 0.0f;
    for (int i = 0; i < M; ++i) {
        const float x = start + delta * i;
        Complex temp(std::cos(w * x), std::sin(w * x));
        if (complete) temp -= Complex(std::exp(-0.5f * w * w), 0.0f);
        out[i] = temp * std::exp(-0.5f * x * x) * std::pow(kPi, -0.25f);
    }
    return to_host_array_1d(out);
}
```

```cpp
template <typename T>
cusignal::core::HostArray<T> cwt(
    const cusignal::core::HostArray<float>& data,
    std::function<cusignal::core::HostArray<T>(int, float)> wavelet,
    const cusignal::core::HostArray<float>& widths) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{widths.size(), data.size()});
    ...
}
```

### 4.31 与 cuSignal 对齐情况

- 已对齐部分：`morlet` 与 `cwt` 的任务二常用接口已经实现，能够稳定输出连续小波特征矩阵。
- 当前完成度判断：任务二主链所需 wavelets 接口已对齐完成。
- 尚未完全展开的部分：更丰富的小波族算子放在附录中继续补充，当前以 `morlet/cwt/qmoflet/cwtlet` 为主。

## peak_finding

任务二使用 `argrelextrema` 完成关键峰值定位。

### 4.32 常用接口

```cpp
cusignal::core::DeviceArray<int> argrelextrema(
    const cusignal::core::DeviceArray<float>& data,
    const std::string& comparator,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");
```

### 4.33 重载接口保留

```cpp
cusignal::core::DeviceArray<int> argrelmin(...);
cusignal::core::DeviceArray<int> argrelmax(...);
```

### 4.34 代表性源码

文件：`src/cpu/peak_finding/peak_finding.cpp`

```cpp
cusignal::core::HostArray<int> argrelextrema(
    const cusignal::core::HostArray<float>& data,
    const std::string& comparator,
    int axis,
    int order,
    const std::string& mode) {
    const auto& shape = data.shape();
    const int resolved_axis = normalize_axis(shape, axis);
    if (order < 1) {
        throw std::invalid_argument("argrelextrema order must be >= 1");
    }
    ...
}
```

任务二中，使用 `comparator="greater"`、`order=50` 的设置来提取显著局部极大值。

### 4.34 与 cuSignal 对齐情况

- 已对齐部分：`argrelextrema`、`argrelmin`、`argrelmax` 的常用接口、`axis/order/mode` 参数以及 ND 语义均已实现。
- 当前完成度判断：任务二主链所需峰值查找接口已对齐完成。
- 尚未完全展开的部分：当前模块聚焦 `argrel*` 家族，未继续扩展更完整的峰宽、峰显著度等更高层峰值分析工具。

## kalmanfilter

任务二最后一步使用 `KalmanFilter` 做参数估计。

### 4.35 常用接口

```cpp
class KalmanFilter {
public:
    KalmanFilter(int dim_x, int dim_z, int dim_u = 0, int points = 1);
    void predict(
        const cusignal::core::DeviceArray<float>* u = nullptr,
        const cusignal::core::DeviceArray<float>* B = nullptr,
        const cusignal::core::DeviceArray<float>* F_override = nullptr,
        const cusignal::core::DeviceArray<float>* Q_override = nullptr);
    void update(
        const cusignal::core::DeviceArray<float>& z_in,
        const cusignal::core::DeviceArray<float>* R_override = nullptr,
        const cusignal::core::DeviceArray<float>* H_override = nullptr);
};
```

### 4.36 代表性源码（CPU 参考实现）

文件：`src/cpu/estimation/kalmanfilter.cpp`

```cpp
KalmanFilter::KalmanFilter(int dim_x_in, int dim_z_in, int dim_u_in, int points_in)
    : dim_x(dim_x_in), dim_z(dim_z_in), dim_u(dim_u_in), points(points_in), ... {
    if (dim_x < 1 || dim_z < 1 || dim_u < 0 || points < 1) {
        throw std::invalid_argument("Invalid dimensions for KalmanFilter");
    }
    for (int p = 0; p < points; ++p) {
        _alpha_sq[p] = 1.0f;
        for (int i = 0; i < dim_x; ++i) {
            P[p * dim_x * dim_x + i * dim_x + i] = 1.0f;
            Q[p * dim_x * dim_x + i * dim_x + i] = 1.0f;
            F[p * dim_x * dim_x + i * dim_x + i] = 1.0f;
        }
    }
}
```

```cpp
void KalmanFilter::predict(...) {
    ...
    for (int i = 0; i < dim_x; ++i) {
        for (int j = 0; j < dim_x; ++j) {
            new_x[i] += Fm[proc_off + i * dim_x + j] * x[x_off + j];
        }
    }
    ...
}

void KalmanFilter::update(...) {
    ...
    yv[i] = z_in[z_off + i] - hx;
    ...
}
```

### 4.37 在任务二中的作用

本项目使用单状态、单观测形式的 Kalman 估计，对显著峰附近的解调测量值进行递推平滑，输出最终的稳定参数估计值。

### 4.37 与 cuSignal 对齐情况

- 已对齐部分：CPU/GPU 两侧的 `KalmanFilter` 构造、`predict`、`update` 接口完全一致，支持控制输入、矩阵覆盖、紧凑单目标 shape 和异常输入保护。
- 当前完成度判断：从比赛任务角度，该参数估计模块已经可用且稳定。
- 需要单独说明：`KalmanFilter` 并不是原始 `cuSignal` 的核心公开算子，而是本项目为任务二参数估计环节补充的扩展模块，因此这里追求的是“项目内 CPU/GPU 接口严格一致”和“Python 风格调用语义一致”，而不是逐项对应原库官方模块。

## 算法结果分析

### 4.38 主链路结果

任务二 GPU 与 CPU 主链路均成功运行，且关键结果一致：

- 显著峰值个数：`3`
- 首个显著特征点索引：`846`
- 首个显著特征点时间：`0.846 s`
- 频谱图尺寸：`65 × 30`
- 小波矩阵尺寸：`30 × 2000`

### 4.39 误差指标

以 CPU 为基准，任务二关键指标对比如下：

- `Kalman` 跟踪均值：GPU `16.4836 Hz`，CPU `16.4843 Hz`
- `Spectrogram` 最大能量差：`1.0e-06`
- `CWT` 最大响应幅值差：`3.6e-05`
- 频谱矩阵导出 RMSE：近似为 `0`
- 小波幅值矩阵导出 RMSE：`1.1e-05`

### 4.40 性能指标

任务二总耗时如下：

- GPU：`23.82 ms`
- CPU：`677.99 ms`

其中最具代表性的加速阶段是“多域特征提取”：

- GPU：`4.786 ms`
- CPU：`672.766 ms`

### 4.41 关于 Kalman 阶段的说明

在当前任务规模下，GPU 版 `KalmanFilter` 并不比 CPU 更快。原因在于：

1. 有效观测点数量极少；
2. 状态维度很小；
3. GPU 启动与数据组织开销超过了这一步本身的计算量。

因此，GPU 优势主要体现在频谱、小波、相关、滤波等并行度更高的算子上。

### 4.42 建议插入截图

建议在 Word 正文中插入以下图片：

1. 任务二 GPU 结果图：`figs/task2_gpu_results.png`
2. 任务二 CPU 结果图：`figs/task2_cpu_results.png`
3. 任务二对比报告截图：来源 `tests/task2_comparison_report.md`

---

# 五、附录中额外实现的算子

除了任务一、任务二主链路中直接使用的算子，本项目还额外实现了附录中的多个模块级算子。为了便于评审快速查阅，本节按模块逐一列出其常用接口源码摘录、实现功能以及当前与 `cuSignal` 的对齐情况。

## 5.1 B 样条类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `cubic` | `cusignal::core::DeviceArray<float> cubic(const cusignal::core::DeviceArray<float>& x);` | 计算三次 B 样条基函数值 | 常用接口已对齐 | 未继续扩展更高阶样条族 |
| `quadratic` | `cusignal::core::DeviceArray<float> quadratic(const cusignal::core::DeviceArray<float>& x);` | 计算二次 B 样条基函数值 | 常用接口已对齐 | 未继续扩展更高阶样条族 |
| `gauss_spline` | `cusignal::core::DeviceArray<float> gauss_spline(const cusignal::core::DeviceArray<float>& x, int n);` | 构造高斯样条核 | 常用接口已对齐 | 以基础核构造为主，未扩展样条拟合工具链 |

## 5.2 相关类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `correlate2d` | `cusignal::core::DeviceArray<float> correlate2d(const cusignal::core::DeviceArray<float>& in1, const cusignal::core::DeviceArray<float>& in2, const std::string& mode="full", const std::string& boundary="fill", float fillvalue=0.0f);` | 计算二维互相关 | 常用接口已对齐，`fill/symm/wrap` 已测试通过 | 未继续扩展更高维专用 API |
| `correlation_lags` | `cusignal::core::DeviceArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode="full");` | 生成互相关滞后轴 | 常用接口已对齐 | 无主链阻塞缺口 |

## 5.3 滤波器设计类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `firwin2` | `cusignal::core::DeviceArray<float> firwin2(int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, int nfreqs=-1, const std::string& window="hamming", float nyq=-1.0f, bool antisymmetric=false, float fs=-1.0f);` | 基于频率采样法设计 FIR 系数 | 常用接口已对齐 | 以 `float32` 和常用窗函数为主，未继续扩展更宽数据类型 |

## 5.4 滤波类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `firfilter2` | `cusignal::core::DeviceArray<float> firfilter2(const cusignal::core::DeviceArray<float>& b, const cusignal::core::DeviceArray<float>& x, int axis=-1);` | 作为附录中的 FIR 变体接口 | 常用接口已对齐 | 仍以 `float32` 为主 |
| `lfilter_zi` | `cusignal::core::DeviceArray<float> lfilter_zi(const cusignal::core::DeviceArray<float>& b, const cusignal::core::DeviceArray<float>& a);` | 计算稳态初始条件 | 常用接口已对齐 | GPU 实现保留滤波阶数工程上限 |
| `hilbert2` | `cusignal::core::DeviceArray<Complex64> hilbert2(const cusignal::core::DeviceArray<float>& x, int N0=-1, int N1=-1);` | 计算二维解析信号 | 常用接口已对齐 | 未继续扩展复数输入版本 |
| `freq_shift` | `cusignal::core::DeviceArray<Complex64> freq_shift(const cusignal::core::DeviceArray<float>& x, float freq, float fs);` | 实现实数或复数信号频移 | 常用接口已对齐 | 当前聚焦常用三参数形式 |
| `detrend` | `cusignal::core::DeviceArray<float> detrend(const cusignal::core::DeviceArray<float>& data, int axis=-1, const std::string& type="linear", int bp=0, bool overwrite_data=false);` | 去均值/去线性趋势 | 常用接口已对齐 | `overwrite_data` 仅保留语义，不追求原地优化 |
| `wiener` | `cusignal::core::DeviceArray<float> wiener(const cusignal::core::DeviceArray<float>& im, int mysize=3, float noise=-1.0f);` | Wiener 自适应滤波 | 常用接口已对齐 | 主要面向标量窗口尺寸 |
| `resample` | `cusignal::core::DeviceArray<float> resample(const cusignal::core::DeviceArray<float>& x, int num, int axis=0, const std::string& window="", const std::string& domain="time");` | 基于频域法重采样 | 常用接口已对齐 | 罕见 window 对象形态未继续展开 |
| `upfirdn` | `cusignal::core::DeviceArray<float> upfirdn(const cusignal::core::DeviceArray<float>& h, const cusignal::core::DeviceArray<float>& x, int up=1, int down=1, int axis=-1, const std::string& mode="constant", float cval=0.0f);` | 插值-滤波-抽取一体化 | 常用接口已对齐 | 更少用的边界模式仍可继续补充 |
| `resample_poly` | `cusignal::core::DeviceArray<float> resample_poly(const cusignal::core::DeviceArray<float>& x, int up, int down, int axis=0, const std::string& window="kaiser:5.0", const std::string& padtype="constant", float cval=0.0f);` | 多相滤波重采样 | 常用接口已对齐 | 当前聚焦常用窗口和 padtype |
| `decimate` | `cusignal::core::DeviceArray<float> decimate(const cusignal::core::DeviceArray<float>& x, int q, int n=-1, const std::string& ftype="iir", int axis=-1, bool zero_phase=true);` | 抽取降采样 | 常用接口已对齐 | 更复杂 IIR 设计参数未继续展开 |
| `sosfilt` | `cusignal::core::DeviceArray<float> sosfilt(const cusignal::core::DeviceArray<float>& sos, const cusignal::core::DeviceArray<float>& x, int axis=-1);` | 二阶节滤波 | 常用接口已对齐，`zi/zf` 版本已补齐 | 暂未扩展更多 SOS 分析辅助接口 |
| `channelize_poly` | `cusignal::core::DeviceArray<Complex64> channelize_poly(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& h, int n_chans);` | 多相信道化 | 常用接口已对齐 | 当前聚焦规则滤波器长度约束与 `float32` 场景 |

## 5.5 谱分析类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `stft` | `std::tuple<DeviceArray<float>, DeviceArray<float>, DeviceArray<Complex64>> stft(...);` | 计算短时傅里叶变换 | 常用接口已对齐 | GPU 仍可继续优化纯设备端性能 |
| `csd` | `std::tuple<DeviceArray<float>, DeviceArray<Complex64>> csd(..., const std::string& average="mean");` | 计算互功率谱密度 | 常用接口已对齐 | 为保证一致性，部分 GPU 扩展路径优先参考语义 |
| `istft` | `std::tuple<DeviceArray<float>, DeviceArray<float>> istft(...);` | STFT 逆变换重构 | 常用接口已对齐 | 更复杂边界/轴排列组合仍可继续打磨 |
| `lombscargle` | `cusignal::core::DeviceArray<float> lombscargle(..., bool precenter=false, bool normalize=false);` | 非均匀采样谱估计 | 常用接口已对齐 | 当前以 `float32` 为主 |
| `vectorstrength` | `std::tuple<float, float> vectorstrength(const HostArray<float>& events, float period);` | 计算事件锁相强度和相位 | 常用接口已对齐 | 无主链阻塞缺口 |

## 5.6 波形类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `linspace` | `cusignal::core::DeviceArray<float> linspace(float start, float stop, int num, bool endpoint=true);` | 生成均匀采样时间轴 | 常用接口已对齐 | 当前以 `float32` 为主 |
| `sawtooth` | `cusignal::core::DeviceArray<float> sawtooth(const cusignal::core::DeviceArray<float>& t, float width=1.0f);` | 生成锯齿波/三角波 | 常用接口已对齐 | 未继续扩展更多波形附加返回形式 |
| `unit_pulse` | `cusignal::core::DeviceArray<float> unit_pulse(int num_samples, int idx=0);` | 生成单位脉冲 | 常用接口已对齐 | 无主链阻塞缺口 |

## 5.7 小波类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `qmoflet` | `cusignal::core::DeviceArray<float> qmoflet(const cusignal::core::DeviceArray<float>& hk);` | 构造 QMF 小波滤波器 | 常用接口已对齐 | 当前聚焦基础接口 |
| `cwtlet` | `cusignal::core::DeviceArray<float> cwtlet(int M);` | 生成连续小波模板 | 常用接口已对齐 | 当前以固定模板生成语义为主 |

## 5.8 峰值查找类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `argrelmin` | `cusignal::core::DeviceArray<int> argrelmin(const cusignal::core::DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");` | 查找局部极小值 | 常用接口已对齐 | 当前聚焦 `argrel*` 家族 |
| `argrelmax` | `cusignal::core::DeviceArray<int> argrelmax(const cusignal::core::DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");` | 查找局部极大值 | 常用接口已对齐 | 当前聚焦 `argrel*` 家族 |

## 5.9 窗函数类

| 算子 | 常用接口源码摘录 | 主要作用 | 与 `cuSignal` 对齐情况 | 尚未完全实现部分 |
| --- | --- | --- | --- | --- |
| `blackman` | `cusignal::core::DeviceArray<float> blackman(int M, bool sym=true);` | Blackman 窗 | 常用接口已对齐 | 无主链阻塞缺口 |
| `general_cosine` | `cusignal::core::DeviceArray<float> general_cosine(int M, const std::vector<float>& a, bool sym=true);` | 一般余弦窗族基类 | 常用接口已对齐 | GPU 侧保留系数个数工程上限 |
| `general_gaussian` | `cusignal::core::DeviceArray<float> general_gaussian(int M, float p, float sig, bool sym=true);` | 广义高斯窗 | 常用接口已对齐 | 当前以 `float32` 为主 |
| `hanning` | `cusignal::core::DeviceArray<float> hanning(int M, bool sym=true);` | Hann 窗 | 常用接口已对齐 | 无主链阻塞缺口 |
| `kaiser` | `cusignal::core::DeviceArray<float> kaiser(int M, float beta, bool sym=true);` | Kaiser 窗 | 常用接口已对齐 | 无主链阻塞缺口 |
| `parzen` | `cusignal::core::DeviceArray<float> parzen(int M, bool sym=true);` | Parzen 窗 | 常用接口已对齐 | 无主链阻塞缺口 |
| `taylor` | `cusignal::core::DeviceArray<float> taylor(int M, int nbar=4, float sll=30.0f, bool sym=true);` | Taylor 窗 | 常用接口已对齐 | 当前主要覆盖常用参数范围 |
| `triang` | `cusignal::core::DeviceArray<float> triang(int M, bool sym=true);` | 三角窗 | 常用接口已对齐 | 无主链阻塞缺口 |

上述附录算子均已具备独立输入输出接口，并通过单独的一致性检验程序进行验证。

---

# 六、算子一致性检验与性能分析

## 6.1 任务一算子一致性检验

任务一一致性检验程序为 `tests/task1_operator_consistency.cpp`，覆盖 `pulse_compression`、`pulse_doppler`、`ca_cfar` 与 `ambgfun`。检验重点包括 CPU/GPU 数值一致性、形状正确性、检测索引一致性以及门限/掩码行为是否符合预期。

### 表 6-1 任务一主链算子 GPU/CPU 对比结果（以 CPU 为基准）

| 算子/数据项 | GPU 结果 | CPU 结果 | RMSE | 相对误差 | 结论 |
| --- | --- | --- | ---: | ---: | --- |
| `pulse_compression` | 通过 | 通过 | 1.65980000e-06 | 2.09861000e-07 | 数值高度一致 |
| `pulse_doppler` | 通过 | 通过 | 1.00079000e-05 | 2.51196000e-07 | 数值高度一致 |
| `ca_cfar` | 通过 | 通过 | 9.55031000e-07 | 9.55031000e-07 | 数值高度一致 |
| `ambgfun` | 通过 | 通过 | 6.05645962e-07 | 1.91426243e-05 | 数值一致 |
| 目标通道索引 | 21 | 21 | 0 | 0 | 完全一致 |
| 最终检测索引 | `[2666]` | `[2666]` | 0 | 0 | 完全一致 |

### 表 6-2 任务一主链阶段性能对比

| 阶段 | GPU 耗时(ms) | CPU 耗时(ms) | CPU/GPU 加速比 |
| --- | ---: | ---: | ---: |
| 脉冲压缩 | 3.18000000e+02 | 3.44300000e+03 | 1.08270440e+01 |
| 多普勒处理 | 1.00000000e+00 | 5.94000000e+02 | 5.94000000e+02 |
| CA-CFAR + NMS | 0.00000000e+00 | 0.00000000e+00 | - |
| 模糊函数 | 4.00000000e+00 | 1.09360000e+04 | 2.73400000e+03 |
| 进程总耗时(s) | 4.42800132e-01 | 1.50493622e+01 | 3.39831531e+01 |

## 6.2 任务二算子一致性检验

任务二一致性检验程序为 `tests/task2_operator_consistency.cpp`，覆盖 `waveforms`、`windows`、`filter_design`、`filtering`、`bsplines`、`demod`、`correlate`、`spectral`、`wavelets`、`peak_finding`、`estimation`、2D/ND `axis` 支持以及非法输入保护。该程序不仅比较数值误差，还验证接口默认值、参数行为与异常抛出是否正确。

### 表 6-3 任务二一致性检验模块覆盖情况

| 检验模块 | 覆盖内容 | 当前状态 |
| --- | --- | --- |
| `waveforms_and_windows` | `chirp / hamming / 相关基础波形与窗口接口` | 通过 |
| `filtering_chain` | `firwin / firfilter / hilbert / fm_demod / correlate / spectrogram / stft / cwt` | 通过 |
| `feature_extractors` | 多域特征数据项与导出矩阵误差检查 | 通过 |
| `peak_finding_and_kalman` | `argrelextrema / KalmanFilter` | 通过 |
| `2d_axis_support` | 2D/3D/4D 输入与 `axis` 语义 | 通过 |
| `invalid_argument_guards` | 非法输入与异常抛出 | 通过 |
| `gpu_cpu_error_report` | GPU/CPU 误差汇总报表 | 通过 |

### 表 6-4 任务二主链关键结果与误差

| 指标 | GPU | CPU | 绝对差 | 相对误差（以 CPU 为基准） |
| --- | ---: | ---: | ---: | ---: |
| 显著峰值个数 | 3 | 3 | 0.00000000e+00 | 0.00000000e+00 |
| 首个显著特征点索引 | 846 | 846 | 0.00000000e+00 | 0.00000000e+00 |
| 首个显著特征点时间(s) | 8.46000000e-01 | 8.46000000e-01 | 0.00000000e+00 | 0.00000000e+00 |
| `Kalman` 跟踪均值(Hz) | 1.64836000e+01 | 1.64843000e+01 | 7.00000000e-04 | 4.25000000e-05 |
| `Spectrogram` 最大能量 | 9.47860000e-02 | 9.47850000e-02 | 1.00000000e-06 | 1.06000000e-05 |
| `CWT` 最大响应幅值 | 5.50982100e+00 | 5.50978600e+00 | 3.50000000e-05 | 6.35000000e-06 |
| 频谱矩阵 RMSE | - | - | 9.10127700e-08 | 1.08877300e-05 |
| 小波幅值矩阵 RMSE | - | - | 1.07803400e-05 | 6.66790000e-06 |

### 表 6-5 任务二主链阶段性能对比

| 阶段 | GPU (ms) | CPU (ms) | CPU/GPU 加速比 |
| --- | ---: | ---: | ---: |
| 波形生成与回波模拟 | 2.37892000e-01 | 2.30929000e-01 | 9.70700000e-01 |
| 滤波器设计与去噪 | 1.33910000e-01 | 4.36673000e-01 | 3.26100000e+00 |
| B 样条平滑 | 1.17611390e+01 | 9.20290000e-01 | 7.82500000e-02 |
| 多域特征提取 | 3.43707600e+00 | 3.62953910e+02 | 1.05600000e+02 |
| 峰值定位 | 6.20960000e-02 | 2.54177000e-01 | 4.09300000e+00 |
| Kalman 参数估计 | 2.35489000e-01 | 2.86230000e-02 | 1.21500000e-01 |
| 总耗时 | 1.67421160e+01 | 3.65378937e+02 | 2.18200000e+01 |

### 表 6-6 任务二数据导出一致性摘要

| 数据项 | RMSE | 相对误差（以 CPU 为基准） | 结论 |
| --- | ---: | ---: | --- |
| 目标信号 | 7.69436900e-06 | 7.56566900e-06 | 一致 |
| 接收信号 | 7.69550500e-06 | 3.23322600e-06 | 一致 |
| 滤波后信号 | 4.24089000e-06 | 3.81362500e-06 | 一致 |
| 平滑后信号 | 7.26681200e-06 | 6.56070000e-06 | 一致 |
| 解调信号 | 2.73458000e-02 | 9.23244500e-04 | 一致 |
| 相关信号 | 9.40546200e-03 | 3.11998100e-05 | 一致 |
| `Kalman` 估计频率 | 7.24839500e-04 | 4.39450900e-05 | 一致 |
| 频谱矩阵 | 9.10127700e-08 | 1.08877300e-05 | 高度一致 |
| 小波幅值矩阵 | 1.07803400e-05 | 6.66790000e-06 | 高度一致 |

## 6.3 附录算子一致性检验

附录算子的独立验证入口为：

- 一致性测试：`tests/appendix_operator_consistency.cpp`
- 报告脚本：`tests/appendix_compare_report.py`
- 报告文件：`tests/appendix_operator_report.md`

### 表 6-7 附录算子模块验证汇总

| 模块 | 模块通过情况 | 代表检查项 | 代表指标 | 结论 |
| --- | --- | --- | --- | --- |
| `filtering` | 通过 | `sosfilt(zi).out` | RMSE=5.01408238e-08 | 数值一致 |
| `correlate` | 通过 | `correlate(method=fft)` | RMSE=1.09500724e-07 | 数值一致 |
| `spectral` | 通过 | `spectrogram(phase).matrix` | wrapped_RMSE=3.70316996e-06 | 数值一致 |
| `wavelets` | 通过 | `cwtlet` | RMSE=8.62626275e-09 | 数值一致 |
| `invalid_argument_guards` | 通过 | 非法参数异常检查 | 10/10 通过 | 行为正确 |

### 表 6-8 附录算子代表性数值结果

| 算子/检查项 | 指标 | 判定标准 | 结果 |
| --- | ---: | --- | --- |
| `filtering::lfilter_zi` | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 |
| `filtering::firfilter2` | RMSE=3.48258921e-08 | ≤ 1.00000000e-04 | 通过 |
| `filtering::hilbert2` | RMSE=1.51179529e-07 | ≤ 1.00000000e-04 | 通过 |
| `filtering::channelize_poly` | RMSE=2.24292177e-08 | ≤ 1.00000000e-04 | 通过 |
| `correlate::correlate2d(fill)` | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 |
| `spectral::stft.matrix` | RMSE=3.03309077e-07 | ≤ 1.00000000e-04 | 通过 |
| `spectral::csd.values` | RMSE=3.35667847e-10 | ≤ 1.00000000e-04 | 通过 |
| `spectral::istft.signal` | RMSE=3.71851536e-07 | ≤ 1.00000000e-04 | 通过 |
| `spectral::spectrogram(phase).matrix` | wrapped_RMSE=3.70316996e-06 | ≤ 1.00000000e-04 | 通过 |
| `spectral::vectorstrength.phase` | abs_diff=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 |
| `wavelets::qmoflet` | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 |
| `wavelets::cwtlet.zero_mean` | \|sum\|=4.65661287e-10 | < 1.00000000e-03 | 通过 |

从这些表格可以看出，本项目不是只完成“两个任务示例”，而是已经构建起“主链路算子 + 附录扩展算子 + 一致性检验 + 对比报告”的完整验证体系。

---

# 七、总结

本作品已经完成了赛题要求的两项核心任务，并进一步实现了多项附录额外算子，形成了一套结构清晰、接口统一、可独立验证的 C++/CUDA 信号处理算子库。  
从工程实现角度看，本项目已经具备较完整的初赛交付基础：

1. 任务一与任务二主链路完整跑通；
2. 任务一与任务二关键算子具备 CPU/GPU 双实现；
3. 主链路结果、导出数据、误差指标与阶段耗时均可验证；
4. 附录额外算子已形成独立测试入口；
5. 文档、代码、测试和报告之间建立了闭环。

## 亮点说明

1. **统一复数与数组抽象**：使用 `Complex64`、`HostArray`、`DeviceArray` 统一 CPU/GPU 接口风格。  
2. **主链路与算子解耦**：应用层只负责任务流程拼装，所有计算逻辑沉淀在算子库中。  
3. **CPU/GPU 严格对照**：每个任务都有 CPU 版本、GPU 版本、对比报告和一致性检验。  
4. **突出 GPU 原生实现**：关键 GPU 算子采用 CUDA Kernel 与 `cuFFT` 实现，且全程不使用 `thrust`。  
5. **验证材料完整**：既能展示最终任务结果，也能展示底层算子级别的精度与稳定性。

## 优缺点及改进方向

### 优点

1. 工程结构清晰，便于评审和后续扩展；
2. 两项任务结果明确，GPU/CPU 对照完整；
3. 多个核心算子已体现出明显 GPU 加速效果；
4. 接口风格统一，便于作为算子库继续扩展。

### 后续可继续打磨的方向

1. 附录算子的覆盖率仍可进一步扩大；
2. 少数小规模算子在当前输入规模下 GPU 速度优势不明显；
3. 个别模块仍可继续完善更大规模输入、更复杂参数组合下的支持能力；
4. Word/PDF 提交版可继续增加流程图、截图排版与表格美化。
