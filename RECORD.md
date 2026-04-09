# cuSignal CUDA C++ 版本技术报告

## 1. 项目概述

本项目面向赛题 `TASK.md`，围绕 Python 版 `cuSignal` 的典型信号处理能力，构建 CUDA C++ 版本与 CPU 对照版本的双路线实现。当前工作重点聚焦于两条核心算法任务：

1. 任务一：雷达目标检测与多普勒分析算法
2. 任务二：多域特征提取定位算法

项目整体目标包括：

- 参考 Python 版 `cuSignal` 的模块划分与接口风格，完成 CUDA C++ 迁移实现
- 为核心任务提供 GPU/CPU 双版本算子库与应用程序
- 建立误差对账、阶段耗时统计、结果导出与测试验证链路
- 为后续国产 GPU 平台适配保留清晰的工程结构与模块边界

当前工程已经完成 `core / gpu / cpu / apps / tests / datas` 六层结构整理，应用层统一仅引用 `include/cusignal/gpu/*`、`include/cusignal/cpu/*` 与 `include/cusignal/core/*`，便于后续比赛提交与平台迁移。

## 2. 工程架构说明

### 2.1 目录组织

当前工程的核心目录如下：

- `apps/`
  - 任务一 GPU/CPU 主程序：`task1_radar.cpp`、`task1_radar_cpu.cpp`
  - 任务二 GPU/CPU 主程序：`task2_feature.cpp`、`task2_feature_cpu.cpp`
- `include/cusignal/core/`
  - 基础数组封装：`device_array.h`、`host_array.h`
- `include/cusignal/gpu/`
  - GPU 版本各功能模块头文件
- `include/cusignal/cpu/`
  - CPU 版本各功能模块头文件
- `src/gpu/`
  - GPU 算子源文件，按模块拆分
- `src/cpu/`
  - CPU 算子源文件，按模块拆分
- `tests/`
  - GPU/CPU 对比脚本、Markdown 报告、算子一致性测试
- `datas/`
  - 基线输入数据、GPU/CPU 导出结果

### 2.2 统一数据封装

项目采用两类基础数组容器统一 CPU/GPU 接口风格：

- `cusignal::core::DeviceArray<T>`：用于 GPU 显存管理及主机/设备传输
- `cusignal::core::HostArray<T>`：用于 CPU 侧一维、二维数组表示

该设计保证了 GPU 与 CPU 两套路线上层调用方式尽量一致，便于：

- 算子级接口对照
- 主程序流程复用
- GPU/CPU 结果对账
- 后续模块扩展

### 2.3 命名空间约定

为清晰区分两套实现路径，当前项目统一采用：

- GPU：`cusignal::gpu::*`
- CPU：`cusignal::cpu::*`

例如：

- 任务一雷达工具：`cusignal::gpu::radartools`、`cusignal::cpu::radartools`
- 任务二谱分析：`cusignal::gpu::spectral`、`cusignal::cpu::spectral`

## 3. 任务一：雷达目标检测与多普勒分析算法

### 3.1 任务目标

根据 `TASK.md`，任务一要求围绕雷达目标检测链路完成以下步骤：

1. 接收信号模拟
2. `pulse_compression` 脉冲压缩
3. `pulse_doppler` 多普勒处理
4. `cfar_alpha / ca_cfar` 恒虚警检测
5. `ambgfun` 模糊函数分析

当前项目已经完成任务一所需 GPU/CPU 核心算子库、双版本主程序、对比报告与一致性测试。

### 3.2 任务一算子实现

任务一核心 GPU 算子位于：

- `src/gpu/radartools/pulse_compression.cu`
- `src/gpu/radartools/pulse_doppler.cu`
- `src/gpu/radartools/ca_cfar.cu`
- `src/gpu/radartools/ambgfun.cu`

对应头文件：

- `include/cusignal/gpu/radartools.h`

任务一核心 CPU 算子位于：

- `src/cpu/radartools/pulse_compression.cpp`
- `src/cpu/radartools/pulse_doppler.cpp`
- `src/cpu/radartools/ca_cfar.cpp`
- `src/cpu/radartools/ambgfun.cpp`

对应头文件：

- `include/cusignal/cpu/radartools_cpu.h`

当前已完成的关键能力如下：

- `pulse_compression`
  - 支持默认参数、`nfft`、字符串窗参数、数组窗重载
- `pulse_doppler`
  - 支持默认参数、`nfft`、字符串窗参数、数组窗重载
- `cfar_alpha / ca_cfar`
  - 已支持 1D CFAR 与 2D CFAR
  - 任务一主流程当前使用 1D CFAR
- `ambgfun`
  - 已支持 `cut="2d"`、`cut="delay"`、`cut="doppler"`

### 3.3 任务一应用流程

GPU 主程序位于 `apps/task1_radar.cpp`，CPU 主程序位于 `apps/task1_radar_cpu.cpp`。当前两条链路的处理顺序保持一致：

1. 读取任务一基线输入数据
2. 调用 `pulse_compression`
3. 调用 `pulse_doppler`
4. 提取目标多普勒通道功率
5. 调用 `ca_cfar`
6. 执行 NMS 目标凝聚
7. 调用 `ambgfun`
8. 输出 RMSE、检测结果与阶段耗时
9. 导出 `.npy` 结果文件

该设计满足了“CPU 版本也需以独立算子库形式调用”的项目要求。

### 3.4 任务一测试结果与性能分析

项目提供任务一 GPU/CPU 自动对比脚本：

- `tests/task1_compare_report.py`

对应报告：

- `tests/task1_comparison_report.md`

当前一次有效对比结果显示：

- GPU 与 CPU 主程序均成功运行
- 任务一检测目标数量一致，均为 `2`
- 目标通道索引一致，均为 `21`
- 最终检测距离索引一致，为 `2666` 与 `4536`

主程序输出的关键误差指标如下：

| 指标 | GPU | CPU |
| --- | ---: | ---: |
| 脉冲压缩 RMSE | 0.00000166 | 0.00000319 |
| 多普勒处理 RMSE | 0.00001027 | 0.00021765 |
| CA-CFAR RMSE | 0.00000093 | 0.00000160 |

对比报告中的阶段耗时统计如下：

| 阶段 | GPU(ms) | CPU(ms) |
| --- | ---: | ---: |
| `pulse_compression` | 333 | 7534 |
| `pulse_doppler` | 0 | 1202 |
| `ca_cfar+nms` | 0 | 0 |
| `ambgfun` | 9 | 10011 |

从结果可见：

- 任务一 GPU/CPU 在检测结论上已保持一致
- RMSE 维持在较低水平，说明当前核心算子功能正确性较好
- 在脉冲压缩与模糊函数分析等阶段，GPU 版本已体现明显加速价值

### 3.5 任务一一致性测试

项目提供任务一专项一致性测试：

- `tests/task1_operator_consistency.cpp`

当前已完成对以下算子的专项验证：

- `pulse_compression`
- `pulse_doppler`
- `ca_cfar`
- `ambgfun`

本地一次有效运行结果为：

```text
[PASS] pulse_compression
[PASS] pulse_doppler
[PASS] ca_cfar
[PASS] ambgfun
All task1 operator consistency checks passed.
```

这说明任务一当前不仅“应用可运行”，也已经具备“算子库级验证”的基础。

### 3.6 任务一当前边界

虽然任务一已经是当前项目中最成熟的部分，但从严格比赛要求看，仍需明确以下边界：

1. 当前任务一主程序仍依赖 `task1_baseline.py` 导出的 `.npy` 数据进行输入与黄金结果对账，尚未形成“接收信号模拟到目标检测完全 C++ 独立闭环”。
2. 当前任务一核心 `radartools` 算子整体较成熟，但任务一之外的其他公共模块接口仍在持续向原 `cuSignal` 语义靠齐。

因此，任务一当前状态可概括为：

- 核心算子实现已较完整
- GPU/CPU 对账链路已建立
- 可用于展示与答辩
- 但“完整 C++ 闭环”仍属于后续收尾项

## 4. 任务二：多域特征提取定位算法

### 4.1 任务目标

根据 `TASK.md`，任务二要求完成以下六个处理步骤：

1. 至少三种波形叠加的波形生成与回波模拟
2. 窗函数 + 滤波器设计 + 滤波去噪
3. B 样条平滑
4. 解调、相关性、谱分析、小波四类特征提取
5. 峰值查找定位关键特征点
6. `kalmanfilter` 参数估计

当前项目已经完成任务二 GPU/CPU 双版本主程序、任务链所需算子模块、GPU/CPU 对比脚本与对比报告。

### 4.2 任务二算子实现

任务二当前已接入的 GPU 模块包括：

- `waveforms`
- `windows`
- `filter_design`
- `filtering`
- `bsplines`
- `demod`
- `correlate`
- `spectral`
- `wavelets`
- `peak_finding`
- `estimation`

对应源文件分别位于：

- `src/gpu/waveforms/waveforms.cu`
- `src/gpu/windows/windows.cu`
- `src/gpu/filter_design/fir_filter_design.cu`
- `src/gpu/filtering/filtering.cu`
- `src/gpu/bsplines/bsplines.cu`
- `src/gpu/demod/demod.cu`
- `src/gpu/correlate/correlate.cu`
- `src/gpu/spectral/spectral.cu`
- `src/gpu/wavelets/wavelets.cu`
- `src/gpu/peak_finding/peak_finding.cu`
- `src/gpu/estimation/kalmanfilter.cu`

CPU 对照版本分别位于：

- `src/cpu/waveforms/waveforms.cpp`
- `src/cpu/windows/windows.cpp`
- `src/cpu/filter_design/fir_filter_design.cpp`
- `src/cpu/filtering/filtering.cpp`
- `src/cpu/bsplines/bsplines.cpp`
- `src/cpu/demod/demod.cpp`
- `src/cpu/correlate/correlate.cpp`
- `src/cpu/spectral/spectral.cpp`
- `src/cpu/wavelets/wavelets.cpp`
- `src/cpu/peak_finding/peak_finding.cpp`
- `src/cpu/estimation/kalmanfilter.cpp`

对应头文件分别位于：

- GPU：`include/cusignal/gpu/*.h`
- CPU：`include/cusignal/cpu/*_cpu.h`

### 4.3 任务二应用流程

GPU 主程序位于 `apps/task2_feature.cpp`，CPU 主程序位于 `apps/task2_feature_cpu.cpp`。当前两条链路均实现了如下处理流程：

1. 构造时间轴并生成三种波形
   - `chirp`
   - `gausspulse`
   - `square`
2. 叠加目标信号、干扰信号和噪声
3. 使用窗函数与 `firwin + firfilter` 执行滤波去噪
4. 使用 `gauss_spline` 与相关运算实现 B 样条平滑
5. 组合多域特征提取：
   - 解调：`hilbert + fm_demod`
   - 相关性：`correlate`
   - 谱分析：`spectrogram`
   - 小波：`cwt + morlet`
6. 使用 `argrelextrema` 定位关键峰值
7. 使用 `KalmanFilter` 完成参数估计
8. 输出关键指标、阶段耗时并导出结果文件

从处理链覆盖关系看，任务二已经基本对应 `TASK.md` 中的六个步骤。

### 4.4 任务二测试结果与性能分析

项目提供任务二 GPU/CPU 自动对比脚本：

- `tests/task2_compare_report.py`

对应报告：

- `tests/task2_comparison_report.md`

当前一次有效对比结果显示：

- GPU 与 CPU 主程序均成功运行
- 显著峰值个数一致，均为 `3`
- 首个特征点位置一致，为 `846`
- 频谱图尺寸一致，为 `65 x 30`
- 小波矩阵尺寸一致，为 `30 x 2000`

关键输出指标如下：

| 指标 | GPU | CPU |
| --- | ---: | ---: |
| `peak_count` | 3 | 3 |
| `first_peak_time_s` | 0.846000 | 0.846000 |
| `kalman_mean_hz` | 23.110796 | 23.110817 |
| `spectrogram_peak` | 0.211642 | 0.094786 |
| `cwt_peak` | 5.509823 | 5.509810 |

阶段耗时统计如下：

| 阶段 | GPU(ms) | CPU(ms) |
| --- | ---: | ---: |
| 波形生成与回波模拟 | 0.250 | 0.211 |
| 滤波器设计与去噪 | 0.103 | 0.469 |
| B 样条平滑 | 0.048 | 0.402 |
| 多域特征提取 | 17.952 | 734.192 |
| 峰值定位 | 0.174 | 0.104 |
| Kalman 参数估计 | 48.191 | 3.191 |
| 总耗时 | 67.376 | 739.068 |

数组级对比结果表明：

- `target_signal`、`rx_signal`、`filtered_signal`、`smoothed_signal`、`cwt_abs_matrix` 等结果已较好对齐
- `demod_signal`、`estimated_freq`、`sxx_matrix` 仍存在一定数值差异
- 其中 `spectrogram_peak` 的相对差异仍较明显，说明任务二部分 GPU 算子仍需进一步收紧数值一致性

因此，任务二当前状态可以总结为：

- 任务链已贯通
- GPU/CPU 均可导出完整中间结果
- 已具备报告与耗时统计能力
- 但数值贴合度和接口严格一致性仍有继续优化空间

### 4.5 任务二模块一致性验证

项目已经补充任务二模块一致性测试程序：

- `tests/task2_operator_consistency.cpp`

当前该测试覆盖了任务二涉及的主要模块，包括：

- `waveforms`
- `windows`
- `filter_design`
- `filtering`
- `demod`
- `correlate`
- `spectral`
- `wavelets`
- `peak_finding`

该测试程序为任务二后续收口提供了重要基础，但在最终提交前，仍建议将其纳入固定回归流程，并补充对 `estimation`、异常输入与边界参数的更系统检查。

### 4.6 任务二当前边界

从当前审查结果看，任务二的主要边界集中在两个方面：

1. 接口严格一致性仍未完全收口
   - 部分模块虽然已经提供 cuSignal 风格参数，但仍存在参数未真正生效、异常输入校验不完整、默认语义简化等情况
2. 数值一致性仍需进一步优化
   - 尤其是 `spectral`、`demod`、`estimation` 等模块，在 GPU/CPU 对账中仍可观察到一定差异

因此，任务二当前更适合表述为：

- 已完成比赛任务链主体实现
- 已具备展示与对比分析能力
- 但仍处于“可运行、可验证、待进一步收紧接口与精度”的阶段

## 5. 接口对齐与比赛要求符合性评估

### 5.1 已具备的符合性

当前项目已经较好满足以下比赛要求：

- 已形成较完整的源码工程结构
- 已建立 GPU/CPU 双版本对照
- 任务一与任务二均已具备主流程、误差对账、阶段耗时统计与结果导出
- CPU 版本已不再是简单参考脚本，而是独立算子库实现
- 多数核心算子已具备异常输入检查与默认参数支持

### 5.2 当前仍需补齐的缺口

从严格比赛视角看，当前仍需重点补齐以下事项：

1. 任务一需补上完整 C++ 信号模拟闭环
2. 任务二需继续收紧 GPU 算子与 CPU 对照版的数值一致性
3. 部分公共模块需进一步向原 `cuSignal` 接口语义靠齐
4. 需继续完善异常输入分支测试与模块级一致性测试

## 6. 当前完成情况总结

截至目前，项目整体可以概括为：

- 任务一：核心算子成熟度较高，GPU/CPU 检测结果一致，已具备较强展示价值
- 任务二：主任务链已经跑通，GPU/CPU 双版本均可运行并输出结果，但接口严格一致性与精度贴合仍需继续优化
- 工程结构：已完成 `core / gpu / cpu` 三层头文件体系与 `src/gpu / src/cpu` 模块化源码整理
- 文档与测试：已具备任务一、任务二对比报告，以及任务一、任务二算子一致性测试基础

## 7. 可用于提交与展示的成果文件

当前可直接用于技术文档、答辩展示与结果说明的文件包括：

- 任务一 GPU/CPU 对比报告：`tests/task1_comparison_report.md`
- 任务二 GPU/CPU 对比报告：`tests/task2_comparison_report.md`
- 任务一算子一致性测试：`tests/task1_operator_consistency.cpp`
- 任务二算子一致性测试：`tests/task2_operator_consistency.cpp`
- 任务一导出结果：`datas/task1/`
- 任务二导出结果：`datas/task2/`
- 任务一可视化结果：`figs/task1_cpp_results.png`、`figs/task1_baseline_results.png`
- 任务二可视化结果：`figs/task2_results.png`

这些材料已经能够支撑当前阶段的技术报告撰写、结果截图整理与答辩展示准备。
