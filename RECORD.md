# 任务一技术报告

## 1. 项目概述

本项目面向赛题 `TASK.md` 中任务一“雷达目标检测与多普勒分析算法”，围绕 Python 版 `cusignal` 中 `radartools` 模块的核心接口，完成 CUDA C++ 版本与 CPU 版本的双路线实现，并构建统一的验证与对账流程。

任务一的目标是围绕雷达目标检测链路，完成以下关键处理步骤：

1. 回波数据准备
2. `pulse_compression` 脉冲压缩
3. `pulse_doppler` 多普勒处理
4. `cfar_alpha` / `ca_cfar` 恒虚警检测
5. `ambgfun` 模糊函数分析
6. GPU/CPU 双版本误差评估、耗时统计与结果导出

截至目前，任务一已经完成 GPU 算子库、CPU 算子库、双版本应用程序、结果对账脚本及一致性测试程序，具备较完整的功能实现、误差分析与结果展示能力。

## 2. 设计目标与实现原则

围绕任务一，本项目在实现过程中遵循以下原则：

### 2.1 双版本对照原则

为满足比赛对误差与性能评估的要求，任务一同时实现了：

- GPU 版本算子库与主程序
- CPU 版本算子库与主程序

二者共享同一组输入数据与基准输出，从而保证对账标准一致。

### 2.2 算子库化原则

任务一所涉及的核心处理步骤均已从主程序中拆分出来，封装为独立算子库接口进行调用。这样既符合比赛对“源代码整体架构”和“算子功能说明”的要求，也便于后续扩展到更多任务与模块。

### 2.3 接口对齐原则

任务一所涉及的核心算子，均以 Python 版 `cusignal` 中对应接口为参考对象，在参数组织、默认行为、输出形态与分支支持方面持续向原版接口靠拢。目前任务一涉及的关键接口已完成一轮专项修正，并通过专门的一致性测试进行验证。

## 3. 任务一整体架构

### 3.1 GPU 版本架构

GPU 版本主程序位于 `apps/task1_radar.cpp`，任务一核心 GPU 算子位于：

- `src/gpu/radartools/pulse_compression.cu`
- `src/gpu/radartools/pulse_doppler.cu`
- `src/gpu/radartools/ca_cfar.cu`
- `src/gpu/radartools/ambgfun.cu`

GPU 侧统一归属于命名空间 `cusignal::gpu::radartools`，对应头文件为 `include/cusignal/gpu/radartools.h`。

### 3.2 CPU 版本架构

CPU 版本主程序位于 `apps/task1_radar_cpu.cpp`，任务一核心 CPU 算子位于：

- `src/cpu/radartools/pulse_compression.cpp`
- `src/cpu/radartools/pulse_doppler.cpp`
- `src/cpu/radartools/ca_cfar.cpp`
- `src/cpu/radartools/ambgfun.cpp`

CPU 侧统一归属于命名空间 `cusignal::cpu::radartools`，对应头文件为 `include/cusignal/cpu/radartools_cpu.h`。

### 3.3 基础数组封装

为统一 GPU 与 CPU 两套算子调用风格，本项目分别设计了两类基础数组容器：

- GPU 数组封装：`include/cusignal/core/device_array.h`
- CPU 数组封装：`include/cusignal/core/host_array.h`

其中：

- `DeviceArray<T>` 用于管理 GPU 显存与主机/设备数据传输
- `HostArray<T>` 用于在 CPU 侧统一表示一维或二维数组

这两类容器使得 GPU 与 CPU 两套算子在接口组织方式上保持一致，便于主程序层统一调用。

此外，当前应用层已经完成头文件引用规范收敛：

- GPU 主程序与相关测试仅包含 `include/cusignal/gpu/*` 与 `include/cusignal/core/*`
- CPU 主程序与相关测试仅包含 `include/cusignal/cpu/*` 与 `include/cusignal/core/*`

这保证了任务一在工程组织上已经清晰地区分 GPU 与 CPU 两条实现路径，满足当前项目整理要求。

## 4. 核心算子实现说明

### 4.1 脉冲压缩 `pulse_compression`

功能目标：

- 对二维回波矩阵与一维发射参考波形执行匹配滤波
- 提升距离分辨率与目标峰值可辨识度

实现说明：

- GPU 版本采用 cuFFT 实现频域匹配滤波
- CPU 版本采用直接卷积形式实现匹配滤波逻辑
- 当前版本已支持：
  - `normalize`
  - 默认无窗行为
  - 字符串窗参数
  - 数组窗重载
  - `nfft`

相关文件：

- GPU：`src/gpu/radartools/pulse_compression.cu`
- CPU：`src/cpu/radartools/pulse_compression.cpp`

### 4.2 多普勒处理 `pulse_doppler`

功能目标：

- 对脉冲压缩结果沿慢时间维进行 FFT
- 形成距离-多普勒矩阵
- 提取目标的多普勒信息

实现说明：

- GPU 版本基于数据重排、加窗与 batched FFT 实现
- CPU 版本采用直接 DFT 计算方式实现
- 当前版本已支持：
  - 默认无窗行为
  - 字符串窗参数
  - 数组窗重载
  - `nfft`

相关文件：

- GPU：`src/gpu/radartools/pulse_doppler.cu`
- CPU：`src/cpu/radartools/pulse_doppler.cpp`

### 4.3 恒虚警检测 `cfar_alpha` / `ca_cfar`

功能目标：

- 根据虚警概率计算门限放大系数
- 形成检测门限并输出目标检测掩码

实现说明：

- `cfar_alpha` 使用标准解析公式实现
- `ca_cfar` 当前已支持：
  - 1D CFAR
  - 2D CFAR
- 任务一主流程中当前使用的是 1D CFAR
- 输出包含：
  - threshold 门限数组
  - detections 检测掩码

相关文件：

- GPU：`src/gpu/radartools/ca_cfar.cu`
- CPU：`src/cpu/radartools/ca_cfar.cpp`

### 4.4 模糊函数 `ambgfun`

功能目标：

- 对发射波形的模糊函数进行评估
- 分析时延与多普勒耦合特性
- 为波形设计与主瓣/旁瓣特性分析提供依据

实现说明：

- 当前 GPU 与 CPU 两个版本均支持：
  - `cut="2d"`
  - `cut="delay"`
  - `cut="doppler"`
- 输出统一为归一化幅值结果
- 任务一主流程中使用的是 `cut="2d"` 模式

相关文件：

- GPU：`src/gpu/radartools/ambgfun.cu`
- CPU：`src/cpu/radartools/ambgfun.cpp`

## 5. 任务一应用流程

### 5.1 GPU 主流程

GPU 主流程位于 `apps/task1_radar.cpp`，主要步骤如下：

1. 加载 `datas/task1` 中的基准输入与黄金输出
2. 调用 `cusignal::gpu::radartools::pulse_compression`
3. 调用 `cusignal::gpu::radartools::pulse_doppler`
4. 在主机侧提取目标多普勒通道功率
5. 调用 `cusignal::gpu::radartools::ca_cfar`
6. 在主机侧执行 NMS 目标凝聚
7. 调用 `cusignal::gpu::radartools::ambgfun`
8. 输出误差指标、检测结果与耗时信息
9. 导出 GPU 版本结果文件

### 5.2 CPU 主流程

CPU 主流程位于 `apps/task1_radar_cpu.cpp`，其执行顺序与 GPU 版本一致，不同点在于调用的算子库替换为：

- `cusignal::cpu::radartools::pulse_compression`
- `cusignal::cpu::radartools::pulse_doppler`
- `cusignal::cpu::radartools::ca_cfar`
- `cusignal::cpu::radartools::ambgfun`

该设计满足了比赛方新增要求，即 CPU 版本中使用的各个算子也必须单独实现并以算子库形式调用，而不再将处理逻辑直接写死在主程序内部。

## 6. 输入数据与结果导出

### 6.1 输入数据

任务一当前采用 Python 基线脚本 `task1_baseline.py` 生成并导出的 `.npy` 数据作为输入与黄金标准，主要包括：

- `datas/task1/data_echo_matrix.npy`
- `datas/task1/data_waveform.npy`
- `datas/task1/data_compressed_matrix.npy`
- `datas/task1/data_doppler_matrix.npy`
- `datas/task1/data_cfar_threshold.npy`

### 6.2 导出结果

GPU 与 CPU 主程序都会分别导出任务一结果，用于后续可视化和对账分析，包括：

- 距离像
- 距离-多普勒功率矩阵
- CFAR 信号与门限
- 目标多普勒通道索引
- 模糊函数矩阵

对应输出文件位于 `datas/task1/` 下的 `cpp_*` 与 `cpu_*` 文件集合。

## 7. 任务一测试结果与性能分析

### 7.1 主程序数值对账结果

在当前开发环境中的一次实际运行中，任务一 GPU 版本主程序输出如下关键误差指标：

- 脉冲压缩 RMSE：`0.00000166`
- 多普勒处理 RMSE：`0.00001027`
- CA-CFAR RMSE：`0.00000093`
- 目标通道索引：`21`
- 检测目标数量：`2`

对应检测结果为：

- 距离索引 `2666`，物理距离约 `7998 m`
- 距离索引 `4536`，物理距离约 `13608 m`

同一环境下，任务一 CPU 版本主程序输出如下关键误差指标：

- 脉冲压缩 RMSE：`0.00000319`
- 多普勒处理 RMSE：`0.00021765`
- CA-CFAR RMSE：`0.00000160`
- 目标通道索引：`21`
- 检测目标数量：`2`

可以看到，GPU 与 CPU 两个版本在目标通道定位和最终目标检测结果上保持一致，同时 RMSE 均保持在较低水平，表明当前任务一主流程在功能正确性上已经具备较好的稳定性。

### 7.2 GPU/CPU 对比报告

项目提供了任务一 GPU/CPU 自动对比脚本 `tests/task1_compare_report.py`。运行后可生成对比报告 `tests/task1_comparison_report.md`，该报告会汇总：

- GPU 与 CPU 的运行状态
- 主程序输出的各项 RMSE
- 检测结果对比
- 导出 `.npy` 结果文件差异
- 各阶段耗时统计

这一对比报告为任务一“误差分”和“耗时分”的论证提供了直接证据。

### 7.3 算子接口一致性测试

针对任务一 4 个核心算子，项目提供了专项一致性测试程序 `tests/task1_operator_consistency.cpp`。该测试重点验证以下内容：

- 默认参数语义
- `nfft` 与输出形状行为
- `ambgfun` 的不同 `cut` 分支
- `ca_cfar` 的 1D/2D 支持
- GPU/CPU 两个版本的基本一致性

在本地真实开发环境中的一次运行结果如下：

```text
[PASS] pulse_compression
[PASS] pulse_doppler
[PASS] ca_cfar
[PASS] ambgfun
All task1 operator consistency checks passed.
```

该结果说明：

- 任务一核心算子已不再只是“主程序可运行”
- 而是已经形成了具备测试支撑的库级实现

### 7.4 性能分析

当前任务一已具备阶段耗时统计能力，GPU 与 CPU 主程序均会分别输出以下阶段耗时：

- `pulse_compression`
- `pulse_doppler`
- `ca_cfar+nms`
- `ambgfun`

从当前 CPU 版本一次实际运行结果看：

- `pulse_compression=7358 ms`
- `pulse_doppler=1037 ms`
- `ca_cfar+nms=0 ms`
- `ambgfun=22008 ms`

由此可以看出：

- CPU 版本可以作为误差评估基线
- 但在复杂处理环节，尤其是模糊函数分析阶段，计算开销明显较大
- GPU 版本的意义不仅在于功能迁移，更在于对高耗时信号处理环节提供加速基础

后续在正式提交材料中，可进一步结合 `tests/task1_comparison_report.md` 中的耗时统计结果，对 GPU 与 CPU 的性能收益进行更系统的量化展示。

## 8. 当前完成情况总结

截至目前，任务一已经具备以下成果：

1. GPU 版本核心算子库实现完成
2. CPU 版本核心算子库实现完成
3. GPU 与 CPU 主流程均可运行
4. GPU/CPU 对比脚本与报告已完成
5. 任务一核心算子一致性测试已完成
6. CPU 版本已满足算子库化调用要求

从比赛要求角度看，任务一当前已经具备：

- 完整的功能链路实现
- GPU/CPU 双版本对照
- 误差评估能力
- 阶段耗时统计能力
- 算子库化组织形式
- 可复现的测试与验证流程

## 9. 当前边界与后续说明

虽然任务一核心实现已经较为完整，但在正式总报告中仍建议明确说明以下边界：

1. 当前任务一输入数据仍来自 Python 基线脚本导出的 `.npy` 文件
2. 当前文档聚焦任务一，整个 `cusignal` 全库的接口完善与测试覆盖仍在继续推进

## 10. 可用于展示的成果文件

任务一当前可直接用于文档截图、答辩展示和结果说明的文件包括：

- GPU/CPU 结果对比报告：`tests/task1_comparison_report.md`
- GPU 可视化结果：`figs/task1_cpp_results.png`
- Python 基线可视化结果：`figs/task1_baseline_results.png`
- 任务一导出结果数据：`datas/task1/cpp_*` 与 `datas/task1/cpu_*`

这些文件已经能够支撑任务一在技术报告、演示材料和答辩环节中的结果说明与展示需求。
