## 开发环境

### 操作系统

- Ubuntu 22.04
- NVIDIA RTX 3060

### Conda 环境

```bash
conda create -n cusignal python=3.9
conda install -c rapidsai-nightly -c conda-forge -c nvidia cusignal python=3.9 cudatoolkit=11.7
```

## 当前开发进度

### 总体状态

- 任务一已经进入“主流程可运行 + 算子库化 + GPU/CPU 对账 + 一致性测试”的阶段。
- 任务二已经具备 GPU/CPU 双版本主程序、分模块算子实现和结果对比报告，但整体成熟度仍低于任务一。
- `RECORD.md` 现在作为偏正式提交的任务一技术说明。
- 本 `README.md` 作为内部开发记录、工程现状说明与后续推进备注。

### 任务一：雷达目标检测与多普勒分析算法

已完成：

- GPU 版本主程序 [task1_radar.cpp](apps/task1_radar.cpp)
- CPU 版本主程序 [task1_radar_cpu.cpp](apps/task1_radar_cpu.cpp)
- GPU 核心算子库：
  - [pulse_compression.cu](src/gpu/radartools/pulse_compression.cu)
  - [pulse_doppler.cu](src/gpu/radartools/pulse_doppler.cu)
  - [ca_cfar.cu](src/gpu/radartools/ca_cfar.cu)
  - [ambgfun.cu](src/gpu/radartools/ambgfun.cu)
- CPU 核心算子库：
  - [pulse_compression.cpp](src/cpu/radartools/pulse_compression.cpp)
  - [pulse_doppler.cpp](src/cpu/radartools/pulse_doppler.cpp)
  - [ca_cfar.cpp](src/cpu/radartools/ca_cfar.cpp)
  - [ambgfun.cpp](src/cpu/radartools/ambgfun.cpp)
- GPU/CPU 对比测试脚本：
  - [task1_compare_report.py](tests/task1_compare_report.py)
- 任务一对比报告：
  - [task1_comparison_report.md](tests/task1_comparison_report.md)
- 任务一算子一致性测试：
  - [task1_operator_consistency.cpp](tests/task1_operator_consistency.cpp)

当前验证情况：

- 任务一 GPU 主程序在本地 `cusignal` 环境下可正常运行
- 任务一 CPU 主程序可正常运行
- 任务一应用层已经统一为仅引用 `include/cusignal/gpu/*`、`include/cusignal/cpu/*` 和 `include/cusignal/core/*`
- `task1_operator_consistency` 在本地环境中已通过全部检查：

```text
[PASS] pulse_compression
[PASS] pulse_doppler
[PASS] ca_cfar
[PASS] ambgfun
All task1 operator consistency checks passed.
```

当前判断：

- 任务一已经是当前项目最成熟的部分
- 已经具备比较清晰的比赛展示价值
- 仍需继续把一些说明材料整理成最终提交格式

### 任务一收尾清单

以下清单用于判断任务一何时可以正式视为“收尾完成”。建议后续按优先级逐项核对。

#### 必须完成

- 在本地 `cusignal` 环境中重新完整运行一次 GPU 主程序：
  - `build/task1_radar`
- 在本地 `cusignal` 环境中重新完整运行一次 CPU 主程序：
  - `build/task1_radar_cpu`
- 重新运行任务一 GPU/CPU 对比脚本并确认报告更新：
  - `tests/task1_compare_report.py`
  - `tests/task1_comparison_report.md`
- 重新运行任务一算子一致性测试并保留通过结果：
  - `build/task1_operator_consistency`
- 核对 `datas/task1/` 下 GPU/CPU 导出结果是否均为最新版本
- 最终确认任务一 4 个核心算子在当前提交版本中保持可编译、可运行：
  - `pulse_compression`
  - `pulse_doppler`
  - `ca_cfar`
  - `ambgfun`

#### 建议完成

- 将任务一主程序的关键运行截图整理进正式文档材料
- 将任务一 RMSE、目标检测结果、耗时统计整理成固定表格
- 再检查一次任务一所用算子与原 `cusignal` 接口的说明文字，确保文档表述和当前代码一致
- 确认 `RECORD.md` 中引用的结果数据、测试结论和当前实际运行结果一致
- 检查 `figs/task1_cpp_results.png` 与 `figs/task1_baseline_results.png` 是否需要更新为最新截图

#### 可选优化

- 增加更多任务一边界输入测试，例如更小尺寸输入、异常 `nfft`、不同窗参数
- 对 `ca_cfar` 2D 分支和 `ambgfun` 的不同 `cut` 分支再做更系统的专项测试
- 在正式提交材料中补充任务一 GPU/CPU 性能对比图表
- 进一步减少任务一对 Python 基线导出数据的依赖，向更完整的 C++ 侧闭环推进

### 任务二：多域特征提取定位算法

当前状态：

- 已有 GPU 主程序 [task2_feature.cpp](apps/task2_feature.cpp)
- 已有 CPU 主程序 [task2_feature_cpu.cpp](apps/task2_feature_cpu.cpp)
- 任务二 CPU/GPU 都已经具备对应算子实现与导出流程
- 已新增任务二对比脚本 [task2_compare_report.py](tests/task2_compare_report.py)
- 已新增任务二报告 [task2_comparison_report.md](tests/task2_comparison_report.md)
- 任务二应用层也已切换为只引用 `cusignal/gpu/*`、`cusignal/cpu/*` 与 `cusignal/core/*`

目前主要短板：

- GPU 版本在当前环境中仍可能受 CUDA/显存条件影响，尚未稳定完成本地闭环验证
- 任务二还缺少类似任务一的单算子一致性测试
- 文档对最新目录分层的说明还需要继续完善

## 当前命名空间约定

为了区分 CPU 与 GPU 两套实现，当前工程采用以下命名空间规则：

- GPU 版本：`cusignal::gpu::*`
- CPU 版本：`cusignal::cpu::*`

例如任务一：

- GPU: `cusignal::gpu::radartools::*`
- CPU: `cusignal::cpu::radartools::*`

## 当前应用层引用约定

当前 `apps/` 与 `tests/` 层统一遵循以下规则：

- GPU 应用只包含 `include/cusignal/gpu/*` 与 `include/cusignal/core/*`
- CPU 应用只包含 `include/cusignal/cpu/*` 与 `include/cusignal/core/*`
- 不再使用 `include/cusignal/` 根目录下的旧兼容头文件

这意味着工程头文件结构已经稳定收敛为三层：

- `include/cusignal/core/`
- `include/cusignal/cpu/`
- `include/cusignal/gpu/`

## 近期完成的关键调整

### 1. CPU 算子库化

根据比赛方新增要求，任务一 CPU 版本不再在主程序中直接手写处理逻辑，而是改成调用 CPU 算子库。

新增文件：

- [host_array.h](include/cusignal/core/host_array.h)
- [radartools_cpu.h](include/cusignal/cpu/radartools_cpu.h)
- [waveforms_cpu.h](include/cusignal/cpu/waveforms_cpu.h)
- [bsplines_cpu.h](include/cusignal/cpu/bsplines_cpu.h)
- [src/cpu](src/cpu)

### 2. GPU/CPU 命名空间区分

已将 GPU 侧模块统一迁移到 `cusignal::gpu` 命名空间，避免与 CPU 算子库混淆。

### 3. 任务一接口对齐修正

围绕任务一所用算子，已经针对以下问题做过修正：

- `pulse_compression` 的 `nfft` 与窗参数行为
- `pulse_doppler` 的默认窗行为与窗输入方式
- `ca_cfar` 的默认参数与 2D 支持
- `ambgfun` 的输出语义与 `cut` 分支支持

## 当前待办方向

### 高优先级

- 把任务一现有结果进一步整理成最终提交用材料
- 继续完善任务二接口对齐说明与专项测试
- 为任务二建立类似任务一的一致性验证链路

### 中优先级

- 继续检查其他模块与原 `cusignal` 接口的一致性
- 增加更多模块级测试
- 进一步改善错误处理与异常提示

## 项目文件树

以下文件树反映当前仓库的主要结构，已去除 `.git` 和 `build` 下的大量构建中间文件：

```text
cusignal/
├── CMakeLists.txt
├── TASK.md
├── TODO.md
├── README.md
├── RECORD.md
├── task1_baseline.py
├── task2_baseline.py
├── plot_cpp_result.py
├── apps/
│   ├── task1_radar.cpp
│   ├── task1_radar_cpu.cpp
│   ├── task2_feature.cpp
│   └── task2_feature_cpu.cpp
├── datas/
│   ├── task1/
│   │   ├── data_echo_matrix.npy
│   │   ├── data_waveform.npy
│   │   ├── data_compressed_matrix.npy
│   │   ├── data_doppler_matrix.npy
│   │   ├── data_cfar_threshold.npy
│   │   ├── cpp_pc_profile_db.npy
│   │   ├── cpp_doppler_power_matrix.npy
│   │   ├── cpp_cfar_signal_db.npy
│   │   ├── cpp_cfar_thresh_db.npy
│   │   ├── cpp_target_doppler_bin.npy
│   │   ├── cpp_ambg_matrix.npy
│   │   ├── cpu_compressed_matrix.npy
│   │   ├── cpu_doppler_matrix.npy
│   │   ├── cpu_cfar_threshold.npy
│   │   ├── cpu_pc_profile_db.npy
│   │   ├── cpu_doppler_power_matrix.npy
│   │   ├── cpu_cfar_signal_db.npy
│   │   ├── cpu_cfar_thresh_db.npy
│   │   ├── cpu_target_doppler_bin.npy
│   │   └── cpu_ambg_matrix.npy
│   └── task2/
│       ├── data_*.npy
│       ├── cpp_*.npy
│       └── cpu_*.npy
├── docs/
│   ├── parameter_defaults_diff.md
│   └── parameter_defaults_diff.csv
├── figs/
│   ├── task1_baseline_results.png
│   ├── task1_cpp_results.png
│   └── task2_results.png
├── include/
│   └── cusignal/
│       ├── core/
│       │   ├── device_array.h
│       │   └── host_array.h
│       ├── cpu/
│       │   ├── bsplines_cpu.h
│       │   ├── correlate_cpu.h
│       │   ├── demod_cpu.h
│       │   ├── estimation_cpu.h
│       │   ├── filter_design_cpu.h
│       │   ├── filtering_cpu.h
│       │   ├── peak_finding_cpu.h
│       │   ├── radartools_cpu.h
│       │   ├── spectral_cpu.h
│       │   ├── waveforms_cpu.h
│       │   ├── wavelets_cpu.h
│       │   └── windows_cpu.h
│       ├── gpu/
│       │   ├── bsplines.h
│       │   ├── correlate.h
│       │   ├── demod.h
│       │   ├── estimation.h
│       │   ├── filter_design.h
│       │   ├── filtering.h
│       │   ├── peak_finding.h
│       │   ├── radartools.h
│       │   ├── spectral.h
│       │   ├── utility.h
│       │   ├── waveforms.h
│       │   ├── wavelets.h
│       │   └── windows.h
├── src/
│   ├── cpu/
│   │   ├── bsplines/
│   │   │   └── bsplines.cpp
│   │   ├── correlate/
│   │   │   └── correlate.cpp
│   │   ├── demod/
│   │   │   └── demod.cpp
│   │   ├── estimation/
│   │   │   └── kalmanfilter.cpp
│   │   ├── filter_design/
│   │   │   └── fir_filter_design.cpp
│   │   ├── filtering/
│   │   │   └── filtering.cpp
│   │   ├── peak_finding/
│   │   │   └── peak_finding.cpp
│   │   ├── radartools/
│   │   │   ├── ambgfun.cpp
│   │   │   ├── ca_cfar.cpp
│   │   │   ├── pulse_compression.cpp
│   │   │   └── pulse_doppler.cpp
│   │   ├── spectral/
│   │   │   └── spectral.cpp
│   │   ├── waveforms/
│   │   │   └── waveforms.cpp
│   │   ├── wavelets/
│   │   │   └── wavelets.cpp
│   │   └── windows/
│   │       └── windows.cpp
│   ├── gpu/
│   │   ├── bsplines/
│   │   │   └── bsplines.cu
│   │   ├── correlate/
│   │   │   └── correlate.cu
│   │   ├── demod/
│   │   │   └── demod.cu
│   │   ├── estimation/
│   │   │   └── kalmanfilter.cu
│   │   ├── filter_design/
│   │   │   └── fir_filter_design.cu
│   │   ├── filtering/
│   │   │   └── filtering.cu
│   │   ├── peak_finding/
│   │   │   └── peak_finding.cu
│   │   ├── radartools/
│   │   │   ├── ambgfun.cu
│   │   │   ├── ca_cfar.cu
│   │   │   ├── pulse_compression.cu
│   │   │   └── pulse_doppler.cu
│   │   ├── spectral/
│   │   │   └── spectral.cu
│   │   ├── utils/
│   │   │   └── utility.cu
│   │   ├── waveforms/
│   │   │   └── waveforms.cu
│   │   ├── wavelets/
│   │   │   └── wavelets.cu
│   │   └── windows/
│   │       └── windows.cu
├── tests/
│   ├── task1_compare_report.py
│   ├── task1_comparison_report.md
│   ├── task1_operator_consistency.cpp
│   ├── task2_compare_report.py
│   └── task2_comparison_report.md
└── third_party/
    ├── cnpy/
    │   ├── cnpy.cpp
    │   └── cnpy.h
    └── matplotlib-cpp/
        └── matplotlibcpp.h
```

## 备注

- 目前 `README.md` 只记录当前工程状态，不作为最终正式提交文档。
- 当前工程的应用层头文件引用、源码目录分层和文件树已按最终整理方案刷新。
- 最终提交版本的任务一说明请以 [RECORD.md](RECORD.md) 为准。
