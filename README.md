## 开发环境

### 操作系统

- Ubuntu 22.04
- NVIDIA RTX 3060

### Conda 环境

```bash
conda create -n cusignal python=3.9
conda install -c rapidsai-nightly -c conda-forge -c nvidia cusignal python=3.9 cudatoolkit=11.7
```

## 当前项目进度

### 总体判断

- 任务一已经进入“核心算子成熟、GPU/CPU 对账完整、具备展示价值”的阶段。
- 任务二已经进入“主链路跑通、GPU/CPU 双版本具备、需继续收紧接口与精度”的阶段。
- `RECORD.md` 现作为正式技术报告底稿。
- 本 `README.md` 继续作为内部开发记录、现状说明与收尾参照。

### 任务一现状

已具备：

- GPU 主程序：[`apps/task1_radar.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/apps/task1_radar.cpp)
- CPU 主程序：[`apps/task1_radar_cpu.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/apps/task1_radar_cpu.cpp)
- GPU 核心算子：
  - [`src/gpu/radartools/pulse_compression.cu`](/home/lancegan/Datas/Codes/Python/cusignal/src/gpu/radartools/pulse_compression.cu)
  - [`src/gpu/radartools/pulse_doppler.cu`](/home/lancegan/Datas/Codes/Python/cusignal/src/gpu/radartools/pulse_doppler.cu)
  - [`src/gpu/radartools/ca_cfar.cu`](/home/lancegan/Datas/Codes/Python/cusignal/src/gpu/radartools/ca_cfar.cu)
  - [`src/gpu/radartools/ambgfun.cu`](/home/lancegan/Datas/Codes/Python/cusignal/src/gpu/radartools/ambgfun.cu)
- CPU 核心算子：
  - [`src/cpu/radartools/pulse_compression.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/src/cpu/radartools/pulse_compression.cpp)
  - [`src/cpu/radartools/pulse_doppler.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/src/cpu/radartools/pulse_doppler.cpp)
  - [`src/cpu/radartools/ca_cfar.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/src/cpu/radartools/ca_cfar.cpp)
  - [`src/cpu/radartools/ambgfun.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/src/cpu/radartools/ambgfun.cpp)
- 对比脚本与报告：
  - [`tests/task1_compare_report.py`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task1_compare_report.py)
  - [`tests/task1_comparison_report.md`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task1_comparison_report.md)
- 算子一致性测试：
  - [`tests/task1_operator_consistency.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task1_operator_consistency.cpp)

当前结论：

- 任务一是当前项目完成度最高的部分。
- 核心 `radartools` 算子整体开发正确性较好。
- GPU/CPU 检测结果一致，RMSE 指标较低。
- 仍未完全满足 `TASK.md` 中“接收信号模拟”这一条的 C++ 独立闭环要求，当前主程序仍依赖 Python 导出的 `.npy` 基线数据。

### 任务二现状

已具备：

- GPU 主程序：[`apps/task2_feature.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/apps/task2_feature.cpp)
- CPU 主程序：[`apps/task2_feature_cpu.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/apps/task2_feature_cpu.cpp)
- GPU/CPU 主要模块：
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
- 对比脚本与报告：
  - [`tests/task2_compare_report.py`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_compare_report.py)
  - [`tests/task2_comparison_report.md`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_comparison_report.md)
- 模块一致性测试程序：
  - [`tests/task2_operator_consistency.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_operator_consistency.cpp)

当前结论：

- 任务二主任务链已经贯通。
- GPU/CPU 双版本都具备中间结果导出与对比分析能力。
- 从 `TASK.md` 步骤覆盖看，任务二已经基本齐全。
- 仍需继续收紧 GPU 版本算子的接口语义与数值一致性，尤其是 `waveforms`、`filter_design`、`filtering`、`correlate`、`spectral`、`estimation` 这些模块。

## 关键验证现状

### 任务一

- `task1_operator_consistency` 已有通过记录：

```text
[PASS] pulse_compression
[PASS] pulse_doppler
[PASS] ca_cfar
[PASS] ambgfun
All task1 operator consistency checks passed.
```

- 任务一对比报告表明：
  - GPU/CPU 检测目标数一致
  - 目标通道索引一致
  - 关键 RMSE 保持在较低水平

### 任务二

- 任务二对比报告显示 GPU/CPU 都可成功运行。
- 当前对比结果中：
  - `peak_count`、`first_peak_index`、`cwt_shape`、`kalman_mean_hz` 已较好对齐
  - `spectrogram_peak`、`demod_signal`、`estimated_freq`、`sxx_matrix` 仍存在可见差异

## 后续收尾与补齐缺口

以下清单按照优先级整理，建议后续直接按此顺序推进。

### 高优先级

- 任务一补上“接收信号模拟”C++ 独立闭环，减少对 [`task1_baseline.py`](/home/lancegan/Datas/Codes/Python/cusignal/task1_baseline.py) 和 `datas/task1/data_*.npy` 的依赖。
- 继续收紧任务二 GPU 算子的数值一致性，优先处理：
  - `spectral`
  - `demod`
  - `estimation`
- 修正“接口声明已提供、但实现未真正支持”的公共模块参数，优先处理：
  - `waveforms::linspace` 的 `endpoint`
  - `waveforms::chirp` 的 `method`
  - `filter_design::firwin` 的 `width`
  - `filtering::resample` 的 `window`
  - `correlate::correlate` 的 `method`
- 为任务二把 [`tests/task2_operator_consistency.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_operator_consistency.cpp) 纳入固定回归流程，并补一轮实际运行记录。

### 中优先级

- 补齐 GPU `waveforms` 异常输入检查，使其与 CPU 侧行为一致：
  - 非法 `num`
  - 非法 `duty`
  - 非法 `width`
  - 非法 `idx`
- 检查并统一 GPU/CPU 对未知窗口名、非法模式参数的报错语义，避免静默降级。
- 为任务二的 `spectral / filtering / estimation` 增加边界参数测试与异常输入测试。
- 重新核对所有对外头文件中的注释，避免“100% 对齐”这类表述超过当前代码真实能力。

### 低优先级

- 将任务一、任务二的关键结果截图和表格进一步整理成最终提交材料可直接复用的版本。
- 对 [`docs/parameter_defaults_diff.md`](/home/lancegan/Datas/Codes/Python/cusignal/docs/parameter_defaults_diff.md) 与当前代码现状再做一次同步。
- 视比赛时间决定是否继续扩展附加分模块与更广泛的接口覆盖。

## 当前应用层与命名空间约定

当前 `apps/` 与 `tests/` 层统一遵循以下规则：

- GPU 应用只引用 `include/cusignal/gpu/*` 与 `include/cusignal/core/*`
- CPU 应用只引用 `include/cusignal/cpu/*` 与 `include/cusignal/core/*`
- 不再使用 `include/cusignal/` 根目录下的旧兼容头文件

当前命名空间统一为：

- GPU：`cusignal::gpu::*`
- CPU：`cusignal::cpu::*`

## 项目文件树

以下文件树反映当前仓库主要结构，已省略 `build/` 中构建产物细节：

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
│   │   ├── data_*.npy
│   │   ├── cpp_*.npy
│   │   └── cpu_*.npy
│   └── task2/
│       ├── data_*.npy
│       ├── cpp_*.npy
│       ├── gpu_*.npy
│       └── cpu_*.npy
├── docs/
│   ├── parameter_defaults_diff.csv
│   └── parameter_defaults_diff.md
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
│       └── gpu/
│           ├── bsplines.h
│           ├── correlate.h
│           ├── demod.h
│           ├── estimation.h
│           ├── filter_design.h
│           ├── filtering.h
│           ├── peak_finding.h
│           ├── radartools.h
│           ├── spectral.h
│           ├── utility.h
│           ├── waveforms.h
│           ├── wavelets.h
│           └── windows.h
├── src/
│   ├── cpu/
│   │   ├── bsplines/
│   │   ├── correlate/
│   │   ├── demod/
│   │   ├── estimation/
│   │   ├── filter_design/
│   │   ├── filtering/
│   │   ├── peak_finding/
│   │   ├── radartools/
│   │   ├── spectral/
│   │   ├── waveforms/
│   │   ├── wavelets/
│   │   └── windows/
│   └── gpu/
│       ├── bsplines/
│       ├── correlate/
│       ├── demod/
│       ├── estimation/
│       ├── filter_design/
│       ├── filtering/
│       ├── peak_finding/
│       ├── radartools/
│       ├── spectral/
│       ├── utils/
│       ├── waveforms/
│       ├── wavelets/
│       └── windows/
├── tests/
│   ├── task1_compare_report.py
│   ├── task1_comparison_report.md
│   ├── task1_operator_consistency.cpp
│   ├── task2_compare_report.py
│   ├── task2_comparison_report.md
│   └── task2_operator_consistency.cpp
└── third_party/
    ├── cnpy/
    └── matplotlib-cpp/
```

## 备注

- `RECORD.md` 现在已经更新为覆盖任务一和任务二的正式技术报告底稿。
- 当前 `README.md` 重点记录的是工程现状和后续缺口，不直接作为最终提交文档。
