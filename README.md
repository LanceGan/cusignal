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
- 任务二已经进入“主链路完成、任务所需算子核心开发完成、需要最终环境回归与文档固化”的阶段。
- 当前代码开发需额外遵守一条比赛硬约束：绝对禁止使用 `thrust` 库。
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
- 当前通过读取 Python 导出的 `.npy` 数据作为输入与黄金结果对账数据，这一方案可满足现阶段比赛验证需要。
- 如果后续希望增强工程独立性，再继续补纯 C++ 信号模拟闭环即可，但这不是当前任务一能否交付的硬性阻塞项。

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
- 从 `TASK.md` 步骤覆盖看，任务二已经满足“波形生成、滤波去噪、B 样条平滑、多域特征提取、峰值定位、Kalman 参数估计”六个环节。
- 若以 `TASK.md` 主链路所需算子为范围，任务二当前可视为核心开发完成，已经进入最终回归验证与技术文档整理阶段。
- 近期已经完成多轮接口收紧，重点包括：
  - `waveforms`：`chirp` 多方法、`linspace(endpoint)`、异常输入检查
  - `filter_design`：`firwin(width)`、字符串 `pass_zero`、`firwin2(nfreqs/type)` 约束、`kaiser:beta`
  - `filtering`：`resample(window)`、`resample(t)` 时间轴公式、窗口别名、`kaiser:beta`、`firfilter/hilbert/detrend/resample` 的 2D/axis 支持，以及 `lfilter_zi/firfilter2/upfirdn/resample_poly/decimate/hilbert2` 扩展接口
  - `demod`：`fm_demod` 已支持 2D 复信号沿指定 axis 做相位差分
  - `correlate`：`method=auto/direct/fft`、CPU FFT 路径、GPU cuFFT 路径、`correlate2d(boundary=fill/symm/wrap)`
  - `spectral`：更多窗口类型、`boundary=zeros/none/constant`、`istft(boundary=true/false)`、`csd(average=mean/median)`、`spectrogram(mode=psd/magnitude/angle/phase/complex)`、`detrend=constant/linear/none`、`spectrogram/stft/csd/istft` 的 2D 批处理支持
  - `peak_finding`：`argrelextrema/argrelmin/argrelmax` 已支持 2D/axis，并以 `[num_extrema, 2]` 返回二维坐标
  - `estimation`：`KalmanFilter` 单目标紧凑 shape 优先、默认 `B` 路径、异常显式抛出
- 最近一轮又完成了两项关键收尾：
  - `spectral::spectrogram(mode="phase")` 与 `spectral::csd` 的一致性修复，解决了 `phase matrix mismatch`、不同长度输入下 `csd` 不稳定等问题
  - GPU 公开接口、应用层和测试层全面移除 `thrust` 依赖，统一改为项目自有 `cusignal::core::Complex64`
- 当前剩余工作已从“继续补任务二必需算子”转为“最终环境回归、对比报告刷新、技术文档打磨”；未进入任务二主链的 `sosfilt/channelize_poly` 暂不伪实现，后续若作为加分项扩展，应先严格核对原 cuSignal 接口签名。

### 当前硬约束

- 比赛要求下，项目代码绝对不允许使用 `thrust` 库。
- 当前 `include/src/apps/tests` 已完成一轮 `thrust` 清理，不再暴露 `thrust::complex<float>` 或 `thrust::sort`。
- GPU 复数接口当前统一使用 [`include/cusignal/core/complex.h`](/home/lancegan/Datas/Codes/Python/cusignal/include/cusignal/core/complex.h) 中的 `cusignal::core::Complex64`。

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
- 你最新环境下的 `task2_operator_consistency` 已完整通过：

```text
[PASS] waveforms_and_windows
[PASS] filtering_chain
[PASS] feature_extractors
[PASS] peak_finding_and_kalman
[PASS] 2d_axis_support
[PASS] invalid_argument_guards
All task2 operator consistency checks passed.
```

- 当前对比结果中：
  - `peak_count`、`first_peak_index`、`cwt_shape`、`kalman_mean_hz` 已较好对齐
  - `target_signal`、`rx_signal`、`filtered_signal`、`smoothed_signal`、`cwt_abs_matrix` 也已较好对齐
  - `spectrogram_peak`、`demod_signal`、`estimated_freq`、`sxx_matrix` 在历史报告中仍存在可见差异，近期已经继续收紧 `spectrogram` 复数/相位模式与 `correlate` FFT 路径，最终应以最新复测报告为准
- 当前已有的任务二对比报告可直接支撑技术文档中的“功能完成情况、误差、耗时”章节：
  - GPU/CPU 均 `passed`
  - `peak_count = 3`
  - `first_peak_index = 846`
  - `kalman_mean_hz` 基本一致
  - GPU 总耗时约 `69.975 ms`
  - CPU 总耗时约 `719.257 ms`
  - GPU/CPU 总体加速比约 `10.279x`
- 最近一次开发侧编译验证已覆盖 `task2_operator_consistency`、`task2_feature`、`task2_feature_cpu`、`task1_operator_consistency`、`task1_radar` 与 `task1_radar_cpu`。
- 本地完整运行 `task2_operator_consistency` 仍可能受显存容量限制，最终通过记录建议以你的 GPU 环境为准。
- 最新一轮二维与 filtering 扩展支持已新增 `filtering / demod / spectral / peak_finding` 的 2D/axis 一致性测试用例，并覆盖 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2`；本地已完成编译，完整运行仍受当前显存限制。
- `task2_feature_cpu` 已在 `build/` 目录成功运行，输出 `peak_count = 3`、首个特征点 `846`、频谱图 `65 x 30`。
- 近期为保证一致性，GPU 版 `spectrogram(mode="phase")` 与 `csd` 当前采用 CPU 语义 fallback；这会影响这两个扩展接口本身的 GPU 性能，但不影响任务二主程序当前使用的 `spectrogram(mode="psd")` 主链路性能。

### 任务二完成度判断

- 如果以比赛任务链是否完成为标准，任务二已经完成核心开发，可以开始撰写技术文档。
- 如果以“是否完整复刻原始 cuSignal 全部模块级次级接口”作为标准，任务二仍可继续做附加扩展，例如完整 ND `axis` 语义、`sosfilt/channelize_poly` 等未进入任务二主链的附加 filtering 算子，以及 GPU 二维路径的原生化优化。
- 如果以“是否具备展示、答辩、写报告基础”作为标准，任务二已经具备。

## 后续收尾与补齐缺口

以下清单按照优先级整理，建议后续直接按此顺序推进。

### 高优先级

- 在你的 GPU 环境中重新运行任务二主程序、CPU 对照程序和对比脚本，刷新 [`tests/task2_comparison_report.md`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_comparison_report.md)。
- 在你的开发环境中重新运行 [`tests/task2_operator_consistency.cpp`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_operator_consistency.cpp)，补一份完整通过记录。
- 重点确认新增 `2d_axis_support` 一致性测试在你的 GPU 环境通过。
- 基于最新 [`tests/task2_comparison_report.md`](/home/lancegan/Datas/Codes/Python/cusignal/tests/task2_comparison_report.md) 重新筛选任务二文档中的关键截图与表格。
- 在 `RECORD.md` 中继续固化任务二最终性能表、误差表和一致性测试通过记录。

### 中优先级

- 如比赛时间允许，继续扩展非任务必需的完整 cuSignal 次级语义，重点是完整 ND `axis` 兼容、更多边界模式组合，以及 GPU 二维路径的原生 kernel/cuFFT batch 化。
- 继续核对 GPU/CPU 对未知窗口名、非法模式参数的报错语义，避免文档描述与实际行为不一致。
- 在技术文档中明确说明 `KalmanFilter` 单目标标量场景 GPU 不占优的原因，避免将该阶段耗时误读为实现问题。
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
