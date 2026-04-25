## 开发环境

### 操作系统

- Ubuntu 2.20400000e+01
- NVIDIA RTX 3060

### Conda 环境

```bash
conda create -n cusignal python=3.90000000e+00
conda install -c rapidsai-nightly -c conda-forge -c nvidia cusignal python=3.90000000e+00 cudatoolkit=1.17000000e+01
```

## 提交前清理

- 预览将要删除的生成物：
  - `bash scripts/prepare_submission.sh --dry-run`
- 正式执行清理：
  - `bash scripts/prepare_submission.sh`
- 当前脚本会清理：
  - `build/`
  - `__pycache__/`、`.pytest_cache/`、`.mypy_cache/`、`.ruff_cache/`
  - `*.pyc`、`*.tmp`、`.DS_Store` 等临时文件
- 脚本不会删除源码、文档、测试报告和 `datas/` 中的结果文件。

## 当前项目进度

### 总体判断

- 任务一已经进入“核心算子成熟、GPU版与CPU版对账完整、具备展示价值”的阶段。
- 任务二已经进入“主链路完成、任务所需算子核心开发完成、需要最终环境回归与文档固化”的阶段。
- 当前代码开发需额外遵守一条比赛硬约束：绝对禁止使用 `thrust` 库。
- `RECORD.md` 现作为正式技术报告底稿。
- 本 `README.md` 继续作为内部开发记录、现状说明与收尾参照。

### 任务一现状

已具备：

- GPU 主程序：`apps/task1_radar_gpu.cpp`
- CPU 主程序：`apps/task1_radar_cpu.cpp`
- GPU 核心算子：
  - `src/gpu/radartools/pulse_compression.cu`
  - `src/gpu/radartools/pulse_doppler.cu`
  - `src/gpu/radartools/ca_cfar.cu`
  - `src/gpu/radartools/ambgfun.cu`
- CPU 核心算子：
  - `src/cpu/radartools/pulse_compression.cpp`
  - `src/cpu/radartools/pulse_doppler.cpp`
  - `src/cpu/radartools/ca_cfar.cpp`
  - `src/cpu/radartools/ambgfun.cpp`
- 对比脚本与报告：
  - `tests/task1_compare_report.py`
  - `tests/task1_comparison_report.md`
- 算子一致性测试：
  - `tests/task1_operator_consistency.cpp`

当前结论：

- 任务一是当前项目完成度最高的部分。
- 核心 `radartools` 算子整体开发正确性较好。
- GPU版与CPU版检测结果一致，RMSE 指标较低。
- 当前通过读取 Python 导出的 `.npy` 数据作为输入与黄金结果对账数据，这一方案可满足现阶段比赛验证需要。
- 如果后续希望增强工程独立性，再继续补纯 C++ 信号模拟闭环即可，但这不是当前任务一能否交付的硬性阻塞项。

### 任务二现状

已具备：

- GPU 主程序：`apps/task2_feature_gpu.cpp`
- CPU 主程序：`apps/task2_feature_cpu.cpp`
- GPU版与CPU版主要模块：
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
  - `tests/task2_compare_report.py`
  - `tests/task2_comparison_report.md`
- 模块一致性测试程序：
  - `tests/task2_operator_consistency.cpp`

当前结论：

- 任务二主任务链已经贯通。
- GPU版与CPU版双版本都具备中间结果导出与对比分析能力。
- 从 `TASK.md` 步骤覆盖看，任务二已经满足“波形生成、滤波去噪、B 样条平滑、多域特征提取、峰值定位、卡尔曼参数估计”六个环节。
- 若以 `TASK.md` 主链路所需算子为范围，任务二当前可视为核心开发完成，已经进入最终回归验证与技术文档整理阶段。
- 近期已经完成多轮接口收紧，重点包括：
  - `waveforms`：`chirp` 多方法、`linspace(endpoint)`、异常输入检查
  - `filter_design`：`firwin(width)`、字符串 `pass_zero`、`firwin2(nfreqs/type)` 约束、`kaiser:beta`
  - `filtering`：`resample(window)`、`resample(t)` 时间轴公式、窗口别名、`kaiser:beta`、`firfilter/hilbert/detrend/resample/upfirdn/resample_poly/sosfilt` 的 ND `axis` 批处理支持，以及 `lfilter_zi/firfilter2/decimate/hilbert2/sosfilt/channelize_poly` 扩展接口
  - `demod`：`fm_demod` 已支持 ND 复信号沿指定 axis 做相位差分
  - `correlate`：`method=auto/direct/fft`、CPU FFT 路径、GPU cuFFT 路径、`correlate` 任意 N 维输入语义、`correlate2d(boundary=fill/symm/wrap)`
  - `spectral`：更多窗口类型、`boundary=zeros/none/constant`、`istft(boundary=true/false)`、`csd(average=mean/median)`、`spectrogram(mode=psd/magnitude/angle/phase/complex)`、`detrend=constant/linear/none`、`spectrogram/stft/csd` 的 ND 批处理支持以及 `istft` 的多维批处理重构支持
  - `wavelets`：`morlet/cwt/qmoflet` 已稳定可用，`cwtlet` 也已补为可调用实现并接入一致性测试
  - `peak_finding`：`argrelextrema/argrelmin/argrelmax` 已支持 ND `axis`，并以 `[num_extrema, ndim]` 返回坐标矩阵
  - `estimation`：`KalmanFilter` 单目标紧凑 shape 优先、默认 `B` 路径、异常显式抛出
- 最近一轮又完成了两项关键收尾：
  - `spectral::spectrogram(mode="phase")` 与 `spectral::csd` 的一致性修复，解决了“相位矩阵不一致”、不同长度输入下 `csd` 不稳定等问题
  - GPU公开接口、应用层和测试层全面移除 `thrust` 依赖，统一改为项目自有 `cusignal::core::Complex64`
- 本轮又按官方 `Q&A.md` 的比赛口径继续收紧了两项实现：
  - 任务二第 `5/6` 步已改为“多域特征先融合，再统一进行峰值检测和 Kalman 参数估计”：主链路会融合 `correlate`、`fm_demod`、`spectrogram`、`cwt` 四类特征，导出 `*_fused_feature.npy`，并使用融合特征峰值位置生成 Kalman 观测序列
  - 任务一GPU版与CPU版主程序，以及 `tests/task1_compare_report.py`，已补充“相对误差”指标，便于贴合官方对任务一精度对比的最新口径
- 本轮又补齐了附录算子中的 `filtering::sosfilt`、`filtering::channelize_poly` 与扩展小波 `wavelets::cwtlet`，并补充了对应的一致性测试与异常输入校验。
- 本轮继续收紧了几项次级接口语义：
  - `filtering::upfirdn` 已补入 `reflect/symmetric/wrap/edge/nearest/smooth/line` 及统计型 padding 模式
  - `filtering::resample_poly` 已补入多种 `padtype`
  - `filtering::detrend` 已补入 `bp` 分段去趋势语义
  - `spectral::istft` 已放宽到支持二维转置轴输入与三维批处理优先下的两种时频轴排列
- 本轮继续推进通用 `axis` 语义：
  - `demod::fm_demod` 已从 1D/2D 扩展为 ND 输入沿指定轴差分
  - `peak_finding::argrelextrema / argrelmin / argrelmax` 已从 1D/2D 扩展为 ND 输入，并对 ND 结果返回 `[num_extrema, ndim]` 坐标矩阵
- 本轮继续按官方 `Q&A.md` 收紧 `correlate`：
  - `correlate` 已支持相同 rank 的任意 N 维输入，覆盖 `full/same/valid` 输出几何
  - 一维路径保留CPU `FFT` 与GPU `cuFFT` 快路径，N 维路径优先采用直接相关与GPU、CPU语义回退路径保证正确性
- 本轮继续完善剩余边界：
  - `filtering::firfilter / firfilter2 / firfilter(zi) / hilbert / detrend / resample / upfirdn / resample_poly / sosfilt` 已从 2D `axis` 泛化为 ND 批处理语义
  - `filtering::sosfilt(zi)` 已支持 `[n_sections, 2]`、紧凑批状态以及 SciPy/cuSignal 风格 `[n_sections] + x_shape(axis->2)` 状态布局
  - `filtering::channelize_poly` 已收紧为 1D 输入、1D 原型滤波器、滤波器长度可被通道数整除且每通道不超过 32 taps 的原库常用约束
  - `spectral::spectrogram / stft / csd` 已从二维批处理优先泛化为保留非目标轴批维度的 ND 输出
  - `spectral::istft` 已从 2D/3D 常用路径进一步放宽到“任意批维 + 指定时频轴”的 CPU 语义重构
  - GPU公开入口对非一维的 `filtering` 与 `spectral` 扩展路径统一采用CPU语义回退，优先保证与CPU对照一致
- 当前剩余工作已从“继续补任务二必需算子”转为“最终环境回归、对比报告刷新、技术文档打磨”；后续若继续深挖，重点将转向更严格的次级接口语义与 GPU 原生化优化，而非主链缺算子。

### 继续审计结论

- 以 `TASK.md` 的任务二主链为边界，当前所需算子已经基本补齐，公共头文件、CPU/GPU 双版本实现、异常报错和一致性测试链路均已具备。
- 附录中此前明显缺失的 `filtering::sosfilt`、`filtering::channelize_poly` 与 `wavelets::cwtlet` 已完成补充实现，不再属于“未实现缺口”。
- 当前仍未与原 `cuSignal` 完全贴齐的部分，主要不是“有没有这个函数”，而是更细的接口语义：
  - 若干GPU多维、复杂分支仍优先走CPU语义回退路径，以保证语义一致，但原生GPU化程度还可继续提高
  - `spectral::istft` 当前已支持多维批处理重构，但GPU侧多维路径仍主要依赖CPU语义回退
  - `channelize_poly/cwtlet` 等附录扩展算子仍可在更多输入形状与冷门边界上继续向原库收紧
  - 上述接口中，本轮已优先补齐任务二最相关的常用组合；若继续深挖，主要剩余的是 GPU 原生化与更冷门的边界变体
  - `KalmanFilter` 当前优先服务任务二的单目标/小批量语义，若要完全向原库更广义批处理形态继续靠齐，仍有后续空间
- 因此，当前项目在“比赛任务完成度”层面已经较高；在“完整复刻原始 cuSignal 次级接口”层面，仍存在可继续收紧的边界。

### 当前硬约束

- 比赛要求下，项目代码绝对不允许使用 `thrust` 库。
- 当前 `include/src/apps/tests` 已完成一轮 `thrust` 清理，不再暴露 `thrust::complex<float>` 或 `thrust::sort`。
- GPU 复数接口当前统一使用 `include/cusignal/core/complex.h` 中的 `cusignal::core::Complex64`。

## 关键验证现状

### 任务一

- `task1_operator_consistency` 已有通过记录：

```text
[通过] pulse_compression
[通过] pulse_doppler
[通过] ca_cfar
[通过] ambgfun
任务一算子一致性检查全部通过。
```

- 任务一对比报告表明：
  - GPU版与CPU版检测目标数一致
  - 目标通道索引一致
  - 关键 RMSE 保持在较低水平

### 任务二

- 任务二对比报告显示GPU版与CPU版都可成功运行。
- 你最新环境下的 `task2_operator_consistency` 已完整通过：

```text
[通过] waveforms_and_windows
[通过] filtering_chain
[通过] feature_extractors
[通过] peak_finding_and_kalman
[通过] 2d_axis_support
[通过] invalid_argument_guards
任务二算子一致性检查全部通过。
```

- 当前对比结果中：
  - `peak_count`、`first_peak_index`、`cwt_shape`、`kalman_mean_hz` 已较好对齐
  - `target_signal`、`rx_signal`、`filtered_signal`、`smoothed_signal`、`cwt_abs_matrix` 也已较好对齐
  - `spectrogram_peak`、`demod_signal`、`estimated_freq`、`sxx_matrix` 在历史报告中仍存在可见差异，近期已经继续收紧 `spectrogram` 复数/相位模式与 `correlate` FFT 路径，最终应以最新复测报告为准
- 当前已有的任务二对比报告可直接支撑技术文档中的“功能完成情况、误差、耗时”章节：
  - GPU版与CPU版均已通过
  - `peak_count = 3`
  - `first_peak_index = 846`
  - `kalman_mean_hz` 基本一致
  - GPU版总耗时约 `6.99750000e+01 ms`
  - CPU版总耗时约 `7.19257000e+02 ms`
  - CPU版与GPU版总体耗时比约 `1.02790000e+01 倍`
- 最近一次开发侧编译验证已覆盖 `task2_operator_consistency`、`task2_feature_gpu`、`task2_feature_cpu`、`task1_operator_consistency`、`task1_radar_gpu` 与 `task1_radar_cpu`。
- 本地完整运行 `task2_operator_consistency` 仍可能受显存容量限制，最终通过记录建议以你的GPU环境为准。
- 最新一轮多维与 filtering 扩展支持已新增 `filtering / demod / spectral / peak_finding` 的 2D/ND `axis` 一致性测试用例，并覆盖 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2`；本地已完成编译，完整运行仍受当前显存限制。
- 本轮又新增了 `sosfilt / channelize_poly / cwtlet` 的一致性与异常路径测试；本地已完成编译，完整运行仍建议以你的 GPU 环境为准。
- 本轮再次完成 `task2_operator_consistency` 与全项目构建通过，并补充了 `upfirdn` 新模式、`resample_poly(padtype)`、`detrend(bp)`、`istft` 转置轴的测试覆盖。
- 本轮新增 `fm_demod` 与 `argrelextrema` 的 3D/ND 一致性测试，并已完成 `task2_operator_consistency` 目标编译通过。
- 本轮新增 `filtering::firfilter/resample` 与 `spectral::spectrogram/stft/csd` 的 3D/ND 一致性测试，并已完成 `task2_operator_consistency` 目标编译通过。
- 本轮新增 `spectral::istft` 的 4D 批维重构回归测试，并已完成 `task2_operator_consistency` 目标编译通过。
- `task2_feature_cpu` 已在 `build/` 目录成功运行，输出 `peak_count = 3`、首个特征点 `846`、频谱图 `65 x 30`。
- 本轮在 `build/` 目录重新运行了 `task1_radar_cpu` 与 `task2_feature_cpu`，两条 CPU 主链均成功运行。
- 本轮再次运行 `task1_radar_cpu` 与 `task2_feature_cpu`，两条 CPU 主链继续保持成功运行；完整 `task2_operator_consistency` 运行仍受当前容器显存限制，本机最新报错为 `CUDA Malloc Failed! Insufficient VRAM.`。
- 当前开发容器中GPU主链运行仍可能受显存限制影响，最近一次本地尝试 `task1_radar_gpu` 时出现“CUDA 显存申请失败、显存不足”的报错，因此GPU运行性记录仍建议以你的实际开发环境为准。
- 近期为保证一致性，GPU版 `spectrogram(mode="phase")` 与 `csd` 当前采用CPU语义回退；这会影响这两个扩展接口本身的GPU性能，但不影响任务二主程序当前使用的 `spectrogram(mode="psd")` 主链路性能。

## 本轮命名统一与收尾审查

- GPU 主程序可执行目标现已统一为 `task1_radar_gpu` 与 `task2_feature_gpu`，CPU 对照目标保持为 `task1_radar_cpu` 与 `task2_feature_cpu`。
- `CMakeLists.txt`、`tests/task1_compare_report.py`、`tests/task2_compare_report.py` 以及说明文档中的旧可执行名均已同步刷新，避免后续截图、命令示例与实际构建产物不一致。
- 目前最需要在最终提交前再次固化的内容，不再是大规模代码改造，而是基于你的目标 GPU 环境重新完成一次完整回归：两条 GPU 主链运行、三套一致性测试、三份对比/检验报告导出。
- 当前仍需注意的收尾事项主要有三类：一是目标 GPU 环境下的最终运行截图与表格固化；二是 `build/` 等生成目录在打包前重新清理；三是以最新目标名 `task1_radar_gpu`、`task2_feature_gpu` 为准刷新最终 Word/PDF 插图说明。

### 任务二完成度判断

- 如果以比赛任务链是否完成为标准，任务二已经完成核心开发，可以开始撰写技术文档。
- 如果以“是否完整复刻原始 cuSignal 全部模块级次级接口”作为标准，任务二仍可继续做附加扩展，例如更冷门的 `istft` 轴排列细节、更多边界/模式组合，以及 GPU 多维路径的原生化优化。
- 如果以“是否具备展示、答辩、写报告基础”作为标准，任务二已经具备。

## 后续收尾与补齐缺口

以下清单按照优先级整理，建议后续直接按此顺序推进。

### 高优先级

- 在你的GPU环境中重新运行任务二主程序、CPU对照程序和对比脚本，刷新 `tests/task2_comparison_report.md`。
- 在你的开发环境中重新运行 `tests/task2_operator_consistency.cpp`，补一份完整通过记录。
- 重点确认新增 `2d_axis_support` 中的 3D/ND 扩展一致性测试在你的GPU环境通过。
- 基于最新 `tests/task2_comparison_report.md` 重新筛选任务二文档中的关键截图与表格。
- 在 `RECORD.md` 中继续固化任务二最终性能表、误差表和一致性测试通过记录。

### 中优先级

- 如比赛时间允许，继续扩展非任务必需的完整 cuSignal 次级语义，重点是更冷门的 `istft` 轴排列细节、更多边界模式组合，以及 GPU 多维路径的原生 kernel/cuFFT batch 化。
- 继续核对 `channelize_poly/cwtlet` 与原 Python 版 `cuSignal` 在更多输入维度和多相/小波细节上的次级语义差异，避免文档中对齐表述过满。
- 继续核对 `upfirdn/resample_poly/detrend/istft` 与原库在冷门边界分支上的完全一致性，尤其是 `istft` 更广义轴排列和非主链 pad/boundary 变体。
- 继续关注 `filtering / spectral` 模块的GPU多维原生化；当前CPU语义和GPU回退路径已覆盖任务二相关 ND 批处理路径。
- 继续核对GPU版与CPU版对未知窗口名、非法模式参数的报错语义，避免文档描述与实际行为不一致。
- 在技术文档中明确说明 `KalmanFilter` 单目标标量场景 GPU 不占优的原因，避免将该阶段耗时误读为实现问题。
- 重新核对所有对外头文件中的注释，避免“100% 对齐”这类表述超过当前代码真实能力。

### 低优先级

- 将任务一、任务二的关键结果截图和表格进一步整理成最终提交材料可直接复用的版本。
- 对 `docs/parameter_defaults_diff.md` 与当前代码现状再做一次同步。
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
│   ├── task1_radar_gpu.cpp
│   ├── task1_radar_cpu.cpp
│   ├── task2_feature_gpu.cpp
│   └── task2_feature_cpu.cpp
├── datas/
│   ├── task1/
│   │   ├── data_*.npy
│   │   ├── gpu_*.npy
│   │   └── cpu_*.npy
│   └── task2/
│       ├── data_*.npy
│       ├── gpu_*.npy
│       └── cpu_*.npy
├── docs/
│   ├── parameter_defaults_diff.csv
│   └── parameter_defaults_diff.md
├── figs/
│   ├── task1_baseline_results.png
│   ├── task1_gpu_results.png
│   ├── task1_cpu_results.png
│   ├── task2_gpu_results.png
│   └── task2_cpu_results.png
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
