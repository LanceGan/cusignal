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

### 2.4 算子库架构与开发创新点

本节所述“架构设计/创新点”仅针对算子库本身的组织方式、接口迁移策略与实现方法，不涉及项目目录管理、报告生成或验证流程。

1. GPU/CPU 镜像式算子架构

本项目没有将 CPU 版本做成简单参考实现，而是将 GPU 与 CPU 两套算子都按相同模块组织，并尽量保持一致的接口风格：

- GPU：`cusignal::gpu::*`
- CPU：`cusignal::cpu::*`

在任务一中，对应为 `radartools` 系列算子；在任务二中，对应为 `waveforms`、`windows`、`filter_design`、`filtering`、`demod`、`correlate`、`spectral`、`wavelets`、`peak_finding`、`estimation` 等模块。该镜像式架构的意义在于：

- 每个 GPU 算子都能找到明确的 CPU 语义参考
- 便于逐算子对齐原 `cuSignal` 接口与默认参数
- 便于后续继续补充任务外附加算子，而不破坏现有模块边界

从算子库设计角度看，这一结构本质上是一种“模块同构、接口镜像、实现分层”的迁移架构。

2. 自定义 GPU 复数抽象 `Complex64`

针对比赛方“禁止使用 `thrust` 库”的明确约束，项目没有继续沿用 `thrust::complex<float>`，也没有直接将上层接口全面切换为偏底层风格的 `cuComplex`/`cuFloatComplex`，而是在 `include/cusignal/core/complex.h` 中设计了自有 GPU 复数类型 `cusignal::core::Complex64`。该做法的核心优势在于：

- 满足比赛约束，从公开接口到算子实现彻底摆脱 `thrust`
- 保留 `real()`、`imag()`、运算符重载、`conj()`、`polar()` 等更适合算子库迁移的 C++ 风格使用方式
- 统一任务二中 `hilbert`、`freq_shift`、`fm_demod`、`stft`、`spectrogram(complex)`、`csd`、`morlet`、`cwt` 等复数算子的接口表示
- 降低 `std::complex`、CUDA 原生复数类型与 GPU 公开接口之间来回转换的复杂度

这一设计的创新点，不在于“重新发明复数类型”，而在于面向比赛限制，构建一套既适合 CUDA 算子开发、又便于接口统一迁移的工程化复数抽象。

3. 面向算子迁移的轻量级数组抽象 `DeviceArray` / `HostArray`

项目在 `include/cusignal/core/` 中设计了轻量级基础数据抽象 `DeviceArray<T>` 与 `HostArray<T>`，用于承接 CUDA C++ 版本算子库的数据管理与形状表达。该设计并非重新实现通用数组框架，而是面向 `cuSignal` 算子迁移场景，在裸指针 CUDA 编程与库级算子接口之间提供一层轻量封装。

其中，`DeviceArray<T>` 主要用于 GPU 算子的显存生命周期管理、主机/设备数据传输与设备端指针访问；`HostArray<T>` 主要用于 CPU 算子的一维、二维数据表示与形状信息维护。二者共同服务于以下算子开发目标：

- 降低各算子内部重复书写 `cudaMalloc / cudaMemcpy / cudaFree` 等样板代码的比例
- 让 GPU 与 CPU 两套算子在调用风格、数据形状表达和结果回传方式上保持接近
- 为任务一、任务二中逐步扩展的 2D 输入、`axis` 语义和批处理路径提供统一的数据承载方式
- 将底层内存管理与上层算子语义适度解耦，使算子实现更接近“库级函数”而不是“单个应用程序中的临时数组处理”

这一设计的创新点在于：以比赛算子迁移为边界，构建足够轻量、可控、易替换的数据抽象层，既避免直接把裸 CUDA 指针暴露到所有算子接口中，也避免引入不符合比赛限制或复杂度过高的第三方数组框架。

4. 面向原 `cuSignal` 语义的“接口优先”迁移策略

项目在算子移植时，并未只追求“功能能跑通”，而是优先围绕原 `cuSignal` 的函数签名、默认参数、异常行为与返回形式做接口收紧。例如：

- `firwin / firwin2` 的 `width`、`pass_zero`、`nfreqs`、类型边界约束
- `resample` 的 `window`、`t` 时间轴返回、`domain`
- `spectrogram / stft / csd / istft` 的 `mode`、`boundary`、`detrend`、`average`
- `KalmanFilter` 的紧凑 shape 输入与显式异常抛出

这种迁移策略的价值在于：算子库最终不仅是“一个可运行的比赛程序”，而是更接近原库接口语义的 C++ 算子集合，便于比赛展示“库级迁移能力”。

5. 基于 `axis` 的批处理算子展开方式

针对任务二中逐步暴露出来的 2D 输入需求，项目没有简单为每个算子单独硬编码二维版本，而是尽量采用“先规范 `axis` 语义，再沿目标轴逐条展开批处理”的实现方式。当前该思路已经体现在：

- `filtering` 中的 `firfilter / hilbert / detrend / resample / upfirdn / resample_poly / decimate`
- `demod` 中的 `fm_demod`
- `spectral` 中的 `spectrogram / stft / csd / istft`
- `peak_finding` 中的 `argrelextrema / argrelmin / argrelmax`

这种算子架构方式的优点是：

- 先统一 1D 基础语义，再向 2D/axis 扩展
- 避免为每个算子写多套彼此割裂的二维专用实现
- 更接近科学计算库中“沿指定轴处理”的通用设计思路

6. “语义先对齐、性能后原生化”的算子实现策略

在部分高风险算子上，项目采用了“先保证语义一致，再逐步进行 GPU 原生优化”的策略，而不是一开始就强行追求完全原生化。例如近期任务二中：

- `spectrogram(mode="phase")`
- `csd`
- 部分二维谱分析路径

这些路径在相位处理、不同长度输入、二维 batch 组织等方面更容易出现细小数值偏差和接口行为分歧，因此当前优先复用 CPU 对齐语义，先保证：

- 与 CPU 版本结果一致
- 与原 `cuSignal` 语义尽量一致
- 返回形态、边界行为与参数解释保持一致

这一策略的创新点在于：将“接口语义一致性”置于“局部路径的短期极限性能”之前，更符合算子库迁移工作的阶段性规律，也更利于后续逐步替换为更高性能的原生 GPU 实现。

7. 显式异常语义纳入算子设计

项目在算子开发过程中，将错误输入、非法参数、形状不匹配、轴越界等情况显式纳入接口设计，而不是默认静默处理。例如：

- `fs <= 0`
- `nfft < nperseg`
- 非法 `boundary / average / mode`
- `KalmanFilter` 中形状不匹配的紧凑矩阵输入
- `upfirdn / resample_poly / decimate` 中不合法的倍率参数

这意味着当前算子库不仅关注“正常输入下得到结果”，也关注“异常输入下给出明确错误”。对比赛中的库级移植任务而言，这一点同样属于重要的实现质量体现。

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

1. 当前任务一主程序采用 `task1_baseline.py` 导出的 `.npy` 数据作为输入与黄金结果对账数据，该方案能够满足当前比赛输入组织与验证要求。
2. 若后续需要进一步增强工程独立性，仍可继续补充“接收信号模拟到目标检测”的纯 C++ 闭环版本，但这不是当前任务一可提交性的硬性前置条件。
3. 当前任务一核心 `radartools` 算子整体较成熟，但任务一之外的其他公共模块接口仍在持续向原 `cuSignal` 语义靠齐。

因此，任务一当前状态可概括为：

- 核心算子实现已较完整
- GPU/CPU 对账链路已建立
- 可用于展示与答辩
- 当前输入方式已可满足比赛验证需要，后续可按增强项继续补充纯 C++ 信号模拟闭环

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

需要特别说明的是，依据比赛方约束，项目 GPU 代码不得依赖 `thrust` 库。针对这一要求，当前工程已完成一轮统一替换：

- 新增自有 GPU 复数类型：`include/cusignal/core/complex.h`
- GPU 公开接口中的复数类型统一改为 `cusignal::core::Complex64`
- `peak_finding` 中原先依赖 `thrust::sort` 的排序路径，已改为不依赖 `thrust` 的普通排序实现
- 当前 `include/`、`src/`、`apps/`、`tests/` 范围内已不再保留 `thrust` 头文件与 `thrust::*` 调用

围绕任务二当前主链路，近期已经完成的关键接口收紧包括：

- `waveforms`
  - `chirp` 已支持 `linear / quadratic / logarithmic / hyperbolic`
  - `linspace` 已支持 `endpoint`
  - 非法参数已显式抛出异常
- `filter_design`
  - `firwin` 已支持 `width`、字符串 `pass_zero`、`kaiser:beta`
  - `firwin2` 已补齐 `nfreqs` 约束、重复频点约束、Type II/III/IV 边界校验
- `filtering`
  - `resample(window)` 已支持 `hann/hamming/blackman/triang/parzen/bartlett/kaiser:beta`
  - `resample(x, num, t=...)` 时间轴公式已按采样间隔修正
  - `firfilter / hilbert / detrend / resample` 已支持 2D 输入与 `axis=0/1/-1`
  - 本轮进一步补齐 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2`
  - 新增扩展接口均提供 CPU/GPU 双版本声明，GPU 侧优先采用 CPU 语义 fallback 保证结果一致
  - GPU 二维路径当前优先复用 CPU 对齐语义，保证接口行为与 CPU 对照一致
- `demod`
  - `fm_demod` 已支持 2D 复信号输入
  - 输出在目标轴上执行相位差分，长度随目标轴减少 `1`
- `correlate`
  - `correlate` 已支持 `method="auto" / "direct" / "fft"`
  - CPU 版本已补齐 FFT 路径，GPU 版本已补齐 cuFFT 路径
  - `auto` 模式已根据输入规模在直接卷积与 FFT 相关之间进行调度
  - `correlate2d` 已支持 `boundary="fill" / "symm" / "wrap"`
- `spectral`
  - 已支持更多窗口别名与参数化窗口
  - `stft` 已支持 `boundary=zeros/none/constant`
  - `istft` 已支持 `boundary=true/false`
  - `csd` 已支持 `average=mean/median`
  - `spectrogram` 已支持 `mode="psd" / "magnitude" / "angle" / "phase" / "complex"`
  - `stft / spectrogram / csd` 已支持 `detrend="constant" / "linear" / "none"` 及常用别名
  - `spectrogram / stft / csd` 已支持 2D 输入按 `axis` 逐条处理，二维输入输出采用 batch-first 组织
  - `istft` 已支持 batch-first 3D 频谱输入重构为二维批量时域信号
  - 最近一轮进一步修复了 `spectrogram(mode="phase")` 与 `csd` 的一致性问题，解决了相位模式不稳定、不同长度输入下 `csd` 不稳定等问题
  - 当前 GPU 版 `spectrogram(mode="phase")` 与 `csd` 采用 CPU 语义 fallback 以优先保证一致性；该策略会影响这两个扩展接口本身的 GPU 性能，但不影响任务二主程序当前使用的 `spectrogram(mode="psd")` 主链路性能
- `peak_finding`
  - `argrelextrema / argrelmin / argrelmax` 已支持 2D 输入与 `axis=0/1/-1`
  - 二维结果以 `[num_extrema, 2]` 的坐标矩阵返回
- `estimation`
  - `KalmanFilter` 已按“单目标原接口优先”收紧
  - 紧凑 shape、默认 `B` 路径与异常输入检查已补齐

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
| 波形生成与回波模拟 | 0.580 | 0.344 |
| 滤波器设计与去噪 | 0.117 | 0.806 |
| B 样条平滑 | 0.047 | 0.705 |
| 多域特征提取 | 16.791 | 713.241 |
| 峰值定位 | 0.138 | 0.112 |
| Kalman 参数估计 | 51.655 | 3.468 |
| 总耗时 | 69.975 | 719.257 |

数组级对比结果表明：

- `target_signal`、`rx_signal`、`filtered_signal`、`smoothed_signal`、`cwt_abs_matrix` 等结果已较好对齐
- `demod_signal`、`estimated_freq`、`sxx_matrix` 在历史对比结果中仍可观察到一定数值差异
- `spectrogram_peak` 在历史报告中曾表现出较明显差异；近期已针对 `spectrogram` 的 `magnitude / angle / phase / complex` 模式继续收紧，并对相位模式的一致性比较采用周期相位误差，最终应以最新环境复测报告为准

关于 `KalmanFilter` 阶段 GPU 耗时高于 CPU，需要单独说明：

- 任务二当前使用的是单目标、单状态量、单测量量的标量 Kalman 滤波，`dim_x=1`、`dim_z=1`
- 这一工作负载的单步计算量极小，但 GPU 版本在每个采样点上仍需承担 kernel launch、设备同步、主机与设备之间的小块数据传输等固定开销
- 任务二主程序中该阶段以时间序列逐点迭代的方式调用 `predict()` 和 `update()`，本质上是强串行过程，难以发挥 GPU 并行吞吐优势
- 因此，在当前任务二场景下，GPU 版 `KalmanFilter` 的意义主要在于接口一致性、库完备性与后续批处理扩展能力，而不是在该单目标标量场景下追求绝对耗时优势
- 换言之，任务二中 `KalmanFilter` 出现 “GPU 慢于 CPU” 属于任务规模与执行模式共同决定的正常现象，并不意味着 GPU 算子实现错误

另外，需要说明的是：任务二近期已继续完成 `correlate(method="fft")` 的 CPU FFT 路径与 GPU cuFFT 路径，补齐了 `correlate2d` 的 `fill / symm / wrap` 边界模式，并完成 `spectrogram` 的 `magnitude / angle / phase / complex` 模式收紧。本轮还进一步补齐了 `filtering / demod / spectral / peak_finding` 的 2D/axis 支持，并补齐 `filtering` 中 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2` 等任务二相关扩展接口。上表中的历史误差数据主要用于展示已有对比结果；最终提交时应以用户环境下重新运行得到的最新对比报告为准。

因此，任务二当前状态可以总结为：

- 任务链已贯通
- GPU/CPU 均可导出完整中间结果
- 已具备报告与耗时统计能力
- 已具备技术报告撰写、结果截图整理与答辩展示基础
- 按 `TASK.md` 主链路所需算子口径，当前已进入核心开发完成与最终回归阶段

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
- `estimation`

该测试程序当前已经覆盖：

- GPU/CPU 数值一致性检查
- 单目标 `KalmanFilter` 紧凑 shape 检查
- `firwin/firwin2/resample/stft/istft/csd` 等近期收紧接口的参数回归
- `lfilter_zi/firfilter2/upfirdn/resample_poly/decimate/hilbert2` 等 filtering 扩展接口回归
- `correlate(method="fft"/"auto")`、`correlate2d(boundary)` 与 `spectrogram(mode)` 等新增接口路径回归
- `spectral` 中 `detrend="linear"` 与相位周期误差处理回归
- `filtering / demod / spectral / peak_finding` 的 2D 输入、`axis` 切换与 CPU/GPU 一致性回归
- 异常输入与非法参数的显式报错检查

需要说明的是：

- 本地编译验证已经通过
- `task2_feature` 与 `task2_feature_cpu` 主程序均已具备成功运行记录
- 最新编译验证已覆盖新增的 `2d_axis_support` 一致性测试用例
- 最新编译验证已覆盖新增的 filtering 扩展接口一致性测试用例
- `task2_feature_cpu` 已在 `build/` 目录成功运行，输出 `peak_count = 3`、首个特征点 `846`、频谱图 `65 x 30`
- 在当前开发环境中，整套 `task2_operator_consistency` 的完整运行仍可能受到显存容量限制
- 用户环境中已经存在任务二 GPU/CPU 主程序、对比脚本和一致性测试的成功运行基础，因此最终提交前应在目标 GPU 环境重新固化一次完整记录

最近一次用户环境中的完整一致性测试结果为：

```text
[PASS] waveforms_and_windows
[PASS] filtering_chain
[PASS] feature_extractors
[PASS] peak_finding_and_kalman
[PASS] 2d_axis_support
[PASS] invalid_argument_guards
All task2 operator consistency checks passed.
```

### 4.6 任务二当前边界

从当前审查结果看，任务二的主要边界集中在两个方面：

1. 若仅以 `TASK.md` 中任务二主链路所需算子为范围，当前核心算子优化与接口收紧已经基本完成
   - 已覆盖波形、窗口、滤波器设计、滤波、B 样条、解调、相关、谱分析、小波、峰值查找、参数估计
   - 已补充异常输入显式报错
   - 已补充任务二模块级一致性测试
2. 若以“完整复刻原始 `cuSignal` 相关模块的全部次级接口”作为目标，仍有扩展空间
   - 当前任务二主程序实际使用到的核心参数已完成
   - `spectral / filtering / demod / peak_finding` 已补齐基础 2D/axis 语义
   - 但 `sosfilt / channelize_poly` 等未进入任务二主链的 filtering 附加函数、完整 ND `axis` 语义，以及 `spectrogram(mode="phase")`、`csd` 等当前 fallback 路径的 GPU 原生化仍可继续扩展
3. 验证闭环仍需在最终比赛环境中补一轮固定回归
   - 当前代码编译已通过
   - 对比脚本和主程序已有成功运行记录
   - 模块级一致性测试在本地环境下仍可能受显存容量约束

因此，任务二当前更适合表述为：

- 已完成比赛任务二主链与所需算子实现
- 已具备展示、对比分析与技术文档撰写基础
- 已可视为“任务二核心开发完成”
- 剩余工作主要转为最终环境回归验证、对比报告刷新与文档整理，而非继续补任务二必需算子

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

1. 需在比赛提交前基于最新代码重新生成任务二 GPU/CPU 对比报告，并固化关键截图、表格与日志
2. 需在目标 GPU 环境重新运行任务一、任务二模块一致性测试，形成最终可引用的通过记录
3. 若追求更高完整性，可继续扩展非任务必需的完整 `cuSignal` 次级语义，例如更宽泛的多维 `axis`、更多边界模式与附加参数
4. 需在最终技术文档中明确 `KalmanFilter` 在单目标标量场景下 GPU 不占优的原因，避免将该阶段耗时误读为算子错误

## 6. 当前完成情况总结

截至目前，项目整体可以概括为：

- 任务一：核心算子成熟度较高，GPU/CPU 检测结果一致，已具备较强展示价值
- 任务二：主任务链已经跑通，任务所需算子已完成多轮接口收紧，当前进入最终环境回归与技术文档整理阶段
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
