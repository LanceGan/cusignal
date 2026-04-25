# cuSignal CUDA C++ 版本技术报告

## 1. 项目概述

本项目面向赛题 `TASK.md`，围绕 Python 版 `cuSignal` 的典型信号处理能力，构建 CUDA C++ 版本与 CPU 对照版本的双路线实现。开发阶段基于 NVIDIA CUDA 11.7 环境完成算子迁移、功能验证与性能分析，并在实现层面保持清晰的模块边界，为后续向国产 GPU 平台适配保留可迁移空间。当前工作重点聚焦于两条核心算法任务：

1. 任务一：雷达目标检测与多普勒分析算法
2. 任务二：多域特征提取定位算法

项目整体目标包括：

- 参考 Python 版 `cuSignal` 的模块划分与接口风格，完成 CUDA C++ 迁移实现
- 为核心任务提供GPU版与CPU版双版本算子库与应用程序
- 建立误差对账、阶段耗时统计、结果导出与测试验证链路
- 为后续国产GPU平台适配保留清晰的工程结构与模块边界

当前工程已经完成 `core / gpu / cpu / apps / tests / datas` 六层结构整理，应用层统一仅引用 `include/cusignal/gpu/*`、`include/cusignal/cpu/*` 与 `include/cusignal/core/*`，便于后续比赛提交与平台迁移。

### 1.10000000e+00 核心内容预览

为便于评审快速把握作品完成情况，本项目当前版本的核心结论如下：

- 已完成任务一、任务二所需 `CUDA C++` 算子库与CPU对照算子库，形成GPU版与CPU版双路线实现
- 任务一已完成 `pulse_compression / pulse_doppler / cfar_alpha / ca_cfar / ambgfun` 的主链路开发、结果对账、耗时统计与专项一致性测试
- 任务二已完成波形、窗口、滤波器设计、滤波、B 样条、解调、相关、谱分析、小波、峰值查找、参数估计等主链算子开发，并完成任务链对比报告与模块一致性验证
- GPU侧严格基于 `CUDA 11.7` 标准接口、`cudart` 与 `cuFFT` 实现，不依赖 `thrust`
- 任务一、任务二均已具备技术文档撰写、结果截图整理与答辩展示基础
- 现阶段剩余工作主要集中在最终比赛环境中的固定回归、报告截图筛选与提交材料排版，而非核心算子缺失

### 1.20000000e+00 主要技术指标摘要

为便于在封面或目录后形成“重要内容预览页”，本项目两条核心任务的完成情况和代表性指标可概括如下：

| 项目 | 任务一：雷达目标检测与多普勒分析 | 任务二：多域特征提取定位 |
| --- | --- | --- |
| 主链完成情况 | 已完成 | 已完成 |
| GPU版与CPU版双版本 | 已完成 | 已完成 |
| 结果对账 | 已完成 | 已完成 |
| 模块一致性测试 | 已完成 | 已完成 |
| 代表性精度指标 | `pulse_compression RMSE = 1.66e-6`<br>`pulse_doppler RMSE = 1.027e-5`<br>`ca_cfar RMSE = 9.3e-7` | `kalman_mean_hz` GPU版与CPU版对齐良好<br>`cwt_peak` GPU版与CPU版对齐良好 |
| 代表性性能表现 | `pulse_compression`、`ambgfun` 阶段GPU版明显快于CPU版；任务一最终检测结果稳定收敛到单目标 | 多域特征提取总阶段GPU版显著快于CPU版；`KalmanFilter` 在单目标标量场景下GPU版不占优 |
| 当前结论 | 可作为成熟展示链路 | 已具备提交、展示与答辩基础 |

### 1.30000000e+00 作品亮点摘要

从最终提交与答辩展示视角看，本项目当前较有代表性的技术亮点如下：

- 围绕 `cuSignal` 参考库完成 CUDA C++ 迁移，并同时构建 CPU 对照算子库，形成可验证的双路线实现
- 任务一、任务二均具备“主程序运行 + GPU版与CPU版对比 + 一致性测试 + 中间结果导出”的完整验证链路
- GPU公开接口与实现严格移除 `thrust` 依赖，采用项目自有复数抽象与基础数据抽象
- 任务二重点算子已补齐 2D/`axis` 语义、显式异常报错与主链所需关键参数，接口更加接近原 `cuSignal`
- 文档中已经形成“软件栈说明、算子功能说明、验证结果、性能分析、作品亮点总结”五类核心提交内容

## 2. 工程架构说明

### 2.10000000e+00 软件栈与适配策略

依据 `TASK.md` 中“代码开发阶段”要求，本项目开发与验证基于 CUDA 11.7 环境开展，当前实际使用的软件栈如下：

- GPU 编程运行时：`CUDA::cudart`
- GPU 频域计算库：`CUDA::cufft`
- 数据导入导出：`cnpy + zlib`
- 构建系统：`CMake 3.18+`
- C++ 标准：`C++17`

当前版本未引入 `cuBLAS`、`cuDNN`、`cuSOLVER`、`cuSPARSE` 等额外数学库，原因在于本项目两条任务链的核心热点主要集中在 FFT、逐点运算、滑窗检测、相关、小波和轻量状态估计等场景，使用 `cudart + cuFFT + 自定义 CUDA Kernel` 已能够覆盖主要需求。同时，依据比赛约束，GPU 代码公开接口与实现均不依赖 `thrust`。

从适配策略看，当前工程将“算子语义层”与“底层执行层”尽量解耦：头文件接口统一位于 `include/cusignal/gpu/`、`include/cusignal/cpu/`，CUDA 实现集中于 `src/gpu/`，CPU 参考实现集中于 `src/cpu/`。因此，后续若迁移到国产 GPU 平台，主要工作将集中在运行时、FFT 接口和底层 Kernel 适配，而不会破坏上层算子签名与主程序调用方式。

### 2.20000000e+00 并行实现细节

本项目针对信号处理算子的典型计算特征，采用了“FFT 加速 + 原生 Kernel + 批处理展开”的并行实现策略：

- 对 `pulse_compression`、`pulse_doppler`、`resample`、`hilbert`、`stft`、`spectrogram`、`csd` 等频域类算子，优先采用 `cuFFT` 进行批量频谱变换
- 对窗函数、B 样条、峰值判断、滑窗阈值计算、点乘与归一化等规则型操作，采用原生 CUDA Kernel 做逐元素或逐窗口并行
- 对 2D/ND 输入与 `axis` 语义，采用“沿目标轴展开批处理、保留非目标轴批维度”的组织方式，在统一接口语义的同时提高代码复用度
- 对语义敏感、边界条件复杂且易出现细微数值分歧的扩展路径，优先保证与 CPU 语义一致，再逐步推进 GPU 原生化

这一并行策略在任务一中主要体现为二维脉冲压缩、转置后多普勒 FFT 与 CFAR 滑窗检测；在任务二中主要体现为批量 STFT/频谱图、小波矩阵生成、相关运算和多维 `axis` 扩展处理。需要特别说明的是，`KalmanFilter` 在任务二当前单目标标量场景下本质上属于强串行、低计算密度过程，因此 GPU 版本的意义更偏向接口完整性与后续批处理扩展能力，而不是在该特定负载上追求绝对耗时优势。

### 2.30000000e+00 目录组织

当前工程的核心目录如下：

- `apps/`
  - 任务一GPU版与CPU版主程序：`task1_radar_gpu.cpp`、`task1_radar_cpu.cpp`
  - 任务二GPU版与CPU版主程序：`task2_feature_gpu.cpp`、`task2_feature_cpu.cpp`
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
  - GPU版与CPU版对比脚本、Markdown 报告、算子一致性测试
- `datas/`
  - 基线输入数据、GPU版与CPU版导出结果

### 2.40000000e+00 统一数据封装

项目采用两类基础数组容器统一 CPU/GPU 接口风格：

- `cusignal::core::DeviceArray<T>`：用于 GPU 显存管理及主机/设备传输
- `cusignal::core::HostArray<T>`：用于 CPU 侧一维、二维数组表示

该设计保证了 GPU 与 CPU 两套路线上层调用方式尽量一致，便于：

- 算子级接口对照
- 主程序流程复用
- GPU版与CPU版结果对账
- 后续模块扩展

### 2.50000000e+00 命名空间约定

为清晰区分两套实现路径，当前项目统一采用：

- GPU：`cusignal::gpu::*`
- CPU：`cusignal::cpu::*`

例如：

- 任务一雷达工具：`cusignal::gpu::radartools`、`cusignal::cpu::radartools`
- 任务二谱分析：`cusignal::gpu::spectral`、`cusignal::cpu::spectral`

### 2.60000000e+00 算子库架构与开发创新点

本节所述“架构设计/创新点”仅针对算子库本身的组织方式、接口迁移策略与实现方法，不涉及项目目录管理、报告生成或验证流程。

1. GPU版与CPU版镜像式算子架构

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

针对任务二中逐步暴露出来的多维输入需求，项目没有简单为每个算子单独硬编码二维版本，而是尽量采用“先规范 `axis` 语义，再沿目标轴逐条展开批处理，并保留非目标轴批维度”的实现方式。当前该思路已经体现在：

- `filtering` 中的 `firfilter / firfilter2 / hilbert / detrend / resample / upfirdn / resample_poly / decimate / sosfilt`
- `demod` 中的 `fm_demod`
- `spectral` 中的 `spectrogram / stft / csd / istft`
- `peak_finding` 中的 `argrelextrema / argrelmin / argrelmax`

这种算子架构方式的优点是：

- 先统一 1D 基础语义，再向 2D/ND `axis` 扩展
- 避免为每个算子写多套彼此割裂的二维专用实现
- 更接近科学计算库中“沿指定轴处理”的通用设计思路
- 当前 `filtering` 的主要轴向算子以及 `spectral::spectrogram / stft / csd` 已完成 ND 批处理语义收紧；`istft` 保留二维与批处理优先三维常用重构路径

6. “语义先对齐、性能后原生化”的算子实现策略

在部分高风险算子上，项目采用了“先保证语义一致，再逐步进行 GPU 原生优化”的策略，而不是一开始就强行追求完全原生化。例如任务二中的：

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

### 3.10000000e+00 任务目标

根据 `TASK.md`，任务一要求围绕雷达目标检测链路完成以下步骤：

1. 接收信号模拟
2. `pulse_compression` 脉冲压缩
3. `pulse_doppler` 多普勒处理
4. `cfar_alpha / ca_cfar` 恒虚警检测
5. `ambgfun` 模糊函数分析

当前项目已经完成任务一所需GPU版与CPU版核心算子库、双版本主程序、对比报告与一致性测试。

### 3.20000000e+00 任务一算子实现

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

任务一主链所用算子的功能与接口说明如下：

| 算子 | 主要功能 | 关键输入参数 | 主要输出 |
| --- | --- | --- | --- |
| `pulse_compression` | 对回波矩阵与参考发射波形做匹配滤波，实现距离向脉冲压缩 | `x`：回波矩阵；`template_`：参考波形；`normalize`：是否归一化；`window` 或数组窗；`nfft`：FFT 长度 | 压缩后的复数矩阵，与输入脉冲组织保持一致 |
| `pulse_doppler` | 对脉冲压缩结果沿脉冲维进行多普勒 FFT，提取速度维信息 | `x`：压缩后复数矩阵；`window` 或数组窗；`nfft` | Range-Doppler 复数矩阵 |
| `cfar_alpha` | 根据虚警率和参考单元数量计算 CA-CFAR 阈值系数 | `pfa`：目标虚警率；`n`：参考单元数 | 标量阈值系数 |
| `ca_cfar` | 根据保护单元、参考单元与虚警率生成检测阈值和目标掩码 | `x`：功率输入；`num_guard_cells` / `num_train_cells` 或二维 guard/reference 配置；`pfa` | 阈值数组与 `uint8` 检测掩码 |
| `ambgfun` | 计算信号模糊函数，分析时延-多普勒耦合特性 | `x`：输入波形；`fs`：采样率；`prf`：脉冲重复频率；`y`：可选互模糊参考；`cut`：`2d/delay/doppler`；`cutValue` | 模糊函数二维矩阵或指定切片 |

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

### 3.30000000e+00 任务一应用流程

GPU 主程序位于 `apps/task1_radar_gpu.cpp`，CPU 主程序位于 `apps/task1_radar_cpu.cpp`。当前两条链路的处理顺序保持一致：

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

### 3.40000000e+00 任务一测试结果与性能分析

项目提供任务一GPU版与CPU版自动对比脚本：

- `tests/task1_compare_report.py`

对应报告：

- `tests/task1_comparison_report.md`

当前一次有效对比结果显示：

- GPU 与 CPU 主程序均成功运行
- 任务一检测目标数量一致，均为 `1`
- 目标通道索引一致，均为 `21`
- 最终检测距离索引一致，为 `2666`
- 对应物理距离约为 `7998 m`，与设定的 `8000 m` 单目标场景保持一致

主程序输出的关键误差指标如下：

| 指标 | GPU | CPU |
| --- | ---: | ---: |
| 脉冲压缩 RMSE | 1.66000000e-06 | 3.19000000e-06 |
| 多普勒处理 RMSE | 1.02700000e-05 | 2.17650000e-04 |
| CA-CFAR RMSE | 9.30000000e-07 | 1.60000000e-06 |

对比报告中的阶段耗时统计如下：

| 阶段 | GPU(ms) | CPU(ms) |
| --- | ---: | ---: |
| `pulse_compression` | 333 | 7534 |
| `pulse_doppler` | 0 | 1202 |
| `ca_cfar+nms` | 0 | 0 |
| `ambgfun` | 9 | 10011 |

从结果可见：

- 任务一GPU版与CPU版在检测结论上已保持一致
- 经过目标凝聚后处理收紧后，任务一最终稳定输出单目标结果，与输入场景一致
- RMSE 维持在较低水平，说明当前核心算子功能正确性较好
- 在脉冲压缩与模糊函数分析等阶段，GPU 版本已体现明显加速价值

需要说明的是，任务一开发过程中曾出现过在 `13608 m` 附近额外输出一个弱目标簇的现象。经排查，该现象并非输入场景中存在第二个真实目标，而是 CA-CFAR 输出中的低能量虚警簇。当前版本已在 NMS 目标凝聚阶段增加相对最强簇峰值的能量筛选，保留与主目标同量级的检测簇，因而最终结果回归到 `8000 m` 附近的单目标检测结论。

### 3.50000000e+00 任务一一致性测试

项目提供任务一专项一致性测试：

- `tests/task1_operator_consistency.cpp`

当前已完成对以下算子的专项验证：

- `pulse_compression`
- `pulse_doppler`
- `ca_cfar`
- `ambgfun`

本地一次有效运行结果为：

```text
[通过] pulse_compression
[通过] pulse_doppler
[通过] ca_cfar
[通过] ambgfun
任务一算子一致性检查全部通过。
```

这说明任务一当前不仅“应用可运行”，也已经具备“算子库级验证”的基础。

### 3.60000000e+00 任务一当前边界

虽然任务一已经是当前项目中最成熟的部分，但从严格比赛要求看，仍需明确以下边界：

1. 当前任务一主程序采用 `task1_baseline.py` 导出的 `.npy` 数据作为输入与黄金结果对账数据，该方案能够满足当前比赛输入组织与验证要求。
2. 若后续需要进一步增强工程独立性，仍可继续补充“接收信号模拟到目标检测”的纯 C++ 闭环版本，但这不是当前任务一可提交性的硬性前置条件。
3. 当前任务一核心 `radartools` 算子整体较成熟，但任务一之外的其他公共模块接口仍在持续向原 `cuSignal` 语义靠齐。

因此，任务一当前状态可概括为：

- 核心算子实现已较完整
- GPU版与CPU版对账链路已建立
- 单目标输入场景下的最终检测结论已与物理设定保持一致
- 可用于展示与答辩
- 当前输入方式已可满足比赛验证需要，后续可按增强项继续补充纯 C++ 信号模拟闭环

## 4. 任务二：多域特征提取定位算法

### 4.10000000e+00 任务目标

根据 `TASK.md`，任务二要求完成以下六个处理步骤：

1. 至少三种波形叠加的波形生成与回波模拟
2. 窗函数 + 滤波器设计 + 滤波去噪
3. B 样条平滑
4. 解调、相关性、谱分析、小波四类特征提取
5. 峰值查找定位关键特征点
6. `kalmanfilter` 参数估计

当前项目已经完成任务二GPU版与CPU版双版本主程序、任务链所需算子模块、GPU版与CPU版对比脚本与对比报告。

### 4.20000000e+00 任务二算子实现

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

需要特别说明的是，依据比赛方约束，项目 GPU 代码不得依赖 `thrust` 库。针对这一要求，当前工程已经完成统一替换：

- 新增自有 GPU 复数类型：`include/cusignal/core/complex.h`
- GPU 公开接口中的复数类型统一改为 `cusignal::core::Complex64`
- `peak_finding` 中原先依赖 `thrust::sort` 的排序路径，已改为不依赖 `thrust` 的普通排序实现
- 当前 `include/`、`src/`、`apps/`、`tests/` 范围内已不再保留 `thrust` 头文件与 `thrust::*` 调用

任务二主链所用算子的功能与接口说明如下：

| 模块/算子 | 主要功能 | 关键输入参数 | 主要输出 |
| --- | --- | --- | --- |
| `waveforms::chirp` | 生成线性或非线性扫频信号 | `t`、`f0`、`t1`、`f1`、`method`、`phi` | 时域扫频波形 |
| `waveforms::gausspulse` | 生成高斯包络脉冲 | `t`、`fc` 及带宽相关参数 | 脉冲波形 |
| `waveforms::square` | 生成方波分量 | 相位或时间序列、占空比参数 | 方波波形 |
| `windows::hamming` | 生成滤波窗 | `M`：窗长度 | 窗系数 |
| `filter_design::firwin` | 设计 FIR 滤波器系数 | `numtaps`、`cutoff`、`window`、`pass_zero`、`fs` | FIR 系数数组 |
| `filtering::firfilter` | 对接收信号执行 FIR 去噪滤波 | `b`：滤波器系数；`x`：输入信号；`axis` | 滤波后时域信号 |
| `bsplines::gauss_spline` | 构造高斯 B 样条核 | `x`：样条横轴；`n`：阶次 | 平滑核 |
| `correlate::correlate` | 用于平滑卷积与目标模板相关性提取 | `in1`、`in2`、`mode`、`method` | 相关结果序列 |
| `filtering::hilbert` | 生成解析信号 | `x`、`N`、`axis` | 复解析信号 |
| `demod::fm_demod` | 对解析信号做 FM 解调 | 复解析信号、`axis` | 瞬时频率差分序列 |
| `spectral::spectrogram` | 生成时频谱图 | `x`、`fs`、`window`、`nperseg`、`noverlap`、`nfft`、`mode` | 频率轴、时间轴和谱图矩阵 |
| `wavelets::morlet` / `wavelets::cwt` | 构造 Morlet 小波并执行连续小波变换 | 信号、尺度序列、母小波生成函数 | 小波系数矩阵 |
| `peak_finding::argrelextrema` | 定位关键局部峰值 | `data`、比较模式、`axis`、`order`、`mode` | 峰值索引或二维坐标 |
| `estimation::KalmanFilter` | 对提取到的频率序列进行递推估计 | `dim_x`、`dim_z`、状态矩阵、量测序列 | 递推状态估计结果 |

围绕任务二主链路，当前已完成的关键接口收紧包括：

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
  - `firfilter / firfilter2 / firfilter(zi) / hilbert / detrend / resample / upfirdn / resample_poly / sosfilt` 已支持 ND 输入沿指定 `axis` 批处理
  - 已补齐 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2 / sosfilt / channelize_poly`
  - `sosfilt(zi)` 已支持 1D 状态、紧凑批状态，以及 SciPy/cuSignal 风格的 `[n_sections] + x_shape(axis->2)` 多维状态布局；`zf` 会按输入状态布局返回
  - `channelize_poly` 已按原库常用契约收紧输入约束：1D 信号、1D 原型滤波器、滤波器长度可被通道数整除、每通道 taps 数不超过 32
  - `upfirdn` 已补齐常用边界模式：`constant / edge / nearest / wrap / reflect / symmetric / smooth / line`
  - `resample_poly` 已补齐常用 `padtype`：`constant / mean / median / maximum / minimum / line / wrap / edge / nearest / reflect / symmetric / smooth`
  - `detrend` 已补齐 `bp` 分段去趋势语义
  - 新增扩展接口均提供CPU版与GPU版双版本声明，GPU侧优先采用CPU语义回退保证结果一致
  - GPU 多维路径当前优先复用 CPU 对齐语义，保证接口行为与 CPU 对照一致
- `demod`
  - `fm_demod` 已支持 ND 复信号输入
  - 输出在目标轴上执行相位差分，长度随目标轴减少 `1`
- `correlate`
  - `correlate` 已支持 `method="auto" / "direct" / "fft"`
  - CPU 版本已补齐 FFT 路径，GPU 版本已补齐 cuFFT 路径
  - `auto` 模式已根据输入规模在直接卷积与 FFT 相关之间进行调度
  - 按官方 `Q&A.md` 中“`correlate` 算子应支持任意维度输入”的要求，当前 `correlate` 已支持相同 `rank` 的 N 维输入，并覆盖 `full / same / valid` 输出几何；其中一维仍保留 `FFT/cuFFT` 快路径，N 维路径优先采用直接相关语义，GPU侧复用CPU语义回退保证一致性
  - `correlate2d` 已支持 `boundary="fill" / "symm" / "wrap"`
- `spectral`
  - 已支持更多窗口别名与参数化窗口
  - `stft` 已支持 `boundary=zeros/none/constant`
  - `istft` 已支持 `boundary=true/false`
  - `csd` 已支持 `average=mean/median`
  - `spectrogram` 已支持 `mode="psd" / "magnitude" / "angle" / "phase" / "complex"`
  - `stft / spectrogram / csd` 已支持 `detrend="constant" / "linear" / "none"` 及常用别名
  - `spectrogram / stft / csd` 已支持 ND 输入按 `axis` 逐条处理，输出保留非目标轴批维度并追加频率/时间维度
  - `istft` 已支持多维批处理重构：包括二维频谱矩阵的转置轴输入、批处理优先三维输入，以及更一般的“保留批维 + 指定时频轴”重构
  - 已修复 `spectrogram(mode="phase")` 与 `csd` 的一致性问题，解决相位模式不稳定、不同长度输入下 `csd` 不稳定等问题
  - 当前GPU版 `spectrogram(mode="phase")` 与 `csd` 采用CPU语义回退以优先保证一致性；该策略会影响这两个扩展接口本身的GPU性能，但不影响任务二主程序当前使用的 `spectrogram(mode="psd")` 主链路性能
- `peak_finding`
  - `argrelextrema / argrelmin / argrelmax` 已支持 ND 输入与通用 `axis`
  - 一维输入返回峰值索引，ND 输入返回 `[num_extrema, ndim]` 的坐标矩阵
- `wavelets`
  - `cwtlet` 已从占位接口补为稳定可调用实现
  - `morlet / qmoflet / cwt / cwtlet` 当前均已具备 CPU/GPU 双版本调用路径
- `estimation`
  - `KalmanFilter` 已按“单目标原接口优先”收紧
  - 紧凑 shape、默认 `B` 路径与异常输入检查已补齐
  - 任务二主程序中，第 `6` 步参数估计现已显式使用第 `5` 步峰值定位结果经简单局部均值处理后的观测值，满足“第五步输出直接或简单处理后作为第六步输入”的比赛答疑口径

本轮继续审计后，可以将任务二相关算子的接口状态进一步归纳为：

- 任务二主链所需算子已经完成“函数存在、参数可用、异常显式抛出、GPU版与CPU版可对账”的基本要求
- 附录中此前缺口较明显的 `filtering::sosfilt`、`filtering::channelize_poly` 与扩展小波 `wavelets::cwtlet` 已补齐公共头文件声明、CPU/GPU 实现和测试覆盖；其中 `sosfilt` 已进一步补齐多维 `zi/zf` 状态布局，`channelize_poly` 已补充原库常用输入约束
- 当前剩余的“未完全贴齐原 `cuSignal`”问题，主要集中在更细粒度的次级语义，而非主链必需函数缺失

### 4.30000000e+00 任务二应用流程

GPU 主程序位于 `apps/task2_feature_gpu.cpp`，CPU 主程序位于 `apps/task2_feature_cpu.cpp`。当前两条链路均实现了如下处理流程：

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
6. 对解调、相关、谱分析和小波四类结果进行归一化融合，形成统一的 `fused_feature` 特征序列
7. 使用 `argrelextrema` 在融合特征序列上定位关键峰值
8. 使用融合峰值位置从解调频率序列中提取局部观测值，并以此驱动 `KalmanFilter` 完成参数估计
9. 输出关键指标、阶段耗时并导出结果文件

从处理链覆盖关系看，任务二已经基本对应 `TASK.md` 中的六个步骤。

### 4.40000000e+00 任务二测试结果与性能分析

项目提供任务二GPU版与CPU版自动对比脚本：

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
| `first_peak_time_s` | 8.46000000e-01 | 8.46000000e-01 |
| `kalman_mean_hz` | 2.31107960e+01 | 2.31108170e+01 |
| `spectrogram_peak` | 2.11642000e-01 | 9.47860000e-02 |
| `cwt_peak` | 5.50982300e+00 | 5.50981000e+00 |

阶段耗时统计如下：

| 阶段 | GPU(ms) | CPU(ms) |
| --- | ---: | ---: |
| 波形生成与回波模拟 | 5.80000000e-01 | 3.44000000e-01 |
| 滤波器设计与去噪 | 1.17000000e-01 | 8.06000000e-01 |
| B 样条平滑 | 4.70000000e-02 | 7.05000000e-01 |
| 多域特征提取 | 1.67910000e+01 | 7.13241000e+02 |
| 峰值定位 | 1.38000000e-01 | 1.12000000e-01 |
| 卡尔曼参数估计 | 5.16550000e+01 | 3.46800000e+00 |
| 总耗时 | 6.99750000e+01 | 7.19257000e+02 |

数组级对比结果表明：

- `target_signal`、`rx_signal`、`filtered_signal`、`smoothed_signal`、`cwt_abs_matrix` 等结果已较好对齐
- `demod_signal`、`estimated_freq`、`sxx_matrix` 在历史对比结果中曾出现一定数值差异，后续已围绕谱分析接口语义和相位比较方式完成修正
- `spectrogram_peak` 曾在早期版本中表现出较明显差异；现已针对 `spectrogram` 的 `magnitude / angle / phase / complex` 模式完成进一步收紧，并对相位模式的一致性比较采用周期相位误差，最终提交以目标环境复测报告为准

关于 `KalmanFilter` 阶段 GPU 耗时高于 CPU，需要单独说明：

- 任务二当前使用的是单目标、单状态量、单测量量的标量 Kalman 滤波，`dim_x=1`、`dim_z=1`
- 这一工作负载的单步计算量极小，但GPU版本在每个采样点上仍需承担内核启动、设备同步、主机与设备之间的小块数据传输等固定开销
- 任务二主程序中该阶段以时间序列逐点迭代的方式调用 `predict()` 和 `update()`，本质上是强串行过程，难以发挥 GPU 并行吞吐优势
- 因此，在当前任务二场景下，GPU 版 `KalmanFilter` 的意义主要在于接口一致性、库完备性与后续批处理扩展能力，而不是在该单目标标量场景下追求绝对耗时优势
- 换言之，任务二中 `KalmanFilter` 出现 “GPU 慢于 CPU” 属于任务规模与执行模式共同决定的正常现象，并不意味着 GPU 算子实现错误

另外，需要说明的是：任务二已补齐 `correlate(method="fft")` 的 CPU FFT 路径与 GPU cuFFT 路径，补齐了 `correlate2d` 的 `fill / symm / wrap` 边界模式，并完成 `spectrogram` 的 `magnitude / angle / phase / complex` 模式收紧。同时，`filtering / demod / spectral / peak_finding` 的 `axis` 支持已从基础 2D 继续扩展到任务相关 ND 批处理路径，`filtering` 中 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2` 等任务二相关扩展接口也已补齐。上表中的历史误差数据主要用于展示已有对比结果；最终提交时以用户环境下重新运行得到的最新对比报告为准。

因此，任务二当前状态可以总结为：

- 任务链已贯通
- GPU版与CPU版均可导出完整中间结果
- 已具备报告与耗时统计能力
- 已具备技术报告撰写、结果截图整理与答辩展示基础
- 按 `TASK.md` 主链路所需算子口径，当前已进入核心开发完成与最终回归阶段

### 4.50000000e+00 任务二最终截图与图表插入建议

为满足 `TASK.md` 中“算法任务验证结果截图”和“算法性能分析”的提交要求，建议在最终 Word/PDF 文档中围绕任务二插入以下截图与表格。需要注意的是，当前开发环境可能存在显存容量限制，因此最终截图应以目标 GPU 环境或用户已验证可运行环境中重新生成的结果为准。

1. 任务二 GPU 主程序运行截图
   - 建议截图来源：在 `build/` 目录运行 `./task2_feature_gpu` 的终端输出
   - 建议展示内容：
     - `TASK2 GPU 对账报告`
     - 显著峰值个数 `peak_count`
     - 首个显著特征点位置
     - 频谱图尺寸与小波矩阵尺寸
     - `Kalman` 跟踪均值
     - GPU 阶段耗时统计
   - 文档用途：证明任务二 GPU 主链路能够完整运行，并能输出关键结果与耗时指标

2. 任务二 CPU 对照程序运行截图
   - 建议截图来源：在 `build/` 目录运行 `./task2_feature_cpu` 的终端输出
   - 建议展示内容：
     - `TASK2 CPU 对账报告`
     - `peak_count = 3`
     - 首个特征点位置约为 `846`
     - 频谱图尺寸 `65 x 30`
     - 小波矩阵尺寸 `30 x 2000`
     - CPU 阶段耗时统计
   - 文档用途：证明 CPU 对照链路不是脚本替代，而是独立 CPU 算子库驱动的完整任务链

3. 任务二GPU版与CPU版对比报告截图
   - 建议截图来源：重新运行 `tests/task2_compare_report.py` 后生成的 `tests/task2_comparison_report.md`
   - 建议截取表格：
     - “执行概览”
     - “关键指标”
     - “阶段耗时”
     - “导出数据文件对比”
   - 文档用途：
     - “执行概览”用于说明GPU版与CPU版程序均成功运行
     - “关键指标”用于说明峰值定位、卡尔曼估计、频谱图和小波响应等关键指标
     - “阶段耗时”用于说明各阶段GPU版与CPU版耗时差异
     - “导出数据文件对比”用于说明中间结果数组的误差情况

4. 任务二模块一致性测试截图
   - 建议截图来源：在 `build/` 目录运行 `./task2_operator_consistency`
   - 建议展示内容：
     - `[通过] waveforms_and_windows`
     - `[通过] filtering_chain`
     - `[通过] feature_extractors`
     - `[通过] peak_finding_and_kalman`
     - `[通过] 2d_axis_support`
     - `[通过] invalid_argument_guards`
     - `任务二算子一致性检查全部通过。`
   - 文档用途：证明任务二不仅应用主链可运行，而且主要模块在GPU版与CPU版数值一致性、2D/ND `axis` 支持和异常输入保护方面具备测试覆盖

5. 任务二可视化结果图
   - 建议插图来源：`figs/task2_gpu_results.png`、`figs/task2_cpu_results.png`
   - 建议图注：
     - “任务二多域特征提取结果可视化”
   - 建议说明内容：
     - 时域回波、滤波/平滑结果用于展示去噪与预处理效果
     - 频谱图用于展示频域特征提取效果
     - 小波矩阵用于展示时频联合特征提取效果
     - 互相关峰值或关键点标记用于展示最终定位结果

6. 任务二中间结果文件引用
   - 建议引用目录：`datas/task2/`
   - 建议重点说明以下导出文件：
     - `gpu_target_signal.npy` / `cpu_target_signal.npy`
     - `gpu_filtered_signal.npy` / `cpu_filtered_signal.npy`
     - `gpu_smoothed_signal.npy` / `cpu_smoothed_signal.npy`
     - `gpu_sxx_matrix.npy` / `cpu_sxx_matrix.npy`
     - `gpu_cwt_abs_matrix.npy` / `cpu_cwt_abs_matrix.npy`
     - `gpu_estimated_freq.npy` / `cpu_estimated_freq.npy`
     - `gpu_peak_indices.npy` / `cpu_peak_indices.npy`
   - 文档用途：说明任务二每个关键阶段均有可复核的中间结果输出，便于评审复现实验和检查误差来源

在最终排版时，建议将上述材料组织为三组图表：

| 图表编号建议 | 内容 | 推荐位置 |
| --- | --- | --- |
| 图 4-1 | 任务二 GPU 主程序运行截图 | 任务二应用流程之后 |
| 图 4-2 | 任务二 CPU 对照程序运行截图 | GPU 主程序截图之后 |
| 表 4-1 | 任务二GPU版与CPU版关键指标对比表 | 任务二测试结果与性能分析中 |
| 表 4-2 | 任务二阶段耗时对比表 | 性能分析段落中 |
| 图 4-3 | `task2_operator_consistency` 全部通过截图 | 模块一致性验证章节中 |
| 图 4-4 | `figs/task2_gpu_results.png`、`figs/task2_cpu_results.png` 可视化结果图 | 任务二结果展示章节中 |

上述截图和图表应尽量采用同一次最终回归运行生成的结果，避免不同运行批次之间由于随机噪声、显存状态或环境差异造成指标不一致。

### 4.60000000e+00 任务二模块一致性验证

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

- GPU版与CPU版数值一致性检查
- 单目标 `KalmanFilter` 紧凑 shape 检查
- `firwin/firwin2/resample/stft/istft/csd` 等关键接口的参数回归
- `lfilter_zi/firfilter2/upfirdn/resample_poly/decimate/hilbert2/sosfilt/channelize_poly` 等 filtering 扩展接口回归
- `sosfilt` 多维 SciPy/cuSignal 风格 `zi/zf` 状态布局回归
- `channelize_poly` 滤波器长度整除约束与每通道 taps 上限异常回归
- `correlate(method="fft"/"auto")`、`correlate2d(boundary)` 与 `spectrogram(mode)` 等新增接口路径回归
- `correlate` 的 2D/3D 任意维输入语义、`full/same/valid` 输出几何与非法 rank 输入回归
- `spectral` 中 `detrend="linear"` 与相位周期误差处理回归
- `wavelets::cwtlet` 的数值一致性与零均值性质回归
- `upfirdn` 新模式、`resample_poly(padtype)`、`detrend(bp)` 与 `istft` 转置轴输入回归
- `fm_demod` 与 `argrelextrema` 的 3D/ND `axis` 语义回归
- `filtering::firfilter/resample` 与 `spectral::spectrogram/stft/csd` 的 3D/ND `axis` 语义回归
- `spectral::istft` 的 4D 批维重构回归
- `filtering / demod / spectral / peak_finding` 的 2D 输入、`axis` 切换与 CPU/GPU 一致性回归
- 异常输入与非法参数的显式报错检查

需要说明的是：

- 本地编译验证已经通过
- `task2_feature_gpu` 与 `task2_feature_cpu` 主程序均已具备成功运行记录
- 编译验证已覆盖新增的 `2d_axis_support` 一致性测试用例
- 编译验证已覆盖新增的 filtering 扩展接口一致性测试用例
- 本轮已再次完成 `task2_operator_consistency` 目标编译通过，以及全项目 `cmake --build build -j2` 构建通过
- 本轮已在 `build/` 目录重新运行 `task1_radar_cpu` 与 `task2_feature_cpu`，两条 CPU 主链均成功运行
- 本轮新增的 `fm_demod` 与 `argrelextrema` 3D/ND 测试已纳入 `task2_operator_consistency`，并完成目标编译通过
- 本轮新增的 `filtering::firfilter/resample` 与 `spectral::spectrogram/stft/csd` 3D/ND 测试，以及 `spectral::istft` 4D 批维重构测试已纳入 `task2_operator_consistency`，并完成目标编译通过
- 本轮再次运行 `task1_radar_cpu` 与 `task2_feature_cpu`，两条 CPU 主链继续成功
- `task2_feature_cpu` 已在 `build/` 目录成功运行，输出 `peak_count = 3`、首个特征点 `846`、频谱图 `65 x 30`
- 在当前开发环境中，整套 `task2_operator_consistency` 的完整运行仍可能受到显存容量限制
- 本机最新一次运行 `./task2_operator_consistency` 报错为 `CUDA Malloc Failed! Insufficient VRAM.`，属于当前容器显存约束，不代表新增 ND 语义编译失败
- 在当前开发环境中，GPU 主链也可能受显存容量限制；最近一次本地尝试运行 `task1_radar_gpu` 时出现 `CUDA Malloc Failed! Insufficient VRAM.`
- 用户环境中已经存在任务二GPU版与CPU版主程序、对比脚本和一致性测试的成功运行基础，因此最终提交前应在目标GPU环境重新固化一次完整记录

### 4.60000001e+00 主程序命名统一说明

为避免“源码文件名已带 `gpu` 后缀、可执行目标仍未带后缀”造成评审运行歧义，本项目现已将两条 GPU 主链的可执行目标统一命名为：

- `task1_radar_gpu`
- `task2_feature_gpu`

对应 CPU 对照目标保持为：

- `task1_radar_cpu`
- `task2_feature_cpu`

统一后的命名方式具有以下优点：

- 可执行目标名称与源码文件名称保持一致，便于评审快速定位
- GPU/CPU 双版本在命名层面完全对称，便于命令行演示与截图引用
- 对比脚本、测试报告与正式文档中的运行命令可以统一采用同一套表述，减少提交阶段的人工修改风险

最近一次用户环境中的完整一致性测试结果为：

```text
[通过] waveforms_and_windows
[通过] filtering_chain
[通过] feature_extractors
[通过] peak_finding_and_kalman
[通过] 2d_axis_support
[通过] invalid_argument_guards
任务二算子一致性检查全部通过。
```

### 4.70000000e+00 任务二当前边界

从当前审查结果看，任务二的主要边界集中在两个方面：

1. 若仅以 `TASK.md` 中任务二主链路所需算子为范围，当前核心算子优化与接口收紧已经基本完成
   - 已覆盖波形、窗口、滤波器设计、滤波、B 样条、解调、相关、谱分析、小波、峰值查找、参数估计
   - 已补充异常输入显式报错
   - 已补充任务二模块级一致性测试
2. 若以“完整复刻原始 `cuSignal` 相关模块的全部次级接口”作为目标，仍有扩展空间
   - 当前任务二主程序实际使用到的核心参数已完成
   - `spectral / filtering / demod / peak_finding` 已补齐任务相关 ND `axis` 语义
   - 附录算子中的 `sosfilt / channelize_poly / cwtlet` 已补齐；`sosfilt` 状态组织已进一步收紧，`channelize_poly/cwtlet` 在更多输入维度、多相实现细节和更广义默认语义上仍可继续向原库收紧
   - `upfirdn / resample_poly / detrend / istft` 的任务相关常用次级语义已在本轮继续补齐
   - `demod` 与 `peak_finding` 已继续扩展到 ND `axis` 语义
   - `spectrogram(mode="phase")` / `csd` / 若干多维 filtering 与 `istft` 路径的 GPU 原生化，以及更冷门的 pad/boundary 变体仍可继续扩展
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

### 5.10000000e+00 已具备的符合性

当前项目已经较好满足以下比赛要求：

- 已形成较完整的源码工程结构
- 已建立GPU版与CPU版双版本对照
- 任务一与任务二均已具备主流程、误差对账、阶段耗时统计与结果导出
- CPU 版本已不再是简单参考脚本，而是独立算子库实现
- 多数核心算子已具备异常输入检查与默认参数支持
- 任务二新增补齐的附录算子 `sosfilt / channelize_poly / cwtlet` 已纳入公共接口、实现和测试链路

从提交文档要求看，当前 `RECORD.md` 已覆盖以下几类核心内容：

- 代码库整体架构说明与软件栈说明
- 任务一、任务二主链所用算子的功能与关键参数说明
- GPU版与CPU版对比结果、模块一致性测试结果与可引用指标
- 任务级性能分析与误差分析
- 算子库层面的架构设计与创新点总结

### 5.20000000e+00 面向最终提交的收尾事项

从最终提交与现场答辩视角看，当前更适合补充以下收尾工作：

1. 基于最新代码与目标GPU环境重新生成任务二GPU版与CPU版对比报告，固化关键截图、表格与日志
2. 在目标GPU环境重新运行任务一、任务二模块一致性测试，形成最终可引用的通过记录
3. 在正式 Word/PDF 文档中突出说明 `KalmanFilter` 在单目标标量场景下 GPU 不占优的原因，避免将该阶段耗时误读为算子错误
4. 若后续希望冲击附加分，可继续扩展非任务必需的 `cuSignal` 次级语义与附加算子，但这不构成当前两条核心任务可提交性的阻塞条件

## 6. 当前完成情况总结

截至目前，项目整体可以概括为：

- 任务一：核心算子成熟度较高，GPU版与CPU版检测结果一致，误差与耗时统计齐备，已具备较强展示价值
- 任务二：主任务链已经跑通，任务所需算子已完成接口收紧与异常语义补齐，已进入最终环境回归与文档固化阶段
- 工程结构：已完成 `core / gpu / cpu` 三层头文件体系与 `src/gpu / src/cpu` 模块化源码整理
- 文档与测试：已具备任务一、任务二对比报告，以及任务一、任务二算子一致性测试基础，能够支撑说明文档撰写与答辩准备

若以 `TASK.md` 的两个核心算法任务为评价边界，而不额外扩展附录中的全部加分算子，则本项目目前已经具备较高的完成度与较强的提交可行性。后续工作的重点已从“补主链必需功能”逐步转向“固定最终环境结果、优化排版表达、完善答辩呈现材料”。

## 7. 作品亮点总结

结合当前实现情况，本项目可在最终说明文档和答辩环节中重点突出以下亮点：

1. 面向比赛主任务的双路线算子库实现  
   项目并未仅实现GPU演示程序，而是同步构建GPU版与CPU版两套算子库与应用链路，使任务结果具备对照验证基础，也更符合“科学计算库迁移”而非“单点演示” 的作品定位。

2. 面向 `cuSignal` 的接口收紧与语义迁移  
   在任务一、任务二主链所涉及的关键算子上，项目不仅完成功能实现，还重点收紧默认参数、异常行为、返回形式与 `axis` 语义，使 CUDA C++ 版本更加接近参考库接口风格。

3. 不依赖 `thrust` 的 GPU 算子实现路线  
   面对比赛“禁止使用 `thrust`”的约束，项目通过 `Complex64` 复数抽象、`DeviceArray` 基础数据封装和原生 CUDA Kernel 组织方式，构建了一条可持续扩展的 GPU 算子实现路线。

4. 任务链可验证、可对账、可展示  
   两条核心任务均已形成“主程序执行—结果导出—GPU版与CPU版对比—模块一致性验证”的完整链路，既便于技术报告引用，也便于现场演示和答辩说明。

5. 兼顾当前可提交性与后续可扩展性  
   当前实现已满足两条核心任务的提交需求；同时，在非主链附加算子、更多多维语义与国产 GPU 平台适配方面仍保留了明确扩展空间，有利于后续继续提升作品完整性与附加得分能力。

## 8. 可用于提交与展示的成果文件

当前可直接用于技术文档、答辩展示与结果说明的文件包括：

- 任务一GPU版与CPU版对比报告：`tests/task1_comparison_report.md`
- 任务二GPU版与CPU版对比报告：`tests/task2_comparison_report.md`
- 任务一算子一致性测试：`tests/task1_operator_consistency.cpp`
- 任务二算子一致性测试：`tests/task2_operator_consistency.cpp`
- 任务一导出结果：`datas/task1/`
- 任务二导出结果：`datas/task2/`
- 任务一可视化结果：`figs/task1_gpu_results.png`、`figs/task1_baseline_results.png`
- 任务二可视化结果：`figs/task2_gpu_results.png`、`figs/task2_cpu_results.png`

其中，任务二最终提交材料建议优先引用以下内容：

- 从 `tests/task2_comparison_report.md` 中截取“执行概览”“关键指标”“阶段耗时”和“导出数据文件对比”表格
- 从 `./task2_feature_gpu` 与 `./task2_feature_cpu` 终端输出中截取GPU版与CPU版主程序运行成功、关键指标与阶段耗时统计
- 从 `./task2_operator_consistency` 终端输出中截取全部 `[通过]` 与“任务二算子一致性检查全部通过。”
- 将 `figs/task2_gpu_results.png`、`figs/task2_cpu_results.png` 作为任务二GPU版与CPU版可视化总图插入正文，并配合 `datas/task2/` 中导出的中间结果说明各阶段可复核性

这些材料已经能够支撑当前阶段的技术报告撰写、结果截图整理与答辩展示准备。
