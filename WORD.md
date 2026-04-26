# 重要内容预览页

本作品围绕“GPU 芯片的信号处理加速库及算法开发”这一主题，完成了面向任务一、任务二以及附录额外算子的 C++/CUDA 信号处理算子库开发，并构建了与 GPU 算子严格对应的 CPU 验证版本。整体工作并非只完成两个演示程序，而是以两个任务为牵引，沉淀出一套接口统一、结构清晰、可独立验证的 `cuSignal` 风格 C++ 算子库。

本页重点概括的是**整个算子库本身的亮点**，并直接回答“本作品实现了哪些算子、附录补齐了哪些模块、与 `cuSignal` 对齐到什么程度、两个任务最终得到什么结果”这几个核心问题：

1. **两个任务主链算子覆盖完整**  
   - 任务一实际实现并调用了 `pulse_compression`、`pulse_doppler`、`ca_cfar`、`cfar_alpha`、`ambgfun`。  
   - 任务二实际实现并调用了 `chirp`、`gausspulse`、`square`、`firwin`、`hamming`、`firfilter`、`gauss_spline`、`hilbert`、`fm_demod`、`correlate`、`spectrogram`、`morlet`、`cwt`、`argrelextrema/argrelmax`、`KalmanFilter`。

2. **附录额外算子覆盖较宽**  
   除主链外，项目还补充实现了 `cubic`、`quadratic`、`firwin2`、`firfilter2`、`lfilter_zi`、`hilbert2`、`freq_shift`、`detrend`、`wiener`、`resample`、`upfirdn`、`resample_poly`、`decimate`、`sosfilt`、`channelize_poly`、`correlate2d`、`correlation_lags`、`stft`、`csd`、`istft`、`lombscargle`、`vectorstrength`、`linspace`、`sawtooth`、`unit_pulse`、`qmoflet`、`cwtlet`、`argrelmin`、`blackman`、`general_cosine`、`general_gaussian`、`hanning`、`kaiser`、`parzen`、`taylor`、`triang` 等附录模块算子。

3. **整体与 `cuSignal` 的对齐程度较高**  
   当前实现遵循“任务主链严格可用、CPU/GPU 接口严格一致、常用 `cuSignal` 参数语义尽量对齐”的原则：  
   - 任务一、任务二主链算子在命名、参数顺序、默认值、返回结构上已基本完成对齐；  
   - 附录算子已覆盖常用公开接口，重点补齐了 `axis`、2D/ND 输入和异常输入保护；  
   - 少数扩展接口当前仍以 `float32` 与常用参数范围为主；  
   - `KalmanFilter` 为任务二扩展模块，目标是项目内 CPU/GPU 接口严格一致，不直接对应 `cuSignal` 官方公开模块。

4. **统一的 CPU/GPU 算子接口体系**  
   全库在 `include/cusignal/cpu/` 与 `include/cusignal/gpu/` 下分别组织 CPU 与 GPU 头文件，函数命名、参数顺序、默认值和返回结构尽量保持一致，使同一算子可以在两套后端下平行调用。

5. **统一的核心数据抽象层**  
   算子库没有直接把 `std::vector`、`std::complex<float>`、裸 `cudaMalloc` 指针暴露到所有模块，而是通过 `HostArray`、`DeviceArray` 和 `Complex64` 形成稳定的公共接口层，显著降低了 CPU/GPU 双实现时的接口割裂风险。该抽象层的具体优势主要体现在以下方面：
   - `HostArray` 与 `DeviceArray` 均显式保存 `shape` 与元素总数，使一维、二维和 ND 输入可以在统一容器下传递，避免每个算子重复维护长度、行列数和展平索引规则。
   - `DeviceArray` 采用 RAII 方式管理显存生命周期：构造时集中执行 `cudaMalloc`，析构时统一执行 `cudaFree`，从而把显存释放绑定到对象生命周期，降低异常退出、提前返回或多分支逻辑导致的显存泄漏风险。
   - `DeviceArray` 明确禁用拷贝构造和拷贝赋值，避免多个对象同时持有同一块显存指针造成重复释放，也避免无意间发生昂贵的隐式显存拷贝。
   - `DeviceArray` 提供移动构造和移动赋值语义：函数返回临时数组或算子之间传递中间结果时，可以直接转移显存所有权，而不是重新分配和复制数据；移动后原对象指针会被置空，确保析构时不会重复释放同一块显存。
   - `Complex64` 统一 CPU/GPU 复数表示，使复数数据可以在主机端容器、设备端容器和 `.npy` 导出之间保持一致布局，减少类型转换和 ABI 不一致带来的隐性错误。
   因此，核心数据抽象层不仅提升了接口整洁度，也直接服务于稳定性、资源安全和算子组合效率。

6. **GPU 原生实现导向明确**  
   算子库的 GPU 侧以 CUDA Kernel 与 `cuFFT` 为主要实现手段，严格避免使用 `thrust`，并持续审计 GPU 路径，避免出现“接口在 GPU、计算在 CPU”的伪 GPU 实现。

7. **两个任务的算法结果明确且可量化**  
   - 任务一最终稳定检测到 `1` 个目标，距离索引为 `2666`，物理距离约为 `7998 m`，主链 RMSE 保持在较低量级。  
   - 任务二最终检测到 `3` 个显著峰值，首个特征点索引为 `846`、时间为 `0.846 s`，`Kalman` 跟踪均值约为 `16.48 Hz`，频谱矩阵和小波矩阵与 CPU 基准保持稳定一致。  
   这说明本项目完成的不是单点演示，而是一套能够支撑任务闭环验证的算子库。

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

这一层并不是简单的“数据容器”，而是整个算子库能够稳定扩展的基础。它主要解决了三个关键问题：

1. **统一复数表达问题**  
   CPU 侧天然倾向于使用 `std::complex<float>`，GPU 侧则常见 `cuComplex` 或自定义 `float2`。如果两侧直接采用不同复数类型，那么公共头文件、算子签名、测试代码和导出逻辑都会被迫分裂。本项目通过 `Complex64` 提供统一的实部/虚部访问、共轭、模长和极坐标构造接口，使 CPU/GPU 在接口层使用同一种复数抽象。

2. **统一多维数组接口问题**  
   任务一和任务二虽然主链中很多数据是一维或二维，但从库设计角度看，`spectrogram`、`stft`、`correlate`、`firfilter`、`argrelextrema` 等算子都需要逐步支持 `axis` 和 2D/ND 输入。若仅依赖裸指针或单纯的一维长度，很难在库级接口上保留形状信息。本项目的 `HostArray` 与 `DeviceArray` 在构造时都显式保存 `shape`，从而让上层算子能够统一处理批维、轴变换和多维输出。

3. **统一主机/设备搬运语义问题**  
   若每个模块都自行维护 `cudaMalloc`、`cudaMemcpy` 和 shape 解释逻辑，不仅容易出错，也难以形成统一的错误处理与测试风格。`DeviceArray` 将显存分配、释放、移动语义和主机—设备数据搬运都集中封装，降低了算子实现层的样板代码数量。

下面给出三段最关键的核心数据层源码。

**（a）统一复数类型 `Complex64`**

文件：`include/cusignal/core/complex.h`

```cpp
struct Complex64 {
    float x;
    float y;

    __host__ __device__ Complex64(float real = 0.0f, float imag = 0.0f)
        : x(real), y(imag) {}

    __host__ __device__ float real() const { return x; }
    __host__ __device__ float imag() const { return y; }
};

__host__ __device__ inline Complex64 conj(const Complex64& value) {
    return Complex64(value.x, -value.y);
}

__host__ __device__ inline float norm(const Complex64& value) {
    return value.x * value.x + value.y * value.y;
}
```

这段代码的意义在于：`Complex64` 同时具有 `__host__` 和 `__device__` 属性，因此 CPU 与 GPU 代码都可以直接复用同一套复数运算接口。

**（b）CPU 侧数组封装 `HostArray<T>`**

文件：`include/cusignal/core/host_array.h`

```cpp
template <typename T>
class HostArray {
public:
    explicit HostArray(const std::vector<size_t>& shape)
        : m_shape(shape),
          m_size(std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>())),
          m_data(m_size) {}

    size_t size() const { return m_size; }
    const std::vector<size_t>& shape() const { return m_shape; }

    void from_host(const std::vector<T>& values) {
        if (values.size() != m_size) {
            throw std::runtime_error("Size mismatch!");
        }
        m_data = values;
    }
};
```

这里最关键的不是 `std::vector` 本身，而是 `HostArray` 在内部同时维护了 `shape` 与扁平存储 `m_data`。这使 CPU 参考实现可以在保持简单内存模型的同时，支持多维输入输出和 shape 校验。

**（c）GPU 侧数组封装 `DeviceArray<T>`**

文件：`include/cusignal/core/device_array.h`

```cpp
template <typename T>
class DeviceArray {
private:
    T* d_data;
    size_t m_size;
    std::vector<size_t> m_shape;

public:
    explicit DeviceArray(const std::vector<size_t>& shape)
        : d_data(nullptr), m_shape(shape) {
        m_size = std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());
        if (m_size > 0) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_data), m_size * sizeof(T));
            if (err != cudaSuccess) {
                throw std::runtime_error("CUDA Malloc Failed! Insufficient VRAM.");
            }
        }
    }

    void to_device(const std::vector<T>& h_data) {
        if (h_data.size() != m_size) throw std::runtime_error("Size mismatch!");
        cudaMemcpy(d_data, h_data.data(), m_size * sizeof(T), cudaMemcpyHostToDevice);
    }

    void to_host(std::vector<T>& h_data) const {
        if (h_data.size() != m_size) h_data.resize(m_size);
        cudaMemcpy(h_data.data(), d_data, m_size * sizeof(T), cudaMemcpyDeviceToHost);
    }
};
```

`DeviceArray` 的价值在于：它把 GPU 内存分配、数据搬运、多维 shape 信息和移动语义封装进统一对象中。这样算子实现层只需要关注“如何计算”，而不需要在每个函数里重复编写显存生命周期管理代码。

综上，核心数据层不是附属代码，而是整个算子库能够做到“CPU/GPU 接口严格一致、支持多维 shape、便于一致性检验”的底层基础设施。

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

本项目的软件栈围绕“C++ 主体实现、CUDA 原生加速、Python 仅用于结果汇总”这一原则展开，既保证了算子库主体的独立性，也保证了评测过程中的结果可复现性。具体如下：

- **语言**：C++ / CUDA C++
- **GPU 基础库**：CUDA Runtime、`cuFFT`
- **CPU 基础库**：C++ 标准库
- **数据读写**：`cnpy`
- **构建系统**：CMake
- **开发验证环境**：基于 CUDA 11.7 兼容环境完成开发、编译与功能验证
- **报告自动化脚本**：Python（仅用于汇总测试结果、生成对比报告，不参与 CPU/GPU 实际计算）

## 2.3 统一复数与数组设计

### `Complex64`

项目统一使用 `Complex64` 作为公共复数接口类型，其设计目的主要体现在以下几个方面：

1. 避免 CPU 使用 `std::complex<float>`、GPU 使用 `cuFloatComplex` 后导致公共接口割裂；
2. 使公共头文件中的 CPU/GPU 算子签名能够严格一致；
3. 便于在主机端与设备端共享同一套复数运算逻辑；
4. 有利于测试与导出流程直接复用。

统一复数类型的引入，使项目可以在公共头文件、算子签名、测试用例和导出逻辑中始终保持一致的复数表达方式，为 CPU/GPU 双实现并行开发提供了稳定基础。

### `HostArray` / `DeviceArray`

`HostArray` 与 `DeviceArray` 构成了算子库的统一数组抽象层，其价值主要体现在：

1. 保留 shape 信息，便于统一支持 1D、2D 以及 N 维数据处理；
2. 统一输入输出风格，减少不同模块之间的接口分裂；
3. 便于一致性检验程序构造 CPU/GPU 镜像输入并逐项对比；
4. 使应用层能够聚焦任务编排，而不必重复处理底层数据组织与搬运细节。

## 2.4 项目文件组织

从评审可读性与工程维护性出发，项目按模块进行组织，而不是围绕单个任务临时堆叠源码。典型文件如下：

- 雷达工具：`include/cusignal/gpu/radartools.h`、`include/cusignal/cpu/radartools_cpu.h`
- 滤波器：`include/cusignal/gpu/filtering.h`、`include/cusignal/cpu/filtering_cpu.h`
- 谱分析：`include/cusignal/gpu/spectral.h`、`include/cusignal/cpu/spectral_cpu.h`
- 波形：`include/cusignal/gpu/waveforms.h`、`include/cusignal/cpu/waveforms_cpu.h`

这种组织方式使技术文档章节、头文件接口与源文件实现能够直接对应，便于快速定位各个算子的声明、实现与测试入口。

## 2.5 并行计算实现细节

按照赛题要求，算子库的主体计算均采用 C++/CUDA C++ 实现，GPU 侧以 CUDA Runtime 与 `cuFFT` 为基础，围绕信号处理中最具并行价值的计算单元进行拆分和加速。整体上，本项目的并行实现主要体现为以下几类：

1. **逐点型并行计算**  
   对于窗函数生成、波形生成、幅值变换、相位处理、频移、峰值条件判断等逐样本独立度较高的操作，GPU 侧采用“一线程对应一个或一组采样点”的方式展开计算。这类实现方式能够充分利用 GPU 大量线程并发的优势，同时保持实现逻辑清晰，便于与 CPU 参考路径逐项对照。

2. **频域变换型并行计算**  
   对于 `pulse_compression`、`pulse_doppler`、`spectrogram`、`stft`、`istft`、`ambgfun` 等高度依赖 FFT 的算子，项目统一将频域变换部分建立在 `cuFFT` 之上。这样既能够减少手写频域核心的复杂度，也能够把优化重点集中在窗函数施加、谱搬移、批次组织、输出整形等更贴近信号处理语义的部分。

3. **批处理矩阵型并行计算**  
   对于二维回波矩阵、时频矩阵、小波系数矩阵以及多段分帧数据，本项目在公共数据层中显式保留 shape 信息，在 GPU 侧按“批次 × 轴向长度”的方式展开。这样既能支持任务一中的距离—多普勒矩阵处理，也能支持任务二中的分帧谱分析、2D/ND `axis` 语义以及附录算子的批处理输入。

4. **主机—设备协同的数据组织**  
   项目并未把数据组织逻辑散落在各个算子中，而是通过 `DeviceArray<T>` 封装显存分配、数据搬运和 shape 元信息，使 GPU 算子更聚焦于计算本身。对评审而言，这一点能够直接体现为：应用层代码较为简洁，而 GPU 核心实现集中在算子层，便于观察并行策略是否合理。

5. **CPU/GPU 同接口、异后端的对照实现**  
   所有核心算子均优先保证 CPU/GPU 接口一致，再分别给出纯 CPU 与纯 GPU 后端。这样的结构有两个直接收益：一是便于精度对比，二是便于在后续国产平台迁移时替换底层后端而保持上层接口稳定。

从实际实现效果看，任务一中的脉冲压缩、模糊函数分析，任务二中的频谱分析、小波分析和多域特征提取阶段，都已经体现出较明显的 GPU 并行收益；而低维、小样本、强递推特征的模块则更多体现为“语义正确、接口统一、具备进一步优化空间”的工程状态。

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

为便于统一阅读，以下主链算子均按照“功能说明—GPU 常用接口—CPU 常用接口—GPU/CPU 扩展接口—输入输出说明—GPU 实现思路—CPU 实现思路—源码摘录—对齐情况”的结构展开说明。

## pulse_compression

### 3.1 功能说明

`pulse_compression` 用于对二维雷达回波矩阵执行匹配滤波，把宽脉冲能量压缩到更窄的距离单元中，从而提升距离分辨率。

### 3.2 GPU 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize = false,
    const std::string& window = "",
    int nfft = 0);
```

### 3.3 CPU 常用接口

```cpp
cusignal::core::HostArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    const cusignal::core::HostArray<cusignal::core::Complex64>& template_,
    bool normalize = false,
    const std::string& window = "",
    int nfft = 0);
```

### 3.4 GPU/CPU 重载接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& template_,
    bool normalize,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);
```

```cpp
cusignal::core::HostArray<cusignal::core::Complex64> pulse_compression(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    const cusignal::core::HostArray<cusignal::core::Complex64>& template_,
    bool normalize,
    const cusignal::core::HostArray<float>* window,
    int nfft = 0);
```

### 3.5 输入参数与输出结果

- `x`：二维复数回波矩阵，形状为 `[num_pulses, samples_per_pulse]`
- `template_`：一维复数参考发射波形
- `normalize`：是否做能量归一化
- `window`：窗函数名称
- `nfft`：FFT 长度，取 `0` 时使用默认长度

输出为二维复数矩阵，表示脉冲压缩后的距离向结果。

### 3.6 GPU 实现思路

GPU 版本位于 `src/gpu/radartools/pulse_compression.cu`。实现上以“脉冲批处理 + 频域匹配滤波”为主线：首先在设备端完成参考波形的窗函数加权、共轭和必要的零填充准备；随后将二维回波矩阵按脉冲维组织为批处理输入，通过 `cuFFT` 执行批量正变换，在频域完成逐点复乘，最后经逆变换恢复距离向压缩结果。该设计将原本代价较高的时域相关运算转换为规则的频域并行流程，既保持了匹配滤波的数学语义，也充分利用了 GPU 在批量 FFT 与逐点复数乘法上的吞吐优势。

### 3.7 CPU 实现思路

CPU 版本位于 `src/cpu/radartools/pulse_compression.cpp`。实现上直接按匹配滤波定义展开：针对每个脉冲、每个距离单元和每个参考波形抽头做显式复数乘加，必要时叠加窗函数与归一化控制。该版本不刻意追求极致性能，而是保持计算路径与数学公式的一一对应关系，从而为 GPU 结果提供可追溯、可解释的参考基准。

### 3.8 代表性源码（CPU 参考实现）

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

### 3.9 在任务一中的作用

该算子是任务一的第一步核心算子，输出结果直接作为 `pulse_doppler` 的输入。

### 3.10 与 cuSignal 对齐情况

- 已对齐部分：常用接口 `x + template_ + normalize + window + nfft` 已在 CPU/GPU 两侧统一实现，支持字符串窗函数和显式窗数组两种调用方式。
- 对齐结论：在任务一主链及当前一致性检验范围内，该算子的接口与功能已经完成对齐。
- 尚待扩展部分：现有实现主要面向“二维回波矩阵 + 一维参考波形”的雷达场景，尚未进一步扩展到更宽的数据类型集合与更高维通用批处理输入。

## pulse_doppler

### 功能说明

`pulse_doppler` 对脉冲压缩结果沿慢时间维执行加窗和 FFT，得到距离—多普勒矩阵，用于提取目标的多普勒频移信息。

### 3.11 GPU 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const std::string& window = "",
    int nfft = 0);
```

### 3.12 CPU 常用接口

```cpp
cusignal::core::HostArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    const std::string& window = "",
    int nfft = 0);
```

### 3.13 GPU/CPU 重载接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    const cusignal::core::DeviceArray<float>* window,
    int nfft = 0);
```

```cpp
cusignal::core::HostArray<cusignal::core::Complex64> pulse_doppler(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    const cusignal::core::HostArray<float>* window,
    int nfft = 0);
```

### 3.14 输入参数与输出结果

- `x`：二维复数矩阵，一般为脉冲压缩输出
- `window`：慢时间维窗函数
- `nfft`：多普勒 FFT 长度

输出为二维复数距离—多普勒矩阵。

### 3.15 GPU 实现思路

GPU 版本位于 `src/gpu/radartools/pulse_doppler.cu`。实现上首先沿慢时间维对每个距离单元对应的脉冲序列施加窗函数，然后将距离单元视为批次、将脉冲序列视为变换轴，调用 `cuFFT` 完成批量多普勒谱计算，最终输出统一布局的距离—多普勒矩阵。该实现的关键不在于单次 FFT 本身，而在于如何降低批处理组织、内存重排和输出布局转换的额外开销，从而保证多普勒处理阶段真正体现 GPU 的并行收益。

### 3.16 CPU 实现思路

CPU 版本位于 `src/cpu/radartools/pulse_doppler.cpp`。实现上对每个距离单元显式执行慢时间 DFT：先完成窗函数加权，再对所有脉冲样本逐项累加复指数旋转项，得到各多普勒频点响应。该版本虽然复杂度高于 FFT 实现，但每一步都与多普勒处理的物理定义直接对应，因此非常适合用作 GPU 结果的精度参考与算法说明依据。

### 3.17 代表性源码（CPU 参考实现）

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

### 3.18 在任务一中的作用

该算子输出的距离—多普勒矩阵经过功率提取后，用于确定最强目标所在多普勒通道。

### 3.19 与 cuSignal 对齐情况

- 已对齐部分：`window` 与 `nfft` 的常用接口、CPU/GPU 同名调用形式以及任务一所需的二维输入语义均已对齐。
- 对齐结论：任务一主链所需接口已经完成对齐。
- 尚待扩展部分：现有实现以典型二维雷达矩阵为主，尚未继续扩展为更一般的任意轴慢时间处理接口。

## ca_cfar

### 功能说明

`ca_cfar` 用于动态估计检测门限并输出检测掩码，是任务一中完成目标自动检测的核心步骤。

### 3.20 GPU 常用接口

```cpp
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa = 1e-3f);
```

### 3.21 CPU 常用接口

```cpp
std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa = 1e-3f);
```

### 3.22 GPU/CPU 重载接口

```cpp
std::tuple<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<uint8_t>>
ca_cfar(
    const cusignal::core::DeviceArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa = 1e-3f);
```

```cpp
std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa = 1e-3f);
```

### 3.23 输入参数与输出结果

- `x`：输入功率序列或功率矩阵
- `num_guard_cells`：保护单元数
- `num_train_cells`：训练单元数
- `pfa`：目标虚警率

输出：

- `threshold`：门限数组
- `mask`：检测掩码

### 3.24 GPU 实现思路

GPU 版本位于 `src/gpu/radartools/ca_cfar.cu`。实现上将每个待检单元映射为独立计算任务，在设备端并行统计其两侧训练单元的能量均值，并结合 `cfar_alpha` 动态生成检测门限和二值掩码。该算子的关键难点不在数学公式本身，而在于滑动窗口访问的高效实现、边界区间的稳健处理以及阈值数组与掩码数组的协同输出；因此 GPU 设计重点放在减少重复访存和保持检测语义一致上。

### 3.25 CPU 实现思路

CPU 版本位于 `src/cpu/radartools/ca_cfar.cpp`。实现上采用标准 CA-CFAR 顺序扫描流程：以待检单元为中心，显式排除保护单元，对左右训练单元求和并计算平均噪声功率，再经门限缩放得到检测阈值。该实现完整保留了 CA-CFAR 的判决逻辑，便于逐点检查检测行为是否符合预期。

### 3.26 代表性源码（CPU 参考实现）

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

### 3.27 在任务一中的作用

在本项目中，`ca_cfar` 作用于“最强多普勒通道”的距离向功率序列，随后再结合 NMS 完成目标凝聚。

### 3.28 与 cuSignal 对齐情况

- 已对齐部分：一维 CA-CFAR 常用接口、二维 guard/reference 重载接口、`pfa` 门限缩放逻辑以及 CPU/GPU 一致性输出均已实现。
- 对齐结论：任务一使用的 CA-CFAR 接口已经完成对齐。
- 尚待扩展部分：现有实现覆盖比赛所需的 CA-CFAR 能力，尚未继续扩展到 OS-CFAR、GO-CFAR 等其他恒虚警变体。

## cfar_alpha

### 功能说明

`cfar_alpha` 根据虚警率和训练单元数计算 CA-CFAR 门限缩放系数，是 `ca_cfar` 的关键数学基础。

### 3.29 GPU 常用接口

```cpp
float cfar_alpha(float pfa, int n);
```

### 3.30 CPU 常用接口

```cpp
float cfar_alpha(float pfa, int n);
```

### 3.31 输入参数与输出结果

- `pfa`：虚警概率
- `n`：训练单元数量

输出为一个浮点标量 `alpha`。

### 3.32 GPU/CPU 实现思路

`cfar_alpha` 属于标量门限系数计算函数，GPU 与 CPU 版本均按 CA-CFAR 理论公式直接求取门限缩放因子。虽然其计算量很小，但它在整个检测链中承担着“噪声估计到检测阈值”的参数桥接作用，因此两侧实现都以数值一致性和公式直接性为首要目标。

### 3.33 代表性源码

文件：`src/cpu/radartools/ca_cfar.cpp`

```cpp
float cfar_alpha(float pfa, int n) {
    return n * (std::pow(pfa, -1.0f / n) - 1.0f);
}
```

### 3.34 与 cuSignal 对齐情况

- 已对齐部分：`cfar_alpha(pfa, n)` 的数学接口和返回语义已经直接对齐主链所需形式。
- 对齐结论：该辅助算子已完成对齐。
- 尚待扩展部分：该函数功能相对单纯，现有版本已满足任务一的使用需求。

## ambgfun

### 功能说明

`ambgfun` 用于评估雷达发射波形的模糊函数，分析波形在距离延迟与多普勒频移两个维度上的分辨能力和耦合关系。

### 3.35 GPU 常用接口

```cpp
cusignal::core::DeviceArray<float> ambgfun(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    float fs,
    float prf,
    const cusignal::core::DeviceArray<cusignal::core::Complex64>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);
```

### 3.36 CPU 常用接口

```cpp
cusignal::core::HostArray<float> ambgfun(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    float fs,
    float prf,
    const cusignal::core::HostArray<cusignal::core::Complex64>* y = nullptr,
    const std::string& cut = "2d",
    float cutValue = 0.0f);
```

### 3.37 输入参数与输出结果

- `x`：输入参考波形
- `fs`：采样率
- `prf`：脉冲重复频率
- `y`：可选第二路波形
- `cut`：输出模式，可取 `"2d"`、`"delay"`、`"doppler"`
- `cutValue`：切片位置

输出为一维或二维浮点数组，具体取决于 `cut` 模式。

### 3.38 GPU 实现思路

GPU 版本位于 `src/gpu/radartools/ambgfun.cu`。实现上先在设备端按延迟维构造互相关切片，再对每一条延迟切片执行频域变换、谱中心搬移和幅值归一化处理，从而生成二维模糊函数矩阵或指定切片结果。该算子本质上是“延迟扫描 + 频域分析”的二维计算问题，天然适合映射为延迟维与频率维的并行计算，因此 GPU 版本能够高效完成整幅模糊函数图的评估。

### 3.39 CPU 实现思路

CPU 版本位于 `src/cpu/radartools/ambgfun.cpp`。实现上按延迟逐行构造互相关序列，再对每一行执行频域分析并生成对应的延迟—多普勒响应。CPU 路径保持了模糊函数定义中的“两信号延迟对齐 + 频移评估”逻辑，对于验证 `2d`、`delay`、`doppler` 三类输出模式的正确性尤为直观。

### 3.40 代表性源码（CPU 参考实现，2D 模式）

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

### 3.41 在任务一中的作用

任务一最终使用 `ambgfun` 对参考发射波形进行评估，并把结果导出为 `.npy` 文件，便于绘图与分析。

### 3.42 与 cuSignal 对齐情况

- 已对齐部分：`x/fs/prf/y/cut/cutValue` 的常用接口、`2d / delay / doppler` 三种输出模式以及 CPU/GPU 一致性语义均已实现。
- 对齐结论：任务一实际使用的 `ambgfun` 能力已经完成对齐。
- 尚待扩展部分：尚未继续封装更丰富的辅助坐标输出、显示层接口和更细粒度的归一化控制。

## 任务一算子讲解补充

为与任务二算子章节的讲解粒度保持一致，本节进一步从“工程实现重点”和“源码对应关系”两个角度对任务一算子做补充说明。任务一的核心特点是处理链更短，但单个算子计算密度更高，尤其是 `pulse_compression`、`pulse_doppler` 和 `ambgfun` 均包含批量频域计算或二维矩阵处理，因此更能体现雷达工具类算子的 GPU 加速价值。

| 算子 | 功能定位 | GPU 实现重点 | CPU 实现重点 | 源码位置 | 对齐状态 |
| --- | --- | --- | --- | --- | --- |
| `pulse_compression` | 匹配滤波与距离向压缩 | 批量 cuFFT、频域复乘、参考模板共轭与窗函数处理 | 按匹配滤波定义显式复数乘加，便于误差追踪 | `src/gpu/radartools/pulse_compression.cu`、`src/cpu/radartools/pulse_compression.cpp` | 任务一常用接口已对齐 |
| `pulse_doppler` | 慢时间维多普勒谱估计 | 按距离单元批处理慢时间 FFT，并处理输出布局 | 显式 DFT 计算多普勒频点，保留物理定义 | `src/gpu/radartools/pulse_doppler.cu`、`src/cpu/radartools/pulse_doppler.cpp` | 任务一二维矩阵语义已对齐 |
| `ca_cfar` | 恒虚警门限估计与检测掩码生成 | 每个 CUT 独立并行计算训练窗均值、门限和掩码 | 顺序扫描训练窗，便于核查边界和门限 | `src/gpu/radartools/ca_cfar.cu`、`src/cpu/radartools/ca_cfar.cpp` | 一维和二维常用接口已对齐 |
| `cfar_alpha` | CA-CFAR 门限缩放系数 | 标量公式直接计算，保证 GPU/CPU 参数一致 | 同公式直接计算 | `src/gpu/radartools/ca_cfar.cu`、`src/cpu/radartools/ca_cfar.cpp` | 数学语义已对齐 |
| `ambgfun` | 模糊函数评估 | 延迟扫描、频域分析、谱搬移和归一化并行组织 | 按延迟逐行构造互相关并执行频域评估 | `src/gpu/radartools/ambgfun.cu`、`src/cpu/radartools/ambgfun.cpp` | `2d/delay/doppler` 输出模式已对齐 |

从接口角度看，任务一 GPU 与 CPU 算子均采用相同的参数组合和返回类型，仅在容器类型上分别使用 `DeviceArray` 与 `HostArray`。从实现角度看，GPU 版本优先把批量 FFT、逐点复乘、滑窗检测和二维矩阵评估放在设备端完成；CPU 版本则保持纯 C++ 计算路径，不调用 CUDA API、CUDA Kernel 或 CUDA 库函数，承担精度基准作用。

这类设计使任务一具备两层可验证性：第一，主程序能够输出最终检测目标、距离索引和阶段耗时；第二，一致性测试能够逐算子比较 GPU 与 CPU 的中间矩阵、门限和检测掩码，避免只验证最终结果而遗漏中间算子误差。

## 算法结果分析

### 3.43 结果正确性

任务一 GPU 与 CPU 主链路均成功运行，且最终检测结果完全一致：

- 目标通道索引：`21`
- 检测目标数量：`1`
- 目标距离索引：`2666`
- 物理距离：`7998 m`

### 3.44 关键指标达标情况

为便于在正式文档中直接展示任务一主链的关键指标达标情况，正文采用表 3-1 对 GPU 与 CPU 在最终检测结果和核心中间结果上的一致性表现进行集中汇总。该表可作为任务一结果正确性的直接证据。

| 指标项 | GPU结果 | CPU结果 | 误差指标 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 目标通道索引 | `21` | `21` | `0` | 一致 |
| 检测目标数量 | `1` | `1` | `0` | 一致 |
| 目标距离索引 | `2666` | `2666` | `0` | 一致 |
| 物理距离 | `7998 m` | `7998 m` | `0` | 一致 |
| 脉冲压缩矩阵 | - | - | RMSE=`1.6598e-06` | 达标 |
| 多普勒矩阵 | - | - | RMSE=`1.00079e-05` | 达标 |
| CA-CFAR 阈值/掩码 | - | - | RMSE=`9.53908e-07` | 达标 |
| 模糊函数矩阵 | - | - | RMSE=`6.10e-07` | 达标 |

表 3-1 任务一主链关键指标对比结果（以 CPU 结果为基准）。

### 3.45 误差分析

以 CPU 实现为基准，任务一 GPU 结果的关键误差如下：

- 脉冲压缩 RMSE：`1.6598e-06`
- 多普勒处理 RMSE：`1.00079e-05`
- CA-CFAR RMSE：`9.53908e-07`
- 模糊函数矩阵 RMSE：`6.10e-07`

这些结果说明 GPU 实现与 CPU 实现在数值上保持了较高一致性。

从误差量级可以看出，任务一中各关键算子的 GPU 结果均稳定维持在较低误差水平，说明主链路不仅在最终检测结果上保持一致，在中间特征矩阵与检测门限等核心数据项上也具备良好的数值对齐能力。

进一步从任务链角度分析，任务一的最终输出并不是单一后处理脚本给出的结果，而是由多级算子共同收敛得到：脉冲压缩首先把目标能量聚焦到距离向；多普勒处理在慢时间维增强目标通道；CA-CFAR 根据局部噪声自适应生成检测门限；最后再通过 NMS 将连续检测区域凝聚为单个目标。因此，最终“检测到 1 个目标”不仅说明峰值位置正确，也说明前级矩阵计算、功率提取、门限估计和目标凝聚逻辑之间保持一致。

与任务二相比，任务一链路更偏向雷达专用处理，结果评价更集中在目标检测是否准确、目标距离是否正确以及核心矩阵是否与 CPU 基准对齐。当前检测目标距离约为 `7998 m`，与设定的 `8000 m` 目标距离仅存在由采样栅格引入的离散化差异，属于合理范围。

#### GPU/CPU 对应子图逐对分析

正式排版时，任务一的 GPU 与 CPU 对应子图可以按同一处理阶段成对放置。除“发射波形”和“回波信号”属于共同输入数据外，其余子图标题均在图中明确标注 GPU 或 CPU，便于评委直接判断当前子图属于哪一条执行链路。

1. 发射波形对子图  
   发射波形是 GPU 与 CPU 两条链路共同读取的基准输入，不属于某一侧单独计算结果，因此图题不额外标注 GPU 或 CPU。从图中可以看出，两张图呈现相同的 LFM 发射信号形态，波形包络和振荡结构一致，说明后续脉冲压缩、模糊函数和目标检测均基于同一参考波形展开。

2. 回波信号对子图  
   回波矩阵同样来自统一输入数据，GPU 与 CPU 处理链路在进入算子计算前使用完全一致的回波样本。从图中可以看出，两张图中的回波能量分布和噪声起伏形态一致，说明目标回波和噪声叠加后的原始观测数据没有差异，后续结果差异不会来自输入数据不一致。

3. 脉冲压缩距离像对子图  
   从图中可以看出，GPU 与 CPU 的脉冲压缩距离像均在 `8000 m` 附近形成清晰主峰，目标能量被压缩并聚焦到同一距离单元。两张图主峰位置一致、旁瓣结构接近，说明 GPU 端参考波形共轭、频域复乘、逆变换和归一化处理均与 CPU 路径对齐。

4. Range-Doppler 功率热力图对子图  
   该对子图用于比较 GPU 与 CPU 在慢时间维 FFT 后得到的距离—多普勒能量分布。从图中可以看出，两张图中目标能量集中在相同距离单元和相同多普勒通道附近，图中标出的目标通道均为 `21`，说明多普勒处理没有发生通道偏移或转置布局错误。

5. CA-CFAR 检测判决对子图  
   GPU 与 CPU 的 CFAR 子图同时展示检测信号、动态门限和最终目标标记。从图中可以看出，两张图中目标峰均位于距离索引 `2666` 附近，对应物理距离约 `7998 m`，且最终均凝聚为单个目标，说明训练单元、保护单元、门限缩放和 NMS 目标凝聚逻辑在两条链路上保持一致。

6. LFM Chirp 模糊函数对子图  
   模糊函数对子图用于比较发射波形在时延—多普勒平面上的分辨特性。从图中可以看出，GPU 与 CPU 的能量主瓣位置、主瓣形态和整体分布保持一致，说明 GPU 侧二维模糊函数计算在延迟索引、频移索引和归一化处理上与 CPU 参考语义一致。

### 3.46 性能分析

任务一中 GPU 加速最明显的算子主要是 FFT 或批处理结构占主导的模块：

- `pulse_compression`：GPU `291 ms`，CPU `7005 ms`
- `ambgfun`：GPU `3 ms`，CPU `21006 ms`

这表明任务一的性能收益主要来自频域匹配滤波、多普勒谱计算和模糊函数评估等高并行度阶段，而非简单的流程调度优化。对于评审而言，这一点能够直接体现出 GPU 加速在任务一中的实际工程价值。

### 3.47 图表与截图引用说明

为便于正式技术文档排版，任务一图表与截图按以下方式组织：

1. 图 3-1：任务一 GPU 主链结果图，来源 `figs/task1_gpu_results.png`
2. 图 3-2：任务一 CPU 主链结果图，来源 `figs/task1_cpu_results.png`
3. 表 3-1 或图 3-3：任务一 GPU/CPU 对比报告摘录，来源 `tests/task1_comparison_report.md`

对应图注可写为：

- 图 3-1 任务一 GPU 主链运行结果与关键中间数据可视化，包含发射波形、回波信号、脉冲压缩结果、多普勒矩阵、CFAR 检测结果和模糊函数评估。
- 图 3-2 任务一 CPU 主链运行结果与关键中间数据可视化，展示与 GPU 版本相同的数据项，用于说明 CPU 基准链路的可复核性。
- 图 3-3 任务一 GPU/CPU 对比报告摘录与误差指标汇总，以 CPU 结果为基准展示检测目标、距离索引、RMSE 和相对误差。

图表中至少同时体现以下信息，以保证关键指标达标情况清晰可见：

- GPU 与 CPU 最终检测目标数量、目标距离索引、物理距离；
- `pulse_compression`、`pulse_doppler`、`ca_cfar`、`ambgfun` 的 RMSE；
- GPU/CPU 阶段耗时或总耗时对比；
- 一致性检验结论为“通过”的终端输出或对应报告摘要。

---

# 四、任务二：多域特征提取定位算法

任务二构建的是一个典型的多域联合信号处理链路：

**三波形组合回波 → FIR 滤波去噪 → B 样条平滑 → 多域特征提取 → 特征融合 → 峰值定位 → Kalman 参数估计**

任务二比任务一覆盖的算子类别更多，更能体现算子库的系统性。

与任务一相比，任务二不仅涉及更多模块类型，还同时覆盖了时域、频域、调制域和时频联合域的特征提取流程。因此，该任务更能体现算子库接口统一、模块复用以及多算子协同工作的工程能力。

## waveforms

任务二在波形生成阶段实际使用了三种波形：

- `chirp`
- `gausspulse`
- `square`

### 4.1 GPU 常用接口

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

### 4.2 CPU 常用接口

```cpp
cusignal::core::HostArray<float> chirp(
    const cusignal::core::HostArray<float>& t,
    float f0, float t1, float f1,
    const std::string& method = "linear",
    float phi = 0.0f,
    bool vertex_zero = true);

cusignal::core::HostArray<float> gausspulse(
    const cusignal::core::HostArray<float>& t,
    float fc,
    float bw = 0.5f,
    float bwr = -6.0f);

cusignal::core::HostArray<float> square(
    const cusignal::core::HostArray<float>& t,
    float duty = 0.5f);
```

### 4.3 GPU 实现思路

GPU 版本位于 `src/gpu/waveforms/`。`chirp`、`gausspulse` 与 `square` 的共同特点是输出样本之间不存在数据相关性，因此 GPU 侧采用典型的逐样本数据并行模型：每个线程负责一个采样点，依据时间轴和波形参数直接计算对应幅值。该实现模式线程映射明确、访存连续、控制分支较少，能够以很低的调度成本快速完成长时间序列波形生成。

### 4.4 CPU 实现思路

CPU 版本位于 `src/cpu/waveforms/waveforms.cpp`。实现上按照各类波形的解析表达式逐样本计算输出值，重点保留参数语义与理论公式之间的直接对应关系。该路径虽然不具备 GPU 的吞吐优势，但在波形验证和误差对账中具有良好的可解释性。

### 4.5 代表性源码（CPU 参考实现）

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

### 4.6 输入输出说明

- `chirp`
  - `t`：时间轴采样点序列，决定输出长度和采样位置
  - `f0`：起始频率
  - `t1`：扫频结束时间
  - `f1`：结束频率
  - `method`：扫频方式，任务二主用 `linear`
  - `phi`：附加初相，单位为度
  - `vertex_zero`：扩展扫频模型的顶点控制参数
- `gausspulse`
  - `t`：时间轴采样点序列
  - `fc`：中心频率
  - `bw`：相对带宽
  - `bwr`：带宽参考电平
- `square`
  - `t`：时间轴采样点序列
  - `duty`：占空比
- 输出：与输入时间轴等长的一维浮点波形数组

### 4.7 在任务二中的作用

这三种波形叠加形成目标信号，再叠加干扰与噪声构成接收回波。

更具体地说，`chirp` 提供连续扫频分量，`gausspulse` 提供局部脉冲特征，`square` 提供强非正弦周期分量。三者叠加后，后续滤波、解调、相关、频谱分析和小波分析都能在不同域上观察到稳定特征。

### 4.8 与 cuSignal 对齐情况

- 已对齐部分：`chirp`、`gausspulse`、`square` 的常用生成接口在 CPU/GPU 两侧保持一致，足以支持任务二信号模拟。
- 对齐结论：任务二主链所需波形接口已经完成对齐。
- 尚待扩展部分：`gausspulse` 的附加返回形式（如包络或正交分量）尚未继续扩展，现有版本以任务主链所需的实值主输出为主。

## filter_design

任务二在滤波器设计阶段使用 `firwin` 生成 FIR 系数。

### 4.9 GPU 常用接口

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

### 4.10 CPU 常用接口

```cpp
cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);
```

### 4.11 GPU/CPU 重载接口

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

```cpp
cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);
```

### 4.12 GPU 实现思路

GPU 版本位于 `src/gpu/filter_design/`。实现上先在设备端按目标带边构造理想滤波器冲激响应，再对每个抽头施加窗函数并根据需要执行增益归一化。由于各抽头之间不存在数据依赖，GPU 可按抽头索引并行完成系数生成；在滤波器长度较大、需频繁重建设计系数的场景下，该实现能够有效降低设计阶段时延。

### 4.13 CPU 实现思路

CPU 版本位于 `src/cpu/filter_design/fir_filter_design.cpp`。实现上采用经典窗口法逐抽头构造理想响应，并结合带边、过渡带和增益约束得到最终 FIR 系数。CPU 版本强调设计过程的可追溯性，便于对不同参数组合下的滤波器形态进行分析。

### 4.14 代表性源码（CPU 参考实现）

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

### 4.15 输入输出说明

- `numtaps`：滤波器抽头数，决定 FIR 长度
- `cutoff`：截止频率，可为单频率或多频带数组
- `width`：过渡带宽
- `window`：窗函数名称，任务二主用 `hamming`
- `pass_zero`：是否保留直流通带，也可表达带通/带阻语义
- `scale`：是否进行幅值归一化
- `nyq`：奈奎斯特频率兼容参数
- `fs`：采样率
- 输出：一维 FIR 系数数组，用于后续 `firfilter`

在任务二中，该算子负责生成去噪 FIR 系数。它直接位于回波模拟之后、时域滤波之前，其作用是先在前端抑制噪声和无关高频分量，为后续 Hilbert、解调和频谱分析提供更干净的输入。

### 4.16 与 cuSignal 对齐情况

- 已对齐部分：`firwin` 的常用单截止频率/多截止频率形式、`window`、`pass_zero`、`scale`、`nyq/fs` 接口均已提供。
- 对齐结论：任务二主链所需 `firwin` 能力已经完成对齐。
- 尚待扩展部分：极少数罕见带边组合与更宽数据类型支持仍可继续扩展；`firwin2` 已在附录模块中单独实现。

## windows

任务二在窗口函数阶段使用 `hamming`。

### 4.17 GPU 常用接口

```cpp
cusignal::core::DeviceArray<float> hamming(int M, bool sym = true);
```

### 4.18 CPU 常用接口

```cpp
cusignal::core::HostArray<float> hamming(int M, bool sym = true);
```

### 4.19 GPU/CPU 扩展接口

```cpp
cusignal::core::DeviceArray<float> general_cosine(
    int M,
    const std::vector<float>& a,
    bool sym = true);
```

```cpp
cusignal::core::HostArray<float> general_cosine(
    int M,
    const std::vector<float>& a,
    bool sym = true);
```

### 4.20 GPU 实现思路

GPU 版本位于 `src/gpu/windows/`。对于 `hamming` 与 `general_cosine`，设备端直接按样本索引并行计算窗函数值，并根据对称/周期参数完成边界处理。由于该类算子本质上是无状态的逐点函数评估，因此 GPU 版本实现稳定、开销可控，且可直接作为后续频谱分析与滤波设计算子的前置步骤。

### 4.21 CPU 实现思路

CPU 版本位于 `src/cpu/windows/windows.cpp`。实现上严格依据余弦窗定义逐点计算输出，并保留对对称性参数的直接控制。CPU 版本的价值主要体现在数值参考和公式验证上，便于核查 GPU 结果是否与理论窗函数一致。

### 4.22 代表性源码

文件：`src/cpu/windows/windows.cpp`

```cpp
cusignal::core::HostArray<float> hamming(int M, bool sym) {
    return general_cosine(M, {0.54f, -0.46f}, sym);
}
```

### 4.23 输入输出说明

- `M`：窗长
- `sym`：是否生成对称窗
- 输出：长度为 `M` 的一维窗函数数组

在任务二中，`hamming` 一方面用于 `firwin` 的滤波器设计，另一方面也服务于频谱及时频分析中的分帧加窗。它的作用是降低旁瓣泄漏，改善滤波器和谱估计的稳定性。

### 4.24 与 cuSignal 对齐情况

- 已对齐部分：`hamming` 及同模块通用窗函数调用方式已统一，任务二主链使用完全对齐。
- 对齐结论：任务二所需窗口接口已经完成对齐。
- 尚待扩展部分：GPU 侧 `general_cosine` 对系数个数保留工程上限，但不影响任务二实际使用的 `hamming`。

## filtering

任务二在该模块中主要使用：

- `firfilter`
- `hilbert`

### 4.25 GPU 常用接口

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

### 4.26 CPU 常用接口

```cpp
cusignal::core::HostArray<float> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    int axis = -1);

cusignal::core::HostArray<cusignal::core::Complex64> hilbert(
    const cusignal::core::HostArray<float>& x,
    int N = -1,
    int axis = -1);
```

### 4.27 GPU/CPU 扩展接口

```cpp
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis = -1);

cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert2(
    const cusignal::core::DeviceArray<float>& x,
    int N0 = -1,
    int N1 = -1);
```

```cpp
std::pair<cusignal::core::HostArray<float>, cusignal::core::HostArray<float>> firfilter(
    const cusignal::core::HostArray<float>& b,
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& zi,
    int axis = -1);

cusignal::core::HostArray<cusignal::core::Complex64> hilbert2(
    const cusignal::core::HostArray<float>& x,
    int N0 = -1,
    int N1 = -1);
```

### 4.28 GPU 实现思路

GPU 版本位于 `src/gpu/filtering/`。`firfilter` 以“轴向展开 + 批量卷积”为核心，对指定 `axis` 上的信号序列执行并行滑窗乘加；`hilbert` 则采用标准频域构造方法，通过 FFT、解析信号频谱掩模和逆 FFT 得到复解析信号。该模块的 GPU 优化重点在于多维 `axis` 语义的统一映射、批处理布局的组织以及频域工作区的复用效率。

### 4.29 CPU 实现思路

CPU 版本位于 `src/cpu/filtering/filtering.cpp`。`firfilter` 直接按 FIR 定义在时域执行乘加累积，`hilbert` 则沿 CPU 频域路径完成解析信号构造。CPU 侧实现优先保证维度语义、边界行为和输出形状的可验证性，适合作为多维输入场景下的对照基准。

### 4.30 代表性源码（CPU 参考实现）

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

### 4.31 输入输出说明

- `firfilter`
  - `b`：FIR 系数数组
  - `x`：待滤波信号，可为 1D/2D/ND
  - `axis`：执行滤波的目标轴
  - `zi`：可选初始状态
  - 输出：滤波后信号；若传入 `zi`，则额外返回末状态 `zf`
- `hilbert`
  - `x`：实数输入信号
  - `N`：FFT 长度，为 `-1` 时按输入长度处理
  - `axis`：构造解析信号的目标轴
  - 输出：复数解析信号
- `hilbert2`
  - `x`：二维实数输入矩阵
  - `N0/N1`：二维频域长度
  - 输出：二维复解析矩阵

在任务二中，`firfilter` 负责对接收回波做前端去噪，`hilbert` 负责把实信号转换为复解析信号，供 `fm_demod` 进行相位差分。前者改善信噪比，后者把调制域信息显式化。

### 4.32 与 cuSignal 对齐情况

- 已对齐部分：`firfilter`、带 `zi` 的重载、`hilbert` 的常用接口，以及 1D/2D/ND 的 `axis` 语义均已统一。
- 对齐结论：任务二主链所需 filtering 接口已经完成对齐。
- 尚待扩展部分：更大范围的 filtering 家族接口已在附录中继续补充；少数扩展路径当前版本优先保证语义一致性，后续仍可进一步优化其纯 GPU 性能。

## bsplines

任务二在该模块中使用 `gauss_spline` 构造平滑核。

### 4.33 GPU 常用接口

```cpp
cusignal::core::DeviceArray<float> gauss_spline(
    const cusignal::core::DeviceArray<float>& x,
    int n);
```

### 4.34 CPU 常用接口

```cpp
cusignal::core::HostArray<float> gauss_spline(
    const cusignal::core::HostArray<float>& x,
    int n);
```

### 4.35 GPU/CPU 扩展接口

```cpp
cusignal::core::DeviceArray<float> cubic(const cusignal::core::DeviceArray<float>& x);
cusignal::core::DeviceArray<float> quadratic(const cusignal::core::DeviceArray<float>& x);
```

```cpp
cusignal::core::HostArray<float> cubic(const cusignal::core::HostArray<float>& x);
cusignal::core::HostArray<float> quadratic(const cusignal::core::HostArray<float>& x);
```

### 4.36 GPU 实现思路

GPU 版本位于 `src/gpu/bsplines/`。`gauss_spline`、`cubic`、`quadratic` 本质上都是基于解析表达式的逐点函数评估问题，因此设备端可将每个输入样本独立映射为一个并行计算任务，直接输出对应样条基函数值或平滑核响应。该实现方式结构简单、吞吐稳定，非常适合作为平滑与插值类前端算子的底层支撑。

### 4.37 CPU 实现思路

CPU 版本位于 `src/cpu/bsplines/bsplines.cpp`。实现上按样条函数解析表达式逐点计算输出，重点保留参数与函数形态之间的直观对应关系。CPU 路径更便于从数学角度验证样条核是否生成正确。

### 4.38 代表性源码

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

### 4.39 输入输出说明

- `x`：样条评估位置或采样位置序列
- `n`：高斯样条阶参数
- `cubic/quadratic`：输入为样本位置序列，输出为对应基函数值
- 输出：与输入等长的样条响应或样条核序列

### 与 cuSignal 对齐情况

- 已对齐部分：`gauss_spline(x, n)` 的接口和输出语义已经完成，`cubic`、`quadratic` 也已补齐。
- 对齐结论：任务二主链所需 B 样条平滑接口已经完成对齐。
- 尚待扩展部分：现有实现主要覆盖比赛涉及的样条核构造与基础样条函数，尚未继续扩展更复杂的样条拟合工具链。

在任务二中，`gauss_spline` 用于构造平滑核或平滑权重，对滤波后的序列进一步压制局部毛刺和高频抖动。它的作用是提高后续解调、频谱和峰值定位的稳定性，而不是替代前面的 FIR 去噪。

## demod

任务二使用 `fm_demod` 提取调制域特征。

### 4.40 GPU 常用接口

```cpp
cusignal::core::DeviceArray<float> fm_demod(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    int axis = -1);
```

### 4.41 CPU 常用接口

```cpp
cusignal::core::HostArray<float> fm_demod(
    const cusignal::core::HostArray<cusignal::core::Complex64>& x,
    int axis = -1);
```

### 4.42 GPU 实现思路

GPU 版本位于 `src/gpu/demod/`。实现上沿指定 `axis` 对相邻复数采样点执行相位差分与相位展开相关处理，从而提取瞬时频率变化量。该算子具有明显的局部数据依赖特征，但整体仍可按输出样本并行映射到设备线程，因此适合在长序列调制特征提取场景下发挥 GPU 吞吐优势。

### 4.43 CPU 实现思路

CPU 版本位于 `src/cpu/demod/demod.cpp`。实现上按解析信号序列逐点执行复数相位差分，并在需要时显式处理轴向语义与边界样本。CPU 版本的重点在于保持调制特征提取过程的透明性，便于逐样本验证输出是否符合物理预期。

### 4.44 代表性源码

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

### 输入输出说明

- `x`：复解析输入信号，通常来自 `hilbert`
- `axis`：执行解调的目标轴
- 输出：与输入长度对应的瞬时频率变化特征序列

该算子在任务二中的具体位置位于 Hilbert 之后。它把复解析信号转换为调制域特征，为后续 `correlate`、`spectrogram` 和峰值定位提供更容易分辨的响应序列。

### 4.45 与 cuSignal 对齐情况

- 已对齐部分：`fm_demod` 的常用接口、`axis` 语义以及 CPU/GPU 一致性行为已完成。
- 对齐结论：任务二主链所需 demod 接口已经完成对齐。
- 尚待扩展部分：本模块现有实现重点是 `fm_demod`，尚未继续扩展更多调制解调家族接口。

## correlate

任务二在时域特征提取中使用 `correlate`。

### 4.46 GPU 常用接口

```cpp
cusignal::core::DeviceArray<float> correlate(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode = "full",
    const std::string& method = "auto");
```

### 4.47 CPU 常用接口

```cpp
cusignal::core::HostArray<float> correlate(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode = "full",
    const std::string& method = "auto");
```

### 4.48 GPU/CPU 扩展接口

```cpp
cusignal::core::DeviceArray<float> correlate2d(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode = "full",
    const std::string& boundary = "fill",
    float fillvalue = 0.0f);

cusignal::core::DeviceArray<int> correlation_lags(
    int in1_len,
    int in2_len,
    const std::string& mode = "full");
```

```cpp
cusignal::core::HostArray<float> correlate2d(
    const cusignal::core::HostArray<float>& in1,
    const cusignal::core::HostArray<float>& in2,
    const std::string& mode = "full",
    const std::string& boundary = "fill",
    float fillvalue = 0.0f);

cusignal::core::HostArray<int> correlation_lags(
    int in1_len,
    int in2_len,
    const std::string& mode = "full");
```

### 4.49 GPU 实现思路

GPU 版本位于 `src/gpu/correlate/`。对于常见 1D/2D 相关，设备端以输出索引为并行粒度，对对应重叠区间执行乘加累积；在适合的规模和模式下，可进一步复用频域相关语义以降低总体复杂度。GPU 实现的关键在于模式裁剪、边界条件处理以及多维 shape/axis 语义的统一映射，而不仅仅是单纯的乘加并行化。

### 4.50 CPU 实现思路

CPU 版本位于 `src/cpu/correlate/correlate.cpp`。实现上按照相关运算定义逐项累加重叠区间，并在需要时提供 CPU 频域路径以对齐接口语义。该版本尤其重视 `mode`、`method`、输出长度以及多维输入规则的严格一致性，是相关模块对账验证的重要基准。

### 4.51 代表性源码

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

任务二中采用 `mode="same"`，使输出长度与输入保持一致，便于后续进行峰值定位。

### 4.52 输入输出说明

- `in1`：主输入信号
- `in2`：参考模板或第二路信号
- `mode`：输出模式，可选 `full`、`same`、`valid`
- `method`：计算方式，可选 `auto`、`direct`、`fft`
- `boundary`：二维相关的边界策略
- `fillvalue`：二维相关在 `fill` 模式下的填充值
- `in1_len/in2_len`：`correlation_lags` 的输入长度参数
- 输出：
  - `correlate` / `correlate2d`：相关结果序列或矩阵
  - `correlation_lags`：对应滞后轴

在任务二中，`correlate` 用来把参考特征模板与待分析信号进行匹配，利用相关峰突出相似结构出现的位置。它的作用是把原本分散的时域或调制域特征集中成更明显的峰值，便于后续 `argrelextrema` 稳定定位。

### 与 cuSignal 对齐情况

- 已对齐部分：`correlate` 的 `mode` / `method` 常用接口、`correlate2d`、`correlation_lags` 以及 N 维输入语义均已补齐。
- 对齐结论：任务二主链与一致性测试所需的相关接口已经完成对齐。
- 尚待扩展部分：GPU 侧 N 维 `method="fft"` 已接受相同接口，但内部仍优先采用与 CPU 严格一致的相关语义，后续可继续补充更高性能的 N 维 FFT 加速路径。

## spectral

任务二在频域与时频特征提取中使用 `spectrogram`。

### 4.53 GPU 常用接口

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

### 4.54 CPU 常用接口

```cpp
std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    SpectrogramHostData>
spectrogram(
    const cusignal::core::HostArray<float>& x,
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

### 4.55 GPU/CPU 扩展接口

```cpp
std::tuple<
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<cusignal::core::Complex64>>
stft(
    const cusignal::core::DeviceArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = 256,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "false",
    bool return_onesided = true,
    const std::string& boundary = "zeros",
    bool padded = true,
    int axis = -1);

std::tuple<
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<cusignal::core::Complex64>>
csd(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& y,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& average = "mean");

std::tuple<
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<float>>
istft(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& Zxx,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    bool input_onesided = true,
    bool boundary = true,
    int time_axis = -1,
    int freq_axis = -2);

cusignal::core::DeviceArray<float> lombscargle(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& y,
    const cusignal::core::DeviceArray<float>& freqs,
    bool precenter = false,
    bool normalize = false);

std::tuple<float, float> vectorstrength(
    const cusignal::core::DeviceArray<float>& events,
    float period);
```

```cpp
std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<cusignal::core::Complex64>>
stft(
    const cusignal::core::HostArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = 256,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "false",
    bool return_onesided = true,
    const std::string& boundary = "zeros",
    bool padded = true,
    int axis = -1);

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<cusignal::core::Complex64>>
csd(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& average = "mean");

std::tuple<
    cusignal::core::HostArray<float>,
    cusignal::core::HostArray<float>>
istft(
    const cusignal::core::HostArray<cusignal::core::Complex64>& Zxx,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    bool input_onesided = true,
    bool boundary = true,
    int time_axis = -1,
    int freq_axis = -2);

cusignal::core::HostArray<float> lombscargle(
    const cusignal::core::HostArray<float>& x,
    const cusignal::core::HostArray<float>& y,
    const cusignal::core::HostArray<float>& freqs,
    bool precenter = false,
    bool normalize = false);

std::tuple<float, float> vectorstrength(
    const cusignal::core::HostArray<float>& events,
    float period);
```

### 4.56 GPU 实现思路

GPU 版本位于 `src/gpu/spectral/`。`spectrogram`、`stft`、`csd`、`istft` 等算子均围绕“分帧—加窗—频域变换—谱后处理”这一统一框架实现，并以“帧批次 × 频点”作为核心并行粒度。GPU 侧重点在于分帧布局的规则化、窗函数叠加与 detrend 预处理的融合、`cuFFT` 工作流复用以及不同 `mode`（如 `psd`、`complex`、`phase`）下的后处理一致性。

### 4.57 CPU 实现思路

CPU 版本位于 `src/cpu/spectral/spectral.cpp`。实现上严格遵循时频分析标准流程：先完成分帧与窗函数加权，再执行 CPU 频域变换，并依据 `mode` 输出功率谱、复谱、相位谱或重构结果。CPU 版本的核心价值在于保持完整的算法可解释性，并为 GPU 路径提供稳定的数值参考。

### 4.58 代表性源码（CPU 参考实现）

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

### 4.59 输入输出说明

- `x`：输入实数信号
- `fs`：采样率
- `window`：分帧窗函数
- `nperseg`：每段长度
- `noverlap`：相邻帧重叠长度
- `nfft`：FFT 长度
- `detrend`：去趋势方式
- `return_onesided`：是否返回单边谱
- `scaling`：谱幅值缩放方式
- `axis`：执行分析的目标轴
- `mode`：`spectrogram` 输出模式，如 `psd`、`complex`、`magnitude`、`phase`
- `boundary/padded`：`stft/istft` 的边界与补零控制
- `average`：`csd` 的平均方式
- 输出包括：
  - 频率轴 `freqs`
  - 时间轴 `times`
  - 时频矩阵 `Sxx`
  - `stft` 的复数矩阵 `Zxx`
  - `csd` 的交叉谱 `Pxy`

在任务二中，`spectrogram` 直接用于生成时频能量图，用来观察强响应频率区间和时间区间。它承担的是频域—时频域主特征提取角色；`stft`、`csd`、`istft`、`lombscargle`、`vectorstrength` 则共同补齐了频谱分析模块的完整接口边界。

### 4.60 与 cuSignal 对齐情况

- 已对齐部分：`spectrogram` 的常用参数、`stft/csd/istft/lombscargle/vectorstrength` 接口，以及 2D/ND `axis` 行为均已补齐。
- 对齐结论：任务二主链所需频谱分析接口已经完成对齐。
- 尚待扩展部分：为保证 CPU/GPU 数值严格一致，GPU 侧 `spectrogram(phase)` 与部分 `csd` 扩展路径当前优先采用与参考实现一致的语义，后续仍可继续优化其纯 GPU 性能实现。

## wavelets

任务二在时频联合特征提取中使用 `morlet` 与 `cwt`。

### 4.61 GPU 常用接口

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> morlet(
    int M, float w = 5.0f, float s = 1.0f, bool complete = true);

template<typename T>
cusignal::core::DeviceArray<T> cwt(
    const cusignal::core::DeviceArray<float>& data,
    std::function<cusignal::core::DeviceArray<T>(int, float)> wavelet,
    const cusignal::core::DeviceArray<float>& widths);
```

### 4.62 CPU 常用接口

```cpp
cusignal::core::HostArray<cusignal::core::Complex64> morlet(
    int M, float w = 5.0f, float s = 1.0f, bool complete = true);

template<typename T>
cusignal::core::HostArray<T> cwt(
    const cusignal::core::HostArray<float>& data,
    std::function<cusignal::core::HostArray<T>(int, float)> wavelet,
    const cusignal::core::HostArray<float>& widths);
```

### 4.63 GPU/CPU 扩展接口

```cpp
cusignal::core::DeviceArray<float> qmoflet(
    const cusignal::core::DeviceArray<float>& hk);

cusignal::core::DeviceArray<float> cwtlet(int M);
```

```cpp
cusignal::core::HostArray<float> qmoflet(
    const cusignal::core::HostArray<float>& hk);

cusignal::core::HostArray<float> cwtlet(int M);
```

### 4.64 GPU 实现思路

GPU 版本位于 `src/gpu/wavelets/`。`morlet` 在设备端按采样点并行生成复小波模板，`cwt` 则以尺度为批次、以时间位置为输出索引执行卷积/相关，形成尺度—时间特征矩阵。该模块的 GPU 设计关键在于不同尺度下模板生成与卷积流程的统一组织，以及复数小波模板与多尺度输出矩阵之间的高效数据流衔接。

### 4.65 CPU 实现思路

CPU 版本位于 `src/cpu/wavelets/wavelets.cpp`。实现上先根据尺度参数构造小波模板，再逐尺度与输入信号计算响应，最终形成连续小波变换矩阵。CPU 路径更强调尺度递进和模板形态的可解释性，便于检查各尺度下的时频响应是否符合预期。

### 4.66 代表性源码（CPU 参考实现）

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

### 4.67 输入输出说明

- `morlet`
  - `M`：小波模板长度
  - `w`：中心角频率参数
  - `s`：尺度参数
  - `complete`：是否采用完整 Morlet 形式
- `cwt`
  - `data`：输入实数信号
  - `wavelet`：小波生成函数
  - `widths`：尺度序列
- `qmoflet`
  - `hk`：输入滤波器系数
- `cwtlet`
  - `M`：模板长度
- 输出：
  - `morlet`：复数小波模板
  - `cwt`：尺度 × 时间二维矩阵
  - `qmoflet/cwtlet`：附录小波模板或滤波器序列

在任务二中，`morlet` 与 `cwt` 共同完成多尺度时频特征提取。`morlet` 负责生成分析模板，`cwt` 负责把输入信号投影到多个尺度上，从而突出突变、脉冲和局部频率结构。

### 与 cuSignal 对齐情况

- 已对齐部分：`morlet` 与 `cwt` 的任务二常用接口已经实现，能够稳定输出连续小波特征矩阵。
- 对齐结论：任务二主链所需 wavelets 接口已经完成对齐。
- 尚待扩展部分：更丰富的小波族算子已在附录中继续补充，现有实现以 `morlet/cwt/qmoflet/cwtlet` 为主。

## peak_finding

任务二使用 `argrelextrema` 完成关键峰值定位。

### 4.68 GPU 常用接口

```cpp
cusignal::core::DeviceArray<int> argrelextrema(
    const cusignal::core::DeviceArray<float>& data,
    const std::string& comparator,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");
```

### 4.69 CPU 常用接口

```cpp
cusignal::core::HostArray<int> argrelextrema(
    const cusignal::core::HostArray<float>& data,
    const std::string& comparator,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");
```

### 4.70 GPU/CPU 扩展接口

```cpp
cusignal::core::DeviceArray<int> argrelmin(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

cusignal::core::DeviceArray<int> argrelmax(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");
```

```cpp
cusignal::core::HostArray<int> argrelmin(
    const cusignal::core::HostArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");

cusignal::core::HostArray<int> argrelmax(
    const cusignal::core::HostArray<float>& data,
    int axis = 0,
    int order = 1,
    const std::string& mode = "clip");
```

### 4.71 GPU 实现思路

GPU 版本位于 `src/gpu/peak_finding/`。实现上将每个候选位置映射为独立判定任务，在设备端并行比较其左右 `order` 邻域内的样本值，并依据比较器类型输出极值索引。GPU 侧实现的难点主要在于邻域访问模式、边界裁剪策略以及多维 `axis` 到线性索引空间的稳定映射。

### 4.72 CPU 实现思路

CPU 版本位于 `src/cpu/peak_finding/peak_finding.cpp`。实现上沿目标轴逐点扫描局部邻域，判断当前位置是否满足极大值或极小值条件。CPU 版本的优势在于判定逻辑直观，便于逐点追踪误检、漏检及边界行为。

### 4.73 代表性源码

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

### 4.74 输入输出说明

- `data`：待检测的输入信号或矩阵
- `comparator`：极值比较方式，任务二主用 `greater`
- `axis`：执行极值判断的目标轴
- `order`：邻域半径
- `mode`：边界处理方式
- 输出：极值位置索引数组

在任务二中，该模块直接作用于相关结果或融合特征序列，用于从连续响应中筛出显著峰值位置。它承担的是把连续特征响应转换为离散定位结果的关键职责。

### 与 cuSignal 对齐情况

- 已对齐部分：`argrelextrema`、`argrelmin`、`argrelmax` 的常用接口、`axis/order/mode` 参数以及 ND 语义均已实现。
- 对齐结论：任务二主链所需峰值查找接口已经完成对齐。
- 尚待扩展部分：现有实现以 `argrel*` 家族为主，尚未继续扩展峰宽、峰显著度等更高层峰值分析工具。

## kalmanfilter

任务二最后一步使用 `KalmanFilter` 做参数估计。

### 4.75 GPU 常用接口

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

### 4.76 CPU 常用接口

```cpp
class KalmanFilter {
public:
    KalmanFilter(int dim_x, int dim_z, int dim_u = 0, int points = 1);
    void predict(
        const cusignal::core::HostArray<float>* u = nullptr,
        const cusignal::core::HostArray<float>* B = nullptr,
        const cusignal::core::HostArray<float>* F_override = nullptr,
        const cusignal::core::HostArray<float>* Q_override = nullptr);
    void update(
        const cusignal::core::HostArray<float>& z_in,
        const cusignal::core::HostArray<float>* R_override = nullptr,
        const cusignal::core::HostArray<float>* H_override = nullptr);
};
```

### 4.77 GPU/CPU 扩展接口说明

除构造、`predict` 和 `update` 之外，`KalmanFilter` 还公开 `x`、`P`、`Q`、`F`、`B`、`H`、`R`、`z` 等状态与矩阵成员，便于任务二主程序按单目标或小批量方式直接设置模型参数并读取估计结果。

### 4.78 GPU 实现思路

GPU 版本位于 `src/gpu/estimation/kalmanfilter.cu`。实现上将状态预测、协方差传播、卡尔曼增益计算和测量更新等矩阵运算整体保留在设备端执行，并按目标点或批次组织紧凑计算流程。考虑到任务二中的状态维度和观测维度较小，GPU 版本的设计重点并非单点算力收益，而是保证整个任务二链路在设备端保持接口闭环、数据闭环和语义闭环。

### 4.79 CPU 实现思路

CPU 版本位于 `src/cpu/estimation/kalmanfilter.cpp`。实现上严格按照 Kalman 预测—更新公式执行矩阵与向量运算，包括状态传播、先验协方差更新、残差计算和后验修正。CPU 路径以数值稳定性、调试便利性和误差参考价值为主要目标，是该参数估计模块的基准实现。

### 4.80 代表性源码（CPU 参考实现）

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

### 4.81 输入输出说明

- 构造参数
  - `dim_x`：状态维度
  - `dim_z`：观测维度
  - `dim_u`：控制输入维度
  - `points`：并发目标数量
- `predict`
  - `u`：可选控制输入
  - `B`：可选控制矩阵覆盖
  - `F_override`：可选状态转移矩阵覆盖
  - `Q_override`：可选过程噪声覆盖
- `update`
  - `z_in`：观测输入
  - `R_override`：可选测量噪声覆盖
  - `H_override`：可选观测矩阵覆盖
- 输出：
  - 更新后的状态估计保存在 `x`
  - 协方差及相关矩阵保存在 `P/Q/R/...`

### 在任务二中的作用

本项目使用单状态、单观测形式的 Kalman 估计，对显著峰附近的解调测量值进行递推平滑，输出最终的稳定参数估计值。

### 与 cuSignal 对齐情况

- 已对齐部分：CPU/GPU 两侧的 `KalmanFilter` 构造、`predict`、`update` 接口完全一致，支持控制输入、矩阵覆盖、紧凑单目标 shape 和异常输入保护。
- 对齐结论：从任务二主链需求出发，该参数估计模块已经稳定可用。
- 需要单独说明：`KalmanFilter` 并不是原始 `cuSignal` 的核心公开算子，而是本项目为任务二参数估计环节补充的扩展模块，因此这里追求的是“项目内 CPU/GPU 接口严格一致”和“Python 风格调用语义一致”，而不是逐项对应原库官方模块。

## 算法结果分析

### 4.82 主链路结果

任务二 GPU 与 CPU 主链路均成功运行，且关键结果一致：

- 显著峰值个数：`3`
- 首个显著特征点索引：`846`
- 首个显著特征点时间：`0.846 s`
- 频谱图尺寸：`65 × 30`
- 小波矩阵尺寸：`30 × 2000`

任务二可视化结果图用于展示整条链路从“信号构造”到“参数估计”的处理过程。为避免不同幅值量级之间互相遮挡，图中将目标信号、接收信号、滤波后信号和平滑后信号分别放在独立子图中展示。这样的组织方式能够更清楚地观察每个阶段的输入输出变化，而不会因为接收信号中包含干扰和噪声而遮盖目标信号，也不会因为平滑曲线与滤波曲线幅值接近而难以区分。

从结果图可以看到，目标信号由多种波形成分叠加形成，接收信号在此基础上叠加了干扰与噪声，因此幅值范围更宽、局部波动更明显。经过 FIR 滤波后，高频噪声被明显削弱；随后 B 样条平滑进一步压制局部毛刺，使后续特征提取输入更加稳定。任务二不会对单一特征直接完成最终定位，而是先将互相关、FM 解调、Spectrogram 能量和 CWT 多尺度响应归一化到统一尺度，再融合为 `fused_feature` 特征序列。峰值检测作用于该融合特征序列，Kalman 参数估计再使用融合峰值位置附近的解调测量值作为观测输入。Spectrogram 子图展示了信号能量在时间—频率平面上的分布，CWT 子图则从多尺度角度补充刻画局部瞬态特征。最后，FM 解调曲线与 Kalman 估计曲线共同展示了参数估计阶段的收敛与平滑效果。

#### GPU/CPU 对应子图逐对分析

任务二结果图同样可以将 GPU 与 CPU 对应子图成对放置。每一对子图的比较重点不是单独观察曲线是否“好看”，而是确认同一处理阶段在 GPU 与 CPU 两条链路上是否得到相同的物理含义、相同的关键位置和可接受的数值误差。

1. 目标信号对子图  
   目标信号是后续接收信号和特征提取的基础输入。从图中可以看出，GPU 与 CPU 对应图具有相同的波形成分、幅值范围和时间位置，说明两条链路从同一目标信号出发，不存在输入构造差异。

2. 接收信号对子图  
   接收信号在目标信号基础上叠加干扰与噪声，局部波动比目标信号更明显。从图中可以看出，GPU 与 CPU 图中整体包络和噪声纹理保持一致，说明两条链路使用的是同一接收观测数据，后续滤波和平滑结果具备可比性。

3. FIR 滤波后信号对子图  
   滤波后信号应相较接收信号呈现更平滑的高频波动抑制效果。从图中可以看出，GPU 与 CPU 子图在主要峰谷位置和幅值趋势上高度一致，且高频毛刺均被明显削弱，说明 FIR 系数、卷积方向、边界处理和 `axis` 语义在两侧实现中保持一致。

4. B 样条平滑后信号对子图  
   平滑结果进一步削弱局部毛刺，使后续特征提取输入更稳定。从图中可以看出，GPU 与 CPU 图中的平滑曲线保持相同趋势，局部尖锐波动被进一步压制，说明 `gauss_spline` 平滑核生成、归一化和卷积组合没有引入额外相位或幅值偏移。

5. 多域融合特征峰值定位对子图  
   融合特征由互相关、FM 解调、Spectrogram 能量和 CWT 响应共同归一化后得到。从图中可以看出，GPU 与 CPU 子图中的显著峰值位置对应一致，显著峰值数量均为 `3`，首个显著特征点索引均为 `846`、时间均为 `0.846 s`，说明多域特征融合和峰值定位在最终判决层面保持一致。

6. Spectrogram 时频谱对子图  
   时频谱展示能量在时间和频率平面上的分布。从图中可以看出，GPU 与 CPU 子图尺寸均为 `65 × 30`，高能区域位于相同时间—频率区间，说明分帧、加窗、FFT、功率谱缩放和输出矩阵布局在两条链路上保持一致。

7. CWT 小波幅值矩阵对子图  
   小波幅值矩阵从多尺度角度展示局部瞬态响应。从图中可以看出，GPU 与 CPU 子图尺寸均为 `30 × 2000`，强响应尺度和时间位置保持一致，说明小波模板、尺度遍历和幅值矩阵输出语义一致。

8. 解调与 Kalman 参数估计对子图  
   该对子图同时展示 FM 解调结果和 Kalman 估计曲线。从图中可以看出，GPU 与 CPU 的 Kalman 估计曲线均较为平稳，最终跟踪均值分别约为 `16.4836 Hz` 和 `16.4843 Hz`，差值很小，说明最终参数估计结果稳定一致。由于当前 Kalman 阶段是低维、少样本、强递推任务，GPU 版本在该子图中的价值主要体现为接口完整和结果一致，而不是单阶段速度优势。

### 4.83 关键指标达标情况

为便于在正式文档中集中展示任务二主链关键指标，正文采用表 4-1 对最终定位结果、关键特征矩阵尺寸以及误差指标进行统一汇总。该表既反映任务结果是否正确，也体现 GPU/CPU 两条实现路径在关键数据项上的一致性。

| 指标项 | GPU结果 | CPU结果 | 误差指标 | 结论 |
| --- | ---: | ---: | ---: | --- |
| 显著峰值个数 | `3` | `3` | `0` | 一致 |
| 首个特征点索引 | `846` | `846` | `0` | 一致 |
| 首个特征点时间 | `0.846 s` | `0.846 s` | `0` | 一致 |
| 频谱图尺寸 | `65 × 30` | `65 × 30` | `0` | 一致 |
| 小波矩阵尺寸 | `30 × 2000` | `30 × 2000` | `0` | 一致 |
| `Kalman` 跟踪均值 | `16.4836 Hz` | `16.4843 Hz` | abs diff=`7.0e-04` | 达标 |
| 频谱矩阵 | - | - | 最大能量差=`1.0e-06` | 达标 |
| 小波响应矩阵 | - | - | 最大响应差=`3.6e-05` | 达标 |
| 导出频谱矩阵 | - | - | RMSE≈`0` | 达标 |
| 导出小波矩阵 | - | - | RMSE=`1.1e-05` | 达标 |

表 4-1 任务二主链关键结果与误差指标对比（以 CPU 结果为基准）。

### 4.84 误差指标

以 CPU 为基准，任务二关键指标对比如下：

- `Kalman` 跟踪均值：GPU `16.4836 Hz`，CPU `16.4843 Hz`
- `Spectrogram` 最大能量差：`1.0e-06`
- `CWT` 最大响应幅值差：`3.6e-05`
- 频谱矩阵导出 RMSE：近似为 `0`
- 小波幅值矩阵导出 RMSE：`1.1e-05`

从这些指标可以看出，任务二虽然链路更长、模块更多，但 GPU 与 CPU 在关键时频特征、峰值定位结果和最终参数估计上仍保持了稳定一致。这说明当前算子库不仅能够独立完成各模块计算，也能够支撑较复杂的多域联合处理流程。

### 4.85 性能指标

任务二总耗时如下：

- GPU：`23.82 ms`
- CPU：`677.99 ms`

其中最具代表性的加速阶段是“多域特征提取”：

- GPU：`4.786 ms`
- CPU：`672.766 ms`

因此，任务二的总体性能优势主要建立在频谱分析、小波分析、相关与解调等重计算阶段的协同加速之上，而非单一算子的局部优化。这一点与赛题强调“算子库整体能力”的评价导向是相一致的。

### 4.86 关于 Kalman 阶段的说明

在本任务规模下，GPU 版 `KalmanFilter` 并不比 CPU 更快。原因在于：

1. 有效观测点数量极少；
2. 状态维度很小；
3. GPU 启动与数据组织开销超过了这一步本身的计算量。

因此，GPU 优势主要体现在频谱、小波、相关、滤波等并行度更高的算子上。

### 4.87 图表与截图引用说明

为便于正式技术文档排版，任务二图表与截图按以下方式组织：

1. 图 4-1：任务二 GPU 主链结果图，来源 `figs/task2_gpu_results.png`
2. 图 4-2：任务二 CPU 主链结果图，来源 `figs/task2_cpu_results.png`
3. 表 4-1 或图 4-3：任务二 GPU/CPU 对比报告摘录，来源 `tests/task2_comparison_report.md`

对应图注可写为：

- 图 4-1 任务二 GPU 主链运行结果与多域特征可视化，包含目标信号、接收信号、滤波结果、平滑结果、融合特征峰值、时频谱、小波幅值矩阵和 Kalman 参数估计。
- 图 4-2 任务二 CPU 主链运行结果与多域特征可视化，展示与 GPU 版本相同的八类中间结果，其中峰值定位子图对应融合后的统一特征序列。
- 图 4-3 任务二 GPU/CPU 对比报告摘录与关键误差指标汇总。

图表中至少同时体现以下信息，以保证关键指标达标情况清晰可见：

- GPU 与 CPU 的显著峰值个数、首个特征点索引与时间；
- 目标信号与接收信号的幅值变化，说明信号模拟和噪声叠加结果；
- FIR 滤波后信号与 B 样条平滑后信号，说明预处理对高频噪声和局部毛刺的抑制效果；
- 互相关峰值位置，说明特征定位依据；
- 频谱矩阵、小波矩阵、Kalman 输出的关键误差指标；
- 总耗时以及“多域特征提取”阶段耗时；
- 一致性检验结论为“通过”的终端输出或对应报告摘要。

---

# 五、附录中额外实现的算子

除任务一、任务二主链直接使用的算子外，本项目还实现了一批附录模块算子，用于体现算子库的横向完整性。与前文主链算子相同，本节先按模块给出总体清单，再在 `5.10` 中对每一个附录算子逐项补充“功能说明、GPU/CPU 接口、输入参数、输出结果、GPU 实现思路、CPU 实现思路、代表性源码和对齐情况”。

## 5.1 B 样条类

### 5.1.1 `cubic`

- GPU 接口：`DeviceArray<float> cubic(const DeviceArray<float>& x);`
- CPU 接口：`HostArray<float> cubic(const HostArray<float>& x);`
- 实现作用：用于构造平滑、插值与核函数分析中的基础样条响应。
- 对齐情况：主用接口与数值语义已对齐。

### 5.1.2 `quadratic`

- GPU 接口：`DeviceArray<float> quadratic(const DeviceArray<float>& x);`
- CPU 接口：`HostArray<float> quadratic(const HostArray<float>& x);`
- 实现作用：作为 `cubic` 的低阶对应版本，用于附录样条基函数验证。
- 对齐情况：主用接口与数值语义已对齐。

### 5.1.3 `gauss_spline`

- GPU 接口：`DeviceArray<float> gauss_spline(const DeviceArray<float>& x, int n);`
- CPU 接口：`HostArray<float> gauss_spline(const HostArray<float>& x, int n);`
- 实现作用：既用于任务二平滑核构造，也作为附录中样条家族的代表接口。
- 对齐情况：主用接口已对齐，样条拟合工具链未继续展开。

## 5.2 相关类

### 5.2.1 `correlate2d`

- GPU 接口：`DeviceArray<float> correlate2d(const DeviceArray<float>& in1, const DeviceArray<float>& in2, const std::string& mode="full", const std::string& boundary="fill", float fillvalue=0.0f);`
- CPU 接口：`HostArray<float> correlate2d(const HostArray<float>& in1, const HostArray<float>& in2, const std::string& mode="full", const std::string& boundary="fill", float fillvalue=0.0f);`
- 实现作用：补齐二维相关家族能力，为图像式或二维谱图匹配提供基础算子。
- 对齐情况：主用接口已对齐，`fill/symm/wrap` 边界语义已验证。

### 5.2.2 `correlation_lags`

- GPU 接口：`DeviceArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode="full");`
- CPU 接口：`HostArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode="full");`
- 实现作用：为相关结果提供物理或时序解释坐标。
- 对齐情况：主用接口与输出语义已对齐。

## 5.3 滤波器设计类

### 5.3.1 `firwin2`

- GPU 接口：`DeviceArray<float> firwin2(int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, int nfreqs=-1, const std::string& window="hamming", float nyq=-1.0f, bool antisymmetric=false, float fs=-1.0f);`
- CPU 接口：`HostArray<float> firwin2(int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, int nfreqs=-1, const std::string& window="hamming", float nyq=-1.0f, bool antisymmetric=false, float fs=-1.0f);`
- 实现作用：补齐频率采样法滤波器设计接口，覆盖 `firwin` 之外的设计路径。
- 对齐情况：主用接口已对齐，当前版本以 `float32` 和常用窗函数组合为主。

## 5.4 滤波类

### 5.4.1 `firfilter2`

- GPU 接口：`DeviceArray<float> firfilter2(const DeviceArray<float>& b, const DeviceArray<float>& x, int axis=-1);`
- CPU 接口：`HostArray<float> firfilter2(const HostArray<float>& b, const HostArray<float>& x, int axis=-1);`
- 实现作用：作为 `firfilter` 的附加变体，补齐 FIR 家族接口。
- 对齐情况：主用接口已对齐，当前版本以 `float32` 场景为主。

### 5.4.2 `lfilter_zi`

- GPU 接口：`DeviceArray<float> lfilter_zi(const DeviceArray<float>& b, const DeviceArray<float>& a);`
- CPU 接口：`HostArray<float> lfilter_zi(const HostArray<float>& b, const HostArray<float>& a);`
- 实现作用：为带状态滤波提供初值，支撑流式处理。
- 对齐情况：主用接口与稳态语义已对齐。

### 5.4.3 `hilbert2`

- GPU 接口：`DeviceArray<Complex64> hilbert2(const DeviceArray<float>& x, int N0=-1, int N1=-1);`
- CPU 接口：`HostArray<Complex64> hilbert2(const HostArray<float>& x, int N0=-1, int N1=-1);`
- 实现作用：补齐二维 Hilbert 变换能力。
- 对齐情况：主用接口与二维解析信号语义已对齐。

### 5.4.4 `freq_shift`

- GPU 接口：`DeviceArray<Complex64> freq_shift(const DeviceArray<float>& x, float freq, float fs);` 与 `DeviceArray<Complex64> freq_shift(const DeviceArray<Complex64>& x, float freq, float fs);`
- CPU 接口：`HostArray<Complex64> freq_shift(const HostArray<float>& x, float freq, float fs);` 与 `HostArray<Complex64> freq_shift(const HostArray<Complex64>& x, float freq, float fs);`
- 实现作用：提供基础频移调制能力。
- 对齐情况：主用接口与频移语义已对齐。

### 5.4.5 `detrend`

- GPU 接口：`DeviceArray<float> detrend(const DeviceArray<float>& data, int axis=-1, const std::string& type="linear", int bp=0, bool overwrite_data=false);`
- CPU 接口：`HostArray<float> detrend(const HostArray<float>& data, int axis=-1, const std::string& type="linear", int bp=0, bool overwrite_data=false);`
- 实现作用：在频谱分析前抑制低阶趋势项影响。
- 对齐情况：主用接口与趋势移除语义已对齐。

### 5.4.6 `wiener`

- GPU 接口：`DeviceArray<float> wiener(const DeviceArray<float>& im, int mysize=3, float noise=-1.0f);`
- CPU 接口：`HostArray<float> wiener(const HostArray<float>& im, int mysize=3, float noise=-1.0f);`
- 实现作用：补齐统计型自适应滤波能力。
- 对齐情况：主用接口与滤波行为已对齐。

### 5.4.7 `resample`

- GPU 接口：`DeviceArray<float> resample(const DeviceArray<float>& x, int num, int axis=0, const std::string& window="", const std::string& domain="time");` 及带时间轴返回的重载。
- CPU 接口：`HostArray<float> resample(const HostArray<float>& x, int num, int axis=0, const std::string& window="", const std::string& domain="time");` 及带时间轴返回的重载。
- 实现作用：补齐基于 FFT 的重采样能力。
- 对齐情况：主用接口与重采样语义已对齐。

### 5.4.8 `upfirdn`

- GPU 接口：`DeviceArray<float> upfirdn(const DeviceArray<float>& h, const DeviceArray<float>& x, int up=1, int down=1, int axis=-1, const std::string& mode="constant", float cval=0.0f);`
- CPU 接口：`HostArray<float> upfirdn(const HostArray<float>& h, const HostArray<float>& x, int up=1, int down=1, int axis=-1, const std::string& mode="constant", float cval=0.0f);`
- 实现作用：补齐多率信号处理中最常用的底层算子。
- 对齐情况：主用接口已对齐，扩展边界模式仍可继续补充。

### 5.4.9 `resample_poly`

- GPU 接口：`DeviceArray<float> resample_poly(const DeviceArray<float>& x, int up, int down, int axis=0, const std::string& window="kaiser:5.0", const std::string& padtype="constant", float cval=0.0f);`
- CPU 接口：`HostArray<float> resample_poly(const HostArray<float>& x, int up, int down, int axis=0, const std::string& window="kaiser:5.0", const std::string& padtype="constant", float cval=0.0f);`
- 实现作用：补齐多相滤波重采样链路。
- 对齐情况：主用接口与多相重采样语义已对齐。

### 5.4.10 `decimate`

- GPU 接口：`DeviceArray<float> decimate(const DeviceArray<float>& x, int q, int n=-1, const std::string& ftype="iir", int axis=-1, bool zero_phase=true);`
- CPU 接口：`HostArray<float> decimate(const HostArray<float>& x, int q, int n=-1, const std::string& ftype="iir", int axis=-1, bool zero_phase=true);`
- 实现作用：补齐“滤波 + 抽取”降采样接口。
- 对齐情况：主用接口已对齐，复杂 IIR 参数组合未进一步展开。

### 5.4.11 `sosfilt`

- GPU 接口：`DeviceArray<float> sosfilt(const DeviceArray<float>& sos, const DeviceArray<float>& x, int axis=-1);` 及带 `zi` 返回 `zf` 的重载。
- CPU 接口：`HostArray<float> sosfilt(const HostArray<float>& sos, const HostArray<float>& x, int axis=-1);` 及带 `zi` 返回 `zf` 的重载。
- 实现作用：补齐 IIR 二阶节滤波与流式状态传播接口。
- 对齐情况：主用接口已对齐，`zi/zf` 版本已补齐。

### 5.4.12 `channelize_poly`

- GPU 接口：`DeviceArray<Complex64> channelize_poly(const DeviceArray<float>& x, const DeviceArray<float>& h, int n_chans);`
- CPU 接口：`HostArray<Complex64> channelize_poly(const HostArray<float>& x, const HostArray<float>& h, int n_chans);`
- 实现作用：补齐多相信道化模块能力。
- 对齐情况：主用接口已对齐，当前版本面向规则滤波器长度与 `float32` 场景。

## 5.5 谱分析类

### 5.5.1 `stft`

- GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<float>, DeviceArray<Complex64>> stft(const DeviceArray<float>& x, float fs=1.0f, const std::string& window="hann", int nperseg=256, int noverlap=-1, int nfft=-1, const std::string& detrend="false", bool return_onesided=true, const std::string& boundary="zeros", bool padded=true, int axis=-1);`
- CPU 接口：`std::tuple<HostArray<float>, HostArray<float>, HostArray<Complex64>> stft(const HostArray<float>& x, float fs=1.0f, const std::string& window="hann", int nperseg=256, int noverlap=-1, int nfft=-1, const std::string& detrend="false", bool return_onesided=true, const std::string& boundary="zeros", bool padded=true, int axis=-1);`
- 实现作用：补齐短时傅里叶变换基础接口。
- 对齐情况：主用接口与时频输出语义已对齐。

### 5.5.2 `csd`

- GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<Complex64>> csd(const DeviceArray<float>& x, const DeviceArray<float>& y, float fs=1.0f, const std::string& window="hann", int nperseg=-1, int noverlap=-1, int nfft=-1, const std::string& detrend="constant", bool return_onesided=true, const std::string& scaling="density", int axis=-1, const std::string& average="mean");`
- CPU 接口：`std::tuple<HostArray<float>, HostArray<Complex64>> csd(const HostArray<float>& x, const HostArray<float>& y, float fs=1.0f, const std::string& window="hann", int nperseg=-1, int noverlap=-1, int nfft=-1, const std::string& detrend="constant", bool return_onesided=true, const std::string& scaling="density", int axis=-1, const std::string& average="mean");`
- 实现作用：补齐互谱分析接口。
- 对齐情况：主用接口与互功率谱语义已对齐。

### 5.5.3 `istft`

- GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<float>> istft(const DeviceArray<Complex64>& Zxx, float fs=1.0f, const std::string& window="hann", int nperseg=-1, int noverlap=-1, int nfft=-1, bool input_onesided=true, bool boundary=true, int time_axis=-1, int freq_axis=-2);`
- CPU 接口：`std::tuple<HostArray<float>, HostArray<float>> istft(const HostArray<Complex64>& Zxx, float fs=1.0f, const std::string& window="hann", int nperseg=-1, int noverlap=-1, int nfft=-1, bool input_onesided=true, bool boundary=true, int time_axis=-1, int freq_axis=-2);`
- 实现作用：补齐 STFT 逆变换链路。
- 对齐情况：主用接口与重构语义已对齐。

### 5.5.4 `lombscargle`

- GPU 接口：`DeviceArray<float> lombscargle(const DeviceArray<float>& x, const DeviceArray<float>& y, const DeviceArray<float>& freqs, bool precenter=false, bool normalize=false);`
- CPU 接口：`HostArray<float> lombscargle(const HostArray<float>& x, const HostArray<float>& y, const HostArray<float>& freqs, bool precenter=false, bool normalize=false);`
- 实现作用：补齐非均匀采样谱估计能力。
- 对齐情况：主用接口已对齐，当前版本以 `float32` 场景为主。

### 5.5.5 `vectorstrength`

- GPU 接口：`std::tuple<float, float> vectorstrength(const DeviceArray<float>& events, float period);`
- CPU 接口：`std::tuple<float, float> vectorstrength(const HostArray<float>& events, float period);`
- 实现作用：补齐事件锁相分析接口。
- 对齐情况：主用接口与统计语义已对齐。

## 5.6 波形类

### 5.6.1 `linspace`

- GPU 接口：`DeviceArray<float> linspace(float start, float stop, int num, bool endpoint=true);`
- CPU 接口：`HostArray<float> linspace(float start, float stop, int num, bool endpoint=true);`
- 实现作用：作为波形生成和频率/时间轴构造的公共基础算子。
- 对齐情况：主用接口与输出语义已对齐。

### 5.6.2 `sawtooth`

- GPU 接口：`DeviceArray<float> sawtooth(const DeviceArray<float>& t, float width=1.0f);`
- CPU 接口：`HostArray<float> sawtooth(const HostArray<float>& t, float width=1.0f);`
- 实现作用：补齐基础测试波形家族。
- 对齐情况：主用接口与波形语义已对齐。

### 5.6.3 `unit_pulse`

- GPU 接口：`DeviceArray<float> unit_pulse(int num_samples, int idx=0);`
- CPU 接口：`HostArray<float> unit_pulse(int num_samples, int idx=0);`
- 实现作用：补齐稀疏脉冲激励构造能力。
- 对齐情况：主用接口与脉冲语义已对齐。

## 5.7 小波类

### 5.7.1 `qmoflet`

- GPU 接口：`DeviceArray<float> qmoflet(const DeviceArray<float>& hk);`
- CPU 接口：`HostArray<float> qmoflet(const HostArray<float>& hk);`
- 实现作用：补齐正交镜像滤波器构造能力。
- 对齐情况：主用接口与滤波器构造语义已对齐。

### 5.7.2 `cwtlet`

- GPU 接口：`DeviceArray<float> cwtlet(int M);`
- CPU 接口：`HostArray<float> cwtlet(int M);`
- 实现作用：补齐附录连续小波基础模板接口。
- 对齐情况：主用接口与模板生成语义已对齐。

## 5.8 峰值查找类

### 5.8.1 `argrelmin`

- GPU 接口：`DeviceArray<int> argrelmin(const DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`
- CPU 接口：`HostArray<int> argrelmin(const HostArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`
- 实现作用：补齐 `argrelextrema` 家族的极小值专用接口。
- 对齐情况：主用接口与局部极值判定语义已对齐。

### 5.8.2 `argrelmax`

- GPU 接口：`DeviceArray<int> argrelmax(const DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`
- CPU 接口：`HostArray<int> argrelmax(const HostArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`
- 实现作用：作为任务二峰值定位接口的附录扩展验证版本。
- 对齐情况：主用接口与局部极值判定语义已对齐。

## 5.9 窗函数类

### 5.9.1 `blackman`

- GPU 接口：`DeviceArray<float> blackman(int M, bool sym=true);`
- CPU 接口：`HostArray<float> blackman(int M, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.2 `general_cosine`

- GPU 接口：`DeviceArray<float> general_cosine(int M, const std::vector<float>& a, bool sym=true);`
- CPU 接口：`HostArray<float> general_cosine(int M, const std::vector<float>& a, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.3 `general_gaussian`

- GPU 接口：`DeviceArray<float> general_gaussian(int M, float p, float sig, bool sym=true);`
- CPU 接口：`HostArray<float> general_gaussian(int M, float p, float sig, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.4 `hanning`

- GPU 接口：`DeviceArray<float> hanning(int M, bool sym=true);`
- CPU 接口：`HostArray<float> hanning(int M, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.5 `kaiser`

- GPU 接口：`DeviceArray<float> kaiser(int M, float beta, bool sym=true);`
- CPU 接口：`HostArray<float> kaiser(int M, float beta, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.6 `parzen`

- GPU 接口：`DeviceArray<float> parzen(int M, bool sym=true);`
- CPU 接口：`HostArray<float> parzen(int M, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

### 5.9.7 `taylor`

- GPU 接口：`DeviceArray<float> taylor(int M, int nbar=4, float sll=30.0f, bool sym=true);`
- CPU 接口：`HostArray<float> taylor(int M, int nbar=4, float sll=30.0f, bool sym=true);`
- 对齐情况：主用接口已对齐，当前版本主要覆盖常用参数范围。

### 5.9.8 `triang`

- GPU 接口：`DeviceArray<float> triang(int M, bool sym=true);`
- CPU 接口：`HostArray<float> triang(int M, bool sym=true);`
- 对齐情况：主用接口与窗函数语义已对齐。

上述附录算子均具备独立接口与独立输出结果，并通过 `tests/appendix_operator_consistency.cpp` 与 `tests/appendix_compare_report.py` 进行独立验证。

## 5.10 附录算子逐项详细说明（含 GPU/CPU 实现思路）

本小节对上文列出的附录算子逐项补充说明。每个算子均单独给出功能说明、GPU/CPU 接口、输入参数、输出结果、GPU 实现思路、CPU 实现思路、代表性源码位置和对齐情况，保证附录算子的说明粒度与任务一、任务二主链算子保持一致。

### 5.10.1 `cubic`

功能说明：`cubic` 计算三次 B 样条基函数值，可用于样条平滑、插值核构造和基础函数验证。

GPU 接口：`cusignal::core::DeviceArray<float> cubic(const cusignal::core::DeviceArray<float>& x);`

CPU 接口：`cusignal::core::HostArray<float> cubic(const cusignal::core::HostArray<float>& x);`

输入参数：

- `x`：需要计算样条基函数值的采样位置数组，数组中每个元素都是一个独立采样坐标。

输出结果：输出数组与 `x` 形状一致，每个元素为对应坐标处的三次 B 样条响应值。

GPU 实现思路：GPU 版本位于 `src/gpu/bsplines/bsplines.cu`，每个线程负责一个采样点，按照三次 B 样条分段公式独立计算输出。

CPU 实现思路：CPU 版本位于 `src/cpu/bsplines/bsplines.cpp`，逐点套用同一解析公式，作为 GPU 输出的精度基准。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> cubic(
    const cusignal::core::DeviceArray<float>& x);
```

对齐情况：常用接口、输出长度和数值语义已对齐；当前主要覆盖 `float32`。

### 5.10.2 `quadratic`

功能说明：`quadratic` 计算二次 B 样条基函数，是 `cubic` 的低阶对应形式。

GPU 接口：`cusignal::core::DeviceArray<float> quadratic(const cusignal::core::DeviceArray<float>& x);`

CPU 接口：`cusignal::core::HostArray<float> quadratic(const cusignal::core::HostArray<float>& x);`

输入参数：

- `x`：需要计算二次样条基函数值的采样位置数组。

输出结果：输出数组与 `x` 形状一致，每个元素为对应采样坐标处的二次 B 样条响应值。

GPU 实现思路：GPU 侧采用逐样本 Kernel，根据二次样条分段公式计算每个输出点。

CPU 实现思路：CPU 侧逐点计算相同公式，用于验证分段边界和连续性。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> quadratic(
    const cusignal::core::DeviceArray<float>& x);
```

对齐情况：常用接口与数值语义已对齐。

### 5.10.3 `gauss_spline`

功能说明：`gauss_spline` 生成高斯近似 B 样条响应，任务二中也用于构造平滑核。

GPU 接口：`cusignal::core::DeviceArray<float> gauss_spline(const cusignal::core::DeviceArray<float>& x, int n);`

CPU 接口：`cusignal::core::HostArray<float> gauss_spline(const cusignal::core::HostArray<float>& x, int n);`

输入参数：

- `x`：高斯样条函数的采样位置数组。
- `n`：样条阶数，用于控制高斯近似的尺度和形状。

输出结果：输出数组与 `x` 形状一致，每个元素为对应位置处的高斯近似 B 样条响应。

GPU 实现思路：GPU 侧每个线程计算一个采样点的高斯样条值，输出可直接作为滤波或相关核。

CPU 实现思路：CPU 侧按同一解析表达式逐点生成核函数。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> gauss_spline(
    const cusignal::core::DeviceArray<float>& x, int n);
```

对齐情况：`gauss_spline(x, n)` 常用接口已对齐；完整样条拟合工具链未展开。

### 5.10.4 `correlate2d`

功能说明：`correlate2d` 对二维矩阵执行互相关，可用于二维谱图、图像式特征和局部模板匹配。

GPU 接口：`cusignal::core::DeviceArray<float> correlate2d(const cusignal::core::DeviceArray<float>& in1, const cusignal::core::DeviceArray<float>& in2, const std::string& mode="full", const std::string& boundary="fill", float fillvalue=0.0f);`

CPU 接口：`cusignal::core::HostArray<float> correlate2d(const cusignal::core::HostArray<float>& in1, const cusignal::core::HostArray<float>& in2, const std::string& mode="full", const std::string& boundary="fill", float fillvalue=0.0f);`

输入参数：

- `in1`：第一路二维输入矩阵，通常作为被匹配数据。
- `in2`：第二路二维输入矩阵，通常作为相关模板。
- `mode`：输出尺寸模式，支持 `full`、`same`、`valid`。
- `boundary`：边界处理方式，支持 `fill`、`symm`、`wrap`。
- `fillvalue`：`boundary="fill"` 时越界区域使用的填充值。

输出结果：二维相关矩阵，尺寸由 `mode` 决定。

GPU 实现思路：GPU 版本位于 `src/gpu/correlate/correlate.cu`，以输出元素为并行粒度，每个线程遍历对应重叠区域并完成乘加累积。

CPU 实现思路：CPU 版本位于 `src/cpu/correlate/correlate.cpp`，按二维相关定义逐点计算，便于验证边界模式。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> correlate2d(
    const cusignal::core::DeviceArray<float>& in1,
    const cusignal::core::DeviceArray<float>& in2,
    const std::string& mode,
    const std::string& boundary,
    float fillvalue);
```

对齐情况：`full/same/valid` 输出模式和 `fill/symm/wrap` 边界语义已实现并验证。

### 5.10.5 `correlation_lags`

功能说明：`correlation_lags` 根据输入长度和相关模式生成滞后坐标轴，用于解释相关峰对应的时间偏移。

GPU 接口：`cusignal::core::DeviceArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode="full");`

CPU 接口：`cusignal::core::HostArray<int> correlation_lags(int in1_len, int in2_len, const std::string& mode="full");`

输入参数：

- `in1_len`：第一路信号长度。
- `in2_len`：第二路信号长度。
- `mode`：相关运算模式，支持 `full`、`same`、`valid`。

输出结果：整型滞后序列，用于将相关结果索引映射为相对延迟。

GPU 实现思路：GPU 侧按输出索引并行生成滞后坐标。

CPU 实现思路：CPU 侧按 `full/same/valid` 的滞后定义直接生成数组。

代表性源码：

```cpp
cusignal::core::DeviceArray<int> correlation_lags(
    int in1_len, int in2_len, const std::string& mode = "full");
```

对齐情况：常用模式下的滞后轴定义已对齐。

### 5.10.6 `firwin2`

功能说明：`firwin2` 使用频率采样法设计 FIR 滤波器，适合根据指定频率响应曲线生成滤波器系数。

GPU 接口：`cusignal::core::DeviceArray<float> firwin2(int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, int nfreqs=-1, const std::string& window="hamming", float nyq=-1.0f, bool antisymmetric=false, float fs=-1.0f);`

CPU 接口：`cusignal::core::HostArray<float> firwin2(int numtaps, const std::vector<float>& freq, const std::vector<float>& gain, int nfreqs=-1, const std::string& window="hamming", float nyq=-1.0f, bool antisymmetric=false, float fs=-1.0f);`

输入参数：

- `numtaps`：输出 FIR 滤波器抽头数。
- `freq`：归一化或按 `fs` 标定的频率采样点序列。
- `gain`：与 `freq` 一一对应的目标幅频响应。
- `nfreqs`：内部频率网格长度，取 `-1` 时自动选择。
- `window`：施加到时域系数上的窗函数。
- `nyq`：兼容旧接口的奈奎斯特频率参数。
- `antisymmetric`：是否设计反对称 FIR。
- `fs`：采样率，取负值时使用默认归一化频率。

输出结果：长度为 `numtaps` 的 FIR 系数数组。

GPU 实现思路：GPU 版本位于 `src/gpu/filter_design/fir_filter_design.cu`，先构造离散频率响应，再通过设备端 IDFT 生成时域系数并施加窗函数。

CPU 实现思路：CPU 版本位于 `src/cpu/filter_design/fir_filter_design.cpp`，采用相同频率采样与时域变换逻辑。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> firwin2(
    int numtaps, const std::vector<float>& freq, const std::vector<float>& gain,
    int nfreqs, const std::string& window, float nyq, bool antisymmetric, float fs);
```

对齐情况：常用 `freq/gain/window/fs/antisymmetric` 参数已实现；当前重点覆盖 `float32`。

### 5.10.7 `firfilter2`

功能说明：`firfilter2` 是 FIR 滤波接口的附加变体，用于补齐滤波模块接口覆盖。

GPU 接口：`cusignal::core::DeviceArray<float> firfilter2(const cusignal::core::DeviceArray<float>& b, const cusignal::core::DeviceArray<float>& x, int axis=-1);`

CPU 接口：`cusignal::core::HostArray<float> firfilter2(const cusignal::core::HostArray<float>& b, const cusignal::core::HostArray<float>& x, int axis=-1);`

输入参数：

- `b`：FIR 滤波器系数数组。
- `x`：待滤波信号，可为一维或按 `axis` 指定处理轴的多维数组。
- `axis`：执行滤波的维度，`-1` 表示最后一维。

输出结果：与 `x` 形状一致，保存沿指定轴卷积滤波后的结果。

GPU 实现思路：GPU 侧复用 FIR 滤波核心 Kernel，将输出位置映射到线程，沿指定轴执行卷积累加。

CPU 实现思路：CPU 侧按 FIR 定义逐点累加，保持与 GPU 相同的 `axis` 语义。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> firfilter2(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);
```

对齐情况：常用 `b/x/axis` 接口与输出形状已对齐。

### 5.10.8 `lfilter_zi`

功能说明：`lfilter_zi` 计算线性滤波器稳态初始条件，用于减少滤波起始瞬态。

GPU 接口：`cusignal::core::DeviceArray<float> lfilter_zi(const cusignal::core::DeviceArray<float>& b, const cusignal::core::DeviceArray<float>& a);`

CPU 接口：`cusignal::core::HostArray<float> lfilter_zi(const cusignal::core::HostArray<float>& b, const cusignal::core::HostArray<float>& a);`

输入参数：

- `b`：滤波器分子系数。
- `a`：滤波器分母系数。

输出结果：长度为 `max(len(a), len(b)) - 1` 的稳态初始条件向量，可用于 `lfilter` 初始化以降低起始瞬态。

GPU 实现思路：GPU 版本根据滤波器系数构建稳态条件并计算输出项，避免附录算子验证中退回 CPU。

CPU 实现思路：CPU 版本按稳态方程直接求取初始状态。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> lfilter_zi(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& a);
```

对齐情况：常用接口与稳态语义已对齐，异常系数输入会显式报错。

### 5.10.9 `hilbert2`

功能说明：`hilbert2` 对二维实数矩阵生成二维解析信号。

GPU 接口：`cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert2(const cusignal::core::DeviceArray<float>& x, int N0=-1, int N1=-1);`

CPU 接口：`cusignal::core::HostArray<cusignal::core::Complex64> hilbert2(const cusignal::core::HostArray<float>& x, int N0=-1, int N1=-1);`

输入参数：

- `x`：二维实值输入矩阵。
- `N0`：第一维 FFT/解析信号计算长度，取 `-1` 时使用输入第一维长度。
- `N1`：第二维 FFT/解析信号计算长度，取 `-1` 时使用输入第二维长度。

输出结果：二维复数解析信号矩阵，尺寸由 `N0/N1` 或输入尺寸决定。

GPU 实现思路：GPU 版本使用二维频域掩膜构造解析信号，核心计算依赖 cuFFT 和设备端频域权重 Kernel。

CPU 实现思路：CPU 版本按二维频域解析信号定义构造结果。

代表性源码：

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert2(
    const cusignal::core::DeviceArray<float>& x, int N0 = -1, int N1 = -1);
```

对齐情况：二维解析信号常用接口已实现；当前聚焦实值二维输入。

### 5.10.10 `freq_shift`

功能说明：`freq_shift` 对信号乘以复指数，实现频率搬移。

GPU 接口：`cusignal::core::DeviceArray<cusignal::core::Complex64> freq_shift(const cusignal::core::DeviceArray<float>& x, float freq, float fs);`

CPU 接口：`cusignal::core::HostArray<cusignal::core::Complex64> freq_shift(const cusignal::core::HostArray<float>& x, float freq, float fs);`

输入参数：

- `x`：待频移的实值或复值输入信号。
- `freq`：目标频移量，单位与采样率一致。
- `fs`：输入信号采样率。

输出结果：与 `x` 等长的复数序列，等价于原信号乘以 `exp(j*2*pi*freq*n/fs)`。

GPU 实现思路：GPU 侧每个线程负责一个采样点，计算复指数并与输入样本相乘。

CPU 实现思路：CPU 侧逐点计算复指数调制，作为可解释参考。

代表性源码：

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> freq_shift(
    const cusignal::core::DeviceArray<float>& x, float freq, float fs);
```

对齐情况：常用实数与复数输入版本已实现。

### 5.10.11 `detrend`

功能说明：`detrend` 移除信号中的常量趋势或线性趋势，常用于频谱分析前处理。

GPU 接口：`cusignal::core::DeviceArray<float> detrend(const cusignal::core::DeviceArray<float>& data, int axis=-1, const std::string& type="linear", int bp=0, bool overwrite_data=false);`

CPU 接口：`cusignal::core::HostArray<float> detrend(const cusignal::core::HostArray<float>& data, int axis=-1, const std::string& type="linear", int bp=0, bool overwrite_data=false);`

输入参数：

- `data`：待去趋势的一维或多维输入数组。
- `axis`：沿哪一维执行去趋势。
- `type`：去趋势类型，支持 `constant` 和 `linear`。
- `bp`：分段线性去趋势的断点位置，当前常用路径以单段为主。
- `overwrite_data`：接口兼容参数，用于表达是否允许原地覆盖。

输出结果：与 `data` 形状一致，保存去除常量或线性趋势后的结果。

GPU 实现思路：GPU 侧对常量趋势执行并行均值计算，对线性趋势计算回归系数并在设备端批量扣除。

CPU 实现思路：CPU 侧按均值或最小二乘直线拟合处理。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> detrend(
    const cusignal::core::DeviceArray<float>& data,
    int axis, const std::string& type, int bp, bool overwrite_data);
```

对齐情况：`constant/linear` 常用模式已实现，非法 `type` 会显式报错。

### 5.10.12 `wiener`

功能说明：`wiener` 执行 Wiener 自适应滤波，根据局部统计量抑制噪声。

GPU 接口：`cusignal::core::DeviceArray<float> wiener(const cusignal::core::DeviceArray<float>& im, int mysize=3, float noise=-1.0f);`

CPU 接口：`cusignal::core::HostArray<float> wiener(const cusignal::core::HostArray<float>& im, int mysize=3, float noise=-1.0f);`

输入参数：

- `im`：待滤波的一维信号或二维图像数据。
- `mysize`：局部统计窗口大小。
- `noise`：噪声功率估计，取负值时由局部方差自动估计。

输出结果：与 `im` 形状一致，每个位置为基于局部均值和局部方差计算得到的 Wiener 滤波值。

GPU 实现思路：GPU 侧每个线程统计局部窗口均值和方差，再应用 Wiener 滤波公式。

CPU 实现思路：CPU 侧按窗口逐点扫描，保持统计量计算过程透明。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> wiener(
    const cusignal::core::DeviceArray<float>& im, int mysize = 3, float noise = -1.0f);
```

对齐情况：常用滤波语义已对齐；当前重点覆盖规则窗口与 `float32` 输入。

### 5.10.13 `resample`

功能说明：`resample` 基于频域变换将信号重采样到指定长度，可选择返回新的时间轴。

GPU 接口：`cusignal::core::DeviceArray<float> resample(const cusignal::core::DeviceArray<float>& x, int num, int axis=0, const std::string& window="", const std::string& domain="time");`

CPU 接口：`cusignal::core::HostArray<float> resample(const cusignal::core::HostArray<float>& x, int num, int axis=0, const std::string& window="", const std::string& domain="time");`

输入参数：

- `x`：待重采样信号，可为一维或按 `axis` 指定处理轴的多维数组。
- `num`：目标采样点数。
- `axis`：重采样所在维度。
- `window`：频域重采样前施加的窗函数或窗函数名称。
- `domain`：输入所在域，`time` 表示时域输入，`freq` 表示频域输入。

输出结果：沿 `axis` 变为 `num` 个采样点的重采样结果；带时间轴重载会同时返回新的采样时间数组。

GPU 实现思路：GPU 版本使用 cuFFT 转入频域，按目标长度复制或截断频谱，再经逆变换回到时域。

CPU 实现思路：CPU 版本按相同频域重采样流程执行，用于验证输出长度和时间轴公式。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> resample(
    const cusignal::core::DeviceArray<float>& x,
    int num, int axis, const std::string& window, const std::string& domain);
```

对齐情况：`window`、`t` 返回和 `domain` 常用路径已收紧；当前主要覆盖 `float32`。

### 5.10.14 `upfirdn`

功能说明：`upfirdn` 完成上采样、FIR 滤波和下采样，是多率信号处理中最基础的组合算子。

GPU 接口：`cusignal::core::DeviceArray<float> upfirdn(const cusignal::core::DeviceArray<float>& h, const cusignal::core::DeviceArray<float>& x, int up=1, int down=1, int axis=-1, const std::string& mode="constant", float cval=0.0f);`

CPU 接口：`cusignal::core::HostArray<float> upfirdn(const cusignal::core::HostArray<float>& h, const cusignal::core::HostArray<float>& x, int up=1, int down=1, int axis=-1, const std::string& mode="constant", float cval=0.0f);`

输入参数：

- `h`：FIR 滤波器系数。
- `x`：待处理信号，可为一维或多维数组。
- `up`：上采样倍数。
- `down`：下采样倍数。
- `axis`：沿哪一维执行多率处理。
- `mode`：边界扩展方式。
- `cval`：常量边界模式下的填充值。

输出结果：先上采样、再 FIR 滤波、最后下采样后的序列。

GPU 实现思路：GPU 侧以输出样本为线程粒度，反向映射到上采样后的有效输入位置并完成滤波累加。

CPU 实现思路：CPU 侧显式执行边界补偿、插值、滤波和抽取逻辑。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> upfirdn(
    const cusignal::core::DeviceArray<float>& h,
    const cusignal::core::DeviceArray<float>& x,
    int up, int down, int axis, const std::string& mode, float cval);
```

对齐情况：常用边界模式已覆盖；更宽数据类型可后续补充。

### 5.10.15 `resample_poly`

功能说明：`resample_poly` 使用多相滤波实现有理数倍重采样。

GPU 接口：`cusignal::core::DeviceArray<float> resample_poly(const cusignal::core::DeviceArray<float>& x, int up, int down, int axis=0, const std::string& window="kaiser:5.0", const std::string& padtype="constant", float cval=0.0f);`

CPU 接口：`cusignal::core::HostArray<float> resample_poly(const cusignal::core::HostArray<float>& x, int up, int down, int axis=0, const std::string& window="kaiser:5.0", const std::string& padtype="constant", float cval=0.0f);`

输入参数：

- `x`：待重采样信号。
- `up`：上采样倍数。
- `down`：下采样倍数。
- `axis`：重采样处理轴。
- `window`：原型低通滤波器的窗函数或窗参数。
- `padtype`：边界填充方式。
- `cval`：常量填充值。

输出结果：按 `up/down` 比例完成有理数倍采样率转换后的信号。

GPU 实现思路：GPU 侧复用滤波器设计与 `upfirdn` 计算路径，形成多相重采样链路。

CPU 实现思路：CPU 侧采用相同的“设计原型滤波器 + 多率滤波”流程。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> resample_poly(
    const cusignal::core::DeviceArray<float>& x,
    int up, int down, int axis, const std::string& window,
    const std::string& padtype, float cval);
```

对齐情况：常用 `window/padtype` 参数已实现，非法比例参数会显式报错。

### 5.10.16 `decimate`

功能说明：`decimate` 实现滤波后抽取降采样，用于降低采样率并抑制混叠。

GPU 接口：`cusignal::core::DeviceArray<float> decimate(const cusignal::core::DeviceArray<float>& x, int q, int n=-1, const std::string& ftype="iir", int axis=-1, bool zero_phase=true);`

CPU 接口：`cusignal::core::HostArray<float> decimate(const cusignal::core::HostArray<float>& x, int q, int n=-1, const std::string& ftype="iir", int axis=-1, bool zero_phase=true);`

输入参数：

- `x`：待抽取降采样的输入信号。
- `q`：抽取因子，即输出采样率为原采样率的 `1/q`。
- `n`：滤波器阶数，取 `-1` 时采用默认阶数。
- `ftype`：抗混叠滤波器类型。
- `axis`：处理轴。
- `zero_phase`：是否进行零相位补偿。

输出结果：滤波并抽取后的降采样序列。

GPU 实现思路：GPU 侧通过低通 FIR 与抽取组合实现常用路径，输出位置直接映射到降采样索引。

CPU 实现思路：CPU 侧按滤波后抽取的定义实现，用于验证长度和边界行为。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> decimate(
    const cusignal::core::DeviceArray<float>& x,
    int q, int n, const std::string& ftype, int axis, bool zero_phase);
```

对齐情况：常用降采样接口可用；复杂 IIR 设计组合仍是后续扩展方向。

### 5.10.17 `sosfilt`

功能说明：`sosfilt` 使用二阶节形式执行 IIR 滤波，数值稳定性优于直接高阶系数形式。

GPU 接口：`cusignal::core::DeviceArray<float> sosfilt(const cusignal::core::DeviceArray<float>& sos, const cusignal::core::DeviceArray<float>& x, int axis=-1);`

CPU 接口：`cusignal::core::HostArray<float> sosfilt(const cusignal::core::HostArray<float>& sos, const cusignal::core::HostArray<float>& x, int axis=-1);`

输入参数：

- `sos`：形状为 `[sections, 6]` 的二阶节系数矩阵，每行依次保存 `b0,b1,b2,a0,a1,a2`。
- `x`：待滤波输入信号。
- `axis`：滤波处理轴。
- `zi`：可选初始滤波状态，仅带状态重载使用。

输出结果：无状态接口输出与 `x` 形状一致的滤波结果；带 `zi` 的重载还会返回滤波结束状态 `zf`。

GPU 实现思路：GPU 侧按样本序列和二阶节级联执行递推滤波。IIR 单序列并行度有限，但多通道批处理可利用 GPU。

CPU 实现思路：CPU 侧按二阶节级联公式逐样本递推，是验证状态传递和 `zi/zf` 布局的参考路径。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> sosfilt(
    const cusignal::core::DeviceArray<float>& sos,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);
```

对齐情况：无状态和带 `zi/zf` 接口已实现，多维状态布局已收紧。

### 5.10.18 `channelize_poly`

功能说明：`channelize_poly` 用多相滤波器组将宽带输入分解为多个子带通道。

GPU 接口：`cusignal::core::DeviceArray<cusignal::core::Complex64> channelize_poly(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& h, int n_chans);`

CPU 接口：`cusignal::core::HostArray<cusignal::core::Complex64> channelize_poly(const cusignal::core::HostArray<float>& x, const cusignal::core::HostArray<float>& h, int n_chans);`

输入参数：

- `x`：宽带实值输入信号。
- `h`：多相信道化使用的原型低通滤波器系数。
- `n_chans`：拆分得到的子信道数量。

输出结果：复数信道化矩阵，矩阵维度对应时间块和子信道索引。

GPU 实现思路：GPU 侧按“时间块 × 通道”组织线程，每个线程计算一个通道输出点并叠加对应多相分支。

CPU 实现思路：CPU 侧显式遍历时间块、通道和滤波器抽头，用于验证通道索引和输出布局。

代表性源码：

```cpp
cusignal::core::DeviceArray<cusignal::core::Complex64> channelize_poly(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& h,
    int n_chans);
```

对齐情况：常用规则滤波器长度和 `float32` 输入场景已实现。

### 5.10.19 `stft`

功能说明：`stft` 对信号分帧、加窗并执行 FFT，输出短时傅里叶复谱。

GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<float>, DeviceArray<Complex64>> stft(const DeviceArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& boundary, bool padded, int axis);`

CPU 接口：`std::tuple<HostArray<float>, HostArray<float>, HostArray<Complex64>> stft(const HostArray<float>& x, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& boundary, bool padded, int axis);`

输入参数：

- `x`：待分析的时域输入信号。
- `fs`：采样率。
- `window`：分帧后使用的窗函数。
- `nperseg`：每帧样本数。
- `noverlap`：相邻帧重叠样本数。
- `nfft`：FFT 点数。
- `detrend`：每帧去趋势方式。
- `return_onesided`：实信号是否只返回单边频谱。
- `boundary`：信号边界扩展方式。
- `padded`：末尾是否补零以覆盖完整帧。
- `axis`：分析轴。

输出结果：依次返回频率轴、时间轴和复数 STFT 矩阵。

GPU 实现思路：GPU 版本位于 `src/gpu/spectral/spectral.cu`，先由 Kernel 构造加窗分帧矩阵，再使用 cuFFT 批量完成各帧频谱计算。

CPU 实现思路：CPU 版本位于 `src/cpu/spectral/spectral.cpp`，按分帧、加窗、频域变换、输出整理的标准流程执行。

代表性源码：

```cpp
stft(x, fs, window, nperseg, noverlap, nfft, detrend,
     return_onesided, boundary, padded, axis);
```

对齐情况：常用 `window/nperseg/noverlap/nfft/boundary/axis` 参数已实现，并支持任务相关 ND 批处理。

### 5.10.20 `csd`

功能说明：`csd` 计算两路信号的交叉功率谱密度。

GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<Complex64>> csd(const DeviceArray<float>& x, const DeviceArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average);`

CPU 接口：`std::tuple<HostArray<float>, HostArray<Complex64>> csd(const HostArray<float>& x, const HostArray<float>& y, float fs, const std::string& window, int nperseg, int noverlap, int nfft, const std::string& detrend, bool return_onesided, const std::string& scaling, int axis, const std::string& average);`

输入参数：

- `x`：第一路输入信号。
- `y`：第二路输入信号，形状需要与 `x` 匹配。
- `fs`：采样率。
- `window`：分段窗函数。
- `nperseg`：每段长度。
- `noverlap`：段间重叠长度。
- `nfft`：FFT 点数。
- `detrend`：分段去趋势方式。
- `return_onesided`：是否返回单边谱。
- `scaling`：谱密度缩放方式。
- `axis`：分析轴。
- `average`：跨段平均方式，支持 `mean` 和 `median`。

输出结果：频率轴和复数交叉谱密度数组。

GPU 实现思路：GPU 侧复用 STFT 分帧频谱，再在设备端执行逐频点共轭乘法和跨帧平均。

CPU 实现思路：CPU 侧按同样流程显式构造交叉谱，支持 `mean/median` 平均方式验证。

代表性源码：

```cpp
csd(x, y, fs, window, nperseg, noverlap, nfft,
    detrend, return_onesided, scaling, axis, average);
```

对齐情况：`average=mean/median`、不同长度输入保护和常用缩放语义已收紧。

### 5.10.21 `istft`

功能说明：`istft` 将短时傅里叶复谱重构回时域信号，是 STFT 的逆变换。

GPU 接口：`std::tuple<DeviceArray<float>, DeviceArray<float>> istft(const DeviceArray<Complex64>& Zxx, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool input_onesided, bool boundary, int time_axis, int freq_axis);`

CPU 接口：`std::tuple<HostArray<float>, HostArray<float>> istft(const HostArray<Complex64>& Zxx, float fs, const std::string& window, int nperseg, int noverlap, int nfft, bool input_onesided, bool boundary, int time_axis, int freq_axis);`

输入参数：

- `Zxx`：待逆变换的复数 STFT 矩阵。
- `fs`：采样率。
- `window`：正变换阶段使用的窗函数。
- `nperseg`：每帧样本数。
- `noverlap`：帧间重叠长度。
- `nfft`：FFT 点数。
- `input_onesided`：输入是否为单边谱。
- `boundary`：是否按边界补偿规则裁剪重构结果。
- `time_axis`：STFT 矩阵中的时间帧轴。
- `freq_axis`：STFT 矩阵中的频率轴。

输出结果：重构时间轴和重构时域信号。

GPU 实现思路：GPU 侧执行批量逆 FFT，并通过 overlap-add 方式合成时域序列。

CPU 实现思路：CPU 侧按逆变换和窗函数归一化公式逐帧重叠相加。

代表性源码：

```cpp
istft(Zxx, fs, window, nperseg, noverlap, nfft,
      input_onesided, boundary, time_axis, freq_axis);
```

对齐情况：常用 `time_axis/freq_axis/boundary` 已实现，并补充多维批处理重构测试。

### 5.10.22 `lombscargle`

功能说明：`lombscargle` 计算非均匀采样数据的 Lomb-Scargle 周期图。

GPU 接口：`cusignal::core::DeviceArray<float> lombscargle(const cusignal::core::DeviceArray<float>& x, const cusignal::core::DeviceArray<float>& y, const cusignal::core::DeviceArray<float>& freqs, bool precenter=false, bool normalize=false);`

CPU 接口：`cusignal::core::HostArray<float> lombscargle(const cusignal::core::HostArray<float>& x, const cusignal::core::HostArray<float>& y, const cusignal::core::HostArray<float>& freqs, bool precenter=false, bool normalize=false);`

输入参数：

- `x`：非均匀采样时刻数组。
- `y`：与 `x` 一一对应的观测值。
- `freqs`：需要评估的角频率或频率采样点。
- `precenter`：是否先去除 `y` 的均值。
- `normalize`：是否对周期图功率归一化。

输出结果：输出数组长度与 `freqs` 一致，每个元素为对应频率处的 Lomb-Scargle 周期图功率。

GPU 实现思路：GPU 侧将每个待评估频率映射为并行任务，对所有样本累加三角函数项。

CPU 实现思路：CPU 侧逐频率计算周期图，用于验证非均匀采样公式。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> lombscargle(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& y,
    const cusignal::core::DeviceArray<float>& freqs,
    bool precenter, bool normalize);
```

对齐情况：常用 `precenter/normalize` 参数已实现，当前以 `float32` 输入为主。

### 5.10.23 `vectorstrength`

功能说明：`vectorstrength` 计算事件序列相对于给定周期的锁相强度和平均相位。

GPU 接口：`std::tuple<float, float> vectorstrength(const cusignal::core::DeviceArray<float>& events, float period);`

CPU 接口：`std::tuple<float, float> vectorstrength(const cusignal::core::HostArray<float>& events, float period);`

输入参数：

- `events`：事件发生时刻数组。
- `period`：用于相位折叠的周期长度。

输出结果：二元组，第一项为向量强度，第二项为平均相位。

GPU 实现思路：GPU 侧并行计算每个事件对应的正弦和余弦分量，再规约得到平均向量。

CPU 实现思路：CPU 侧逐事件累加复平面单位向量。

代表性源码：

```cpp
std::tuple<float, float> vectorstrength(
    const cusignal::core::DeviceArray<float>& events, float period);
```

对齐情况：单周期常用接口已对齐，多周期向量化形式可继续扩展。

### 5.10.24 `linspace`

功能说明：`linspace` 生成均匀采样序列，是时间轴和频率轴构造的基础工具。

GPU 接口：`cusignal::core::DeviceArray<float> linspace(float start, float stop, int num, bool endpoint=true);`

CPU 接口：`cusignal::core::HostArray<float> linspace(float start, float stop, int num, bool endpoint=true);`

输入参数：

- `start`：序列起点。
- `stop`：序列终点。
- `num`：生成样本数量。
- `endpoint`：是否包含 `stop`。

输出结果：长度为 `num` 的一维均匀采样序列。

GPU 实现思路：GPU 侧每个线程根据线性步长生成一个输出点。

CPU 实现思路：CPU 侧逐点生成相同线性序列。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> linspace(
    float start, float stop, int num, bool endpoint = true);
```

对齐情况：常用 `endpoint` 语义已对齐。

### 5.10.25 `sawtooth`

功能说明：`sawtooth` 生成锯齿波或三角波，用于测试周期非正弦信号。

GPU 接口：`cusignal::core::DeviceArray<float> sawtooth(const cusignal::core::DeviceArray<float>& t, float width=1.0f);`

CPU 接口：`cusignal::core::HostArray<float> sawtooth(const cusignal::core::HostArray<float>& t, float width=1.0f);`

输入参数：

- `t`：波形采样位置，通常为相位或时间数组。
- `width`：一个周期内上升段所占比例，`width=1` 为标准锯齿波，`width=0.5` 为对称三角波。

输出结果：与 `t` 形状一致，每个元素为对应位置处的波形幅值。

GPU 实现思路：GPU 侧逐样本根据周期归一化位置和 `width` 分段计算幅值。

CPU 实现思路：CPU 侧按同一分段公式逐点生成波形。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> sawtooth(
    const cusignal::core::DeviceArray<float>& t, float width = 1.0f);
```

对齐情况：常用 `width` 参数语义已对齐，非法范围会显式报错。

### 5.10.26 `unit_pulse`

功能说明：`unit_pulse` 生成单位脉冲序列，常用于系统冲激响应测试。

GPU 接口：`cusignal::core::DeviceArray<float> unit_pulse(int num_samples, int idx=0);`

CPU 接口：`cusignal::core::HostArray<float> unit_pulse(int num_samples, int idx=0);`

输入参数：

- `num_samples`：输出序列长度。
- `idx`：单位脉冲所在的样本索引。

输出结果：长度为 `num_samples` 的一维序列，其中 `idx` 位置为 `1`，其他位置为 `0`。

GPU 实现思路：GPU 侧每个线程判断自身索引是否为脉冲位置并写出 `0/1`。

CPU 实现思路：CPU 侧初始化全零数组后设置脉冲点。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> unit_pulse(
    int num_samples, int idx = 0);
```

对齐情况：整数索引形式已对齐，扩展字符串位置形式可后续补充。

### 5.10.27 `qmoflet`

功能说明：`qmoflet` 根据原型滤波器构造正交镜像滤波器系数。

GPU 接口：`cusignal::core::DeviceArray<float> qmoflet(const cusignal::core::DeviceArray<float>& hk);`

CPU 接口：`cusignal::core::HostArray<float> qmoflet(const cusignal::core::HostArray<float>& hk);`

输入参数：

- `hk`：原型低通滤波器系数数组。

输出结果：与 `hk` 等长的正交镜像滤波器系数，生成过程包含系数反序和交替符号变换。

GPU 实现思路：GPU 侧每个线程处理一个输出系数，根据索引完成反序访问和符号变换。

CPU 实现思路：CPU 侧逐项执行同样的反序与交替符号逻辑。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> qmoflet(
    const cusignal::core::DeviceArray<float>& hk);
```

对齐情况：常用 QMF 构造语义已对齐。

### 5.10.28 `cwtlet`

功能说明：`cwtlet` 是附录连续小波模板接口，用于提供可独立验证的小波模板输出。

GPU 接口：`cusignal::core::DeviceArray<float> cwtlet(int M);`

CPU 接口：`cusignal::core::HostArray<float> cwtlet(int M);`

输入参数：

- `M`：需要生成的小波模板长度。

输出结果：长度为 `M` 的连续小波模板数组。

GPU 实现思路：GPU 侧先计算模板归一化统计量，再并行填充输出。

CPU 实现思路：CPU 侧按相同模板公式逐点生成结果。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> cwtlet(int M);
```

对齐情况：作为赛题扩展接口已提供稳定可调用实现；更丰富的小波模板参数可后续扩展。

### 5.10.29 `argrelmin`

功能说明：`argrelmin` 查找局部极小值，是通用局部极值检测接口的极小值专用封装。

GPU 接口：`cusignal::core::DeviceArray<int> argrelmin(const cusignal::core::DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`

CPU 接口：`cusignal::core::HostArray<int> argrelmin(const cusignal::core::HostArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`

输入参数：

- `data`：待检测局部极小值的输入数组。
- `axis`：沿哪一维执行邻域比较。
- `order`：候选点左右两侧需要比较的邻域半径。
- `mode`：边界索引处理方式，支持 `clip` 和 `wrap`。

输出结果：局部极小值索引；一维输入返回索引序列，多维输入返回坐标矩阵。

GPU 实现思路：GPU 侧复用 `argrelextrema` Kernel，每个候选点并行检查两侧邻域。

CPU 实现思路：CPU 侧沿指定轴逐点比较邻域，保持结果坐标语义可验证。

代表性源码：

```cpp
cusignal::core::DeviceArray<int> argrelmin(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0, int order = 1, const std::string& mode = "clip");
```

对齐情况：`axis/order/mode` 常用语义已对齐，并支持 ND 坐标输出。

### 5.10.30 `argrelmax`

功能说明：`argrelmax` 查找局部极大值，是任务二峰值定位和附录验证中常用的峰值检测接口。

GPU 接口：`cusignal::core::DeviceArray<int> argrelmax(const cusignal::core::DeviceArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`

CPU 接口：`cusignal::core::HostArray<int> argrelmax(const cusignal::core::HostArray<float>& data, int axis=0, int order=1, const std::string& mode="clip");`

输入参数：

- `data`：待检测局部极大值的输入数组。
- `axis`：沿哪一维执行邻域比较。
- `order`：候选点左右两侧需要比较的邻域半径。
- `mode`：边界索引处理方式，支持 `clip` 和 `wrap`。

输出结果：局部极大值索引；一维输入返回索引序列，多维输入返回 ND 坐标矩阵。

GPU 实现思路：GPU 侧将比较器设置为 `greater`，并行判断每个候选点是否大于邻域样本。

CPU 实现思路：CPU 侧按相同比较器逐点扫描，验证边界 `clip/wrap` 行为。

代表性源码：

```cpp
cusignal::core::DeviceArray<int> argrelmax(
    const cusignal::core::DeviceArray<float>& data,
    int axis = 0, int order = 1, const std::string& mode = "clip");
```

对齐情况：常用接口与 ND `axis` 语义已对齐。

### 5.10.31 `blackman`

功能说明：`blackman` 生成 Blackman 窗，用于降低频谱泄漏。

GPU 接口：`cusignal::core::DeviceArray<float> blackman(int M, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> blackman(int M, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `sym`：是否生成对称窗，`true` 用于滤波器设计，`false` 用于周期谱分析。

输出结果：长度为 `M` 的 Blackman 窗序列。

GPU 实现思路：GPU 侧复用广义余弦窗 Kernel，逐点计算余弦加权和。

CPU 实现思路：CPU 侧按同一余弦展开式逐点生成。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> blackman(int M, bool sym = true);
```

对齐情况：常用 `M/sym` 语义已对齐。

### 5.10.32 `general_cosine`

功能说明：`general_cosine` 根据给定余弦系数生成通用余弦窗，是多种经典窗函数的母函数。

GPU 接口：`cusignal::core::DeviceArray<float> general_cosine(int M, const std::vector<float>& a, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> general_cosine(int M, const std::vector<float>& a, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `a`：通用余弦窗的系数数组，各系数对应不同阶余弦项。
- `sym`：是否生成对称窗。

输出结果：长度为 `M` 的通用余弦窗序列。

GPU 实现思路：GPU 侧将每个窗函数采样点分配给一个线程，循环累加系数项。

CPU 实现思路：CPU 侧逐点累加余弦项，用于验证任意系数输入。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> general_cosine(
    int M, const std::vector<float>& a, bool sym = true);
```

对齐情况：通用余弦窗常用接口已对齐。

### 5.10.33 `general_gaussian`

功能说明：`general_gaussian` 生成广义高斯窗，可通过形状参数控制峰形。

GPU 接口：`cusignal::core::DeviceArray<float> general_gaussian(int M, float p, float sig, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> general_gaussian(int M, float p, float sig, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `p`：广义高斯窗的形状参数。
- `sig`：尺度或标准差参数。
- `sym`：是否生成对称窗。

输出结果：长度为 `M` 的广义高斯窗序列。

GPU 实现思路：GPU 侧逐点计算广义高斯指数公式。

CPU 实现思路：CPU 侧逐点计算相同公式，便于验证参数边界。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> general_gaussian(
    int M, float p, float sig, bool sym = true);
```

对齐情况：常用接口与输出语义已对齐。

### 5.10.34 `hanning`

功能说明：`hanning` 生成 Hann 窗，是谱分析和滤波器设计中常用窗函数。

GPU 接口：`cusignal::core::DeviceArray<float> hanning(int M, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> hanning(int M, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `sym`：是否生成对称 Hann 窗。

输出结果：长度为 `M` 的 Hann 窗序列。

GPU 实现思路：GPU 侧通过广义余弦窗 Kernel 生成，系数对应 Hann 形式。

CPU 实现思路：CPU 侧复用通用余弦窗公式生成。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> hanning(int M, bool sym = true);
```

对齐情况：常用接口与窗函数语义已对齐。

### 5.10.35 `kaiser`

功能说明：`kaiser` 生成 Kaiser 窗，通过 `beta` 控制主瓣宽度和旁瓣衰减。

GPU 接口：`cusignal::core::DeviceArray<float> kaiser(int M, float beta, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> kaiser(int M, float beta, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `beta`：Kaiser 窗形状参数，用于控制主瓣宽度和旁瓣衰减。
- `sym`：是否生成对称窗。

输出结果：长度为 `M` 的 Kaiser 窗序列。

GPU 实现思路：GPU 侧逐点计算近似贝塞尔函数比值，生成窗函数样本。

CPU 实现思路：CPU 侧使用相同贝塞尔近似公式逐点计算。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> kaiser(
    int M, float beta, bool sym = true);
```

对齐情况：常用 `M/beta/sym` 接口已对齐。

### 5.10.36 `parzen`

功能说明：`parzen` 生成 Parzen 窗，适用于需要平滑过渡的谱估计场景。

GPU 接口：`cusignal::core::DeviceArray<float> parzen(int M, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> parzen(int M, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `sym`：是否生成对称 Parzen 窗。

输出结果：长度为 `M` 的 Parzen 窗序列。

GPU 实现思路：GPU 侧按 Parzen 分段多项式逐点计算。

CPU 实现思路：CPU 侧按同一分段公式生成，便于验证分段边界。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> parzen(int M, bool sym = true);
```

对齐情况：常用接口与分段窗函数语义已对齐。

### 5.10.37 `taylor`

功能说明：`taylor` 生成 Taylor 窗，常用于控制旁瓣电平的阵列或频谱处理场景。

GPU 接口：`cusignal::core::DeviceArray<float> taylor(int M, int nbar=4, float sll=30.0f, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> taylor(int M, int nbar=4, float sll=30.0f, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `nbar`：Taylor 窗中参与控制的近旁瓣数量。
- `sll`：目标旁瓣电平。
- `sym`：是否生成对称窗。

输出结果：长度为 `M` 的 Taylor 窗序列。

GPU 实现思路：GPU 侧计算 Taylor 窗系数后逐点生成窗函数值。

CPU 实现思路：CPU 侧按 Taylor 窗公式逐点计算，作为参数敏感场景的参考。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> taylor(
    int M, int nbar = 4, float sll = 30.0f, bool sym = true);
```

对齐情况：常用参数范围已覆盖；极端旁瓣配置可作为后续扩展。

### 5.10.38 `triang`

功能说明：`triang` 生成三角窗，常用于简单加窗和平滑场景。

GPU 接口：`cusignal::core::DeviceArray<float> triang(int M, bool sym=true);`

CPU 接口：`cusignal::core::HostArray<float> triang(int M, bool sym=true);`

输入参数：

- `M`：窗函数长度。
- `sym`：是否生成对称三角窗。

输出结果：长度为 `M` 的三角窗序列。

GPU 实现思路：GPU 侧逐点计算线性上升和下降段。

CPU 实现思路：CPU 侧按相同线性分段公式逐点生成。

代表性源码：

```cpp
cusignal::core::DeviceArray<float> triang(int M, bool sym = true);
```

对齐情况：常用接口与输出语义已对齐。

---

# 六、算子一致性检验与性能分析

## 6.1 任务一算子一致性检验

任务一一致性检验程序为 `tests/task1_operator_consistency.cpp`，覆盖 `pulse_compression`、`pulse_doppler`、`ca_cfar` 与 `ambgfun`。检验重点包括 CPU/GPU 数值一致性、形状正确性、检测索引一致性以及门限/掩码行为是否符合预期。

本节将从“主链关键算子误差”“阶段耗时对比”和“最终检测结果一致性”三个层面，对任务一的一致性检验结果进行归纳说明。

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

由表 6-1 与表 6-2 可见，任务一不仅在结果正确性上实现了稳定对齐，而且在频域重计算阶段体现出了明显的 GPU 性能优势，说明雷达工具类核心算子已经具备较好的工程可用性。

## 6.2 任务二算子一致性检验

任务二一致性检验程序为 `tests/task2_operator_consistency.cpp`，覆盖 `waveforms`、`windows`、`filter_design`、`filtering`、`bsplines`、`demod`、`correlate`、`spectral`、`wavelets`、`peak_finding`、`estimation`、2D/ND `axis` 支持以及非法输入保护。该程序不仅比较数值误差，还验证接口默认值、参数行为与异常抛出是否正确。

由于任务二涉及的模块范围更广，本节进一步从“模块覆盖”“关键结果误差”“阶段性能表现”和“导出数据一致性”四个方面进行说明。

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

综合表 6-3 至表 6-6 可以看出，任务二不仅完成了多模块主链闭环，而且在复杂多域特征提取过程中保持了较好的 GPU/CPU 数值一致性；与此同时，GPU 路径在主要重计算阶段体现出了较明显的整体加速效果。

## 6.3 附录算子一致性检验

附录算子的独立验证入口为：

- 一致性测试：`tests/appendix_operator_consistency.cpp`
- 报告脚本：`tests/appendix_compare_report.py`
- 报告文件：`tests/appendix_operator_report.md`

附录算子的验证目标并非单一任务结果，而是证明算子库在主链之外仍具备可复用、可扩展和可单独检验的模块能力。

根据 `tests/appendix_operator_report.md` 中保存的附录算子一致性检查结果，`appendix_operator_consistency` 已完成附录扩展算子的 CPU/GPU 对照验证，并对非法输入保护逻辑进行了单独检查。其运行摘要如下表所示。

### 表 6-7 附录算子一致性检查执行摘要

| 项目 | 检查结果 |
| --- | --- |
| 一致性测试入口 | `build/appendix_operator_consistency` |
| 报告文件 | `tests/appendix_operator_report.md` |
| 运行状态 | 通过 |
| 退出码 | `0` |
| 进程总耗时 | `3.765e-01 s` |
| 模块通过情况 | `5/5` |
| 检查项通过情况 | `50/50` |
| 失败原因 | 无 |

表 6-7 附录算子一致性检查执行摘要。

从终端检查摘要可以看出，附录算子一致性程序最终输出“检查项通过情况：`50/50`”和“附录算子一致性检查全部通过”。这说明附录中已纳入验证的扩展算子在当前测试输入下均满足 CPU/GPU 数值一致性要求，同时非法参数能够触发显式异常，符合算子库独立验证的设计目标。

### 表 6-8 附录算子模块验证汇总

| 模块 | 模块通过情况 | 代表检查项 | 代表指标 | 结论 |
| --- | --- | --- | --- | --- |
| `filtering` | 通过 | `sosfilt(zi).out` | RMSE=5.01408238e-08 | 数值一致 |
| `correlate` | 通过 | `correlate(method=fft)` | RMSE=1.09500724e-07 | 数值一致 |
| `spectral` | 通过 | `spectrogram(phase).matrix` | wrapped_RMSE=3.70316996e-06 | 数值一致 |
| `wavelets` | 通过 | `cwtlet` | RMSE=8.62626275e-09 | 数值一致 |
| `invalid_argument_guards` | 通过 | 非法参数异常检查 | 10/10 通过 | 行为正确 |

### 表 6-9 附录算子代表性数值结果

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

从表 6-7 至表 6-9 可以看出，本项目不是只完成“两个任务示例”，而是已经构建起“主链路算子 + 附录扩展算子 + 一致性检验 + 对比报告”的完整验证体系。

---

# 七、作品亮点总结

本作品已完成两项核心任务及多项附录算子的实现，形成了一套结构清晰、接口统一、可独立验证的 C++/CUDA 信号处理算子库。  
从工程实现角度看，项目已经具备较完整的提交基础：

1. 任务一与任务二主链路完整跑通；
2. 任务一与任务二关键算子具备 CPU/GPU 双实现；
3. 主链路结果、导出数据、误差指标与阶段耗时均可验证；
4. 附录额外算子已形成独立测试入口；
5. 文档、代码、测试和报告之间建立了较完整的验证闭环。

## 7.1 核心亮点

1. **统一复数与数组抽象**：使用 `Complex64`、`HostArray`、`DeviceArray` 统一 CPU/GPU 接口风格。  
2. **主链路与算子解耦**：应用层负责流程编排，核心计算逻辑统一沉淀在算子库中。  
3. **CPU/GPU 严格对照**：每个任务都有 CPU 版本、GPU 版本、对比报告和一致性检验。  
4. **突出 GPU 原生实现**：关键 GPU 算子采用 CUDA Kernel 与 `cuFFT` 实现，避免以 CPU 计算代替 GPU 计算。  
5. **验证材料完整**：既能展示最终任务结果，也能展示底层算子级别的精度与稳定性。

## 7.2 算法性能分析

本节结合两项任务的实测结果，从**算法实现效果与性能表现**两个方面，对本作品的优势、局限与优化方向进行分析。

### 性能优势

1. **高并行度算子具备明显加速效果**  
   在任务一中，`pulse_doppler`、`ambgfun` 等频域或批处理结构明显受益于 GPU 并行；在任务二中，“多域特征提取”阶段的频谱分析、小波分析、相关等计算也表现出显著优势。

2. **GPU 更适合处理长链路中的重计算阶段**  
   当处理流程中包含 FFT、矩阵式频谱变换、批量卷积或大规模逐点并行计算时，GPU 可以对多个重计算算子形成串联加速，从而显著降低总处理时延。

3. **CPU 参考实现有助于持续压缩误差**  
   由于所有核心算子都有 CPU 对照路径，GPU 实现可以持续围绕 RMSE、相对误差和 shape 一致性进行收紧，这使性能优化不至于以牺牲结果正确性为代价。

### 性能局限

1. **小规模算子不一定适合 GPU**  
   例如任务二中的 `KalmanFilter` 阶段，有效观测点少、状态维度小、迭代深度有限，此时 GPU 启动开销、数据组织开销会掩盖并行计算收益，因此实际耗时可能高于 CPU。

2. **部分扩展接口仍以一致性优先**  
   为了保证 GPU/CPU 数值严格一致，少数扩展路径会优先采用更稳妥的参考语义实现。这有利于保证一致性检验稳定通过，但也说明部分非主链接口的 GPU 性能仍有进一步释放空间。

3. **当前版本仍以 `float32` 和常用参数范围为主**  
   这有利于围绕主任务集中完成精度与性能优化，但也意味着在更大输入规模、更复杂参数组合或更多数据类型场景下，性能和适配性仍有继续拓展空间。

### 算法实现层面的优点

1. **任务一链路结构清晰，关键算子物理意义明确**  
   脉冲压缩、多普勒处理、CA-CFAR 与模糊函数评估构成了较为完整的雷达处理链，既便于说明，也便于评估每一步的精度和性能。

2. **任务二多域联合特征提取具有较强表达能力**  
   通过滤波、平滑、谱分析、Hilbert+FM 解调、互相关和连续小波变换的组合，任务二不仅能够定位显著特征点，还能够从多个域对目标特征进行交叉验证。

3. **CPU/GPU 双版本并行开发提升了算法可信度**  
   算法不是只在单一路径上“跑通”，而是在 CPU 与 GPU 两侧同时实现、持续对账，因此最终结果更具有工程可信度。

### 算法实现层面的不足

1. **少数阶段仍存在“结构正确但并行收益有限”的情况**  
   例如低维 Kalman 估计、部分小规模平滑或短长度滤波场景，算法本身计算量偏小，即使 GPU 实现正确，也未必能体现更优吞吐。

2. **部分附录算子的实现仍以常用参数优先**  
   现有算子库重点保证主链和常用附录接口可用，对于极少使用的参数组合和冷门调用方式，虽接口已具备，但仍有继续打磨空间。

### 7.3 后续改进方向

1. **继续提升主链重计算算子的纯 GPU 性能**  
   后续可进一步优化 `spectral`、`filtering`、`wavelets` 中少数仍偏保守的实现路径，在保持数值一致性的前提下，逐步替换为更高性能的纯 GPU 版本。

2. **对小规模算子采用更有针对性的优化策略**  
   对 `KalmanFilter`、短长度平滑等低维算子，可以从减少内存搬运、压缩工作区、融合步骤等角度入手，而不是简单追求“全部并行化”。

3. **进一步提升多维输入下的性能稳定性**  
   现有多维 `axis` 支持已经具备，后续可继续围绕 2D/ND 输入的批处理布局和访存模式进行优化，使其在更大批量输入时也能稳定体现 GPU 优势。

4. **在保持正确性的前提下继续压缩误差与时延**  
   后续优化不应只看速度，也应继续围绕 CPU 基准误差、异常输入行为和报告输出稳定性进行收紧，使最终版本兼顾性能、精度与工程可说明性。
