# 算子参数与默认值差异对照

下表逐算子列出 Python `cusignal` 接口的参数与默认值，以及本仓库 C++/CUDA 实现的对应参数及差异说明。

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| pulse_compression | data | CuPy ndarray，任意维（通常二维回波矩阵） | `const DeviceArray<cuFloatComplex>& x`（要求 2D） | Python 灵活支持任意 axis；C++ 要求 2D 输入并在内部推断行/列。|
| pulse_compression | waveform | CuPy 1D array | `const DeviceArray<cuFloatComplex>& template_` | 类型一致；C++ 要求与实现模板长度匹配。|
| pulse_compression | mode | `'full'` | 无显式 mode 参数（实现为频域相乘） | Python 支持多种卷积模式；C++ 固定高效频域路径。|
| pulse_compression | axis | `-1`（最后一轴） | 无显式 axis，内部按行/列处理 | Axis 语义在 C++ 中简化为固定维度。|
| pulse_compression | window | `None` | `const DeviceArray<float>* window = nullptr` | Python 支持字符串/数组窗；C++ 接受窗数组指针或 nullptr。|
| pulse_compression | dtype | 跟随输入或 None | `cuFloatComplex`（单精度复数） | C++ 优先单精度以提高性能。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| pulse_doppler | data | CuPy ndarray | `const DeviceArray<cuFloatComplex>& x` | C++ 要求复数单精度输入。|
| pulse_doppler | nfft | `None`（自动推断） | `int nfft=0`（0 表示自动） | C++ 使用 sentinel（0）代替 Python 的 None；实现上要求 nfft >= 信号长度。|
| pulse_doppler | window | `None` | `const std::string& window = "hamming"`（默认） | Python 可传数组或字符串；C++ 默认提供窗名称，且功能较有限。|
| pulse_doppler | detrend | `False` | 无 detrend 参数（需外部预处理） | 一些 Python 选项需在调用 C++ 前处理。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| ambgfun | echo_matrix | CuPy 1D/2D | `const DeviceArray<cuFloatComplex>& x`（1D 波形为主） | Python 支持多种输入布局；C++ 实现针对 1D 波形并生成 Ambiguity 矩阵。|
| ambgfun | cut | `'none'` | `const std::string& cut = "2d"`（C++ 实现只支持 `2d`） | Python 支持多种 cut 模式；C++ 仅实现 `2d`，其它会抛错。|
| ambgfun | y | 可选第二信号 | `const DeviceArray<cuFloatComplex>* y = nullptr` | C++ 使用指针回退（y==nullptr 则使用 x）。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| ca_cfar | data | CuPy ndarray | `const DeviceArray<float>& x` | C++ 要求实数单精度数组。|
| ca_cfar | num_train | 必需 | `int num_train_cells` | 参数名称和语义对齐。|
| ca_cfar | num_guard | 必需 | `int num_guard_cells` | 参数名称差异需注意顺序（guard, train）。|
| ca_cfar | pfa | `1e-6` | `float pfa`（默认 1e-6） | 默认值一致，但 C++ 用 `cfar_alpha` 计算乘子实现细节不同。|
| ca_cfar | axis | `-1` | 无 axis 参数（1D 实现） | Python 支持沿轴操作；C++ 为 1D 实现，axis 受限。|
| ca_cfar | mode | `'wrap'` | 无边界 mode 参数 | 边界模式在 C++ 中被简化或未实现。|
| ca_cfar | 返回 | `(thresholds, detections_bool)` | `(DeviceArray<float>, DeviceArray<uint8_t>)` | C++ 返回 `uint8_t` 掩码（0/1）而非 Python 布尔数组。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| correlate | in1 / in2 | ndarray，可为相同 rank 的 N 维数组 | `const DeviceArray<float>&` / `const HostArray<float>&` | 已支持相同 rank 的 N 维输入；1D 路径保留 FFT/cuFFT 快路径，N 维路径优先使用直接相关语义。|
| correlate | mode | `'full'` | `const std::string& mode = "full"` | 语义一致（full/same/valid）。|
| correlate | method | `'auto'` | `const std::string& method = "auto"` | Python 支持 `auto/fft/direct`；当前 C++/CUDA 已补齐 `auto/direct/fft` 入参，N 维 `fft` 路径当前以直接相关语义保证数值正确。|
| correlate | axis | 无显式 axis，按全数组 N 维相关 | 无显式 axis | 当前实现按 `scipy.signal.correlate` 风格对整个 N 维数组做相关，不提供单独轴向相关参数。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| correlate2d | boundary | `'fill'` | `const std::string& boundary = "fill"` | 当前 C++/CUDA 已支持 `fill/symm/wrap`。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| firwin | numtaps | 必需 | `int numtaps` | 相同。|
| firwin | cutoff | 必需 | `const std::vector<float>& cutoff` 或 `float cutoff` | C++ 支持标量与向量重载，使用 -1.0f 作为 nyq/fs sentinel。|
| firwin | window | `'hann'` | `const std::string& window = "hamming"`（实现中映射） | 字符串映射到 C++ 的窗函数集合，部分窗名可能映射不同。|
| firwin | pass_zero | `True` | `bool pass_zero = true` | 对齐；实现细节相同。|
| firwin | scale | `True` | `bool scale = true` | C++ 实现通过主机拷贝计算规模后在设备上缩放。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| firwin2 | antisymmetric | `False` | `bool antisymmetric = false`（若 true 在 C++ 中可能未支持） | C++ 对 antisymmetric 的支持受限或抛错。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| lfilter / firfilter | b, a | 必需 | `const DeviceArray<float>& b, a` | 参数名和语义对齐。|
| lfilter / firfilter | axis | `-1` | `int axis = -1` | 任务二相关 `filtering` 轴向算子已支持 ND 输入沿指定轴逐条处理，图形处理器多维路径优先采用中央处理器语义回退以保证一致性。|
| lfilter / firfilter | zi | `None` 可选 | overload 接受 `const DeviceArray<float>& zi` | 带 zi 的版本返回 `(out, zf)`；C++ 用重载表达 Python 的可选返回。|
| sosfilt | sos / x / axis | `sos, x, axis=-1` | `sosfilt(sos, x, axis=-1)` | `sos` 要求 `[n_sections, 6]`，`a0==0` 会显式抛出异常；支持 ND 输入沿指定轴处理。|
| sosfilt | zi / zf | `zi=None`；若提供通常为 `[n_sections] + x_shape(axis->2)` | overload 接受 `zi` 并返回 `(out, zf)` | 支持 `[n_sections,2]` 广播、紧凑批状态以及 SciPy/cuSignal 风格 `[n_sections]+x_shape(axis->2)`；`zf` 按对应布局返回。|
| channelize_poly | x / h / n_chans | 1D 输入、原型滤波器和通道数 | `channelize_poly(x, h, n_chans)` | 当前 C++/CUDA 收紧为 1D 信号和 1D 原型滤波器；要求 `len(h)` 可被 `n_chans` 整除，且每通道 taps 不超过 32。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| hilbert | N | `None` | `int N = -1`（-1 表示 None） | 表示法不同，但语义一致。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| detrend | type | `'linear'` | `const std::string& type = "linear"` | 支持 `linear` 与 `constant`，并支持常用单断点 `bp` 分段语义。|
| detrend | bp | `0` | `int bp = 0` | 当前 C++/CUDA 已实现常用单断点分段去趋势语义。|
| detrend | overwrite | `False` | `bool overwrite_data = false` | C++ 支持覆盖行为并实现 device-to-device 拷贝。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| wiener | mysize | `None`（Python 默认 3） | `int mysize = 3` | C++ 明确默认为 3；Python 可为 None 时内部推断。|
| wiener | noise | `None` | `float noise = -1.0f`（-1 表示自动估计） | sentinel 表示法不同但语义一致。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| resample | num | 必需 | `int num` | 相同。|
| resample | t | `None`（可选） | overload: 若提供 `t` 返回 `pair(y,new_t)` | C++ 通过重载实现有/无时间序列的不同返回。|
| resample | window | `None` | `const std::string& window = ""`（空串代表 None） | C++ 用空字符串表示 None。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| cwt / wavelets | wavelet | callable 或字符串 | `std::function` wavelet factory 或内置 `morlet/qmoflet` | Python 可以传任意 callable；C++ 需提供 std::function 工厂或使用内置波形，灵活性较低。|
| cwt / wavelets | widths / scales | 必需 | `const DeviceArray<float>& widths` | 类型与语义一致。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| stft | nperseg | `256` | `int nperseg = 256` | 相同。|
| stft | noverlap | `None`（默认 `nperseg//2`） | `int noverlap = -1` | 当前 C++/CUDA 使用 `-1` 表示 Python `None`，默认行为已与 Python 常用语义接近。|
| stft | nfft | `None`（推断） | `int nfft = -1` | 当前 C++/CUDA 使用 `-1` 表示 Python `None`，会自动回退到 `nperseg`。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| istft | `time_axis / freq_axis` | `-1 / -2` | `int time_axis = -1, int freq_axis = -2` | 当前 `C++/CUDA` 已支持二维输入、批处理优先三维输入，以及更一般的“保留批维、指定时频轴”的多维批处理重构；图形处理器多维路径以中央处理器语义回退为主。|
| stft | window | `'hann'` | C++ 使用窗函数生成器（字符串映射） | 窗口创建方法不同，但可达到同等效果。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| find_peaks | height / distance / prominence / width | `None` | C++ 主要支持 `order` / 基础阈值 | Python 返回丰富属性字典；C++ 返回索引/掩码，部分高级属性缺失。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| waveforms (chirp) | method | `'linear'` | `const std::string& method = "linear"` | 参数和默认值对齐。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| bsplines / spectral helpers | 各自参数 | 参见 Python 文档 | C++ 提供对应实现但若干高层便利返回需在调用端组装 | 大多数低层参数对齐，高层返回结构不同。|

---

## 源码引用
- `pulse_compression`: include/cusignal/radartools.h, src/radartools/pulse_compression.cu
- `pulse_doppler`: include/cusignal/radartools.h, src/radartools/pulse_doppler.cu
- `ambgfun`: include/cusignal/radartools.h, src/radartools/ambgfun.cu
- `ca_cfar`: include/cusignal/radartools.h, src/radartools/ca_cfar.cu
- `firwin/firwin2`: include/cusignal/gpu/filter_design.h, include/cusignal/cpu/filter_design_cpu.h, src/gpu/filter_design/fir_filter_design.cu, src/cpu/filter_design/fir_filter_design.cpp
- `filtering`: include/cusignal/gpu/filtering.h, include/cusignal/cpu/filtering_cpu.h, src/gpu/filtering/filtering.cu, src/cpu/filtering/filtering.cpp
- `correlate/correlate2d`: include/cusignal/gpu/correlate.h, include/cusignal/cpu/correlate_cpu.h, src/gpu/correlate/correlate.cu, src/cpu/correlate/correlate.cpp
- `stft/spectral`: include/cusignal/gpu/spectral.h, include/cusignal/cpu/spectral_cpu.h, src/gpu/spectral/spectral.cu, src/cpu/spectral/spectral.cpp
- `wavelets`: include/cusignal/gpu/wavelets.h, include/cusignal/cpu/wavelets_cpu.h, src/gpu/wavelets/wavelets.cu, src/cpu/wavelets/wavelets.cpp
- `waveforms`: include/cusignal/gpu/waveforms.h, include/cusignal/cpu/waveforms_cpu.h, src/gpu/waveforms/waveforms.cu, src/cpu/waveforms/waveforms.cpp
- `bsplines`: include/cusignal/gpu/bsplines.h, include/cusignal/cpu/bsplines_cpu.h, src/gpu/bsplines/bsplines.cu, src/cpu/bsplines/bsplines.cpp
- `peak_finding`: include/cusignal/gpu/peak_finding.h, include/cusignal/cpu/peak_finding_cpu.h, src/gpu/peak_finding/peak_finding.cu, src/cpu/peak_finding/peak_finding.cpp

如需后续整理，也可以将本表导出为表格文件，或在每项增加精确源码行号。

---

## 分算子源码索引
- `pulse_compression`: include/cusignal/radartools.h, src/radartools/pulse_compression.cu
- `pulse_doppler`: include/cusignal/radartools.h, src/radartools/pulse_doppler.cu
- `ambgfun`: include/cusignal/radartools.h, src/radartools/ambgfun.cu
- `ca_cfar`: include/cusignal/radartools.h, src/radartools/ca_cfar.cu
- `firwin/firwin2`: include/cusignal/gpu/filter_design.h, include/cusignal/cpu/filter_design_cpu.h, src/gpu/filter_design/fir_filter_design.cu, src/cpu/filter_design/fir_filter_design.cpp
- `filtering`: include/cusignal/gpu/filtering.h, include/cusignal/cpu/filtering_cpu.h, src/gpu/filtering/filtering.cu, src/cpu/filtering/filtering.cpp
- `correlate/correlate2d`: include/cusignal/gpu/correlate.h, include/cusignal/cpu/correlate_cpu.h, src/gpu/correlate/correlate.cu, src/cpu/correlate/correlate.cpp
- `stft/spectral`: include/cusignal/gpu/spectral.h, include/cusignal/cpu/spectral_cpu.h, src/gpu/spectral/spectral.cu, src/cpu/spectral/spectral.cpp
- `wavelets`: include/cusignal/gpu/wavelets.h, include/cusignal/cpu/wavelets_cpu.h, src/gpu/wavelets/wavelets.cu, src/cpu/wavelets/wavelets.cpp
- `waveforms`: include/cusignal/gpu/waveforms.h, include/cusignal/cpu/waveforms_cpu.h, src/gpu/waveforms/waveforms.cu, src/cpu/waveforms/waveforms.cpp
- `bsplines`: include/cusignal/gpu/bsplines.h, include/cusignal/cpu/bsplines_cpu.h, src/gpu/bsplines/bsplines.cu, src/cpu/bsplines/bsplines.cpp
- `peak_finding`: include/cusignal/gpu/peak_finding.h, include/cusignal/cpu/peak_finding_cpu.h, src/gpu/peak_finding/peak_finding.cu, src/cpu/peak_finding/peak_finding.cpp

## 通用说明
- 哨兵值表示：`C++` 在多处使用 `-1` 或 `0` 表示 Python 中 `None` 的语义，例如 `N=-1`、`nfft=0`。  
- 精度策略：`C++` 实现优先采用单精度（`float`、`cuFloatComplex`）以兼顾性能；Python 某些路径可能使用双精度。  
- 轴语义处理：`C++` 迁移版本更强调显式形状；部分算子已补齐 ND 语义，例如 `correlate` 支持相同 `rank` 的 N 维数组相关，`filtering/spectral/peak_finding` 的任务相关路径也已逐步补齐 `axis` 批处理语义。

如需后续整理，也可以把每个表项继续细化为逐参数、逐行号的精确引用说明。
