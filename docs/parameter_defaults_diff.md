# 算子参数与默认值差异对照（中文）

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
| correlate | in1 / in2 | ndarray | `const DeviceArray<float>&` | 类型一致，C++ 实现为 GPU kernel。|
| correlate | mode | `'full'` | `const std::string& mode = "full"` | 语义一致（full/same/valid）。|
| correlate | method | `'auto'` | `const std::string& method = "auto"`（实现中忽略） | Python 支持 `auto/fft/direct`；C++ 固定 direct kernel，method 不生效。|
| correlate | axis | `-1` | 无通用 axis（以 1D 为主） | Python 支持任意轴，C++ 支持有限。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| correlate2d | boundary | `'fill'` | `const std::string& boundary = "fill"` | C++ 仅实现 `fill` 边界，其他 boundary 未实现。|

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
| lfilter / firfilter | axis | `-1` | `int axis = -1`（实现主要支持 -1/0） | C++ 多数实现仅支持 1D 或最后一轴，其他轴可能抛错。|
| lfilter / firfilter | zi | `None` 可选 | overload 接受 `const DeviceArray<float>& zi` | 带 zi 的版本返回 `(out, zf)`；C++ 对状态提取实现与 Python 稍有差异。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| hilbert | N | `None` | `int N = -1`（-1 表示 None） | 表示法不同，但语义一致。|

| 算子 | 参数 | Python 默认 | C++ 默认 / 签名 | 差异说明 |
|---|---|---:|---|---|
| detrend | type | `'linear'` | `const std::string& type = "linear"` | 支持 `linear` 与 `constant`；`bp != 0` 在 C++ 中未实现。|
| detrend | bp | `0` | `int bp = 0`（若非 0 则抛错） | 分段去趋势（bp != 0）尚未实现。|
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
| stft | noverlap | `None`（默认 `nperseg//2`） | `int noverlap = 0`（C++ 默认 0，部分实现需显式设置为 nperseg/2） | 默认行为不同，需注意。|
| stft | nfft | `None`（推断） | `int nfft = 256`（实现可能默认值） | Python 可为 None 自动推断，C++ 多使用明确默认或 sentinel。|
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

## 源码引用（文件）
- `pulse_compression`: include/cusignal/radartools.h, src/radartools/pulse_compression.cu
- `pulse_doppler`: include/cusignal/radartools.h, src/radartools/pulse_doppler.cu
- `ambgfun`: include/cusignal/radartools.h, src/radartools/ambgfun.cu
- `ca_cfar`: include/cusignal/radartools.h, src/radartools/ca_cfar.cu
- `firwin/firwin2`: include/cusignal/filter_design.h, src/filter_design/fir_filter_design.cu
- `lfilter/hilbert/detrend/wiener/resample`: include/cusignal/filtering.h, src/filtering/filtering.cu
- `correlate/correlate2d`: include/cusignal/correlate.h, src/correlate/correlate.cu
- `stft/spectral`: include/cusignal/spectral.h, src/spectral/spectral.cu
- `wavelets`: include/cusignal/wavelets.h, src/wavelets/wavelets.cu
- `waveforms`: include/cusignal/waveforms.h, src/waveforms/waveforms.cu
- `bsplines`: include/cusignal/bsplines.h, src/bsplines/bsplines.cu
- `peak_finding`: include/cusignal/peak_finding.h, src/peak_finding/peak_finding.cu

如需我可以把此表导出为 CSV/Excel，或在每项增加精确源码行号（例如 `[include/cusignal/radartools.h](include/cusignal/radartools.h#L1-L80)`）。

---

## Per-function Source References
- `pulse_compression`: include/cusignal/radartools.h, src/radartools/pulse_compression.cu
- `pulse_doppler`: include/cusignal/radartools.h, src/radartools/pulse_doppler.cu
- `ambgfun`: include/cusignal/radartools.h, src/radartools/ambgfun.cu
- `ca_cfar`: include/cusignal/radartools.h, src/radartools/ca_cfar.cu
- `firwin/firwin2`: include/cusignal/filter_design.h, src/filter_design/fir_filter_design.cu
- `lfilter/hilbert/detrend/wiener/resample`: include/cusignal/filtering.h, src/filtering/filtering.cu
- `correlate/correlate2d`: include/cusignal/correlate.h, src/correlate/correlate.cu
- `stft/spectral`: include/cusignal/spectral.h, src/spectral/spectral.cu
- `wavelets`: include/cusignal/wavelets.h, src/wavelets/wavelets.cu
- `waveforms`: include/cusignal/waveforms.h, src/waveforms/waveforms.cu
- `bsplines`: include/cusignal/bsplines.h, src/bsplines/bsplines.cu
- `peak_finding`: include/cusignal/peak_finding.h, src/peak_finding/peak_finding.cu

## General Notes
- Sentinel values: C++ uses `-1` or `0` to represent Python's `None` semantics in many places (e.g., `N=-1`, `nfft=0`).  
- Precision: C++ implementations preferentially use single-precision (`float`, `cuFloatComplex`) for performance; Python may operate in float64 in some code paths.  
- Axis handling: C++ ports prioritize explicit shapes and 1D/2D contracts; Python APIs that accept arbitrary `axis` or multi-dimensional broadcasting are often simplified in C++.

如需，我可以将每个表项进一步增加到逐参数逐行并包含确切源码行号引用（例如 `[include/cusignal/radartools.h](include/cusignal/radartools.h#L1-L80)`）。
