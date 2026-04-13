

# 项目完成度评估表

## 总体完成度

当前项目可以按两个口径进行评估：

- 比赛主任务口径：关注是否满足 `TASK.md` 中任务一、任务二的核心链路，是否能够演示、对比、输出报告。
- 严格 cuSignal 对齐口径：关注接口、参数、维度、异常处理、GPU 实现形态是否接近完整库级实现。

| 模块/任务 | 比赛主任务完成度 | 严格 cuSignal 对齐度 | 当前状态 | 风险等级 | 评估 |
| --- | ---: | ---: | --- | --- | --- |
| 任务一整体 | 95% | 85% | 基本完成 | 低 | 雷达主链、GPU/CPU 对比、一致性测试、报告均已具备 |
| 任务二整体 | 92%-94% | 82%-85% | 核心完成，待最终回归 | 中低 | 主链路已跑通，任务二一致性测试已完整通过，关键 `axis/2D` 语义已补齐 |
| 工程结构 | 94% | 88% | 较成熟 | 低 | `include/cusignal/gpu`、`include/cusignal/cpu`、`src/gpu`、`src/cpu` 已统一，且已移除 `thrust` 公开依赖 |
| 测试与报告 | 85% | 75% | 可用，需最终固化 | 中 | 对比脚本、一致性测试已有，但需用最新代码刷新最终记录 |
| 文档准备 | 85% | 80% | 底稿已成型 | 中低 | `RECORD.md`、`README.md` 已整理，后续需补最终截图和表格 |

## 任务一评估表

| 算子/环节 | 完成度 | 风险等级 | 当前判断 |
| --- | ---: | --- | --- |
| `pulse_compression` | 95% | 低 | GPU/CPU 算子已实现，支持默认参数、`nfft`、窗口参数，对比结果良好 |
| `pulse_doppler` | 95% | 低 | GPU/CPU 对齐良好，一致性测试通过 |
| `cfar_alpha / ca_cfar` | 95% | 低 | 已支持 1D/2D，任务一主链使用稳定 |
| `ambgfun` | 90% | 中低 | 已支持 `2d / delay / doppler`，足够支撑任务一 |
| 任务一 GPU 主程序 | 95% | 低 | 可运行、可输出 RMSE、检测目标和耗时 |
| 任务一 CPU 主程序 | 95% | 低 | 已使用 CPU 算子库实现，不是简单脚本参考 |
| 任务一对比报告 | 90% | 中低 | 已有报告，提交前建议基于最终代码再跑一次 |
| C++ 独立信号模拟闭环 | 70% | 中 | 当前依赖 `.npy` 输入；但按已确认口径，这不是任务一硬性阻塞项 |

任务一总体结论：可以视为当前项目最成熟部分，比赛主任务基本完成。

## 任务二评估表

| 模块 | 比赛主任务完成度 | 严格 cuSignal 对齐度 | 风险等级 | 当前判断 |
| --- | ---: | ---: | --- | --- |
| `waveforms` | 95% | 85% | 低 | `chirp / gausspulse / square / sawtooth / unit_pulse` 已覆盖，任务二足够用 |
| `windows` | 95% | 85% | 低 | 主要窗口已实现，支撑滤波和谱分析没有问题 |
| `bsplines` | 95% | 90% | 低 | `cubic / quadratic / gauss_spline` 已覆盖，任务二平滑环节稳定 |
| `filter_design` | 90% | 80% | 中低 | `firwin / firwin2` 已多轮收紧，但 GPU `firwin` 有 band edges 数量限制 |
| `filtering` | 92% | 82% | 中低 | `firfilter / firfilter2 / hilbert / hilbert2 / detrend / resample / upfirdn / resample_poly / decimate / lfilter_zi` 已覆盖，常用 2D/axis 语义已补齐 |
| `demod` | 90% | 78% | 中低 | `fm_demod` 已支持 1D/2D 与 axis 差分语义 |
| `correlate` | 90% | 82% | 中低 | `method=auto/direct/fft`、GPU cuFFT、`correlate2d boundary` 已补齐，当前较稳 |
| `spectral` | 90% | 80% | 中 | `spectrogram/stft/csd/istft` 已支持 2D 批处理与 batch-first 输出；`phase/csd` 一致性已修复，但部分 GPU 路径当前以 CPU 对齐语义作为 fallback |
| `wavelets` | 85% | 70% | 中 | `cwt/morlet/qmoflet` 可用，但 `cwtlet` 是明确未实现占位 |
| `peak_finding` | 90% | 78% | 中低 | `argrelextrema/argrelmin/argrelmax` 已支持 2D/axis，并以 `[num_extrema, 2]` 返回二维坐标 |
| `estimation` | 80% | 60%-65% | 高 | `KalmanFilter` 能支撑任务二，但偏单目标场景，GPU 版存在 host 搬运和串行开销 |
| 任务二 GPU 主程序 | 90% | 80% | 中 | 用户 GPU 环境可运行，主链路完整 |
| 任务二 CPU 主程序 | 90% | 80% | 中低 | CPU 对照链路完整 |
| 任务二对比脚本/报告 | 85% | 75% | 中 | 已可用，但应基于最新代码刷新最终报告 |

任务二总体结论：按比赛核心链路已经基本完成，且最近一轮用户环境中的 `task2_operator_consistency` 已完整通过；按完整 cuSignal 库级对齐，关键 2D/axis 短板已经收紧一轮，但完整附录函数覆盖和 GPU 原生化仍有扩展空间。

## 薄弱算子优先级表

| 优先级 | 算子/模块 | 为什么薄弱 | 是否影响比赛主链 | 建议 |
| --- | --- | --- | --- | --- |
| P0 | `filtering` | 本轮已补 `lfilter_zi / firfilter2 / upfirdn / resample_poly / decimate / hilbert2`；剩余主要是未进入任务二主链的 `sosfilt / channelize_poly` | 低到中 | 不建议伪实现不确定接口；若继续扩展，应先核对原 cuSignal 签名后再补 |
| P0 | `spectral` | 2D/axis 已补齐一轮，`phase/csd` 一致性修复后部分路径采用 CPU 对齐 fallback | 中等影响 | 如果后续追求库级性能，再回头做 `phase/csd/STFT/ISTFT` 的 GPU 原生化优化 |
| P0 | GPU 公共接口约束 | 比赛方严格禁止 `thrust`，需要持续保持“零 `thrust` 依赖” | 中等影响 | 当前已用 `cusignal::core::Complex64` 替换公开复数接口，后续开发必须继续遵守 |
| P1 | `estimation::KalmanFilter` | 当前任务可用，但不是高性能 GPU 场景；单目标标量场景 GPU 慢于 CPU | 低到中 | 不建议继续强行优化，技术报告中解释清楚即可 |
| P1 | `wavelets::cwtlet` | 当前明确未实现，且原 cuSignal 中也不是标准核心函数 | 低 | 文档避免把 `cwtlet` 写成已完成核心算子 |
| P1 | `peak_finding` | 已支持二维坐标输出，但仍不是完整 ND 语义 | 低 | 任务二够用，后续可作为附加完善 |
| P1 | `demod` | 已支持 2D/axis，但仍不是完整 ND 语义 | 低 | 任务二够用，文档保守表述 |
| P2 | `filter_design::firwin` | GPU 侧有最多 32 个 band edges 的限制 | 低 | 不影响任务二，但不要写“无限制完整对齐” |
| P2 | 任务一纯 C++ 信号模拟 | 当前读取 `.npy`，不是完全独立闭环 | 低 | 按已确认比赛口径不是阻塞，可作为增强项描述 |

## 技术文档建议表述

建议不要写“完整复刻 cuSignal 全部接口”。更稳妥的表述是：

> 本项目围绕比赛任务一、任务二所需处理链路，完成了 cuSignal 典型算子的 CUDA C++ 迁移实现，并提供 CPU 对照版本。当前实现重点覆盖任务主链所需接口与参数语义；对于原 cuSignal 中更宽泛的多维 axis、附加边界模式和未进入任务主链的扩展算子，作为后续扩展方向保留。
