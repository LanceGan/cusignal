1.目前./include/cusignal/gpu/中的头文件只是简单的中转引用./include/cusignal/目录下的GPU算子头文件，这并不是我希望的。我希望的是将./include/cusignal/目录下的GPU算子头文件搬移到./include/cusignal/gpu/中，使./include/cusignal/这个目录下只存在core、cpu、gpu三个部分.
2.另外，请删除掉./include/cusignal/radartools_cpu.h，我们已经在./include/cusignal/cpu/radartools_cpu.h中实现了。
3.在./src/cpu/目录下存在common这个文件夹，里面有common.h这个头文件。是否能够删除common这个文件夹，我希望./src/cpu/ 能和 ./src/gpu/ 完全对齐。

---

# 项目完成度评估表

## 总体完成度

当前项目可以按两个口径进行评估：

- 比赛主任务口径：关注是否满足 `TASK.md` 中任务一、任务二的核心链路，是否能够演示、对比、输出报告。
- 严格 cuSignal 对齐口径：关注接口、参数、维度、异常处理、GPU 实现形态是否接近完整库级实现。

| 模块/任务 | 比赛主任务完成度 | 严格 cuSignal 对齐度 | 当前状态 | 风险等级 | 评估 |
| --- | ---: | ---: | --- | --- | --- |
| 任务一整体 | 95% | 85% | 基本完成 | 低 | 雷达主链、GPU/CPU 对比、一致性测试、报告均已具备 |
| 任务二整体 | 88%-90% | 70%-75% | 核心完成，待最终回归 | 中 | 主链路已跑通，但部分算子仍偏 1D/任务化 |
| 工程结构 | 92% | 85% | 较成熟 | 低 | `include/cusignal/gpu`、`include/cusignal/cpu`、`src/gpu`、`src/cpu` 已统一 |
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
| `filtering` | 80% | 55%-60% | 高 | 任务二够用，但附录中大量 filtering 算子未覆盖，且多处仅 1D 或 host 回退 |
| `demod` | 85% | 70% | 中 | `fm_demod` 可用，但当前主要是 1D 接口 |
| `correlate` | 90% | 82% | 中低 | `method=auto/direct/fft`、GPU cuFFT、`correlate2d boundary` 已补齐，当前较稳 |
| `spectral` | 82%-85% | 60%-65% | 高 | `spectrogram/stft/csd/istft` 可用，但多处 1D、轴语义受限、GPU 实现仍有 host-side 逻辑 |
| `wavelets` | 85% | 70% | 中 | `cwt/morlet/qmoflet` 可用，但 `cwtlet` 是明确未实现占位 |
| `peak_finding` | 88% | 70% | 中 | `argrelextrema/argrelmin/argrelmax` 可用，但目前主要是 1D |
| `estimation` | 80% | 60%-65% | 高 | `KalmanFilter` 能支撑任务二，但偏单目标场景，GPU 版存在 host 搬运和串行开销 |
| 任务二 GPU 主程序 | 90% | 80% | 中 | 用户 GPU 环境可运行，主链路完整 |
| 任务二 CPU 主程序 | 90% | 80% | 中低 | CPU 对照链路完整 |
| 任务二对比脚本/报告 | 85% | 75% | 中 | 已可用，但应基于最新代码刷新最终报告 |

任务二总体结论：按比赛核心链路已经基本完成；按完整 cuSignal 库级对齐，还有明显薄弱点。

## 薄弱算子优先级表

| 优先级 | 算子/模块 | 为什么薄弱 | 是否影响比赛主链 | 建议 |
| --- | --- | --- | --- | --- |
| P0 | `filtering` | 附录函数缺口最多，当前只覆盖部分函数，且多处 1D/host 回退 | 中等影响 | 文档中保守表述；若继续开发，优先补 `resample_poly / upfirdn / decimate / hilbert2` |
| P0 | `spectral` | `axis/time_axis/freq_axis/boundary` 不够完整，GPU 版部分 STFT/ISTFT 逻辑仍偏 host 侧 | 中等影响 | 提交前重点刷新一致性测试；文档中说明当前覆盖任务主链所需语义 |
| P1 | `estimation::KalmanFilter` | 当前任务可用，但不是高性能 GPU 场景；单目标标量场景 GPU 慢于 CPU | 低到中 | 不建议继续强行优化，技术报告中解释清楚即可 |
| P1 | `wavelets::cwtlet` | 当前明确未实现，且原 cuSignal 中也不是标准核心函数 | 低 | 文档避免把 `cwtlet` 写成已完成核心算子 |
| P1 | `peak_finding` | 主要支持 1D，完整 `axis` 语义不足 | 低 | 任务二够用，后续可作为附加完善 |
| P1 | `demod` | `fm_demod` 只覆盖 1D 主场景 | 低 | 任务二够用，文档保守表述 |
| P2 | `filter_design::firwin` | GPU 侧有最多 32 个 band edges 的限制 | 低 | 不影响任务二，但不要写“无限制完整对齐” |
| P2 | 任务一纯 C++ 信号模拟 | 当前读取 `.npy`，不是完全独立闭环 | 低 | 按已确认比赛口径不是阻塞，可作为增强项描述 |

## 技术文档建议表述

建议不要写“完整复刻 cuSignal 全部接口”。更稳妥的表述是：

> 本项目围绕比赛任务一、任务二所需处理链路，完成了 cuSignal 典型算子的 CUDA C++ 迁移实现，并提供 CPU 对照版本。当前实现重点覆盖任务主链所需接口与参数语义；对于原 cuSignal 中更宽泛的多维 axis、附加边界模式和未进入任务主链的扩展算子，作为后续扩展方向保留。
