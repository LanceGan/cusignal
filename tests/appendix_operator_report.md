# 附录算子一致性检查报告

- 生成时间: `2026-04-26 15:16:39`
- 仓库根目录: `.`
- 报告文件: `tests/appendix_operator_report.md`
- 运行命令: `build/appendix_operator_consistency`

## 1. 执行概览

| 项目 | 结果 |
| --- | --- |
| 状态 | 失败 |
| 退出码 | 1 |
| 进程总耗时(s) | 2.106e-02 |
| 模块通过情况 | 1/10 |
| 检查项通过情况 | 10/19 |
| 失败原因 | 附录算子一致性检查存在未通过检查项。 |

## 2. 检查项摘要

| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |
| ---: | --- | --- | ---: | --- | --- | --- |
| 1 | appendix_filtering | appendix_filtering::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 2 | appendix_bsplines | appendix_bsplines::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 3 | appendix_filter_design | appendix_filter_design::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 4 | appendix_correlate | appendix_correlate::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 5 | appendix_spectral | appendix_spectral::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 6 | appendix_wavelets | appendix_wavelets::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 7 | appendix_waveforms | appendix_waveforms::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 8 | appendix_peak_finding | appendix_peak_finding::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 9 | appendix_windows | appendix_windows::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 10 | invalid_argument_guards | filtering::wiener.invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 11 | invalid_argument_guards | filtering::wiener.gpu_invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 12 | invalid_argument_guards | filtering::upfirdn.invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 13 | invalid_argument_guards | filtering::upfirdn.gpu_invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 14 | invalid_argument_guards | filtering::channelize_poly.invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 15 | invalid_argument_guards | filtering::channelize_poly.gpu_invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 16 | invalid_argument_guards | spectral::vectorstrength.invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 17 | invalid_argument_guards | spectral::vectorstrength.gpu_invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 18 | invalid_argument_guards | wavelets::cwtlet.invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 19 | invalid_argument_guards | wavelets::cwtlet.gpu_invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |

## 3. 模块耗时统计

| 模块 | 耗时(ms) | 结果 |
| --- | ---: | --- |
| appendix_filtering | 2.85664800e+00 | 未通过 |
| appendix_bsplines | 5.30000000e-03 | 未通过 |
| appendix_filter_design | 1.27270000e-02 | 未通过 |
| appendix_correlate | 4.82200000e-03 | 未通过 |
| appendix_spectral | 7.09990000e-02 | 未通过 |
| appendix_wavelets | 3.65700000e-03 | 未通过 |
| appendix_waveforms | 3.24800000e-03 | 未通过 |
| appendix_peak_finding | 3.54700000e-03 | 未通过 |
| appendix_windows | 4.21500000e-03 | 未通过 |
| appendix_invalid_argument_guards | 5.39300000e-02 | 通过 |
| total | 3.01909300e+00 | - |

## 4. 结论

- 附录算子一致性检查未完全通过，主要原因: `附录算子一致性检查存在未通过检查项。`。
- 建议优先查看“检查项摘要”中的未通过检查项和备注列。

## 5. 原始程序输出

```text
================ 附录算子一致性检查 ================

一、附录算子检查摘要
说明：本程序用于验证附录已实现但未进入主链路的算子，重点检查 CPU/GPU 一致性与异常输入保护。
| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |
|---:|---|---|---:|---|---|---|
| 1 | appendix_filtering | appendix_filtering::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 2 | appendix_bsplines | appendix_bsplines::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 3 | appendix_filter_design | appendix_filter_design::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 4 | appendix_correlate | appendix_correlate::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 5 | appendix_spectral | appendix_spectral::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 6 | appendix_wavelets | appendix_wavelets::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 7 | appendix_waveforms | appendix_waveforms::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 8 | appendix_peak_finding | appendix_peak_finding::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 9 | appendix_windows | appendix_windows::module_execution | - | - | 未通过 | CUDA Malloc Failed! Insufficient VRAM. |
| 10 | invalid_argument_guards | filtering::wiener.invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 11 | invalid_argument_guards | filtering::wiener.gpu_invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 12 | invalid_argument_guards | filtering::upfirdn.invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 13 | invalid_argument_guards | filtering::upfirdn.gpu_invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 14 | invalid_argument_guards | filtering::channelize_poly.invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 15 | invalid_argument_guards | filtering::channelize_poly.gpu_invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 16 | invalid_argument_guards | spectral::vectorstrength.invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 17 | invalid_argument_guards | spectral::vectorstrength.gpu_invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 18 | invalid_argument_guards | wavelets::cwtlet.invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 19 | invalid_argument_guards | wavelets::cwtlet.gpu_invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |

二、附录算子模块耗时统计
| 模块 | 耗时(ms) | 结果 |
|---|---:|---|
| appendix_filtering | 2.85664800e+00 | 未通过 |
| appendix_bsplines | 5.30000000e-03 | 未通过 |
| appendix_filter_design | 1.27270000e-02 | 未通过 |
| appendix_correlate | 4.82200000e-03 | 未通过 |
| appendix_spectral | 7.09990000e-02 | 未通过 |
| appendix_wavelets | 3.65700000e-03 | 未通过 |
| appendix_waveforms | 3.24800000e-03 | 未通过 |
| appendix_peak_finding | 3.54700000e-03 | 未通过 |
| appendix_windows | 4.21500000e-03 | 未通过 |
| appendix_invalid_argument_guards | 5.39300000e-02 | 通过 |
| total | 3.01909300e+00 | - |
======================================================
检查项通过情况: 10/19
[stderr]
[失败] 附录算子一致性检查存在未通过检查项。
```
