# 附录算子一致性检查报告

- 生成时间: `2026-04-24 11:54:31`
- 仓库根目录: `.`
- 报告文件: `tests/appendix_operator_report.md`
- 运行命令: `build/appendix_operator_consistency`

## 1. 执行概览

| 项目 | 结果 |
| --- | --- |
| 状态 | 通过 |
| 退出码 | 0 |
| 进程总耗时(s) | 3.765e-01 |
| 模块通过情况 | 5/5 |
| 检查项通过情况 | 50/50 |
| 失败原因 | - |

## 2. 检查项摘要

| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |
| ---: | --- | --- | ---: | --- | --- | --- |
| 1 | filtering | filtering::lfilter_zi | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 2 | filtering | filtering::firfilter2 | RMSE=3.48258921e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 3 | filtering | filtering::firfilter(zi).out | RMSE=2.78930722e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 4 | filtering | filtering::firfilter(zi).zf | RMSE=0.00000000e+00 | ≤ 1.00000000e-04 | 通过 | - |
| 5 | filtering | filtering::freq_shift(real) | RMSE=4.84285226e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 6 | filtering | filtering::freq_shift(complex) | RMSE=8.40224929e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 7 | filtering | filtering::wiener | RMSE=6.40991648e-08 | ≤ 2.00000000e-03 | 通过 | - |
| 8 | filtering | filtering::detrend(bp) | RMSE=1.25554235e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 9 | filtering | filtering::hilbert2 | RMSE=1.51179529e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 10 | filtering | filtering::upfirdn(reflect) | RMSE=2.72920880e-09 | ≤ 1.00000000e-05 | 通过 | - |
| 11 | filtering | filtering::resample_poly(line) | RMSE=3.93476899e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 12 | filtering | filtering::decimate | RMSE=5.02318041e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 13 | filtering | filtering::sosfilt | RMSE=4.72783820e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 14 | filtering | filtering::sosfilt(zi).out | RMSE=5.01408238e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 15 | filtering | filtering::sosfilt(zi).zf | RMSE=7.45058060e-09 | ≤ 1.00000000e-05 | 通过 | - |
| 16 | filtering | filtering::channelize_poly | RMSE=2.24292177e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 17 | correlate | correlate::correlate(method=fft) | RMSE=1.09500724e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 18 | correlate | correlate::correlation_lags | RMSE=0.00000000e+00 | ≤ 0.00000000e+00 | 通过 | - |
| 19 | correlate | correlate::correlate2d(fill) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 20 | correlate | correlate::correlate2d(symm) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 21 | correlate | correlate::correlate2d(wrap) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 22 | spectral | spectral::stft.freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 23 | spectral | spectral::stft.times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 24 | spectral | spectral::stft.matrix | RMSE=3.03309077e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 25 | spectral | spectral::csd.freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 26 | spectral | spectral::csd.values | RMSE=3.35667847e-10 | ≤ 1.00000000e-04 | 通过 | - |
| 27 | spectral | spectral::istft.times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 28 | spectral | spectral::istft.signal | RMSE=3.71851536e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 29 | spectral | spectral::spectrogram(phase).freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 30 | spectral | spectral::spectrogram(phase).times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 31 | spectral | spectral::spectrogram(phase).matrix | wrapped_RMSE=3.70316996e-06 | ≤ 1.00000000e-04 | 通过 | - |
| 32 | spectral | spectral::spectrogram(complex).freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 33 | spectral | spectral::spectrogram(complex).times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 34 | spectral | spectral::spectrogram(complex).matrix | RMSE=2.95051769e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 35 | spectral | spectral::lombscargle | RMSE=6.96257062e-09 | ≤ 1.00000000e-04 | 通过 | - |
| 36 | spectral | spectral::vectorstrength.strength | abs_diff=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 37 | spectral | spectral::vectorstrength.phase | abs_diff=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 38 | wavelets | wavelets::qmoflet | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 39 | wavelets | wavelets::cwtlet | RMSE=8.62626275e-09 | ≤ 1.00000000e-06 | 通过 | - |
| 41 | invalid_argument_guards | filtering::wiener.invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 42 | invalid_argument_guards | filtering::wiener.gpu_invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 43 | invalid_argument_guards | filtering::upfirdn.invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 44 | invalid_argument_guards | filtering::upfirdn.gpu_invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 45 | invalid_argument_guards | filtering::channelize_poly.invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 46 | invalid_argument_guards | filtering::channelize_poly.gpu_invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 47 | invalid_argument_guards | spectral::vectorstrength.invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 48 | invalid_argument_guards | spectral::vectorstrength.gpu_invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 49 | invalid_argument_guards | wavelets::cwtlet.invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 50 | invalid_argument_guards | wavelets::cwtlet.gpu_invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |

## 3. 结论

- 附录算子一致性检查通过，已验证的附录算子具备 CPU/GPU 一致性。
- 异常输入保护检查通过，非法参数能够显式触发异常。

## 4. 原始程序输出

```text
================ 附录算子一致性检查 ================

一、附录算子检查摘要
说明：本程序用于验证附录已实现但未进入主链路的算子，重点检查 CPU/GPU 一致性与异常输入保护。
| 序号 | 模块 | 算子/检查项 | 指标 | 判定标准 | 结果 | 备注 |
|---:|---|---|---:|---|---|---|
| 1 | filtering | filtering::lfilter_zi | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 2 | filtering | filtering::firfilter2 | RMSE=3.48258921e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 3 | filtering | filtering::firfilter(zi).out | RMSE=2.78930722e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 4 | filtering | filtering::firfilter(zi).zf | RMSE=0.00000000e+00 | ≤ 1.00000000e-04 | 通过 | - |
| 5 | filtering | filtering::freq_shift(real) | RMSE=4.84285226e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 6 | filtering | filtering::freq_shift(complex) | RMSE=8.40224929e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 7 | filtering | filtering::wiener | RMSE=6.40991648e-08 | ≤ 2.00000000e-03 | 通过 | - |
| 8 | filtering | filtering::detrend(bp) | RMSE=1.25554235e-07 | ≤ 1.00000000e-05 | 通过 | - |
| 9 | filtering | filtering::hilbert2 | RMSE=1.51179529e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 10 | filtering | filtering::upfirdn(reflect) | RMSE=2.72920880e-09 | ≤ 1.00000000e-05 | 通过 | - |
| 11 | filtering | filtering::resample_poly(line) | RMSE=3.93476899e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 12 | filtering | filtering::decimate | RMSE=5.02318041e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 13 | filtering | filtering::sosfilt | RMSE=4.72783820e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 14 | filtering | filtering::sosfilt(zi).out | RMSE=5.01408238e-08 | ≤ 1.00000000e-05 | 通过 | - |
| 15 | filtering | filtering::sosfilt(zi).zf | RMSE=7.45058060e-09 | ≤ 1.00000000e-05 | 通过 | - |
| 16 | filtering | filtering::channelize_poly | RMSE=2.24292177e-08 | ≤ 1.00000000e-04 | 通过 | - |
| 17 | correlate | correlate::correlate(method=fft) | RMSE=1.09500724e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 18 | correlate | correlate::correlation_lags | RMSE=0.00000000e+00 | ≤ 0.00000000e+00 | 通过 | - |
| 19 | correlate | correlate::correlate2d(fill) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 20 | correlate | correlate::correlate2d(symm) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 21 | correlate | correlate::correlate2d(wrap) | RMSE=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 22 | spectral | spectral::stft.freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 23 | spectral | spectral::stft.times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 24 | spectral | spectral::stft.matrix | RMSE=3.03309077e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 25 | spectral | spectral::csd.freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 26 | spectral | spectral::csd.values | RMSE=3.35667847e-10 | ≤ 1.00000000e-04 | 通过 | - |
| 27 | spectral | spectral::istft.times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 28 | spectral | spectral::istft.signal | RMSE=3.71851536e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 29 | spectral | spectral::spectrogram(phase).freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 30 | spectral | spectral::spectrogram(phase).times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 31 | spectral | spectral::spectrogram(phase).matrix | wrapped_RMSE=3.70316996e-06 | ≤ 1.00000000e-04 | 通过 | - |
| 32 | spectral | spectral::spectrogram(complex).freqs | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 33 | spectral | spectral::spectrogram(complex).times | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 34 | spectral | spectral::spectrogram(complex).matrix | RMSE=2.95051769e-07 | ≤ 1.00000000e-04 | 通过 | - |
| 35 | spectral | spectral::lombscargle | RMSE=6.96257062e-09 | ≤ 1.00000000e-04 | 通过 | - |
| 36 | spectral | spectral::vectorstrength.strength | abs_diff=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 37 | spectral | spectral::vectorstrength.phase | abs_diff=0.00000000e+00 | ≤ 1.00000000e-05 | 通过 | - |
| 38 | wavelets | wavelets::qmoflet | RMSE=0.00000000e+00 | ≤ 1.00000000e-06 | 通过 | - |
| 39 | wavelets | wavelets::cwtlet | RMSE=8.62626275e-09 | ≤ 1.00000000e-06 | 通过 | - |
| 40 | wavelets | wavelets::cwtlet.zero_mean | |sum|=4.65661287e-10 | < 1.00000000e-03 | 通过 | - |
| 41 | invalid_argument_guards | filtering::wiener.invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 42 | invalid_argument_guards | filtering::wiener.gpu_invalid_window | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 43 | invalid_argument_guards | filtering::upfirdn.invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 44 | invalid_argument_guards | filtering::upfirdn.gpu_invalid_up | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 45 | invalid_argument_guards | filtering::channelize_poly.invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 46 | invalid_argument_guards | filtering::channelize_poly.gpu_invalid_filter_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 47 | invalid_argument_guards | spectral::vectorstrength.invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 48 | invalid_argument_guards | spectral::vectorstrength.gpu_invalid_period | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 49 | invalid_argument_guards | wavelets::cwtlet.invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
| 50 | invalid_argument_guards | wavelets::cwtlet.gpu_invalid_length | 已抛出异常 | 必须抛出异常 | 通过 | - |
======================================================
检查项通过情况: 50/50
附录算子一致性检查全部通过。
```
