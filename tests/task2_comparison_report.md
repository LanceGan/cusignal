# Task 2 GPU/CPU Comparison Report

## Run Summary

| Item | GPU | CPU |
| --- | --- | --- |
| Status | failed | passed |
| Return code | -6 | 0 |
| Wall time (s) | 0.096 | 0.790 |
| Failure reason | CUDA Malloc Failed! Insufficient VRAM. | - |

## Key Metrics

| Metric | GPU | CPU |
| --- | --- | --- |
| peak_count | - | 3 |
| first_peak_index | - | 846 |
| first_peak_time_s | - | 0.846000 |
| spectrogram_shape | - | 65 x 30 |
| cwt_shape | - | 30 x 2000 |
| kalman_mean_hz | - | 23.110817 |
| spectrogram_peak | - | 0.094786 |
| cwt_peak | - | 5.509810 |

## Scalar Metric Deltas

| Metric | GPU | CPU | Abs diff | Relative diff |
| --- | --- | --- | --- | --- |
| peak_count | - | 3 | - | - |
| first_peak_index | - | 846 | - | - |
| first_peak_time_s | - | 0.846000 | - | - |
| kalman_mean_hz | - | 23.110817 | - | - |
| spectrogram_peak | - | 0.094786 | - | - |
| cwt_peak | - | 5.509810 | - | - |

## Timing Breakdown

| Stage | GPU (ms) | CPU (ms) | CPU/GPU speedup |
| --- | --- | --- | --- |
| Waveform generation | - | 0.357 | - |
| Filtering | - | 0.785 | - |
| B-spline smoothing | - | 1.247 | - |
| Feature extraction | - | 764.629 | - |
| Peak finding | - | 0.106 | - |
| Kalman estimation | - | 3.121 | - |
| Total | - | 770.797 | - |

## Array Comparisons

| Output | GPU file | CPU file | GPU dtype | CPU dtype | Shape match | RMSE | Max abs diff | Mean abs diff | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| target_signal | yes | yes | float32 | float32 | yes | 0.000008 | 0.000033 | 0.000003 | - |
| rx_signal | yes | yes | float32 | float32 | yes | 0.000008 | 0.000033 | 0.000003 | - |
| filtered_signal | yes | yes | float32 | float32 | yes | 0.000004 | 0.000019 | 0.000003 | - |
| smoothed_signal | yes | yes | float32 | float32 | yes | 0.000004 | 0.000017 | 0.000003 | - |
| demod_signal | yes | yes | float32 | float32 | yes | 0.027540 | 0.577550 | 0.014179 | - |
| corr_signal | yes | yes | float32 | float32 | yes | 0.000754 | 0.002411 | 0.000589 | - |
| estimated_freq | yes | yes | float32 | float32 | yes | 0.004070 | 0.064648 | 0.001660 | - |
| peak_indices | yes | yes | int32 | int32 | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_freqs | yes | yes | float32 | float32 | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_times | yes | yes | float32 | float32 | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_matrix | yes | yes | float32 | float32 | yes | 0.004533 | 0.125329 | 0.000375 | - |
| cwt_abs_matrix | yes | yes | float32 | float32 | yes | 0.000006 | 0.000027 | 0.000004 | - |

## Raw Output

### GPU stdout

```text
========== [TASK 2][GPU] 多域特征提取与定位系统启动 ==========
```

### CPU stdout

```text
========== [TASK 2][CPU] 多域特征提取与定位系统启动 ==========
[1/6] 正在生成三波形组合回波...
[2/6] 正在执行窗函数 + FIR 设计 + 去噪滤波...
[3/6] 正在执行 B 样条平滑...
[4/6] 正在提取多域联合特征...
[5/6] 正在基于互相关特征定位关键峰值...
[6/6] 正在执行 Kalman 参数估计...

================ TASK2 CPU 对账报告 ================
显著峰值个数: 3
首个显著特征点位置: 846 (t=0.846000 s)
频谱图尺寸: 65 x 30
小波矩阵尺寸: 30 x 2000
Kalman 跟踪均值: 23.110817 Hz
Spectrogram 最大能量: 0.094786
CWT 最大响应幅值: 5.509810
===================================================

================ [TASK 2][CPU] 阶段耗时统计 ================
波形生成与回波模拟: 0.356689 ms
滤波器设计与去噪: 0.784821 ms
B 样条平滑: 1.247263 ms
多域特征提取: 764.629045 ms
峰值定位: 0.105852 ms
Kalman 参数估计: 3.120891 ms
总耗时: 770.796878 ms
===========================================================
任务二 CPU 中间结果已导出到 ../datas/task2
```
