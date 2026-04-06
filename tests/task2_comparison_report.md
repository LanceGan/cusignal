# Task 2 GPU/CPU Comparison Report

## Run Summary

| Item | GPU | CPU |
| --- | --- | --- |
| Status | passed | passed |
| Return code | 0 | 0 |
| Wall time (s) | 1.302 | 0.586 |
| Failure reason | - | - |

## Key Metrics

| Metric | GPU | CPU |
| --- | --- | --- |
| peak_count | 1 | 1 |
| first_peak_index | 1025 | 1025 |
| first_peak_time_s | 1.025000 | 1.025000 |
| spectrogram_shape | 65 x 30 | 65 x 30 |
| cwt_shape | 30 x 2000 | 30 x 2000 |
| kalman_mean_hz | 23.110800 | 23.001318 |
| spectrogram_peak | 0.211736 | 0.094786 |
| cwt_peak | 5.509820 | 5.509739 |

## Timing Breakdown

| Stage | GPU (ms) | CPU (ms) |
| --- | --- | --- |
| Waveform generation | 0.254 | 0.208 |
| Filtering | 0.107 | 0.461 |
| B-spline smoothing | 0.359 | 0.324 |
| Feature extraction | 11.116 | 575.696 |
| Peak finding | 0.143 | 0.094 |
| Kalman estimation | 40.261 | 2.357 |
| Total | 52.822 | 579.695 |

## Array Comparisons

| Output | GPU file | CPU file | Shape match | RMSE | Max abs diff | Mean abs diff | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| target_signal | yes | yes | yes | 0.031623 | 1.000010 | 0.001010 | - |
| rx_signal | yes | yes | yes | 0.031632 | 1.000356 | 0.001088 | - |
| filtered_signal | yes | yes | yes | 0.012640 | 0.168275 | 0.001527 | - |
| smoothed_signal | yes | yes | yes | 0.012493 | 0.165844 | 0.001507 | - |
| demod_signal | yes | yes | yes | 2.701153 | 100.000000 | 0.201205 | - |
| corr_signal | yes | yes | yes | 1.708036 | 5.182419 | 1.400041 | - |
| estimated_freq | yes | yes | yes | 1.146383 | 17.877672 | 0.153684 | - |
| peak_indices | yes | yes | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_freqs | yes | yes | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_times | yes | yes | yes | 0.000000 | 0.000000 | 0.000000 | - |
| sxx_matrix | yes | yes | yes | 0.007740 | 0.170067 | 0.000797 | - |
| cwt_abs_matrix | yes | yes | yes | 0.017929 | 0.238161 | 0.002142 | - |

## Raw Output

### GPU stdout

```text
========== [TASK 2] 多域特征提取与定位系统启动 ==========
[1/6] 正在生成三波形组合回波...
[2/6] 正在执行窗函数 + FIR 设计 + 去噪滤波...
[3/6] 正在执行 B 样条平滑...
[4/6] 正在提取多域联合特征...
[5/6] 正在基于互相关特征定位关键峰值...
[6/6] 正在执行 Kalman 参数估计...
      -> 显著峰值个数: 1
      -> 首个显著特征点位置: 1025 (t=1.025 s)
      -> 频谱图尺寸: 65 x 30
      -> 小波矩阵尺寸: 30 x 2000
      -> Kalman 跟踪均值: 23.1108 Hz
      -> Spectrogram 最大能量: 0.211736
      -> CWT 最大响应幅值: 5.50982

================ [TASK 2] 阶段耗时统计 ================
波形生成与回波模拟: 0.25366 ms
滤波器设计与去噪: 0.107332 ms
B 样条平滑: 0.359395 ms
多域特征提取: 11.1155 ms
峰值定位: 0.142551 ms
Kalman 参数估计: 40.2608 ms
总耗时: 52.8221 ms
======================================================
任务二中间结果已导出到 ../datas/task2
========== 任务 2 主链路执行完毕 ==========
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
显著峰值个数: 1
首个显著特征点位置: 1025 (t=1.025000 s)
频谱图尺寸: 65 x 30
小波矩阵尺寸: 30 x 2000
Kalman 跟踪均值: 23.001318 Hz
Spectrogram 最大能量: 0.094786
CWT 最大响应幅值: 5.509739
===================================================

================ [TASK 2][CPU] 阶段耗时统计 ================
波形生成与回波模拟: 0.207863 ms
滤波器设计与去噪: 0.460850 ms
B 样条平滑: 0.323906 ms
多域特征提取: 575.695990 ms
峰值定位: 0.094056 ms
Kalman 参数估计: 2.357069 ms
总耗时: 579.695363 ms
===========================================================
任务二 CPU 中间结果已导出到 ../datas/task2
```
