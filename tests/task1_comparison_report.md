# 任务一 GPU/CPU 对比报告

- 生成时间: `2026-04-05 21:29:19`
- 仓库根目录: `/home/lancegan/Datas/Codes/Python/cusignal`
- 报告文件: `/home/lancegan/Datas/Codes/Python/cusignal/tests/task1_comparison_report.md`

## 1. 执行概览

| 版本 | 状态 | 退出码 | 进程总耗时(s) | 备注 |
| --- | --- | ---: | ---: | --- |
| GPU | passed | 0 | 0.432 | - |
| CPU | passed | 0 | 18.522 | - |

## 2. 应用程序输出指标

| 指标 | GPU | CPU |
| --- | ---: | ---: |
| 进程总耗时(s) | 0.43169588 | 18.52196773 |
| 脉冲压缩 RMSE | 0.00000166 | 0.00000319 |
| 多普勒处理 RMSE | 0.00001027 | 0.00021765 |
| CA-CFAR RMSE | 0.00000093 | 0.00000160 |
| 目标通道索引 | 21 | 21 |
| 检测目标数量 | 2 | 2 |
| pulse_compression 耗时(ms) | 280 | 7259 |
| pulse_doppler 耗时(ms) | 1 | 1229 |
| ca_cfar+nms 耗时(ms) | 0 | 0 |
| ambgfun 耗时(ms) | 9 | 9968 |

## 3. 检测结果对比

- GPU 目标通道: `21`
- CPU 目标通道: `21`
- 目标通道是否一致: `True`
- GPU 检测索引: `[2666, 4536]`
- CPU 检测索引: `[2666, 4536]`
- 检测数量是否一致: `True`
- 检测索引是否完全一致: `True`
- CFAR 信号 dB RMSE: `0.00003669`
- CFAR 阈值 dB RMSE: `0.00000920`

## 4. 导出数据文件对比

| 数据项 | GPU 文件 | CPU 文件 | 形状一致 | RMSE | Max Abs Diff | Mean Abs Diff | 备注 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| pc_profile_db | `cpp_pc_profile_db.npy` | `cpu_pc_profile_db.npy` | True | 0.00001086 | 0.00030051 | 0.00000557 | - |
| doppler_power_matrix | `cpp_doppler_power_matrix.npy` | `cpu_doppler_power_matrix.npy` | True | 0.18970400 | 32.50000000 | 0.00399271 | - |
| cfar_signal_db | `cpp_cfar_signal_db.npy` | `cpu_cfar_signal_db.npy` | True | 0.00003669 | 0.00078277 | 0.00001846 | - |
| cfar_thresh_db | `cpp_cfar_thresh_db.npy` | `cpu_cfar_thresh_db.npy` | True | 0.00000920 | 0.00003685 | 0.00000722 | - |
| target_doppler_bin | `cpp_target_doppler_bin.npy` | `cpu_target_doppler_bin.npy` | True | 0.00000000 | 0.00000000 | 0.00000000 | - |
| ambg_matrix | `cpp_ambg_matrix.npy` | `cpu_ambg_matrix.npy` | True | 0.00006432 | 0.00137329 | 0.00002998 | - |

## 5. 结论

- GPU 版本成功运行。
- CPU 版本成功运行。
- GPU/CPU 检测目标通道和最终检测索引一致。
- 已比较 6 组导出数据，当前最大绝对差出现在 doppler_power_matrix，值为 32.50000000。
- 按应用输出统计的 CPU/GPU 速度比: pulse_compression≈25.93x, pulse_doppler≈1229.00x, ambgfun≈1107.56x。

## 6. 原始程序输出

### GPU

```text
========== 任务一: 核心流水线终极三连杀对账 ==========

[1/5] 正在从 Python 加载所有基准数据 (.npy)...
[2/5] 启动 GPU 算子 1: 脉冲压缩...
[3/5] 启动 GPU 算子 2: 脉冲多普勒处理...
[4/5] 正在 CPU 提取目标多普勒通道功率...
[5/5] 启动 GPU 算子 3: CA-CFAR 动态滑窗检测...
   >> [雷达警报] NMS 目标凝聚完成，检测到目标数量: 2
      - 发现目标！距离索引: 2666 | 物理距离: 7998 米
      - 发现目标！距离索引: 4536 | 物理距离: 13608 米
[5.5/6] 启动 GPU 算子 4: 模糊函数 (AF) 评估计算...

================ 🏆 任务一: 终极通关报告 🏆 ================
>> [算子 1] 脉冲压缩 (cuFFT 加速)
   - 精度对齐 (RMSE): 0.00000166  ✅ PASS

>> [算子 2] 多普勒处理 (跨距内存转置)
   - 精度对齐 (RMSE): 0.00001027  ✅ PASS

>> [算子 3] CA-CFAR 恒虚警 (原生 Kernel 极速滑窗)
   - 锁定目标通道: 行索引 [21]
   - 精度对齐 (RMSE): 0.00000093  ✅ PASS
==============================================================

================ GPU 对账报告 ================
脉冲压缩 RMSE: 0.00000166
多普勒处理 RMSE: 0.00001027
CA-CFAR RMSE: 0.00000093
目标通道索引: 21
检测目标数量: 2
  - 距离索引: 2666 | 物理距离: 7998.00000000 米
  - 距离索引: 4536 | 物理距离: 13608.00000000 米
=============================================

GPU 耗时统计(ms): pulse_compression=280, pulse_doppler=1, ca_cfar+nms=0, ambgfun=9

[6/6] 正在导出 C++ 计算结果为 .npy 文件...
>> 💾 完美对齐的雷达数据已成功导出！
```

### CPU

```text
========== 任务一 CPU 基线版本 ==========

[1/5] 加载 Python 基准数据...
[2/5] CPU 脉冲压缩...
[3/5] CPU 多普勒处理...
[4/5] CPU CA-CFAR + NMS...
[5/5] CPU 模糊函数...

================ CPU 对账报告 ================
脉冲压缩 RMSE: 0.00000319
多普勒处理 RMSE: 0.00021765
CA-CFAR RMSE: 0.00000160
目标通道索引: 21
检测目标数量: 2
  - 距离索引: 2666 | 物理距离: 7998.00000000 米
  - 距离索引: 4536 | 物理距离: 13608.00000000 米
=============================================

CPU 耗时统计(ms): pulse_compression=7259, pulse_doppler=1229, ca_cfar+nms=0, ambgfun=9968

导出 CPU 结果...
```
