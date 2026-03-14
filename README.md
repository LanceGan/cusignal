## 操作系统 
Ubuntu22.04+RTX3060
## Conda环境配置
```bash
//创建环境
conda create -n cusignal python=3.9
//安装cusignal和cupy
conda install -c rapidsai-nightly -c conda-forge -c nvidia     cusignal python=3.9 cudatoolkit=11.7
```
## 任务一 雷达目标检测与多普勒分析算法
+ step1: ❌ 模拟的目标回波信号依旧用的是python代码生成的波形数据
+ step2: ✅ 
+ step3: ✅ 
+ step4: ✅ 
+ step5: ❌ 几乎已经完成，目前就只有cpp结果绘制的模糊函数图像还有一点问题。
## 任务二 多域特征提取定位算法
+ step1: ❌目前用的是python代码生成的波形数据，没有构建waveform库，感觉后期应该加上
+ step2: ❌只实现了filtering，没有实现filter_design和windows
+ step3: 

## 项目文件树
```bash
cuSignal_Cpp/
├── CMakeLists.txt                 # 【总控】顶层构建脚本，管理全局编译选项和依赖
│
├── include/                       # 【头文件区】对外暴露的 API 接口 (对标 Python 的 import)
│   └── cusignal/
│       ├── core/                  # 底层基建
│       │   ├── device_array.h     # (已完成) 显存管理 RAII 类，杜绝泄漏
│       │   └── complex_math.h     # 复数运算支持 (cuFloatComplex 的轻量包装)
│       ├── radartools.h           # 任务一：雷达核心算子声明
│       ├── waveforms.h            # 任务二：波形生成算子声明
│       ├── windows.h              # 任务二：窗函数声明
│       ├── filter_design.h        # 任务二：滤波器设计声明
│       ├── filtering.h            # 任务二：滤波执行声明
│       ├── bsplines.h             # 任务二：B样条平滑声明
│       ├── spectral.h             # 任务二：频谱分析声明
│       ├── peak_finding.h         # 任务二：寻峰算法声明
│       └── estimation.h           # 任务二：参数估计(卡尔曼)声明
│
├── src/                           # 【源文件区】CUDA 和 C++ 底层核心实现 (编译为静态/动态库)
│   ├── CMakeLists.txt             # 源码库的子构建脚本
│   ├── radartools/                # 任务一核心实现
│   │   ├── pulse_compression.cu   # 脉冲压缩 (cuFFT 加速)
│   │   ├── pulse_doppler.cu       # 多普勒处理 (cuFFT 加速)
│   │   └── ca_cfar.cu             # 恒虚警检测 (手写 CUDA Kernel)
│   └── [其他模块的 .cu / .cpp 实现] # 对应 include 中的声明
│
├── apps/                          # 【业务逻辑区】最终生成的可执行程序 (你的舞台)
│   ├── CMakeLists.txt             # 可执行程序的构建脚本
│   ├── task1_radar.cpp            # 任务一主程序 (对标 task1_baseline.py)
│   └── task2_feature.cpp          # 任务二主程序 (对标 task2_baseline.py)
│
├── tests/                         # 【测试对齐区】自动化精度验证 (拿满3分误差分的关键)
│   ├── CMakeLists.txt             # GTest 构建脚本
│   ├── test_pulse_compression.cpp # 专门读取 .npy 测试脉冲压缩的精度
│   └── test_ca_cfar.cpp           # 测试 CFAR 边界与阈值是否与 Python 一致
│
├── data/                          # 【对账单区】存放刚才生成的“黄金标准”
│   ├── data_echo_matrix.npy       # Python 导出的基准输入
│   └── data_compressed_matrix.npy # Python 导出的基准输出
│
└── third_party/                   # 【第三方依赖】
    ├── cnpy/                      # 用于在 C++ 中读取 .npy 文件的轻量级开源库
    └── googletest/                # Google 的 C++ 单元测试框架
```