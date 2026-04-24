cmake_minimum_required(VERSION 3.18)
project(cuSignal_Cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# set(CMAKE_CUDA_ARCHITECTURES "native") 

# 寻找 CUDA 和 ZLIB
find_package(CUDAToolkit 11.7 REQUIRED)
find_package(ZLIB REQUIRED)

# 【新增】：寻找 Python3 和 NumPy 环境 (因为它要调用你 conda 里的 matplotlib)
# find_package(Python3 COMPONENTS Development NumPy REQUIRED)

# 配置头文件路径
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/third_party/cnpy) # 引入 cnpy 头文件
# include_directories(${CMAKE_SOURCE_DIR}/third_party/matplotlib-cpp) # 【新增】
# include_directories(${Python3_INCLUDE_DIRS}) # 【新增】
# include_directories(${Python3_NumPy_INCLUDE_DIRS})# 【救命稻草】：把 NumPy C-API 的专属头文件路径喂给 C++ 编译器！


# cusignal 核心kernel库
add_library(cuSignal_core STATIC 
            #任务一相关算子
            src/gpu/radartools/pulse_compression.cu
            src/gpu/radartools/pulse_doppler.cu
            src/gpu/radartools/ca_cfar.cu
            src/gpu/radartools/ambgfun.cu
            #任务二相关算子
            src/gpu/waveforms/waveforms.cu
            src/gpu/windows/windows.cu
            src/gpu/filtering/filtering.cu
            src/gpu/filter_design/fir_filter_design.cu
            src/gpu/bsplines/bsplines.cu
            src/gpu/demod/demod.cu
            src/gpu/correlate/correlate.cu
            src/gpu/spectral/spectral.cu
            src/gpu/wavelets/wavelets.cu
            src/gpu/peak_finding/peak_finding.cu
            src/gpu/estimation/kalmanfilter.cu
            ) 

# CPU 参考实现库
add_library(cuSignal_cpu_core STATIC
            src/cpu/radartools/pulse_compression.cpp
            src/cpu/radartools/pulse_doppler.cpp
            src/cpu/radartools/ca_cfar.cpp
            src/cpu/radartools/ambgfun.cpp
            src/cpu/waveforms/waveforms.cpp
            src/cpu/windows/windows.cpp
            src/cpu/filter_design/fir_filter_design.cpp
            src/cpu/filtering/filtering.cpp
            src/cpu/bsplines/bsplines.cpp
            src/cpu/demod/demod.cpp
            src/cpu/correlate/correlate.cpp
            src/cpu/spectral/spectral.cpp
            src/cpu/wavelets/wavelets.cpp
            src/cpu/peak_finding/peak_finding.cpp
            src/cpu/estimation/kalmanfilter.cpp)

# cnpy 库
add_library(cnpy_lib STATIC third_party/cnpy/cnpy.cpp)#cnpy 库

# 链接部分
target_link_libraries(cnpy_lib PRIVATE ZLIB::ZLIB)#  链接 ZLIB 给 cnpy，因为 cnpy 依赖它来处理压缩的 npy 文件
target_link_libraries(cuSignal_core PUBLIC cuSignal_cpu_core PRIVATE CUDA::cufft) # GPU 二维/批处理对齐路径复用 CPU 参考语义，同时链接 cuFFT

# 编译测试主程序 (任务一)
add_executable(task1_radar_gpu apps/task1_radar_gpu.cpp)
target_link_libraries(task1_radar_gpu PRIVATE cuSignal_core cnpy_lib CUDA::cufft CUDA::cudart)

add_executable(task1_radar_cpu apps/task1_radar_cpu.cpp)
target_link_libraries(task1_radar_cpu PRIVATE cuSignal_cpu_core cnpy_lib)

add_executable(task2_feature_gpu apps/task2_feature_gpu.cpp)
target_link_libraries(task2_feature_gpu PRIVATE cuSignal_core cnpy_lib CUDA::cudart CUDA::cufft)

add_executable(task2_feature_cpu apps/task2_feature_cpu.cpp)
target_link_libraries(task2_feature_cpu PRIVATE cuSignal_cpu_core cnpy_lib)

add_executable(task1_operator_consistency tests/task1_operator_consistency.cpp)
target_link_libraries(task1_operator_consistency PRIVATE cuSignal_core cuSignal_cpu_core cnpy_lib CUDA::cudart CUDA::cufft)

add_executable(task2_operator_consistency tests/task2_operator_consistency.cpp)
target_link_libraries(task2_operator_consistency PRIVATE cuSignal_core cuSignal_cpu_core cnpy_lib CUDA::cudart CUDA::cufft)

add_executable(appendix_operator_consistency tests/appendix_operator_consistency.cpp)
target_link_libraries(appendix_operator_consistency PRIVATE cuSignal_core cuSignal_cpu_core CUDA::cudart CUDA::cufft)
