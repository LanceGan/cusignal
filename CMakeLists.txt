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
            src/radartools/pulse_compression.cu
            src/radartools/pulse_doppler.cu
            src/radartools/ca_cfar.cu
            src/radartools/ambgfun.cu
            #任务二相关算子
            src/waveforms/waveforms.cu
            src/filtering/filtering.cu
            src/bsplines/bsplines.cu
            src/demod/demod.cu
            src/correlate/correlate.cu
            src/spectral/spectral.cu
            src/wavelets/wavelets.cu
            src/peak_finding/peak_finding.cu
            src/estimation/kalmanfilter.cu
            #工具
            src/utils/utility.cu
            ) 

add_library(cuSignal_cpu_core STATIC
            src/radartools_cpu/pulse_compression.cpp
            src/radartools_cpu/pulse_doppler.cpp
            src/radartools_cpu/ca_cfar.cpp
            src/radartools_cpu/ambgfun.cpp)

# cnpy 库
add_library(cnpy_lib STATIC third_party/cnpy/cnpy.cpp)#cnpy 库

# 链接部分
target_link_libraries(cnpy_lib PRIVATE ZLIB::ZLIB)#  链接 ZLIB 给 cnpy，因为 cnpy 依赖它来处理压缩的 npy 文件
target_link_libraries(cuSignal_core PRIVATE CUDA::cufft) # 链接 cuFFT 给核心算法库，因为它使用了 cuFFT 来进行快速傅里叶变换

# 编译测试主程序 (任务一)
add_executable(task1_radar apps/task1_radar.cpp)
target_link_libraries(task1_radar PRIVATE cuSignal_core cnpy_lib CUDA::cufft CUDA::cudart)

add_executable(task1_radar_cpu apps/task1_radar_cpu.cpp)
target_link_libraries(task1_radar_cpu PRIVATE cuSignal_cpu_core cnpy_lib)

add_executable(task2_feature apps/task2_feature.cpp)
target_link_libraries(task2_feature PRIVATE cuSignal_core cnpy_lib CUDA::cudart CUDA::cufft)
