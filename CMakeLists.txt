cmake_minimum_required(VERSION 3.18)
project(cuSignal_Cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
# set(CMAKE_CUDA_ARCHITECTURES "native") 

# 寻找 CUDA 和 ZLIB
find_package(CUDAToolkit 11.7 REQUIRED)
find_package(ZLIB REQUIRED)

# 配置头文件路径
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR}/third_party/cnpy) # 引入 cnpy 头文件

# 编译部分
add_library(cuSignal_core STATIC src/radartools/pulse_compression.cu) # 任务一核心算法库
add_library(cnpy_lib STATIC third_party/cnpy/cnpy.cpp)#cnpy 库

# 链接部分
target_link_libraries(cnpy_lib PRIVATE ZLIB::ZLIB)#  链接 ZLIB 给 cnpy，因为 cnpy 依赖它来处理压缩的 npy 文件
target_link_libraries(cuSignal_core PRIVATE CUDA::cufft) # 链接 cuFFT 给核心算法库，因为它使用了 cuFFT 来进行快速傅里叶变换

# 编译测试主程序 (任务一)
add_executable(task1_radar apps/task1_radar.cpp)

# 将 cnpy, cuFFT, CUDA Runtime 全部链接给主程序
target_link_libraries(task1_radar PRIVATE cuSignal_core cnpy_lib CUDA::cufft CUDA::cudart)