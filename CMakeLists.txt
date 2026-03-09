# 顶层构建脚本，管理全局编译选项和依赖
# 1. 规定 CMake 最低版本 (3.18 以上对 CUDA 的原生支持最完美)
cmake_minimum_required(VERSION 3.18)

# 2. 声明项目名称，并极其重要地声明我们支持 CXX(C++) 和 CUDA 两种语言！
project(cuSignal_Cpp LANGUAGES CXX CUDA)

# 3. 设定 C++ 现代标准 (推荐 C++17，支持更优雅的语法)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 4. 设定 CUDA 编译标准和目标算力架构
set(CMAKE_CUDA_STANDARD 17)
# "native" 表示针对你当前机器的显卡进行极致优化。
# 如果评委的机器算力不同，复赛时可能需要改成 "75;80" 等具体数字。
set(CMAKE_CUDA_ARCHITECTURES "native") 

# ==========================================
# 5. 【核心魔法】：自动寻找 CUDA 11.7 标准库
# ==========================================
# 这一句一旦执行成功，IDE 就知道 cuda_runtime.h 在哪了！
find_package(CUDAToolkit 11.7 REQUIRED)

# ==========================================
# 6. 配置头文件搜索路径
# ==========================================
# 告诉 IDE 和编译器：遇到 #include <cusignal/...> 时，去项目的 include 文件夹里找
include_directories(${CMAKE_SOURCE_DIR}/include)

# ==========================================
# 7. (占位) 编译可执行文件与链接 CUDA 库
# ==========================================
# 等我们稍后写完 task1_radar.cpp 后，取消下面两行的注释：

# add_executable(task1_radar apps/task1_radar.cpp)
# 将 cuFFT 标准库和 CUDA Runtime 链接到我们的程序上
# target_link_libraries(task1_radar PRIVATE CUDA::cufft CUDA::cudart)