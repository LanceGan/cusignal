#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <numeric>
#include <stdexcept>
#include <iostream>

namespace cusignal {
namespace core {

template <typename T>
class DeviceArray {
private:
    T* d_data;                   // 显存裸指针
    size_t m_size;               // 元素总个数 (Flatten 后的长度)
    std::vector<size_t> m_shape; // 【核心升级】：记忆多维形状！

public:
    // 1. 终极构造函数：传入 shape 向量 (例如 {64, 5000})
    explicit DeviceArray(const std::vector<size_t>& shape) 
        : d_data(nullptr), m_shape(shape) {
        
        // 利用 STL 算法自动计算总元素个数：64 * 5000 = 320000
        m_size = std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());

        if (m_size > 0) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_data), m_size * sizeof(T));
            if (err != cudaSuccess) {
                throw std::runtime_error("CUDA Malloc Failed! Insufficient VRAM."); 
            }
        }
    }

    // 1.1 兼容旧版的一维构造函数 (向下兼容，防止其他代码报错)
    explicit DeviceArray(size_t size) : DeviceArray(std::vector<size_t>{size}) {}

    // 2. 析构函数：绝对不漏的显存释放
    ~DeviceArray() {
        if (d_data != nullptr) {
            cudaFree(d_data);
            d_data = nullptr;
        }
    }

    // 3. 护城河：禁用拷贝
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    // 4. 数据搬运 (Host <-> Device) 保持不变
    void to_device(const std::vector<T>& h_data) {
        if (h_data.size() != m_size) throw std::runtime_error("Size mismatch!");
        cudaMemcpy(d_data, h_data.data(), m_size * sizeof(T), cudaMemcpyHostToDevice);
    }

    void to_host(std::vector<T>& h_data) const {
        if (h_data.size() != m_size) h_data.resize(m_size);
        cudaMemcpy(h_data.data(), d_data, m_size * sizeof(T), cudaMemcpyDeviceToHost);
    }

    // 5. 核心接口暴露
    T* data() const { return d_data; }
    size_t size() const { return m_size; }
    const std::vector<size_t>& shape() const { return m_shape; }

    // 6. 移动构造函数 (转移显存所有权)
    DeviceArray(DeviceArray&& other) noexcept 
        : d_data(other.d_data), m_size(other.m_size), m_shape(std::move(other.m_shape)) {
        // 极其重要的一步：剥夺原对象对显存的控制权！
        // 这样当 other 销毁时，它的析构函数里的 cudaFree(nullptr) 就什么都不会做。
        other.d_data = nullptr;
        other.m_size = 0;
        other.m_shape.clear();
    }

    // 7. 移动赋值运算符
    DeviceArray& operator=(DeviceArray&& other) noexcept {
        if (this != &other) {
            // 1. 杀掉自己原来持有的显存
            if (d_data != nullptr) {
                cudaFree(d_data);
            }
            // 2. 窃取对方的资源
            d_data = other.d_data;
            m_size = other.m_size;
            m_shape = std::move(other.m_shape);
            // 3. 剥夺对方控制权
            other.d_data = nullptr;
            other.m_size = 0;
            other.m_shape.clear();
        }
        return *this;
    }
};

} // namespace core
} // namespace cusignal