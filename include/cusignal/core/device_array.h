#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <iostream>


namespace cusignal {
namespace core {

template <typename T>
class DeviceArray {
private:
    T* d_data;       // 显存裸指针
    size_t m_size;   // 元素个数

public:
    // 1. 构造函数：对象创建时，自动申请显存
    explicit DeviceArray(size_t size) : d_data(nullptr), m_size(size) {
        if (size > 0) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_data), size * sizeof(T));
            if (err != cudaSuccess) {
                // 如果显存爆了，直接抛出异常，防止程序带病运行
                throw std::runtime_error("CUDA Malloc Failed!"); 
            }
        }
    }

    // 2. 析构函数：对象离开作用域时，自动释放显存！绝对不漏！
    ~DeviceArray() {
        if (d_data != nullptr) {
            cudaFree(d_data);
            d_data = nullptr;
        }
    }

    // 3. 护城河：禁用拷贝构造和赋值操作
    // 防止发生“浅拷贝”导致两块指针指向同一片显存，引发致命的 Double Free 错误
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    // 4. 数据搬运：Host (std::vector) -> Device (显存)
    void to_device(const std::vector<T>& h_data) {
        if (h_data.size() != m_size) {
            throw std::runtime_error("Host and Device array size mismatch!");
        }
        cudaMemcpy(d_data, h_data.data(), m_size * sizeof(T), cudaMemcpyHostToDevice);
    }

    // 5. 数据搬运：Device (显存) -> Host (std::vector)
    void to_host(std::vector<T>& h_data) const {
        if (h_data.size() != m_size) {
            h_data.resize(m_size); // 自动调整 Host 内存大小
        }
        cudaMemcpy(h_data.data(), d_data, m_size * sizeof(T), cudaMemcpyDeviceToHost);
    }

    // 6. 获取裸指针：供 cuFFT、cuBLAS 或自定义 Kernel 调用
    T* data() const { return d_data; }
    size_t size() const { return m_size; }
};

} // namespace core
} // namespace cusignal