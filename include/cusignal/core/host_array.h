#pragma once

#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cusignal {
namespace core {

template <typename T>
class HostArray {
public:
    explicit HostArray(const std::vector<size_t>& shape)
        : m_shape(shape),
          m_size(std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>())),
          m_data(m_size) {}

    explicit HostArray(size_t size)
        : HostArray(std::vector<size_t>{size}) {}

    T* data() { return m_data.data(); }
    const T* data() const { return m_data.data(); }

    size_t size() const { return m_size; }
    const std::vector<size_t>& shape() const { return m_shape; }

    void from_host(const std::vector<T>& values) {
        if (values.size() != m_size) {
            throw std::runtime_error("Size mismatch!");
        }
        m_data = values;
    }

    void to_host(std::vector<T>& values) const {
        values = m_data;
    }

    T& operator[](size_t index) { return m_data[index]; }
    const T& operator[](size_t index) const { return m_data[index]; }

private:
    std::vector<size_t> m_shape;
    size_t m_size;
    std::vector<T> m_data;
};

}  // namespace core
}  // namespace cusignal
