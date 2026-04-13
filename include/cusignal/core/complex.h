#pragma once

#include <cmath>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

namespace cusignal {
namespace core {

struct Complex64 {
    float x;
    float y;

    __host__ __device__ Complex64(float real = 0.0f, float imag = 0.0f)
        : x(real), y(imag) {}

    __host__ __device__ float real() const { return x; }
    __host__ __device__ float imag() const { return y; }

    __host__ __device__ Complex64& operator+=(const Complex64& other) {
        x += other.x;
        y += other.y;
        return *this;
    }

    __host__ __device__ Complex64& operator-=(const Complex64& other) {
        x -= other.x;
        y -= other.y;
        return *this;
    }

    __host__ __device__ Complex64& operator*=(float scalar) {
        x *= scalar;
        y *= scalar;
        return *this;
    }

    __host__ __device__ Complex64& operator/=(float scalar) {
        x /= scalar;
        y /= scalar;
        return *this;
    }
};

__host__ __device__ inline Complex64 operator+(Complex64 lhs, const Complex64& rhs) {
    lhs += rhs;
    return lhs;
}

__host__ __device__ inline Complex64 operator-(Complex64 lhs, const Complex64& rhs) {
    lhs -= rhs;
    return lhs;
}

__host__ __device__ inline Complex64 operator*(const Complex64& lhs, const Complex64& rhs) {
    return Complex64(lhs.x * rhs.x - lhs.y * rhs.y, lhs.x * rhs.y + lhs.y * rhs.x);
}

__host__ __device__ inline Complex64 operator*(Complex64 lhs, float scalar) {
    lhs *= scalar;
    return lhs;
}

__host__ __device__ inline Complex64 operator*(float scalar, Complex64 rhs) {
    rhs *= scalar;
    return rhs;
}

__host__ __device__ inline Complex64 operator/(Complex64 lhs, float scalar) {
    lhs /= scalar;
    return lhs;
}

__host__ __device__ inline Complex64 conj(const Complex64& value) {
    return Complex64(value.x, -value.y);
}

__host__ __device__ inline Complex64 polar(float rho, float theta) {
    return Complex64(rho * cosf(theta), rho * sinf(theta));
}

}  // namespace core
}  // namespace cusignal
