#include "cusignal/gpu/windows.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace cusignal {
namespace gpu {
namespace windows {

// ==========================================
// 1. 母体算子：广义余弦窗 (General Cosine)
// ==========================================
// 使用一个轻量级结构体将系数传给 GPU 寄存器，避免昂贵的 cudaMemcpy
struct CosineCoeffs { 
    float a[16]; 
    int num; 
};

__global__ void general_cosine_kernel(float* out, int M, CosineCoeffs coeffs, bool sym) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (M == 1) { out[idx] = 1.0f; return; }
        
        // sym=true 意味着生成用于滤波器的对称窗；false 用于频域周期谱分析
        float N_form = sym ? (M - 1.0f) : (float)M;
        float sum = 0.0f;
        
        for (int i = 0; i < coeffs.num; ++i) {
            sum += coeffs.a[i] * cosf(i * 2.0f * M_PI * idx / N_form);
        }
        out[idx] = sum;
    }
}

cusignal::core::DeviceArray<float> general_cosine(int M, const std::vector<float>& a, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("general_cosine requires M >= 0");
    }
    if (a.size() > 16) {
        throw std::invalid_argument("general_cosine supports at most 16 coefficients in the current implementation");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)M});
    if (M == 0) {
        return out;
    }
    CosineCoeffs coeffs;
    coeffs.num = std::min((int)a.size(), 16);
    for (int i = 0; i < coeffs.num; ++i) coeffs.a[i] = a[i];

    int blockSize = 256;
    int gridSize = (M + blockSize - 1) / blockSize;
    general_cosine_kernel<<<gridSize, blockSize>>>(out.data(), M, coeffs, sym);
    cudaDeviceSynchronize();
    return out;
}

// ==========================================
// 2. 经典余弦衍生窗 (极简调用母体)
// ==========================================
cusignal::core::DeviceArray<float> blackman(int M, bool sym) {
    return general_cosine(M, {0.42f, -0.5f, 0.08f}, sym);
}

cusignal::core::DeviceArray<float> hamming(int M, bool sym) {
    return general_cosine(M, {0.54f, -0.46f}, sym);
}

cusignal::core::DeviceArray<float> hanning(int M, bool sym) {
    return general_cosine(M, {0.5f, -0.5f}, sym);
}

// ==========================================
// 3. Taylor 窗 (泰勒窗的极致数学化简)
// ==========================================
// 泰勒窗原本公式极其复杂，但通过巧妙的三角代换，
// 它的 F_m 级数可以直接坍缩为 general_cosine 的 a[m] 系数！
cusignal::core::DeviceArray<float> taylor(int M, int nbar, float sll, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("taylor requires M >= 0");
    }
    if (nbar < 1) {
        throw std::invalid_argument("taylor requires nbar >= 1");
    }
    if (!(sll > 0.0f)) {
        throw std::invalid_argument("taylor requires sll > 0");
    }
    std::vector<float> a(nbar, 0.0f);
    a[0] = 1.0f;
    
    float B = powf(10.0f, sll / 20.0f);
    float A = logf(B + sqrtf(B * B - 1.0f)) / M_PI; // acosh(B) / pi
    float s2 = (nbar * nbar) / (A * A + (nbar - 0.5f) * (nbar - 0.5f));
    
    for (int m = 1; m < nbar; ++m) {
        float num = 1.0f;
        float den = 1.0f;
        for (int i = 1; i < nbar; ++i) {
            num *= (1.0f - (m * m / s2) / (A * A + (i - 0.5f) * (i - 0.5f)));
        }
        for (int j = 1; j < nbar; ++j) {
            if (j != m) den *= (1.0f - (float)(m * m) / (float)(j * j));
        }
        // 核心化简：a[m] = 2 * F_m * (-1)^m = - num / den
        a[m] = -num / den;
    }
    return general_cosine(M, a, sym);
}

// ==========================================
// 4. 独立方程窗 (Gaussian, Kaiser, Parzen, Triang)
// ==========================================
__global__ void general_gaussian_kernel(float* out, int M, float p, float sig, bool sym) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (M == 1) { out[idx] = 1.0f; return; }
        float N_form = sym ? (M - 1.0f) : (float)M;
        float n = idx - N_form / 2.0f;
        out[idx] = expf(-0.5f * powf(fabsf(n / sig), 2.0f * p));
    }
}

cusignal::core::DeviceArray<float> general_gaussian(int M, float p, float sig, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("general_gaussian requires M >= 0");
    }
    if (!(p > 0.0f)) {
        throw std::invalid_argument("general_gaussian requires p > 0");
    }
    if (!(sig > 0.0f)) {
        throw std::invalid_argument("general_gaussian requires sig > 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)M});
    if (M == 0) {
        return out;
    }
    int blockSize = 256;
    general_gaussian_kernel<<<(M + blockSize - 1) / blockSize, blockSize>>>(out.data(), M, p, sig, sym);
    cudaDeviceSynchronize();
    return out;
}

__global__ void kaiser_kernel(float* out, int M, float beta, bool sym) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (M == 1) { out[idx] = 1.0f; return; }
        float N_form = sym ? (M - 1.0f) : (float)M;
        float alpha = N_form / 2.0f;
        float n = idx - alpha;
        // CUDA Math 自带的 cyl_bessel_i0f (第一类修正贝塞尔函数)
        float x = beta * sqrtf(fmaxf(1.0f - (n / alpha) * (n / alpha), 0.0f));
        out[idx] = cyl_bessel_i0f(x) / cyl_bessel_i0f(beta);
    }
}

cusignal::core::DeviceArray<float> kaiser(int M, float beta, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("kaiser requires M >= 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)M});
    if (M == 0) {
        return out;
    }
    int blockSize = 256;
    kaiser_kernel<<<(M + blockSize - 1) / blockSize, blockSize>>>(out.data(), M, beta, sym);
    cudaDeviceSynchronize();
    return out;
}

__global__ void parzen_kernel(float* out, int M, bool sym) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (M == 1) { out[idx] = 1.0f; return; }
        float N_form = sym ? (M - 1.0f) : (float)M;
        float n = idx - N_form / 2.0f;
        float n_norm = 2.0f * fabsf(n) / (float)M; 
        if (n_norm <= 0.5f) {
            out[idx] = 1.0f - 6.0f * n_norm * n_norm + 6.0f * n_norm * n_norm * n_norm;
        } else if (n_norm <= 1.0f) {
            float val = 1.0f - n_norm;
            out[idx] = 2.0f * val * val * val;
        } else {
            out[idx] = 0.0f;
        }
    }
}

cusignal::core::DeviceArray<float> parzen(int M, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("parzen requires M >= 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)M});
    if (M == 0) {
        return out;
    }
    int blockSize = 256;
    parzen_kernel<<<(M + blockSize - 1) / blockSize, blockSize>>>(out.data(), M, sym);
    cudaDeviceSynchronize();
    return out;
}

__global__ void triang_kernel(float* out, int M, bool sym) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M) {
        if (M == 1) { out[idx] = 1.0f; return; }
        float N_form = sym ? (M - 1.0f) : (float)M;
        // 严格对齐 SciPy 三角窗的 L 跨度逻辑
        float L = sym ? ((M % 2 == 1) ? (M + 1.0f) : (float)M) 
                      : ((M % 2 == 1) ? (float)M : (M + 1.0f));
        float n = idx - N_form / 2.0f;
        out[idx] = 1.0f - fabsf(2.0f * n / L);
    }
}

cusignal::core::DeviceArray<float> triang(int M, bool sym) {
    if (M < 0) {
        throw std::invalid_argument("triang requires M >= 0");
    }
    cusignal::core::DeviceArray<float> out(std::vector<size_t>{(size_t)M});
    if (M == 0) {
        return out;
    }
    int blockSize = 256;
    triang_kernel<<<(M + blockSize - 1) / blockSize, blockSize>>>(out.data(), M, sym);
    cudaDeviceSynchronize();
    return out;
}

} // namespace windows
} // namespace gpu
} // namespace cusignal
