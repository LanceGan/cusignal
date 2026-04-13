#pragma once
#include "cusignal/core/complex.h"
#include "cusignal/core/device_array.h"
#include <tuple>
#include <string>
#include <variant>

namespace cusignal {
namespace gpu {
namespace spectral {

using SpectrogramData = std::variant<
    cusignal::core::DeviceArray<float>,
    cusignal::core::DeviceArray<cusignal::core::Complex64>>;

// 1. spectrogram (时频分析 / 声谱图)
std::tuple<
    cusignal::core::DeviceArray<float>, // freqs
    cusignal::core::DeviceArray<float>, // time
    SpectrogramData
>
spectrogram(
    const cusignal::core::DeviceArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "tukey",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& mode = "psd");

// 2. stft (短时傅里叶变换)
std::tuple<
    cusignal::core::DeviceArray<float>, // freqs
    cusignal::core::DeviceArray<float>, // time
    cusignal::core::DeviceArray<cusignal::core::Complex64> // Zxx (复数频域序列)
>
stft(
    const cusignal::core::DeviceArray<float>& x,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = 256,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "false",
    bool return_onesided = true,
    const std::string& boundary = "zeros",
    bool padded = true,
    int axis = -1);

// 3. csd (交叉功率谱密度)
std::tuple<
    cusignal::core::DeviceArray<float>, // freqs
    cusignal::core::DeviceArray<cusignal::core::Complex64> // Pxy (交叉复数谱)
>
csd(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& y,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    const std::string& detrend = "constant",
    bool return_onesided = true,
    const std::string& scaling = "density",
    int axis = -1,
    const std::string& average = "mean");

// 4. istft (逆短时傅里叶变换)
std::tuple<
    cusignal::core::DeviceArray<float>, // time
    cusignal::core::DeviceArray<float>  // x (重构后的时域信号)
>
istft(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& Zxx,
    float fs = 1.0f,
    const std::string& window = "hann",
    int nperseg = -1,
    int noverlap = -1,
    int nfft = -1,
    bool input_onesided = true,
    bool boundary = true,
    int time_axis = -1,
    int freq_axis = -2);

// 5. lombscargle (非均匀采样周期图)
cusignal::core::DeviceArray<float> lombscargle(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& y,
    const cusignal::core::DeviceArray<float>& freqs,
    bool precenter = false,
    bool normalize = false);

// 6. vectorstrength (向量强度/相位同步)
std::tuple<float, float> vectorstrength(
    const cusignal::core::DeviceArray<float>& events, 
    float period);

} // namespace spectral
} // namespace gpu
} // namespace cusignal
