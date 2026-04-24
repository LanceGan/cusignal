#pragma once
#include "cusignal/core/device_array.h"
#include "cusignal/core/complex.h"
#include <string>
#include <utility> // 用于 std::pair

namespace cusignal {
namespace gpu {
namespace filtering {

// ==========================================
// 1. firfilter (1D FIR 滤波器)
// 对齐 cusignal 常用接口: firfilter(b, x, axis=-1, zi=None)
// ==========================================

// 版本 A：无 zi 状态 (返回单个数组)
cusignal::core::DeviceArray<float> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);

cusignal::core::DeviceArray<float> firfilter2(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);

// 版本 B：带 zi 状态 (返回 pair <out, zf>)
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> firfilter(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis = -1);

cusignal::core::DeviceArray<float> lfilter_zi(
    const cusignal::core::DeviceArray<float>& b,
    const cusignal::core::DeviceArray<float>& a);

// ==========================================
// 2. hilbert (希尔伯特变换)
// 对齐 cusignal 常用接口: hilbert(x, N=None, axis=-1)
// ==========================================
cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert(
    const cusignal::core::DeviceArray<float>& x,
    int N = -1, // 使用 -1 代替 Python 中的 None
    int axis = -1);

cusignal::core::DeviceArray<cusignal::core::Complex64> hilbert2(
    const cusignal::core::DeviceArray<float>& x,
    int N0 = -1,
    int N1 = -1);

// ------------------------------------------
// 3. freq_shift (频率移位)
// 对齐 cusignal 常用接口: freq_shift(x, freq, fs)
// ------------------------------------------
cusignal::core::DeviceArray<cusignal::core::Complex64> freq_shift(
    const cusignal::core::DeviceArray<float>& x,
    float freq,
    float fs);

cusignal::core::DeviceArray<cusignal::core::Complex64> freq_shift(
    const cusignal::core::DeviceArray<cusignal::core::Complex64>& x,
    float freq,
    float fs);

// ------------------------------------------
// 4. detrend (去趋势项)
// 对齐 cusignal 常用接口: detrend(data, axis=-1, type="linear", bp=0, overwrite_data=False)
// ------------------------------------------
cusignal::core::DeviceArray<float> detrend(
    const cusignal::core::DeviceArray<float>& data,
    int axis = -1,
    const std::string& type = "linear",
    int bp = 0,
    bool overwrite_data = false);

// ------------------------------------------
// 5. wiener (维纳滤波器)
// 对齐 cusignal 常用接口: wiener(im, mysize=None, noise=None)
// 注意：Python 原生中的 mysize 默认是 3
// ------------------------------------------
cusignal::core::DeviceArray<float> wiener(
    const cusignal::core::DeviceArray<float>& im,
    int mysize = 3, 
    float noise = -1.0f); // -1.0f 标志表示 None，需要内部自动估计噪声

// ------------------------------------------
// 6. resample (基于 FFT 的重采样)
// 对齐 cusignal 常用接口: resample(x, num, t=None, axis=0, window=None, domain="time")
// 由于 C++ 返回类型限制，我们重载有无时间序列 `t` 的版本
// ------------------------------------------

// 版本 A：不带有时间序列 t 
cusignal::core::DeviceArray<float> resample(
    const cusignal::core::DeviceArray<float>& x,
    int num,
    int axis = 0,
    const std::string& window = "", // 空字符串代表 None
    const std::string& domain = "time");

// 版本 B：带有时间序列 t (返回信号 y 和新的时间序列 new_t)
std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> resample(
    const cusignal::core::DeviceArray<float>& x,
    int num,
    const cusignal::core::DeviceArray<float>& t,
    int axis = 0,
    const std::string& window = "",
    const std::string& domain = "time");

cusignal::core::DeviceArray<float> upfirdn(
    const cusignal::core::DeviceArray<float>& h,
    const cusignal::core::DeviceArray<float>& x,
    int up = 1,
    int down = 1,
    int axis = -1,
    const std::string& mode = "constant",
    float cval = 0.0f);

cusignal::core::DeviceArray<float> resample_poly(
    const cusignal::core::DeviceArray<float>& x,
    int up,
    int down,
    int axis = 0,
    const std::string& window = "kaiser:5.0",
    const std::string& padtype = "constant",
    float cval = 0.0f);

cusignal::core::DeviceArray<float> decimate(
    const cusignal::core::DeviceArray<float>& x,
    int q,
    int n = -1,
    const std::string& ftype = "iir",
    int axis = -1,
    bool zero_phase = true);

cusignal::core::DeviceArray<float> sosfilt(
    const cusignal::core::DeviceArray<float>& sos,
    const cusignal::core::DeviceArray<float>& x,
    int axis = -1);

std::pair<cusignal::core::DeviceArray<float>, cusignal::core::DeviceArray<float>> sosfilt(
    const cusignal::core::DeviceArray<float>& sos,
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& zi,
    int axis = -1);

cusignal::core::DeviceArray<cusignal::core::Complex64> channelize_poly(
    const cusignal::core::DeviceArray<float>& x,
    const cusignal::core::DeviceArray<float>& h,
    int n_chans);

} // namespace filtering
} // namespace gpu
} // namespace cusignal
