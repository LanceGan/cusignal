#include "cusignal/cpu/waveforms_cpu.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;

template <typename T>
cusignal::core::HostArray<T> to_host_array_1d(const std::vector<T>& values) {
    cusignal::core::HostArray<T> out(std::vector<size_t>{values.size()});
    out.from_host(values);
    return out;
}

}  // namespace

namespace cusignal {
namespace cpu {
namespace waveforms {

cusignal::core::HostArray<float> linspace(float start, float stop, int num, bool endpoint) {
    if (num <= 0) {
        throw std::invalid_argument("linspace requires num > 0");
    }
    std::vector<float> out(static_cast<size_t>(num), start);
    if (num == 1) {
        return to_host_array_1d(out);
    }
    const float step = endpoint ? (stop - start) / static_cast<float>(num - 1)
                                : (stop - start) / static_cast<float>(num);
    for (int i = 0; i < num; ++i) {
        out[static_cast<size_t>(i)] = start + step * i;
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> chirp(
    const cusignal::core::HostArray<float>& t,
    float f0,
    float t1,
    float f1,
    const std::string& method,
    float phi) {
    if (method != "linear") {
        throw std::invalid_argument("Only linear chirp is currently supported.");
    }
    std::vector<float> out(t.size(), 0.0f);
    const float phi_rad = phi * kPi / 180.0f;
    for (size_t i = 0; i < t.size(); ++i) {
        const float time = t[i];
        const float beta = (f1 - f0) / t1;
        const float phase = 2.0f * kPi * (f0 * time + 0.5f * beta * time * time);
        out[i] = std::cos(phase + phi_rad);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> gausspulse(
    const cusignal::core::HostArray<float>& t,
    float fc,
    float bw,
    float bwr) {
    std::vector<float> out(t.size(), 0.0f);
    const float ref = std::pow(10.0f, bwr / 20.0f);
    const float a = -std::pow(kPi * fc * bw, 2.0f) / (4.0f * std::log(ref));
    for (size_t i = 0; i < t.size(); ++i) {
        const float time = t[i];
        out[i] = std::exp(-a * time * time) * std::cos(2.0f * kPi * fc * time);
    }
    return to_host_array_1d(out);
}

cusignal::core::HostArray<float> square(
    const cusignal::core::HostArray<float>& t,
    float duty) {
    std::vector<float> out(t.size(), 0.0f);
    for (size_t i = 0; i < t.size(); ++i) {
        float phase = std::fmod(t[i], 2.0f * kPi);
        if (phase < 0.0f) {
            phase += 2.0f * kPi;
        }
        out[i] = (phase < 2.0f * kPi * duty) ? 1.0f : -1.0f;
    }
    return to_host_array_1d(out);
}

}  // namespace waveforms
}  // namespace cpu
}  // namespace cusignal
