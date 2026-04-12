#pragma once

#include <string>
#include <vector>

#include "cusignal/core/host_array.h"

namespace cusignal {
namespace cpu {
namespace filter_design {

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin(
    int numtaps,
    const std::vector<float>& cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width = -1.0f,
    const std::string& window = "hamming",
    bool pass_zero = true,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const std::string& pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin(
    int numtaps,
    float cutoff,
    float width,
    const std::string& window,
    const char* pass_zero,
    bool scale = true,
    float nyq = -1.0f,
    float fs = -1.0f);

cusignal::core::HostArray<float> firwin2(
    int numtaps,
    const std::vector<float>& freq,
    const std::vector<float>& gain,
    int nfreqs = -1,
    const std::string& window = "hamming",
    float nyq = -1.0f,
    bool antisymmetric = false,
    float fs = -1.0f);

}  // namespace filter_design
}  // namespace cpu
}  // namespace cusignal
