#include "cusignal/radartools_cpu.h"

#include <cmath>
#include <stdexcept>

namespace cusignal {
namespace cpu {
namespace radartools {

float cfar_alpha(float pfa, int n) {
    return n * (std::pow(pfa, -1.0f / n) - 1.0f);
}

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    int num_guard_cells,
    int num_train_cells,
    float pfa) {
    if (x.shape().size() != 1) {
        throw std::invalid_argument("Input 'x' must be a 1D array.");
    }

    const int size = static_cast<int>(x.size());
    const int margin = num_guard_cells + num_train_cells;
    const int train_count = 2 * num_train_cells;
    const float alpha = cfar_alpha(pfa, train_count);

    cusignal::core::HostArray<float> threshold(std::vector<size_t>{static_cast<size_t>(size)});
    cusignal::core::HostArray<uint8_t> mask(std::vector<size_t>{static_cast<size_t>(size)});

    for (int index = 0; index < size; ++index) {
        if (index < margin || index >= size - margin) {
            threshold[index] = 1e30f;
            mask[index] = 0;
            continue;
        }

        float sum = 0.0f;
        for (int offset = 1; offset <= num_train_cells; ++offset) {
            sum += x[index - num_guard_cells - offset];
            sum += x[index + num_guard_cells + offset];
        }

        threshold[index] = (sum / train_count) * alpha;
        mask[index] = x[index] > threshold[index] ? 1 : 0;
    }

    return std::make_tuple(std::move(threshold), std::move(mask));
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
