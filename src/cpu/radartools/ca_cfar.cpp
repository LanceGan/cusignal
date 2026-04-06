#include "cusignal/cpu/radartools_cpu.h"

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

std::tuple<cusignal::core::HostArray<float>, cusignal::core::HostArray<uint8_t>>
ca_cfar(
    const cusignal::core::HostArray<float>& x,
    std::pair<int, int> guard_cells,
    std::pair<int, int> reference_cells,
    float pfa) {
    if (x.shape().size() != 2) {
        throw std::invalid_argument("Input 'x' must be a 2D array.");
    }

    const int rows = static_cast<int>(x.shape()[0]);
    const int cols = static_cast<int>(x.shape()[1]);
    const int guard_x = guard_cells.first;
    const int guard_y = guard_cells.second;
    const int ref_x = reference_cells.first;
    const int ref_y = reference_cells.second;

    const int valid_rows = rows - 2 * guard_x - 2 * ref_x;
    const int valid_cols = cols - 2 * guard_y - 2 * ref_y;
    if (valid_rows <= 0 || valid_cols <= 0) {
        throw std::invalid_argument("Array dimensions are too small for given guard/reference cells.");
    }

    cusignal::core::HostArray<float> threshold(x.shape());
    cusignal::core::HostArray<uint8_t> mask(x.shape());
    for (int index = 0; index < rows * cols; ++index) {
        threshold[index] = 1e30f;
        mask[index] = 0;
    }

    const int training_count =
        2 * ref_x * (2 * ref_y + 2 * guard_y + 1) +
        2 * (2 * guard_x + 1) * ref_y;
    const float alpha = cfar_alpha(pfa, training_count);

    for (int row = ref_x + guard_x; row < rows - ref_x - guard_x; ++row) {
        for (int col = ref_y + guard_y; col < cols - ref_y - guard_y; ++col) {
            float sum = 0.0f;
            for (int dx = -(ref_x + guard_x); dx <= ref_x + guard_x; ++dx) {
                for (int dy = -(ref_y + guard_y); dy <= ref_y + guard_y; ++dy) {
                    const bool in_guard =
                        std::abs(dx) <= guard_x && std::abs(dy) <= guard_y;
                    if (in_guard) {
                        continue;
                    }
                    const int rr = row + dx;
                    const int cc = col + dy;
                    sum += x[rr * cols + cc];
                }
            }

            const int index = row * cols + col;
            threshold[index] = (sum / training_count) * alpha;
            mask[index] = x[index] > threshold[index] ? 1 : 0;
        }
    }

    return std::make_tuple(std::move(threshold), std::move(mask));
}

}  // namespace radartools
}  // namespace cpu
}  // namespace cusignal
