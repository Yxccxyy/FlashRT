#pragma once
#include "kernel_operator.h"

namespace encoder_gu {
// Schedule neighboring cores on the same weight panel for up to six row
// tiles. Both engines must use the same permutation, including the tail.
__aicore__ inline int tile_id(int task, int tiles) {
    constexpr int group = 6;
    constexpr int columns = 64;
    const int base = task / (group * columns) * (group * columns);
    const int left = (tiles - base) / columns;
    const int rows = left < group ? left : group;
    const int local = task - base;
    return base + local % rows * columns + local / rows;
}
}  // namespace encoder_gu
