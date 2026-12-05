// Shared L1 to L0 panel load for the 950DT action expert.
#pragma once
#include "kernel_operator.h"

namespace action_mm {
using namespace AscendC;

template<int Rows, int K>
__aicore__ inline void load(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, int offset) {
    LoadData2DParamsV2 p{};
    p.kStartPosition = offset / 16;
    p.mStep = Rows / 16;
    p.kStep = K / 16;
    p.srcStride = Rows / 16;
    p.dstStride = Rows / 16;
    LoadData(dst, src, p);
}
}  // namespace action_mm
