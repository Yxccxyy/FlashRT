#pragma once
#include "encoder_norm_math_950.h"

namespace encoder_norm {
// Assign whole rows to each Vector core. Ping-pong BF16 buffers and reuse
// the FP32 scratch on the Vector pipeline. No residual or rstd output.
__aicore__ inline void run(GM_ADDR input, GM_ADDR gamma, GM_ADDR output, int rows, int blocks) {
    const int id = GetBlockIdx(), begin = rows * id / blocks, end = rows * (id + 1) / blocks;
    GlobalTensor<bfloat16_t> x, g, y;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    g.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, 4 * elems);
    LocalTensor<bfloat16_t> scale(TPosition::VECCALC, 8 * elems, width);
    LocalTensor<float> tmp(TPosition::VECCALC, 8 * elems + 2 * width, elems);
    LocalTensor<float> sums(TPosition::VECCALC, 12 * elems + 2 * width, batch * lanes);
    DataCopy(scale, g, width);
    for (int i = 0; i < 2; ++i) SetFlag<HardEvent::MTE3_MTE2>(i);
    for (int row = begin; row < end; row += batch) {
        const int slot = ((row - begin) / batch) & 1;
        const uint16_t n = end - row < batch ? end - row : batch;
        auto a = buf[slot * 2 * elems];
        auto b = a[elems];
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(a, x[row * width], n * width);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto values = (__ubuf__ float*)tmp.GetPhyAddr();
        auto partial = (__ubuf__ float*)sums.GetPhyAddr();
        square<false>(nullptr, (__ubuf__ bfloat16_t*)a.GetPhyAddr(), nullptr, values, partial, n);
        normalize(values, partial, (__ubuf__ bfloat16_t*)scale.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)b.GetPhyAddr(), n);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(y[row * width], b, n * width);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::MTE3_MTE2>(i);
}

}  // namespace encoder_norm
