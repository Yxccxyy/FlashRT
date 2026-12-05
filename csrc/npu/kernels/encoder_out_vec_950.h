// Ascend 950DT observation encoder output projection, residual addition and RMSNorm.
#pragma once
#include "kernel_operator.h"

#include "encoder_norm_math_950.h"

namespace encoder_out {
namespace vec {
using namespace encoder_norm;
constexpr SyncAllConfig readers = {PIPE_MTE2, PIPE_MTE2};

}  // namespace vec

__aicore__ inline void consume(GM_ADDR projection, GM_ADDR residual, GM_ADDR gamma,
                               GM_ADDR norm, GM_ADDR updated, int rows) {
    using namespace AscendC;
    using namespace vec;
    using encoder_norm::width;
    using encoder_norm::batch;
    using encoder_norm::lanes;
    using encoder_norm::elems;
    const int id = GetBlockIdx();
    const int start = rows * id / 64, end = rows * (id + 1) / 64;
    GlobalTensor<bfloat16_t> p, r, g, y, u;
    p.SetGlobalBuffer((__gm__ bfloat16_t*)projection);
    r.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    g.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)norm);
    u.SetGlobalBuffer((__gm__ bfloat16_t*)updated);
    // Double-buffer the inputs and outputs. Reuse the FP32 scratch on Vector.
    constexpr int scaleOffset = 16 * elems;
    constexpr int xOffset = scaleOffset + 2 * width;
    constexpr int partialOffset = xOffset + 4 * elems;
    static_assert(partialOffset + batch * lanes * sizeof(float) <= 192 * 1024);
    LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, 8 * elems);
    LocalTensor<bfloat16_t> scale(TPosition::VECCALC, scaleOffset, width);
    LocalTensor<float> x(TPosition::VECCALC, xOffset, elems);
    LocalTensor<float> partial(TPosition::VECCALC, partialOffset, batch * lanes);
    DataCopy(scale, g, width);
    CrossCoreWaitFlag<4, PIPE_MTE2>(0);
    SyncAll<true, readers>();
    for (int slot = 0; slot < 2; ++slot) SetFlag<HardEvent::MTE3_MTE2>(slot);
    for (int row = start; row < end; row += batch) {
        int slot = ((row - start) / batch) & 1;
        uint16_t n = end - row < batch ? end - row : batch;
        auto a = buf[slot * 4 * elems];
        auto b = a[elems];
        auto out = a[2 * elems];
        auto skip = a[3 * elems];
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(a, r[row * width], n * width);
        DataCopy(b, p[row * width], n * width);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        square<true>((__ubuf__ bfloat16_t*)b.GetPhyAddr(), (__ubuf__ bfloat16_t*)a.GetPhyAddr(),
                   (__ubuf__ bfloat16_t*)skip.GetPhyAddr(), (__ubuf__ float*)x.GetPhyAddr(),
                   (__ubuf__ float*)partial.GetPhyAddr(), n);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(u[row * width], skip, n * width);
        normalize((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ bfloat16_t*)out.GetPhyAddr(), n);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(y[row * width], out, n * width);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    for (int slot = 0; slot < 2; ++slot) WaitFlag<HardEvent::MTE3_MTE2>(slot);
}
}  // namespace encoder_out
