#include "kernels/action_gu_950.h"

// Historical full-input, two-slot schedule for the original sweep.
namespace action_gu {
namespace cube {
template<bool Reuse, int panel>
__aicore__ inline void fetch(LocalTensor<bfloat16_t> b1, GlobalTensor<bfloat16_t> w, int i) {
    constexpr int panels = depth / panel;
    const int slot = i & 1;
    const int id = Reuse ? (i % 2) * panels + i / 2 : i;
    if (i >= 2) WaitFlag<HardEvent::MTE1_MTE2>(slot);
    DataCopy(b1[slot * n * panel], w[id * n * panel], n * panel);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}
}  // namespace cube

template<bool Reuse, int panel>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed) {
    using namespace cube;
    constexpr int rows = 50, m = 64;
    static_assert(panel == 256 || panel == 512);
    constexpr int panels = depth / panel;
    GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed + GetBlockIdx() * 2 * depth * n);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, m * depth);
    LocalTensor<bfloat16_t> b1(TPosition::B1, m * depth * sizeof(bfloat16_t), 2 * n * panel);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, m * panel);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * inner);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * m * n);

    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = depth;
    p.srcDValue = depth;
    p.dstNzC0Stride = m;
    p.dstNzNStride = 1;
    DataCopy(a1, x, p);
    fetch<Reuse, panel>(b1, w, 0);
#pragma unroll
    for (int i = 0; i < 2 * panels; ++i) {
        // Sequential completes Gate earlier. Interleaving reuses each
        // L0A panel for both products, with separate FP32 accumulators.
        const int slot = i & 1;
        const int part = Reuse ? slot : i / panels;
        const int k = (Reuse ? i / 2 : i % panels) * panel;
        if (i + 1 < 2 * panels) fetch<Reuse, panel>(b1, w, i + 1);
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        auto acc = c[part * m * n];
#pragma unroll
        for (int t = 0; t < panel / inner; ++t) {
            auto a = a2[t * m * inner];
            const int buf = t & 1;
            auto b = b2[buf * n * inner];
            if (i || t >= 2) WaitFlag<HardEvent::M_MTE1>(buf);
            if (!Reuse || !part) action_mm::load<m, inner>(a, a1, k + t * inner);
            action_mm::load<n, inner>(b, b1[slot * n * panel], t * inner);
            SetFlag<HardEvent::MTE1_M>(buf);
            WaitFlag<HardEvent::MTE1_M>(buf);
            MmadParams mm{};
            mm.m = m;
            mm.n = n;
            mm.k = inner;
            mm.cmatrixInitVal = k == 0 && t == 0;
            Mmad(acc, a, b, mm);
            if (i + 1 < 2 * panels || t + 2 < panel / inner) SetFlag<HardEvent::M_MTE1>(buf);
        }
        if (i + 2 < 2 * panels) SetFlag<HardEvent::MTE1_MTE2>(slot);
        if (k + panel == depth) {
            SetFlag<HardEvent::M_FIX>(part);
            WaitFlag<HardEvent::M_FIX>(part);
            publish(acc, part);
        }
    }
}
}  // namespace action_gu

namespace action_gu {
template<bool Early, bool Reuse, int Panel>
__global__ __aicore__ void initial_gu_950(GM_ADDR x, GM_ADDR w, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        project<Reuse, Panel>(x, w);
    }
    if ASCEND_IS_AIV {
        consume<Early>(out);
    }
}
}  // namespace action_gu

extern "C" int flashrt_action_gu(void* stream, uint8_t* x, uint8_t* w, uint8_t* out,
                                 int early, int reuse) {
    if (!x || !w || !out || (early != 0 && early != 1) || (reuse != 0 && reuse != 1)) return 1;
#define LAUNCH(E, R) action_gu::initial_gu_950<E, R, BENCH_PANEL><<<32, nullptr, stream>>>(x, w, out)
    if (early) {
        if (reuse) { LAUNCH(true, true); }
        else       { LAUNCH(true, false); }
    } else {
        if (reuse) { LAUNCH(false, true); }
        else       { LAUNCH(false, false); }
    }
#undef LAUNCH
    return 0;
}
