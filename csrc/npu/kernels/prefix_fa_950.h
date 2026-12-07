#pragma once

#include "action_fa_cube_950.h"
#include "prefix_fa_vec_950.h"

namespace prefix_fa {
using namespace AscendC;
using namespace action_fa::fa_cube;
// Flatten the eight query heads sharing K/V. Each of the 32 Cube
// cores processes one or two 96-row blocks, without splitting a KV sum.
constexpr int M = 96, N = 128, cores = 32;
static_assert(513 * 8 >= cores * M && 768 * 8 <= 2 * cores * M);

// A vector reads 64 FP32 lanes for 48 queries. Pad each score slot
// so its final load cannot overlap a concurrent FIX write.
constexpr int scoreStride = M / 2 * N + 64;

template<int Panels>
__aicore__ inline int panel_rows(int length, int t) {
    // At L=666 the last 26 keys fit in one 32-key reduction group.
    return length - (t % Panels) * N <= 32 ? 32 : N;
}

template<int Panels>
__aicore__ inline void stage(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                             int length, int t, int base) {
    const int pos = t % Panels;
    const int event = base + (t & 1);
    if (t >= 2) WaitFlag<HardEvent::MTE1_MTE2>(event);
    fetch<N>(dst[(t & 1) * N * D], src[pos * N * D],
             pos == Panels - 1 ? length - pos * N : N, event);
}

template<int Cols, bool Transpose>
__aicore__ inline void load_panel(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, int rows) {
    LoadData2DParamsV2 p{};
    p.mStep = rows / 16;
    p.kStep = Cols / 16;
    p.srcStride = N / 16;
    p.dstStride = Transpose ? Cols / 16 : rows / 16;
    p.ifTranspose = Transpose;
    LoadData(dst, src, p);
}

// QK uses K @ Q.T so each Vector lane follows one query across keys.
// Split D in two to fit L0A/B. PV splits output columns instead.
// L0C alternates on every product, while K/V and UB slots alternate
// on KV panels. FIX sends half the query rows to each paired Vector.
template<bool PV>
__aicore__ inline void product_dn(LocalTensor<bfloat16_t> p, LocalTensor<bfloat16_t> q,
                                 LocalTensor<bfloat16_t> panel, int tile, int tiles, int step, int rows) {
    constexpr int chunk = N * N;
    const int slot = tile & 1;
    const int event = (PV ? 2 : 0) + slot;
    const int bank = step & 1;
    LocalTensor<float> c(TPosition::CO1, bank * M * D * 4, M * D);
    if constexpr (PV) {
        CrossCoreWaitFlag<4, PIPE_MTE1>(2 + slot);
        CrossCoreWaitFlag<4, PIPE_MTE1>(18 + slot);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(event);
    if (step >= 2) WaitFlag<HardEvent::FIX_M>(bank);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        LocalTensor<bfloat16_t> a(TPosition::A2, i * chunk * 2, chunk);
        LocalTensor<bfloat16_t> b(TPosition::B2, i * chunk * 2, chunk);
        WaitFlag<HardEvent::M_MTE1>(i);
        if constexpr (PV) {
            load_panel<M, true>(a, p, rows);
            load_panel<N, true>(b, panel[i * chunk], rows);
        } else {
            load_panel<N, false>(a, panel[i * chunk], rows);
            load<M, N>(b, q[i * M * N]);
        }
        if (i == 1 && tile + 2 < tiles) SetFlag<HardEvent::MTE1_MTE2>(event);
        SetFlag<HardEvent::MTE1_M>(i);
        WaitFlag<HardEvent::MTE1_M>(i);
        MmadParams mm{};
        mm.m = PV ? M : rows;
        mm.n = PV ? N : M;
        mm.k = PV ? rows : N;
        mm.cmatrixInitVal = PV || i == 0;
        Mmad(c[PV ? i * M * N : 0], a, b, mm);
        SetFlag<HardEvent::M_MTE1>(i);
    }
    SetFlag<HardEvent::M_FIX>(bank);
    WaitFlag<HardEvent::M_FIX>(bank);
    if constexpr (PV) {
        if (tile >= 2) {
            CrossCoreWaitFlag<4, PIPE_FIX>(6 + slot);
            CrossCoreWaitFlag<4, PIPE_FIX>(22 + slot);
        }
        publish<M, D>(c, 2 * scoreStride + slot * M / 2 * D, 4 + slot);
    } else {
        LocalTensor<float> ub(TPosition::VECCALC, slot * scoreStride * 4, M / 2 * N);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.nSize = M;
        f.mSize = f.srcStride = rows;
        f.dstStride = M / 2;
        f.dualDstCtl = 2;
        f.params.ndNum = 1;
        Fixpipe<float, float, toUb>(ub, c, f);
        CrossCoreSetFlag<4, PIPE_FIX>(slot);
        CrossCoreSetFlag<4, PIPE_FIX>(16 + slot);
    }
    if (step + 2 < 2 * tiles) SetFlag<HardEvent::FIX_M>(bank);
}

template<int Panels>
__aicore__ inline void cube_dn(GM_ADDR q, GM_ADDR k, GM_ADDR v, int capacity, int length) {
    const int row = GetBlockIdx() * M;
    const int live = capacity * 8 - row;
    const int groups = row + cores * M < capacity * 8 ? 2 : 1;
    const int tiles = groups * Panels;
    GlobalTensor<bfloat16_t> query, keys, values;
    query.SetGlobalBuffer((__gm__ bfloat16_t*)q + row * D);
    keys.SetGlobalBuffer((__gm__ bfloat16_t*)k);
    values.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    constexpr int ps = 2 * M * N, panel = N * D;
    LocalTensor<bfloat16_t> p1(TPosition::A1, 0, ps);
    LocalTensor<bfloat16_t> q1(TPosition::B1, ps * 2, 2 * M * D);
    LocalTensor<bfloat16_t> k1(TPosition::A1, (ps + 2 * M * D) * 2, 2 * panel);
    LocalTensor<bfloat16_t> v1(TPosition::B1, (ps + 2 * M * D + 2 * panel) * 2, 2 * panel);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    fetch<M>(q1, query, live < M ? live : M, 4);
    stage<Panels>(k1, keys, length, 0, 0);
    stage<Panels>(k1, keys, length, 1, 0);
    stage<Panels>(v1, values, length, 0, 2);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    if (groups == 2) {
        int remain = live - cores * M;
        fetch<M>(q1[M * D], query[cores * M * D], remain < M ? remain : M, 5);
    }
    // Keep the pipeline running across the query boundary. QK for
    // the next query block can start while the previous PV finishes.
    int step = 0;
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            if (t == Panels) WaitFlag<HardEvent::MTE2_MTE1>(5);
            product_dn<false>(p1, q1[(t / Panels) * M * D], k1[(t & 1) * panel], t, tiles, step++,
                              panel_rows<Panels>(length, t));
            if (t + 2 < tiles) stage<Panels>(k1, keys, length, t + 2, 0);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            product_dn<true>(p1[slot * M * N], q1, v1[slot * panel], t - 1, tiles, step++,
                             panel_rows<Panels>(length, t - 1));
        }
        if (t + 1 < tiles) stage<Panels>(v1, values, length, t + 1, 2);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

constexpr SyncAllConfig writers = {PIPE_MTE3, PIPE_MTE3};

template<int Panels, bool Overlap = false>
__aicore__ inline void vector_dn(GM_ADDR out, int capacity, int length) {
    constexpr int R = M / 2, scores = 2 * scoreStride, values = M * D, stateSize = 192;
    LocalTensor<float> qk(TPosition::VECCALC, 0, scores);
    LocalTensor<float> pv(TPosition::VECCALC, scores * 4, values);
    LocalTensor<float> state(TPosition::VECCALC, (scores + values) * 4, 2 * stateSize);
    constexpr int accOffset = scores + values + 2 * stateSize;
    LocalTensor<float> acc(TPosition::VECCALC, accOffset * 4, R * D);
    LocalTensor<bfloat16_t> prob(TPosition::VECCALC, (accOffset + R * D) * 4, M * N);
    constexpr int resultOffset = (accOffset + R * D) * 4 + M * N * 2;
    static_assert(resultOffset + R * D * 2 <= 248 * 1024);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, resultOffset, R * D);
    const int row = GetBlockIdx() / 2 * M;
    LocalTensor<bfloat16_t> l1(TPosition::A1, 0, 2 * M * N);
    const int groups = row + cores * M < capacity * 8 ? 2 : 1;
    const int tiles = groups * Panels;
    const int half = GetSubBlockIdx() * R * N;
    // Use global tile parity even for five panels per query block.
    // Reset the softmax and accumulator only on the first panel.
    auto base = (__ubuf__ float*)state.GetPhyAddr();
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            int slot = t & 1;
            auto p = prob[slot * R * N];
            auto x = (__ubuf__ float*)qk.GetPhyAddr() + slot * scoreStride;
            auto y = (__ubuf__ bfloat16_t*)p.GetPhyAddr();
            auto cur = base + slot * stateSize;
            auto prev = base + (1 - slot) * stateSize;
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            if (t % Panels == Panels - 1) mask_rows<R>(x, length - (Panels - 1) * N);
            PipeBarrier<PIPE_V>();
            const bool small = panel_rows<Panels>(length, t) == 32;
            if (small) softmax<R, 256, false, 1>(x, cur, prev, y);
            else if (t % Panels == 0) softmax<R, 256, true>(x, cur, prev, y);
            else softmax<R, 256, false>(x, cur, prev, y);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            if (small) DataCopy(l1[slot * M * N + half], p, DataCopyParams{R / 16, 32, N - 32, N - 32});
            else DataCopy(l1[slot * M * N + half], p, R * N);
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + slot);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            auto x = (__ubuf__ float*)pv.GetPhyAddr() + slot * R * D;
            auto a = (__ubuf__ float*)acc.GetPhyAddr();
            auto y = (__ubuf__ bfloat16_t*)result.GetPhyAddr();
            auto cur = base + slot * stateSize;
            CrossCoreWaitFlag<4, PIPE_V>(4 + slot);
            PipeBarrier<PIPE_V>();
            // The first output DMA must finish before result is overwritten.
            if (t == 2 * Panels) WaitFlag<HardEvent::MTE3_V>(2);
            if (t % Panels == 1) update<R, true, false>(x, a, cur, y);
            else if (t % Panels == 0) update<R, false, true>(x, a, cur, y);
            else update<R, false, false>(x, a, cur, y);
            if (t + 1 < tiles) CrossCoreSetFlag<4, PIPE_V>(6 + slot);
            if (t % Panels == 0) {
                int first = row + (t / Panels - 1) * cores * M + GetSubBlockIdx() * R;
                int count = capacity * 8 - first;
                if (count > 0) {
                    GlobalTensor<bfloat16_t> dst;
                    dst.SetGlobalBuffer((__gm__ bfloat16_t*)out + first * D);
                    SetFlag<HardEvent::V_MTE3>(2);
                    WaitFlag<HardEvent::V_MTE3>(2);
                    DataCopy(dst, result, (count < R ? count : R) * D);
                }
                if constexpr (Overlap) {
                    // All first blocks cover 384 complete tokens. At most 24
                    // second blocks are needed, so release the last eight
                    // groups to start O on this already published prefix.
                    if (t == Panels) {
                        SyncAll<true, writers>();
                        if (GetBlockIdx() / 2 >= 24) CrossCoreSetFlag<4, PIPE_MTE3>(8);
                    }
                }
                if (t < tiles) SetFlag<HardEvent::MTE3_V>(2);
            }
        }
    }
}

// The query layout, output strides and FA/O synchronization follow the
// captured capacity. Only the K/V loop and its final softmax mask follow
// the live prefix. This skips whole padded panels and retains exactly the
// reduction order of the unpadded graph, even across the 640-row boundary.
template<int Panels, bool Overlap>
__aicore__ inline void run(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out,
                           int capacity, int length) {
    if ASCEND_IS_AIC { cube_dn<Panels>(q, k, v, capacity, length); }
    if ASCEND_IS_AIV { vector_dn<Panels, Overlap>(out, capacity, length); }
}

// Panels == 0 selects the replay-time length supplied by the fixed bucket.
// Exact graphs specialize the panel count and never read a length tensor.
template<int Panels, bool Overlap = false>
__aicore__ inline void attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out,
                                 int capacity, GM_ADDR valid) {
    if constexpr (Panels != 0) {
        run<Panels, Overlap>(q, k, v, out, capacity, capacity);
    } else {
        GlobalTensor<int32_t> live;
        live.SetGlobalBuffer((__gm__ int32_t*)valid, 1);
        const int rows = live.GetValue(0);
        // The frontend supplies 512 image tokens and at least one text
        // token. Bound the DMA length even for a malformed external caller.
        const int length = rows < 513 ? 513 : (rows > capacity ? capacity : rows);
        if (length > 640) run<6, Overlap>(q, k, v, out, capacity, length);
        else run<5, Overlap>(q, k, v, out, capacity, length);
    }
}
}  // namespace prefix_fa
