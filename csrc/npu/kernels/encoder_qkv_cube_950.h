// Ascend 950DT Cube producer for the Pi0.5 observation QKV projection.
#pragma once

#include "kernel_operator.h"

namespace encoder_qkv {
namespace cube {
using namespace AscendC;

constexpr int width = 2048;
constexpr int heads = 10;
constexpr int n = 256;
constexpr int l1K = 256;
constexpr int l0K = 64;
constexpr FixpipeConfig rowMajorUb = {CO2Layout::ROW_MAJOR, true};

// Convert activation rows to NZ. Weights already have this layout in GM.
template<int Rows>
__aicore__ inline void panel(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                             int valid) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = valid;
    p.dValue = l1K;
    p.srcDValue = width;
    p.dstNzC0Stride = Rows;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}

template<int Rows>
__aicore__ inline void load(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                            int k) {
    LoadData2DParamsV2 p{};
    p.kStartPosition = k / 16;
    p.mStep = Rows / 16;
    p.kStep = l0K / 16;
    p.srcStride = Rows / 16;
    p.dstStride = Rows / 16;
    p.ifTranspose = false;
    LoadData(dst, src, p);
}

// Mode 4 exposes each paired AIV separately on the Cube side.
__aicore__ inline void wait_free(int slot) {
    CrossCoreWaitFlag<4, PIPE_FIX>(2 + slot);
    CrossCoreWaitFlag<4, PIPE_FIX>(16 + 2 + slot);
}

template<int M>
__aicore__ inline void publish(LocalTensor<float> acc, int slot) {
    constexpr int halfElements = M / 2 * n;
    LocalTensor<bfloat16_t> ub(TPosition::VECCALC,
                               slot * halfElements * sizeof(bfloat16_t), halfElements);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.nSize = n;
    p.mSize = M / 2;
    p.srcStride = M;
    p.dstStride = n;
    p.quantPre = QuantMode_t::F322BF16;
    // On 3510 dual destination forbids F322BF16. Send each half to
    // its own AIV, preserving the BF16 rounding before rotary math.
    p.dualDstCtl = 0;
    p.params.ndNum = 1;
    Fixpipe<bfloat16_t, float, rowMajorUb>(ub, acc, p);
    p.subBlockId = true;
    Fixpipe<bfloat16_t, float, rowMajorUb>(ub, acc[M / 2 * 16], p);
    CrossCoreSetFlag<4, PIPE_FIX>(slot);
    CrossCoreSetFlag<4, PIPE_FIX>(16 + slot);
}
}  // namespace cube

// Two row tiles of the same head share each weight transfer into L1
// and each load into L0B. Keep the two FP32 outputs in independent L0C
// slots, preserving the original K=64 accumulation order.
template<int M, int K, int S>
__aicore__ inline void paired_cube(GM_ADDR x, GM_ADDR weight, int rows) {
    using namespace AscendC;
    using namespace cube;
    using cube::width;
    constexpr int stride = 2 * M * K;
    static_assert((stride + n * K) * S * 2 <= 512 * 1024);
    static_assert(M * l0K * 4 * 2 <= 64 * 1024);
    const int id = GetBlockIdx();
    const int row = id / heads * M;
    const int last = row + 3 * M;
    GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)weight + id % heads * n * width);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, S * stride);
    LocalTensor<bfloat16_t> b1(TPosition::B1, 2 * S * stride, S * n * K);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 4 * M * l0K);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * l0K);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * M * n);
    for (int s = 0; s < S; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    for (int t = 0; t < 2; ++t) SetFlag<HardEvent::M_MTE1>(t);
    for (int next = 0; next < width / K + S - 1; ++next) {
        if (next < width / K) {
            int s = next % S;
            WaitFlag<HardEvent::MTE1_MTE2>(s);
            Nd2NzParams p{};
            p.ndNum = 1;
            p.nValue = M;
            p.dValue = K;
            p.srcDValue = width;
            p.dstNzC0Stride = M;
            p.dstNzNStride = 1;
            DataCopy(a1[s * stride], a[row * width + next * K], p);
            p.nValue = rows - last < M ? rows - last : M;
            DataCopy(a1[s * stride + M * K], a[last * width + next * K], p);
            DataCopy(b1[s * n * K], b[next * n * K], n * K);
            SetFlag<HardEvent::MTE2_MTE1>(s);
        }
        int i = next - (S - 1);
        if (i < 0) continue;
        int s = i % S;
        WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
        for (int j = 0; j < K; j += l0K) {
            int t = ((i * K + j) / l0K) & 1;
            auto bl = b2[t * n * l0K];
            WaitFlag<HardEvent::M_MTE1>(t);
            load<n>(bl, b1[s * n * K], j);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                auto al = a2[(2 * t + part) * M * l0K];
                load<M>(al, a1[s * stride + part * M * K], j);
                SetFlag<HardEvent::MTE1_M>(2 * t + part);
                WaitFlag<HardEvent::MTE1_M>(2 * t + part);
                MmadParams p{};
                p.m = M;
                p.n = n;
                p.k = l0K;
                p.cmatrixInitVal = i == 0 && j == 0;
                Mmad(c[part * M * n], al, bl, p);
                if (i + 1 == width / K && j + l0K == K) {
                    SetFlag<HardEvent::M_FIX>(part);
                    WaitFlag<HardEvent::M_FIX>(part);
                    publish<M>(c[part * M * n], part);
                }
            }
            SetFlag<HardEvent::M_MTE1>(t);
        }
        SetFlag<HardEvent::MTE1_MTE2>(s);
    }
    for (int s = 0; s < S; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
    for (int t = 0; t < 2; ++t) {
        wait_free(t);
        WaitFlag<HardEvent::M_MTE1>(t);
    }
}

template<int M>
__aicore__ inline void run_cube(GM_ADDR x, GM_ADDR weight, int rows, int blocks) {
    using namespace AscendC;
    using namespace cube;
    // With six row tiles and 30 groups, each core owns exactly two tiles
    // of one head. The existing paired Vector schedule remains unchanged.
    if constexpr (M == 112) {
        if (blocks == 30 && rows > 5 * M && rows <= 6 * M) {
            paired_cube<M, 64, 6>(x, weight, rows);
            return;
        }
    }
    static_assert(M > 0 && M <= 128 && M % 16 == 0);
    GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)weight);

    // Separate ping/pong slots in each memory. At M=128 this uses
    // 384 KiB L1, 32 KiB L0A, 64 KiB L0B and 256 KiB L0C.
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, 2 * M * l1K);
    LocalTensor<bfloat16_t> b1(TPosition::B1, 2 * M * l1K * sizeof(bfloat16_t), 2 * n * l1K);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * M * l0K);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * l0K);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * M * n);
    for (int s = 0; s < 2; ++s) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::M_MTE1>(s);
        SetFlag<HardEvent::FIX_M>(s);
    }

    const int tiles = ((rows + M - 1) / M) * heads;
    int step = 0;
    for (int id = GetBlockIdx(); id < tiles; id += blocks, ++step) {
        const int row = id / heads * M;
        const int head = id % heads;
        const int valid = rows - row < M ? rows - row : M;
        const int slot = step & 1;
        auto acc = c[slot * M * n];
        WaitFlag<HardEvent::FIX_M>(slot);
        for (int k = 0; k < width; k += l1K) {
            const int s = (k / l1K) & 1;
            auto ap = a1[s * M * l1K];
            auto bp = b1[s * n * l1K];
            WaitFlag<HardEvent::MTE1_MTE2>(s);
            // Keep a full physical panel on the tail. The independent
            // surplus output rows are discarded by the AIVs.
            panel<M>(ap, a[row * width + k], valid);
            DataCopy(bp, b[head * n * width + k * n], n * l1K);
            SetFlag<HardEvent::MTE2_MTE1>(s);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
            for (int j = 0; j < l1K; j += l0K) {
                const int t = (j / l0K) & 1;
                auto al = a2[t * M * l0K];
                auto bl = b2[t * n * l0K];
                WaitFlag<HardEvent::M_MTE1>(t);
                load<M>(al, ap, j);
                load<n>(bl, bp, j);
                SetFlag<HardEvent::MTE1_M>(t);
                WaitFlag<HardEvent::MTE1_M>(t);
                MmadParams p{};
                p.m = M;
                p.n = n;
                p.k = l0K;
                p.cmatrixInitVal = k == 0 && j == 0;
                Mmad(acc, al, bl, p);
                SetFlag<HardEvent::M_MTE1>(t);
            }
            SetFlag<HardEvent::MTE1_MTE2>(s);
        }
        SetFlag<HardEvent::M_FIX>(slot);
        WaitFlag<HardEvent::M_FIX>(slot);
        if (step >= 2) wait_free(slot);
        publish<M>(acc, slot);
        SetFlag<HardEvent::FIX_M>(slot);
    }
    for (int s = 0; s < 2; ++s) {
        if (s < step) wait_free(s);
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        WaitFlag<HardEvent::M_MTE1>(s);
        WaitFlag<HardEvent::FIX_M>(s);
    }
}

template<int M>
__aicore__ inline void run_cube(GM_ADDR x, GM_ADDR weight, int rows) {
    run_cube<M>(x, weight, rows, AscendC::GetBlockNum());
}
}  // namespace encoder_qkv
