#include "action_fa_950.h"
#include "action_fa_buffered_950.h"

extern "C" int flashrt_npu_action_fa(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                     uint8_t* out, int length) {
    if (!q || !k || !v || !out || length < 641 || length > 768) return 1;
    action_fa::action_fa_950<32, 128><<<13, nullptr, stream>>>(q, k, v, out, length);
    return 0;
}

namespace action_fa {
__global__ __aicore__ void action_fa_950_padded(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                                GM_ADDR out, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        const int first = AscendC::GetBlockIdx() * 32;
        buffered::cube<32, 3>(q, k, v, first, first == 384 ? 16 : 32);
    }
    if ASCEND_IS_AIV { run_vec<32, 128>(out, length); }
}
}  // namespace action_fa

// Only for owned 768-row KV caches with zero tails. The vector mask
// still excludes every row beyond the live length from normalization.
extern "C" int flashrt_npu_action_fa_padded(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                            uint8_t* out, int length) {
    if (!q || !k || !v || !out || length < 641 || length > 768) return 1;
    action_fa::action_fa_950_padded<<<13, nullptr, stream>>>(q, k, v, out, length);
    return 0;
}

namespace action_fa {
__global__ __aicore__ void action_fa_950_padded_valid(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length, GM_ADDR valid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    // This specialization serves two 256-token image streams. Read the
    // graph-owned scalar on both sides so the five/six panel handshakes agree.
    GlobalTensor<int32_t> rows;
    rows.SetGlobalBuffer((__gm__ int32_t*)valid);
    const int prefix = rows.GetValue(0);
    if (prefix < 512 || prefix > length - 50) return;
    if ASCEND_IS_AIC {
        const int first = GetBlockIdx() * 32;
        buffered::cube<32, 3, true>(q, k, v, first, first == 384 ? 16 : 32,
                                    {prefix, length - 50});
    }
    if ASCEND_IS_AIV { run_vec<32, 128>(out, prefix + 50); }
}
}  // namespace action_fa

extern "C" int flashrt_npu_action_fa_padded_valid(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out, int length, uint8_t* valid) {
    if (!q || !k || !v || !out || !valid || length < 641 || length > 768) return 1;
    action_fa::action_fa_950_padded_valid<<<13, nullptr, stream>>>(q, k, v, out, length, valid);
    return 0;
}


namespace action_fa {
// Ten positions times eight heads give exactly five complete 16-row Cube
// tiles. Keep each query on one core so KV reduction order stays unchanged.
template<bool Padded, bool Fixed>
__global__ __aicore__ void action_fa_950_short(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length, GM_ADDR valid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr int M = 16, N = 128, Chunk = 10;
    const int action = length - Chunk;
    if constexpr (Fixed) {
        GlobalTensor<int32_t> rows;
        rows.SetGlobalBuffer((__gm__ int32_t*)valid);
        const int prefix = rows.GetValue(0);
        if (prefix < 513 || prefix > action) return;
        length = prefix + Chunk;
    }
    if ASCEND_IS_AIC {
        if constexpr (Padded) {
            buffered::cube<M, 3, Fixed>(q, k, v, GetBlockIdx() * M, M,
                                        {length - Chunk, action, Chunk}, (length + N - 1) / N);
        } else {
            cube<M, N>(q, k, v, length);
        }
    }
    if ASCEND_IS_AIV { run_vec<M, N>(out, length); }
}

template<bool Padded, bool Fixed>
int launch_short(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                 uint8_t* out, int length, uint8_t* valid) {
    if (!q || !k || !v || !out || (Fixed && !valid) || length < 523 || length > 778)
        return 1;
    action_fa_950_short<Padded, Fixed><<<5, nullptr, stream>>>(q, k, v, out, length, valid);
    return 0;
}
}  // namespace action_fa

extern "C" int flashrt_npu_action_fa_10(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out, int length) {
    return action_fa::launch_short<false, false>(stream, q, k, v, out, length, nullptr);
}

extern "C" int flashrt_npu_action_fa_padded_10(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out, int length) {
    return action_fa::launch_short<true, false>(stream, q, k, v, out, length, nullptr);
}

extern "C" int flashrt_npu_action_fa_padded_valid_10(
    void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out, int length, uint8_t* valid) {
    return action_fa::launch_short<true, true>(stream, q, k, v, out, length, valid);
}
