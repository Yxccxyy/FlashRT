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
