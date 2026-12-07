#include "prefix_fa_950.h"

namespace prefix_fa {
template<int Panels>
__global__ __aicore__ void prefix_fa_950(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube_dn<Panels>(q, k, v, length); }
    if ASCEND_IS_AIV { vector_dn<Panels>(out, length); }
}
}  // namespace prefix_fa

extern "C" int flashrt_npu_prefix_fa(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                    uint8_t* out, int length) {
    if (!q || !k || !v || !out || length < 513 || length > 768) return 1;
    using namespace prefix_fa;
    if (length > 640) prefix_fa_950<6><<<cores, nullptr, stream>>>(q, k, v, out, length);
    else prefix_fa_950<5><<<cores, nullptr, stream>>>(q, k, v, out, length);
    return 0;
}
