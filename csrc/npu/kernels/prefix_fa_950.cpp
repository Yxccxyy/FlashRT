#include "prefix_fa_950.h"

namespace prefix_fa {
template<int Panels>
__global__ __aicore__ void prefix_fa_950(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length, GM_ADDR valid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    attention<Panels>(q, k, v, out, length, valid);
}
}  // namespace prefix_fa

extern "C" int flashrt_npu_prefix_fa(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                    uint8_t* out, int length) {
    if (!q || !k || !v || !out || length < 513 || length > 768) return 1;
    using namespace prefix_fa;
    if (length > 640) prefix_fa_950<6><<<cores, nullptr, stream>>>(q, k, v, out, length, nullptr);
    else prefix_fa_950<5><<<cores, nullptr, stream>>>(q, k, v, out, length, nullptr);
    return 0;
}

extern "C" int flashrt_npu_prefix_fa_valid(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                                          uint8_t* out, int capacity, uint8_t* valid) {
    if (!q || !k || !v || !out || !valid || capacity < 513 || capacity > 768) return 1;
    using namespace prefix_fa;
    prefix_fa_950<0><<<cores, nullptr, stream>>>(q, k, v, out, capacity, valid);
    return 0;
}
