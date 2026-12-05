// Benchmark-only schedules. Keep MMAD order, precision and the Vector
// consumer identical to the serving kernel.
#include "kernels/action_gu_950.h"

namespace overlap {
using namespace action_gu::cube;
template<int Slots, bool StreamA, bool Ordered>
__global__ __aicore__ void test_gu(GM_ADDR x, GM_ADDR w, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        action_gu::produce<Slots, StreamA, Ordered>(x, w);
    }
    if ASCEND_IS_AIV {
        action_gu::consume<true>(out);
    }
}
}  // namespace overlap

extern "C" int flashrt_overlap(void* stream, uint8_t* x, uint8_t* w, uint8_t* out, int variant) {
    if (!x || !w || !out) return 1;
#define RUN(S, A, W) overlap::test_gu<S, A, W><<<32, nullptr, stream>>>(x, w, out)
    switch (variant) {
        case 0: RUN(2, false, false); break;
        case 1: RUN(3, false, false); break;
        case 2: RUN(4, false, false); break;
        case 3: RUN(2, true, false); break;
        case 4: RUN(2, false, true); break;
        case 5: RUN(4, true, true); break;
        case 6: RUN(4, true, false); break;
        case 7: RUN(4, false, true); break;
        case 8: RUN(2, true, true); break;
        case 9: RUN(5, true, true); break;
        case 10: RUN(6, true, true); break;
        case 11: RUN(6, true, false); break;
        case 12: RUN(6, false, false); break;
        case 13: RUN(5, true, false); break;
        default: return 1;
    }
#undef RUN
    return 0;
}
