#include "kernels/encoder_gu_950.h"
template<int K, int Slots, bool Packed>
__global__ __aicore__ void gu_prefetch(GM_ADDR x, GM_ADDR w, GM_ADDR y, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { encoder_gu::pipeline<112, K, Slots, Packed>(x, w, rows); }
    if ASCEND_IS_AIV { encoder_gu::run_vec<112, true>(y, rows, 32); }
}
extern "C" int bench(void* stream, uint8_t* x, uint8_t* w, uint8_t* y, int rows, int mode) {
#define RUN(K,S,P) gu_prefetch<K,S,P><<<32, nullptr, stream>>>(x,w,y,rows)
    switch (mode) {
        case 0: encoder_gu::encoder_gu_950<112,true,true><<<32,nullptr,stream>>>(x,w,y,rows,32); break;
        case 1: RUN(256,2,false); break;
        case 2: RUN(256,3,false); break;
        case 3: RUN(128,4,false); break;
        case 4: RUN(128,6,false); break;
        case 5: RUN(256,3,true); break;
        case 6: RUN(128,6,true); break;
        default: return 1;
    }
    return 0;
}
