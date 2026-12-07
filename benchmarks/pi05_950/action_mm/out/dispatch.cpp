#include "kernels/action_out_950.h"
#include "kernels/action_down_950.h"

template<int S>
__global__ __aicore__ void out_split(GM_ADDR x, GM_ADDR w, GM_ADDR tmp, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        action_down::project<S>(x, w, tmp, 50, 2048);
    }
    if ASCEND_IS_AIV {
        action_down::reduce<S>(tmp, out, 50);
    }
}

extern "C" int flashrt_out_rows(void* stream, uint8_t* x, uint8_t* w, uint8_t* tmp,
                            uint8_t* out, int split, int n, int panel, int inner, int rows) {
#define DIRECT(N, P, I) if (split == 1 && n == N && panel == P && inner == I) { \
    if (rows == 10) action_out::action_out_950<N, P, I, 10><<<1024 / N, nullptr, stream>>>(x, w, out); \
    else if (rows == 50) action_out::action_out_950<N, P, I, 50><<<1024 / N, nullptr, stream>>>(x, w, out); \
    else return 1; \
    return 0; }
    DIRECT(32, 256, 64)
    DIRECT(32, 256, 128)
    DIRECT(32, 256, 256)
    DIRECT(32, 512, 128)
    DIRECT(32, 1024, 128)
    DIRECT(64, 256, 64)
    DIRECT(64, 256, 128)
    DIRECT(64, 256, 256)
    DIRECT(64, 512, 128)
    DIRECT(64, 1024, 128)
#undef DIRECT
    if (rows != 50 || !tmp || inner != (split == 8 ? 64 : 128) || n != 32 * split || panel != 256) return 1;
    switch (split) {
        case 2: out_split<2><<<32, nullptr, stream>>>(x, w, tmp, out); break;
        case 4: out_split<4><<<32, nullptr, stream>>>(x, w, tmp, out); break;
        case 8: out_split<8><<<32, nullptr, stream>>>(x, w, tmp, out); break;
        default: return 1;
    }
    return 0;
}
