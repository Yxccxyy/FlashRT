#include "kernels/action_qkv_950.h"

extern "C" int flashrt_qkv(void* stream, uint8_t* x, uint8_t* packed, uint8_t* cosine,
                           uint8_t* sine, uint8_t* q, uint8_t* keys, uint8_t* values,
                           int prefix, int half, int panel) {
#define RUN(H, P) if (half == H && panel == P) { \
    action_qkv::action_qkv_950<H, P><<<10 * ((128 + H - 1) / H), nullptr, stream>>>( \
        x, packed, cosine, sine, q, keys, values, prefix); \
    return 0; \
}
    RUN(48, 128)
    RUN(48, 256)
    RUN(48, 512)
    RUN(64, 128)
    RUN(64, 256)
    RUN(64, 512)
#undef RUN
    return 1;
}
