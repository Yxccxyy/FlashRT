#include "kernels/action_qkv_950.h"

extern "C" int flashrt_qkv_rows(void* stream, uint8_t* x, uint8_t* packed, uint8_t* cosine,
                           uint8_t* sine, uint8_t* q, uint8_t* keys, uint8_t* values,
                           int prefix, int half, int panel, int rows) {
#define RUN(H, P) if (half == H && panel == P) { \
    constexpr int cores = 10 * ((128 + H - 1) / H); \
    if (rows == 10) action_qkv::action_qkv_950<H, P, 10><<<cores, nullptr, stream>>>( \
        x, packed, cosine, sine, q, keys, values, prefix); \
    else if (rows == 50) action_qkv::action_qkv_950<H, P, 50><<<cores, nullptr, stream>>>( \
        x, packed, cosine, sine, q, keys, values, prefix); \
    else return 1; \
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
