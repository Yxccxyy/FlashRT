#include "kernels/action_fa_950.h"

extern "C" int flashrt_fa(void* stream, uint8_t* q, uint8_t* k, uint8_t* v,
                          uint8_t* out, int length, int m, int n) {
    if (!q || !k || !v || !out || length < 1 || length > 768 || n != 128) return 1;
    if (m == 16) action_fa::action_fa_950<16, 128><<<25, nullptr, stream>>>(q, k, v, out, length);
    else if (m == 32) action_fa::action_fa_950<32, 128><<<13, nullptr, stream>>>(q, k, v, out, length);
    else return 1;
    return 0;
}
