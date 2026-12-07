#include "action_gu_950.h"

extern "C" int flashrt_npu_action_gu(void* stream, uint8_t* x, uint8_t* packed, uint8_t* output) {
    if (!x || !packed || !output) return 1;
    // Reuse L0A across Gate and Up and begin GELU as soon as Gate arrives.
    action_gu::action_gu_950<4><<<32, nullptr, stream>>>(x, packed, output);
    return 0;
}

extern "C" int flashrt_npu_action_gu_10(void* stream, uint8_t* x, uint8_t* packed, uint8_t* output) {
    if (!x || !packed || !output) return 1;
    // Reuse L0A across Gate and Up and begin GELU as soon as Gate arrives.
    action_gu::action_gu_950<4, 10><<<32, nullptr, stream>>>(x, packed, output);
    return 0;
}
