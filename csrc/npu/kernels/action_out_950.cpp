#include "action_out_950.h"

extern "C" int flashrt_npu_action_out(void* stream, uint8_t* x, uint8_t* packed, uint8_t* out) {
    if (!x || !packed || !out) return 1;
    // One complete K reduction per output column preserves the BF16 result.
    action_out::action_out_950<32, 256, 128><<<32, nullptr, stream>>>(x, packed, out);
    return 0;
}

extern "C" int flashrt_npu_action_out_10(void* stream, uint8_t* x, uint8_t* packed, uint8_t* out) {
    if (!x || !packed || !out) return 1;
    action_out::action_out_950<32, 256, 256, 10><<<32, nullptr, stream>>>(x, packed, out);
    return 0;
}
