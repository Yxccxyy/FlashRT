#include "action_qkv_950.h"

extern "C" int flashrt_npu_action_qkv(void* stream, uint8_t* x, uint8_t* packed, uint8_t* cosine,
                                      uint8_t* sine, uint8_t* q, uint8_t* keys, uint8_t* values,
                                      int prefix) {
    if (!x || !packed || !cosine || !sine || !q || !keys || !values || prefix < 0) return 1;
    // Two tiles per head keep each rotary pair local without padding the weights.
    action_qkv::action_qkv_950<64, 128><<<20, nullptr, stream>>>(
        x, packed, cosine, sine, q, keys, values, prefix);
    return 0;
}

extern "C" int flashrt_npu_action_qkv_10(void* stream, uint8_t* x, uint8_t* packed, uint8_t* cosine,
                                         uint8_t* sine, uint8_t* q, uint8_t* keys, uint8_t* values,
                                         int prefix) {
    if (!x || !packed || !cosine || !sine || !q || !keys || !values || prefix < 0) return 1;
    action_qkv::action_qkv_950<64, 256, 10><<<20, nullptr, stream>>>(
        x, packed, cosine, sine, q, keys, values, prefix);
    return 0;
}
