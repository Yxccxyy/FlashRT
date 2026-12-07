#include "action_ada_gu_950.h"

extern "C" int flashrt_npu_action_ada_gu(
    void* stream, uint8_t* residual, uint8_t* branch, uint8_t* gate, uint8_t* gamma,
    uint8_t* shift, uint8_t* packed, uint8_t* norm, uint8_t* updated, uint8_t* hidden) {
    if (!residual || !branch || !gate || !gamma || !shift || !packed || !norm || !updated || !hidden)
        return 1;
    action_ada::action_ada_gu_950<6, 4><<<32, nullptr, stream>>>(
        residual, branch, gate, gamma, shift, packed, norm, updated, hidden);
    return 0;
}

extern "C" int flashrt_npu_action_ada_gu_10(
    void* stream, uint8_t* residual, uint8_t* branch, uint8_t* gate, uint8_t* gamma,
    uint8_t* shift, uint8_t* packed, uint8_t* norm, uint8_t* updated, uint8_t* hidden) {
    if (!residual || !branch || !gate || !gamma || !shift || !packed || !norm || !updated || !hidden)
        return 1;
    action_ada::action_ada_gu_950<6, 4, 10><<<32, nullptr, stream>>>(
        residual, branch, gate, gamma, shift, packed, norm, updated, hidden);
    return 0;
}
