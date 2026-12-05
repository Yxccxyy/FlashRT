#include "vision_cube_950.h"

namespace vision {
__global__ __aicore__ void vision_qkv_950(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC { project<QKV, width, 3*attn, 128, 160>(x, w, b, y); }
}

__global__ __aicore__ void vision_fc1_950(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { project<FC1, width, hidden, 128, 272, 32>(x, w, b, y); }
    if ASCEND_IS_AIV { gelu<128, 272>(y); }
}
}  // namespace vision

extern "C" int flashrt_npu_vision_qkv(void* stream, uint8_t* x, uint8_t* w, uint8_t* b, uint8_t* y) {
    if (!x || !w || !b || !y) return 1;
    vision::vision_qkv_950<<<32, nullptr, stream>>>(x, w, b, y);
    return 0;
}

extern "C" int flashrt_npu_vision_fc1(void* stream, uint8_t* x, uint8_t* w, uint8_t* b, uint8_t* y) {
    if (!x || !w || !b || !y) return 1;
    vision::vision_fc1_950<<<32, nullptr, stream>>>(x, w, b, y);
    return 0;
}

#include "vision_norm_950.h"

namespace vision {
__global__ __aicore__ void vision_norm_950(GM_ADDR x, GM_ADDR g, GM_ADDR b, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { vec::norm<false>(x, nullptr, g, b, nullptr, y); }
}

template<Op op, int K>
__global__ __aicore__ void vision_residual_950(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR skip,
                                              GM_ADDR gamma, GM_ADDR beta, GM_ADDR tmp,
                                              GM_ADDR updated, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        project<op, K, width, 128, 144>(x, w, b, tmp);
        CrossCoreSetFlag<4, PIPE_FIX>(0);
        CrossCoreSetFlag<4, PIPE_FIX>(16);
    }
    if ASCEND_IS_AIV { vec::norm<true, op == FC2>(tmp, skip, gamma, beta, updated, y); }
}

__global__ __aicore__ void vision_project_950(GM_ADDR x, GM_ADDR w, GM_ADDR b,
                                              GM_ADDR lang, GM_ADDR y, int tokens) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { project<PROJECT, width, 2048, 128, 256>(x, w, b, y); }
    if ASCEND_IS_AIV {
        GlobalTensor<bfloat16_t> src, dst;
        src.SetGlobalBuffer((__gm__ bfloat16_t*)lang);
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)y + rows*2048);
        constexpr int block = 8;
        LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, block*2048);
        for (int i = GetBlockIdx()*block; i < tokens; i += 64*block) {
            int count = tokens-i < block ? tokens-i : block;
            if (i >= 64*block) WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(buf, src[i*2048], count*2048);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(dst[i*2048], buf, count*2048);
            if (i + 64*block < tokens) SetFlag<HardEvent::MTE3_MTE2>(0);
        }
    }
}
}  // namespace vision

extern "C" int flashrt_npu_vision_norm(void* stream, uint8_t* x, uint8_t* g, uint8_t* b, uint8_t* y) {
    if (!x || !g || !b || !y) return 1;
    vision::vision_norm_950<<<64, nullptr, stream>>>(x, g, b, y);
    return 0;
}

extern "C" int flashrt_npu_vision_residual(void* stream, uint8_t* x, uint8_t* w, uint8_t* b,
                                          uint8_t* skip, uint8_t* gamma, uint8_t* beta, uint8_t* tmp,
                                          uint8_t* updated, uint8_t* y, int depth) {
    if (!x || !w || !b || !skip || !gamma || !beta || !tmp || !updated || !y) return 1;
    if (depth == vision::attn)
        vision::vision_residual_950<vision::O, vision::attn><<<32, nullptr, stream>>>(x, w, b, skip, gamma, beta, tmp, updated, y);
    else if (depth == vision::hidden)
        vision::vision_residual_950<vision::FC2, vision::hidden><<<32, nullptr, stream>>>(x, w, b, skip, gamma, beta, tmp, updated, y);
    else return 1;
    return 0;
}

extern "C" int flashrt_npu_vision_project(void* stream, uint8_t* x, uint8_t* w, uint8_t* b,
                                         uint8_t* lang, uint8_t* y, int tokens) {
    if (!x || !w || !b || !y || tokens < 0 || (tokens && !lang)) return 1;
    vision::vision_project_950<<<32, nullptr, stream>>>(x, w, b, lang, y, tokens);
    return 0;
}
