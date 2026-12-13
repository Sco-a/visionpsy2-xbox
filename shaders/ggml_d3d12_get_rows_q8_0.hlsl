// ggml backend d3d12: GET_ROWS from a Q8_0 weight (tied token_embd, e.g. the
// SmolVLM Q8_0 576-wide embedding). One group per 32-element block and id:
// 32 threads, one element each, exactly dequantize_row_q8_0's inner loop:
//   y = d * q, block = { f16 d; int8 qs[32]; } (34 bytes).
// The ids (int32) sit at the activation slot u1 (x_stride is unused).

#include "ggml_d3d12_common.hlsli"

uint ld8(uint a) {
    return (W.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu;
}

[numthreads(32, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = X.Load(gid.y * 4u);
    const uint bb = row * w_row_bytes + gid.x * 34u;
    const float d = f16tof32(ld16(bb));
    const int q = asint(ld8(bb + 2u + tid) << 24) >> 24;
    const uint o = gid.y * y_stride + gid.x * 32u + tid;
    Y[o] = d * (float)q;
}
