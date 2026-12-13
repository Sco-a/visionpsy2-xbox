// ggml backend d3d12: GET_ROWS from an F32 activation row (the 3B's final
// inp_out_ids view).  One group of 256 threads per 256-float block and id;
// W is the contiguous F32 source, X the staged int32 ids and Y the F32 output.

#include "ggml_d3d12_common.hlsli"

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = X.Load(gid.y * 4u);
    const uint at = gid.x * 256u + tid;
    const uint o = gid.y * y_stride + at;
    Y[o] = asfloat(W.Load(row * w_row_bytes + at * 4u));
}
