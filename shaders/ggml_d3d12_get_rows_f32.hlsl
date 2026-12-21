// F32 GET_ROWS: copy selected rows without rounding. Each thread handles four
// floats; the dispatch covers 1024 floats per group and row. The supports_op
// gate requires k_dim to be a multiple of 256, so every in-range thread has a
// complete float4 and no tail case is needed.
//
// b0 layout matches the other GET_ROWS shaders: n, k_dim, nchunk, w_row_bytes,
// x_stride, y_stride. W is the F32 source, X the staged I32 row ids and Y the
// F32 output. All addresses are byte addresses.

cbuffer Params : register(b0) {
    uint n;
    uint k_dim;
    uint nchunk;
    uint w_row_bytes;
    uint x_stride;
    uint y_stride;
    uint pad0;
    uint pad1;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer Y : register(u0);

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = X.Load(gid.y * 4u);
    const uint at = gid.x * 1024u + tid * 4u;
    if (at >= k_dim)
        return;
    const uint src = row * w_row_bytes + at * 4u;
    const uint dst = (gid.y * y_stride + at) * 4u;
    Y.Store4(dst, W.Load4(src));
}
