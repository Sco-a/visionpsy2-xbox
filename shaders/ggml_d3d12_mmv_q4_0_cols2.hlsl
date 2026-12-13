// Optional 2-column variant of ggml_d3d12_mmv_q4_0.hlsl (D3D12_COLS2=1).
// The backend must dispatch groups_y = ceil(ncols/2) and pass ncols in pad0;
// the stock /Od path does neither, so this shader is not compiled by default.
// One group owns 4 rows x 2 activation columns: weights are read once per row
// and reused for both columns; only X is read twice.

#include "ggml_d3d12_common.hlsli"

#define MMV_COLS 2
groupshared float red2[NUM_ROWS][MMV_COLS][NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * MMV_COLS;
    const uint ncols = pad0;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;

    float acc[NUM_ROWS][MMV_COLS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c)
            acc[r][c] = 0.0;
    }

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        float dx[MMV_COLS];
        uint xl0[MMV_COLS], xl1[MMV_COLS], xh0[MMV_COLS], xh1[MMV_COLS];
        int sq[MMV_COLS];
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c) {
            const uint xb = (col0 + c) * x_stride + (blk * 8u + b) * 34u;
            dx[c] = f16tof32(xld16(xb));
            xl0[c] = xld32(xb + 2u + 8u * h);
            xl1[c] = xld32(xb + 6u + 8u * h);
            xh0[c] = xld32(xb + 18u + 8u * h);
            xh1[c] = xld32(xb + 22u + 8u * h);
            sq[c] = sum4(xl0[c]) + sum4(xl1[c]) + sum4(xh0[c]) + sum4(xh1[c]);
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
            const uint q0 = ld32(bb + 2u + 8u * h);
            const uint q1 = ld32(bb + 6u + 8u * h);
            const int lo = dot4(q0 & 0x0F0F0F0Fu, xl0[0]) + dot4(q1 & 0x0F0F0F0Fu, xl1[0]);
            const int hi = dot4((q0 >> 4) & 0x0F0F0F0Fu, xh0[0]) + dot4((q1 >> 4) & 0x0F0F0F0Fu, xh1[0]);
            const int lo1 = dot4(q0 & 0x0F0F0F0Fu, xl0[1]) + dot4(q1 & 0x0F0F0F0Fu, xl1[1]);
            const int hi1 = dot4((q0 >> 4) & 0x0F0F0F0Fu, xh0[1]) + dot4((q1 >> 4) & 0x0F0F0F0Fu, xh1[1]);
            acc[r][0] += (d * dx[0]) * (float)(lo + hi - 8 * sq[0]);
            acc[r][1] += (d * dx[1]) * (float)(lo1 + hi1 - 8 * sq[1]);
        }
    }

    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c)
            red2[r][c][tid] = acc[r][c];
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < NUM_ROWS * MMV_COLS) {
        const uint r = tid >> 1;
        const uint c = tid & 1u;
        float sum = 0.0;
        [loop]
        for (uint i = 0; i < NUM_THREADS; ++i)
            sum += red2[r][c][i];
        const uint col = col0 + c;
        if (col < ncols && row0 + r < n)
            Y[col * y_stride + row0 + r] = sum;
    }
}
