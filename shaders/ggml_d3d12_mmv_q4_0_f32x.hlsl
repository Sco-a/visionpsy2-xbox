// ggml backend d3d12: Q4_0 x F32 matmul (decode and per-column prefill).
// block_q4_0 = { half d; uint8 qs[16]; } = 18 B, value = (nibble - 8) * d;
// low nibbles are elements 0..15, high nibbles 16..31. X is raw F32 from u1
// (host-visible), so c[4]=x_stride is BYTES (K*4): no CPU quantize/fence.
// One 256-element chunk is 8 blocks; thread itid takes block b=itid/2 and
// half h=itid%2: qs[8h..8h+7] -> elements 8h+i (lo), 16+8h+i (hi).

#include "ggml_d3d12_common.hlsli"

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint elem = (blk * 8u + b) * 32u + 8u * h;
        const uint xb = col * x_stride + elem * 4u;
        float xl[8], xh[8];
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            xl[i] = asfloat(X.Load(xb + i * 4u));
            xh[i] = asfloat(X.Load(xb + 64u + i * 4u));
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
            const uint q0 = ld32(bb + 2u + 8u * h);
            const uint q1 = ld32(bb + 6u + 8u * h);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint byte = (wd >> ((i & 3u) * 8u)) & 0xffu;
                acc[r] += d * ((float)(int(byte & 0xFu) - 8) * xl[i] +
                               (float)(int(byte >> 4) - 8) * xh[i]);
            }
        }
    }
    reduce_store(acc, tid, row0, col);
}
