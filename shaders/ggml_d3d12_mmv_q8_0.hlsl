// ggml backend d3d12: Q8_0 x F32 matmul (decode and per-column prefill).
// block_q8_0 = { half d; int8 qs[32]; } = 34 B, value = d * qs[i]; the block's
// 32 bytes are contiguous, so qs[8h..8h+7] are elements 8h+i and
// qs[16+8h..16+8h+7] are 16+8h+i. X is raw F32 from u1 (host-visible), so
// c[4]=x_stride is BYTES (K*4): the vision path never quantizes the activation
// on the CPU (f32x contract). One 256-element chunk is 8 blocks; thread itid
// takes block b = itid/2 and half h = itid%2, the same lane map as the q4_0
// kernel. c[2]=nchunk is ceil(k/256) (same value as k/256 for the text shapes);
// the loop bound and the per-block guard are derived from k so a partial last
// chunk (K=1152: four blocks of eight) can never drop the tail.

#include "ggml_d3d12_common.hlsli"

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;
    const uint nb = k_dim >> 5;   // 32-weight blocks per row (gate: K % 32 == 0)
    const uint nch = (k_dim + 255u) >> 8; // 256-element chunks, ceil

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint ch = ix; ch < nch; ch += IN_FLIGHT) {
        const uint blk = ch * 8u + b;
        if (blk >= nb)
            continue; // K=1152: the fifth chunk carries blocks 32..35 only
        const uint elem = blk * 32u + 8u * h;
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
            const uint bb = row * w_row_bytes + blk * 34u;
            const float d = f16tof32(ld16(bb));
            const uint q0 = ld32(bb + 2u + 8u * h);  // qs[8h + 0..3]
            const uint q1 = ld32(bb + 6u + 8u * h);  // qs[8h + 4..7]
            const uint q2 = ld32(bb + 18u + 8u * h); // qs[16 + 8h + 0..3]
            const uint q3 = ld32(bb + 22u + 8u * h); // qs[16 + 8h + 4..7]
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint sh = (i & 3u) * 8u;
                const uint wh = i < 4u ? q2 : q3;
                acc[r] += d * ((float)sbyte_at(wd, sh) * xl[i] + (float)sbyte_at(wh, sh) * xh[i]);
            }
        }
    }
    reduce_store(acc, tid, row0, col);
}
