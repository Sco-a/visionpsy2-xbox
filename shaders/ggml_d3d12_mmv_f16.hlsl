// ggml backend d3d12: F16 x F32 matmul (decode and per-column prefill).
// W is a plain ggml_fp16_t array (no blocks, no padding); f16tof32 is exact, so
// the math stays F32 end to end - no 16-bit arithmetic anywhere. X is raw F32
// from u1 (host-visible), so c[4]=x_stride is BYTES (K*4): the vision path
// never quantizes the activation on the CPU (f32x contract).
// Thread itid owns 16 contiguous activations of the 256-element chunk, i.e.
// 32 B of weights and 64 B of X per row (coalesced), the same 16-lane chunk map
// as the q4_0 kernel. c[2]=nchunk is ceil(k/256); the loop bound is derived
// from k so the 16-element tail of K=4304 (chunk 16, lanes 13..15) is skipped
// and never read. Gate: K % 16 == 0, so a lane is either fully inside the row
// or fully past it.

#include "ggml_d3d12_common.hlsli"

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint nch = (k_dim + 255u) >> 8; // 256-element chunks, ceil

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint ch = ix; ch < nch; ch += IN_FLIGHT) {
        const uint elem = ch * 256u + itid * 16u;
        if (elem >= k_dim)
            continue; // K=4304: chunk 16 holds 208 elements (lanes 0..12)
        const uint xb = col * x_stride + elem * 4u;
        float xv[16];
        [unroll]
        for (uint i = 0u; i < 16u; ++i)
            xv[i] = asfloat(X.Load(xb + i * 4u));

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            // elem is a multiple of 16, so the 32 B of f16 are 32-byte aligned.
            const uint bb = row * w_row_bytes + elem * 2u;
            const uint4 wv0 = W.Load4(bb);
            const uint4 wv1 = W.Load4(bb + 16u);
            const uint words[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
            [unroll]
            for (uint j = 0u; j < 8u; ++j) {
                const uint wd = words[j];
                acc[r] += f16tof32(wd & 0xffffu) * xv[2u * j];
                acc[r] += f16tof32(wd >> 16u) * xv[2u * j + 1u];
            }
        }
    }
    reduce_store(acc, tid, row0, col);
}
