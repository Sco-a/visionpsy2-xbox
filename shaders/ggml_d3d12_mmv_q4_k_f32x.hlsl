// Q4_K x F32 matmul: same thread layout as ggml_d3d12_mmv_q4_k.hlsl, but the
// activation is read as raw F32 from X (u1, host-visible) instead of q8_K.
// c[4] = x_stride is now BYTES (K*4). No CPU q8_K quantization/fence needed.
// Weight dequant is the same ggml q4_K path: sc/m from get_scale_min_k4 and
// w = d*sc*nibble - dmin*m, multiplied directly by the F32 activation.

#include "ggml_d3d12_common.hlsli"

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable (2*il+1 was folded to a literal offset).
void get_scale_min_k4_il(uint il, uint4 hdr,
                         out uint sc1, out uint m1,
                         out uint sc2, out uint m2) {
    const uint sc_word = (il & 2u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (il & 2u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc_pair = (il & 1u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m_pair  = (il & 1u) != 0u ? (m_word  >> 16) : m_word;
    sc1 = sc_pair & 0xFFu;
    sc2 = (sc_pair >> 8) & 0xFFu;
    m1  = m_pair  & 0xFFu;
    m2  = (m_pair  >> 8) & 0xFFu;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint il = itid >> 2;
    const uint ir = itid & 3u;
    const uint qs_byte = 16u + il * 32u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e_lo) * 4u;
        // xb is 32 B aligned (K is a multiple of 256), so the activation is
        // read as four 16 B loads instead of sixteen scalar ones; /Od does not
        // coalesce them for us.
        const uint4 xl4a = X.Load4(xb);
        const uint4 xl4b = X.Load4(xb + 16u);
        const uint4 xh4a = X.Load4(xb + 128u);
        const uint4 xh4b = X.Load4(xb + 144u);
        const float xl[8] = {asfloat(xl4a.x), asfloat(xl4a.y), asfloat(xl4a.z), asfloat(xl4a.w),
                            asfloat(xl4b.x), asfloat(xl4b.y), asfloat(xl4b.z), asfloat(xl4b.w)};
        const float xh[8] = {asfloat(xh4a.x), asfloat(xh4a.y), asfloat(xh4a.z), asfloat(xh4a.w),
                            asfloat(xh4b.x), asfloat(xh4b.y), asfloat(xh4b.z), asfloat(xh4b.w)};
        // sum_i (d*n_i - m)*x_i = d * sum_i(n_i*x_i) - m * sum_i(x_i): the
        // activation sums are per chunk, so the per-weight inner loop keeps
        // one FMA instead of two.
        const float xlSum = xl[0] + xl[1] + xl[2] + xl[3] + xl[4] + xl[5] + xl[6] + xl[7];
        const float xhSum = xh[0] + xh[1] + xh[2] + xh[3] + xh[4] + xh[5] + xh[6] + xh[7];

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const uint2 q = W.Load2(bb + qs_byte);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc1, m1, sc2, m2;
            get_scale_min_k4_il(il, hdr, sc1, m1, sc2, m2);
            const float d1 = d * (float)sc1;
            const float m1f = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float m2f = dmin * (float)m2;
            float al = 0.0f;
            float ah = 0.0f;
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q.x : q.y;
                const uint byte = (wd >> ((i & 3u) * 8u)) & 0xffu;
                al += (float)(byte & 0xFu) * xl[i];
                ah += (float)(byte >> 4) * xh[i];
            }
            acc[r] += d1 * al - m1f * xlSum + d2 * ah - m2f * xhSum;
        }
    }
    reduce_store(acc, tid, row0, col);
}
