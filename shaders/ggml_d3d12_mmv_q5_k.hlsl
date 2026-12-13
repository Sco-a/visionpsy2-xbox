// ggml backend d3d12: Q5_K x q8_K matmul (decode and per-column prefill).
// block_q5_K = 176 B: half d, half dmin, scales[12], qh[32], qs[128]. Same
// 8 groups of 32 and 6-bit scale/min packing as Q4_K; qs holds the low 4 bits
// and qh one extra bit per weight (ggml_vec_dot_q5_K_q8_K).
// Per super-block: (d * d_y) * sum(sc * q5 * q8) - (dmin * d_y) * sum(m * q8).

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
    const uint qs_byte = 48u + il * 32u + ir * 8u;
    const uint qh_byte = 16u + ir * 8u;
    const uint e_lo = il * 64u + ir * 8u;
    const uint e_hi = e_lo + 32u;
    const uint bit_lo = 2u * il;
    const uint bit_hi = bit_lo + 1u;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + blk * 292u;
        const float dy = asfloat(X.Load(xb));
        const uint2 xl = X.Load2(xb + 4u + e_lo);
        const uint2 xh = X.Load2(xb + 4u + e_hi);
        const int sl = sum4(xl.x) + sum4(xl.y);
        const int sh = sum4(xh.x) + sum4(xh.y);

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 176u;
            const uint4 hdr = W.Load4(bb);
            const uint2 q = W.Load2(bb + qs_byte);
            const uint2 hm = W.Load2(bb + qh_byte);

            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc1, m1, sc2, m2;
            get_scale_min_k4_il(il, hdr, sc1, m1, sc2, m2);

            const uint q5lx = (q.x & 0x0F0F0F0Fu) | (((hm.x >> bit_lo) & 0x01010101u) << 4);
            const uint q5ly = (q.y & 0x0F0F0F0Fu) | (((hm.y >> bit_lo) & 0x01010101u) << 4);
            const uint q5hx = ((q.x >> 4) & 0x0F0F0F0Fu) | (((hm.x >> bit_hi) & 0x01010101u) << 4);
            const uint q5hy = ((q.y >> 4) & 0x0F0F0F0Fu) | (((hm.y >> bit_hi) & 0x01010101u) << 4);
            const int lo = dot4(q5lx, xl.x) + dot4(q5ly, xl.y);
            const int hi = dot4(q5hx, xh.x) + dot4(q5hy, xh.y);
            acc[r] += (d * dy) * (float)((int)sc1 * lo + (int)sc2 * hi) -
                      (dmin * dy) * (float)((int)m1 * sl + (int)m2 * sh);
        }
    }
    reduce_store(acc, tid, row0, col);
}
