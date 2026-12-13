// Q6_K x F32 matmul: the Q6_K dequant of ggml_d3d12_mmv_q6_k.hlsl with the
// activation read as raw F32 from X (u1, host-visible).  No CPU q8_K
// quantization and no dependency flush: the 3B's 27 Q6_K matmuls per token
// stay in the same submission.  block_q6_K = 210 B; X stride is BYTES.

#include "ggml_d3d12_common.hlsli"

// Four 6-bit values (0..63) packed one per byte.
uint q6pack(uint ql, uint qh, uint ql_shift, uint qh_shift) {
    return ((ql >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_shift) & 0x03030303u) << 4);
}

int sbyte(uint word, uint i) {
    return asint(((word >> (8u * i)) & 0xffu) << 24) >> 24;
}

float dot4f(uint q, float x0, float x1, float x2, float x3) {
    return (float)(q & 0xFFu) * x0 + (float)((q >> 8) & 0xFFu) * x1 +
           (float)((q >> 16) & 0xFFu) * x2 + (float)((q >> 24) & 0xFFu) * x3;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint v = itid >> 3;
    const uint l0 = 4u * (itid & 7u);
    const uint is = l0 >> 4;
    const uint e = 128u * v + l0;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    // 210 for GGUF weights, 212 when the upload repacked (210 + 2B pad).
    const uint bstride = w_row_bytes / nchunk;
    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 256u + e) * 4u;
        float x1[4], x2[4], x3[4], x4[4];
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            x1[i] = asfloat(X.Load(xb + i * 4u));
            x2[i] = asfloat(X.Load(xb + 128u + i * 4u));
            x3[i] = asfloat(X.Load(xb + 256u + i * 4u));
            x4[i] = asfloat(X.Load(xb + 384u + i * 4u));
        }
        const float sx1 = x1[0] + x1[1] + x1[2] + x1[3];
        const float sx2 = x2[0] + x2[1] + x2[2] + x2[3];
        const float sx3 = x3[0] + x3[1] + x3[2] + x3[3];
        const float sx4 = x4[0] + x4[1] + x4[2] + x4[3];

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * bstride;
            const uint ql_a = ld32(bb + 64u * v + l0);
            const uint ql_b = ld32(bb + 64u * v + 32u + l0);
            const uint qh = ld32(bb + 128u + 32u * v + l0);
            const uint sc0 = ld32(bb + 192u + 8u * v);      // sc[8v+0..3]
            const uint sc1 = ld32(bb + 192u + 8u * v + 4u); // sc[8v+4..7]
            const float d = f16tof32(ld16(bb + 208u));
            const float t1 = dot4f(q6pack(ql_a, qh, 0u, 0u), x1[0], x1[1], x1[2], x1[3]) -
                             32.0f * sx1;
            const float t2 = dot4f(q6pack(ql_b, qh, 0u, 2u), x2[0], x2[1], x2[2], x2[3]) -
                             32.0f * sx2;
            const float t3 = dot4f(q6pack(ql_a, qh, 4u, 4u), x3[0], x3[1], x3[2], x3[3]) -
                             32.0f * sx3;
            const float t4 = dot4f(q6pack(ql_b, qh, 4u, 6u), x4[0], x4[1], x4[2], x4[3]) -
                             32.0f * sx4;
            const float t = (float)sbyte(sc0, is) * t1 + (float)sbyte(sc0, is + 2u) * t2 +
                            (float)sbyte(sc1, is) * t3 + (float)sbyte(sc1, is + 2u) * t4;
            acc[r] += d * t;
        }
    }
    reduce_store(acc, tid, row0, col);
}
