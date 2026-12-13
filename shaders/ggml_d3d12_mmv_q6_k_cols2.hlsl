// Optional 2-column variant of ggml_d3d12_mmv_q6_k.hlsl. Requires the backend
// to dispatch groups_y = ceil(ncols/2) and pass ncols in pad0. ql/qh/scales/d
// are loaded once per row and reused for both activation columns.

#include "ggml_d3d12_common.hlsli"

#define MMV_COLS 2
groupshared float red2[NUM_ROWS][MMV_COLS][NUM_THREADS];

uint q6pack2(uint ql, uint qh, uint ql_shift, uint qh_shift) {
    return ((ql >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_shift) & 0x03030303u) << 4);
}

int sb2(uint word, uint i) {
    int x = int((word >> (8u * i)) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * MMV_COLS;
    const uint ncols = pad0;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint v = itid >> 3;
    const uint l0 = 4u * (itid & 7u);
    const uint is = l0 >> 4;
    const uint e = 128u * v + l0;

    float acc[NUM_ROWS][MMV_COLS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r) {
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c)
            acc[r][c] = 0.0;
    }

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        float dy[MMV_COLS];
        uint x1[MMV_COLS], x2[MMV_COLS], x3[MMV_COLS], x4[MMV_COLS];
        int s1[MMV_COLS], s2[MMV_COLS], s3[MMV_COLS], s4[MMV_COLS];
        [unroll]
        for (uint c = 0; c < MMV_COLS; ++c) {
            const uint xb = (col0 + c) * x_stride + blk * 292u;
            dy[c] = asfloat(X.Load(xb));
            x1[c] = X.Load(xb + 4u + e);
            x2[c] = X.Load(xb + 4u + e + 32u);
            x3[c] = X.Load(xb + 4u + e + 64u);
            x4[c] = X.Load(xb + 4u + e + 96u);
            s1[c] = sum4(x1[c]);
            s2[c] = sum4(x2[c]);
            s3[c] = sum4(x3[c]);
            s4[c] = sum4(x4[c]);
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + blk * 210u;
            const uint ql_a = ld32(bb + 64u * v + l0);
            const uint ql_b = ld32(bb + 64u * v + 32u + l0);
            const uint qh = ld32(bb + 128u + 32u * v + l0);
            const uint sc0 = ld32(bb + 192u + 8u * v);
            const uint sc1 = ld32(bb + 192u + 8u * v + 4u);
            const float d = f16tof32(ld16(bb + 208u));
            const int sc_a = sb2(sc0, is);
            const int sc_b = sb2(sc0, is + 2u);
            const int sc_c = sb2(sc1, is);
            const int sc_d = sb2(sc1, is + 2u);
            [unroll]
            for (uint c = 0; c < MMV_COLS; ++c)
                acc[r][c] += (d * dy[c]) * (float)(
                    sc_a * (dot4(q6pack2(ql_a, qh, 0u, 0u), x1[c]) - 32 * s1[c]) +
                    sc_b * (dot4(q6pack2(ql_b, qh, 0u, 2u), x2[c]) - 32 * s2[c]) +
                    sc_c * (dot4(q6pack2(ql_a, qh, 4u, 4u), x3[c]) - 32 * s3[c]) +
                    sc_d * (dot4(q6pack2(ql_b, qh, 4u, 6u), x4[c]) - 32 * s4[c]));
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
