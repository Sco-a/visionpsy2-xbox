// PROTOTYPE -- NOT WIRED YET. Q6_K x F32 GEMM v2: transposed float4 LDS
// tiles (two ds_read_b128 per k instead of eight scalar ds_read_b32) with
// the H78 software pipeline. Sibling of ggml_d3d12_gemm_q4_k_f32x_v2.hlsl;
// read its header first -- the LDS layout, the fill mapping (g4 = tid&15,
// kq = tid>>4, kk0 = 2*kq) and the pipeline structure are identical.
//
// Numerical contract with ggml_d3d12_gemm_q6_k_f32x.hlsl: identical root
// constants (b0), bindings, dispatch (ceil(n/64), ceil(ncols/64), 1), K
// summation order, dequant math (including the ld32/ld16 aligned-dword
// funnels for the 210 B block) and output layout. Expected bit-identical.
//
// block_q6_K = ql[128] | qh[64] | scales[16] | d(f16) = 210 B, optionally
// 212 B when d3d12-repack-q6k padded the upload; the block stride is derived
// from w_row_bytes so both layouts work.
//
// Q6_K sub-block index for element e (0..31 inside the K_TILE):
//   half = (k0>>7)&1, quarter = (k0&127)>>5
//   ql dword = half*64 + ((quarter&1)?32:0) + (e & ~3), nibble shift
//              (e&3)*8 + (quarter>=2 ? 4 : 0)
//   qh dword = 128 + half*32 + (e & ~3), 2-bit shift (e&3)*8 + quarter*2
//   scale    = half*8 + quarter*2 + (e>>4)   (same for e and e+1)
// Thread qi owns the k pair kk0 = 2*kq, so e and e+1 share every dword and
// every scale: one raw load per row feeds two dequantized elements.
//
// Fill cost note: a fill thread owns four W rows, so it issues 4 ql + 4 qh
// prefetched loads and 4 x (ld16 + ld32 scale funnel) loads in the store
// phase, versus 11 in the row-major fill. The ql/qh loads are prefetched;
// the d/scale funnels stay exposed after the compute barrier.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this kernel requires 256 threads
#endif

cbuffer Params : register(b0) {
    uint n;
    uint k_dim;
    uint ncols;
    uint w_row_bytes;
    uint x_stride;
    uint y_stride;
    uint pad6;
    uint pad7;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define K_TILE 32u
#define G4 16u // TILE / 4 float4 slots per k

groupshared float4 sW[K_TILE][G4];
groupshared float4 sX[K_TILE][G4];

// The block base is 210 B stride, so it is 2-byte aligned only; use the
// aligned-dword blend from the MMV kernels for every header read.
uint ld32(uint a) {
    const uint b = a & ~3u;
    const uint lo = W.Load(b);
    const uint hi = W.Load(b + 4u);
    const uint sh = (a & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & mask);
}

uint ld16(uint a) {
    const uint v = W.Load(a & ~3u);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

int sbyte(uint word, uint i) {
    return asint(((word >> (8u * i)) & 0xffu) << 24) >> 24;
}

// Raw prefetch of one K_TILE: ql/qh dwords for the four rows of the thread's
// row group (one dword each: e and e+1 share it) and the four X pairs.
void load_raw(uint k0, uint row0, uint col0, uint g4, uint kk0, uint bstride,
              out uint ql0, out uint ql1, out uint ql2, out uint ql3,
              out uint qh0, out uint qh1, out uint qh2, out uint qh3,
              out uint2 xv0, out uint2 xv1, out uint2 xv2, out uint2 xv3) {
    const uint blk = k0 >> 8;
    const uint half = (k0 >> 7) & 1u;
    const uint quarter = (k0 & 127u) >> 5;
    const uint ql_off = half * 64u + ((quarter & 1u) != 0u ? 32u : 0u) + (kk0 & ~3u);
    const uint qh_off = 128u + half * 32u + (kk0 & ~3u);
    const uint b0 = min(row0 + g4 * 4u + 0u, n - 1u) * w_row_bytes + blk * bstride;
    const uint b1 = min(row0 + g4 * 4u + 1u, n - 1u) * w_row_bytes + blk * bstride;
    const uint b2 = min(row0 + g4 * 4u + 2u, n - 1u) * w_row_bytes + blk * bstride;
    const uint b3 = min(row0 + g4 * 4u + 3u, n - 1u) * w_row_bytes + blk * bstride;
    ql0 = ld32(b0 + ql_off);
    ql1 = ld32(b1 + ql_off);
    ql2 = ld32(b2 + ql_off);
    ql3 = ld32(b3 + ql_off);
    qh0 = ld32(b0 + qh_off);
    qh1 = ld32(b1 + qh_off);
    qh2 = ld32(b2 + qh_off);
    qh3 = ld32(b3 + qh_off);
    const uint kb = (k0 + kk0) * 4u;
    // Per-column clamp, as in the row-major fill (see q4_k_f32x_v2).
    const uint xb0 = min(col0 + g4 * 4u + 0u, ncols - 1u) * x_stride + kb;
    const uint xb1 = min(col0 + g4 * 4u + 1u, ncols - 1u) * x_stride + kb;
    const uint xb2 = min(col0 + g4 * 4u + 2u, ncols - 1u) * x_stride + kb;
    const uint xb3 = min(col0 + g4 * 4u + 3u, ncols - 1u) * x_stride + kb;
    if ((x_stride & 7u) == 0u) {
        xv0 = X.Load2(xb0);
        xv1 = X.Load2(xb1);
        xv2 = X.Load2(xb2);
        xv3 = X.Load2(xb3);
    } else {
        xv0 = uint2(X.Load(xb0), X.Load(xb0 + 4u));
        xv1 = uint2(X.Load(xb1), X.Load(xb1 + 4u));
        xv2 = uint2(X.Load(xb2), X.Load(xb2 + 4u));
        xv3 = uint2(X.Load(xb3), X.Load(xb3 + 4u));
    }
}

// Dequantize + LDS store for one K_TILE. d and the scale byte come from the
// header funnels here (not prefetched); ql/qh come from the prefetch.
void store_tile(uint k0, uint row0, uint g4, uint kk0, uint bstride,
                uint ql0, uint ql1, uint ql2, uint ql3,
                uint qh0, uint qh1, uint qh2, uint qh3,
                uint2 xv0, uint2 xv1, uint2 xv2, uint2 xv3) {
    const uint blk = k0 >> 8;
    const uint half = (k0 >> 7) & 1u;
    const uint quarter = (k0 & 127u) >> 5;
    const uint sc_idx = half * 8u + quarter * 2u + (kk0 >> 4);
    const uint ql_sh = quarter >= 2u ? 4u : 0u;
    const uint qh_sh = quarter * 2u;
    const uint sh = (kk0 & 3u) * 8u;
    const uint qls[4] = {ql0, ql1, ql2, ql3};
    const uint qhs[4] = {qh0, qh1, qh2, qh3};
    float w0[4];
    float w1[4];
    [unroll]
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint row = min(row0 + g4 * 4u + rr, n - 1u);
        const uint bb = row * w_row_bytes + blk * bstride;
        const float d = f16tof32(ld16(bb + 208u));
        const uint sc_word = ld32(bb + 192u + (sc_idx & ~3u));
        const float s = (float)sbyte(sc_word, sc_idx & 3u);
        const float ds = d * s;
        const uint qlw = qls[rr];
        const uint qhw = qhs[rr];
        const uint n0 = (qlw >> (sh + ql_sh)) & 0xFu;
        const uint t0 = ((qhw >> (sh + qh_sh)) & 0x3u) << 4;
        const uint n1 = (qlw >> (sh + 8u + ql_sh)) & 0xFu;
        const uint t1 = ((qhw >> (sh + 8u + qh_sh)) & 0x3u) << 4;
        w0[rr] = ds * (float)(int(n0 | t0) - 32);
        w1[rr] = ds * (float)(int(n1 | t1) - 32);
    }
    sW[kk0][g4] = float4(w0[0], w0[1], w0[2], w0[3]);
    sW[kk0 + 1u][g4] = float4(w1[0], w1[1], w1[2], w1[3]);
    sX[kk0][g4] = float4(asfloat(xv0.x), asfloat(xv1.x), asfloat(xv2.x), asfloat(xv3.x));
    sX[kk0 + 1u][g4] = float4(asfloat(xv0.y), asfloat(xv1.y), asfloat(xv2.y), asfloat(xv3.y));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u; // compute column group
    const uint ty = tid >> 4;  // compute row group
    const uint g4 = tid & 15u; // fill row/column group
    const uint kq = tid >> 4;  // fill k pair
    const uint kk0 = kq * 2u;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][4];
    [unroll]
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    if (k_dim != 0u) {
        const uint bstride = w_row_bytes / (k_dim / 256u);
        uint l0;
        uint l1;
        uint l2;
        uint l3;
        uint h0;
        uint h1;
        uint h2;
        uint h3;
        uint2 x0;
        uint2 x1;
        uint2 x2;
        uint2 x3;
        load_raw(0u, row0, col0, g4, kk0, bstride, l0, l1, l2, l3, h0, h1, h2, h3,
                 x0, x1, x2, x3);
        store_tile(0u, row0, g4, kk0, bstride, l0, l1, l2, l3, h0, h1, h2, h3,
                   x0, x1, x2, x3);
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            uint nl0;
            uint nl1;
            uint nl2;
            uint nl3;
            uint nh0;
            uint nh1;
            uint nh2;
            uint nh3;
            uint2 nx0;
            uint2 nx1;
            uint2 nx2;
            uint2 nx3;
            load_raw(knext0, row0, col0, g4, kk0, bstride, nl0, nl1, nl2, nl3,
                     nh0, nh1, nh2, nh3, nx0, nx1, nx2, nx3);

            [unroll]
            for (uint k = 0u; k < K_TILE; ++k) {
                const float4 wr = sW[k][ty];
                const float4 xc = sX[k][tx];
                acc[0][0] += wr.x * xc.x;
                acc[0][1] += wr.x * xc.y;
                acc[0][2] += wr.x * xc.z;
                acc[0][3] += wr.x * xc.w;
                acc[1][0] += wr.y * xc.x;
                acc[1][1] += wr.y * xc.y;
                acc[1][2] += wr.y * xc.z;
                acc[1][3] += wr.y * xc.w;
                acc[2][0] += wr.z * xc.x;
                acc[2][1] += wr.z * xc.y;
                acc[2][2] += wr.z * xc.z;
                acc[2][3] += wr.z * xc.w;
                acc[3][0] += wr.w * xc.x;
                acc[3][1] += wr.w * xc.y;
                acc[3][2] += wr.w * xc.z;
                acc[3][3] += wr.w * xc.w;
            }
            GroupMemoryBarrierWithGroupSync();
            if (!has_next)
                break;
            store_tile(knext0, row0, g4, kk0, bstride, nl0, nl1, nl2, nl3, nh0, nh1,
                       nh2, nh3, nx0, nx1, nx2, nx3);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0u; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
