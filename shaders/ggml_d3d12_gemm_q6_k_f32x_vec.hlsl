// Opt-in vectorized-LDS Q6_K x F32 GEMM (row-major LDS, vector loads along k).
//
// Same contract as ggml_d3d12_gemm_q6_k_f32x_pipe.hlsl: 64x64 tile, 256
// threads, 4x4 output sub-tile per thread, K_TILE=32, identical root
// constants, bindings, dispatch, dequant math (including the aligned-dword
// funnels for the 210/212 B block), software pipeline, interleaved column map
// (tx + 16*lc) and K summation order.
//
// The LDS tiles are stored row-major as vectors along k (float2 stride 34 or
// float4 stride 36), so the inner loop reads each W/X vector with one
// ds_read_b64/b128 instead of 2/4 scalar loads: instructions per k drop from
// 24 to 20 (float2) or 18 (float4), and 3 workgroups/CU still fit in 64 KiB
// LDS (17408 / 18432 B).
//
// GEMM_VEC=4 uses strided row ownership (row = ty + 16*sr instead of ty*4+sr)
// so the four W rows of a wavefront hit distinct bank quads under the
// 36-float stride. Both maps are permutations of the same 4x4 tile; the K
// order per output is unchanged.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=unused, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this vector LDS variant requires 256 threads
#endif
#ifndef GEMM_VEC
#define GEMM_VEC 2
#endif
#if GEMM_VEC != 2 && GEMM_VEC != 4
#error GEMM_VEC must be 2 or 4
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

#if GEMM_VEC == 2
#define LDS_SLOTS 17u
groupshared float2 sW[TILE][LDS_SLOTS];
groupshared float2 sX[TILE][LDS_SLOTS];
#else
#define LDS_SLOTS 9u
groupshared float4 sW[TILE][LDS_SLOTS];
groupshared float4 sX[TILE][LDS_SLOTS];
#endif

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

void load_w_raw(uint k0, uint w_row_base, uint bstride, uint klocal,
                out float d, out float s,
                out uint ql0, out uint ql1, out uint qh0, out uint qh1) {
    const uint blk = k0 >> 8;
    const uint half = (k0 >> 7) & 1u;
    const uint quarter = (k0 & 127u) >> 5;
    const uint bb = w_row_base + blk * bstride;
    const uint ql_off = half * 64u + ((quarter & 1u) ? 32u : 0u) + klocal;
    const uint qh_off = 128u + half * 32u + klocal;
    const uint sc_idx = half * 8u + quarter * 2u + (klocal >> 4);
    d = f16tof32(ld16(bb + 208u));
    const uint sc_word = ld32(bb + 192u + (sc_idx & ~3u));
    s = (float)sbyte(sc_word, sc_idx & 3u);
    ql0 = ld32(bb + ql_off);
    ql1 = ld32(bb + ql_off + 4u);
    qh0 = ld32(bb + qh_off);
    qh1 = ld32(bb + qh_off + 4u);
}

void store_w_deq(float d, float s, uint ql0, uint ql1, uint qh0, uint qh1,
                 uint k0, uint row_l, uint klocal) {
    const uint quarter = (k0 & 127u) >> 5;
    const uint ql_sh = quarter >= 2u ? 4u : 0u;
    const uint qh_sh = quarter * 2u;
    float f[8];
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint qlw = i < 4u ? ql0 : ql1;
        const uint qhw = i < 4u ? qh0 : qh1;
        const uint sh = (i & 3u) * 8u;
        const uint nib = (qlw >> (sh + ql_sh)) & 0xFu;
        const uint top = ((qhw >> (sh + qh_sh)) & 0x3u) << 4;
        const int q = int(nib | top) - 32;
        f[i] = d * s * (float)q;
    }
    const uint g = klocal / GEMM_VEC;
#if GEMM_VEC == 2
    [unroll]
    for (uint j = 0u; j < 4u; ++j)
        sW[row_l][g + j] = float2(f[2u * j], f[2u * j + 1u]);
#else
    [unroll]
    for (uint j = 0u; j < 2u; ++j)
        sW[row_l][g + j] = float4(f[4u * j], f[4u * j + 1u], f[4u * j + 2u], f[4u * j + 3u]);
#endif
}

void load_x_raw(uint xb, out uint4 xa, out uint4 xb4) {
    if ((xb & 15u) == 0u) {
        xa = X.Load4(xb);
        xb4 = X.Load4(xb + 16u);
    } else {
        xa = uint4(X.Load(xb), X.Load(xb + 4u), X.Load(xb + 8u), X.Load(xb + 12u));
        xb4 = uint4(X.Load(xb + 16u), X.Load(xb + 20u), X.Load(xb + 24u), X.Load(xb + 28u));
    }
}

void store_x_raw(uint4 xa, uint4 xb4, uint row_l, uint klocal) {
    const uint g = klocal / GEMM_VEC;
#if GEMM_VEC == 2
    sX[row_l][g + 0u] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = float2(asfloat(xb4.z), asfloat(xb4.w));
#else
    sX[row_l][g + 0u] = float4(asfloat(xa.x), asfloat(xa.y), asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 1u] = float4(asfloat(xb4.x), asfloat(xb4.y), asfloat(xb4.z), asfloat(xb4.w));
#endif
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    const uint xc0 = tx;
    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;
#if GEMM_VEC == 4
    const uint wr0 = ty;
    const uint row_step = 16u;
#else
    const uint wr0 = ty * 4u;
    const uint row_step = 1u;
#endif

    if (k_dim != 0u) {
        const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;
        const uint x_col = min(col0 + row_l, ncols - 1u) * x_stride + klocal * 4u;
        const uint bstride = w_row_bytes / (k_dim / 256u);
        {
            float d_0 = 0.0f;
            float s_0 = 0.0f;
            uint ql0_0 = 0u;
            uint ql1_0 = 0u;
            uint qh0_0 = 0u;
            uint qh1_0 = 0u;
            load_w_raw(0u, w_row, bstride, klocal, d_0, s_0, ql0_0, ql1_0, qh0_0, qh1_0);
            uint4 xa0;
            uint4 xb0;
            load_x_raw(x_col, xa0, xb0);
            store_w_deq(d_0, s_0, ql0_0, ql1_0, qh0_0, qh1_0, 0u, row_l, klocal);
            store_x_raw(xa0, xb0, row_l, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d_n = 0.0f;
            float s_n = 0.0f;
            uint ql0_n = 0u;
            uint ql1_n = 0u;
            uint qh0_n = 0u;
            uint qh1_n = 0u;
            load_w_raw(knext0, w_row, bstride, klocal, d_n, s_n, ql0_n, ql1_n, qh0_n, qh1_n);
            uint4 xa_n;
            uint4 xb_n;
            load_x_raw(x_col + knext0 * 4u, xa_n, xb_n);

#if GEMM_VEC == 2
            [unroll]
            for (uint kk = 0u; kk < K_TILE / 2u; ++kk) {
                float2 xc[4];
                [unroll]
                for (uint lc = 0u; lc < 4u; ++lc)
                    xc[lc] = sX[xc0 + 16u * lc][kk];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    const float2 w = sW[wr0 + ar][kk];
                    [unroll]
                    for (uint ac = 0u; ac < 4u; ++ac) {
                        acc[ar][ac] += w.x * xc[ac].x;
                        acc[ar][ac] += w.y * xc[ac].y;
                    }
                }
            }
#else
            [unroll]
            for (uint kk = 0u; kk < K_TILE / 4u; ++kk) {
                float4 xc[4];
                [unroll]
                for (uint lc = 0u; lc < 4u; ++lc)
                    xc[lc] = sX[xc0 + 16u * lc][kk];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    const float4 w = sW[wr0 + row_step * ar][kk];
                    [unroll]
                    for (uint ac = 0u; ac < 4u; ++ac) {
                        acc[ar][ac] += w.x * xc[ac].x;
                        acc[ar][ac] += w.y * xc[ac].y;
                        acc[ar][ac] += w.z * xc[ac].z;
                        acc[ar][ac] += w.w * xc[ac].w;
                    }
                }
            }
#endif
            GroupMemoryBarrierWithGroupSync();
            if (!has_next)
                break;
            store_w_deq(d_n, s_n, ql0_n, ql1_n, qh0_n, qh1_n, knext0, row_l, klocal);
            store_x_raw(xa_n, xb_n, row_l, klocal);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + wr0 + row_step * sr;
            const uint col = col0 + xc0 + 16u * sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
