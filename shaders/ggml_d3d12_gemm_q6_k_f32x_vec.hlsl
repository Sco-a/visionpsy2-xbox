// Vectorized-LDS Q6_K x F32 GEMM (row-major LDS, vector loads along k).
//
// Contract: same root constants b0 (8 dwords: c[0]=n, c[1]=k_dim multiple
// of 256, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride bytes, c[5]=y_stride
// floats, c[6]=unused, c[7]=0), bindings, dispatch
// (ceil(n/64), ceil(ncols/64), 1), 64x64 tile, 256 threads, 4x4 output
// sub-tile per thread, K_TILE=32, dequant math (including the aligned-dword
// funnels for the 210/212 B block), pipeline and K summation order as
// ggml_d3d12_gemm_q6_k_f32x_pipe.hlsl.
//
// LDS layout: the two 64x32 tiles are row-major along k with a float2 stride
// of 34 (17 float2 slots, 17408 B) or a float4 stride of 36 (9 float4 slots,
// 18432 B), selected by VEC_WIDTH. Three workgroups fit in 64 KiB LDS per CU.
// Each inner-loop step reads one W vector and one X vector per k pair:
// 20 instructions/k (float2) or 18 (float4).
//
// Thread ownership: tx = tid & 15, ty = tid >> 4; rows are tx + 16*sr and
// columns are ty + 16*sc (sr, sc in 0..3). Lanes 0..15 share one column and
// write 16 consecutive rows, so the Y store is a 64-byte coalesced segment.
// The LDS bank map is conflict-free: W rows tx+16*ar hit 16 distinct banks
// (float2) or 8 quads at the 2-cycle bandwidth floor (float4), and X rows
// ty+16*ac broadcast four distinct addresses per wavefront.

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
    uint flags;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer Bias : register(t1);
ByteAddressBuffer Resid : register(t2);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

// Same tanh GELU expression as ggml_d3d12_gelu_f32.hlsl (GELU_QUICK 0).
float gelu_tanh(float x) {
    const float t = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    const float th = 1.0f - 2.0f / (exp(2.0f * t) + 1.0f);
    return 0.5f * x * (1.0f + th);
}

#define TILE 64u
#define K_TILE 32u

#ifndef LDS_SWIZZLE
#define LDS_SWIZZLE 0
#endif
#if LDS_SWIZZLE && GEMM_VEC != 2
#error LDS_SWIZZLE is defined only for GEMM_VEC == 2
#endif
#if GEMM_VEC == 2
#if LDS_SWIZZLE
#define LDS_SLOTS 16u
#else
#define LDS_SLOTS 17u
#endif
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

float q6_deq(float ds, uint qlw, uint qhw, uint sh, uint ql_sh, uint qh_sh) {
    const uint nib = (qlw >> (sh + ql_sh)) & 0xFu;
    const uint top = ((qhw >> (sh + qh_sh)) & 0x3u) << 4;
    return ds * (float)(int(nib | top) - 32);
}

void store_w_deq(float d, float s, uint ql0, uint ql1, uint qh0, uint qh1,
                 uint k0, uint row_l, uint klocal) {
    const uint quarter = (k0 & 127u) >> 5;
    const uint ql_sh = quarter >= 2u ? 4u : 0u;
    const uint qh_sh = quarter * 2u;
    const float ds = d * s;
    const uint g = klocal / GEMM_VEC;
#if GEMM_VEC == 2
#if LDS_SWIZZLE
    const uint sw = row_l & 15u;
    sW[row_l][(g + 0u) ^ sw] = float2(q6_deq(ds, ql0, qh0, 0u, ql_sh, qh_sh),
                                      q6_deq(ds, ql0, qh0, 8u, ql_sh, qh_sh));
    sW[row_l][(g + 1u) ^ sw] = float2(q6_deq(ds, ql0, qh0, 16u, ql_sh, qh_sh),
                                      q6_deq(ds, ql0, qh0, 24u, ql_sh, qh_sh));
    sW[row_l][(g + 2u) ^ sw] = float2(q6_deq(ds, ql1, qh1, 0u, ql_sh, qh_sh),
                                      q6_deq(ds, ql1, qh1, 8u, ql_sh, qh_sh));
    sW[row_l][(g + 3u) ^ sw] = float2(q6_deq(ds, ql1, qh1, 16u, ql_sh, qh_sh),
                                      q6_deq(ds, ql1, qh1, 24u, ql_sh, qh_sh));
#else
    sW[row_l][g + 0u] = float2(q6_deq(ds, ql0, qh0, 0u, ql_sh, qh_sh),
                               q6_deq(ds, ql0, qh0, 8u, ql_sh, qh_sh));
    sW[row_l][g + 1u] = float2(q6_deq(ds, ql0, qh0, 16u, ql_sh, qh_sh),
                               q6_deq(ds, ql0, qh0, 24u, ql_sh, qh_sh));
    sW[row_l][g + 2u] = float2(q6_deq(ds, ql1, qh1, 0u, ql_sh, qh_sh),
                               q6_deq(ds, ql1, qh1, 8u, ql_sh, qh_sh));
    sW[row_l][g + 3u] = float2(q6_deq(ds, ql1, qh1, 16u, ql_sh, qh_sh),
                               q6_deq(ds, ql1, qh1, 24u, ql_sh, qh_sh));
#endif
#else
    sW[row_l][g + 0u] = float4(q6_deq(ds, ql0, qh0, 0u, ql_sh, qh_sh),
                               q6_deq(ds, ql0, qh0, 8u, ql_sh, qh_sh),
                               q6_deq(ds, ql0, qh0, 16u, ql_sh, qh_sh),
                               q6_deq(ds, ql0, qh0, 24u, ql_sh, qh_sh));
    sW[row_l][g + 1u] = float4(q6_deq(ds, ql1, qh1, 0u, ql_sh, qh_sh),
                               q6_deq(ds, ql1, qh1, 8u, ql_sh, qh_sh),
                               q6_deq(ds, ql1, qh1, 16u, ql_sh, qh_sh),
                               q6_deq(ds, ql1, qh1, 24u, ql_sh, qh_sh));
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
#if LDS_SWIZZLE
    const uint sw = row_l & 15u;
    sX[row_l][(g + 0u) ^ sw] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][(g + 1u) ^ sw] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][(g + 2u) ^ sw] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][(g + 3u) ^ sw] = float2(asfloat(xb4.z), asfloat(xb4.w));
#else
    sX[row_l][g + 0u] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = float2(asfloat(xb4.z), asfloat(xb4.w));
#endif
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

    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;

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
#if LDS_SWIZZLE
                const uint kx = kk ^ ty;
                const uint kw = kk ^ tx;
                const float2 x0 = sX[ty + 0u][kx];
                const float2 x1 = sX[ty + 16u][kx];
                const float2 x2 = sX[ty + 32u][kx];
                const float2 x3 = sX[ty + 48u][kx];
#else
                const float2 x0 = sX[ty + 0u][kk];
                const float2 x1 = sX[ty + 16u][kk];
                const float2 x2 = sX[ty + 32u][kk];
                const float2 x3 = sX[ty + 48u][kk];
#endif
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
#if LDS_SWIZZLE
                    const float2 w = sW[tx + 16u * ar][kw];
#else
                    const float2 w = sW[tx + 16u * ar][kk];
#endif
                    acc[ar][0] += w.x * x0.x;
                    acc[ar][0] += w.y * x0.y;
                    acc[ar][1] += w.x * x1.x;
                    acc[ar][1] += w.y * x1.y;
                    acc[ar][2] += w.x * x2.x;
                    acc[ar][2] += w.y * x2.y;
                    acc[ar][3] += w.x * x3.x;
                    acc[ar][3] += w.y * x3.y;
                }
            }
#else
            [unroll]
            for (uint kk = 0u; kk < K_TILE / 4u; ++kk) {
                const float4 x0 = sX[ty + 0u][kk];
                const float4 x1 = sX[ty + 16u][kk];
                const float4 x2 = sX[ty + 32u][kk];
                const float4 x3 = sX[ty + 48u][kk];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    const float4 w = sW[tx + 16u * ar][kk];
                    acc[ar][0] += w.x * x0.x;
                    acc[ar][0] += w.y * x0.y;
                    acc[ar][0] += w.z * x0.z;
                    acc[ar][0] += w.w * x0.w;
                    acc[ar][1] += w.x * x1.x;
                    acc[ar][1] += w.y * x1.y;
                    acc[ar][1] += w.z * x1.z;
                    acc[ar][1] += w.w * x1.w;
                    acc[ar][2] += w.x * x2.x;
                    acc[ar][2] += w.y * x2.y;
                    acc[ar][2] += w.z * x2.z;
                    acc[ar][2] += w.w * x2.w;
                    acc[ar][3] += w.x * x3.x;
                    acc[ar][3] += w.y * x3.y;
                    acc[ar][3] += w.z * x3.z;
                    acc[ar][3] += w.w * x3.w;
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
            const uint row = row0 + tx + 16u * sr;
            const uint col = col0 + ty + 16u * sc;
            if (row < n && col < ncols) {
                float y = acc[sr][sc];
                if ((flags & 1u) != 0u)
                    y += asfloat(Bias.Load(row * 4u));
                if ((flags & 2u) != 0u)
                    y += asfloat(Resid.Load((col * y_stride + row) * 4u));
                if ((flags & 4u) != 0u)
                    y = gelu_tanh(y);
                Y[col * y_stride + row] = y;
            }
        }
    }
}
