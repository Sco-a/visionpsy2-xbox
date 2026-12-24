// Opt-in vectorized-LDS Q4_K x F32 GEMM (row-major LDS, vector loads along k).
//
// Same contract as ggml_d3d12_gemm_q4_k_f32x_pipe.hlsl: 64x64 tile, 256
// threads, 4x4 output sub-tile per thread, K_TILE=32, identical root
// constants, bindings, dispatch, dequant math, software pipeline (next tile's
// raw W/X loads issued before the current tile's FMA), interleaved column map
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
//   c[6]=nchunk=k_dim/256, c[7]=0.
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
    uint nchunk;
    uint pad0;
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

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable. (Verbatim from ggml_d3d12_gemm_q4_k_f32x_pipe.hlsl.)
void get_scale_min_k4_sub(uint sub, uint4 hdr, out uint sc, out uint m) {
    const uint sc_word = (sub & 4u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (sub & 4u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc16 = (sub & 2u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m16  = (sub & 2u) != 0u ? (m_word  >> 16) : m_word;
    sc = ((sub & 1u) != 0u ? (sc16 >> 8) : sc16) & 0xFFu;
    m  = ((sub & 1u) != 0u ? (m16  >> 8) : m16)  & 0xFFu;
}

void load_w_raw(uint k0, uint w_row_base, uint klocal,
                out float d1, out float m1, out uint q0, out uint q1) {
    const uint blk = k0 >> 8;                 // k0 / 256
    const uint sub = (k0 & 255u) >> 5;        // (k0 % 256) / 32, 0..7
    const uint chunk = sub >> 1;              // 64-element chunk, 0..3
    const uint bb = w_row_base + blk * 144u;
    const uint4 hdr = W.Load4(bb);
    const float d = f16tof32(hdr.x & 0xffffu);
    const float dmin = f16tof32(hdr.x >> 16);
    uint sc, m;
    get_scale_min_k4_sub(sub, hdr, sc, m);
    d1 = d * (float)sc;
    m1 = dmin * (float)m;
    const uint qs_off = 16u + chunk * 32u + klocal;
    q0 = W.Load(bb + qs_off);
    q1 = W.Load(bb + qs_off + 4u);
}

void store_w_deq(float d1, float m1, uint q0, uint q1, uint k0, uint row_l, uint klocal) {
    const uint high = ((k0 & 255u) >> 5) & 1u;
    float f[8];
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint wd = i < 4u ? q0 : q1;
        const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
        f[i] = d1 * (float)nib - m1;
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
        {
            float d1_0 = 0.0f;
            float m1_0 = 0.0f;
            uint q0_0 = 0u;
            uint q1_0 = 0u;
            load_w_raw(0u, w_row, klocal, d1_0, m1_0, q0_0, q1_0);
            uint4 xa0;
            uint4 xb0;
            load_x_raw(x_col, xa0, xb0);
            store_w_deq(d1_0, m1_0, q0_0, q1_0, 0u, row_l, klocal);
            store_x_raw(xa0, xb0, row_l, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d1_n = 0.0f;
            float m1_n = 0.0f;
            uint q0_n = 0u;
            uint q1_n = 0u;
            load_w_raw(knext0, w_row, klocal, d1_n, m1_n, q0_n, q1_n);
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
            store_w_deq(d1_n, m1_n, q0_n, q1_n, knext0, row_l, klocal);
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
