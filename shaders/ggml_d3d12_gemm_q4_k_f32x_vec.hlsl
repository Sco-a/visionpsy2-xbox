// Vectorized-LDS Q4_K x F32 GEMM (row-major LDS, vector loads along k).
//
// Contract: same root constants b0 (8 dwords: c[0]=n, c[1]=k_dim multiple
// of 256, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride bytes, c[5]=y_stride
// floats, c[6]=nchunk=k_dim/256, c[7]=0), bindings, dispatch
// (ceil(n/64), ceil(ncols/64), 1), 64x64 tile, 256 threads, 4x4 output
// sub-tile per thread, K_TILE=32, dequant math, pipeline and K summation
// order as ggml_d3d12_gemm_q4_k_f32x_pipe.hlsl.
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
    uint nchunk;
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

float q4_deq(float d1, float m1, uint wd, uint sh) {
    return d1 * (float)((wd >> sh) & 0xFu) - m1;
}

void store_w_deq(float d1, float m1, uint q0, uint q1, uint k0, uint row_l, uint klocal) {
    const uint sh = (((k0 & 255u) >> 5) & 1u) * 4u;
    const uint g = klocal / GEMM_VEC;
#if GEMM_VEC == 2
#if LDS_SWIZZLE
    const uint sw = row_l & 15u;
    sW[row_l][(g + 0u) ^ sw] = float2(q4_deq(d1, m1, q0, sh + 0u), q4_deq(d1, m1, q0, sh + 8u));
    sW[row_l][(g + 1u) ^ sw] = float2(q4_deq(d1, m1, q0, sh + 16u), q4_deq(d1, m1, q0, sh + 24u));
    sW[row_l][(g + 2u) ^ sw] = float2(q4_deq(d1, m1, q1, sh + 0u), q4_deq(d1, m1, q1, sh + 8u));
    sW[row_l][(g + 3u) ^ sw] = float2(q4_deq(d1, m1, q1, sh + 16u), q4_deq(d1, m1, q1, sh + 24u));
#else
    sW[row_l][g + 0u] = float2(q4_deq(d1, m1, q0, sh + 0u), q4_deq(d1, m1, q0, sh + 8u));
    sW[row_l][g + 1u] = float2(q4_deq(d1, m1, q0, sh + 16u), q4_deq(d1, m1, q0, sh + 24u));
    sW[row_l][g + 2u] = float2(q4_deq(d1, m1, q1, sh + 0u), q4_deq(d1, m1, q1, sh + 8u));
    sW[row_l][g + 3u] = float2(q4_deq(d1, m1, q1, sh + 16u), q4_deq(d1, m1, q1, sh + 24u));
#endif
#else
    sW[row_l][g + 0u] = float4(q4_deq(d1, m1, q0, sh + 0u), q4_deq(d1, m1, q0, sh + 8u),
                               q4_deq(d1, m1, q0, sh + 16u), q4_deq(d1, m1, q0, sh + 24u));
    sW[row_l][g + 1u] = float4(q4_deq(d1, m1, q1, sh + 0u), q4_deq(d1, m1, q1, sh + 8u),
                               q4_deq(d1, m1, q1, sh + 16u), q4_deq(d1, m1, q1, sh + 24u));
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
            store_w_deq(d1_n, m1_n, q0_n, q1_n, knext0, row_l, klocal);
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
