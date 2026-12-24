// Opt-in vectorized-LDS Q8_0 x F32 GEMM (row-major LDS, vector loads along k).
//
// Same contract as ggml_d3d12_gemm_q8_0_fast.hlsl: 64x64 tile, 256 threads,
// one thread owns a 4x4 output sub-tile, K_TILE=32. The fill, the software
// pipeline (next tile's raw W/X loads issued before the current tile's FMA),
// the interleaved column map (tx + 16*lc), the epilogue and the K summation
// order are unchanged.
//
// Only the LDS geometry changes: the two 64x32 tiles are stored row-major as
// vectors along k (float2 with stride 34, or float4 with stride 36), so the
// inner loop reads each W/X vector with one ds_read_b64/b128 instead of two
// or four scalar loads. Instructions per k drop from 24 to 20 (float2) or 18
// (float4); 3 workgroups/CU still fit in 64 KiB LDS (17408 / 18432 B).
//
// GEMM_VEC=4 also uses a strided row ownership (row = ty + 16*sr instead of
// ty*4 + sr): with the 36-float stride the four W rows of a wavefront then
// land on distinct bank quads, avoiding the 2-way conflict the contiguous
// mapping would hit. Both maps are permutations of the same 4x4 tile, and
// the K order per output is unchanged.
//
// Root constants b0 (8 dwords), identical to gemm_q8_0_fast:
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 32), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk (reserved, unused), c[7]=epilogue flags
//   (bit0 bias in t1, bit1 residual in t2, bit2 GELU).
// Dispatch(ceil(n/64), ceil(ncols/64), 1) -- PSO swap only.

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

#if GEMM_VEC == 2
#define LDS_SLOTS 17u // 34 floats/row, float2 aligned
groupshared float2 sW[TILE][LDS_SLOTS];
groupshared float2 sX[TILE][LDS_SLOTS];
#else
#define LDS_SLOTS 9u // 36 floats/row, float4 aligned
groupshared float4 sW[TILE][LDS_SLOTS];
groupshared float4 sX[TILE][LDS_SLOTS];
#endif

// block_q8_0 is 34 B, so its half and dwords are not 4-byte aligned. Same
// aligned-window funnels as gemm_q8_0_fast.
uint ld16u(uint a) {
    return (W.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xffffu;
}

uint ld32u(uint a) {
    const uint2 v = W.Load2(a & ~3u);
    const uint sh = (a & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (v.x >> sh) | ((v.y << ((32u - sh) & 31u)) & mask);
}

int sb8(uint v, uint shift) {
    const int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

void load_w_raw(uint blk, uint w_row, uint klocal, out float d, out uint q0, out uint q1) {
    const uint bb = w_row + blk * 34u;
    d = f16tof32(ld16u(bb));
    const uint qs = bb + 2u + klocal;
    if ((qs & 7u) == 0u) {
        const uint2 seg = W.Load2(qs);
        q0 = seg.x;
        q1 = seg.y;
    } else {
        q0 = ld32u(qs);
        q1 = ld32u(qs + 4u);
    }
}

void store_w_deq(float d, uint q0, uint q1, uint row_l, uint klocal) {
    float f[8];
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint wd = i < 4u ? q0 : q1;
        f[i] = d * (float)sb8(wd, (i & 3u) * 8u);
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
    const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;
    const uint x_col = min(col0 + row_l, ncols - 1u) * x_stride + klocal * 4u;
#if GEMM_VEC == 4
    // Strided rows: rows ty + 16*ar keep the four wavefront W rows on
    // distinct bank quads with the 36-float LDS stride.
    const uint wr0 = ty;
    const uint row_step = 16u;
#else
    const uint wr0 = ty * 4u;
    const uint row_step = 1u;
#endif

    if (k_dim != 0u) {
        {
            float d0;
            uint q0_0 = 0u;
            uint q1_0 = 0u;
            load_w_raw(0u, w_row, klocal, d0, q0_0, q1_0);
            uint4 xa0;
            uint4 xb0;
            load_x_raw(x_col, xa0, xb0);
            store_w_deq(d0, q0_0, q1_0, row_l, klocal);
            store_x_raw(xa0, xb0, row_l, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d_n;
            uint q0_n = 0u;
            uint q1_n = 0u;
            load_w_raw(knext0 >> 5, w_row, klocal, d_n, q0_n, q1_n);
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
            store_w_deq(d_n, q0_n, q1_n, row_l, klocal);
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
