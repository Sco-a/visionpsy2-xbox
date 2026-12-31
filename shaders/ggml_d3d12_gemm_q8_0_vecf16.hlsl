// Vectorized-LDS F16 x F32 GEMM (row-major LDS, vector loads along k).
//
// Contract: same root constants b0 (8 dwords), bindings, dispatch
// (ceil(n/64), ceil(ncols/64), 1), 64x64 tile, 256 threads, 4x4 output
// sub-tile per thread, K_TILE=32, epilogue flags (c[7]: bit0 bias in t1,
// bit1 residual in t2, bit2 GELU). W is a plain row-major F16 mirror of a
// Q8_0 tensor: f16tof32 is exact, so the math stays F32 end to end and the
// K summation order matches ggml_d3d12_gemm_q8_0_vec.hlsl.
//
// LDS layout: the two 64x32 tiles are row-major along k with a float2 stride
// of 17 (17408 B total). Three workgroups fit in 64 KiB LDS per CU.
//
// Thread ownership: tx = tid & 15, ty = tid >> 4; rows are tx + 16*sr and
// columns are ty + 16*sc (sr, sc in 0..3). Lanes 0..15 share one column and
// write 16 consecutive rows, so Y stores, residual loads and bias loads are
// 64-byte coalesced segments. The LDS bank map is conflict-free: W rows
// tx+16*ar hit 16 distinct banks and X rows ty+16*ac broadcast four distinct
// addresses per wavefront.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 32), c[2]=ncols,
//   c[3]=w_row_bytes (k_dim * 2, F16), c[4]=x_stride (BYTES, K*4),
//   c[5]=y_stride (floats), c[6]=nchunk (reserved, unused),
//   c[7]=epilogue flags.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this vector LDS variant requires 256 threads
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

void store_y(uint row, uint col, float y) {
    if (row < n && col < ncols) {
        if ((flags & 1u) != 0u)
            y += asfloat(Bias.Load(row * 4u));
        if ((flags & 2u) != 0u)
            y += asfloat(Resid.Load((col * y_stride + row) * 4u));
        if ((flags & 4u) != 0u)
            y = gelu_tanh(y);
        Y[col * y_stride + row] = y;
    }
}

#define TILE 64u
#define K_TILE 32u
#define LDS_SLOTS 17u

groupshared float2 sW[TILE][LDS_SLOTS];
groupshared float2 sX[TILE][LDS_SLOTS];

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
    const uint g = klocal / 2u;
    sX[row_l][g + 0u] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = float2(asfloat(xb4.z), asfloat(xb4.w));
}

// Eight F16 weights (16 B) per thread, dequantized to four float2 LDS slots.
void store_w_f16(uint4 wv, uint row_l, uint klocal) {
    const uint g = klocal / 2u;
    sW[row_l][g + 0u] = float2(f16tof32(wv.x & 0xffffu), f16tof32(wv.x >> 16));
    sW[row_l][g + 1u] = float2(f16tof32(wv.y & 0xffffu), f16tof32(wv.y >> 16));
    sW[row_l][g + 2u] = float2(f16tof32(wv.z & 0xffffu), f16tof32(wv.z >> 16));
    sW[row_l][g + 3u] = float2(f16tof32(wv.w & 0xffffu), f16tof32(wv.w >> 16));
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
    const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;
    const uint x_col = min(col0 + row_l, ncols - 1u) * x_stride + klocal * 4u;

    if (k_dim != 0u) {
        {
            const uint4 wv0 = W.Load4(w_row + klocal * 2u);
            uint4 xa0;
            uint4 xb0;
            load_x_raw(x_col, xa0, xb0);
            store_w_f16(wv0, row_l, klocal);
            store_x_raw(xa0, xb0, row_l, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            const uint4 wv_n = W.Load4(w_row + (knext0 + klocal) * 2u);
            uint4 xa_n;
            uint4 xb_n;
            load_x_raw(x_col + knext0 * 4u, xa_n, xb_n);

            [unroll]
            for (uint kk = 0u; kk < K_TILE / 2u; ++kk) {
                const float2 x0 = sX[ty + 0u][kk];
                const float2 x1 = sX[ty + 16u][kk];
                const float2 x2 = sX[ty + 32u][kk];
                const float2 x3 = sX[ty + 48u][kk];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    const float2 w = sW[tx + 16u * ar][kk];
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
            GroupMemoryBarrierWithGroupSync();
            if (!has_next)
                break;
            store_w_f16(wv_n, row_l, klocal);
            store_x_raw(xa_n, xb_n, row_l, klocal);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0u; sc < 4u; ++sc) {
            const uint row = row0 + tx + 16u * sr;
            const uint col = col0 + ty + 16u * sc;
            store_y(row, col, acc[sr][sc]);
        }
    }
}
