// Half2-accumulation Q8_0 x F32 GEMM (64x64 tile, 256 threads, 4x4 thread tile).
//
// Same root constants, bindings, dispatch, epilogue flags and summation order
// as ggml_d3d12_gemm_q8_0_vec.hlsl. The LDS tiles hold half2 pairs (one pair
// per two k values), the inner loop issues 16 packed half2 FMAs per k pair
// instead of 32 scalar FMAs, and the half2 partials are promoted to float
// accumulators once per K_TILE (32 k values), which bounds the half rounding
// error while keeping the FMA rate at the packed rate the One S probe measured.
//
// LDS: sW[64][17] and sX[64][17] half2 = 4352 + 4352 B per workgroup (half the
// vec2 kernel), so more workgroups fit per CU. Same bank map as vec2.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this half2 Q8_0 GEMM requires 256 threads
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

float gelu_tanh(float x) {
    const float t = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    const float th = 1.0f - 2.0f / (exp(2.0f * t) + 1.0f);
    return 0.5f * x * (1.0f + th);
}

#define TILE 64u
#define K_TILE 32u
#define LDS_SLOTS 17u

groupshared half2 sW[TILE][LDS_SLOTS];
groupshared half2 sX[TILE][LDS_SLOTS];

half2 h2(float lo, float hi) {
    return (half2)float2(lo, hi);
}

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
    const uint g = klocal >> 1;
    sW[row_l][g + 0u] = h2(d * (float)sb8(q0, 0u), d * (float)sb8(q0, 8u));
    sW[row_l][g + 1u] = h2(d * (float)sb8(q0, 16u), d * (float)sb8(q0, 24u));
    sW[row_l][g + 2u] = h2(d * (float)sb8(q1, 0u), d * (float)sb8(q1, 8u));
    sW[row_l][g + 3u] = h2(d * (float)sb8(q1, 16u), d * (float)sb8(q1, 24u));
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
    const uint g = klocal >> 1;
    sX[row_l][g + 0u] = h2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = h2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = h2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = h2(asfloat(xb4.z), asfloat(xb4.w));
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

            half2 pacc[4][4];
            [unroll]
            for (uint pr = 0u; pr < 4u; ++pr) {
                [unroll]
                for (uint pc = 0u; pc < 4u; ++pc)
                    pacc[pr][pc] = half2(0.0f, 0.0f);
            }

            [unroll]
            for (uint kk = 0u; kk < K_TILE / 2u; ++kk) {
                const half2 x0 = sX[ty + 0u][kk];
                const half2 x1 = sX[ty + 16u][kk];
                const half2 x2 = sX[ty + 32u][kk];
                const half2 x3 = sX[ty + 48u][kk];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    const half2 w = sW[tx + 16u * ar][kk];
                    pacc[ar][0] = mad(w, x0, pacc[ar][0]);
                    pacc[ar][1] = mad(w, x1, pacc[ar][1]);
                    pacc[ar][2] = mad(w, x2, pacc[ar][2]);
                    pacc[ar][3] = mad(w, x3, pacc[ar][3]);
                }
            }
            [unroll]
            for (uint sr = 0u; sr < 4u; ++sr) {
                [unroll]
                for (uint sc = 0u; sc < 4u; ++sc) {
                    const float2 v = (float2)pacc[sr][sc];
                    acc[sr][sc] += v.x + v.y;
                }
            }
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
