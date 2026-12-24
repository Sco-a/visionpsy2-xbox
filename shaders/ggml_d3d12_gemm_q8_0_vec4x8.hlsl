// Opt-in 4x8-thread-tile Q8_0 x F32 GEMM (row-major float2 LDS).
//
// Same contract as ggml_d3d12_gemm_q8_0_vec.hlsl (64x64 tile, K_TILE=32,
// root constants, bindings, epilogue flags, dispatch grid), but 128 threads
// per workgroup and a 4x8 output sub-tile per thread instead of 4x4:
//   - rows: tx + 16*sr (sr 0..3), cols: ty + 8*sc (sc 0..7), with
//     tx = tid&15, ty = tid>>4 (0..7);
//   - inner loop per 2 k: 4 W float2 + 8 X float2 = 12 LDS reads for 64 FMA
//     (38 instructions/k, 84% issue ceiling) and 1.5 B of LDS per FMA
//     instead of 2 B, so the LDS bandwidth that capped the 4x4 kernels at
//     ~0.8 TFLOPS drops to 75% of the FMA cycles;
//   - fill: 128 threads each fill two rows (row_l and row_l+32) with the
//     same 4-threads-per-row mapping as the 4x4 kernel, so the dequant math
//     and LDS bank map are unchanged;
//   - output: lanes 0..15 share one column and write 16 consecutive rows,
//     keeping the 64-byte coalesced Y/residual/bias access of the vec2
//     kernel.
// LDS is still 2 * 64 * 34 * 4 = 17408 B, so 3 workgroups fit per CU
// (6 wavefronts/CU). The 32 accumulators plus prefetch registers stay well
// below the VGPR budget for 3 workgroups.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif
#if NUM_THREADS != 128
#error this 4x8 tile variant requires 128 threads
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

groupshared float2 sW[TILE][LDS_SLOTS];
groupshared float2 sX[TILE][LDS_SLOTS];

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
    const uint g = klocal / 2u;
    sW[row_l][g + 0u] = float2(d * (float)sb8(q0, 0u), d * (float)sb8(q0, 8u));
    sW[row_l][g + 1u] = float2(d * (float)sb8(q0, 16u), d * (float)sb8(q0, 24u));
    sW[row_l][g + 2u] = float2(d * (float)sb8(q1, 0u), d * (float)sb8(q1, 8u));
    sW[row_l][g + 3u] = float2(d * (float)sb8(q1, 16u), d * (float)sb8(q1, 24u));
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
    const uint g = klocal / 2u;
    sX[row_l][g + 0u] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = float2(asfloat(xb4.z), asfloat(xb4.w));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][8];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 8u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    const uint row_l0 = tid >> 2; // 0..31
    const uint row_l1 = row_l0 + 32u;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;
    const uint w_row0 = min(row0 + row_l0, n - 1u) * w_row_bytes;
    const uint w_row1 = min(row0 + row_l1, n - 1u) * w_row_bytes;
    const uint x_col0 = min(col0 + row_l0, ncols - 1u) * x_stride + klocal * 4u;
    const uint x_col1 = min(col0 + row_l1, ncols - 1u) * x_stride + klocal * 4u;

    if (k_dim != 0u) {
        {
            float d0, d1;
            uint q00 = 0u, q01 = 0u, q10 = 0u, q11 = 0u;
            load_w_raw(0u, w_row0, klocal, d0, q00, q01);
            load_w_raw(0u, w_row1, klocal, d1, q10, q11);
            uint4 xa0, xb0, xa1, xb1;
            load_x_raw(x_col0, xa0, xb0);
            load_x_raw(x_col1, xa1, xb1);
            store_w_deq(d0, q00, q01, row_l0, klocal);
            store_w_deq(d1, q10, q11, row_l1, klocal);
            store_x_raw(xa0, xb0, row_l0, klocal);
            store_x_raw(xa1, xb1, row_l1, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d0_n, d1_n;
            uint q00_n = 0u, q01_n = 0u, q10_n = 0u, q11_n = 0u;
            load_w_raw(knext0 >> 5, w_row0, klocal, d0_n, q00_n, q01_n);
            load_w_raw(knext0 >> 5, w_row1, klocal, d1_n, q10_n, q11_n);
            uint4 xa0_n, xb0_n, xa1_n, xb1_n;
            load_x_raw(x_col0 + knext0 * 4u, xa0_n, xb0_n);
            load_x_raw(x_col1 + knext0 * 4u, xa1_n, xb1_n);

            [unroll]
            for (uint kk = 0u; kk < K_TILE / 2u; ++kk) {
                const float2 x0 = sX[ty + 0u][kk];
                const float2 x1 = sX[ty + 8u][kk];
                const float2 x2 = sX[ty + 16u][kk];
                const float2 x3 = sX[ty + 24u][kk];
                const float2 x4 = sX[ty + 32u][kk];
                const float2 x5 = sX[ty + 40u][kk];
                const float2 x6 = sX[ty + 48u][kk];
                const float2 x7 = sX[ty + 56u][kk];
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
                    acc[ar][4] += w.x * x4.x;
                    acc[ar][4] += w.y * x4.y;
                    acc[ar][5] += w.x * x5.x;
                    acc[ar][5] += w.y * x5.y;
                    acc[ar][6] += w.x * x6.x;
                    acc[ar][6] += w.y * x6.y;
                    acc[ar][7] += w.x * x7.x;
                    acc[ar][7] += w.y * x7.y;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (!has_next)
                break;
            store_w_deq(d0_n, q00_n, q01_n, row_l0, klocal);
            store_w_deq(d1_n, q10_n, q11_n, row_l1, klocal);
            store_x_raw(xa0_n, xb0_n, row_l0, klocal);
            store_x_raw(xa1_n, xb1_n, row_l1, klocal);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 8u; ++sc) {
            const uint row = row0 + tx + 16u * sr;
            const uint col = col0 + ty + 8u * sc;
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
