// Vectorized-LDS Q4_K x F32 GEMM, 8x8 register tile per thread.
//
// Contract: same root constants b0 (8 dwords: c[0]=n, c[1]=k_dim multiple
// of 256, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride bytes, c[5]=y_stride
// floats, c[6]=unused, c[7]=flags), bindings, dispatch
// (ceil(n/64), ceil(ncols/64), 1), 64x64 tile, 64 threads, 8x8 output
// sub-tile per thread, K_TILE=32, dequant math, pipeline and K summation
// order as ggml_d3d12_gemm_q4_k_f32x_vec.hlsl.
//
// Why the larger tile: the 4x4/256-thread kernel reads 2 B of LDS per FMA,
// which saturates the 128 B/cycle LDS bandwidth at half of the FP32 peak
// (measured ~0.74 TFLOPS). An 8x8 tile halves the LDS traffic per FMA
// (1 B/FMA), so the inner loop can approach the FMA issue limit.
//
// LDS layout: the two 64x32 tiles are row-major along k with a float2 stride
// of 17 (per thread row), same as the vec2 kernel. Bank map: W rows
// tx + 8*ar hit the 16 banks 2*(tx + 8*ar) mod 32 (8 addresses per wave,
// each broadcast to 8 lanes); X rows ty + 8*ac likewise. No conflicts.
//
// Thread ownership: tx = tid & 7 (row group), ty = tid >> 3 (column group);
// rows are tx + 8*sr and columns ty + 8*sc (sr, sc in 0..7). Lanes 0..7 share
// one column and write 8 consecutive rows, so the Y store is a 32-byte
// coalesced segment.
//
// Load phase: 64 threads cover 64 rows x 32 k = 2048 values with 32 values
// per thread: four rows (tid >> 2 + 16*step) at 8 k-values (tid & 3)*8.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif
#if NUM_THREADS != 64
#error this 8x8 vector LDS variant requires 64 threads
#endif
#ifndef GEMM_VEC
#define GEMM_VEC 2
#endif
#if GEMM_VEC != 2
#error the 8x8 variant uses float2 LDS tiles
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
#define LDS_SLOTS 17u
groupshared float2 sW[TILE][LDS_SLOTS];
groupshared float2 sX[TILE][LDS_SLOTS];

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
    const uint blk = k0 >> 8;
    const uint sub = (k0 & 255u) >> 5;
    const uint chunk = sub >> 1;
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
    const uint g = klocal >> 1;
    sW[row_l][g + 0u] = float2(q4_deq(d1, m1, q0, sh + 0u), q4_deq(d1, m1, q0, sh + 8u));
    sW[row_l][g + 1u] = float2(q4_deq(d1, m1, q0, sh + 16u), q4_deq(d1, m1, q0, sh + 24u));
    sW[row_l][g + 2u] = float2(q4_deq(d1, m1, q1, sh + 0u), q4_deq(d1, m1, q1, sh + 8u));
    sW[row_l][g + 3u] = float2(q4_deq(d1, m1, q1, sh + 16u), q4_deq(d1, m1, q1, sh + 24u));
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
    sX[row_l][g + 0u] = float2(asfloat(xa.x), asfloat(xa.y));
    sX[row_l][g + 1u] = float2(asfloat(xa.z), asfloat(xa.w));
    sX[row_l][g + 2u] = float2(asfloat(xb4.x), asfloat(xb4.y));
    sX[row_l][g + 3u] = float2(asfloat(xb4.z), asfloat(xb4.w));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[8][8];
    [unroll]
    for (uint ai = 0; ai < 8u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 8u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    const uint ld_row = tid >> 2;              // 0..15
    const uint klocal = (tid & 3u) * 8u;       // 0,8,16,24

    if (k_dim != 0u) {
        {
            [unroll]
            for (uint s = 0u; s < 4u; ++s) {
                const uint rl = ld_row + 16u * s;
                const uint w_row = min(row0 + rl, n - 1u) * w_row_bytes;
                float d1;
                float m1;
                uint q0;
                uint q1;
                load_w_raw(0u, w_row, klocal, d1, m1, q0, q1);
                store_w_deq(d1, m1, q0, q1, 0u, rl, klocal);
                uint4 xa;
                uint4 xb;
                load_x_raw(min(col0 + rl, ncols - 1u) * x_stride + klocal * 4u, xa, xb);
                store_x_raw(xa, xb, rl, klocal);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d1_n[4];
            float m1_n[4];
            uint q0_n[4];
            uint q1_n[4];
            uint4 xa_n[4];
            uint4 xb_n[4];
            [unroll]
            for (uint s = 0u; s < 4u; ++s) {
                const uint rl = ld_row + 16u * s;
                const uint w_row = min(row0 + rl, n - 1u) * w_row_bytes;
                load_w_raw(knext0, w_row, klocal, d1_n[s], m1_n[s], q0_n[s], q1_n[s]);
                load_x_raw(min(col0 + rl, ncols - 1u) * x_stride + (knext0 + klocal) * 4u,
                           xa_n[s], xb_n[s]);
            }

            [unroll]
            for (uint kk = 0u; kk < K_TILE / 2u; ++kk) {
                float2 w[8];
                [unroll]
                for (uint ar = 0u; ar < 8u; ++ar)
                    w[ar] = sW[tx + 8u * ar][kk];
                [unroll]
                for (uint ac = 0u; ac < 8u; ++ac) {
                    const float2 xv = sX[ty + 8u * ac][kk];
                    [unroll]
                    for (uint ar = 0u; ar < 8u; ++ar) {
                        acc[ar][ac] += w[ar].x * xv.x;
                        acc[ar][ac] += w[ar].y * xv.y;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (!has_next)
                break;
            [unroll]
            for (uint s = 0u; s < 4u; ++s) {
                const uint rl = ld_row + 16u * s;
                store_w_deq(d1_n[s], m1_n[s], q0_n[s], q1_n[s], knext0, rl, klocal);
                store_x_raw(xa_n[s], xb_n[s], rl, klocal);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0; sr < 8u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 8u; ++sc) {
            const uint row = row0 + tx + 8u * sr;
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
