// Narrow tiled Q8_0 x F32 GEMM (8/16 columns) for SmolVLM prefill and
// speculative verify. Same dequant as ggml_d3d12_gemm_q8_0.hlsl (34 B block:
// half d + int8 qs[32]); one 32-element block per K_TILE.
//
// b0: c[0]=n, c[1]=k_dim (multiple of 32), c[2]=ncols, c[3]=w_row_bytes,
//     c[4]=x_stride (bytes), c[5]=y_stride (floats), c[6]=unused, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/COLS_TILE), 1).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#ifndef COLS_TILE
#define COLS_TILE 16
#endif
#if COLS_TILE == 8
#define RPT 2
#elif COLS_TILE == 16
#define RPT 4
#elif COLS_TILE == 32
#define RPT 8
#else
#error unsupported COLS_TILE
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
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[COLS_TILE][LDS_STRIDE];

uint ld16u(uint a) {
    return (W.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xffffu;
}

uint ld32u(uint a) {
    const uint lo = W.Load(a & ~3u);
    const uint hi = W.Load((a & ~3u) + 4u);
    const uint sh = (a & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & mask);
}

int sb8(uint v, uint shift) {
    const int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid % COLS_TILE;
    const uint ty = tid / COLS_TILE;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * COLS_TILE;

    float acc[RPT];
    [unroll]
    for (uint r = 0; r < RPT; ++r)
        acc[r] = 0.0f;

    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;

    const uint x_count = COLS_TILE / 8u;
    const uint xcol = (tid * x_count) / K_TILE;
    const uint xk = (tid * x_count) % K_TILE;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 5;

        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * 34u;
            const float d = f16tof32(ld16u(bb));
            const uint q0 = ld32u(bb + 2u + klocal);
            const uint q1 = ld32u(bb + 6u + klocal);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                sW[row_l][klocal + i] = d * (float)sb8(wd, (i & 3u) * 8u);
            }
        }

        {
            const uint col = min(col0 + xcol, ncols - 1u);
            const uint xb = col * x_stride + (k0 + xk) * 4u;
            [unroll]
            for (uint i = 0u; i < x_count; ++i)
                sX[xcol][xk + i] = asfloat(X.Load(xb + i * 4u));
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            const float xc = sX[tx][k];
            [unroll]
            for (uint r = 0; r < RPT; ++r)
                acc[r] += sW[ty * RPT + r][k] * xc;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint s = 0u; s < RPT; ++s) {
        const uint row = row0 + ty * RPT + s;
        const uint col = col0 + tx;
        if (row < n && col < ncols)
            Y[col * y_stride + row] = acc[s];
    }
}
