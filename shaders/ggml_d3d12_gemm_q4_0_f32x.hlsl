// Tiled Q4_0 x F32 GEMM for prefill: reuse each weight block across 64
// activation columns. The activation is read directly as F32 from X (u1,
// host-visible); c[4]=x_stride is BYTES (k_dim*4). No CPU quantization/fence.
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 32), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/32, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// block_q4_0 is 18 B: half d + 16 qs bytes = 32 weights, value (nibble-8)*d.
// K_TILE=32 is exactly one block, so blk = k0/32. LDS stride 33 keeps the
// two 64x33 f32 tiles at 16896 B (3 workgroups/CU, no 32-bank conflict).

#ifndef NUM_THREADS
#define NUM_THREADS 256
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
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[TILE][LDS_STRIDE];

// block_q4_0 rows are 18 B, so 2/4-byte fields can be unaligned.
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

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 5;                 // one q4_0 block per 32 weights
        const uint row_l = tid >> 2;              // 64 rows, 4 threads each
        const uint qi = tid & 3u;                 // 4 bytes -> 4 lo + 4 hi weights

        // --- W tile: 4 lo + 4 hi dequantized weights from block --------------
        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * 18u;
            const float d = f16tof32(ld16u(bb));
            const uint q = ld32u(bb + 2u + qi * 4u);
            [unroll]
            for (uint j = 0u; j < 4u; ++j) {
                const uint byte = (q >> (j * 8u)) & 0xffu;
                sW[row_l][qi * 4u + j] = d * (float)(int(byte & 0xFu) - 8);
                sW[row_l][16u + qi * 4u + j] = d * (float)(int(byte >> 4) - 8);
            }
        }

        // --- X tile: 8 raw F32 activations for this column --------------------
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + qi * 8u) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[row_l][qi * 8u + i] = asfloat(X.Load(xb + i * 4u));
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wr[lr] = sW[min(ty * 4u + lr, TILE - 1u)][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[min(tx * 4u + lc, TILE - 1u)][k];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
