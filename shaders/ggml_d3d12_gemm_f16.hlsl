// Tiled F16 x F32 GEMM for prefill: reuse each weight block across 64
// activation columns. W is a plain ggml_fp16_t array (no blocks, no padding);
// f16tof32 is exact, so the math stays F32 end to end - no 16-bit arithmetic
// anywhere. The activation is read directly as F32 from X (u1, host-visible),
// so c[4]=x_stride is BYTES (k_dim*4): no CPU quantization/fence.
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 16), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256 (reserved: the loop bound is k_dim; the dword is kept
//   so MMV and GEMM share the same 8-dword layout), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// SWAPPED_STORE variant (ggml_conv_2d order: F16 kernel is src[1], F32
// activation is src[0], result is [patches, OC]): same loads and constants,
// but the store is Y[row*y_stride+col] because the ggml layout strides
// patches (col here) inside one OC row. y_stride is node->ne[0] in floats
// for both variants; only the indexing of the store changes.
//
// K_TILE=32 with LDS stride 33 keeps the two 64x33 f32 tiles at 16896 B (3
// workgroups/CU, no 32-bank conflict). K=4304 ends at k0=4288 with 16 valid
// elements: qi=0,1 load, qi=2,3 write zeros (the neutral element of the FMA),
// so the inner MAC loop never carries a branch and the tail cannot read past
// the row.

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
        const uint row_l = tid >> 2;  // 64 rows, 4 threads each
        const uint qi = tid & 3u;     // 8 f16 weights and 8 F32 per thread
        const uint klocal = qi * 8u;
        const bool kin = (k0 + klocal) < k_dim; // K=4304: qi=2,3 in the last tile

        if (kin) {
            // --- W tile: 8 f16 weights = 16 B = one Load4 --------------------
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + (k0 + klocal) * 2u;
            const uint4 wv = W.Load4(bb);
            const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            [unroll]
            for (uint j = 0u; j < 4u; ++j) {
                sW[row_l][klocal + 2u * j] = f16tof32(words[j] & 0xffffu);
                sW[row_l][klocal + 2u * j + 1u] = f16tof32(words[j] >> 16u);
            }

            // --- X tile: 8 raw F32 activations for this column ---------------
            const uint col = min(col0 + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
        } else {
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                sW[row_l][klocal + i] = 0.0f;
                sX[row_l][klocal + i] = 0.0f;
            }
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
#ifdef SWAPPED_STORE
                Y[row * y_stride + col] = acc[sr][sc];
#else
                Y[col * y_stride + row] = acc[sr][sc];
#endif
        }
    }
}
