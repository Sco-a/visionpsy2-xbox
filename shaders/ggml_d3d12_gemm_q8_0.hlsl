// Tiled Q8_0 x F32 GEMM for prefill: reuse each weight block across 64
// activation columns. block_q8_0 = { half d; int8 qs[32]; } = 34 B, value =
// d * qs[i]. The activation is read directly as F32 from X (u1, host-visible),
// so c[4]=x_stride is BYTES (k_dim*4): no CPU q8_0 quantization/fence.
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 32), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256 (reserved: K_TILE=32 makes one q8_0 block per step,
//   so the loop bound is k_dim; the dword is kept so MMV and GEMM share the
//   same 8-dword layout), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// K_TILE=32 is exactly one block, so blk = k0/32. LDS stride 33 keeps the two
// 64x33 f32 tiles at 16896 B (3 workgroups/CU, no 32-bank conflict). Block rows
// are 34 B: d and qs sit on 2-byte boundaries, hence the unaligned loads.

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

// block_q8_0 is 34 B, so its half and dwords are not 4-byte aligned. fxc's
// early-return form is unstable at /O2 (see ggml_d3d12_common.hlsli); always
// load the two aligned dwords and blend.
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
        const uint blk = k0 >> 5;            // one q8_0 block per 32 weights
        const uint row_l = tid >> 2;         // 64 rows, 4 threads each
        const uint qi = tid & 3u;            // 8 int8 qs and 8 F32 per thread
        const uint klocal = qi * 8u;

        // --- W tile: 8 dequantized weights of this row -----------------------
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

        // --- X tile: 8 raw F32 activations for this column --------------------
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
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
