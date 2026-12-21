// Q8_0 x F32 GEMM, 64x128 supertile.
// Same block_q8_0 and root-constant contract as ggml_d3d12_gemm_q8_0_fast.hlsl.
// One workgroup covers 64 rows x 128 columns with 256 threads. The W tile is
// filled once per K_TILE and reused by two sequential 64-column X tiles.
// Dispatch(ceil(n/64), ceil(ncols/128), 1).
//
// Contract for the production gate: n%64==0, ncols%128==0, k_dim%32==0,
// with nonzero n/ncols/k_dim. The clamps below only cover row/column tails;
// the planner rejects every other shape. LDS remains two 64x33 F32 tiles
// (16896 B).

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
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint wd = i < 4u ? q0 : q1;
        sW[row_l][klocal + i] = d * (float)sb8(wd, (i & 3u) * 8u);
    }
}

void load_x_raw(uint xb, out uint4 xa, out uint4 xb4) {
    if ((xb & 15u) == 0u) {
        xa = X.Load4(xb);
        xb4 = X.Load4(xb + 16u);
    } else {
        xa = uint4(X.Load(xb), X.Load(xb + 4u), X.Load(xb + 8u), X.Load(xb + 12u));
        xb4 = uint4(X.Load(xb + 16u), X.Load(xb + 20u), X.Load(xb + 24u),
                    X.Load(xb + 28u));
    }
}

void store_x_raw(uint4 xa, uint4 xb4, uint row_l, uint klocal) {
    sX[row_l][klocal + 0u] = asfloat(xa.x);
    sX[row_l][klocal + 1u] = asfloat(xa.y);
    sX[row_l][klocal + 2u] = asfloat(xa.z);
    sX[row_l][klocal + 3u] = asfloat(xa.w);
    sX[row_l][klocal + 4u] = asfloat(xb4.x);
    sX[row_l][klocal + 5u] = asfloat(xb4.y);
    sX[row_l][klocal + 6u] = asfloat(xb4.z);
    sX[row_l][klocal + 7u] = asfloat(xb4.w);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    if (n == 0u || ncols == 0u)
        return;
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * 2u * TILE;

    float acc[2][4][4];
    [unroll]
    for (uint tile = 0u; tile < 2u; ++tile) {
        [unroll]
        for (uint ai = 0u; ai < 4u; ++ai) {
            [unroll]
            for (uint aj = 0u; aj < 4u; ++aj)
                acc[tile][ai][aj] = 0.0f;
        }
    }

    const uint wr0 = ty * 4u;
    const uint xc0 = tx;
    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;
    const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        // W is filled once and remains resident for both column tiles.
        float d;
        uint q0 = 0u;
        uint q1 = 0u;
        load_w_raw(k0 >> 5, w_row, klocal, d, q0, q1);
        store_w_deq(d, q0, q1, row_l, klocal);

        [unroll]
        for (uint tile = 0u; tile < 2u; ++tile) {
            const uint col = min(col0 + tile * TILE + row_l, ncols - 1u);
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            uint4 xa;
            uint4 xb4;
            load_x_raw(xb, xa, xb4);
            store_x_raw(xa, xb4, row_l, klocal);
            GroupMemoryBarrierWithGroupSync();

            // Interleaved columns avoid the LDS bank conflict of the v1 map.
            [unroll]
            for (uint k = 0u; k < K_TILE; ++k) {
                float wr[4];
                float xc[4];
                [unroll]
                for (uint lr = 0u; lr < 4u; ++lr)
                    wr[lr] = sW[wr0 + lr][k];
                [unroll]
                for (uint lc = 0u; lc < 4u; ++lc)
                    xc[lc] = sX[xc0 + 16u * lc][k];
                [unroll]
                for (uint ar = 0u; ar < 4u; ++ar) {
                    [unroll]
                    for (uint ac = 0u; ac < 4u; ++ac)
                        acc[tile][ar][ac] += wr[ar] * xc[ac];
                }
            }
            // Publish this tile's output and make sX/sW safe to refill.
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint tile = 0u; tile < 2u; ++tile) {
        [unroll]
        for (uint sr = 0u; sr < 4u; ++sr) {
            [unroll]
            for (uint sc = 0u; sc < 4u; ++sc) {
                const uint row = row0 + wr0 + sr;
                const uint col = col0 + tile * TILE + xc0 + 16u * sc;
                if (row < n && col < ncols)
                    Y[col * y_stride + row] = acc[tile][sr][sc];
            }
        }
    }
}
