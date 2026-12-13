// Q8_0 x F32 GEMM v2 for prefill (P1.2). Same contract as
// ggml_d3d12_gemm_q8_0.hlsl: W is block_q8_0 rows (34 B), X is raw F32 read
// through u1, Y is [ncols, n]. One group covers 64 rows x 64 columns; 256
// threads, 4x4 outputs per thread.
//
// The LDS tiles are transposed to [K_TILE][TILE/4] float4. The inner loop then
// reads one float4 of W rows and one float4 of X columns per k (two
// ds_read_b128) instead of eight scalar ds_read_b32, which is the P1.2 win on
// GCN2. The fill assigns each thread one 4-row group and two k values, so the
// shared stores are whole float4s (no dynamic vector component writes).
//
// b0: c[0]=n, c[1]=k_dim, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride (bytes),
// c[5]=y_stride (floats), c[6] reserved, c[7] 0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).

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
#define Q4 16u

groupshared float4 sW[K_TILE][Q4];
groupshared float4 sX[K_TILE][Q4];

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
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    // Each thread owns one group of four rows/columns and two k values. The
    // 256 threads cover all 16 groups x 16 k pairs.
    const uint g4 = tid & 15u;
    const uint kq = tid >> 4;
    const uint kk0 = kq * 2u;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 5;
        const uint kk = k0 + kk0;

        // --- W tile: four rows, two k values, one q8_0 word per row ----------
        {
            float w0[4], w1[4];
            [unroll]
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint row = min(row0 + g4 * 4u + rr, n - 1u);
                const uint bb = row * w_row_bytes + blk * 34u;
                const float d = f16tof32(ld16u(bb));
                float v0 = 0.0f, v1 = 0.0f;
                if (kk < k_dim) {
                    const uint word = ld32u(bb + 2u + (kk0 & ~3u));
                    const uint sh = (kk0 & 3u) * 8u;
                    v0 = d * (float)sb8(word, sh);
                    if (kk + 1u < k_dim)
                        v1 = d * (float)sb8(word, sh + 8u);
                }
                w0[rr] = v0;
                w1[rr] = v1;
            }
            sW[kk0][g4] = float4(w0[0], w0[1], w0[2], w0[3]);
            sW[kk0 + 1u][g4] = float4(w1[0], w1[1], w1[2], w1[3]);
        }

        // --- X tile: four columns, two k values -------------------------------
        {
            float x0[4], x1[4];
            [unroll]
            for (uint cc = 0u; cc < 4u; ++cc) {
                const uint col = min(col0 + g4 * 4u + cc, ncols - 1u);
                const uint xb = col * x_stride + kk * 4u;
                float v0 = 0.0f, v1 = 0.0f;
                if (kk < k_dim) {
                    v0 = asfloat(X.Load(xb));
                    if (kk + 1u < k_dim)
                        v1 = asfloat(X.Load(xb + 4u));
                }
                x0[cc] = v0;
                x1[cc] = v1;
            }
            sX[kk0][g4] = float4(x0[0], x0[1], x0[2], x0[3]);
            sX[kk0 + 1u][g4] = float4(x1[0], x1[1], x1[2], x1[3]);
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            const float4 wr = sW[k][ty];
            const float4 xc = sX[k][tx];
            acc[0][0] += wr.x * xc.x;
            acc[0][1] += wr.x * xc.y;
            acc[0][2] += wr.x * xc.z;
            acc[0][3] += wr.x * xc.w;
            acc[1][0] += wr.y * xc.x;
            acc[1][1] += wr.y * xc.y;
            acc[1][2] += wr.y * xc.z;
            acc[1][3] += wr.y * xc.w;
            acc[2][0] += wr.z * xc.x;
            acc[2][1] += wr.z * xc.y;
            acc[2][2] += wr.z * xc.z;
            acc[2][3] += wr.z * xc.w;
            acc[3][0] += wr.w * xc.x;
            acc[3][1] += wr.w * xc.y;
            acc[3][2] += wr.w * xc.z;
            acc[3][3] += wr.w * xc.w;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0u; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
