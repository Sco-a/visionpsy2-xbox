// Batched F32 x F32 attention GEMM for the CLIP encoder.
// Y[n,m,h] = sum_{k<K} W[k,n,h] * X[k,m,h], for h < H.
// W = [K,N,H], X = [K,M,H], Y = [N,M,H] contiguous. Dim-0 stride is 4 bytes.
// kq:  W=k [64,1024,12], X=q [64,1024,12], Y=[1024,1024,12].
// kqv: W=v [1024,64,12], X=kq [1024,1024,12], Y=[64,1024,12].
//
// Root constants b0 (8 dwords, shared layout):
//   c[0]=K, c[1]=N, c[2]=M, c[3]=H,
//   c[4]=w1 (W nb1, bytes), c[5]=w2 (W nb2, bytes),
//   c[6]=x1 (X nb1, bytes), c[7]=x2 (X nb2, bytes).
// Dispatch(ceil(N/64), ceil(M/64), H).
// 256 threads, 16x16; each thread owns a 4x4 output sub-tile.
// TILE=64, K_TILE=32, LDS stride 33: two 64x33 f32 tiles = 16896 B.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint K;
    uint N;
    uint M;
    uint H;
    uint w1;
    uint w2;
    uint x1;
    uint x2;
};

ByteAddressBuffer W : register(t0);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer X : register(u1);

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
    const uint head = gid.z;
    const uint w_head = head * w2;
    const uint x_head = head * x2;
    const uint y_head = head * (N * M);

    float acc[4][4];
    [unroll]
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint lane = tid >> 2;   // 64 W rows, 64 X columns
        const uint qi = tid & 3u;     // 8 floats per thread per tile
        const uint kl = qi * 8u;

        // W tile: [lane, kl .. kl+7]
        {
            const uint row = min(row0 + lane, N - 1u);
            const uint kk0 = k0 + kl;
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint kk = kk0 + i;
                const uint safe = min(kk, K - 1u);
                sW[lane][kl + i] =
                    kk < K ? asfloat(W.Load(row * w1 + w_head + safe * 4u)) : 0.0f;
            }
        }

        // X tile: [lane, kl .. kl+7]
        {
            const uint col = min(col0 + lane, M - 1u);
            const uint kk0 = k0 + kl;
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint kk = kk0 + i;
                const uint safe = min(kk, K - 1u);
                sX[lane][kl + i] =
                    kk < K ? asfloat(X.Load(col * x1 + x_head + safe * 4u)) : 0.0f;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint lr = 0u; lr < 4u; ++lr)
                wr[lr] = sW[min(ty * 4u + lr, TILE - 1u)][k];
            [unroll]
            for (uint lc = 0u; lc < 4u; ++lc)
                xc[lc] = sX[min(tx * 4u + lc, TILE - 1u)][k];
            [unroll]
            for (uint ar = 0u; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0u; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0u; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0u; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx * 4u + sc;
            if (row < N && col < M)
                Y[y_head + col * N + row] = acc[sr][sc];
        }
    }
}
