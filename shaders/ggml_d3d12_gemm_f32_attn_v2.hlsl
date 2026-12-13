// Batched F32 x F32 attention GEMM v2 for the CLIP encoder (P1.2).
// Y[n,m,h] = sum_{k<K} W[k,n,h] * X[k,m,h], for h < H.
// W = [K,N,H], X = [K,M,H], Y = [N,M,H] contiguous. Dim-0 stride is 4 bytes.
// Same contract and dispatch as ggml_d3d12_gemm_f32_attn.hlsl:
//   b0: c[0]=K, c[1]=N, c[2]=M, c[3]=H, c[4]=w1, c[5]=w2, c[6]=x1, c[7]=x2.
//   Dispatch(ceil(N/64), ceil(M/64), H).
//
// The LDS tiles are transposed to [K_TILE][TILE/4] float4, so the inner loop
// reads one float4 of W rows and one of X columns per k (two ds_read_b128)
// instead of eight scalar ds_read_b32. The fill assigns each thread one 4-row
// group and two k values, keeping the shared stores as whole float4s.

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
#define Q4 16u

groupshared float4 sW[K_TILE][Q4];
groupshared float4 sX[K_TILE][Q4];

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

    const uint g4 = tid & 15u;
    const uint kq = tid >> 4;
    const uint kk0 = kq * 2u;

    for (uint k0 = 0u; k0 < K; k0 += K_TILE) {
        const uint kk = k0 + kk0;

        // --- W tile: four N rows, two k values -------------------------------
        {
            float wv0[4], wv1[4];
            [unroll]
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint row = min(row0 + g4 * 4u + rr, N - 1u);
                float v0 = 0.0f, v1 = 0.0f;
                if (kk < K) {
                    const uint base = row * w1 + w_head + kk * 4u;
                    v0 = asfloat(W.Load(base));
                    if (kk + 1u < K)
                        v1 = asfloat(W.Load(base + 4u));
                }
                wv0[rr] = v0;
                wv1[rr] = v1;
            }
            sW[kk0][g4] = float4(wv0[0], wv0[1], wv0[2], wv0[3]);
            sW[kk0 + 1u][g4] = float4(wv1[0], wv1[1], wv1[2], wv1[3]);
        }

        // --- X tile: four M columns, two k values ----------------------------
        {
            float xv0[4], xv1[4];
            [unroll]
            for (uint cc = 0u; cc < 4u; ++cc) {
                const uint col = min(col0 + g4 * 4u + cc, M - 1u);
                float v0 = 0.0f, v1 = 0.0f;
                if (kk < K) {
                    const uint base = col * x1 + x_head + kk * 4u;
                    v0 = asfloat(X.Load(base));
                    if (kk + 1u < K)
                        v1 = asfloat(X.Load(base + 4u));
                }
                xv0[cc] = v0;
                xv1[cc] = v1;
            }
            sX[kk0][g4] = float4(xv0[0], xv0[1], xv0[2], xv0[3]);
            sX[kk0 + 1u][g4] = float4(xv1[0], xv1[1], xv1[2], xv1[3]);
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
            if (row < N && col < M)
                Y[y_head + col * N + row] = acc[sr][sc];
        }
    }
}
