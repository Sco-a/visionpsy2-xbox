// Narrow tiled Q4_K x F32 GEMM for speculative verify and short prefill.
// The 64-column tile wastes 8x the FMAs at 8 columns; on GCN2 (1.4 TFLOP/s,
// ~40 GB/s usable) the machine balance is ~10 columns, so an 8/16-column tile
// turns a compute-bound verify into one weight read for up to 16 tokens.
//
// One group: 64 rows x COLS_TILE columns, 256 threads. Weight dequant is the
// same ggml q4_K path as ggml_d3d12_gemm_q4_k_f32x.hlsl (constant shifts).
//
// b0: c[0]=n, c[1]=k_dim, c[2]=ncols, c[3]=w_row_bytes, c[4]=x_stride (bytes),
//     c[5]=y_stride (floats), c[6]=nchunk=k_dim/256, c[7]=0.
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
groupshared float sX[COLS_TILE][LDS_STRIDE];

// Constant shifts only: fxc /O2 miscompiles the unpack with a dynamic index.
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

    // Thread qi owns 8 of the 32 K values of one row; 4 threads per row.
    const uint row_l = tid >> 2;
    const uint qi = tid & 3u;
    const uint klocal = qi * 8u;

    // COLS_TILE*K_TILE elements over 256 threads: 1 for 8, 2 for 16.
    const uint x_count = COLS_TILE / 8u;
    const uint xcol = (tid * x_count) / K_TILE;
    const uint xk = (tid * x_count) % K_TILE;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;
        const uint sub = (k0 & 255u) >> 5;
        const uint high = sub & 1u;

        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint qs_off = 16u + (sub >> 1) * 32u + klocal;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[row_l][klocal + i] = d1 * (float)nib - m1;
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
