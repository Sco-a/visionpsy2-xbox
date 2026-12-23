// PROTOTYPE -- NOT WIRED YET. Q4_K x F32 GEMM v2: transposed float4 LDS
// tiles so the inner loop issues two ds_read_b128 per k instead of eight
// scalar ds_read_b32 (the ggml_d3d12_gemm_q8_0_v2.hlsl layout, here with the
// H78 software pipeline and the Q4_K fill kept vectorized).
//
// Numerical contract with ggml_d3d12_gemm_q4_k_f32x.hlsl (ROWS_TILE=64):
// identical root constants (b0), resource bindings, dispatch
// (ceil(n/64), ceil(ncols/64), 1), K summation order (k0 ascending, k=0..31
// ascending inside a tile), dequant math and output layout. Only the LDS
// layout, the thread-to-output mapping and the fill mapping change; every
// output element sums the same products in the same order, so the result is
// expected bit-identical (the H64 parity argument).
//
// LDS layout: both tiles are stored transposed as [K_TILE][TILE/4] float4.
//   sW[k][g] = rows 4g..4g+3 at k (4 consecutive W rows)
//   sX[k][g] = cols 4g..4g+3 at k (4 consecutive X columns)
// The compute lane (ty = row group, tx = column group) reads sW[k][ty] and
// sX[k][tx]: one ds_read_b128 each, 2 LDS instructions per k for the same
// 16 FMA. The W read broadcasts (4 distinct float4 addresses per wave, 16
// lanes each); the X read has 16 distinct addresses, which is exactly the
// 128 B/clk bank bandwidth, not a conflict.
//
// Fill mapping: thread (g4 = tid&15, kq = tid>>4) owns row/column group g4
// and the k pair kk0 = 2*kq, so every shared store is a whole float4:
//   W: 4 rows x 2 k -> 2 x float4 per row group (one per k)
//   X: 4 cols x 2 k -> 2 x float4 per column group (one per k)
// The W header (16 B) and qs dword are per row, so a fill thread loads 4
// headers + 4 qs dwords per tile (vs 1 + 2 in the row-major fill); the
// headers are coalesced across the 16 threads of the group. X uses Load2
// when x_stride is 8 B aligned (always on the dispatched shapes), with the
// scalar fallback otherwise.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256, c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// K_TILE=32 with [32][16] float4 tiles: 2 x 8192 B = 16384 B, so three
// workgroups stay resident per CU (the same occupancy as the scalar form).
//
// Register note: the pipeline keeps the next tile's 4 qs dwords + 4 X pairs
// (12 registers) live on top of acc[4][4]; the 4 headers are loaded after the
// compute barrier, not prefetched.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this kernel requires 256 threads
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
#define G4 16u // TILE / 4 float4 slots per k

groupshared float4 sW[K_TILE][G4];
groupshared float4 sX[K_TILE][G4];

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable. (Verbatim from ggml_d3d12_gemm_q4_k_f32x.hlsl.)
void get_scale_min_k4_sub(uint sub, uint4 hdr, out uint sc, out uint m) {
    const uint sc_word = (sub & 4u) != 0u
        ? ((hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u))
        : (hdr.y & 0x3F3F3F3Fu);
    const uint m_word = (sub & 4u) != 0u
        ? (((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u))
        : (hdr.z & 0x3F3F3F3Fu);
    const uint sc16 = (sub & 2u) != 0u ? (sc_word >> 16) : sc_word;
    const uint m16 = (sub & 2u) != 0u ? (m_word >> 16) : m_word;
    sc = ((sub & 1u) != 0u ? (sc16 >> 8) : sc16) & 0xFFu;
    m = ((sub & 1u) != 0u ? (m16 >> 8) : m16) & 0xFFu;
}

// Raw prefetch of one K_TILE: the four qs dwords (one per row of the thread's
// row group) and the four X pairs (two k values per column of the column
// group). Same addresses the store phase below would read; issuing them one
// tile early hides the memory latency under the compute.
void load_raw(uint k0, uint row0, uint col0, uint g4, uint kk0,
              out uint qw0, out uint qw1, out uint qw2, out uint qw3,
              out uint2 xv0, out uint2 xv1, out uint2 xv2, out uint2 xv3) {
    const uint blk = k0 >> 8;
    const uint chunk = ((k0 & 255u) >> 5) >> 1;
    const uint qs = 16u + chunk * 32u + (kk0 & ~3u);
    qw0 = W.Load(min(row0 + g4 * 4u + 0u, n - 1u) * w_row_bytes + blk * 144u + qs);
    qw1 = W.Load(min(row0 + g4 * 4u + 1u, n - 1u) * w_row_bytes + blk * 144u + qs);
    qw2 = W.Load(min(row0 + g4 * 4u + 2u, n - 1u) * w_row_bytes + blk * 144u + qs);
    qw3 = W.Load(min(row0 + g4 * 4u + 3u, n - 1u) * w_row_bytes + blk * 144u + qs);
    const uint kb = (k0 + kk0) * 4u;
    // Each of the four columns is clamped on its own: the last column tile of
    // an ncols=307 dispatch has 51 useful columns of 64, and the original
    // fill clamps per thread the same way.
    const uint xb0 = min(col0 + g4 * 4u + 0u, ncols - 1u) * x_stride + kb;
    const uint xb1 = min(col0 + g4 * 4u + 1u, ncols - 1u) * x_stride + kb;
    const uint xb2 = min(col0 + g4 * 4u + 2u, ncols - 1u) * x_stride + kb;
    const uint xb3 = min(col0 + g4 * 4u + 3u, ncols - 1u) * x_stride + kb;
    if ((x_stride & 7u) == 0u) {
        xv0 = X.Load2(xb0);
        xv1 = X.Load2(xb1);
        xv2 = X.Load2(xb2);
        xv3 = X.Load2(xb3);
    } else {
        xv0 = uint2(X.Load(xb0), X.Load(xb0 + 4u));
        xv1 = uint2(X.Load(xb1), X.Load(xb1 + 4u));
        xv2 = uint2(X.Load(xb2), X.Load(xb2 + 4u));
        xv3 = uint2(X.Load(xb3), X.Load(xb3 + 4u));
    }
}

// Dequantize + LDS store for one K_TILE from the prefetched raw registers.
// The W math is the original fill verbatim (header, d/dmin, scale unpack,
// d1*nib - m1); only the destination is the transposed float4 tile.
void store_tile(uint k0, uint row0, uint g4, uint kk0,
                uint qw0, uint qw1, uint qw2, uint qw3,
                uint2 xv0, uint2 xv1, uint2 xv2, uint2 xv3) {
    const uint blk = k0 >> 8;
    const uint sub = (k0 & 255u) >> 5;
    const uint sh = (kk0 & 3u) * 8u + ((sub & 1u) != 0u ? 4u : 0u);
    const uint qws[4] = {qw0, qw1, qw2, qw3};
    float w0[4];
    float w1[4];
    [unroll]
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint row = min(row0 + g4 * 4u + rr, n - 1u);
        const uint bb = row * w_row_bytes + blk * 144u;
        const uint4 hdr = W.Load4(bb);
        const float d = f16tof32(hdr.x & 0xffffu);
        const float dmin = f16tof32(hdr.x >> 16);
        uint sc, m;
        get_scale_min_k4_sub(sub, hdr, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint qwd = qws[rr];
        const uint n0 = (qwd >> sh) & 0xFu;
        const uint n1 = (qwd >> (sh + 8u)) & 0xFu;
        w0[rr] = d1 * (float)n0 - m1;
        w1[rr] = d1 * (float)n1 - m1;
    }
    sW[kk0][g4] = float4(w0[0], w0[1], w0[2], w0[3]);
    sW[kk0 + 1u][g4] = float4(w1[0], w1[1], w1[2], w1[3]);
    sX[kk0][g4] = float4(asfloat(xv0.x), asfloat(xv1.x), asfloat(xv2.x), asfloat(xv3.x));
    sX[kk0 + 1u][g4] = float4(asfloat(xv0.y), asfloat(xv1.y), asfloat(xv2.y), asfloat(xv3.y));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u; // compute column group: cols tx*4..tx*4+3
    const uint ty = tid >> 4;  // compute row group: rows ty*4..ty*4+3
    const uint g4 = tid & 15u; // fill row/column group
    const uint kq = tid >> 4;  // fill k pair
    const uint kk0 = kq * 2u;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float acc[4][4];
    [unroll]
    for (uint ai = 0u; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    if (k_dim != 0u) {
        uint qw0;
        uint qw1;
        uint qw2;
        uint qw3;
        uint2 xv0;
        uint2 xv1;
        uint2 xv2;
        uint2 xv3;
        load_raw(0u, row0, col0, g4, kk0, qw0, qw1, qw2, qw3, xv0, xv1, xv2, xv3);
        store_tile(0u, row0, g4, kk0, qw0, qw1, qw2, qw3, xv0, xv1, xv2, xv3);
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            // Last-tile clamp: re-read the current tile (in bounds) and let
            // the break discard the registers. The break depends only on k0,
            // so it is uniform and every barrier stays whole-workgroup.
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            uint nw0;
            uint nw1;
            uint nw2;
            uint nw3;
            uint2 nx0;
            uint2 nx1;
            uint2 nx2;
            uint2 nx3;
            load_raw(knext0, row0, col0, g4, kk0, nw0, nw1, nw2, nw3, nx0, nx1, nx2, nx3);

            // Current-tile compute: two ds_read_b128 per k, 16 FMA.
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
            if (!has_next)
                break;
            store_tile(knext0, row0, g4, kk0, nw0, nw1, nw2, nw3, nx0, nx1, nx2, nx3);
            GroupMemoryBarrierWithGroupSync();
        }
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
