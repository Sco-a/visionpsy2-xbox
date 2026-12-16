// Tiled Q4_K x F32 GEMM for prefill: reuse each weight block across 64
// activation columns. The activation is read directly as F32 from X (u1,
// host-visible); c[4]=x_stride is BYTES (k_dim*4). No CPU q8_K quantization.
// One group covers ROWS_TILE rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16 (0..15), each thread owns a (ROWS_TILE/16)x4 output sub-tile:
// 4x4 at ROWS_TILE=64 (default), 8x4 = 32 accumulators at ROWS_TILE=128
// (the H47 section 5.4 variant, dispatched only where the host wave
// predicate in ggml_d3d12.h admits it, otherwise this same file compiles
// the 64-row kernel -- the _n8/_n16 define precedent). The 128-row tile
// halves the barriers and the X fill per output row; its W tile is filled
// by two passes of the same 64-row map below (rows 0..63, then 64..127).
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk=k_dim/256, c[7]=0.
// Dispatch(ceil(n/ROWS_TILE), ceil(ncols/64), 1).
//
// K_TILE=32 with LDS stride 33: two 64x33 f32 matrices are 16896 B total, so
// three workgroups fit per CU. Stride 33 is coprime with the 32 LDS banks,
// avoiding the 16-way conflict of the stride-64/64-wide variant. At
// ROWS_TILE=128 the pair is 128x33 + 64x33 = 25344 B, so two workgroups fit
// per CU (24 resident on the One S) -- the occupancy the host predicate
// in ggml_d3d12.h is derived from.
// q4_K sub-block index is sub = (k0 % 256)/32 (0..7): chunk = sub>>1 (NOT
// sub/4) and the quarter base is 0 for even sub, 2 for odd sub. The scale
// index is exactly `sub`.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#ifndef ROWS_TILE
#define ROWS_TILE 64u
#endif
#if ROWS_TILE != 64u && ROWS_TILE != 128u
#error unsupported ROWS_TILE
#endif
#define COLS_TILE 64u
#define ROWS_PER_THREAD (ROWS_TILE / 16u)
#define W_FILL_PASSES (ROWS_TILE / 64u)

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

#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW[ROWS_TILE][LDS_STRIDE];
groupshared float sX[COLS_TILE][LDS_STRIDE];

int sb8(uint v, uint shift) {
    int x = int((v >> shift) & 0xffu);
    return x >= 128 ? x - 256 : x;
}

// Constant shifts only: fxc /O2 miscompiles this unpack when the byte index is
// a variable.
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
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * ROWS_TILE;
    const uint col0 = gid.y * COLS_TILE;

    float acc[ROWS_PER_THREAD][4];
    [unroll]
    for (uint ai = 0; ai < ROWS_PER_THREAD; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;                 // k0 / 256
        const uint sub = (k0 & 255u) >> 5;        // (k0 % 256) / 32, 0..7 = scale index
        const uint chunk = sub >> 1;              // 64-element chunk, 0..3
        const uint high = sub & 1u;               // low or high nibble half
        const uint row_l = tid >> 2;              // 64 rows, 4 threads each
        const uint qi = tid & 3u;                 // 8 k-values per thread
        const uint klocal = qi * 8u;

        // --- W tile: 8 dequantized weights for this row/quarter half --------
        // ROWS_TILE=128 fills the second 64 rows with a second pass of the
        // same row_l/qi map (rf*64 + row_l), so the dequant below is the
        // 64-row code verbatim for every row; at ROWS_TILE=64 the unrolled
        // loop is the single original pass.
        [unroll]
        for (uint rf = 0u; rf < W_FILL_PASSES; ++rf) {
            const uint row_lf = rf * 64u + row_l;
            const uint row = min(row0 + row_lf, n - 1u);
            const uint bb = row * w_row_bytes + blk * 144u;
            const uint4 hdr = W.Load4(bb);
            const float d = f16tof32(hdr.x & 0xffffu);
            const float dmin = f16tof32(hdr.x >> 16);
            uint sc, m;
            get_scale_min_k4_sub(sub, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            // Each qs byte holds LOW nibble of l and HIGH nibble of l+32.
            // sub indexes one 32-element half: bytes qi*8..qi*8+7 of chunk.
            const uint qs_off = 16u + chunk * 32u + qi * 8u;
            const uint q0 = W.Load(bb + qs_off);
            const uint q1 = W.Load(bb + qs_off + 4u);
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                const uint nib = (wd >> ((i & 3u) * 8u + (high ? 4u : 0u))) & 0xFu;
                sW[row_lf][klocal + i] = d1 * (float)nib - m1;
            }
        }

        // --- X tile: 8 raw F32 activations for this column/quarter half -----
        {
            const uint col = min(col0 + row_l, ncols - 1u);
            // k0 already contains sub*32, so do NOT add sub*32 again here.
            const uint xb = col * x_stride + (k0 + klocal) * 4u;
            // (k0 + klocal) * 4 is a multiple of 32 B (k0 steps by 32 and
            // klocal is a multiple of 8), so xb is 16 B aligned iff x_stride
            // is a multiple of 32 B. Then two Load4s replace the eight scalar
            // loads (/Od does not coalesce them, as in mmv_q4_k_f32x), and the
            // scalar path stays for any other stride. Same bytes, same order:
            // the fill is bit-identical either way.
            if ((x_stride & 31u) == 0u) {
                const uint4 x0 = X.Load4(xb);
                const uint4 x1 = X.Load4(xb + 16u);
                sX[row_l][klocal + 0u] = asfloat(x0.x);
                sX[row_l][klocal + 1u] = asfloat(x0.y);
                sX[row_l][klocal + 2u] = asfloat(x0.z);
                sX[row_l][klocal + 3u] = asfloat(x0.w);
                sX[row_l][klocal + 4u] = asfloat(x1.x);
                sX[row_l][klocal + 5u] = asfloat(x1.y);
                sX[row_l][klocal + 6u] = asfloat(x1.z);
                sX[row_l][klocal + 7u] = asfloat(x1.w);
            } else {
                [unroll]
                for (uint i = 0u; i < 8u; ++i)
                    sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // The lane's rows/columns are fixed for the whole K loop: hoist
        // them (and drop the clamp, identity inside the tile because
        // ty <= 15 and tx <= 15 bound wr0 + ROWS_PER_THREAD - 1 <= 127 and
        // xc0 + 16*3 <= 63) so /Od does not recompute the index expressions
        // per k.
        const uint wr0 = ty * ROWS_PER_THREAD;
        // Columns are interleaved (tx + 16*lc) instead of contiguous
        // (tx*4 + lc): with LDS stride 33 the contiguous form maps the 16
        // threads of a wavefront onto 16 banks with two-way conflicts, the
        // interleaved form onto 16 distinct banks.
        const uint xc0 = tx;
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[ROWS_PER_THREAD];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < ROWS_PER_THREAD; ++lr)
                wr[lr] = sW[wr0 + lr][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][k];
            [unroll]
            for (uint ar = 0; ar < ROWS_PER_THREAD; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac)
                    acc[ar][ac] += wr[ar] * xc[ac];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < ROWS_PER_THREAD; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * ROWS_PER_THREAD + sr;
            const uint col = col0 + tx + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
