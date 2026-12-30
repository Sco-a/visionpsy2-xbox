// Tiled Q6_K x F32 GEMM for prefill and speculative verify: reuse each 210 B
// weight block across 64 activation columns. The activation is read directly
// as F32 from X (u1, host-visible); c[4]=x_stride is BYTES (k_dim*4).
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=unused (q4_0 GEMM owns K/32), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// block_q6_K = ql[128] | qh[64] | scales[16] | d(f16) = 210 B, optionally
// 212 B when d3d12-repack-q6k padded the upload; the block stride is derived
// from w_row_bytes so both layouts work.
//
// Q6_K sub-block index: a K_TILE=32 group sits inside one 128-element half
// (half = k0>>7), one 32-element quarter (quarter = (k0&127)>>5) and two
// 16-element scale groups. Thread qi (tid&3) owns 8 consecutive elements, so
// it never straddles a scale: scale = half*8 + quarter*2 + (qi*8 >> 4).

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
    uint pad6;
    uint pad7;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define K_TILE 32u
#define LDS_STRIDE 33u

groupshared float sW[TILE][LDS_STRIDE];
groupshared float sX[TILE][LDS_STRIDE];

// The block base is 210 B stride, so it is 2-byte aligned only; use the
// aligned-dword blend from the MMV kernels for every header read.
uint ld32(uint a) {
    const uint b = a & ~3u;
    const uint lo = W.Load(b);
    const uint hi = W.Load(b + 4u);
    const uint sh = (a & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & mask);
}

uint ld16(uint a) {
    const uint v = W.Load(a & ~3u);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

int sbyte(uint word, uint i) {
    return asint(((word >> (8u * i)) & 0xffu) << 24) >> 24;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;
    const uint bstride = w_row_bytes / (k_dim / 256u);

    float acc[4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            acc[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 8;            // 256-element block
        const uint half = (k0 >> 7) & 1u;    // ql/scales half of the block
        const uint quarter = (k0 & 127u) >> 5;
        const uint row_l = tid >> 2;         // 64 rows, 4 threads each
        const uint qi = tid & 3u;            // 8 k-values per thread
        const uint klocal = qi * 8u;

        // Scale and ql bases for this K_TILE (see file header). q1/q3 read
        // ql[l+0] and q2/q4 read ql[l+32]: the +32 is per odd quarter, not
        // per high nibble.
        const uint ql_off = half * 64u + ((quarter & 1u) ? 32u : 0u) + klocal;
        const uint qh_off = 128u + half * 32u + klocal;
        const uint sc_idx = half * 8u + quarter * 2u + (klocal >> 4);
        const uint ql_sh = quarter >= 2u ? 4u : 0u;
        const uint qh_sh = quarter * 2u;

        // --- W tile: 8 dequantized weights for this row/quarter ------------
        {
            const uint row = min(row0 + row_l, n - 1u);
            const uint bb = row * w_row_bytes + blk * bstride;
            uint sc_word, ql0, ql1, qh0, qh1;
            float d;
            if ((bstride & 3u) == 0u) {
                // The upload repacked the 210 B block to 212 B, so every
                // header/ql/qh word below is dword-aligned: one load each.
                d = f16tof32(W.Load(bb + 208u) & 0xffffu);
                sc_word = W.Load(bb + 192u + (sc_idx & ~3u));
                ql0 = W.Load(bb + ql_off);
                ql1 = W.Load(bb + ql_off + 4u);
                qh0 = W.Load(bb + qh_off);
                qh1 = W.Load(bb + qh_off + 4u);
            } else {
                d = f16tof32(ld16(bb + 208u));
                sc_word = ld32(bb + 192u + (sc_idx & ~3u));
                ql0 = ld32(bb + ql_off);
                ql1 = ld32(bb + ql_off + 4u);
                qh0 = ld32(bb + qh_off);
                qh1 = ld32(bb + qh_off + 4u);
            }
            const float s = (float)sbyte(sc_word, sc_idx & 3u);
            const float ds = d * s;
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint qlw = i < 4u ? ql0 : ql1;
                const uint qhw = i < 4u ? qh0 : qh1;
                const uint sh = (i & 3u) * 8u;
                const uint nib = (qlw >> (sh + ql_sh)) & 0xFu;
                const uint top = ((qhw >> (sh + qh_sh)) & 0x3u) << 4;
                const int q = int(nib | top) - 32;
                sW[row_l][klocal + i] = ds * (float)q;
            }
        }

        // --- X tile: 8 raw F32 activations for this column/quarter ---------
        {
            const uint col = min(col0 + row_l, ncols - 1u);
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

        // The lane's four rows/columns are fixed for the whole K loop: hoist
        // them (and drop the clamp, which is identity for TILE=64) so /Od does
        // not recompute eight index expressions per k.
        const uint wr0 = ty * 4u;
        // Columns are interleaved (tx + 16*lc) instead of contiguous
        // (tx*4 + lc): with LDS stride 33 the contiguous form maps the 16
        // threads of a wavefront onto 16 banks with two-way conflicts, the
        // interleaved form onto 16 distinct banks.
        const uint xc0 = tx;
        [unroll]
        for (uint k = 0u; k < K_TILE; ++k) {
            float wr[4];
            float xc[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wr[lr] = sW[wr0 + lr][k];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][k];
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
            const uint col = col0 + tx + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
