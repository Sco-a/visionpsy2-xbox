// OPT-IN A/B VARIANT -- NOT THE SHIPPING KERNEL.
//
// Software-pipelined (H78) variant of ggml_d3d12_gemm_q6_k_f32x.hlsl.
// The host must select this blob only for the explicit A/B; if this blob is
// missing, fails to compile, or is not selected, the host MUST fall back to
// the shipping PSO built from ggml_d3d12_gemm_q6_k_f32x.hlsl.
//
// Numerical contract with ggml_d3d12_gemm_q6_k_f32x.hlsl: identical root
// constants (b0), resource bindings, dispatch (ceil(n/64), ceil(ncols/64), 1),
// K summation order, dequant math (including the ld32/ld16 aligned-dword
// funnels that every header/ql/qh/scale read uses, because the 210 B block
// is only 2-byte aligned), interleaved column mapping (tx + 16*lc) and
// output stores. This file issues the same load instructions and performs
// the same ALU ops as the original fill; only the scheduling changed --
// each tile's raw W/X loads are issued one tile early into registers -- so
// the result is expected bit-identical.
//
// Pipeline pattern (template: ggml_d3d12_gemm_q8_0_fast.hlsl): lane-fixed
// indices are hoisted above the K loop; tile 0's raw W/X are loaded,
// dequantized/stored to LDS and published before the loop; inside each
// K_TILE iteration the next tile's raw loads are issued into registers
// BEFORE the current tile's FMA, and after the compute barrier the next
// tile is dequantized/stored and published. Prefetch addresses are clamped
// to the current tile on the last iteration (knext0 == k0) exactly as in
// q8_0_fast: those loads are in-bounds duplicates whose registers the break
// discards, and the break is uniform across the workgroup (it depends only
// on k0), so every barrier stays whole-workgroup.
//
// block_q6_K = ql[128] | qh[64] | scales[16] | d(f16) = 210 B, optionally
// 212 B when d3d12-repack-q6k padded the upload; the block stride is derived
// from w_row_bytes so both layouts work.
//
// Q6_K sub-block index: a K_TILE=32 group sits inside one 128-element half
// (half = k0>>7), one 32-element quarter (quarter = (k0&127)>>5) and two
// 16-element scale groups. Thread qi (tid&3) owns 8 consecutive elements, so
// it never straddles a scale: scale = half*8 + quarter*2 + (qi*8 >> 4).
// load_w_raw/store_w_deq below are the original fill's loads and dequant
// math split into a raw-load half (issueable one tile early) and a
// per-element assemble/store half.
//
// Root constants b0 (8 dwords):
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 256), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=unused (q4_0 GEMM owns K/32), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
//
// K_TILE=32 with LDS stride 33: two 64x33 f32 matrices are 16896 B total,
// so three workgroups fit per CU (unchanged from the original).
//
// Register note: at the compute peak this variant keeps 14 extra live
// registers on top of acc[4][4] (d_n, s_n, ql0_n, ql1_n, qh0_n, qh1_n,
// xa_n.xyzw, xb_n.xyzw) -- more than the Q4_K pipe variant because the Q6_K
// raw load carries six per-tile values instead of four.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this pipeline variant requires 256 threads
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
// (Verbatim from ggml_d3d12_gemm_q6_k_f32x.hlsl; these funnels are the
// preserved scalar fallback for unaligned Q6 weight loads.)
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

// Raw W loads + per-block dequant factors for one K_TILE, factored out of
// the fill so the pipeline can issue them one tile early (into registers)
// and assemble/store the dequantized elements later. Same loads and same
// math as the original fill: ld16/ld32 funnels for d and the scale byte,
// and the four ld32 ql/qh reads. w_row_base is the clamped row base
// (min(row0 + row_l, n - 1) * w_row_bytes) and bstride is
// w_row_bytes / (k_dim / 256), both hoisted out of the K loop.
void load_w_raw(uint k0, uint w_row_base, uint bstride, uint klocal,
                out float d, out float s,
                out uint ql0, out uint ql1, out uint qh0, out uint qh1) {
    const uint blk = k0 >> 8;            // 256-element block
    const uint half = (k0 >> 7) & 1u;    // ql/scales half of the block
    const uint quarter = (k0 & 127u) >> 5;
    const uint bb = w_row_base + blk * bstride;
    // Scale and ql bases for this K_TILE (see file header). q1/q3 read
    // ql[l+0] and q2/q4 read ql[l+32]: the +32 is per odd quarter, not
    // per high nibble.
    const uint ql_off = half * 64u + ((quarter & 1u) ? 32u : 0u) + klocal;
    const uint qh_off = 128u + half * 32u + klocal;
    const uint sc_idx = half * 8u + quarter * 2u + (klocal >> 4);
    d = f16tof32(ld16(bb + 208u));
    const uint sc_word = ld32(bb + 192u + (sc_idx & ~3u));
    s = (float)sbyte(sc_word, sc_idx & 3u);
    ql0 = ld32(bb + ql_off);
    ql1 = ld32(bb + ql_off + 4u);
    qh0 = ld32(bb + qh_off);
    qh1 = ld32(bb + qh_off + 4u);
}

// Per-element dequant + LDS store for one K_TILE. Verbatim math from the
// original fill (q = nib|top - 32, sW = d * s * q, shifts selected by this
// tile's quarter); only the scheduling moved to after the compute barrier.
void store_w_deq(float d, float s, uint ql0, uint ql1, uint qh0, uint qh1,
                 uint k0, uint row_l, uint klocal) {
    const uint quarter = (k0 & 127u) >> 5;
    const uint ql_sh = quarter >= 2u ? 4u : 0u;
    const uint qh_sh = quarter * 2u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint qlw = i < 4u ? ql0 : ql1;
        const uint qhw = i < 4u ? qh0 : qh1;
        const uint sh = (i & 3u) * 8u;
        const uint nib = (qlw >> (sh + ql_sh)) & 0xFu;
        const uint top = ((qhw >> (sh + qh_sh)) & 0x3u) << 4;
        const int q = int(nib | top) - 32;
        sW[row_l][klocal + i] = d * s * (float)q;
    }
}

// Raw X loads for one tile (template: q8_0_fast load_x_raw). The vector path
// is taken only when this tile's xb is 16 B aligned; every other address
// keeps the original's scalar fallback (the source files guard on
// (x_stride & 31) == 0, which implies 16 B alignment of every tile address
// on the dispatched shapes -- x_stride = K*4 with K a multiple of 256 -- so
// both guards agree there and load identical bytes in identical order).
// All tiles of a lane share the same xb%16 ((k0+klocal)*4 is a multiple of
// 32), so the choice is uniform per lane.
void load_x_raw(uint xb, out uint4 xa, out uint4 xb4) {
    if ((xb & 15u) == 0u) {
        xa = X.Load4(xb);
        xb4 = X.Load4(xb + 16u);
    } else {
        xa = uint4(X.Load(xb), X.Load(xb + 4u), X.Load(xb + 8u), X.Load(xb + 12u));
        xb4 = uint4(X.Load(xb + 16u), X.Load(xb + 20u), X.Load(xb + 24u), X.Load(xb + 28u));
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

    // Lane-fixed indices, hoisted above the K loop entirely (the original
    // hoists them per tile; here they depend only on tid, so lifting them
    // above k0 also spares the /Od build the per-tile recompute).
    // wr0 = ty*4 and xc0 = tx: ty <= 15 and tx <= 15 for NUM_THREADS=256,
    // so wr0+3 <= 63 and xc0+16*3 <= 63 -- the TILE-1 clamps the original
    // applied per k are the identity, and the inner loop needs no min().
    // Clamped row/column bases are likewise fixed per group; only k0 varies.
    const uint wr0 = ty * 4u;
    const uint xc0 = tx;
    const uint row_l = tid >> 2; // 64 rows, 4 threads each
    const uint qi = tid & 3u;    // 8 k-values per thread
    const uint klocal = qi * 8u;
    // Software-pipelined fill (see file header). Tile 0 is loaded, stored
    // and published before the loop; inside the loop the next tile's raw
    // loads (W: d + scale + ql0/ql1/qh0/qh1 funnels, X: two Load4 or 8
    // scalars) are issued into registers before the current tile's compute,
    // so their latency overlaps the 512 FMA instead of serializing at the
    // barrier. After the compute barrier only the W dequant ALU and the LDS
    // stores remain exposed. Prefetch addresses are clamped to the current
    // tile on the last iteration (knext0 == k0), so those loads are
    // in-bounds duplicates whose registers the break discards; the break is
    // uniform across the workgroup (depends only on k0), so every barrier
    // below stays whole-workgroup.
    if (k_dim != 0u) {
        const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;
        const uint x_col = min(col0 + row_l, ncols - 1u) * x_stride + klocal * 4u;
        // Derived once per group, as in the original (inside the k_dim != 0
        // guard, so a zero k_dim can never reach the division).
        const uint bstride = w_row_bytes / (k_dim / 256u);
        {
            float d_0 = 0.0f;
            float s_0 = 0.0f;
            uint ql0_0 = 0u;
            uint ql1_0 = 0u;
            uint qh0_0 = 0u;
            uint qh1_0 = 0u;
            load_w_raw(0u, w_row, bstride, klocal, d_0, s_0, ql0_0, ql1_0, qh0_0, qh1_0);
            uint4 xa0;
            uint4 xb0;
            load_x_raw(x_col, xa0, xb0);
            store_w_deq(d_0, s_0, ql0_0, ql1_0, qh0_0, qh1_0, 0u, row_l, klocal);
            store_x_raw(xa0, xb0, row_l, klocal);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
            const bool has_next = (k0 + K_TILE < k_dim);
            // Last-tile clamp, exactly as q8_0_fast: re-read the current
            // tile (in-bounds) and discard the registers at the break.
            const uint knext0 = has_next ? k0 + K_TILE : k0;
            float d_n = 0.0f;
            float s_n = 0.0f;
            uint ql0_n = 0u;
            uint ql1_n = 0u;
            uint qh0_n = 0u;
            uint qh1_n = 0u;
            load_w_raw(knext0, w_row, bstride, klocal, d_n, s_n, ql0_n, ql1_n, qh0_n, qh1_n);
            uint4 xa_n;
            uint4 xb_n;
            load_x_raw(x_col + knext0 * 4u, xa_n, xb_n);

            // Current-tile compute. Columns are interleaved (tx + 16*lc)
            // instead of contiguous (tx*4 + lc), as in the original: with
            // LDS stride 33 the contiguous form maps the 16 threads of a
            // wavefront onto 16 banks with two-way conflicts, the
            // interleaved form onto 16 distinct banks. wr stays contiguous
            // (ty*4 + lr), also as in the original.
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
            if (!has_next)
                break;
            store_w_deq(d_n, s_n, ql0_n, ql1_n, qh0_n, qh1_n, knext0, row_l, klocal);
            store_x_raw(xa_n, xb_n, row_l, klocal);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + wr0 + sr;
            const uint col = col0 + xc0 + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
