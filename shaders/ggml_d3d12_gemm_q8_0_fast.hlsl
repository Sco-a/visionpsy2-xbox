// Tiled Q8_0 x F32 GEMM, fast successor of ggml_d3d12_gemm_q8_0.hlsl (v1).
// Same contract as v1: block_q8_0 = { half d; int8 qs[32]; } = 34 B, value =
// d * qs[i]; X is raw F32 read through u1, so c[4]=x_stride is BYTES (k_dim*4).
// One group covers 64 rows x 64 columns; 256 threads, tx = tid%16,
// ty = tid/16, each thread owns a 4x4 output sub-tile.
//
// Root constants b0 (8 dwords), identical to v1:
//   c[0]=n (rows of W), c[1]=k_dim (multiple of 32), c[2]=ncols,
//   c[3]=w_row_bytes, c[4]=x_stride (BYTES, K*4), c[5]=y_stride (floats),
//   c[6]=nchunk (reserved, unused), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1) -- same as v1, so integration is a
// PSO swap only.
//
// What changes vs v1 (the internal pattern is ported from
// ggml_d3d12_gemm_q4_k_f32x.hlsl, which reaches ~0.86 TFLOPS saturated):
//   1. Inner loop: lane-fixed indices hoisted out of the K loop, activation
//      columns interleaved (tx + 16*lc) instead of contiguous (tx*4 + lc),
//      and zero min() clamps in the k loop (see proof below). v1 paid
//      8 min()/k and a documented two-way LDS bank conflict on sX.
//   2. X fill: 2x Load4 replace 8 scalar loads when xb is 16 B aligned
//      (the dispatched shapes always satisfy this; scalar fallback kept).
//   3. W fill: one aligned Load2 replaces the two ld32u funnel loads for
//      this thread's 8 qs bytes when the segment start is 8 B aligned;
//      the v1 ld32u path is kept otherwise (see alignment notes below).
// K summation order and lane map per output are unchanged, so with the same
// FastMath compile class the result is expected bit-identical to v1 (the
// selftest gate is rel_err vs the dequantized-F32 reference, ~0).
//
// K_TILE=32 is exactly one block, so blk = k0/32. LDS geometry is unchanged
// from v1/Q4_K F32X: two 64x33 f32 tiles = 16896 B (3 workgroups/CU).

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
// load the two aligned dwords and blend with the same funnel. ld32u reads
// them with one Load2, as ld32 does in ggml_d3d12_common.hlsli; the window
// is the same 8 B the two scalar loads fetched. This is the fallback for
// every segment whose start is not 8 B aligned.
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

    // Lane-fixed indices, hoisted out of the K loop entirely (the Q4_K F32X
    // kernel hoists them per tile; here they depend only on tid, so lifting
    // them above k0 also spares the /Od build the per-tile recompute).
    // wr0 = ty*4 and xc0 = tx: ty <= 15 and tx <= 15 for NUM_THREADS=256, so
    // wr0+3 <= 63 and xc0+16*3 <= 63 -- the TILE-1 clamps v1 applied per k
    // are the identity, and the inner loop below needs no min() at all.
    const uint wr0 = ty * 4u;
    const uint xc0 = tx;
    const uint row_l = tid >> 2; // 64 rows, 4 threads each
    const uint qi = tid & 3u;    // 8 int8 qs and 8 F32 per thread
    const uint klocal = qi * 8u;
    // Clamped row/column bases are likewise fixed per group; only k0 varies.
    const uint w_row = min(row0 + row_l, n - 1u) * w_row_bytes;
    const uint x_col = min(col0 + row_l, ncols - 1u) * x_stride + klocal * 4u;

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint blk = k0 >> 5; // one q8_0 block per 32 weights

        // --- W tile: 8 dequantized weights of this row -----------------------
        // Alignment: the segment start qs = bb+2+klocal has
        // qs%8 == (row*w_row_bytes + blk*34 + 2) % 8 (klocal is a multiple
        // of 8), so Load2 is legal only when bb%8 == 6. For the vision tower
        // shapes w_row_bytes is a multiple of 8 (768: 816 B, 3072: 3264 B),
        // hence qs%8 == (2*blk + 2) % 8 and the vector path fires for
        // blk%4 == 3 -- one tile in four. In every other tile (and for rows
        // of shapes whose w_row_bytes%8 != 0) the segment sits at qs%8 in
        // {2,4,6}: a Load2 there would be misaligned, so the v1 ld32u funnel
        // (1 Load2 of the two aligned dwords + shift/mask per dword) is the fallback.
        // The aligned-window-pair alternative (Load2 at qs&~7 plus the next
        // window) is deliberately not used: for qi=3 of the last block its
        // second window reads up to 6 B past the row end (past the tensor
        // end on the last row), which the v1 path never does.
        // The scale d stays an ld16u scalar load: the 4 threads of a row
        // reload the same dword, exactly as in v1 and as the Q4_K header
        // Load4 does there; folding d into a Load2 only pays for qi==0 with
        // bb%8 == 0 (1/16 of thread-tiles on the tower shapes).
        {
            const uint bb = w_row + blk * 34u;
            const float d = f16tof32(ld16u(bb));
            const uint qs = bb + 2u + klocal;
            uint q0 = 0u;
            uint q1 = 0u;
            if ((qs & 7u) == 0u) {
                const uint2 seg = W.Load2(qs);
                q0 = seg.x;
                q1 = seg.y;
            } else {
                q0 = ld32u(qs);
                q1 = ld32u(qs + 4u);
            }
            [unroll]
            for (uint i = 0u; i < 8u; ++i) {
                const uint wd = i < 4u ? q0 : q1;
                sW[row_l][klocal + i] = d * (float)sb8(wd, (i & 3u) * 8u);
            }
        }

        // --- X tile: 8 raw F32 activations for this column --------------------
        // Alignment: xb%16 == (col*x_stride + (k0+klocal)*4) % 16, and
        // (k0+klocal) is a multiple of 8, so the vector path is legal
        // whenever x_stride%16 == 0 -- always true for the dispatched F32X
        // shapes (x_stride = K*4 with K%32 == 0, hence a multiple of 128;
        // tensor bases are allocator-aligned as the MMV Load4 path assumes).
        // The runtime guard keeps a hypothetical sliced activation with a
        // non-multiple-of-16 stride on the scalar path instead of issuing a
        // misaligned Load4.
        {
            const uint xb = x_col + k0 * 4u;
            if ((xb & 15u) == 0u) {
                const uint4 xa = X.Load4(xb);
                const uint4 xb4 = X.Load4(xb + 16u);
                sX[row_l][klocal + 0u] = asfloat(xa.x);
                sX[row_l][klocal + 1u] = asfloat(xa.y);
                sX[row_l][klocal + 2u] = asfloat(xa.z);
                sX[row_l][klocal + 3u] = asfloat(xa.w);
                sX[row_l][klocal + 4u] = asfloat(xb4.x);
                sX[row_l][klocal + 5u] = asfloat(xb4.y);
                sX[row_l][klocal + 6u] = asfloat(xb4.z);
                sX[row_l][klocal + 7u] = asfloat(xb4.w);
            } else {
                [unroll]
                for (uint i = 0u; i < 8u; ++i)
                    sX[row_l][klocal + i] = asfloat(X.Load(xb + i * 4u));
            }
        }

        GroupMemoryBarrierWithGroupSync();

        // Columns are interleaved (tx + 16*lc) instead of contiguous
        // (tx*4 + lc), as in ggml_d3d12_gemm_q4_k_f32x.hlsl: with LDS stride
        // 33 the contiguous form maps the 16 threads of a wavefront onto
        // 16 banks with two-way conflicts, the interleaved form onto
        // 16 distinct banks. wr stays contiguous (ty*4 + lr), also as there.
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
            const uint row = row0 + wr0 + sr;
            const uint col = col0 + xc0 + 16u * sc; // matches the interleaved read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = acc[sr][sc];
        }
    }
}
