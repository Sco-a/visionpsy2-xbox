// H34 slice 1: tiled F16 x F16 GEMM with a packed half2 core, for the ViT
// tower shapes. Geometric molde of `gemm_f16.hlsl` (64x64 tile, K_TILE=32,
// 256 threads, 4x4 output sub-tile per thread), swapping the scalar F32 core
// for `mad(half2)` with half2 accumulation per K tile and an F32 reduce at
// the end of each tile (H34 sec.2.3): each lane of `accH[r][c]` sums at most
// 16 products of the tile (even/odd k), never the whole K in half (precision).
//
// Contract (no tail, no clamp): n % 64 == 0, ncols % 64 == 0 and
// k_dim % 32 == 0. Outside it the result is undefined; the caller guarantees
// it (slice 1 dispatches only via the direct selftest, no production gate).
//
// Root constants b0 (8 dwords), same layout as the molde:
//   c[0]=n (rows of W), c[1]=k_dim, c[2]=ncols,
//   c[3]=w_row_bytes (K*2), c[4]=x_stride (BYTES, K*2: F16 activation),
//   c[5]=y_stride (floats, N), c[6]=0 (reserved), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/64), 1).
// W is t0 (ByteAddressBuffer, plain F16, row = K*2 B), the F16 activation is
// u1 (RWByteAddressBuffer, row = x_stride B), Y is u0 (F32, contiguous
// [n, ncols]: Y[col*y_stride + row]). No SWAPPED_STORE variant (the patch
// embed stays on the live swapped kernel).
//
// LDS in half2: sW/sX[64][17] (16 K pairs + 1 anti-conflict pad pair, stride
// 17 dwords) = 2 x 64 x 17 x 4 B = 8704 B against the molde's 16896 B.
// Known risk (H34 sec.2.3/5-R1): if FXC at cs_5_1 promotes `groupshared
// half2` to float, the LDS doubles and the `mad` goes scalar - the gatekeeper
// inspects the DXIL (/Fc) and the TFLOPS ratio; the documented fallback is
// LDS as `uint` with unpacking on read.
//
// Packed fill: 1x Load4 per operand/thread/tile (8 halves = 4 half2), with no
// zero-fill tail branch. Each half2 pair is built with the H27 probe idiom
// (`(half2)float2(f16tof32(lo), f16tof32(hi))`): exact (f16<->f32 is exact in
// both directions here) and with no arithmetic on the values; cs_5_1 has no
// uint->half2 bitcast (min16float is SM6.2 only), so there is no
// zero-conversion bit path in HLSL - the conversion lives in the fill only
// (8 per thread/operand/tile against 256 packed `mad` per tile).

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
#define LDS_STRIDE 17u
#define K_PAIRS 16u

groupshared half2 sW[TILE][LDS_STRIDE];
groupshared half2 sX[TILE][LDS_STRIDE];

// One dword of packed F16 (low half = even k, high half = odd k) -> half2.
half2 pack_half2_word(uint w) {
    return (half2)float2(f16tof32(w & 0xffffu), f16tof32(w >> 16u));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * TILE;

    float accF[4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj)
            accF[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        const uint row_l = tid >> 2;       // 64 rows, 4 threads each
        const uint qi = tid & 3u;          // 8 f16 (4 pairs) per thread
        const uint kpair_local = qi * 4u;  // first half2 pair of this thread
        const uint ke = k0 + qi * 8u;      // first k element of this thread

        // --- W tile: 8 F16 weights = 16 B = one Load4, stored as half2 -----
        {
            const uint bb = (row0 + row_l) * w_row_bytes + ke * 2u;
            const uint4 wv = W.Load4(bb);
            const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
                sW[row_l][kpair_local + j] = pack_half2_word(words[j]);
        }

        // --- X tile: 8 F16 activations from the packed copy, one Load4 -----
        {
            const uint xb = (col0 + row_l) * x_stride + ke * 2u;
            const uint4 xv = X.Load4(xb);
            const uint words[4] = {xv.x, xv.y, xv.z, xv.w};
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
                sX[row_l][kpair_local + j] = pack_half2_word(words[j]);
        }

        GroupMemoryBarrierWithGroupSync();

        // Thread map of the sibling `gemm_q4_k_f32x` core: the thread's rows
        // are fixed (hoisted, no min()) and columns are interleaved
        // (tx + 16*lc) instead of contiguous - with stride 17 the interleaved
        // form lands on distinct LDS banks (the contiguous molde conflicts
        // two ways).
        const uint wr0 = ty * 4u;
        const uint xc0 = tx;
        half2 accH[4][4];
        [unroll]
        for (uint ai = 0; ai < 4u; ++ai) {
            [unroll]
            for (uint aj = 0; aj < 4u; ++aj)
                accH[ai][aj] = (half2)0.0f;
        }
        [unroll]
        for (uint kp = 0u; kp < K_PAIRS; ++kp) {
            half2 wr[4];
            half2 xc[4];
            [unroll]
            for (uint lr = 0; lr < 4u; ++lr)
                wr[lr] = sW[wr0 + lr][kp];
            [unroll]
            for (uint lc = 0; lc < 4u; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][kp];
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac)
                    accH[ar][ac] = mad(wr[ar], xc[ac], accH[ar][ac]);
            }
        }
        // Tile reduce: the two accH lanes sum the even/odd k of the same
        // output; the partial sum joins the F32 accumulator and the half2
        // pair is zeroed for the next tile.
        [unroll]
        for (uint ar = 0; ar < 4u; ++ar) {
            [unroll]
            for (uint ac = 0; ac < 4u; ++ac) {
                const float2 v = (float2)accH[ar][ac];
                accF[ar][ac] += v.x + v.y;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint sr = 0; sr < 4u; ++sr) {
        [unroll]
        for (uint sc = 0; sc < 4u; ++sc) {
            const uint row = row0 + ty * 4u + sr;
            const uint col = col0 + tx + 16u * sc; // interleaved, like the read
            if (row < n && col < ncols)
                Y[col * y_stride + row] = accF[sr][sc];
        }
    }
}
