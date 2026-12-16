// H65 geometry 2: packed FP16 GEMM built on what the H60 decisive probe
// (shaders/ggml_d3d12_half2_ldsprobe.hlsl, elem 30) measured on console:
//   REG (fragments in registers)      1.354 TFLOPS
//   LDSH (groupshared half2 -> mad)   1.130 TFLOPS  (83% of REG)
//   LDSU (groupshared uint + unpack)  0.640 TFLOPS
// The dressed 4x4 half2 core therefore stays packed when fed from
// `groupshared half2` (its LDS *storage* accounting is another matter,
// see the H67 note at point 3): it sustains ~1.13 TFLOPS at
// 0.5 LDS loads/mad with zero fill/barrier inside the loop. Slice 1
// (ggml_d3d12_gemm_f16packed.hlsl, 0.49-0.57 TFLOPS) ran that same core
// but paid a cooperative global fill (Load4 + f16tof32 pack per pair),
// two GroupMemory barriers and an F32 reduce every K_TILE=32 slice.
// This kernel keeps slice 1's core and attacks exactly those three
// per-slice costs; it does not touch slice 1, slice 2 or the probe.
// H67: the H65 geometry (K_TILE 64, stride 33) was refused by FXC in
// CI package .67 (X4586, 33792 B compiled > 32768 B); this file now
// carries the K_TILE 48 fix. Everything else about H65 is unchanged.
//
// Geometry (divergences from slice 1, each justified by the H60 numbers):
//  1. Operand source is `groupshared half2` (LDSH arm), never uint:
//     the probe's LDSU arm shows unpack-on-read costs 1.130 -> 0.640
//     TFLOPS (-43%). Packing happens once per cooperative fill, outside
//     the kp loop. Global-direct fragments (slice 2, 0.17-0.27 TFLOPS)
//     are also rejected: redundant per-thread global loads + packs.
//  2. Workgroup supertile 64 rows x 128 cols (two slice-1 column tiles
//     side by side), 256 threads, slice-1/probe thread map. The W tile
//     (64 x K_TILE) is filled into LDS ONCE per K chunk and read by both
//     column tiles, so every W fragment is loaded/packed 1x and reused
//     by all output tiles of its row; each X tile is filled once into
//     the same sX buffer (tile0 compute, barrier, tile1 fill+compute).
//     W global loads+packs per output halve vs slice 1 (see counts).
//  3. K_TILE 48 (24 k pairs) instead of 32: one fill+barrier pair and
//     one accH reduce serve 1.5x the work. accH reduces every 24 pairs
//     per lane (shorter segment than the H65 32 pairs; host simulation
//     in the H65 report brackets rel ~1e-3 at the 3e-3 gate). The kp
//     loop is rolled (probe precedent) to keep the code body at one kp
//     instead of 24. H65 had K_TILE 64 here; FXC cs_5_1 charges 8 B per
//     `groupshared half2` element (the promotion slice 1 flagged: its
//     declared 8704 B compiled as 17408 B, under the limit, so it
//     passed silently), and 2 x 64 x 33 x 8 = 33792 B > 32768 B was
//     refused (X4586). 48 keeps the supertile, thread map, half2 LDS
//     and dispatch, at compiled 25600 B (account below); the fill
//     becomes Load4+Load2 (12 f16/thread = 4 threads/row x 12 = 48 k).
//  4. Register fragments recycled per kp exactly as in the probe:
//     wr[4]/xc[4] are loaded from LDS once per kp and feed 16 packed
//     mad(half2) into accH[4][4]; the column tile loop then reuses
//     the resident sW tile for the second tile. LDS loads/mad stay
//     0.5, the ratio the LDSH arm proved sustains 1.13 TFLOPS.
//
// Per-thread work over 3072 packed mad (declared counts):
//   slice1 x12 tiles : Load4 24, packs 96, LDS stores 96,
//                     barriers 24, reduces 192 outputs, LDS loads 1536
//   H65 K64 (refused): Load4 18, packs 72, LDS stores 72,
//                     barriers 12, reduces 96 outputs, LDS loads 1536
//   this kernel (K48): 12xLoad4 + 12xLoad2, packs 72, LDS stores 72,
//                     barriers 16, reduces 128 outputs, LDS loads 1536
// (Fill bytes/packs per mad identical to H65 and -25% vs slice 1;
//  barriers and reduces +33% vs the refused K64 geometry, -33% vs
//  slice 1. W fill per output still halved by the supertile reuse, and
//  LDS loads/mad are unchanged by design.)
//
// Occupancy estimate (declared, porteiro confirms in DXIL):
//   accF[2][4][4] 32 + accH[4][4] 16 + wr/xc 8 = 56 core registers,
//   + addresses/indices/fill temps ~14-22 => ~70-78 VGPR total (<=128;
//   unchanged from H65 - same accumulators/fragments, the Load2 half
//   of the fill adds at most a couple of temps).
//   LDS account (H67, in full): FXC cs_5_1 charges 8 B per
//   `groupshared half2` element. Stride = 24 k pairs + 1 anti-conflict
//   pad = 25, two arrays (sW, sX), 64 rows each:
//     declared (4 B/elem): 2 x 64 x 25 x 4 = 12800 B
//     compiled (8 B/elem): 2 x 64 x 25 x 8 = 25600 B
//   25600 <= 30 KiB (30720): 5120 B under target, 7168 B under the
//   32768 B hard limit. The refused H65 geometry read declared
//   2 x 64 x 33 x 4 = 16896 B / compiled 2 x 64 x 33 x 8 = 33792 B
//   (X4586). Sequential X reuse was already real in H65 (one sW and
//   one sX declaration; sX refilled after a barrier per column tile),
//   so it is not the cause: two resident X tiles would have compiled
//   at 3 x 64 x 33 x 8 = 50688 B, not the observed 33792 B.
//   Occupancy: compiled LDS gives 65536/25600 = 2 WG/CU (the H65
//   design expected 3 by its declared 16896 B; the refused geometry
//   would have compiled to 1 WG/CU at 33792 B). VGPR still allows 3,
//   so LDS is now the binding limit at 2 WG/CU - declared risk, the
//   porteiro reads the real VGPR/LDS in DXIL.
//   The probe core is accF16+accH16+frag8 ~50 VGPR; the extra accF
//   tile (16) is the price of holding both column tiles' outputs
//   while W is reused.
//
// Contract (no tail, no clamp): n % 64 == 0, ncols % 128 == 0 and
// k_dim % 48 == 0 (the 7 tower shapes, k = 768/3072, satisfy all
// three; they also satisfy the unchanged selftest runner's k % 64
// guard, but that guard alone does not imply % 48 - do not register
// a shape with k % 64 but not % 48 without updating the guard).
// Outside it the result is undefined; the caller guarantees it
// (direct selftest only, elem 31, no production gate).
//
// Root constants b0 (8 dwords), same layout as the slice-1 molde:
//   c[0]=n (rows of W), c[1]=k_dim, c[2]=ncols,
//   c[3]=w_row_bytes (K*2), c[4]=x_stride (BYTES, K*2: F16 activation),
//   c[5]=y_stride (floats, N), c[6]=0 (reserved), c[7]=0.
// Dispatch(ceil(n/64), ceil(ncols/128), 1).
// W is t0 (ByteAddressBuffer, plain F16, row = K*2 B), the F16 activation
// is u1 (RWByteAddressBuffer, row = x_stride B), Y is u0 (F32, contiguous
// [n, ncols]: Y[col*y_stride + row]). No SWAPPED_STORE variant.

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
#define K_TILE 48u
#define LDS_STRIDE 25u // 24 k pairs + 1 anti-conflict pad
#define K_PAIRS 24u

groupshared half2 sW[TILE][LDS_STRIDE];
groupshared half2 sX[TILE][LDS_STRIDE];

// One dword of packed F16 (low half = even k, high half = odd k) -> half2.
// The H27 probe / slice-1 idiom, paid only in the cooperative fill.
half2 pack_half2_word(uint w) {
    return (half2)float2(f16tof32(w & 0xffffu), f16tof32(w >> 16u));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint row0 = gid.x * TILE;
    const uint col0 = gid.y * 2u * TILE; // supertile: 2 column tiles of 64
    const uint row_l = tid >> 2;         // 64 rows, 4 threads each (fill map)
    const uint qi = tid & 3u;            // 12 f16 (Load4+Load2) per thread per operand

    float accF[2][4][4];
    [unroll]
    for (uint ai = 0; ai < 4u; ++ai) {
        [unroll]
        for (uint aj = 0; aj < 4u; ++aj) {
            accF[0][ai][aj] = 0.0f;
            accF[1][ai][aj] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += K_TILE) {
        // --- W tile: 12 F16 weights = Load4+Load2 per thread, as half2.
        // 4 threads/row x 12 f16 = the 48k chunk; slots qi*6..qi*6+5.
        // Filled ONCE per K chunk; both column tiles read this same sW.
        {
            const uint ke = k0 + qi * 12u;
            const uint bb = (row0 + row_l) * w_row_bytes + ke * 2u;
            const uint4 wv = W.Load4(bb);
            const uint2 wv2 = W.Load2(bb + 16u);
            const uint words[6] = {wv.x, wv.y, wv.z, wv.w, wv2.x, wv2.y};
            [unroll]
            for (uint j = 0u; j < 6u; ++j)
                sW[row_l][qi * 6u + j] = pack_half2_word(words[j]);
        }

        // --- Two column tiles over the resident W tile. sX is reused:
        // fill tile, barrier, compute, barrier (protects sX before the
        // next fill and sW before the next K chunk's fill).
        [unroll]
        for (uint tile = 0u; tile < 2u; ++tile) {
            {
                const uint ke = k0 + qi * 12u;
                const uint xb = (col0 + tile * TILE + row_l) * x_stride + ke * 2u;
                const uint4 xv = X.Load4(xb);
                const uint2 xv2 = X.Load2(xb + 16u);
                const uint words[6] = {xv.x, xv.y, xv.z, xv.w, xv2.x, xv2.y};
                [unroll]
                for (uint j = 0u; j < 6u; ++j)
                    sX[row_l][qi * 6u + j] = pack_half2_word(words[j]);
            }

            GroupMemoryBarrierWithGroupSync();

            // Slice-1/probe thread map: rows ty*4+lr, interleaved cols
            // tx+16*lc (distinct LDS banks at odd stride 25, as at 33).
            const uint wr0 = ty * 4u;
            const uint xc0 = tx;
            half2 accH[4][4];
            [unroll]
            for (uint ai = 0; ai < 4u; ++ai) {
                [unroll]
                for (uint aj = 0; aj < 4u; ++aj)
                    accH[ai][aj] = (half2)0.0f;
            }
            // Rolled kp loop (probe precedent): one kp body in the code
            // stream; wr/xc fragments are recycled across the 16 mads.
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
            // K-chunk reduce: even/odd accH lanes join the F32 accumulator.
            [unroll]
            for (uint ar = 0; ar < 4u; ++ar) {
                [unroll]
                for (uint ac = 0; ac < 4u; ++ac) {
                    const float2 v = (float2)accH[ar][ac];
                    accF[tile][ar][ac] += v.x + v.y;
                }
            }

            GroupMemoryBarrierWithGroupSync();
        }
    }

    [unroll]
    for (uint tile = 0u; tile < 2u; ++tile) {
        [unroll]
        for (uint sr = 0; sr < 4u; ++sr) {
            [unroll]
            for (uint sc = 0; sc < 4u; ++sc) {
                const uint row = row0 + ty * 4u + sr;
                const uint col = col0 + tile * TILE + tx + 16u * sc;
                if (row < n && col < ncols)
                    Y[col * y_stride + row] = accF[tile][sr][sc];
            }
        }
    }
}
