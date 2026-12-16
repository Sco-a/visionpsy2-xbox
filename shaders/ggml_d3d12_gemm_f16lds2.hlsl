// H65 geometry 2: packed FP16 GEMM built on what the H60 decisive probe
// (shaders/ggml_d3d12_half2_ldsprobe.hlsl, elem 30) measured on console:
//   REG (fragments in registers)      1.354 TFLOPS
//   LDSH (groupshared half2 -> mad)   1.130 TFLOPS  (83% of REG)
//   LDSU (groupshared uint + unpack)  0.640 TFLOPS
// LDS-half2 is therefore NOT promoted to float by FXC: the dressed 4x4
// half2 core sustains ~1.13 TFLOPS when fed from `groupshared half2` at
// 0.5 LDS loads/mad with zero fill/barrier inside the loop. Slice 1
// (ggml_d3d12_gemm_f16packed.hlsl, 0.49-0.57 TFLOPS) ran that same core
// but paid a cooperative global fill (Load4 + f16tof32 pack per pair),
// two GroupMemory barriers and an F32 reduce every K_TILE=32 slice.
// This kernel keeps slice 1's core and attacks exactly those three
// per-slice costs; it does not touch slice 1, slice 2 or the probe.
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
//     W global Load4s+packs per output halve vs slice 1 (see counts).
//  3. K_TILE 64 (32 k pairs) instead of 32: one fill+barrier pair and
//     one accH reduce serve 2x the work. accH still reduces every
//     32 pairs per lane (host simulation: rel ~1e-3 at the 3e-3 gate,
//     sec. precision in the H65 report). The kp loop is rolled (probe
//     precedent) to keep the code body at one kp instead of 32.
//  4. Register fragments recycled per kp exactly as in the probe:
//     wr[4]/xc[4] are loaded from LDS once per kp and feed 16 packed
//     mad(half2) into accH[4][4]; the column tile loop then reuses
//     the resident sW tile for the second tile. LDS loads/mad stay
//     0.5, the ratio the LDSH arm proved sustains 1.13 TFLOPS.
//
// Per-thread work over 1024 packed mad (declared counts vs slice 1):
//   slice1 x4 tiles : Load4 8 (W4+X4), packs 32, LDS stores 32,
//                     barriers 8, reduces 64 outputs, LDS loads 512
//   this kernel    : Load4 6 (W2+X2+X2), packs 24, LDS stores 24,
//                     barriers 4, reduces 32 outputs, LDS loads 512
// (W fill per mad -50%; total fill/pack -25%; barriers -50%;
//  reduces -50%. X fill and LDS loads/mad are unchanged by design.)
//
// Occupancy estimate (declared, porteiro confirms in DXIL):
//   accF[2][4][4] 32 + accH[4][4] 16 + wr/xc 8 = 56 core registers,
//   + addresses/indices/fill temps ~14-22 => ~70-78 VGPR total (<=128).
//   LDS: sW+sX = 2 x 64 x 33 x 4 B = 16896 B/workgroup (stride 33 =
//   32 k pairs + 1 anti-conflict pad) => 3 WG/CU by LDS, 3 by VGPR.
//   The probe core is accF16+accH16+frag8 ~50 VGPR; the extra accF
//   tile (16) is the price of holding both column tiles' outputs
//   while W is reused. Sequential X-tile reuse (one sX buffer)
//   keeps LDS at 16896 B instead of 25344 B for two resident X tiles.
//
// Contract (no tail, no clamp): n % 64 == 0, ncols % 128 == 0 and
// k_dim % 64 == 0 (the 7 tower shapes satisfy all three). Outside it
// the result is undefined; the caller guarantees it (direct selftest
// only, elem 31, no production gate).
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
#define K_TILE 64u
#define LDS_STRIDE 33u // 32 k pairs + 1 anti-conflict pad
#define K_PAIRS 32u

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
    const uint qi = tid & 3u;            // 16 f16 (2 Load4) per thread per operand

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
        // --- W tile: 16 F16 weights = 2x Load4 per thread, stored as half2.
        // Filled ONCE per K chunk; both column tiles read this same sW.
        [unroll]
        for (uint fj = 0u; fj < 2u; ++fj) {
            const uint ke = k0 + fj * 32u + qi * 8u;
            const uint bb = (row0 + row_l) * w_row_bytes + ke * 2u;
            const uint4 wv = W.Load4(bb);
            const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            [unroll]
            for (uint j = 0u; j < 4u; ++j)
                sW[row_l][fj * 16u + qi * 4u + j] = pack_half2_word(words[j]);
        }

        // --- Two column tiles over the resident W tile. sX is reused:
        // fill tile, barrier, compute, barrier (protects sX before the
        // next fill and sW before the next K chunk's fill).
        [unroll]
        for (uint tile = 0u; tile < 2u; ++tile) {
            [unroll]
            for (uint fj = 0u; fj < 2u; ++fj) {
                const uint ke = k0 + fj * 32u + qi * 8u;
                const uint xb = (col0 + tile * TILE + row_l) * x_stride + ke * 2u;
                const uint4 xv = X.Load4(xb);
                const uint words[4] = {xv.x, xv.y, xv.z, xv.w};
                [unroll]
                for (uint j = 0u; j < 4u; ++j)
                    sX[row_l][fj * 16u + qi * 4u + j] = pack_half2_word(words[j]);
            }

            GroupMemoryBarrierWithGroupSync();

            // Slice-1/probe thread map: rows ty*4+lr, interleaved cols
            // tx+16*lc (distinct LDS banks at stride 33).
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
