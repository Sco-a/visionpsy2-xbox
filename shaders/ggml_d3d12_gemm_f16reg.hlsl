// H36 iteration 2: F16 x F16 GEMM with packed half2 fragments held in
// REGISTERS end to end - no groupshared operand passing at all. Slice 1
// (ggml_d3d12_gemm_f16packed.hlsl, elem 28) measured 0.49-0.57 TFLOPS on
// the 7 tower shapes with a correct packed kernel: the signature of FXC
// expanding half2 operands read back from LDS to float. The H27 probe
// measured packed throughput (ratio 1.742) only for half2 arithmetic in
// registers, never through LDS. Hypothesis under test here: `mad(half2)`
// stays packed when both operands are register fragments loaded straight
// from the global buffers, so this kernel deliberately pays redundant
// global loads (served by L1/L2 across the workgroup) instead of an LDS
// round trip. Abort criterion (H36): < 0.9 TFLOPS on the @1024 shapes
// kills FP16 GEMM on this toolchain; >= 1.0 TFLOPS unlocks slice 2
// (repack + production gate).
//
// Geometry (deviation from the H36 sketch's 8x2 micro-tile, justified in
// h36-fp16-gemm-reg.md sec.1): 256 threads [16x16 thread groups], each
// thread owns an 8 rows x 4 cols = 32-output micro-tile; workgroup tile
// 128x64. The wider micro-tile reuses each packed A fragment 4x and each
// B fragment 8x, which is what amortizes the per-thread pack conversion
// (the cost slice 1 paid once per LDS tile, here paid per thread and
// therefore the dominant overhead - see the register/instruction
// accounting in the H36 report). Register estimate per thread: accF
// 32 float + accH 32 half2 + fragments A 8x2 half2 + B 4x2 half2 = 88,
// plus ~20-30 addresses/indices/load-pack temps = ~108-118 VGPR, i.e.
// the <=128 target that keeps 2 workgroups resident per CU.
//
// Loop structure (two decoupled chunk sizes):
//   - fragment chunk: 2 K pairs (4 k) preloaded per thread via Load2
//     (4 F16 = 8 B per row/col), packed once on entry with the H27/slice-1
//     idiom, then a pure block of 64 packed MADs (8x4 outputs x 2 pairs)
//     with independent accumulator chains, probe-style.
//   - accumulation chunk: 16 K pairs (32 k) in half2 `accH`, then the
//     slice-1 reduce (float)accH.x + (float)accH.y into the F32 `accF`.
//     8 fragment chunks per reduce: the reduce costs 32 conversions per
//     512 packed MADs (~6%), and each half2 lane sums at most 16 products
//     before the F32 reduce - the same segmentation (and therefore the
//     same rounding order) as slice 1. F32 accumulation per pair was
//     rejected: it would inject a half2->float2 conversion + adds per
//     output per pair (64+ instructions per 32 MADs) into the core.
//
// Contract (no tail, no clamp): n % 128 == 0, ncols % 64 == 0 and
// k_dim % 32 == 0 (the 7 tower shapes satisfy all three; the n gate is
// the price of the 128-row tile). Outside it the result is undefined;
// the caller guarantees it (direct selftest only, no production gate).
//
// Root constants b0 (8 dwords), same layout as the slice-1/gemm_f16 molde:
//   c[0]=n (rows of W), c[1]=k_dim, c[2]=ncols,
//   c[3]=w_row_bytes (K*2), c[4]=x_stride (BYTES, K*2: F16 activation),
//   c[5]=y_stride (floats, N), c[6]=0 (reserved), c[7]=0.
// Dispatch(ceil(n/128), ceil(ncols/64), 1).
// W is t0 (ByteAddressBuffer, plain F16 [n, k], row = K*2 B), the F16
// activation is u1 (RWByteAddressBuffer [k, ncols], row = x_stride B),
// Y is u0 (F32, Y[col*y_stride + row]). No SWAPPED_STORE variant.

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

#define TILE_ROWS 128u
#define TILE_COLS 64u
#define ROWS_PER_THREAD 8u
#define COLS_PER_THREAD 4u
#define FRAG_PAIRS 2u    // K pairs held in registers at once (4 k)
#define ACC_PAIRS 16u    // K pairs per half2 accumulation chunk (32 k)
#define ACC_K 32u        // ACC_PAIRS * 2

// One dword of packed F16 (low half = even k, high half = odd k) -> half2.
// The H27 probe / slice-1 D1 idiom: exact (f16<->f32 is exact in both
// directions, no arithmetic on the values); cs_5_1 has no uint->half2
// bitcast (min16float is SM6.2 only). Paid once per fragment load, never
// inside the MAD block.
half2 pack_half2_word(uint w) {
    return (half2)float2(f16tof32(w & 0xffffu), f16tof32(w >> 16u));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u; // 16 column groups of 4 -> 64 cols
    const uint ty = tid >> 4;  // 16 row groups of 8 -> 128 rows
    const uint row0 = gid.x * TILE_ROWS;
    const uint col0 = gid.y * TILE_COLS;
    const uint my_row = row0 + ty * ROWS_PER_THREAD;
    const uint my_col = col0 + tx * COLS_PER_THREAD;

    float accF[ROWS_PER_THREAD][COLS_PER_THREAD];
    [unroll]
    for (uint ai = 0; ai < ROWS_PER_THREAD; ++ai) {
        [unroll]
        for (uint aj = 0; aj < COLS_PER_THREAD; ++aj)
            accF[ai][aj] = 0.0f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += ACC_K) {
        half2 accH[ROWS_PER_THREAD][COLS_PER_THREAD];
        [unroll]
        for (uint ai = 0; ai < ROWS_PER_THREAD; ++ai) {
            [unroll]
            for (uint aj = 0; aj < COLS_PER_THREAD; ++aj)
                accH[ai][aj] = (half2)0.0f;
        }

        // 8 fragment chunks of 4 k make one 32k accumulation chunk. The
        // chunk loop is rolled (not [unroll]) to keep the code body -
        // and with it the instruction-cache footprint - at one chunk;
        // every array index below is still a compile-time constant via
        // the inner [unroll] loops, so the fragments stay in registers.
        for (uint fk = 0u; fk < ACC_PAIRS * 2u; fk += FRAG_PAIRS * 2u) {
            const uint kk = k0 + fk;
            half2 fragA[ROWS_PER_THREAD][FRAG_PAIRS];
            half2 fragB[COLS_PER_THREAD][FRAG_PAIRS];

            // --- preload A fragments: one Load2 per row (4 F16 = 2 pairs)
            [unroll]
            for (uint lr = 0; lr < ROWS_PER_THREAD; ++lr) {
                const uint bb = (my_row + lr) * w_row_bytes + kk * 2u;
                const uint2 wv = W.Load2(bb);
                fragA[lr][0] = pack_half2_word(wv.x);
                fragA[lr][1] = pack_half2_word(wv.y);
            }
            // --- preload B fragments: one Load2 per column -------------
            [unroll]
            for (uint lc = 0; lc < COLS_PER_THREAD; ++lc) {
                const uint xb = (my_col + lc) * x_stride + kk * 2u;
                const uint2 xv = X.Load2(xb);
                fragB[lc][0] = pack_half2_word(xv.x);
                fragB[lc][1] = pack_half2_word(xv.y);
            }

            // --- pure packed-MAD block: 64 mad(half2), no loads, no
            // conversions, 32 independent accumulator chains. Lanes of
            // accH[r][c] sum the even/odd k of the same output.
            [unroll]
            for (uint p = 0; p < FRAG_PAIRS; ++p) {
                [unroll]
                for (uint ar = 0; ar < ROWS_PER_THREAD; ++ar) {
                    [unroll]
                    for (uint ac = 0; ac < COLS_PER_THREAD; ++ac)
                        accH[ar][ac] = mad(fragA[ar][p], fragB[ac][p], accH[ar][ac]);
                }
            }
        }

        // Accumulation-chunk reduce (slice-1 segmentation): the two accH
        // lanes are the even/odd-k partials of the same output.
        [unroll]
        for (uint ar = 0; ar < ROWS_PER_THREAD; ++ar) {
            [unroll]
            for (uint ac = 0; ac < COLS_PER_THREAD; ++ac) {
                const float2 v = (float2)accH[ar][ac];
                accF[ar][ac] += v.x + v.y;
            }
        }
    }

    [unroll]
    for (uint sr = 0; sr < ROWS_PER_THREAD; ++sr) {
        [unroll]
        for (uint sc = 0; sc < COLS_PER_THREAD; ++sc) {
            const uint row = my_row + sr;
            const uint col = my_col + sc;
            if (row < n && col < ncols)
                Y[col * y_stride + row] = accF[sr][sc];
        }
    }
}
