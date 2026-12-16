// H60 decisive FP16 experiment (H56 sec.5.1): one shader, three arms, same
// math - isolate the operand source of a dressed 4x4 half2 core. NOT a ggml
// op; dispatched directly by the half2_ldsprobe selftest case (elem 30 in
// submit_ops, see ggml_d3d12.cpp), following the H27 half2 probe (elem 26)
// harness. No production gate, no repack, no live kernel touched.
//
//   MODE=0 (probe_reg): frags wr[4]/xc[4] live in registers (control arm).
//   MODE=1 (probe_ldsh): frags read from `groupshared half2` sW/sX[64][17],
//     filled once before the loop (slice-1 geometry, ggml_d3d12_gemm_f16packed).
//   MODE=2 (probe_ldsu): frags read from `groupshared uint` sW/sX[64][17] and
//     unpacked with pack_half2_word() on every read (slice-1 fallback).
//
// Geometry is slice 1's exactly: 256 threads, 64x64 tile, 4x4 output sub-tile
// per thread, thread map ty*4+lr (rows) / tx+16*lc (cols), LDS stride 17.
// What slice 1 and slice 2 could not isolate - fill, barriers, tails, shape
// variation, redundant global loads - is removed here: the fragments are ONE
// k pair, constant for the whole dispatch, filled once (MODE 1/2), and the
// loop has no barrier inside it. The only variable per arm is the source.
//
// Loop (both counts come from the root constants, like the H27 probe):
//   chunks = iters/16 chunks of [ 16 reps x 16 mad(half2) + reduce ]
// Each rep does 16 mad(half2) into accH[4][4] (same 16-deep half2
// accumulation as slice 1's K_PAIRS, then a reduce to accF[4][4] and a reset
// of accH). Scalar-equivalent work per thread per rep = 16 mad x 2 lanes x 2
// FLOP = 64 FLOP; per thread total = iters x 64. With the host's
// threads=65536 (256 workgroups x 256) and measured iters=32768 this is
// 65536 x 32768 x 64 = ~137 GFLOP, the H27 probe's funnel (H56 sec.5.1).
//
// Anti-hoist detail (the point of the fill): every LDS slot of a row holds
// the SAME pair (slot kp = the row's only pair, replicated over all 16 used
// columns), and the rep loop reads slot kp=rep. The values are therefore
// mathematically constant while the read address varies per rep, so FXC
// cannot hoist the groupshared loads out of the loop or promote them to
// registers (distinct addresses, runtime values) without proving slot
// equality across stores. If a future DXIL dump shows the loads hoisted
// anyway, MODE 1/2 measured the register arm twice - check the /Fc dump of
// the three arms before believing a null result (report, risks).
//
// Inputs are small (+/-0.05 from the host): a product is <= ~2.5e-3 and the
// 16-deep accH partial stays in half range, so no overflow and the reduce
// order matches slice 1. A layout (t0, float buffer, 256 floats/workgroup):
//   W pairs at A[gid.x*256 + row*2 + {0,1}],    row = 0..63
//   X pairs at A[gid.x*256 + 128 + row*2 + {0,1}], row = 0..63
// MODE 0 reads the same pairs straight into registers; MODE 1/2 fill them
// cooperatively (row_l = tid>>2, qi = tid&3 writes slots qi*4..qi*4+3, every
// (row, slot) exactly once) and barrier once. Root constants b0 (probe
// layout): c[0] = total threads, c[1] = iters (multiple of 16). Dispatch
// (total/256, 1, 1); contract total % 256 == 0 (host passes 65536).
// Y (u0) gets one checksum per thread (sum of accF), so the compiler cannot
// dead-code-eliminate the loop at /O2.
//
// Risk / fallback: if FXC refuses groupshared half2 (MODE 1), groupshared
// uint + unpack (MODE 2) or mad(half2) at cs_5_1, that arm's compile fails.
// scripts/compile-gpugemv-fxc.ps1/.sh catch it per arm (warning + skip, no
// header); the host's __has_include guard requires all three headers, so the
// half2_ldsprobe case is absent instead of half-measured. Do not rewrite a
// refused arm as float2: that would silently measure the FP32 rate under an
// f16 label (H27 precedent).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

#ifndef MODE
#define MODE 0
#endif

cbuffer Params : register(b0) {
    uint total;
    uint iters;
    uint pad0;
    uint pad1;
};

StructuredBuffer<float> A : register(t0);
RWStructuredBuffer<float> Y : register(u0);

#define TILE 64u
#define LDS_STRIDE 17u
#define SUB 4u
#define REPS 16u

#if MODE == 1
groupshared half2 sW[TILE][LDS_STRIDE];
groupshared half2 sX[TILE][LDS_STRIDE];
#elif MODE == 2
groupshared uint sW[TILE][LDS_STRIDE];
groupshared uint sX[TILE][LDS_STRIDE];
#endif

// One pair of floats -> half2. Exact per component (f32 -> f16 rounding is
// the same operation the MODE 2 bit pack performs via f32tof16 below, so the
// three arms start from identical half values).
half2 pack_pair(float lo, float hi) {
    return (half2)float2(lo, hi);
}

#if MODE == 2
// One pair of floats -> one dword of packed F16 (low = even k, high = odd k).
uint pack_word(float lo, float hi) {
    return f32tof16(lo) | (f32tof16(hi) << 16u);
}

// One dword of packed F16 -> half2 (slice-1 idiom: exact both directions).
half2 unpack_half2_word(uint w) {
    return (half2)float2(f16tof32(w & 0xffffu), f16tof32(w >> 16u));
}
#endif

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint base_w = gid.x * 256u;
    const uint base_x = base_w + 128u;

#if MODE != 0
    // Cooperative 1x fill, slice-1 row map: 64 rows, 4 threads per row, each
    // thread replicates its row's single pair into slots qi*4..qi*4+3, so
    // every (row, kp) slot is written exactly once with the same values.
    {
        const uint row_l = tid >> 2;
        const uint qi = tid & 3u;
        const float w_lo = A[base_w + row_l * 2u];
        const float w_hi = A[base_w + row_l * 2u + 1u];
        const float x_lo = A[base_x + row_l * 2u];
        const float x_hi = A[base_x + row_l * 2u + 1u];
#if MODE == 1
        const half2 wp = pack_pair(w_lo, w_hi);
        const half2 xp = pack_pair(x_lo, x_hi);
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            sW[row_l][qi * 4u + j] = wp;
            sX[row_l][qi * 4u + j] = xp;
        }
#else
        const uint ww = pack_word(w_lo, w_hi);
        const uint xw = pack_word(x_lo, x_hi);
        [unroll]
        for (uint j = 0u; j < 4u; ++j) {
            sW[row_l][qi * 4u + j] = ww;
            sX[row_l][qi * 4u + j] = xw;
        }
#endif
    }
    GroupMemoryBarrierWithGroupSync();
#else
    // MODE 0: the same pairs straight into registers (slice-1 thread map).
    half2 wr[SUB];
    half2 xc[SUB];
    [unroll]
    for (uint lr = 0u; lr < SUB; ++lr) {
        const uint r = ty * 4u + lr;
        wr[lr] = pack_pair(A[base_w + r * 2u], A[base_w + r * 2u + 1u]);
    }
    [unroll]
    for (uint lc = 0u; lc < SUB; ++lc) {
        const uint c = tx + 16u * lc;
        xc[lc] = pack_pair(A[base_x + c * 2u], A[base_x + c * 2u + 1u]);
    }
#endif

    const uint wr0 = ty * 4u;
    const uint xc0 = tx;

    float accF[SUB][SUB];
    [unroll]
    for (uint ai = 0u; ai < SUB; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < SUB; ++aj)
            accF[ai][aj] = 0.0f;
    }

    const uint chunks = iters >> 4u; // iters is a multiple of 16 (contract)
    for (uint chunk = 0u; chunk < chunks; ++chunk) {
        half2 accH[SUB][SUB];
        [unroll]
        for (uint ai = 0u; ai < SUB; ++ai) {
            [unroll]
            for (uint aj = 0u; aj < SUB; ++aj)
                accH[ai][aj] = (half2)0.0f;
        }

        // Rolled on purpose: kp = rep varies per rep, which is what keeps
        // the MODE 1/2 groupshared loads inside the loop (see header).
        for (uint rep = 0u; rep < REPS; ++rep) {
#if MODE == 1
            half2 wr[SUB];
            half2 xc[SUB];
            [unroll]
            for (uint lr = 0u; lr < SUB; ++lr)
                wr[lr] = sW[wr0 + lr][rep];
            [unroll]
            for (uint lc = 0u; lc < SUB; ++lc)
                xc[lc] = sX[xc0 + 16u * lc][rep];
#elif MODE == 2
            half2 wr[SUB];
            half2 xc[SUB];
            [unroll]
            for (uint lr = 0u; lr < SUB; ++lr)
                wr[lr] = unpack_half2_word(sW[wr0 + lr][rep]);
            [unroll]
            for (uint lc = 0u; lc < SUB; ++lc)
                xc[lc] = unpack_half2_word(sX[xc0 + 16u * lc][rep]);
#endif
            [unroll]
            for (uint ar = 0u; ar < SUB; ++ar) {
                [unroll]
                for (uint ac = 0u; ac < SUB; ++ac)
                    accH[ar][ac] = mad(wr[ar], xc[ac], accH[ar][ac]);
            }
        }

        // Slice-1 reduce every 16 reps: the two accH lanes are the even/odd
        // partials of the same output; reset accH for the next chunk.
        [unroll]
        for (uint ar = 0u; ar < SUB; ++ar) {
            [unroll]
            for (uint ac = 0u; ac < SUB; ++ac) {
                const float2 v = (float2)accH[ar][ac];
                accF[ar][ac] += v.x + v.y;
            }
        }
    }

    float sum = 0.0f;
    [unroll]
    for (uint ai = 0u; ai < SUB; ++ai) {
        [unroll]
        for (uint aj = 0u; aj < SUB; ++aj)
            sum += accF[ai][aj];
    }
    const uint flat = gid.x * NUM_THREADS + tid;
    if (flat < total)
        Y[flat] = sum;
}
