// H27 arm-0 probe (H21 braco 0): synthetic packed-FMA throughput probe.
// NOT a ggml op; dispatched directly by the half2_probe selftest case
// (elem 26 in submit_ops, see ggml_d3d12.cpp). It exists to kill or confirm
// one hypothesis: on SM5.1/Xbox, does FXC emit packed half2 FMA at ~2x the
// FP32 rate, or is `half` promoted to `float` (no min16float before SM6.2)
// so a naive half2 kernel runs at FP32 rate plus conversion overhead?
//
// Two variants via the MODE compile-time define:
//   MODE=0 (probe_f32): 8 independent scalar FMA chains per thread.
//   MODE=1 (probe_f16): 4 independent half2 FMA chains per thread.
// The chain counts differ on purpose so the SCALAR-equivalent work is equal:
// each half2 FMA carries two lanes, so MODE=1 does 4 packed FMA/iter =
// 8 scalar FMA/iter = MODE=0. Same thread count, same iteration count
// (root constant `iters`), same loads. Therefore:
//   ratio = f32_ms / half2_ms  (~2.0 if packed half2 is real, ~1.0 if FXC
//   promoted half to float and merely does the same 8 scalar FMAs twice).
//
// Each chain is a bounded recurrence acc = mad(acc, decay, add) with
// decay in (0.75 .. 0.97) and add derived from the loaded input, so every
// accumulator stays in a small range forever: no half overflow, no runaway,
// and precision is irrelevant (this measures throughput, not accuracy).
// Registers, not memory, carry the loop: operands and accumulators are
// loaded/converted ONCE before the loop; the loop body is pure FMA.
// MODE=1 conversion on entry uses the explicit intrinsics f32tof16 (pack
// float -> half bits) and f16tof32 (bits -> float) per component, then a
// componentwise (half2) cast of the float2; the exit reduce converts each
// half2 accumulator back with a (float2) cast. Accumulation STAYS in half2
// across the whole loop (4 independent half2 chains, float reduce at the
// end): converting to float per iteration would inject a conversion into
// the measured loop and would measure the converter, not the FMA rate.
//
// The checksum written to the UAV depends on all chains, so the compiler
// cannot dead-code-eliminate the loop at /O2. Root constants (b0):
// c[0] = total threads, c[1] = iters. Dispatch(ceil(total/256), 1, 1).
// Input t0 is a float buffer with 2*total elements (thread tid reads the
// pair A[2*tid], A[2*tid+1] in both modes, so the loads are identical).
//
// Risk / fallback: if this FXC refuses `half2`/`mad` on half2 vectors for
// cs_5_1, the MODE=1 compile fails. scripts/compile-gpugemv-fxc.ps1 catches
// that for this shader only (warning + skip, no header emitted); the host
// treats a missing header as "probe absent" via __has_include, the
// half2_probe case is skipped, and MODE=0 alone proves nothing about
// packed rate (report it as such). Do not "fix" it by rewriting MODE=1 as
// float2: that would silently measure the FP32 rate under an f16 label.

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

#if MODE == 1
half2 pack_half2(float x, float y) {
    const uint hx = f32tof16(x);
    const uint hy = f32tof16(y);
    return (half2)float2(f16tof32(hx), f16tof32(hy));
}
#endif

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const float x = A[2u * tid];
    const float y = A[2u * tid + 1u];
#if MODE == 1
    // Four packed chains = eight scalar lanes, matching MODE=0.
    const half2 decay0 = (half2)float2(0.75f, 0.8125f);
    const half2 decay1 = (half2)float2(0.875f, 0.9375f);
    const half2 decay2 = (half2)float2(0.78125f, 0.84375f);
    const half2 decay3 = (half2)float2(0.90625f, 0.96875f);
    half2 acc0 = pack_half2(x * 0.00390625f, y * 0.005859375f);
    half2 acc1 = pack_half2(y * 0.0078125f, x * 0.009765625f);
    half2 acc2 = pack_half2(x * 0.01171875f, y * 0.013671875f);
    half2 acc3 = pack_half2(y * 0.015625f, x * 0.017578125f);
    const half2 add0 = acc0;
    const half2 add1 = acc1;
    const half2 add2 = acc2;
    const half2 add3 = acc3;
    for (uint it = 0; it < iters; ++it) {
        acc0 = mad(acc0, decay0, add0);
        acc1 = mad(acc1, decay1, add1);
        acc2 = mad(acc2, decay2, add2);
        acc3 = mad(acc3, decay3, add3);
    }
    const float2 v0 = (float2)acc0;
    const float2 v1 = (float2)acc1;
    const float2 v2 = (float2)acc2;
    const float2 v3 = (float2)acc3;
    Y[tid] = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
#else
    // Eight independent scalar chains; acc = mad(acc, decay, add).
    const float decay0 = 0.75f;
    const float decay1 = 0.78125f;
    const float decay2 = 0.8125f;
    const float decay3 = 0.84375f;
    const float decay4 = 0.875f;
    const float decay5 = 0.90625f;
    const float decay6 = 0.9375f;
    const float decay7 = 0.96875f;
    float acc0 = x * 0.00390625f;
    float acc1 = y * 0.005859375f;
    float acc2 = x * 0.0078125f;
    float acc3 = y * 0.009765625f;
    float acc4 = x * 0.01171875f;
    float acc5 = y * 0.013671875f;
    float acc6 = x * 0.015625f;
    float acc7 = y * 0.017578125f;
    const float add0 = acc0;
    const float add1 = acc1;
    const float add2 = acc2;
    const float add3 = acc3;
    const float add4 = acc4;
    const float add5 = acc5;
    const float add6 = acc6;
    const float add7 = acc7;
    for (uint it = 0; it < iters; ++it) {
        acc0 = mad(acc0, decay0, add0);
        acc1 = mad(acc1, decay1, add1);
        acc2 = mad(acc2, decay2, add2);
        acc3 = mad(acc3, decay3, add3);
        acc4 = mad(acc4, decay4, add4);
        acc5 = mad(acc5, decay5, add5);
        acc6 = mad(acc6, decay6, add6);
        acc7 = mad(acc7, decay7, add7);
    }
    Y[tid] = ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7));
#endif
}
