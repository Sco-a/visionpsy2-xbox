// Greedy argmax over one F32 logits row (N = 1). 256 threads scan the
// vocabulary, then a groupshared tree picks the first maximum. This matches
// llama_sampler_init_greedy's first-wins scan bit-for-bit, including its
// NaN-at-index-0 behavior: index 0 is the initial selection, later NaNs are
// skipped, and equal values keep the lower index. A validity bit distinguishes
// an empty thread from a real -inf logit; no sentinel value is allowed to
// replace a real logit.
//
// b0: c[0]=n. Dispatch(1,1,1). Y (u0) receives the token id.

cbuffer Params : register(b0) {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<float> X : register(t0);
RWStructuredBuffer<uint> Y : register(u0);

#define NTHREADS 256

groupshared float gv[NTHREADS];
groupshared uint gi[NTHREADS];
groupshared uint gvalid[NTHREADS];

[numthreads(NTHREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex) {
    float best = 0.0f;
    uint bi = 0;
    uint valid = 0;
    // llama_sampler_greedy_apply starts with element zero, even when it is
    // NaN. Every later NaN is skipped because x > NaN is false.
    if (tid == 0u) {
        best = X[0];
        bi = 0;
        valid = 1;
    }
    [loop]
    for (uint i = tid; i < n; i += NTHREADS) {
        if (i == 0u)
            continue;
        const float v = X[i];
        if (v != v)
            continue;
        if (valid == 0u || v > best) {
            best = v;
            bi = i;
            valid = 1;
        }
    }
    gv[tid] = best;
    gi[tid] = bi;
    gvalid[tid] = valid;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = NTHREADS / 2u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float v2 = gv[tid + s];
            const uint i2 = gi[tid + s];
            const uint valid2 = gvalid[tid + s];
            const float v1 = gv[tid];
            const uint i1 = gi[tid];
            const uint valid1 = gvalid[tid];
            if (valid2 != 0u &&
                (valid1 == 0u || v2 > v1 || (v2 == v1 && i2 < i1))) {
                gv[tid] = v2;
                gi[tid] = i2;
            }
            gvalid[tid] = valid1 | valid2;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
        Y[0] = gvalid[0] != 0u ? gi[0] : 0u;
}
