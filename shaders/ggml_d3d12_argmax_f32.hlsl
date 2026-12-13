// Greedy argmax over one F32 logits row (N = 1). 256 threads scan the
// vocabulary, then a groupshared tree picks the first maximum: equal
// values keep the lower index, NaN never wins. This matches
// llama_sampler_init_greedy's first-wins scan bit-for-bit.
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

[numthreads(NTHREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex) {
    float best = -1.0e38f;
    uint bi = 0;
    [loop]
    for (uint i = tid; i < n; i += NTHREADS) {
        const float v = X[i];
        if (v > best) {
            best = v;
            bi = i;
        }
    }
    gv[tid] = best;
    gi[tid] = bi;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = NTHREADS / 2u; s > 0u; s >>= 1) {
        if (tid < s) {
            const float v2 = gv[tid + s];
            const uint i2 = gi[tid + s];
            const float v1 = gv[tid];
            const uint i1 = gi[tid];
            if (v2 > v1 || (v2 == v1 && i2 < i1)) {
                gv[tid] = v2;
                gi[tid] = i2;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
        Y[0] = gi[0];
}
