// Combine the split-K flash-attention partials with log-sum-exp.
// b0: c[0]=n_head, c[1]=dk, c[2]=splits, c[3]=0.
// P (t0) layout: [split][head][dk floats O | m | l]; Y (u0) is the FA output
// [dk, 1, n_head]. Dispatch(n_head, 1, 1), 128 threads (dk <= 128).

cbuffer Params : register(b0) {
    uint n_head;
    uint dk;
    uint splits;
    uint pad0;
};

StructuredBuffer<float> P : register(t0);
RWStructuredBuffer<float> Y : register(u0);

groupshared float gm;
groupshared float gl;

[numthreads(128, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint stride = dk + 2u;

    if (tid == 0u) {
        float m = -1.0e30f;
        [loop]
        for (uint s = 0u; s < splits; ++s)
            m = max(m, P[(s * n_head + head) * stride + dk]);
        float l = 0.0f;
        [loop]
        for (uint s2 = 0u; s2 < splits; ++s2) {
            const uint b = (s2 * n_head + head) * stride;
            l += P[b + dk + 1u] * exp(P[b + dk] - m);
        }
        gm = m;
        gl = l;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint d = tid;
    if (d < dk) {
        float o = 0.0f;
        [loop]
        for (uint s3 = 0u; s3 < splits; ++s3) {
            const uint b = (s3 * n_head + head) * stride;
            o += P[b + d] * exp(P[b + dk] - gm);
        }
        Y[head * dk + d] = gl > 0.0f ? o / gl : 0.0f;
    }
}
