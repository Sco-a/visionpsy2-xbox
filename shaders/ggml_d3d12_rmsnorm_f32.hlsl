// F32 RMSNorm for any row width: y[row*n + i] = x[row*n + i] *
// rsqrt(sum(x[row]^2)/n + eps). One group per row, 128 threads; each thread
// walks i = tid, tid+128, ... twice (sum, then store). Root constants b0:
//   c[0] = n (elements per row, any positive value), c[1] = rows,
//   c[2] = asuint(eps), c[3] = flags (bit0 fused MUL weight, bit1 fused ADD,
//   bit2 strided X rows, bit3 fused SCALE), c[4] = s1 (X stride of ne[1] in
//   floats), c[5] = s2 (X stride of ne[2] in floats), c[6] = ne1 (rows per
//   token), c[7] = asuint(scale) when bit3 is set.
// With bit2 set, row decomposes as h = row % ne1, t = row / ne1 and X is
// read at h*s1 + t*s2 + i while Y (and the fused-ADD sum) stay dense at
// row*n + i. Without it the indexing is exactly the dense row*n form.
// Dispatch(1, rows, 1). The reduction is sequential and uses [loop] on
// purpose: fxc /O2 mis-compiles the equivalent tree reduction on GCN2.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

cbuffer Params : register(b0) {
    uint n;
    uint rows;
    uint eps_bits;
    uint pad0;
    uint s1;
    uint s2;
    uint ne1r;
    uint scale_bits;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> W : register(t1);
StructuredBuffer<float> B : register(t2);
RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> SUM : register(u1);

groupshared float partial[NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint ybase = row * n;
    const float eps = asfloat(eps_bits);

    const bool has_w = (pad0 & 1u) != 0u;   // fused MUL(weight)
    const bool has_add = (pad0 & 2u) != 0u; // fused ADD(a,b): also write the sum
    const bool strided = (pad0 & 4u) != 0u; // X rows strided, Y dense
    const bool has_scale = (pad0 & 8u) != 0u; // fused SCALE(s, 0)
    const float out_scale = asfloat(scale_bits);
    uint xbase = ybase;
    if (strided && ne1r > 0u)
        xbase = (row % ne1r) * s1 + (row / ne1r) * s2;
    float sum = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = X[xbase + i] + (has_add ? B[ybase + i] : 0.0f);
        sum += x * x;
    }
    partial[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    float total = 0.0f;
    if (tid == 0) {
        [loop]
        for (uint j = 0; j < NUM_THREADS; ++j)
            total += partial[j];
        partial[0] = rsqrt(total / (float)n + eps);
    }
    GroupMemoryBarrierWithGroupSync();

    const float scale = partial[0];
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = X[xbase + i] + (has_add ? B[ybase + i] : 0.0f);
        if (has_add)
            SUM[ybase + i] = x;
        const float w = has_w ? W[i] : 1.0f;
        float y = x * scale * w;
        if (has_scale)
            y *= out_scale;
        Y[ybase + i] = y;
    }
}
