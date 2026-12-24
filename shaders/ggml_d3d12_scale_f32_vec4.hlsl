// F32 elementwise scale with FOUR elements per thread through Load4/Store4:
//   y[i] = x[i] * s + b
// Same contract as ggml_d3d12_scale_f32.hlsl (matches ggml-cpu
// ggml_compute_forward_scale_f32; production case is the GDN-l2 SCALE after
// RMSNorm, s = 1/sqrt(ne0), b = 0).
//
// Root constants b0: c[0] = total elements, c[1] = asuint(s),
//   c[2] = asuint(b), c[3] = 0.
// Bindings: t0 = X, u0 = Y (elem == 25 does not bind t1).
// Dispatch(ceil(total / (4 * NUM_THREADS)), 1, 1).
// Load4/Store4 need 16-byte aligned tensor bases (host gate); exact alias
// Y == X is safe (each element read before written, disjoint 4-element blocks).

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint total;
    uint scale_bits;
    uint bias_bits;
    uint pad0;
};

ByteAddressBuffer X : register(t0);
RWByteAddressBuffer Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint e = i * 4u;
    if (e >= total)
        return;
    const float s = asfloat(scale_bits);
    const float b = asfloat(bias_bits);
    if (e + 4u <= total) {
        const float4 x = asfloat(X.Load4(e * 4u));
        Y.Store4(e * 4u, asuint(x * s + b));
        return;
    }
    // Tail: fewer than four elements left.
    for (uint k = e; k < total; ++k)
        Y.Store(k * 4u, asuint(asfloat(X.Load(k * 4u)) * s + b));
}
