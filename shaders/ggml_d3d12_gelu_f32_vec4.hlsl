// F32 GELU (tanh form, the exact expression of ggml_d3d12_gelu_f32.hlsl and
// ggml-cpu/vec.h) with FOUR elements per thread through Load4/Store4.
//
// The scalar kernel runs the tower's [3072, 1024] GELU at ~19.9 GB/s, half of
// the 38.63 GB/s streaming ceiling measured on the console (gpubw probe). One
// element per thread leaves a single load in flight per thread; four
// independent ones quadruple the bytes in flight and cut the wave count 4x.
// Same pattern applies to the other streaming elementwise kernels (add, mul,
// silu): this file is the reference shape.
//
// ByteAddressBuffer instead of StructuredBuffer is required for Load4; the
// backend binds the same root SRV/UAV slots (t0 input, u0 output), so the
// wiring is a PSO swap. Load4/Store4 need 16-byte alignment: the tensor bases
// are 256-byte aligned and the element offset is a multiple of 4 floats.
//
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// Dispatch(ceil(total / (4 * NUM_THREADS)), 1, 1).

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint total;
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer X : register(t0);
RWByteAddressBuffer Y : register(u0);

float gelu(float x) {
    const float t = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    const float th = 1.0f - 2.0f / (exp(2.0f * t) + 1.0f);
    return 0.5f * x * (1.0f + th);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint e = i * 4u;
    if (e >= total)
        return;
    if (e + 4u <= total) {
        const float4 x = asfloat(X.Load4(e * 4u));
        const float4 y = float4(gelu(x.x), gelu(x.y), gelu(x.z), gelu(x.w));
        Y.Store4(e * 4u, asuint(y));
        return;
    }
    // Tail: fewer than four elements left.
    for (uint k = e; k < total; ++k) {
        const float x = asfloat(X.Load(k * 4u));
        Y.Store(k * 4u, asuint(gelu(x)));
    }
}
