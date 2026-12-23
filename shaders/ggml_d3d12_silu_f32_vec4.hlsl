// F32 elementwise SiLU with FOUR elements per thread through Load4/Store4:
//   y[i] = x[i] / (1 + exp(-x[i]))
// Exact expression of ggml_d3d12_silu_f32.hlsl. The scalar kernel runs one
// element per thread at ~14.6 GB/s on the LM conv_output shapes; four
// independent loads per thread quadruple the bytes in flight and cut the wave
// count 4x.
//
// ByteAddressBuffer is required for Load4; the backend binds the same root
// SRV/UAV slots as the scalar kernel (t0 = X, u0 = Y; elem == 2 does not bind
// t1), so the wiring is a PSO swap plus the dispatch change below. Load4/Store4
// need 16-byte alignment: tensor bases are 256-byte aligned and the element
// offset is a multiple of 4 floats. The host gate must keep the scalar PSO when
// an operand base is not 16-byte aligned.
//
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// Dispatch(ceil(total / (4 * NUM_THREADS)), 1, 1).
// Exact alias Y == X is safe: each element is read before it is written and
// every thread owns a disjoint 4-element block.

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

float silu(float x) {
    return x / (1.0f + exp(-x));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint e = i * 4u;
    if (e >= total)
        return;
    if (e + 4u <= total) {
        const float4 x = asfloat(X.Load4(e * 4u));
        const float4 y = float4(silu(x.x), silu(x.y), silu(x.z), silu(x.w));
        Y.Store4(e * 4u, asuint(y));
        return;
    }
    // Tail: fewer than four elements left.
    for (uint k = e; k < total; ++k)
        Y.Store(k * 4u, asuint(silu(asfloat(X.Load(k * 4u)))));
}
