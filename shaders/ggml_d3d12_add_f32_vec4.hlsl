// F32 elementwise ADD with FOUR elements per thread through Load4/Store4:
//   y[i] = a[i] + b[i]
// Same-shape residual path (GGML_OP_ADD, elem == 3 in the backend). The scalar
// kernel (ggml_d3d12_add_f32.hlsl) runs one element per thread at ~19 GB/s,
// half of the 38.63 GB/s streaming ceiling measured on the console; four
// independent loads per thread quadruple the bytes in flight and cut the wave
// count 4x.
//
// ByteAddressBuffer is required for Load4; the backend binds the same root
// SRV/UAV slots as the scalar kernel (t0 = A, t1 = B, u0 = Y), so the wiring is
// a PSO swap plus the dispatch change below. Load4/Store4 need 16-byte
// alignment: tensor bases are 256-byte aligned and the element offset is a
// multiple of 4 floats. The host gate must keep the scalar PSO when any operand
// base is not 16-byte aligned.
//
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// Dispatch(ceil(total / (4 * NUM_THREADS)), 1, 1).
// Exact alias Y == A or Y == B is safe: each element is read before it is
// written and every thread owns a disjoint 4-element block.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint total;
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint e = i * 4u;
    if (e >= total)
        return;
    if (e + 4u <= total) {
        const float4 a = asfloat(A.Load4(e * 4u));
        const float4 b = asfloat(B.Load4(e * 4u));
        Y.Store4(e * 4u, asuint(a + b));
        return;
    }
    // Tail: fewer than four elements left.
    for (uint k = e; k < total; ++k)
        Y.Store(k * 4u, asuint(asfloat(A.Load(k * 4u)) + asfloat(B.Load(k * 4u))));
}
