// F32 broadcast over the leading dimension, one thread per element:
//   BCAST_MODE 0 (GGML_OP_MUL): y[i] = a[i] * b[i % C]   (a [C,N] x weight [C])
//   BCAST_MODE 1 (GGML_OP_ADD): y[i] = a[i] + b[i % C]   (same shape, the bias
//                                                          of the LayerNorm pair)
// a is contiguous [C, N]; b is [C] (ne[1] == 1). Compile twice with
// -D BCAST_MODE=0/1 so the operation is a compile-time constant.
//
// fxc /Od on GCN2 does not map the cbuffer dwords to the declared width/rows
// fields reliably (the selftest measured width=rows, then all-zero with the
// packed dword). The collector stages C | (N << 16) in u1, so the shader reads
// the geometry from the same UAV the matmuls use and the cbuffer stays unused.
// Dispatch(ceil(C*N/256), 1, 1). No barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

#ifndef BCAST_MODE
#define BCAST_MODE 0
#endif

cbuffer Params : register(b0) {
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

StructuredBuffer<float> A : register(t0);
StructuredBuffer<float> B : register(t1);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer P : register(u1);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint packed = P.Load(0);
    const uint width = packed & 0xffffu;
    const uint rows = packed >> 16;
    if (width == 0 || i >= width * rows)
        return;
    const float a = A[i];
    const float b = B[i % width];
#if BCAST_MODE == 0
    Y[i] = a * b;
#else
    Y[i] = a + b;
#endif
}
