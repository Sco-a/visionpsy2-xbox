// F32 elementwise MUL: y[i] = a[i] * b[i] (SwiGLU gate / shortconv path).
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// Dispatch(ceil(total/64), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint total;
    uint pad0;
    uint pad1;
    uint pad2;
};

StructuredBuffer<float> A : register(t0);
StructuredBuffer<float> B : register(t1);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    if (i >= total)
        return;
    Y[i] = A[i] * B[i];
}
