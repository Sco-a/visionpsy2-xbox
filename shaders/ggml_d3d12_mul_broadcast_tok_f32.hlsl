// F32 per-token broadcast MUL: y[i] = a[i] * b[token], with
// a [C0, C1, N], b [1, 1, N] and token = i / (C0 * C1).
// This is the Ministral inp_attn_scale: one scalar per token, not per leading
// dimension, so the leading-dimension mul_broadcast kernel cannot express it.

#ifndef NUM_THREADS
#define NUM_THREADS 256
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
    Y[i] = A[i] * B[i / width];
}
