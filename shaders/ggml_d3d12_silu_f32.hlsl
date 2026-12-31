// F32 elementwise SiLU: y[i] = x[i] * sigmoid(x[i]).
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

StructuredBuffer<float> X : register(t0);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    if (i >= total)
        return;
    const float x = X[i];
    Y[i] = x / (1.0f + exp(-x));
}
