// F32 elementwise softplus: y[i] = log(1 + exp(x[i])), matching ggml-cpu
// (llama.cpp/ggml/src/ggml-cpu/unary-ops.cpp op_softplus):
//   (x > 20.0f) ? x : logf(1.0f + expf(x))
// The x > 20 branch is the CPU clamp: above it log(1+exp(x)) == x in f32
// anyway, and exp(x) would overflow f32 near x = 89. For x << 0, exp(x)
// underflows toward 0 and log(1) == 0, the same tail the CPU computes
// (no log1p in HLSL, and the CPU form does not use one either).
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// Dispatch(ceil(total/64), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 64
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
    Y[i] = (x > 20.0f) ? x : log(1.0f + exp(x));
}
