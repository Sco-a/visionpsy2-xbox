// F32 elementwise sigmoid: y[i] = 1 / (1 + exp(-x[i])), matching ggml-cpu
// (llama.cpp/ggml/src/ggml-cpu/unary-ops.cpp op_sigmoid):
//   1.f / (1.f + expf(-x))
// No clamp on the CPU side, and none here: for x >> 0, exp(-x) underflows
// toward 0 and y -> 1; for x << 0, exp(-x) overflows toward +inf and
// 1 / (1 + inf) == 0, the same saturation the CPU computes. The SiLU
// shader already evaluates this exact exp(-x) denominator on the GPU.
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
    Y[i] = 1.0f / (1.0f + exp(-x));
}
