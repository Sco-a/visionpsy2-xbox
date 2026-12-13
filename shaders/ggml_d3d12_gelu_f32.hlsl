// F32 elementwise GELU. GELU_QUICK 0 (default) is the tanh form ggml computes
// in ggml-cpu/vec.h:
//   y = 0.5*x*(1 + tanh(0.7978845608*x*(1 + 0.044715*x*x)))
// GELU_QUICK 1 is the sigmoid form x/(1 + exp(-1.702*x)) (ggml_gelu_quick);
// the two clip models set clip.use_gelu=true, so only the tanh form runs.
// tanh(t) is written as 1 - 2/(exp(2t)+1): no other kernel in this backend
// depends on the fxc tanh intrinsic (it expands differently per compiler), and
// the expression saturates to +-1 on both tails without a branch
// (exp -> inf at t > 44, exp -> 0 at t < -44).
// Root constants b0: c[0] = total elements, c[1..3] = 0.
// 128 threads, not 64: 4304*1024 elements under one group per 64 would need
// 68864 groups, past the 65535 group limit. Dispatch(ceil(total/128), 1, 1).

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif
#ifndef GELU_QUICK
#define GELU_QUICK 0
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
#if GELU_QUICK
    Y[i] = x / (1.0f + exp(-1.702f * x));
#else
    const float t = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
    const float th = 1.0f - 2.0f / (exp(2.0f * t) + 1.0f);
    Y[i] = 0.5f * x * (1.0f + th);
#endif
}
