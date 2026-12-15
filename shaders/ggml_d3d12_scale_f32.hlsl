// F32 elementwise scale: y[i] = x[i] * s + b, matching ggml-cpu
// (llama.cpp/ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_scale_f32):
//   s/b are read from op_params[0..1]; b == 0 takes the vec_scale path,
//   otherwise vec_mad1 adds b. One multiply-add here covers both: x*s + 0
//   differs from x*s only in the sign of an exact-zero result, which no
//   consumer in these graphs observes. The production case is the GDN-l2
//   SCALE after RMSNorm (1/sqrt(ne0), b = 0); bias support costs one add.
// Root constants b0: c[0] = total elements, c[1] = asuint(s),
// c[2] = asuint(b), c[3] = 0.
// Dispatch(ceil(total/64), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint total;
    uint scale_bits;
    uint bias_bits;
    uint pad0;
};

StructuredBuffer<float> X : register(t0);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    if (i >= total)
        return;
    Y[i] = X[i] * asfloat(scale_bits) + asfloat(bias_bits);
}
