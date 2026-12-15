// F32 fill: y[i] = c for every element, matching ggml-cpu
// (llama.cpp/ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_fill_f32):
//   c is read from op_params[0] (ggml_get_op_params_f32(dst, 0)) and
//   written into each row of dst. src[0] is only the shape template
//   (ggml_fill_impl, llama.cpp/ggml/src/ggml.c: dst = ggml_dup_tensor(a),
//   so dst is dense with a's shape) and is never read, hence no t0 input.
// Root constants b0: c[0] = total elements, c[1] = asuint(c), c[2..3] = 0.
// Dispatch(ceil(total/64), 1, 1). No ByteAddressBuffer, no barriers.

#ifndef NUM_THREADS
#define NUM_THREADS 64
#endif

cbuffer Params : register(b0) {
    uint total;
    uint fill_bits;
    uint pad0;
    uint pad1;
};

RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    if (i >= total)
        return;
    Y[i] = asfloat(fill_bits);
}
