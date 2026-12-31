// F32 SWIGLU (fused): y[row*nc + c] = silu(x) * g. With src1 == nullptr the
// x/g pair comes from the two halves of src0 (split mode) unless swapped.
// With src1 != nullptr (the llama.cpp ffn_gate/ffn_up form) x = src0 and
// g = src1, both [nc, rows]. Matches ggml_vec_swiglu_f32
// (llama.cpp/ggml/src/ggml-cpu/vec.cpp:417) and the pointer selection in
// ggml_compute_forward_swiglu_f32 (ggml-cpu/ops.cpp:3350-3380).
//
// Root constants b0: c[0]=nc, c[1]=rows, c[2]=swapped, c[3]=has_src1.
// Dispatch(ceil(nc*rows/64), 1, 1), one thread per output.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint nc;
    uint rows;
    uint swapped;
    uint has_src1;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> X2 : register(t1);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint total = nc * rows;
    if (i >= total)
        return;
    const uint row = i / nc;
    const uint c = i % nc;
    const uint base = row * 2u * nc;
    float x;
    float g;
    if (has_src1 != 0u) {
        x = X[i];
        g = X2[i];
    } else {
        x = swapped != 0u ? X[base + nc + c] : X[base + c];
        g = swapped != 0u ? X[base + c] : X[base + nc + c];
    }
    Y[i] = (x / (1.0f + exp(-x))) * g;
}
