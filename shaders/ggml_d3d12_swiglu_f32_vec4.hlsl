// F32 SWIGLU (fused) with FOUR output elements per thread through Load4/Store4:
//   y[row*nc + c] = silu(x) * g,  silu(x) = x / (1 + exp(-x))
// Same semantics as ggml_d3d12_swiglu_f32.hlsl: with has_src1 != 0, x = src0
// and g = src1, both dense [nc, rows]; with has_src1 == 0 the x/g pair comes
// from the two halves of src0 (split mode), swapped when swapped != 0. Matches
// ggml_vec_swiglu_f32 and the pointer selection in
// ggml_compute_forward_swiglu_f32.
//
// Root constants b0 (same 8-dword layout as the scalar kernel):
//   c[0]=nc, c[1]=rows, c[2]=swapped, c[3]=has_src1, c[4..7]=0.
// Bindings: t0 = X, t1 = X2, u0 = Y.
// Dispatch(ceil(nc*rows / (4 * NUM_THREADS)), 1, 1).
// Vector fast path: has_src1 mode is flat contiguous for any nc; split mode
// requires nc % 4 == 0 so a 4-element block never crosses a row's x/g halves.
// Otherwise the thread falls back to scalar loads/stores for its four
// elements. Load4/Store4 need 16-byte aligned tensor bases (host gate).

#ifndef NUM_THREADS
#define NUM_THREADS 64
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

ByteAddressBuffer X : register(t0);
ByteAddressBuffer X2 : register(t1);
RWByteAddressBuffer Y : register(u0);

float silu(float x) {
    return x / (1.0f + exp(-x));
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint total = nc * rows;
    const uint e = i * 4u;
    if (e >= total)
        return;
    const bool can_vec = has_src1 != 0u || (nc & 3u) == 0u;
    if (can_vec && e + 4u <= total) {
        float4 x;
        float4 g;
        if (has_src1 != 0u) {
            x = asfloat(X.Load4(e * 4u));
            g = asfloat(X2.Load4(e * 4u));
        } else {
            const uint row = e / nc;
            const uint c = e - row * nc;
            const uint base = row * 2u * nc;
            const uint xo = base + (swapped != 0u ? nc + c : c);
            const uint go = base + (swapped != 0u ? c : nc + c);
            x = asfloat(X.Load4(xo * 4u));
            g = asfloat(X.Load4(go * 4u));
        }
        const float4 y = float4(silu(x.x) * g.x, silu(x.y) * g.y, silu(x.z) * g.z,
                                silu(x.w) * g.w);
        Y.Store4(e * 4u, asuint(y));
        return;
    }
    // Tail or split rows with nc % 4 != 0: scalar per-element path.
    const uint end = min(e + 4u, total);
    for (uint k = e; k < end; ++k) {
        const uint row = k / nc;
        const uint c = k - row * nc;
        float x;
        float g;
        if (has_src1 != 0u) {
            x = asfloat(X.Load(k * 4u));
            g = asfloat(X2.Load(k * 4u));
        } else {
            const uint base = row * 2u * nc;
            const uint xo = base + (swapped != 0u ? nc + c : c);
            const uint go = base + (swapped != 0u ? c : nc + c);
            x = asfloat(X.Load(xo * 4u));
            g = asfloat(X.Load(go * 4u));
        }
        Y.Store(k * 4u, asuint(silu(x) * g));
    }
}
