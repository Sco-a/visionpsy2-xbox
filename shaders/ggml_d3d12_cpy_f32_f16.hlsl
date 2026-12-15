// H5 candidate (not integrated): GGML_OP_CPY with a type change, F32 -> F16,
// for the CLIP tower FLASH_ATTN branch (clip.cpp casts permuted K/V views to
// F16 before ggml_flash_attn_ext). Shape and element order are preserved; the
// source may be a permuted view (the tower K/V after ggml_permute), the
// destination is the fresh contiguous F16 tensor ggml_cast allocates.
// One thread converts one pair of F32 values, so every UAV store is one
// aligned dword and ne[0] must be even. Loads are clamped to the last valid
// source element: fxc flattens branches and executes loads in untaken ones
// (same contract as ggml_d3d12_copy_strided3d_f32.hlsl).
//
// Root constants b0: c[0..2] = src ne0/ne1/ne2, c[3..5] = src nb0/nb1/nb2 in
// floats (bytes/4), c[6] = total pair threads (nelements/2), c[7] = last
// valid src element index (floats). Dispatch(ceil(pairs/256), 1, 1).
// Src is t0, dst is u0. F32->F16 uses round-to-nearest-even to match ggml's
// fp32->fp16 cast; the HLSL f32tof16 intrinsic does not (same helper as
// ggml_d3d12_set_rows_f32_f16.hlsl).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint ne0;
    uint ne1;
    uint ne2;
    uint nb0;
    uint nb1;
    uint nb2;
    uint total;
    uint src_last;
};

ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Dst : register(u0);

uint f32_to_h16_rne(float x) {
    const uint u = asuint(x);
    const uint sign = (u >> 16) & 0x8000u;
    const uint exp = (u >> 23) & 0xffu;
    uint mant = u & 0x7fffffu;
    if (exp == 0u)
        return sign; // zero/subnormal F32 rounds to a signed half zero
    const int e = int(exp) - 127 + 15;
    if (e >= 31)
        return sign | 0x7c00u;
    uint h;
    if (e <= 0) {
        if (e < -10)
            return sign;
        mant |= 0x800000u;
        // Shift the implicit bit into place; the shift is always in [1,11].
        const uint v = mant >> uint(1 - e);
        h = v >> 13;
        const uint r = v & 0x1fffu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
            ++h;
        return sign | h;
    }
    h = (uint(e) << 10) | (mant >> 13);
    const uint r = mant & 0x1fffu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
        ++h;
    return sign | h;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint pairs0 = ne0 / 2u;
    const uint i0 = (tid % pairs0) * 2u;
    const uint rest = tid / pairs0;
    const uint i1 = rest % ne1;
    const uint i2 = rest / ne1;
    const uint off = i0 * nb0 + i1 * nb1 + i2 * nb2;
    // Clamp in float units (src_last is an element index); ByteAddressBuffer
    // loads take byte offsets, so scale by 4 only at the load (the copy3d
    // precedent). The original candidate clamped in bytes against a float
    // index and loaded at the unscaled offset, scrambling every element past
    // the first few (H15 root cause of the dk64 FA corruption).
    const uint coff = min(off, src_last);
    const float x0 = asfloat(Src.Load(coff * 4u));
    const float x1 = asfloat(Src.Load(min(off + nb0, src_last) * 4u));
    const uint packed = f32_to_h16_rne(x0) | (f32_to_h16_rne(x1) << 16);
    // The destination is contiguous F16, so the pair (i0, i0+1) is one
    // aligned dword at element index tid (pairs are in row-major order).
    Dst.Store(tid * 4u, packed);
}
