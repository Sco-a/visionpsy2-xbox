// C8: GGML_OP_SET_ROWS for KV writes (ggml_set_rows). One thread writes one
// pair of F16 values, so every UAV store is one aligned dword. Src is F32 with
// contiguous rows, Ids is I32/I64 (the low word is the cache slot), and Dst is
// the F16 KV cache in D3D12_Host. ne[2]/ne[3] == 1 (One S LFM2.5 console path).
//
// b0: c[0]=total threads (rows * nc/2), c[1]=nc/2, c[2]=src row (floats),
//     c[3]=id bytes (4 or 8), c[4]=dst row (dwords), c[5..7]=0.
// Dispatch(ceil(total/256), 1, 1). F32->F16 uses round-to-nearest-even to
// match ggml's from_float; the HLSL f32tof16 intrinsic does not.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint total;
    uint nc2;
    uint src_row;
    uint id_bytes;
    uint dst_row;
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer Src : register(t0);
ByteAddressBuffer Ids : register(t1);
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
    const uint row = tid / nc2;
    const uint pair = tid % nc2;
    const uint slot = Ids.Load(row * id_bytes); // low word of I32/I64
    const uint src_word = (row * src_row + pair * 2u) * 4u;
    const float x0 = asfloat(Src.Load(src_word));
    const float x1 = asfloat(Src.Load(src_word + 4u));
    const uint packed = f32_to_h16_rne(x0) | (f32_to_h16_rne(x1) << 16);
    Dst.Store((slot * dst_row + pair) * 4u, packed);
}
