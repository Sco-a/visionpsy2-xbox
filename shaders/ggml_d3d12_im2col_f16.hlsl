// IM2COL for the CLIP/SigLIP patch embed (SmolVLM).
// Input [IW,IH,IC] F32, output [KW*KH*IC, OW, OH] F16, one thread per output
// element. The patch embed uses s0=s1=16, p0=p1=0, d0=d1=1, is_2D=1; the gate
// checks those and the exact shapes.
// Root constants b0 (8 dwords):
//   c[0]=IW, c[1]=IH, c[2]=IC, c[3]=KW*KH,
//   c[4]=KW, c[5]=OW, c[6]=OH, c[7]=OW*OH.
// Dispatch(ceil(KW*KH*IC/128), OW*OH, 1), 128 threads.
// t0 = the image (src1), u0 = the F16 output (node).

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

cbuffer Params : register(b0) {
    uint IW;
    uint IH;
    uint IC;
    uint KWKH;
    uint KW;
    uint OW;
    uint OH;
    uint NPATCH;
};

StructuredBuffer<float> Img : register(t0);
RWByteAddressBuffer Out : register(u0);

// Match ggml's F32->F16 round-to-nearest-even. The HLSL f32tof16 intrinsic
// does not (the SET_ROWS kernel carries the same helper); the patch-value
// difference is visible in the SmolVLM OCR.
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

float im2col_value(uint kk, uint patch) {
    const uint ic = kk / KWKH;
    const uint r = kk % KWKH;
    const uint kh = r / KW;
    const uint kw = r % KW;
    const uint iow = patch % OW;
    const uint ioh = patch / OW;
    const uint iiw = iow * KW + kw;
    const uint iih = ioh * KW + kh;
    if (ic < IC && iih < IH && iiw < IW)
        return Img[ic * IW * IH + iih * IW + iiw];
    return 0.0f;
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint patch = gid.y;
    const uint k2 = gid.x * NUM_THREADS + tid;
    const uint K = KWKH * IC;
    if (patch >= NPATCH || (K & 1u) != 0u || k2 >= K / 2u)
        return;
    const uint k = k2 * 2u;
    // Two F16 per thread in one aligned 32-bit store: a per-element Store2 at
    // an odd element address (2 mod 4) is not reliable on GCN2/fxc.
    const uint h0 = f32_to_h16_rne(im2col_value(k, patch));
    const uint h1 = f32_to_h16_rne(im2col_value(k + 1u, patch));
    Out.Store((patch * K + k) * 2u, h0 | (h1 << 16));
}
