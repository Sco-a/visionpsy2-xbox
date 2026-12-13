// F32 bilinear UPSCALE (ggml_interpolate, GGML_OP_UPSCALE). Mirrors
// ggml_compute_forward_upscale_f32 (ggml-cpu/ops.cpp) with pixel_offset 0.5
// (align_corners=false) or 0.0 (align_corners=true); the host passes the
// effective sf0/sf1. One thread per output element of [OW, OH, C].
// b0: c[0]=IW c[1]=IH c[2]=C c[3]=OW c[4]=OH c[5]=sf0 bits
//     c[6]=sf1 bits c[7]=pixel_offset bits c[8..10]=input strides in elements.
// The input can be a permuted view (pos_embd is [C, IH, IW] permuted to
// [IW, IH, C]), so the strides are explicit: contiguous is (1, IW, IW*IH).
// Dispatch(ceil(OW*OH*C/256), 1, 1). t0 X, u0 Y.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint IW;
    uint IH;
    uint C;
    uint OW;
    uint OH;
    uint sf0_bits;
    uint sf1_bits;
    uint off_bits;
    uint s0;
    uint s1;
    uint s2;
};

StructuredBuffer<float> X : register(t0);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint i : SV_DispatchThreadID) {
    const uint total = C * OW * OH;
    if (i >= total)
        return;
    // The output is [OW, OH, C], ggml's ne0-fastest layout: ow + oh*OW +
    // c*OW*OH. Decomposing channel-fastest (c + ow*C + oh*C*OW) instead
    // transposed the pos_embd and broke both LFM-VL image tests.
    const uint ow = i % OW;
    const uint oh = (i / OW) % OH;
    const uint c = i / (OW * OH);
    const float sf0 = asfloat(sf0_bits);
    const float sf1 = asfloat(sf1_bits);
    const float off = asfloat(off_bits);

    const float x = ((float)ow + off) / sf0 - off;
    const float y = ((float)oh + off) / sf1 - off;
    int x0 = (int)floor(x);
    int y0 = (int)floor(y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = max(0, min(x0, (int)IW - 1));
    x1 = max(0, min(x1, (int)IW - 1));
    y0 = max(0, min(y0, (int)IH - 1));
    y1 = max(0, min(y1, (int)IH - 1));
    const float dx = clamp(x - (float)x0, 0.0f, 1.0f);
    const float dy = clamp(y - (float)y0, 0.0f, 1.0f);

    const uint base = c * s2;
    const uint o00 = base + (uint)x0 * s0 + (uint)y0 * s1;
    const uint o10 = base + (uint)x1 * s0 + (uint)y0 * s1;
    const uint o01 = base + (uint)x0 * s0 + (uint)y1 * s1;
    const uint o11 = base + (uint)x1 * s0 + (uint)y1 * s1;
    const float a = X[o00];
    const float b = X[o10];
    const float cc = X[o01];
    const float d = X[o11];
    Y[i] = a * (1.0f - dx) * (1.0f - dy) + b * dx * (1.0f - dy) +
           cc * (1.0f - dx) * dy + d * dx * dy;
}
