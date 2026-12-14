// IM2COL for the Qwen-VL patch embed (vision tower).
// Input [IW,IH,IC] F32, output [KW*KH*IC, OW, OH] F32, one thread per output
// element. The patch embed uses s0=s1=16, p0=p1=0, d0=d1=1, is_2D=1; the gate
// checks those and the exact shapes. The kernel tensor (src0, F16 in the
// tower GGUF) only fixes the shape: im2col never reads its values
// (ggml_conv_2d feeds them to the following MUL_MAT instead), so, exactly
// like the F16 variant, only the image (t0) and the output (u0) are bound.
// Root constants b0 (8 dwords):
//   c[0]=IW, c[1]=IH, c[2]=IC, c[3]=KW*KH,
//   c[4]=KW, c[5]=OW, c[6]=OH, c[7]=OW*OH.
// Dispatch(ceil(KW*KH*IC/128), OW*OH, 1), 128 threads.
// t0 = the image (src1), u0 = the F32 output (node).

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
RWStructuredBuffer<float> Out : register(u0);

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
    const uint k = gid.x * NUM_THREADS + tid;
    const uint K = KWKH * IC;
    if (patch >= NPATCH || k >= K)
        return;
    Out[patch * K + k] = im2col_value(k, patch);
}
