// F32 bilinear UPSCALE v2, LDS-tiled and coalesced. Same math as
// ggml_d3d12_upscale_f32.hlsl (and ggml-cpu), same 11 root constants, but the
// thread mapping is transposed so global reads AND writes are coalesced.
//
// Why: v1 maps one thread per output element in ggml's [OW, OH, C] layout, so
// within a warp ow varies fastest while the input address varies with
// ow*s0 (s0 = C for a permuted pos_embd view). Consecutive lanes then hit
// addresses C floats apart: one 128 B line per lane per load, ~16x read
// amplification. This kernel keeps the output order for stores but loads the
// input tile with lanes varying along c (stride s2 == 1), transposes through
// LDS, and writes the output coalesced.
//
// Contract (the host selects this PSO only when all of them hold, else v1):
//   - input is F32, output F32 contiguous [OW, OH, C];
//   - s2 == 1 (channel-contiguous input, the pos_embd permuted view);
//   - off == 0 (align_corners=true; the CLIP path uses 0.5 and stays on v1);
//   - OW == 32 and C % 32 == 0 (tile = 32 ow x 32 c);
//   - IW <= 64 (input x slots in LDS).
// Dispatch(1, OH, C / 32, 1). gid = (unused, oh, cTile).
//
// LDS: xt[64][2][33] = 16.9 KiB (x, y0/y1, padded c) + ost[32][33] = 4.1 KiB.
// b0: c[0]=IW c[1]=IH c[2]=C c[3]=OW c[4]=OH c[5]=sf0 bits
//     c[6]=sf1 bits c[7]=pixel_offset bits c[8..10]=input strides in elements.
// t0 X, u0 Y.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

#define MAX_X 64u
#define CT 32u
#define XSTRIDE 33u
#define OSTRIDE 33u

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

groupshared float xt[MAX_X * 2u * XSTRIDE];
groupshared float ost[CT * OSTRIDE];

[numthreads(NUM_THREADS, 1, 1)] void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint oh = gid.y;
    const uint c0 = gid.z * CT;
    const float sf0 = asfloat(sf0_bits);
    const float sf1 = asfloat(sf1_bits);
    const float off = asfloat(off_bits);

    // Output row oh: y position and its two clamped source rows (as v1).
    const float y = ((float)oh + off) / sf1 - off;
    int yf = (int)floor(y);
    int y0 = max(0, min(yf, (int)IH - 1));
    int y1 = max(0, min(yf + 1, (int)IH - 1));
    const float dy = clamp(y - (float)y0, 0.0f, 1.0f);

    // Stage the input tile [x][y0/y1][c0..c0+32) in LDS. Lanes vary along c,
    // so each (x, y) row is one coalesced 128 B transaction. Only x < xHi is
    // ever addressed by the bilinear taps (xHi = max x1 + 1): loading the rest
    // of the IW row would be coalesced but useless traffic.
    const uint xHi = min(IW, (uint)floor((float)(OW - 1u) / sf0) + 2u);
    [loop] for (uint r = 0u; r < (MAX_X * 2u * CT) / NUM_THREADS; ++r) {
        const uint v = r * NUM_THREADS + tid;
        const uint cc = v & (CT - 1u);
        const uint xy = v / CT; // (x, yi)
        const uint x = xy >> 1;
        const uint yi = xy & 1u;
        float val = 0.0f;
        if (x < xHi)
            val = X[(c0 + cc) * s2 + x * s0 + (yi ? (uint)y1 : (uint)y0) * s1];
        xt[(x * 2u + yi) * XSTRIDE + cc] = val;
    }
    GroupMemoryBarrierWithGroupSync();

    // Compute 32 ow x 32 c, x fastest for the output: keep the exact v1
    // expression so the values stay bit-identical.
    [loop] for (uint r = 0u; r < (CT * 32u) / NUM_THREADS; ++r) {
        const uint v = r * NUM_THREADS + tid;
        const uint cc = v >> 5;
        const uint ow = v & 31u;
        const float x = ((float)ow + off) / sf0 - off;
        int xf = (int)floor(x);
        int x0 = max(0, min(xf, (int)IW - 1));
        int x1 = max(0, min(xf + 1, (int)IW - 1));
        const float dx = clamp(x - (float)x0, 0.0f, 1.0f);
        const float a = xt[((uint)x0 * 2u + 0u) * XSTRIDE + cc];
        const float b = xt[((uint)x1 * 2u + 0u) * XSTRIDE + cc];
        const float e = xt[((uint)x0 * 2u + 1u) * XSTRIDE + cc];
        const float d = xt[((uint)x1 * 2u + 1u) * XSTRIDE + cc];
        ost[cc * OSTRIDE + ow] = a * (1.0f - dx) * (1.0f - dy) + b * dx * (1.0f - dy) +
                                 e * (1.0f - dx) * dy + d * dx * dy;
    }
    GroupMemoryBarrierWithGroupSync();

    // Coalesced stores: 32 consecutive lanes cover ow 0..31 of one channel.
    [loop] for (uint r = 0u; r < (CT * 32u) / NUM_THREADS; ++r) {
        const uint v = r * NUM_THREADS + tid;
        const uint cc = v >> 5;
        const uint ow = v & 31u;
        Y[ow + oh * OW + (c0 + cc) * OW * OH] = ost[cc * OSTRIDE + ow];
    }
}
