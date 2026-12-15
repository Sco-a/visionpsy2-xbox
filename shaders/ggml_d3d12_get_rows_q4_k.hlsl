// ggml backend d3d12: GET_ROWS from a Q4_K weight (a tied token_embd that
// also serves as the lm_head lives once, in D3D12_Weights — H30/H32). One
// group per (256-element chunk, id); thread tid = 32v + l writes elements
// 128v + l + {0, 32, 64, 96}, exactly as dequantize_row_q4_K's inner loop:
//   group 2v:   low nibbles at +0  (scale index 4v), high at +32 (4v + 1)
//   group 2v+1: low nibbles at +64 (scale index 4v + 2), high at +96 (4v + 3)
// (each 64-element group g takes scale pair is=2g, 2g+1 in the CPU loop)
//   y = (d * sc) * q - (dmin * m)  (float ops in ggml's order).
// block_q4_K is 144 B: d f16 @0, dmin f16 @2, scales[12] @4, qs[128] @16.
// This kernel is compiled without FastMath (see compile-gpugemv-fxc.ps1) so
// the subtraction is not contracted/reassociated away from ggml's order.
// The ids (int32) sit at the activation slot u1; x_stride is unused.

#include "ggml_d3d12_common.hlsli"

uint ld8(uint a) {
    return (W.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xffu;
}

// ggml-quants.c get_scale_min_k4, with scales[] at bb + 4.
void get_scale_min_k4(uint j, uint bb, out uint sc, out uint m) {
    if (j < 4u) {
        sc = ld8(bb + 4u + j) & 63u;
        m = ld8(bb + 8u + j) & 63u;
    } else {
        sc = (ld8(bb + 8u + j) & 15u) | ((ld8(bb + j) >> 6u) << 4u);
        m = (ld8(bb + 8u + j) >> 4u) | ((ld8(bb + 4u + j) >> 6u) << 4u);
    }
}

[numthreads(64, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint v = tid >> 5;
    const uint l = tid & 31u;
    const uint row = X.Load(gid.y * 4u);
    // nchunk is the row's block count here; bstride is the 144 B Q4_K block.
    const uint bstride = w_row_bytes / nchunk;
    const uint bb = row * w_row_bytes + gid.x * bstride;
    const float d = f16tof32(ld16(bb + 0u));
    const float dmin = f16tof32(ld16(bb + 2u));
    const uint q0 = ld8(bb + 16u + 64u * v + l);
    const uint q1 = ld8(bb + 16u + 64u * v + 32u + l);
    const uint o = gid.y * y_stride + gid.x * 256u + 128u * v + l;
    uint sc, m;
    get_scale_min_k4(4u * v, bb, sc, m);
    {
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        Y[o] = d1 * (float)(q0 & 15u) - m1;
    }
    get_scale_min_k4(4u * v + 1u, bb, sc, m);
    {
        const float d2 = d * (float)sc;
        const float m2 = dmin * (float)m;
        Y[o + 32u] = d2 * (float)(q0 >> 4) - m2;
    }
    get_scale_min_k4(4u * v + 2u, bb, sc, m);
    {
        const float d3 = d * (float)sc;
        const float m3 = dmin * (float)m;
        Y[o + 64u] = d3 * (float)(q1 & 15u) - m3;
    }
    get_scale_min_k4(4u * v + 3u, bb, sc, m);
    {
        const float d4 = d * (float)sc;
        const float m4 = dmin * (float)m;
        Y[o + 96u] = d4 * (float)(q1 >> 4) - m4;
    }
}
