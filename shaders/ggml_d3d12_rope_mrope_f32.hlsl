// ggml backend d3d12: ROPE multi-dimensional (mode MROPE 8 and IMROPE 40) on
// an F32 activation [ne0, rows, tokens], the LM rope of the Qwen3.5 family
// (llama.cpp/src/models/qwen35.cpp:313-324, ggml_rope_multi). One PSO serves
// both modes; the mode constant picks the sector->position-block rule below.
// This kernel is separate from ggml_d3d12_rope_vision_f32.hlsl (mode 24)
// because the semantics differ in three load-bearing ways:
//   - pair count and partner: here thread j rotates the NEOX pair
//     (x[j], x[j + n_dims/2]) for j in [0, n_dims/2), elements at and past
//     n_dims are copied (a partial rotation, e.g. n_dims=64 on a 256-wide
//     head). VISION rotates n_dims pairs with partner offset n_dims and
//     asserts n_dims == ne0/2.
//   - exponent: here theta = pos * theta_scale^j with j the GLOBAL pair
//     index (ggml.h:1927-1928: "idx used for theta: [0..n_dims/2], not reset
//     for each section"). ggml-cpu never resets its theta_* accumulators for
//     non-vision modes (ops.cpp ggml_mrope_cache_init, indep_sects=false).
//     VISION resets the exponent at each sector boundary.
//   - sectors: here all four sections tile the pairs (see below). VISION
//     uses only sections[0..1] over (j % (sect0 + sect1)).
//
// Sector rule, mirroring ggml_mrope_cache_init (ggml-cpu/ops.cpp:6219-6287)
// and the CUDA rope_multi kernel (ggml-cuda/rope.cu:251-276):
//   sect_dims = sections[0] + sections[1] + sections[2] + sections[3]
//   sector    = j % sect_dims        (sections count PAIRS, ggml.h:1909-1911:
//                                     a well-formed LM graph has sect_dims ==
//                                     n_dims/2; the modulo also reproduces
//                                     the CPU wrap when sect_dims < n_dims/2)
//   mode 8  (MROPE):  sector < sect0 -> block 0 (t, sequential position)
//                     sector < sect0+sect1 -> block 1
//                     sector < sect0+sect1+sect2 -> block 2
//                     else -> block 3 (e, extra/image index, usually 0)
//   mode 40 (IMROPE, interleaved): sector % 3 == 1 and sector < 3*sect1 ->
//                     block 1; sector % 3 == 2 and sector < 3*sect2 ->
//                     block 2; sector % 3 == 0 and sector < 3*sect0 ->
//                     block 0; else block 3.
// Positions are the staged [block][token] int32 tensor (4 * ne2 values,
// ggml.c:4298): block b of token t sits at P[t + b * ne2]. For text tokens
// all four blocks carry the sequential position; for image tokens block 0
// is sequential and blocks 1/2/3 carry the 2D coordinates / image index
// (tools/mtmd/mtmd-helper-common.h set_position_mrope_2d).
//
// No CPU cos/sin table (the table would need four blocks per token): like
// the VISION kernel this computes pow/cos/sin on the GPU. The host gate
// (d3d12_rope_supported) restricts this path to ext_factor == 0 (no YaRN
// ramp) and no freq_factors, so rope_yarn reduces to
//   theta_eff = freq_scale * theta,  cos/sin scaled by attn_factor,
// with theta_scale = freq_base^(-2/n_dims) computed on the host from
// op_params[5] (freq_base). freq_scale/attn_factor come from op_params
// [6]/[8]. Each thread owns one pair and reads both inputs before writing,
// so Y may alias X (in-place). Products and the sum are `precise`: no fused
// multiply-add, matching ggml-cpu compiled without FMA contraction.
// Root signature (src/bridge/ggml_d3d12.cpp): b0 constants (16 dwords, the
// root signature's limit), u0 output Y, u1 input X, u2 the int32 positions
// (the slot the NORMAL/NEOX kernel uses for its cos/sin table). X/Y row and
// token strides come from the constants, so strided Q/K views (the joint
// QG view of qwen35.cpp:289-291, read in place when the source already
// lives in D3D12_Host, gathered dense by the prep otherwise) work.
// Dispatch (ceil(max(n_dims/2, ne0 - n_dims) / NUM_THREADS), rows, tokens).

#define NUM_THREADS 128 // kD3d12RopeThreads

cbuffer Params : register(b0) {
    uint ne0;         // elements per row (head dim)
    uint n_dims;      // op_params n_dims: rotated elements; n_dims/2 pairs
    uint mode;        // 8 MROPE (chunked sections) or 40 IMROPE (interleaved)
    uint sect0;       // sections[0] (pairs)
    uint sect1;       // sections[1] (pairs)
    uint sect2;       // sections[2] (pairs)
    uint sect3;       // sections[3] (pairs)
    uint x_row;       // floats between rows (heads) of X
    uint x_tok;       // floats between tokens of X
    uint y_row;       // floats between rows of Y
    uint y_tok;       // floats between tokens of Y
    uint ne2;         // tokens; position block b starts at pos[b * ne2]
    float theta_scale; // freq_base^(-2/n_dims), computed on the host
    float freq_scale;  // op_params freq_scale
    float attn_factor; // op_params attn_factor
    uint pad0;
};

RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer X : register(u1);
RWByteAddressBuffer P : register(u2); // int32 positions, [block][token]

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint j = gid.x * NUM_THREADS + tid;
    const uint row = gid.y;
    const uint tok = gid.z;
    const uint xb = tok * x_tok + row * x_row;
    const uint yb = tok * y_tok + row * y_row;
    const uint pairs = n_dims >> 1;
    if (j < pairs) {
        const uint sect_dims = sect0 + sect1 + sect2 + sect3;
        const uint sector = j % sect_dims;
        uint block;
        if (mode == 40u) { // IMROPE: interleaved t/h/w/e
            if (sector % 3u == 1u && sector < 3u * sect1) {
                block = 1u;
            } else if (sector % 3u == 2u && sector < 3u * sect2) {
                block = 2u;
            } else if (sector % 3u == 0u && sector < 3u * sect0) {
                block = 0u;
            } else {
                block = 3u;
            }
        } else { // MROPE: chunked sections t | block1 | block2 | block3
            if (sector < sect0) {
                block = 0u;
            } else if (sector < sect0 + sect1) {
                block = 1u;
            } else if (sector < sect0 + sect1 + sect2) {
                block = 2u;
            } else {
                block = 3u;
            }
        }
        // Global pair index as the exponent (no per-section reset).
        const float theta_base =
            float(asint(P.Load((tok + block * ne2) * 4u))) * pow(theta_scale, float(j));
        const float theta = freq_scale * theta_base;
        const float c = cos(theta) * attn_factor;
        const float s = sin(theta) * attn_factor;
        const uint i0 = j;
        const uint i1 = j + pairs;
        const float x0 = asfloat(X.Load((xb + i0) * 4u));
        const float x1 = asfloat(X.Load((xb + i1) * 4u));
        precise float a = x0 * c;
        precise float b = x1 * s;
        precise float d = x0 * s;
        precise float e = x1 * c;
        precise float r0 = a - b;
        precise float r1 = d + e;
        Y[yb + i0] = r0;
        Y[yb + i1] = r1;
    }
    const uint i = n_dims + j;
    if (i < ne0)
        Y[yb + i] = asfloat(X.Load((xb + i) * 4u));
}
