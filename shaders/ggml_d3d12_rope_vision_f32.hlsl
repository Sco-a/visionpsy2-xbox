// ggml backend d3d12: ROPE mode VISION (24, GGML_ROPE_TYPE_VISION) on an F32
// activation [ne0, rows, tokens], the M-RoPE the Qwen3-VL vision tower applies
// to Q and K (llama.cpp/tools/mtmd/models/qwen3vl.cpp:104-109).
//
// Math mirrors the upstream GPU kernels:
//   llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/rope_vision.comp with
//   rope_vision() in rope_funcs.glsl:185-217, and rope_vision in
//   llama.cpp/ggml/src/ggml-cuda/rope.cu:293-355 (theta_scale =
//   pow(freq_base, -2/n_dims), rope.cu:522).
// op_params n_dims is d_head/2 and is also the pair count and the partner
// offset: thread j rotates the NEOX-style pair (x[j], x[j + n_dims]) for
// j in [0, n_dims); ggml-cpu asserts n_dims == ne0/2 for this mode
// (ggml/src/ggml-cpu/ops.cpp:6384-6387), so the tower (ne0=64, n_dims=32)
// rotates the whole row. The sector (j % (sections[0] + sections[1]),
// upstream i0/2 with i0 = 2j) picks the position block and the exponent:
// sector < sections[0] reads pos[tok] (the h coordinate), the rest reads
// pos[tok + ne2] (the w coordinate), theta = pos * theta_scale^p with p the
// index inside the sector. Only the first two of the four position blocks
// are read, exactly as upstream (positions are [h, w, h, w] over 4*ne2
// int32; the host gate requires ne_pos >= 2*ne2).
//
// Unlike ggml_d3d12_rope_f32.hlsl (NORMAL/NEOX), there is no CPU cos/sin
// table: the vision table depends on two position blocks and on the sector,
// so this kernel computes pow/cos/sin on the GPU like upstream. The host
// gate restricts this path to ext_factor == 0 and no freq_factors (the tower
// passes both off), so the YaRN ramp and the ff division of rope_yarn are
// not reproduced here; freq_scale and attn_factor still apply. Elements at
// and past 2*n_dims are copied unchanged, as in the NORMAL/NEOX kernel; for
// VISION the rotated part is 2*n_dims long (n_dims pairs), so that tail is
// empty whenever the gate's n_dims == ne0/2 holds. Each thread owns one pair
// and reads both inputs before writing, so Y may alias X (in-place).
// Products and the sum are `precise`: no fused multiply-add.
// Root signature (src/bridge/ggml_d3d12.cpp): b0 constants (12 dwords), u0
// output Y, u1 input X, u2 the int32 positions (the slot the NORMAL/NEOX
// kernel uses for its cos/sin table). X/Y row and token strides come from
// the constants, so the strided Q/K views of the tower (a channel window of
// the fused QKV tensor, qwen3vl.cpp:84-97) are read in place. Dispatch
// (ceil(max(n_dims, ne0 - 2*n_dims) / NUM_THREADS), rows, tokens).

#define NUM_THREADS 128 // kD3d12RopeThreads

cbuffer Params : register(b0) {
    uint ne0;         // elements per row
    uint n_dims;      // op_params n_dims: pair count and partner offset (d_head/2)
    uint sect0;       // sections[0]
    uint sect1;       // sections[1]
    uint x_row;       // floats between rows (heads) of X
    uint x_tok;       // floats between tokens of X
    uint y_row;       // floats between rows of Y
    uint y_tok;       // floats between tokens of Y
    uint ne2;         // tokens; second position block starts at pos[ne2]
    float theta_scale; // freq_base^(-2/n_dims), computed on the host
    float freq_scale;  // op_params freq_scale (1 for the tower)
    float attn_factor; // op_params attn_factor (1 for the tower)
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
    if (j < n_dims) {
        const uint sect_dims = sect0 + sect1;
        const uint sector = j % sect_dims;
        float theta_base = 0.0;
        if (sector < sect0) {
            theta_base = float(asint(P.Load(tok * 4u))) * pow(theta_scale, float(sector));
        } else {
            const uint p = sector - sect0;
            theta_base = float(asint(P.Load((tok + ne2) * 4u))) * pow(theta_scale, float(p));
        }
        const float theta = freq_scale * theta_base;
        const float c = cos(theta) * attn_factor;
        const float s = sin(theta) * attn_factor;
        const uint i0 = j;
        const uint i1 = j + n_dims;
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
    const uint i = 2u * n_dims + j;
    if (i < ne0)
        Y[yb + i] = asfloat(X.Load((xb + i) * 4u));
}
