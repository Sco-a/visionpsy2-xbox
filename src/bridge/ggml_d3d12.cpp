// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

// Built only with the llama.cpp backend (it links ggml); builds without
// llama.cpp compile this file to nothing.
#ifdef XLLAMA_USE_LLAMA

    #include "xllama/ggml_d3d12.h"
    #include "xllama/d3d12_quant_cache.h"
    #include "xllama/local_knob.h"

    #include "ggml-cpu.h"
    #include "llama-arch.h"

    #include <algorithm>
    #include <cmath>
    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <ctime>
    #include <functional>
    #include <limits>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <unordered_map>
    #include <unordered_set>
    #include <vector>

namespace xllama {

// --- Pure rules (host-tested) ---

bool d3d12_weight_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K ||
           t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ3_XXS ||
           t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16;
}

D3d12Dispatch d3d12_mm_dispatch(std::int64_t n, std::int64_t ncols, bool cols2) {
    D3d12Dispatch d;
    if (n <= 0 || ncols < 0)
        return d;
    if (ncols == 0) { // no output rows in this ubatch: a no-op, still ours
        d.ok = true;
        return d;
    }
    const std::int64_t gx = (n + kD3d12MmvRows - 1) / kD3d12MmvRows;
    const std::int64_t gy = cols2 && ncols >= 2 ? (ncols + 1) / 2 : ncols;
    d.ok = gx <= kD3d12MaxGroups && gy <= kD3d12MaxGroups;
    if (d.ok) {
        d.groups_x = static_cast<std::uint32_t>(gx);
        d.groups_y = static_cast<std::uint32_t>(gy);
    }
    return d;
}

static bool g_mmv_wide_force = false; // d3d12-mmv-wide.txt: 128-thread MMV always

int d3d12_mm_threads(std::int64_t k) {
    if (g_mmv_wide_force)
        return kD3d12MmvThreadsLong;
    return k / kD3d12Chunk >= kD3d12LongKChunks ? kD3d12MmvThreadsLong : kD3d12MmvThreadsShort;
}

bool d3d12_mm_supported(const D3d12MatmulDesc& d, unsigned optional_ready) {
    return d3d12_weight_type_supported(d.src0_type) &&
           d3d12_optional_mmv_ready(d.src0_type, optional_ready) && d.src0_in_weight_buffer &&
           d.src0_contiguous && d.src1_contiguous && d.src1_type == GGML_TYPE_F32 &&
           d.dst_type == GGML_TYPE_F32 && d.ne00 > 0 && d.ne00 % kD3d12Chunk == 0 &&
           d.ne00 == d.ne10 && d.ne02 == 1 && d.ne03 == 1 && d.ne12 == 1 && d.ne13 == 1 &&
           d3d12_mm_dispatch(d.ne01, d.ne11).ok;
}

bool d3d12_get_rows_type_supported(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0;
}

bool d3d12_get_rows_supported(const D3d12GetRowsDesc& d) {
    const std::int64_t chunk = d.src0_type == GGML_TYPE_Q8_0 ? 32 : kD3d12Chunk;
    return d3d12_get_rows_type_supported(d.src0_type) && d.src0_in_weight_buffer &&
           d.src0_contiguous && d.src1_contiguous && d.src1_type == GGML_TYPE_I32 &&
           d.dst_type == GGML_TYPE_F32 && d.ne00 > 0 && d.ne00 % chunk == 0 && d.ne02 == 1 &&
           d.ne03 == 1 && d.ne10 >= 0 && d.ne10 <= kD3d12MaxGroups && d.ne11 == 1 && d.ne12 == 1 &&
           d.ne00 / chunk <= kD3d12MaxGroups;
}

bool d3d12_add_supported(const D3d12AddDesc& d) {
    const std::int64_t groups_x = (d.ne00 + kD3d12AddThreads - 1) / kD3d12AddThreads;
    return d.src0_type == GGML_TYPE_F32 && d.src1_type == GGML_TYPE_F32 &&
           d.dst_type == GGML_TYPE_F32 && d.src1_in_weight_buffer && d.src0_rows_contiguous &&
           d.src1_contiguous && d.ne00 > 0 && d.ne10 == d.ne00 && d.ne11 == 1 && d.ne12 == 1 &&
           d.ne13 == 1 && d.ne01 >= 0 && d.ne02 == 1 && d.ne03 == 1 &&
           groups_x <= kD3d12MaxGroups && d.ne01 <= kD3d12MaxGroups;
}

bool d3d12_rope_supported(const D3d12RopeDesc& d) {
    // Same span as the dispatch in submit_ops.
    const bool vision = d.mode == kD3d12RopeModeVision;
    const bool mrope = d.mode == kD3d12RopeModeMrope || d.mode == kD3d12RopeModeImrope;
    const std::int64_t span =
        vision ? d3d12_rope_vision_span(d.n_dims, d.ne0) : d3d12_rope_span(d.n_dims, d.ne0);
    const std::int64_t groups = (span + kD3d12RopeThreads - 1) / kD3d12RopeThreads;
    // VISION/MROPE/IMROPE read whole rows only (nb[0] == sizeof(float)),
    // upstream's contiguous_rows requirement, so the tower's and the LM's
    // strided Q/K views pass; NORMAL/NEOX keep the full-contiguity
    // requirement they had.
    const bool strided_ok = vision || mrope;
    const bool src_rows_ok =
        strided_ok ? (d.src0_contiguous || d.src0_rows_contiguous) : d.src0_contiguous;
    const bool dst_rows_ok =
        strided_ok ? (d.dst_contiguous || d.dst_rows_contiguous) : d.dst_contiguous;
    // VISION positions are [h, w, ...] blocks: at least two blocks are read.
    // MROPE/IMROPE positions are the four [t, block1, block2, e] blocks
    // (ggml.c asserts exactly 4 * ne2; >= is the permissive form, as for
    // VISION, and the kernel reads only those four blocks).
    const bool pos_ok = mrope    ? d.ne_pos >= 4 * d.ne2
                        : vision ? d.ne_pos >= 2 * d.ne2
                                 : d.ne_pos == d.ne2;
    // VISION shape (ggml-cpu asserts n_dims == ne0/2): the two live sections
    // tile the pairs, and the GPU kernel has no YaRN ramp.
    const bool vision_ok =
        !vision || (d.n_dims * 2 == d.ne0 && d.sections[0] > 0 &&
                    d.sections[0] + d.sections[1] == d.n_dims && d.ext_factor == 0.0f);
    // MROPE/IMROPE shape (ggml_mrope_cache_init, ops.cpp): sections count
    // pairs and need not tile n_dims/2 -- the kernel reproduces the CPU's
    // sector = pair % sect_dims including the wrap -- but ggml-cpu asserts
    // sect_dims <= ne0 and sections[0..2] not all zero, and the GPU kernel
    // has no YaRN ramp (ext_factor == 0; freq_factors are refused below for
    // every mode). A partial rotation (n_dims < ne0, copied tail) is the
    // LM case and stays accepted.
    const std::int64_t sect_dims =
        static_cast<std::int64_t>(d.sections[0]) + d.sections[1] + d.sections[2] + d.sections[3];
    const bool mrope_ok =
        !mrope ||
        (d.sections[0] >= 0 && d.sections[1] >= 0 && d.sections[2] >= 0 && d.sections[3] >= 0 &&
         sect_dims > 0 && sect_dims <= d.ne0 &&
         (d.sections[0] > 0 || d.sections[1] > 0 || d.sections[2] > 0) && d.ext_factor == 0.0f);
    return d.src0_type == GGML_TYPE_F32 && d.dst_type == GGML_TYPE_F32 && d.same_shape &&
           src_rows_ok && dst_rows_ok && !d.src0_in_weight_buffer && !d.src0_in_non_host_buffer &&
           !d.pos_in_non_host_buffer && d.pos_type == GGML_TYPE_I32 && !d.has_freq_factors &&
           (d.mode == kD3d12RopeModeNormal || d.mode == kD3d12RopeModeNeox || vision || mrope) &&
           d.n_offs == 0 && vision_ok && mrope_ok && pos_ok && d.n_dims > 0 && d.n_dims % 2 == 0 &&
           d.n_dims <= d.ne0 && d.ne0 > 0 && d.ne1 > 0 && d.ne2 > 0 && d.ne3 == 1 &&
           d.ne1 <= kD3d12MaxGroups && d.ne2 <= kD3d12MaxGroups && groups <= kD3d12MaxGroups;
}

void d3d12_rope_cache(const D3d12RopeParams& p, std::int32_t pos, float* table) {
    // Same float operations, in the same order, as ggml-cpu ops.cpp
    // (ggml_rope_cache_init with freq_factors == null): YaRN's ramp and
    // magnitude correction are included when ext_factor != 0.
    const float theta_scale = powf(p.freq_base, -2.0f / static_cast<float>(p.n_dims));
    float corr_dims[2] = {0.0f, 0.0f};
    if (p.ext_factor != 0.0f)
        ggml_rope_yarn_corr_dims(p.n_dims, p.n_ctx_orig, p.freq_base, p.beta_fast, p.beta_slow,
                                 corr_dims);
    float theta = static_cast<float>(static_cast<std::int64_t>(pos));
    for (int i0 = 0; i0 < p.n_dims; i0 += 2) {
        const float theta_interp = p.freq_scale * theta;
        float theta_eff = theta_interp;
        float mscale = p.attn_factor;
        if (p.ext_factor != 0.0f) {
            const float y = (static_cast<float>(i0 / 2) - corr_dims[0]) /
                            std::max(0.001f, corr_dims[1] - corr_dims[0]);
            const float ramp = 1.0f - std::min(1.0f, std::max(0.0f, y));
            const float ramp_mix = ramp * p.ext_factor;
            theta_eff = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
            mscale *= 1.0f + 0.1f * logf(1.0f / p.freq_scale);
        }
        table[i0 + 0] = cosf(theta_eff) * mscale;
        table[i0 + 1] = sinf(theta_eff) * mscale;
        theta *= theta_scale;
    }
}

void d3d12_rope_emulate(const D3d12RopeParams& p, int mode, std::int64_t ne0, std::int64_t rows,
                        std::int64_t tokens, const std::int32_t* pos, const float* x, float* y) {
    std::vector<float> table(static_cast<std::size_t>(p.n_dims));
    const int half = p.n_dims / 2;
    for (std::int64_t t = 0; t < tokens; ++t) {
        d3d12_rope_cache(p, pos[t], table.data());
        for (std::int64_t r = 0; r < rows; ++r) {
            const float* xs = x + (t * rows + r) * ne0;
            float* ys = y + (t * rows + r) * ne0;
            for (int pr = 0; pr < half; ++pr) {
                const float c = table[2 * pr], s = table[2 * pr + 1];
                const int i0 = mode == kD3d12RopeModeNormal ? 2 * pr : pr;
                const int i1 = mode == kD3d12RopeModeNormal ? 2 * pr + 1 : pr + half;
                const float x0 = xs[i0], x1 = xs[i1];
                ys[i0] = x0 * c - x1 * s;
                ys[i1] = x0 * s + x1 * c;
            }
            for (std::int64_t i = p.n_dims; i < ne0; ++i)
                ys[i] = xs[i];
        }
    }
}

bool d3d12_place_tied_embedding(ggml_type embd_type, bool has_output_weight, bool allow_q8_0) {
    return !has_output_weight &&
           (embd_type == GGML_TYPE_Q6_K || (allow_q8_0 && embd_type == GGML_TYPE_Q8_0));
}

// --- Host emulation of shaders/ggml_d3d12_mmv_*.hlsl ---

namespace {

// Little-endian loads with the shaders' 2-byte-aligned dword trick.
std::uint32_t ld32(const std::uint8_t* w, std::uint32_t a) {
    auto dw = [&](std::uint32_t at) {
        std::uint32_t v;
        std::memcpy(&v, w + at, 4);
        return v;
    };
    const std::uint32_t b = a & ~3u;
    const std::uint32_t lo = dw(b);
    if ((a & 3u) == 0u)
        return lo;
    return (lo >> 16) | (dw(b + 4u) << 16);
}

std::uint32_t ld16(const std::uint8_t* w, std::uint32_t a) {
    std::uint32_t v;
    std::memcpy(&v, w + (a & ~3u), 4);
    return (a & 2u) != 0u ? (v >> 16) : (v & 0xffffu);
}

float h2f(std::uint32_t h) {
    return ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
}

std::int32_t nib(std::uint32_t word, std::uint32_t i, std::uint32_t shift) {
    return static_cast<std::int32_t>((word >> (8u * i + shift)) & 0xFu);
}

std::int32_t sbyte(std::uint32_t word, std::uint32_t i) {
    return static_cast<std::int8_t>((word >> (8u * i)) & 0xffu);
}

void q4k_scale_min(std::uint32_t j, const std::uint8_t* sc, std::int32_t* d, std::int32_t* m) {
    std::uint32_t dd, mm;
    if (j < 4u) {
        dd = sc[j] & 63u;
        mm = sc[j + 4u] & 63u;
    } else {
        dd = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        mm = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
    *d = static_cast<std::int32_t>(dd);
    *m = static_cast<std::int32_t>(mm);
}

// kvalues_iq4nl (ggml-common.h): IQ4_XS nibble → signed reconstruction.
constexpr std::int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

std::uint32_t ksigns_iq2xs(std::uint32_t idx) {
    idx &= 127u;
    std::uint32_t p = idx;
    p ^= p >> 4;
    p ^= p >> 2;
    p ^= p >> 1;
    return idx | ((p & 1u) << 7);
}

// iq3xxs_grid (ggml-common.h): 256 packed 4-byte grids for IQ3_XXS.
const std::uint32_t kIq3xxsGrid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

// One thread's contribution for one row and one 256-element chunk. `xq` is
// one activation column in the vec_dot type's ggml blocks (block_q8_0 for
// Q4_0, block_q8_K for Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_XXS). Integer sums
// are exact; the float terms follow ggml's vec_dot (#312).
float thread_chunk(ggml_type t, const std::uint8_t* w, std::uint32_t row_off, std::uint32_t blk,
                   std::uint32_t itid, const std::uint8_t* xq) {
    if (t == GGML_TYPE_Q4_0) {
        const std::uint32_t b = itid >> 1, h = itid & 1u;
        const std::uint8_t* xb = xq + (blk * 8u + b) * 34u; // block_q8_0
        const float dx = h2f(ld16(xb, 0));
        const auto* qx = reinterpret_cast<const std::int8_t*>(xb + 2);
        const std::uint32_t bb = row_off + (blk * 8u + b) * 18u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t q0 = ld32(w, bb + 2u + 8u * h), q1 = ld32(w, bb + 6u + 8u * h);
        std::int32_t sumi = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            const std::uint32_t lo = 8u * h + i, hi = 16u + 8u * h + i;
            sumi += (nib(q0, i, 0) - 8) * qx[lo] + (nib(q1, i, 0) - 8) * qx[lo + 4] +
                    (nib(q0, i, 4) - 8) * qx[hi] + (nib(q1, i, 4) - 8) * qx[hi + 4];
        }
        return (d * dx) * static_cast<float>(sumi);
    }
    float dy;
    std::memcpy(&dy, xq + blk * 292u, 4); // block_q8_K: float d; int8 qs[256]; ...
    const auto* qx = reinterpret_cast<const std::int8_t*>(xq + blk * 292u + 4u);
    if (t == GGML_TYPE_Q4_K) {
        const std::uint32_t il = itid >> 2, ir = itid & 3u;
        const std::uint32_t e_lo = il * 64u + ir * 8u, e_hi = e_lo + 32u;
        const std::uint32_t bb = row_off + blk * 144u;
        const float d = h2f(ld16(w, bb)), dmin = h2f(ld16(w, bb + 2u));
        std::int32_t sc1, m1, sc2, m2;
        q4k_scale_min(2u * il, w + bb + 4u, &sc1, &m1);
        q4k_scale_min(2u * il + 1u, w + bb + 4u, &sc2, &m2);
        const std::uint32_t qa = ld32(w, bb + 16u + il * 32u + ir * 8u);
        const std::uint32_t qb = ld32(w, bb + 20u + il * 32u + ir * 8u);
        std::int32_t lo = 0, hi = 0, sl = 0, sh = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            lo += nib(qa, i, 0) * qx[e_lo + i] + nib(qb, i, 0) * qx[e_lo + 4 + i];
            hi += nib(qa, i, 4) * qx[e_hi + i] + nib(qb, i, 4) * qx[e_hi + 4 + i];
            sl += qx[e_lo + i] + qx[e_lo + 4 + i];
            sh += qx[e_hi + i] + qx[e_hi + 4 + i];
        }
        return (d * dy) * static_cast<float>(sc1 * lo + sc2 * hi) -
               (dmin * dy) * static_cast<float>(m1 * sl + m2 * sh);
    }
    if (t == GGML_TYPE_Q5_K) {
        const std::uint32_t il = itid >> 2, ir = itid & 3u;
        const std::uint32_t e_lo = il * 64u + ir * 8u, e_hi = e_lo + 32u;
        const std::uint32_t bb = row_off + blk * 176u;
        const float d = h2f(ld16(w, bb)), dmin = h2f(ld16(w, bb + 2u));
        std::int32_t sc1, m1, sc2, m2;
        q4k_scale_min(2u * il, w + bb + 4u, &sc1, &m1);
        q4k_scale_min(2u * il + 1u, w + bb + 4u, &sc2, &m2);
        const std::uint32_t qa = ld32(w, bb + 48u + il * 32u + ir * 8u);
        const std::uint32_t qb = ld32(w, bb + 52u + il * 32u + ir * 8u);
        const std::uint32_t qha = ld32(w, bb + 16u + ir * 8u);
        const std::uint32_t qhb = ld32(w, bb + 20u + ir * 8u);
        const std::uint32_t bit_lo = 2u * il, bit_hi = bit_lo + 1u;
        auto q5 = [](std::uint32_t q, std::uint32_t hm, std::uint32_t i, std::uint32_t nshift,
                     std::uint32_t bit) {
            return static_cast<std::int32_t>(((q >> (8u * i + nshift)) & 0xFu) |
                                             (((hm >> (8u * i + bit)) & 1u) << 4));
        };
        std::int32_t lo = 0, hi = 0, sl = 0, sh = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
            lo += q5(qa, qha, i, 0, bit_lo) * qx[e_lo + i] +
                  q5(qb, qhb, i, 0, bit_lo) * qx[e_lo + 4 + i];
            hi += q5(qa, qha, i, 4, bit_hi) * qx[e_hi + i] +
                  q5(qb, qhb, i, 4, bit_hi) * qx[e_hi + 4 + i];
            sl += qx[e_lo + i] + qx[e_lo + 4 + i];
            sh += qx[e_hi + i] + qx[e_hi + 4 + i];
        }
        return (d * dy) * static_cast<float>(sc1 * lo + sc2 * hi) -
               (dmin * dy) * static_cast<float>(m1 * sl + m2 * sh);
    }
    if (t == GGML_TYPE_IQ4_XS) {
        const std::uint32_t g = itid >> 1, half = itid & 1u;
        const std::uint32_t bb = row_off + blk * 136u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t scales_h = ld16(w, bb + 2u);
        const std::uint32_t scales_l = ld32(w, bb + 4u);
        const std::uint32_t sl_byte = (scales_l >> (8u * (g >> 1))) & 0xffu;
        const std::int32_t ls = static_cast<std::int32_t>((sl_byte >> (4u * (g & 1u))) & 0xfu) |
                                static_cast<std::int32_t>(((scales_h >> (2u * g)) & 3u) << 4);
        const std::uint32_t e = g * 32u + half * 16u, shift = 4u * half;
        std::int32_t sumi = 0;
        for (std::uint32_t j = 0; j < 16; ++j) {
            const std::uint32_t qs = ld32(w, bb + 8u + g * 16u + (j & ~3u));
            const std::uint32_t nibv = (qs >> ((j & 3u) * 8u + shift)) & 0xfu;
            sumi += kIq4nl[nibv] * qx[e + j];
        }
        return (d * dy) * static_cast<float>((ls - 32) * sumi);
    }
    if (t == GGML_TYPE_IQ3_XXS) {
        const std::uint32_t ib32 = itid >> 1, half = itid & 1u, l0 = half * 2u;
        const std::uint32_t bb = row_off + blk * 98u;
        const float d = h2f(ld16(w, bb));
        const std::uint32_t gas = ld32(w, bb + 66u + ib32 * 4u);
        const std::uint32_t q3w = ld32(w, bb + 2u + ib32 * 8u + half * 4u);
        const std::int32_t ls = static_cast<std::int32_t>(2u * (gas >> 28) + 1u);
        std::int32_t sumi = 0;
        for (std::uint32_t l = 0; l < 2; ++l) {
            const std::uint32_t grid1 = kIq3xxsGrid[(q3w >> (16u * l)) & 0xffu];
            const std::uint32_t grid2 = kIq3xxsGrid[(q3w >> (16u * l + 8u)) & 0xffu];
            const std::uint32_t signs = ksigns_iq2xs((gas >> (7u * (l0 + l))) & 127u);
            const std::uint32_t e = ib32 * 32u + (l0 + l) * 8u;
            for (std::uint32_t j = 0; j < 4; ++j) {
                std::int32_t g1 = static_cast<std::int32_t>((grid1 >> (8u * j)) & 0xffu);
                std::int32_t g2 = static_cast<std::int32_t>((grid2 >> (8u * j)) & 0xffu);
                if (signs & (1u << j))
                    g1 = -g1;
                if (signs & (1u << (j + 4)))
                    g2 = -g2;
                sumi += g1 * qx[e + j] + g2 * qx[e + 4 + j];
            }
        }
        return (d * dy * 0.25f) * static_cast<float>(ls * sumi);
    }
    // Q6_K
    const std::uint32_t v = itid >> 3, l0 = 4u * (itid & 7u), is = l0 >> 4;
    const std::uint32_t e = 128u * v + l0;
    const std::uint32_t bb = row_off + blk * 210u;
    const std::uint32_t qla = ld32(w, bb + 64u * v + l0);
    const std::uint32_t qlb = ld32(w, bb + 64u * v + 32u + l0);
    const std::uint32_t qh = ld32(w, bb + 128u + 32u * v + l0);
    const std::uint32_t s0 = ld32(w, bb + 192u + 8u * v), s1 = ld32(w, bb + 196u + 8u * v);
    const float d = h2f(ld16(w, bb + 208u));
    auto q6 = [](std::uint32_t ql, std::uint32_t qhw, std::uint32_t i, std::uint32_t qs,
                 std::uint32_t hs) {
        const std::uint32_t lo4 = (ql >> (8u * i + qs)) & 0xFu;
        const std::uint32_t hi2 = (qhw >> (8u * i + hs)) & 3u;
        return static_cast<std::int32_t>(lo4 | (hi2 << 4)) - 32;
    };
    std::int32_t t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    for (std::uint32_t i = 0; i < 4; ++i) {
        t1 += q6(qla, qh, i, 0, 0) * qx[e + i];
        t2 += q6(qlb, qh, i, 0, 2) * qx[e + 32 + i];
        t3 += q6(qla, qh, i, 4, 4) * qx[e + 64 + i];
        t4 += q6(qlb, qh, i, 4, 6) * qx[e + 96 + i];
    }
    const std::int32_t tsum =
        sbyte(s0, is) * t1 + sbyte(s0, is + 2) * t2 + sbyte(s1, is) * t3 + sbyte(s1, is + 2) * t4;
    return (d * dy) * static_cast<float>(tsum);
}

} // namespace

ggml_type d3d12_activation_type(ggml_type weight) {
    return weight == GGML_TYPE_Q4_0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q8_K;
}

void d3d12_quantize_activations(ggml_type weight, const float* x, std::size_t x_stride, int k,
                                int ncols, std::uint8_t* out) {
    const ggml_type at = d3d12_activation_type(weight);
    const auto from_float = ggml_get_type_traits_cpu(at)->from_float;
    const std::size_t row = ggml_row_size(at, k);
    for (int c = 0; c < ncols; ++c)
        from_float(x + static_cast<std::size_t>(c) * x_stride, out + c * row, k);
}

void d3d12_mmv_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes, const float* x,
                       std::size_t x_stride, float* y, std::size_t y_stride, int n, int k,
                       int ncols) {
    if (!w || !x || !y || n <= 0 || k <= 0 || k % kD3d12Chunk != 0 || ncols <= 0 ||
        !d3d12_weight_type_supported(t))
        return;
    const std::size_t xq_row = ggml_row_size(d3d12_activation_type(t), k);
    std::vector<std::uint8_t> xq(xq_row * static_cast<std::size_t>(ncols) + 4);
    d3d12_quantize_activations(t, x, x_stride, k, ncols, xq.data());
    const std::uint32_t nchunk = static_cast<std::uint32_t>(k / kD3d12Chunk);
    const std::uint32_t threads = static_cast<std::uint32_t>(d3d12_mm_threads(k));
    const std::uint32_t in_flight = threads / 16u;
    float acc[kD3d12MmvThreadsLong];
    for (int c = 0; c < ncols; ++c) {
        const std::uint8_t* xc = xq.data() + static_cast<std::size_t>(c) * xq_row;
        for (int row = 0; row < n; ++row) {
            const std::uint32_t row_off = static_cast<std::uint32_t>(row * w_row_bytes);
            for (std::uint32_t tid = 0; tid < threads; ++tid) {
                float a = 0.f;
                for (std::uint32_t blk = tid >> 4; blk < nchunk; blk += in_flight)
                    a += thread_chunk(t, w, row_off, blk, tid & 15u, xc);
                acc[tid] = a;
            }
            for (int stride = static_cast<int>(threads) / 2; stride > 0; stride >>= 1)
                for (int i = 0; i < stride; ++i)
                    acc[i] += acc[i + stride];
            y[static_cast<std::size_t>(c) * y_stride + row] = acc[0];
        }
    }
}

void d3d12_get_rows_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes,
                            const std::int32_t* ids, int n_ids, int k, float* y,
                            std::size_t y_stride) {
    const int chunk = t == GGML_TYPE_Q8_0 ? 32 : kD3d12Chunk;
    if (!w || !ids || !y || n_ids <= 0 || k <= 0 || k % chunk != 0 ||
        !d3d12_get_rows_type_supported(t))
        return;
    auto ld8 = [&](std::uint32_t a) { return (ld32(w, a & ~3u) >> ((a & 3u) * 8u)) & 0xffu; };
    if (t == GGML_TYPE_Q8_0) {
        // One group per 32-element block and id: y = d * int8(q).
        for (int i = 0; i < n_ids; ++i) {
            for (std::uint32_t blk = 0; blk < static_cast<std::uint32_t>(k / 32); ++blk) {
                const std::uint32_t bb =
                    static_cast<std::uint32_t>(ids[i] * w_row_bytes) + blk * 34u;
                const float d = h2f(ld16(w, bb));
                float* out = y + static_cast<std::size_t>(i) * y_stride + blk * 32u;
                for (std::uint32_t j = 0; j < 32u; ++j)
                    out[j] = d * static_cast<float>(static_cast<std::int8_t>(ld8(bb + 2u + j)));
            }
        }
        return;
    }
    if (t == GGML_TYPE_Q4_K) {
        // One thread group per (256-element chunk, id); thread tid = 32v + l
        // writes elements 128v + l + {0, 32, 64, 96}, as dequantize_row_q4_K:
        // 64-element group g takes scale pair 2g/2g+1, so this thread's group
        // 2v takes 4v/4v+1 and group 2v+1 takes 4v+2/4v+3 (144-byte blocks:
        // d @0, dmin @2, scales @4, qs @16).
        for (int i = 0; i < n_ids; ++i) {
            for (std::uint32_t blk = 0; blk < static_cast<std::uint32_t>(k / kD3d12Chunk); ++blk) {
                const std::uint32_t bb =
                    static_cast<std::uint32_t>(ids[i] * w_row_bytes) + blk * 144u;
                const float d = h2f(ld16(w, bb));
                const float dmin = h2f(ld16(w, bb + 2u));
                for (std::uint32_t tid = 0; tid < 64u; ++tid) {
                    const std::uint32_t v = tid >> 5, l = tid & 31u;
                    const std::uint32_t q0 = ld8(bb + 16u + 64u * v + l);
                    const std::uint32_t q1 = ld8(bb + 16u + 64u * v + 32u + l);
                    float* out =
                        y + static_cast<std::size_t>(i) * y_stride + blk * 256u + 128u * v + l;
                    auto deq = [&](std::uint32_t j, std::uint32_t qb, bool hi, float* dst) {
                        std::int32_t sc, m;
                        q4k_scale_min(j, w + bb + 4u, &sc, &m);
                        const float d1 = d * static_cast<float>(sc);
                        const float m1 = dmin * static_cast<float>(m);
                        *dst = d1 * static_cast<float>(hi ? (qb >> 4) : (qb & 0xFu)) - m1;
                    };
                    deq(4u * v, q0, false, out);
                    deq(4u * v + 1u, q0, true, out + 32);
                    deq(4u * v + 2u, q1, false, out + 64);
                    deq(4u * v + 3u, q1, true, out + 96);
                }
            }
        }
        return;
    }
    // One thread group per (256-element chunk, id); thread tid = 32v + l writes
    // elements 128v + l + {0, 32, 64, 96}, as dequantize_row_q6_K's inner loop.
    for (int i = 0; i < n_ids; ++i) {
        for (std::uint32_t blk = 0; blk < static_cast<std::uint32_t>(k / kD3d12Chunk); ++blk) {
            const std::uint32_t bb = static_cast<std::uint32_t>(ids[i] * w_row_bytes) + blk * 210u;
            const float d = h2f(ld16(w, bb + 208u));
            for (std::uint32_t tid = 0; tid < 64u; ++tid) {
                const std::uint32_t v = tid >> 5, l = tid & 31u, is = l >> 4;
                const std::uint32_t qla = ld8(bb + 64u * v + l), qlb = ld8(bb + 64u * v + l + 32u);
                const std::uint32_t qh = ld8(bb + 128u + 32u * v + l);
                auto sc = [&](std::uint32_t j) {
                    return static_cast<float>(
                        static_cast<std::int8_t>(ld8(bb + 192u + 8u * v + is + j)));
                };
                const int q1 = static_cast<int>((qla & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((qlb & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((qla >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((qlb >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
                float* out = y + static_cast<std::size_t>(i) * y_stride + blk * 256u + 128u * v + l;
                out[0] = d * sc(0) * static_cast<float>(q1);
                out[32] = d * sc(2) * static_cast<float>(q2);
                out[64] = d * sc(4) * static_cast<float>(q3);
                out[96] = d * sc(6) * static_cast<float>(q4);
            }
        }
    }
}

// --- Selftest CSV ---

const char* d3d12_selftest_csv_header() {
    return "type,n,k,ncols,rel_err,gpu_ms,packed_gbs,ok,d3d12_ran,host,date,error\n";
}

bool d3d12_flash_attn_enabled() {
    #ifdef _WIN32
    // Default-on opt-out: FA PSOs are created at init and the AUTO probe
    // picks them up where the gate accepts; "0" in either file disables.
    if (d3d12_flag_enabled(read_local_text("d3d12-no-flash-attn.txt")))
        return false;
    const std::string raw = read_local_text("d3d12-flash-attn.txt");
    const auto first = raw.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && raw[first] == '0' &&
        raw.find_first_not_of(" \t\r\n", first + 1) == std::string::npos)
        return false;
    return true;
    #else
    return false;
    #endif
}

bool d3d12_flag_enabled(std::string_view config) {
    const auto first = config.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos || config[first] != '1')
        return false;
    return config.find_first_not_of(" \t\r\n", first + 1) == std::string_view::npos;
}

bool d3d12_verbose_log_enabled() {
    static const bool on = d3d12_flag_enabled(read_local_text("d3d12-verbose-log.txt"));
    return on;
}

const char* d3d12_cols_class(std::int64_t ncols) {
    if (ncols <= 1)
        return "1";
    if (ncols < 64)
        return "2-63";
    if (ncols < 512)
        return "64-511";
    return "512+";
}

void D3d12DispatchProfile::add(const D3d12DispatchKind& kind, double gpu_ms, double weight_bytes,
                               std::int64_t ncols) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12DispatchRow& r) { return r.kind == kind; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12DispatchRow{kind});
        it = rows_.end() - 1;
    }
    ++it->count;
    it->gpu_ms += gpu_ms;
    it->weight_bytes += weight_bytes;
    it->columns += static_cast<std::uint64_t>(ncols > 0 ? ncols : 0);
}

std::vector<D3d12DispatchRow> D3d12DispatchProfile::sorted() const {
    std::vector<D3d12DispatchRow> out = rows_;
    std::stable_sort(
        out.begin(), out.end(),
        [](const D3d12DispatchRow& a, const D3d12DispatchRow& b) { return a.gpu_ms > b.gpu_ms; });
    return out;
}

namespace {
void write_ms_or_missing(char* buf, std::size_t n, std::uint64_t timed, double ms) {
    if (timed == 0)
        std::snprintf(buf, n, "missing");
    else
        std::snprintf(buf, n, "%.3f", ms);
}
} // namespace

std::string format_d3d12_dispatch_profile(const char* phase, const D3d12DispatchProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    double total = 0.0;
    std::uint64_t timed = 0;
    for (const D3d12DispatchRow& r : p.sorted()) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-dispatch phase=%s op=%s type=%s cpg=%d threads=%d cols=%s "
                      "count=%llu gpu_ms=%.3f ms_per=%.4f weight_mib=%.1f columns=%llu\n",
                      phase ? phase : "-", r.kind.op.c_str(), r.kind.type.c_str(),
                      r.kind.columns_per_group, r.kind.threads, r.kind.cols.c_str(),
                      static_cast<unsigned long long>(r.count), r.gpu_ms,
                      r.count ? r.gpu_ms / static_cast<double>(r.count) : 0.0,
                      r.weight_bytes / 1048576.0, static_cast<unsigned long long>(r.columns));
        out += buf;
        total += r.gpu_ms;
        timed += r.count;
    }
    char gpu[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-dispatch phase=%s summary kinds=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(p.missing()), gpu);
    out += buf;
    return out;
}

namespace {

std::optional<int> parse_nonneg_int(std::string_view s, std::size_t i, std::size_t* end) {
    if (i >= s.size() || s[i] < '0' || s[i] > '9')
        return std::nullopt;
    int v = 0;
    std::size_t j = i;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') {
        const int d = s[j] - '0';
        if (v > (std::numeric_limits<int>::max() - d) / 10)
            return std::nullopt;
        v = v * 10 + d;
        ++j;
    }
    if (end)
        *end = j;
    return v;
}

bool layer_component_end(std::string_view s, std::size_t j) {
    return j == s.size() || s[j] == '.' || s[j] == '#' || s[j] == '/';
}

} // namespace

std::optional<int> d3d12_layer_from_name(std::string_view name) {
    std::string_view inner = name;
    const auto hash1 = name.find('#');
    const auto hash2 = name.rfind('#');
    if (hash1 != std::string_view::npos && hash2 != hash1)
        inner = name.substr(hash1 + 1, hash2 - hash1 - 1);

    for (std::size_t i = 0; i + 4 <= inner.size(); ++i) {
        if ((i == 0 || inner[i - 1] == '.' || inner[i - 1] == '/' || inner[i - 1] == '#') &&
            inner.compare(i, 4, "blk.") == 0) {
            std::size_t end = 0;
            const auto v = parse_nonneg_int(inner, i + 4, &end);
            if (v && layer_component_end(inner, end))
                return v;
        }
    }

    const auto dash = inner.rfind('-');
    if (dash != std::string_view::npos && dash + 1 < inner.size()) {
        std::size_t end = 0;
        const auto v = parse_nonneg_int(inner, dash + 1, &end);
        if (v && end == inner.size())
            return v;
    }
    return std::nullopt;
}

std::optional<int> d3d12_layer_from_names(std::string_view tensor_name,
                                          std::string_view node_name) {
    if (const auto layer = d3d12_layer_from_name(tensor_name))
        return layer;
    return d3d12_layer_from_name(node_name);
}

std::string d3d12_layer_label(std::optional<int> layer) {
    if (!layer)
        return kD3d12UnattributedLayer;
    return std::to_string(*layer);
}

void D3d12LayerProfile::add(const D3d12LayerKey& key, const std::optional<double>& gpu_ms,
                            const std::optional<double>& wait_ms) {
    auto it = std::find_if(rows_.begin(), rows_.end(),
                           [&](const D3d12LayerRow& r) { return r.key == key; });
    if (it == rows_.end()) {
        rows_.push_back(D3d12LayerRow{key});
        it = rows_.end() - 1;
    }
    ++it->count;
    if (gpu_ms) {
        ++it->gpu_timed;
        it->gpu_ms += *gpu_ms;
    } else {
        ++it->gpu_missing;
    }
    if (wait_ms) {
        ++it->wait_timed;
        it->wait_ms += *wait_ms;
    } else {
        ++it->wait_missing;
    }
}

std::vector<D3d12LayerRow> D3d12LayerProfile::sorted() const {
    std::vector<D3d12LayerRow> out = rows_;
    std::stable_sort(out.begin(), out.end(), [](const D3d12LayerRow& a, const D3d12LayerRow& b) {
        const bool a_u = !a.key.layer.has_value();
        const bool b_u = !b.key.layer.has_value();
        if (a_u != b_u)
            return b_u; // unattributed last
        if (a.key.layer && b.key.layer && *a.key.layer != *b.key.layer)
            return *a.key.layer < *b.key.layer;
        return a.key.op < b.key.op;
    });
    return out;
}

std::string format_d3d12_layer_profile(const char* phase, const D3d12LayerProfile& p) {
    if (p.empty())
        return {};
    std::string out;
    std::uint64_t timed = 0, missing = 0, wait_timed = 0, wait_missing = 0;
    double gpu_total = 0.0, wait_total = 0.0;
    for (const D3d12LayerRow& r : p.sorted()) {
        char gpu[32], wait[32];
        write_ms_or_missing(gpu, sizeof(gpu), r.gpu_timed, r.gpu_ms);
        write_ms_or_missing(wait, sizeof(wait), r.wait_timed, r.wait_ms);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "[xllama] d3d12-layer phase=%s layer=%s op=%s count=%llu gpu_ms=%s "
                      "wait_ms=%s gpu_missing=%llu wait_missing=%llu\n",
                      phase ? phase : "-", d3d12_layer_label(r.key.layer).c_str(), r.key.op.c_str(),
                      static_cast<unsigned long long>(r.count), gpu, wait,
                      static_cast<unsigned long long>(r.gpu_missing),
                      static_cast<unsigned long long>(r.wait_missing));
        out += buf;
        timed += r.gpu_timed;
        missing += r.gpu_missing;
        wait_timed += r.wait_timed;
        wait_missing += r.wait_missing;
        gpu_total += r.gpu_ms;
        wait_total += r.wait_ms;
    }
    char gpu[32], wait[32];
    write_ms_or_missing(gpu, sizeof(gpu), timed, gpu_total);
    write_ms_or_missing(wait, sizeof(wait), wait_timed, wait_total);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[xllama] d3d12-layer phase=%s summary rows=%zu timed=%llu missing=%llu "
                  "gpu_ms=%s wait_ms=%s wait_missing=%llu\n",
                  phase ? phase : "-", p.rows().size(), static_cast<unsigned long long>(timed),
                  static_cast<unsigned long long>(missing), gpu, wait,
                  static_cast<unsigned long long>(wait_missing));
    out += buf;
    return out;
}

std::string format_d3d12_phase(const char* phase, const D3d12PhaseStats& s) {
    char gpu[32];
    if (s.gpu_time_valid())
        std::snprintf(gpu, sizeof(gpu), "%.3f", s.gpu_ms);
    else
        std::snprintf(gpu, sizeof(gpu), "unavailable");
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "[xllama] d3d12-phase phase=%s calls=%llu submissions=%llu dispatches=%llu "
        "wall_ms=%.3f plan_ms=%.3f quant_ms=%.3f record_ms=%.3f "
        "columns=%llu quant_calls=%llu quant_cols=%llu quant_bytes=%llu staged_bytes=%llu "
        "max_ops=%llu max_cols=%llu submit_ms=%.3f fence_ms=%.3f "
        "exec_wait_ms=%.3f gpu_ms=%s ts_valid=%llu ts_missing=%llu\n",
        phase ? phase : "-", static_cast<unsigned long long>(s.calls),
        static_cast<unsigned long long>(s.submissions),
        static_cast<unsigned long long>(s.dispatches), s.wall_ms, s.plan_ms, s.quant_ms,
        s.record_ms,
        static_cast<unsigned long long>(s.columns), static_cast<unsigned long long>(s.quant_calls),
        static_cast<unsigned long long>(s.quant_columns),
        static_cast<unsigned long long>(s.quant_bytes),
        static_cast<unsigned long long>(s.staged_bytes), static_cast<unsigned long long>(s.max_ops),
        static_cast<unsigned long long>(s.max_cols), s.submit_ms, s.fence_ms, s.exec_wait_ms, gpu,
        static_cast<unsigned long long>(s.ts_valid), static_cast<unsigned long long>(s.ts_missing));
    return buf;
}

std::string format_d3d12_backend_profile(const D3d12PhaseStats& s) {
    // Ratios only: the raw counters and times are on the d3d12-phase line.
    const auto per = [](double ms, std::uint64_t n) {
        return n ? 1000.0 * ms / static_cast<double>(n) : 0.0;
    };
    char remainder[32];
    if (s.gpu_time_valid())
        std::snprintf(remainder, sizeof(remainder), "%.3f", s.exec_wait_ms - s.gpu_ms);
    else
        std::snprintf(remainder, sizeof(remainder), "unavailable");
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "[xllama] d3d12-profile submissions_per_call=%.3f ops_per_submission=%.3f "
        "columns_per_op=%.3f quant_us_per_col=%.3f submit_us=%.3f fence_us=%.3f "
        "exec_minus_gpu_ms=%s\n",
        s.calls ? static_cast<double>(s.submissions) / static_cast<double>(s.calls) : 0.0,
        s.submissions ? static_cast<double>(s.dispatches) / static_cast<double>(s.submissions)
                      : 0.0,
        s.dispatches ? static_cast<double>(s.columns) / static_cast<double>(s.dispatches) : 0.0,
        per(s.quant_ms, s.quant_columns), per(s.submit_ms, s.submissions),
        per(s.fence_ms, s.submissions), remainder);
    return buf;
}

std::string format_d3d12_selftest_row(const D3d12SelftestRow& r, const char* host_label) {
    char date_buf[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date_buf, sizeof(date_buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    std::string err = r.error.empty() ? "-" : r.error;
    for (char& ch : err)
        if (ch == ',' || ch == '\n' || ch == '\r')
            ch = ' ';
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s,%d,%d,%d,%.3g,%.4f,%.2f,%d,%d,%s,%s,%s\n", r.type.c_str(),
                  r.n, r.k, r.ncols, r.rel_err, r.gpu_ms, r.packed_gbs, r.ok ? 1 : 0,
                  r.d3d12_ran ? 1 : 0, host_label ? host_label : "unknown", date_buf, err.c_str());
    return buf;
}

bool d3d12_selftest_cases_match(std::string_view config, std::string_view type, int n, int k,
                                int ncols) {
    const auto sep = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',';
    };
    if (config.find_first_not_of(" \t\r\n,") == std::string_view::npos)
        return true; // no filter file (or an empty one): every case runs
    std::size_t i = 0;
    while (i < config.size()) {
        while (i < config.size() && sep(config[i]))
            ++i;
        const std::size_t begin = i;
        while (i < config.size() && !sep(config[i]))
            ++i;
        if (begin == i)
            break;
        const std::string_view tok = config.substr(begin, i - begin);
        if (tok == type)
            return true;
        if ((tok == "get_rows" && type.rfind("get_rows", 0) == 0) ||
            (tok == "rope" && type.rfind("rope_", 0) == 0) ||
            (tok == "rmsnorm" && type.rfind("rmsnorm", 0) == 0) ||
            (tok == "scale" && type.rfind("scale", 0) == 0) ||
            (tok == "fill" && type.rfind("fill", 0) == 0) ||
            (tok == "bcast" && type.rfind("bcast", 0) == 0) ||
            (tok == "add" && type == "add_f32") ||
            (tok == "shortconv_fused" && type.rfind("shortconv_fused", 0) == 0) ||
            (tok == "gdn_decode" && type.rfind("gdn_decode", 0) == 0))
            return true;
        // type:n:k:ncols
        const auto p1 = tok.find(':');
        const auto p2 =
            p1 == std::string_view::npos ? std::string_view::npos : tok.find(':', p1 + 1);
        const auto p3 =
            p2 == std::string_view::npos ? std::string_view::npos : tok.find(':', p2 + 1);
        if (p1 != std::string_view::npos && p2 != std::string_view::npos &&
            p3 != std::string_view::npos && tok.substr(0, p1) == type) {
            std::size_t e1 = 0, e2 = 0, e3 = 0;
            const auto a = parse_nonneg_int(tok, p1 + 1, &e1);
            const auto b = parse_nonneg_int(tok, p2 + 1, &e2);
            const auto c = parse_nonneg_int(tok, p3 + 1, &e3);
            if (a && b && c && e1 == p2 && e2 == p3 && e3 == tok.size() && *a == n && *b == k &&
                *c == ncols)
                return true;
        }
    }
    return false;
}

// Timeout knob: milliseconds, 1..600000, default 30000. Bad values fail closed
// to the default instead of turning a hang into an infinite wait.
std::uint64_t parse_fence_timeout_ms(std::string_view config) {
    constexpr std::uint64_t kDefault = 30000;
    constexpr std::uint64_t kMax = 600000;
    const auto first = config.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return kDefault;
    std::size_t end = 0;
    const auto v = parse_nonneg_int(config, first, &end);
    if (!v || *v <= 0 || config.find_first_not_of(" \t\r\n", end) != std::string_view::npos)
        return kDefault;
    return static_cast<std::uint64_t>(std::min<int>(*v, static_cast<int>(kMax)));
}

// Global model architecture variable, set by apply_gguf_gpu_layers.
// Defined in the common section so it's available on both Linux and Windows.
model_arch_t g_model_arch = static_cast<model_arch_t>(0);

model_arch_t get_model_arch() {
    return g_model_arch;
}

void set_model_arch(model_arch_t arch) {
    g_model_arch = arch;
}

} // namespace xllama

    #if !defined(_WIN32)

namespace xllama {

bool ggml_d3d12_register() {
    return false;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return nullptr;
}

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    if (out)
        *out = D3d12PhaseStats{};
    return false;
}

bool ggml_d3d12_refresh_knobs_for_request(D3d12RequestKnobs* out) {
    if (out)
        *out = D3d12RequestKnobs{};
    return false;
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    D3d12SelftestRow r;
    r.type = "-";
    r.error = "d3d12 unavailable on this platform";
    out->push_back(std::move(r));
}

} // namespace xllama

    #else // _WIN32 — the backend itself

        #include <chrono>
        #include <cstdint>
        #include <memory>
        #include <mutex>
        #include <random>

        #include <dxgi1_4.h>

        #include "d3d12_compute.h"
        #include "ggml-alloc.h"
        #include "ggml-backend-impl.h"
        #include "ggml-backend.h"
        #include "ggml_d3d12_add_bias_f32_dxil.h"
        #include "ggml_d3d12_get_rows_f32_dxil.h"
        #include "ggml_d3d12_get_rows_q6_k_dxil.h"
        #if __has_include("ggml_d3d12_get_rows_q4_k_dxil.h")
            #include "ggml_d3d12_get_rows_q4_k_dxil.h"
            #define XLLAMA_D3D12_HAS_GET_ROWS_Q4_K 1
        #endif
        #include "ggml_d3d12_get_rows_q8_0_dxil.h"
        #define XLLAMA_D3D12_HAS_GET_ROWS_F32 1
        #include "ggml_d3d12_mmv_iq3_xxs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq3_xxs_t64_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t128_dxil.h"
        #include "ggml_d3d12_mmv_iq4_xs_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_0_t64_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q4_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q5_k_t64_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t128_dxil.h"
        #include "ggml_d3d12_mmv_q6_k_t64_dxil.h"
        #include "ggml_d3d12_rope_f32_dxil.h"
        #if __has_include("ggml_d3d12_rope_vision_f32_dxil.h")
            #include "ggml_d3d12_rope_vision_f32_dxil.h"
            #define XLLAMA_D3D12_HAS_ROPE_VISION 1
        #endif
        #if __has_include("ggml_d3d12_rope_mrope_f32_dxil.h")
            #include "ggml_d3d12_rope_mrope_f32_dxil.h"
            #define XLLAMA_D3D12_HAS_ROPE_MROPE 1
        #endif
        #if __has_include("ggml_d3d12_rmsnorm_f32_dxil.h") &&                   \
                          __has_include(                                        \
                              "ggml_d3d12_silu_f32_dxil.h") &&                  \
                              __has_include(                                    \
                                  "ggml_d3d12_add_f32_dxil.h") &&               \
                                  __has_include("ggml_d3d12_mul_f32_dxil.h") && \
                                                __has_include("ggml_d3d12_ssm_conv_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_ELEM 1
            #include "ggml_d3d12_add_f32_dxil.h"
            #include "ggml_d3d12_mul_f32_dxil.h"
            #include "ggml_d3d12_rmsnorm_f32_dxil.h"
            #include "ggml_d3d12_silu_f32_dxil.h"
            #include "ggml_d3d12_ssm_conv_f32_dxil.h"
        #endif
  // The cols2 blobs are generated only by FXC_COLS2=1 (A2). Keep the
        // default build valid when they are absent: compile that path only
        // when all six headers are present.
        #if __has_include("ggml_d3d12_mmv_q4_0_cols2_t64_dxil.h") &&                 \
                          __has_include(                                             \
                              "ggml_d3d12_mmv_q4_0_cols2_t128_dxil.h") &&            \
                              __has_include(                                         \
                                  "ggml_d3d12_mmv_q4_k_cols2_t64_dxil.h") &&         \
                                  __has_include(                                     \
                                      "ggml_d3d12_mmv_q4_k_cols2_t128_dxil.h") &&    \
                                      __has_include(                                 \
                                          "ggml_d3d12_mmv_q6_k_cols2_t64_dxil.h") && \
                                          __has_include("ggml_d3d12_mmv_q6_k_cols2_t128_dxil.h")
            #define XLLAMA_D3D12_HAS_COLS2 1
            #include "ggml_d3d12_mmv_q4_0_cols2_t128_dxil.h"
            #include "ggml_d3d12_mmv_q4_0_cols2_t64_dxil.h"
            #include "ggml_d3d12_mmv_q4_k_cols2_t128_dxil.h"
            #include "ggml_d3d12_mmv_q4_k_cols2_t64_dxil.h"
            #include "ggml_d3d12_mmv_q6_k_cols2_t128_dxil.h"
            #include "ggml_d3d12_mmv_q6_k_cols2_t64_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q4_k_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM 1
            #include "ggml_d3d12_gemm_q4_k_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_softmax_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SOFTMAX 1
            #include "ggml_d3d12_softmax_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_swiglu_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SWIGLU 1
            #include "ggml_d3d12_swiglu_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_softplus_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SOFTPLUS 1
            #include "ggml_d3d12_softplus_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_sigmoid_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SIGMOID 1
            #include "ggml_d3d12_sigmoid_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_scale_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SCALE 1
            #include "ggml_d3d12_scale_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_fill_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_FILL 1
            #include "ggml_d3d12_fill_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_half2_probe_f32_dxil.h") && \
                          __has_include("ggml_d3d12_half2_probe_f16_dxil.h")
            #define XLLAMA_D3D12_HAS_HALF2_PROBE 1
            #include "ggml_d3d12_half2_probe_f16_dxil.h"
            #include "ggml_d3d12_half2_probe_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_half2_ldsprobe_reg_dxil.h") &&                \
                          __has_include("ggml_d3d12_half2_ldsprobe_ldsh_dxil.h") && \
                                        __has_include("ggml_d3d12_half2_ldsprobe_ldsu_dxil.h")
            #define XLLAMA_D3D12_HAS_HALF2_LDSPROBE 1
            #include "ggml_d3d12_half2_ldsprobe_ldsh_dxil.h"
            #include "ggml_d3d12_half2_ldsprobe_ldsu_dxil.h"
            #include "ggml_d3d12_half2_ldsprobe_reg_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f16packed_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_F16PACKED 1
            #include "ggml_d3d12_gemm_f16packed_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f16reg_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_F16REG 1
            #include "ggml_d3d12_gemm_f16reg_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f16lds2_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_F16LDS2 1
            #include "ggml_d3d12_gemm_f16lds2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_dxil.h")
            #define XLLAMA_D3D12_HAS_FA 1
            #include "ggml_d3d12_flash_attn_f16_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_d128_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_D128 1
            #include "ggml_d3d12_flash_attn_f16_d128_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_d256_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_D256 1
            #include "ggml_d3d12_flash_attn_f16_d256_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_d256_dec_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_D256_DEC 1
            #include "ggml_d3d12_flash_attn_f16_d256_dec_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_d256_gdec_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_D256_GDEC 1
            #include "ggml_d3d12_flash_attn_f16_d256_gdec_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_tower_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_TOWER 1
            #include "ggml_d3d12_flash_attn_f16_tower_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_tower48_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_TOWER48 1
            #include "ggml_d3d12_flash_attn_f16_tower48_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_tower64_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_TOWER64 1
            #include "ggml_d3d12_flash_attn_f16_tower64_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_tower_v2_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_TOWER_V2 1
            #include "ggml_d3d12_flash_attn_f16_tower_v2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_tower_v3_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_TOWER_V3 1
            #include "ggml_d3d12_flash_attn_f16_tower_v3_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_F32 1
            #include "ggml_d3d12_flash_attn_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_gqa_dxil.h") && \
                          __has_include("ggml_d3d12_flash_attn_f16_d128_gqa_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_GQA 1
            #include "ggml_d3d12_flash_attn_f16_d128_gqa_dxil.h"
            #include "ggml_d3d12_flash_attn_f16_gqa_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_gqa_vec_dxil.h") && \
                          __has_include("ggml_d3d12_flash_attn_f16_d128_gqa_vec_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_GQA_VEC 1
            #include "ggml_d3d12_flash_attn_f16_d128_gqa_vec_dxil.h"
            #include "ggml_d3d12_flash_attn_f16_gqa_vec_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_splitk_dxil.h") &&                    \
                          __has_include("ggml_d3d12_flash_attn_f16_d128_splitk_dxil.h") && \
                                        __has_include("ggml_d3d12_flash_attn_reduce_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_SPLIT 1
            #include "ggml_d3d12_flash_attn_f16_d128_splitk_dxil.h"
            #include "ggml_d3d12_flash_attn_f16_splitk_dxil.h"
            #include "ggml_d3d12_flash_attn_reduce_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_flash_attn_f16_q8_dxil.h") && \
                          __has_include("ggml_d3d12_flash_attn_f16_d128_q8_dxil.h")
            #define XLLAMA_D3D12_HAS_FA_Q8 1
            #include "ggml_d3d12_flash_attn_f16_d128_q8_dxil.h"
            #include "ggml_d3d12_flash_attn_f16_q8_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_copy_strided3d_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_COPY3D 1
            #include "ggml_d3d12_copy_strided3d_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_copy_strided4d_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_COPY4D 1
            #include "ggml_d3d12_copy_strided4d_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_cpy_f32_f16_dxil.h")
            #define XLLAMA_D3D12_HAS_CPY_F32_F16 1
            #include "ggml_d3d12_cpy_f32_f16_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f32_attn_dxil.h")
            #define XLLAMA_D3D12_HAS_ATTN_F32 1
            #include "ggml_d3d12_gemm_f32_attn_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f32_attn_v2_dxil.h")
            #define XLLAMA_D3D12_HAS_ATTN_F32_V2 1
            #include "ggml_d3d12_gemm_f32_attn_v2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_v2_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_Q80_V2 1
            #include "ggml_d3d12_gemm_q8_0_v2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_fast_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_Q80_FAST 1
            #include "ggml_d3d12_gemm_q8_0_fast_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_vec2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_VEC2 1
            #include "ggml_d3d12_gemm_q8_0_vec2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_VEC4 1
            #include "ggml_d3d12_gemm_q8_0_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_vec4x8_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_VEC4X8 1
            #include "ggml_d3d12_gemm_q8_0_vec4x8_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_h2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_H2 1
            #include "ggml_d3d12_gemm_q8_0_h2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_vecf16_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_VECF16 1
            #include "ggml_d3d12_gemm_q8_0_vecf16_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_super_dxil.h")
            #define XLLAMA_D3D12_HAS_GEMM_Q8SUPER 1
            #include "ggml_d3d12_gemm_q8_0_super_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_im2col_f16_dxil.h")
            #define XLLAMA_D3D12_HAS_IM2COL 1
            #include "ggml_d3d12_im2col_f16_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_im2col_patch_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_IM2COL_PATCH 1
            #include "ggml_d3d12_im2col_patch_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_upscale_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_UPSCALE 1
            #include "ggml_d3d12_upscale_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_upscale_v2_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_UPSCALE_V2 1
            #include "ggml_d3d12_upscale_v2_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_set_rows_f32_f16_dxil.h") &&               \
                          __has_include("ggml_d3d12_copy_strided_f32_dxil.h") && \
                                        __has_include("ggml_d3d12_concat_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_KV_OPS 1
            #include "ggml_d3d12_concat_f32_dxil.h"
            #include "ggml_d3d12_copy_strided_f32_dxil.h"
            #include "ggml_d3d12_set_rows_f32_f16_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_set_rows_f32_q8_0_dxil.h")
            #define XLLAMA_D3D12_HAS_SET_ROWS_Q8 1
            #include "ggml_d3d12_set_rows_f32_q8_0_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_set_rows_f32_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SET_ROWS_F32 1
            #include "ggml_d3d12_set_rows_f32_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_shortconv_fused_f32_dxil.h") && \
                          __has_include("ggml_d3d12_shortconv_state_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SHORTCONV_FUSED 1
            #include "ggml_d3d12_shortconv_fused_f32_dxil.h"
            #include "ggml_d3d12_shortconv_state_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_shortconv_fused_v2_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_SHORTCONV_FUSED_V2 1
            #include "ggml_d3d12_shortconv_fused_v2_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_prefill_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_PREFILL 1
            #include "ggml_d3d12_gdn_prefill_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_prefill_v2_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_PREFILL_V2 1
            #include "ggml_d3d12_gdn_prefill_v2_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_prefill_v3_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_PREFILL_V3 1
            #include "ggml_d3d12_gdn_prefill_v3_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_prefill_v4_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_PREFILL_V4 1
            #include "ggml_d3d12_gdn_prefill_v4_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_prefill_v4_split_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_PREFILL_V4_SPLIT 1
            #include "ggml_d3d12_gdn_prefill_v4_split_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_decode_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_DECODE_T1 1
            #include "ggml_d3d12_gdn_decode_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_decode_f16state_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_DECODE_F16STATE 1
            #include "ggml_d3d12_gdn_decode_f16state_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gdn_decode_f16seed_dxil.h")
            #define XLLAMA_D3D12_HAS_GDN_DECODE_F16SEED 1
            #include "ggml_d3d12_gdn_decode_f16seed_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_layernorm_f32_dxil.h") &&                       \
                          __has_include(                                              \
                              "ggml_d3d12_gelu_f32_dxil.h") &&                        \
                              __has_include("ggml_d3d12_mul_broadcast_f32_dxil.h") && \
                                            __has_include("ggml_d3d12_add_broadcast_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_VISION_OPS 1
            #include "ggml_d3d12_add_broadcast_f32_dxil.h"
            #include "ggml_d3d12_gelu_f32_dxil.h"
            #include "ggml_d3d12_layernorm_f32_dxil.h"
            #include "ggml_d3d12_mul_broadcast_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gelu_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_GELU_VEC4 1
            #include "ggml_d3d12_gelu_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_add_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_ADD_VEC4 1
            #include "ggml_d3d12_add_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_mul_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_MUL_VEC4 1
            #include "ggml_d3d12_mul_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_silu_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_SILU_VEC4 1
            #include "ggml_d3d12_silu_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_swiglu_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_SWIGLU_VEC4 1
            #include "ggml_d3d12_swiglu_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_rmsnorm_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_RMSNORM_VEC4 1
            #include "ggml_d3d12_rmsnorm_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_scale_f32_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_SCALE_VEC4 1
            #include "ggml_d3d12_scale_f32_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_mul_broadcast_tok_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_MUL_BCAST_TOK 1
            #include "ggml_d3d12_mul_broadcast_tok_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q8_0_f32x_n8_dxil.h") &&                \
                          __has_include("ggml_d3d12_gemm_q8_0_f32x_n16_dxil.h") && \
                                        __has_include("ggml_d3d12_gemm_q8_0_f32x_n32_dxil.h")
            #define XLLAMA_D3D12_HAS_Q80_NARROW 1
            #include "ggml_d3d12_gemm_q8_0_f32x_n16_dxil.h"
            #include "ggml_d3d12_gemm_q8_0_f32x_n32_dxil.h"
            #include "ggml_d3d12_gemm_q8_0_f32x_n8_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_mmv_q8_0_t64_dxil.h") &&                           \
                          __has_include(                                                 \
                              "ggml_d3d12_mmv_q8_0_t128_dxil.h") &&                      \
                              __has_include(                                             \
                                  "ggml_d3d12_gemm_q8_0_dxil.h") &&                      \
                                  __has_include(                                         \
                                      "ggml_d3d12_mmv_f16_t64_dxil.h") &&                \
                                      __has_include("ggml_d3d12_mmv_f16_t128_dxil.h") && \
                                                    __has_include("ggml_d3d12_gemm_f16_dxil.h")
            #define XLLAMA_D3D12_HAS_VISION_MM 1
            #include "ggml_d3d12_gemm_f16_dxil.h"
            #include "ggml_d3d12_gemm_q8_0_dxil.h"
            #include "ggml_d3d12_mmv_f16_t128_dxil.h"
            #include "ggml_d3d12_mmv_f16_t64_dxil.h"
            #include "ggml_d3d12_mmv_q8_0_t128_dxil.h"
            #include "ggml_d3d12_mmv_q8_0_t64_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_f16_swapped_dxil.h")
            #define XLLAMA_D3D12_HAS_F16_SWAPPED 1
            #include "ggml_d3d12_gemm_f16_swapped_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_argmax_f32_dxil.h")
            #define XLLAMA_D3D12_HAS_ARGMAX 1
            #include "ggml_d3d12_argmax_f32_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q4_0_f32x_dxil.h") &&                                \
                          __has_include(                                                        \
                              "ggml_d3d12_mmv_q4_0_f32x_t64_dxil.h") &&                         \
                              __has_include(                                                    \
                                  "ggml_d3d12_mmv_q4_0_f32x_t128_dxil.h") &&                    \
                                  __has_include(                                                \
                                      "ggml_d3d12_gemm_q4_k_f32x_dxil.h") &&                    \
                                      __has_include(                                            \
                                          "ggml_d3d12_gemm_q4_k_f32x_n8_dxil.h") &&             \
                                          __has_include(                                        \
                                              "ggml_d3d12_gemm_q4_k_f32x_n16_dxil.h") &&        \
                                              __has_include(                                    \
                                                  "ggml_d3d12_gemm_q4_k_f32x_n32_dxil.h") &&    \
                                                  __has_include(                                \
                                                      "ggml_d3d12_mmv_q4_k_f32x_t64_dxil.h") && \
                                                      __has_include(                            \
                                                          "ggml_d3d12_mmv_q4_k_f32x_t128_dxil.h")
            #define XLLAMA_D3D12_HAS_F32X 1
            #include "ggml_d3d12_gemm_q4_0_f32x_dxil.h"
            #include "ggml_d3d12_gemm_q4_k_f32x_dxil.h"
            #include "ggml_d3d12_gemm_q4_k_f32x_n16_dxil.h"
            #include "ggml_d3d12_gemm_q4_k_f32x_n32_dxil.h"
            #include "ggml_d3d12_gemm_q4_k_f32x_n8_dxil.h"
            #include "ggml_d3d12_mmv_q4_0_f32x_t128_dxil.h"
            #include "ggml_d3d12_mmv_q4_0_f32x_t64_dxil.h"
            #include "ggml_d3d12_mmv_q4_k_f32x_t128_dxil.h"
            #include "ggml_d3d12_mmv_q4_k_f32x_t64_dxil.h"
        #endif
  // Q4_K 128-row GEMM variant (ROWS_TILE=128 of the same shader):
        // optional on purpose -- the 64-row kernel above stays the required
        // F32X path, and a missing r128 blob only disables the variant.
        #if __has_include("ggml_d3d12_gemm_q4_k_f32x_r128_dxil.h")
            #define XLLAMA_D3D12_HAS_Q4K_R128 1
            #include "ggml_d3d12_gemm_q4_k_f32x_r128_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_mmv_q6_k_f32x_t64_dxil.h") &&                  \
                          __has_include(                                             \
                              "ggml_d3d12_mmv_q6_k_f32x_t128_dxil.h") &&             \
                              __has_include(                                         \
                                  "ggml_d3d12_gemm_q6_k_f32x_dxil.h") &&             \
                                  __has_include(                                     \
                                      "ggml_d3d12_gemm_q6_k_f32x_n8_dxil.h") &&      \
                                      __has_include(                                 \
                                          "ggml_d3d12_gemm_q6_k_f32x_n16_dxil.h") && \
                                          __has_include("ggml_d3d12_gemm_q6_k_f32x_n32_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_F32X 1
            #include "ggml_d3d12_gemm_q6_k_f32x_dxil.h"
            #include "ggml_d3d12_gemm_q6_k_f32x_n16_dxil.h"
            #include "ggml_d3d12_gemm_q6_k_f32x_n32_dxil.h"
            #include "ggml_d3d12_gemm_q6_k_f32x_n8_dxil.h"
            #include "ggml_d3d12_mmv_q6_k_f32x_t128_dxil.h"
            #include "ggml_d3d12_mmv_q6_k_f32x_t64_dxil.h"
        #endif
        // Optional GEMM variants. Each blob is independent: a missing header
        // leaves the corresponding shipping PSO untouched.
        #if __has_include("ggml_d3d12_gemm_q4_k_f32x_pipe_dxil.h")
            #define XLLAMA_D3D12_HAS_Q4K_PIPE 1
            #include "ggml_d3d12_gemm_q4_k_f32x_pipe_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q6_k_f32x_pipe_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_PIPE 1
            #include "ggml_d3d12_gemm_q6_k_f32x_pipe_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q4_k_f32x_vec2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q4K_VEC2 1
            #include "ggml_d3d12_gemm_q4_k_f32x_vec2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q4_k_f32x_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_Q4K_VEC4 1
            #include "ggml_d3d12_gemm_q4_k_f32x_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q6_k_f32x_vec2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_VEC2 1
            #include "ggml_d3d12_gemm_q6_k_f32x_vec2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q6_k_f32x_vec4_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_VEC4 1
            #include "ggml_d3d12_gemm_q6_k_f32x_vec4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q6_k_f32x_vec2_a4_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_VEC2_A4 1
            #include "ggml_d3d12_gemm_q6_k_f32x_vec2_a4_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q4_k_f32x_v2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q4K_F32X_V2 1
            #include "ggml_d3d12_gemm_q4_k_f32x_v2_dxil.h"
        #endif
        #if __has_include("ggml_d3d12_gemm_q6_k_f32x_v2_dxil.h")
            #define XLLAMA_D3D12_HAS_Q6K_F32X_V2 1
            #include "ggml_d3d12_gemm_q6_k_f32x_v2_dxil.h"
        #endif
        #include "xllama/d3d12_dyn.h"
        #include "xllama/local_knob.h"
        #include "xllama/platform.h"

namespace xllama {
namespace {

using d3d12c::ComPtr;

enum Pso {
    kPsoQ40 = 0,
    kPsoQ4K = 1,
    kPsoQ6K = 2,
    kPsoRequiredCount = 3, // Q4_0 / Q4_K / Q6_K: a failed PSO takes the backend down
    kPsoQ5K = 3,
    kPsoIq4Xs = 4,
    kPsoIq3Xxs = 5,
    kPsoCount = 6
};

int pso_for(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q4_0:
        return kPsoQ40;
    case GGML_TYPE_Q4_K:
        return kPsoQ4K;
    case GGML_TYPE_Q6_K:
        return kPsoQ6K;
    case GGML_TYPE_Q5_K:
        return kPsoQ5K;
    case GGML_TYPE_IQ4_XS:
        return kPsoIq4Xs;
    case GGML_TYPE_IQ3_XXS:
        return kPsoIq3Xxs;
    default:
        return -1;
    }
}

// Process-wide D3D12 state behind the ggml device. One queue, serialised.
struct Gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    // Async submit ring (d3d12-async-submit.txt): each slot owns its
    // allocator, command list, q8 activation scratch and timestamp readbacks,
    // so the collector can record batch N+1 into the idle slot while the GPU
    // runs batch N. The backend fence stays single and monotonic; waiting a
    // slot means waiting its fence_value. Slot 0 is the synchronous slot used
    // by every non-graph path. xq_ptr/xq_bytes below are a collector-only
    // mirror of slots[cur_slot] (updated on slot switch and on growth);
    // submit_ops always reads the explicit slot it was given.
    struct Slot {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12GraphicsCommandList> cl;
        ComPtr<ID3D12Resource> xq;
        std::uint8_t* xq_ptr = nullptr;
        std::size_t xq_bytes = 0;
        ComPtr<ID3D12QueryHeap> ts;
        ComPtr<ID3D12Resource> ts_rb;
        ComPtr<ID3D12QueryHeap> dts;
        ComPtr<ID3D12Resource> dts_rb;
        UINT dts_cap = 0;
        UINT64 fence_value = 0;
        bool in_flight = false;
    };
    Slot slots[2];
    bool async_submit = true; // d3d12-async-submit.txt = 0 disables (opt-out)
    int async_ring = 1;       // 2 only when async_submit and no debug forcing
    int cur_slot = 0;         // slot the collector stages into (mirror index)
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso[kPsoCount][2]; // [type][0 = 64 threads, 1 = 128]
    // A2's two-columns-per-group kernels; nullable individually, baseline wins.
    ComPtr<ID3D12PipelineState> pso_cols2[kPsoRequiredCount][2];
    bool cols2 = false; // d3d12-cols2.txt, only when the PSOs exist
    // Tiled Q4_K GEMM (d3d12-gemm.txt); mutually exclusive with cols2.
    ComPtr<ID3D12PipelineState> pso_gemm_q4k;
    bool gemm = false, gemm_ready = false;
    // Q4_0 F32X: X is read as raw F32 from u1; no CPU q8 quantization.
    ComPtr<ID3D12PipelineState> pso_gemm_q40_f32x, pso_mmv_q40_f32x[2];
    ComPtr<ID3D12PipelineState> pso_gemm_q4k_f32x, pso_mmv_q4k_f32x[2];
    std::uint64_t pso_guard = 0;
    ComPtr<ID3D12PipelineState> pso_gemm_q4k_n8, pso_gemm_q4k_n16, pso_gemm_q4k_n32;
    ComPtr<ID3D12PipelineState> pso_gemm_q6k_f32x, pso_mmv_q6k_f32x[2];
    ComPtr<ID3D12PipelineState> pso_gemm_q6k_n8, pso_gemm_q6k_n16, pso_gemm_q6k_n32;
    bool f32x_gemm_q4k_n8_ready = false, f32x_gemm_q4k_n16_ready = false;
    bool f32x_gemm_q4k_n32_ready = false;
    // Q4_K 128x64 GEMM variant (raw cache idx 6): created at init only when
    // the knob is on; the dispatch falls back to the 64-row tile on any miss.
    bool gemm_tile128 = false; // d3d12-gemm-tile128.txt: 128-row Q4_K GEMM tile
    bool gemm_pipe = false;    // d3d12-gemm-pipe.txt: software-pipelined GEMM PSO
    bool gemm_pipe_q4k_ready = false;
    bool gemm_pipe_q6k_ready = false;
    bool gemm_f32x_v2 = false; // d3d12-gemm-f32x-v2.txt: float4 LDS variants
    bool gemm_f32x_v2_q4k_ready = false;
    bool gemm_f32x_v2_q6k_ready = false;
    // Row-major vectorized-LDS GEMMs: d3d12-gemm-vec.txt = 2 (float2) or 4
    // (float4) selects the opt-in PSOs for Q8_0/Q4_K/Q6_K 64-column tiles.
    int gemm_vec = 0;
    bool gemm_vec_q4k_ready = false;
    bool gemm_vec_q6k_ready = false;
    bool gemm_vec_q80_ready = false;
    bool gemm_vec_q6k_a4_ready = false;
    bool gemm_tile4x8 = false; // d3d12-gemm-tile4x8.txt: Q8_0 4x8 thread tile
    bool gemm_tile4x8_q80_ready = false;
    bool gemm_q80_h2 = false; // d3d12-gemm-q80-h2.txt: half2-accumulation Q8_0 GEMM
    bool gemm_q80_h2_ready = false;
    bool gemm_f16mirror = false; // d3d12-gemm-f16mirror.txt opt-out: F16 mirror of GEMM weights
    bool gemm_f16mirror_ready = false;
    bool gemm_epilogue = false; // d3d12-gemm-epilogue.txt: Q8 fast bias/resid/GELU epilogue
    bool gemm_q8_v2 = false;    // d3d12-gemm-q8-v2.txt: float4-LDS Q8 variant
    bool ln_affine = false;     // d3d12-ln-affine.txt: NORM+MUL(w)+ADD(b) fusion
    bool plan_cache = true;     // d3d12-plan-cache.txt opt-out: cached decode plan
    bool f32x_gemm_q4k_r128_ready = false;
    bool f32x_gemm_q6k_ready = false;
    bool f32x_gemm_q6k_n8_ready = false, f32x_gemm_q6k_n16_ready = false;
    bool f32x_gemm_q6k_n32_ready = false;
    bool f32x_mmv_q6k_ready[2] = {false, false};
    ComPtr<ID3D12PipelineState> pso_ln, pso_gelu, pso_mulbcast, pso_addbcast, pso_mulbcast_tok;
    bool ln_ready = false, gelu_ready = false, mulbcast_ready = false, addbcast_ready = false;
    bool mulbcast_tok_ready = false;
    ComPtr<ID3D12PipelineState> pso_gelu_vec4;
    bool gelu_vec4 = false, gelu_vec4_ready = false;
    ComPtr<ID3D12PipelineState> pso_add_vec4, pso_mul_vec4, pso_silu_vec4, pso_swiglu_vec4,
        pso_rmsnorm_vec4, pso_scale_vec4;
    bool add_vec4_ready = false, mul_vec4_ready = false, silu_vec4_ready = false,
         swiglu_vec4_ready = false, rmsnorm_vec4_ready = false, scale_vec4_ready = false;
    ComPtr<ID3D12PipelineState> pso_attn_f32;
    bool attn_f32_ready = false;
    ComPtr<ID3D12PipelineState> pso_im2col;
    bool im2col_ready = false;
    ComPtr<ID3D12PipelineState> pso_im2col_patch;
    bool im2col_patch_ready = false;
    ComPtr<ID3D12PipelineState> pso_upscale;
    bool upscale_ready = false;
    ComPtr<ID3D12PipelineState> pso_upscale_v2;
    bool upscale_v2 = false, upscale_v2_ready = false;
    ComPtr<ID3D12PipelineState> pso_gemm_q80_f32x, pso_mmv_q80_f32x[2];
    ComPtr<ID3D12PipelineState> pso_gemm_q80_n8, pso_gemm_q80_n16, pso_gemm_q80_n32;
    bool f32x_gemm_q80_n8_ready = false, f32x_gemm_q80_n16_ready = false;
    bool f32x_gemm_q80_n32_ready = false;
    ComPtr<ID3D12PipelineState> pso_gemm_f16_f32x, pso_mmv_f16_f32x[2];
    // Transposed float4-LDS GEMM variants, behind d3d12-gemm-v2.txt.
    bool gemm_v2 = false;
    ComPtr<ID3D12PipelineState> pso_attn_f32_v2, pso_gemm_q80_v2;
    bool attn_f32_v2_ready = false, gemm_q80_v2_ready = false;
    // Q8_0 fast (v1 successor): same knob, created in the same init block.
    // The v2 PSO above stays created but undispatched for Q8_0.
    ComPtr<ID3D12PipelineState> pso_gemm_q80_fast;
    bool gemm_q80_fast_ready = false;
    // Optional 64x128 Q8_0 supertile; opt-in and shape-gated below.
    bool gemm_q8super = false;
    ComPtr<ID3D12PipelineState> pso_gemm_q8super;
    bool gemm_q8super_ready = false;
    // NL-02: keep the CLIP attention GEMM inside the submission batch; the
    // submit_ops UAV barrier already orders it. Opt-in until the 1080p gate.
    bool attn_noflush = false;
    bool vision = false;
    // Bring-up isolation: force the clip layernorm or the F32 attention GEMM
    // back to the CPU without moving the whole encoder.
    bool vision_norm_cpu = false;
    bool vision_attn_cpu = false;
    bool vision_im2col_cpu = false;
    bool vision_gelu_cpu = false;
    bool vision_oplog = false;
    bool vision_submit_each = false;
    // Default 0 = no per-submit cut (submit_ops only slices when > 0).
    // Console soak at 0: 10/10 requests clean, TTFT ~1.20s vs ~1.44s at 6
    // (each extra submission costs a fence sync on this console). The
    // d3d12-vision-max-ops.txt file re-enables chunking (e.g. 6) if a
    // future graph's batches approach the GPU watchdog.
    int vision_max_ops = 0;
    // One line per unique q8_0/f16 matmul signature under d3d12-vision-oplog.
    std::vector<std::string> vision_mm_seen;
    // One line per unique broadcast MUL/ADD signature (buffer kind + shape).
    std::vector<std::string> bcast_seen;
    bool f32x_gemm_q80_ready = false, f32x_mmv_q80_ready[2] = {false, false};
    bool f32x_gemm_f16_ready = false, f32x_mmv_f16_ready[2] = {false, false};
    bool f32x_gemm_f16_swapped_ready = false; // SWAPPED_STORE GEMM blob created
    bool f32x = false, f32x_gemm_ready = false;
    // Q4_K F32X default is device-dependent: the One S (SM 5.1, no dot4
    // intrinsic) is faster on F32X; Series S/X stay on q8_K.
    bool q4k_f32x = false;
    bool repack_q6k = false; // d3d12-repack-q6k.txt: 210B -> 212B aligned blocks
    unsigned shader_model = 0;
    bool f32x_mmv_ready[2] = {false, false};
    bool f32x_gemm_q4k_ready = false;
    bool f32x_mmv_q4k_ready[2] = {false, false};
    unsigned optional_mmv = 0;                // kD3d12OptionalMmv* bits that created
    ComPtr<ID3D12PipelineState> pso_get_rows; // Q6_K
    ComPtr<ID3D12PipelineState> pso_get_rows_q8_0;
    ComPtr<ID3D12PipelineState> pso_get_rows_f32;
    bool get_rows_f32_ready = false;
    ComPtr<ID3D12PipelineState> pso_get_rows_q4k; // Q4_K, guarded DXIL blob
    bool get_rows_q4k_ready = false;
    ComPtr<ID3D12PipelineState> pso_add_bias;    // F32 bias ADD
    ComPtr<ID3D12PipelineState> pso_rope;        // F32 ROPE
    ComPtr<ID3D12PipelineState> pso_rope_vision; // F32 ROPE mode VISION (24)
    ComPtr<ID3D12PipelineState> pso_rope_mrope;  // F32 ROPE modes MROPE (8) / IMROPE (40)
    // A2 elementwise kernels. `elementwise` also means the root signature has
    // the extra t1 SRV; the three `*_ready` flags are per created PSO.
    ComPtr<ID3D12PipelineState> pso_rmsnorm, pso_silu, pso_elem_add, pso_mul, pso_ssm_conv;
    ComPtr<ID3D12PipelineState> pso_softmax, pso_swiglu, pso_fa, pso_softplus, pso_sigmoid,
        pso_scale, pso_fill;
    // half2 probe (elem 26): MODE=0 float and MODE=1 half2 PSOs.
    ComPtr<ID3D12PipelineState> pso_half2_probe_f32, pso_half2_probe_f16;
    // Packed F16 GEMM (elem 28): direct submit_ops selftest only, no
    // production gate/collector. Created in the elementwise block.
    ComPtr<ID3D12PipelineState> pso_gemm_f16packed;
    // Register-fragment F16 GEMM (elem 29): same direct submit_ops selftest
    // only; no LDS operand passing (see the shader).
    ComPtr<ID3D12PipelineState> pso_gemm_f16reg;
    // Geometry 2 packed F16 GEMM (elem 31): 64x128 supertile, W tile filled
    // once per K chunk and reused across both column tiles over LDS half2.
    ComPtr<ID3D12PipelineState> pso_gemm_f16lds2;
    // half2 LDS probe (elem 30): MODE=0 register frags, MODE=1 groupshared
    // half2 frags, MODE=2 groupshared uint + unpack frags. All three PSOs
    // must exist or the half2_ldsprobe case stays absent.
    ComPtr<ID3D12PipelineState> pso_half2_ldsprobe_reg, pso_half2_ldsprobe_ldsh,
        pso_half2_ldsprobe_ldsu;
    // KV/state writes in the graph's submission, opt-in until text is gated.
    ComPtr<ID3D12PipelineState> pso_set_rows, pso_set_rows_q8, pso_set_rows_f32, pso_copy_strided,
        pso_copy_strided3d, pso_copy_strided4d, pso_concat;
    bool kv_ops = false, kv_ops_ready = false, copy3d_ready = false, copy4d_ready = false,
         set_rows_q8_ready = false, set_rows_f32_ready = false;
    ComPtr<ID3D12PipelineState> pso_cpy_f32_f16; // F32 -> F16 cast (tower FA)
    bool cpy_f32_f16_ready = false;
    ComPtr<ID3D12PipelineState> pso_shortconv_fused, pso_shortconv_state;
    bool shortconv_fused = false, shortconv_fused_ready = false;
    bool shortconv_fused_explicit = false;
    ComPtr<ID3D12PipelineState> pso_shortconv_fused_v2;
    bool shortconv_v2 = false, shortconv_v2_ready = false;
    bool shortconv_silu = false;
    // Cumulative matched layers over every prescan; the selftest uses the
    // delta to prove the fused path ran (the unfused chain is also correct).
    std::size_t shortconv_fused_seen = 0;
    std::uint64_t config_gen = 0; // bumped by the per-request knob refresh
    std::size_t ln_affine_seen = 0;
    std::size_t gemm_epi_seen = 0;
    std::size_t norm_scale_seen = 0;
    // Model architecture (from GGUF general.architecture). Used for arch-aware
    // feature gating (e.g., shortconv_fused only for qwen35, lfm2).
    llm_arch model_arch = LLM_ARCH_UNKNOWN;
    // GDN prefill (d3d12-gdn-prefill.txt): chunkwise WY kernel. The U scratch
    // holds one 64x128 delta block per workgroup; admission bounds the
    // workgroup count to the fixed allocation (64 workgroups = 2 MiB).
    ComPtr<ID3D12PipelineState> pso_gdn_prefill;
    ComPtr<ID3D12Resource> gdn_scratch;
    D3D12_GPU_VIRTUAL_ADDRESS gdn_scratch_va = 0;
    bool gdn_prefill = false, gdn_prefill_ready = false;
    ComPtr<ID3D12PipelineState> pso_gdn_prefill_v2;
    bool gdn_prefill_v2 = false, gdn_prefill_v2_ready = false; // d3d12-gdn-v2.txt
    ComPtr<ID3D12PipelineState> pso_gdn_prefill_v3;
    bool gdn_split = false, gdn_prefill_v3_ready = false; // d3d12-gdn-split.txt
    ComPtr<ID3D12PipelineState> pso_gdn_prefill_v4;
    ComPtr<ID3D12PipelineState> pso_gdn_prefill_v4_split;
    bool gdn_prefill_v4_ready = false, gdn_prefill_v4_split_ready = false;
    int gdn_v4 = 0;          // d3d12-gdn-v4.txt: 0 off, 1 v4, 2 v4 split
    bool gdn_decode = false; // d3d12-gdn-decode.txt opt-out: T == 1 via the v2 PSO
    ComPtr<ID3D12PipelineState> pso_gdn_decode_t1;
    bool gdn_decode_t1 = false, gdn_decode_t1_ready = false; // d3d12-gdn-decode-t1.txt
    ComPtr<ID3D12PipelineState> pso_gdn_decode_f16state;
    bool gdn_decode_f16state_ready = false; // d3d12-gdn-state-f16.txt
    ComPtr<ID3D12PipelineState> pso_gdn_decode_f16seed;
    bool gdn_decode_f16seed_ready = false;
    bool gdn_state16 = false; // d3d12-gdn-state-f16.txt opt-in
    // Phase-measurement mask forwarded as fa_c[6] (shader ksnap):
    // 1 = normal (default); bit1 (2) skips the v2 solve -- timing only,
    // results are wrong on purpose. Absent/invalid knob keeps 1.
    std::uint32_t gdn_phase_mask = 1;                            // d3d12-gdn-phase-mask.txt
    int gdn_k_param = -1, gdn_g_param = -1, gdn_beta_param = -1; // t2/t3/t4 root indices
    int gdn_v4_mode(std::uint32_t hv, std::uint32_t nseq, std::uint32_t t) const {
        if (t <= 1u || gdn_v4 <= 0)
            return 0;
        if (gdn_v4 == 2)
            return (gdn_prefill_v4_split_ready && 2ull * hv * nseq <= 64ull) ? 2 : 0;
        return gdn_v4 == 1 && gdn_prefill_v4_ready ? 1 : 0;
    }
    bool flash_attn = false, fa_ready = false;
    bool fa_d128 = true; // d3d12-fa-d128.txt = 0 disables the 3B d=128 FA
    ComPtr<ID3D12PipelineState> pso_fa_d128;
    bool fa_d128_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_d256;
    bool fa_d256 = true; // d3d12-fa-d256.txt = 0 disables the dk=256 FA
    bool fa_d256_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_d256_dec;
    bool fa_d256_dec = true; // d3d12-fa-d256-dec.txt = 0 disables the dk=256 decode FA
    bool fa_d256_dec_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_d256_gdec;
    bool fa_d256_gdec = true; // d3d12-fa-d256-gdec.txt = 0 disables the GQA split decode FA
    bool fa_d256_gdec_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_tower; // vision-tower FA, dk=64 no-mask
    bool fa_tower = true;                     // d3d12-fa-tower.txt = 0 disables (opt-out)
    bool fa_tower_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_tower48; // tower FA QT=48 transposed, dk=64
    bool fa_tower48 = true;                     // d3d12-fa-tower48.txt = 0 disables (opt-out)
    bool fa_tower48_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_tower64; // tower FA QT=32 KV=64 F16 LDS, dk=64
    bool fa_tower64 = false;                    // d3d12-fa-tower64.txt = 1 opts in
    bool fa_tower64_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_tower_v2; // tower FA QT=48 float4-LDS, dk=64
    bool fa_tower_v2 = false;                    // d3d12-fa-tower-v2.txt = 1 opts in
    bool fa_tower_v2_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_tower_v3; // tower FA v3, 4 barriers/step
    bool fa_tower_v3 = false;                    // d3d12-fa-tower-v3.txt = 1 opts in
    bool fa_tower_v3_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_f32; // CLIP encoder, F32 K/V, d=64
    bool fa_f32_ready = false;
    ComPtr<ID3D12PipelineState> pso_fa_q8, pso_fa_d128_q8; // q8_0 KV cache
    bool fa_q8_ready = false, fa_d128_q8_ready = false;
    // Split-K decode FA (F16 KV, N=1): partial buffer + readiness.
    ComPtr<ID3D12Resource> fa_partial;
    D3D12_GPU_VIRTUAL_ADDRESS fa_partial_va = 0;
    bool fa_split = false, fa_split_ready = false;
    bool fa_gqa_vec = false; // d3d12-fa-gqa-vec.txt = 0 keeps scalar-V GQA
    int fa_k_param = -1, fa_v_param = -1, fa_mask_param = -1; // t2/t3/t4 root indices
    bool elementwise = false; // elementwise knob, plus t1 when ssmconv/softmax is on
    // Debug mask for the elementwise kernels, from d3d12-elementwise-mask.txt:
    // bit0 RMS_NORM, bit1 SILU/SOFTPLUS/SIGMOID, bit2 same-shape ADD, bit3 same-shape MUL,
    // bit4 broadcast MUL, bit5 broadcast ADD, bit6 SCALE, bit7 FILL. Default all; a cleared
    // bit keeps that op on CPU. The vision encoder needs both broadcast paths.
    unsigned elem_mask = 0xFFu;
    bool ssmconv = false; // d3d12-ssmconv.txt, independent opt-in
    bool softmax = false; // d3d12-softmax.txt, independent opt-in
    bool swiglu = false;  // d3d12-swiglu.txt, independent opt-in
    int t1_param = -1;    // root parameter index of the optional t1 SRV
    int t2_param = -1;    // root parameter index of the optional t2 SRV (layernorm/FA K)
    bool rmsnorm_ready = false, silu_ready = false, elem_add_ready = false;
    bool softplus_ready = false;       // shares elem_mask bit1 with SiLU
    bool sigmoid_ready = false;        // shares elem_mask bit1 with SiLU/SOFTPLUS
    bool scale_ready = false;          // elem_mask bit6 (SCALE, elem 25)
    bool fill_ready = false;           // elem_mask bit7 (FILL, elem 27)
    bool half2_probe_ready = false;    // both half2 probe PSOs created (elem 26)
    bool gemm_f16packed_ready = false; // packed GEMM PSO created (elem 28)
    bool gemm_f16reg_ready = false;    // register-fragment GEMM PSO created (elem 29)
    bool gemm_f16lds2_ready = false;   // geometry-2 packed GEMM PSO created (elem 31)
    bool half2_ldsprobe_ready = false; // all three ldsprobe PSOs created (elem 30)
    bool mul_ready = false, ssmconv_ready = false, softmax_ready = false;
    bool swiglu_ready = false;
    // d3d12-bias-add.txt = 1: supports_op accepts the bias ADD, so llama.cpp
    // places biases in D3D12_Weights and keeps them in the projection's split.
    bool bias_add = false;
    bool rope = false;
    bool rope_yarn = true;          // d3d12-rope-yarn.txt = 0 keeps YaRN on the CPU
    bool rope_vision_ready = false; // pso_rope_vision created (needs generated DXIL)
    bool rope_mrope_ready = false;  // pso_rope_mrope created (needs generated DXIL)
    // #421 per-dispatch timing (d3d12-dispatch-timing.txt): one timestamp
    // before the first dispatch and one after each, grown on demand.
    // The timestamp heaps/readbacks themselves live in Slot (per slot).
    bool dispatch_timing = false;
    ComPtr<ID3D12Resource> staging;    // weight upload ring (kStagingBytes)
    ComPtr<ID3D12Resource> readback;   // get_tensor on weights (kStagingBytes)
    ComPtr<ID3D12Resource> argmax_out; // GPU greedy argmax result (16 B, UAV)
    D3D12_GPU_VIRTUAL_ADDRESS argmax_out_va = 0;
    // d3d12-gpu-argmax.txt: was a function-local static const (first token
    // froze it); now a backend field so the per-request refresh can flip it.
    // The buffer and PSO are created lazily under mu on first use either way.
    bool gpu_argmax = false;
    // d3d12-getrows-kv.txt opt-out: GET_ROWS may read rows from the D3D12 KV
    // buffer (recurrent cache state) instead of only host/Weights heaps.
    // Tier-S: re-read per request by the knob refresh.
    bool get_rows_kv = true;
    std::uint8_t* staging_ptr = nullptr;
    std::uint8_t* readback_ptr = nullptr;
    // Collector mirror of slots[cur_slot] q8 activations (CPU-written,
    // GPU-read; grows on demand to the largest single input, ~6 MiB for a
    // 512-token ubatch). The resources live in Slot::xq above.
    std::uint8_t* xq_ptr = nullptr;
    std::size_t xq_bytes = 0;
    // High-water mark of per-submission staging `used`; the collector
    // pre-grows xq to it so xq-full flushes disappear after warmup.
    std::size_t xq_peak = 0;
    // Own fence: QueueFence waits without a deadline, which can hang the
    // selftest. This one has the same completion guarantee plus a timeout.
    ComPtr<ID3D12Fence> backend_fence;
    d3d12c::FenceEvent backend_fence_event;
    UINT64 backend_fence_value = 0;
    std::uint64_t fence_timeout_ms = 30000;
    std::string last_error; // "fence timeout" when a submission timed out
    // d3d12-fence-event.txt = 1: wait on the fence event instead of spinning.
    // Same completion guarantee, different CPU cost; a measurement knob only.
    bool fence_spin = true;
    // d3d12-backend-profile.txt = 1: log the derived profile line on take_stats.
    bool profile = false;
    UINT64 ts_freq = 0;
    LUID luid = {};
    double last_gpu_ms = 0.0;
    // Per-backend-lifetime counters, logged when the backend is freed.
    std::uint64_t n_calls = 0;
    std::uint64_t n_dispatches = 0; // MUL_MAT + GET_ROWS + ADD
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
    // #421: activity since the last ggml_d3d12_take_stats(), guarded by mu.
    D3d12PhaseStats phase;
    std::mutex mu;
    bool ok = false;
    std::string error;
};

// Weight upload / readback ring. Mapped for the process lifetime and counted in
// its working set, so it stays small: 64 MiB each put the first GPU-layer
// smoke at 640 MB peak vs 311 MB on the CPU (D2b); 8 MiB costs a few more
// round trips at load only.
constexpr UINT64 kStagingBytes = 8ull << 20;

// Tile width of the F32X GEMM for this column count, or 0 when the per-column
// MMV is the only option. GCN2 balances ~10 columns (1.4 TFLOP/s over
// ~40 GB/s), so 8/16-column tiles keep a 4..63-column verify or short prefill
// memory-bound; the 64-column tile wastes 6x the FMAs there.
int f32x_gemm_cols_for(const Gpu& g, ggml_type wt, std::int64_t ncols) {
    if (!g.f32x)
        return 0;
    if (wt == GGML_TYPE_Q8_0) {
        // SmolVLM LLM / vision Q8_0 F32X: the 34 B block is one K_TILE, so
        // the narrow tile applies to any K % 32 == 0.
        if (!g.vision || ncols < 4)
            return 0;
        const bool n8 = g.f32x_gemm_q80_n8_ready;
        const bool n16 = g.f32x_gemm_q80_n16_ready;
        const bool n32 = g.f32x_gemm_q80_n32_ready;
        const bool n64 = g.f32x_gemm_q80_ready;
        if (ncols <= 8)
            return n8 ? 8 : (n16 ? 16 : (n64 ? 64 : 0));
        if (ncols <= 16)
            return n16 ? 16 : (n64 ? 64 : 0);
        if (ncols <= 32)
            return n32 ? 32 : (n64 ? 64 : 0);
        return n64 ? 64 : 0;
    }
    if (wt != GGML_TYPE_Q4_K && wt != GGML_TYPE_Q6_K)
        return 0;
    if (wt == GGML_TYPE_Q4_K && !g.q4k_f32x)
        return 0;
    if (ncols < 4)
        return 0;
    const bool n8 = wt == GGML_TYPE_Q4_K ? g.f32x_gemm_q4k_n8_ready : g.f32x_gemm_q6k_n8_ready;
    const bool n16 = wt == GGML_TYPE_Q4_K ? g.f32x_gemm_q4k_n16_ready : g.f32x_gemm_q6k_n16_ready;
    const bool n32 = wt == GGML_TYPE_Q4_K ? g.f32x_gemm_q4k_n32_ready : g.f32x_gemm_q6k_n32_ready;
    const bool n64 = wt == GGML_TYPE_Q4_K ? g.f32x_gemm_q4k_ready : g.f32x_gemm_q6k_ready;
    if (ncols <= 8)
        return n8 ? 8 : (n16 ? 16 : (n64 ? 64 : 0));
    if (ncols <= 16)
        return n16 ? 16 : (n64 ? 64 : 0);
    // A 32-column tile keeps 256 threads and turns 17..32 columns into one
    // weight read (the 16-tile needs two); above 32 the 64-col tile wins.
    if (ncols <= 32)
        return n32 ? 32 : (n64 ? 64 : 0);
    return n64 ? 64 : 0;
}

// 177: the q4_k/q6_k ComPtrs are valid right after init and null at every
// dispatch, with the Gpu address and the pso_guard intact. Release is not an
// overwrite, so keep the F32X PSOs in process-lifetime raw pointers and use
// them for the dispatch; the COM object must stay alive regardless of what
// releases the ComPtr copies.
ID3D12PipelineState* create_raw_pso(Gpu& g, const void* blob, std::size_t size) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = g.root.Get();
    pd.CS.pShaderBytecode = blob;
    pd.CS.BytecodeLength = size;
    ID3D12PipelineState* raw = nullptr;
    if (FAILED(g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw))))
        return nullptr;
    return raw;
}

        #ifdef XLLAMA_D3D12_HAS_F32X
// Index: 0 mmv64, 1 mmv128, 2 n8, 3 n16, 4 gemm64, 5 n32, 6 gemm128x64
// (Q4_K only), 7 software-pipelined Q4_K/Q6_K variant, 8 transposed float4
// variant, 9/10 row-major vectorized-LDS variant (float2/float4), 11 Q8_0
// 4x8 64x128 tile, 12 Q6_K vec2 reading 212-byte repacked blocks.
ID3D12PipelineState** raw_f32x_cache(ggml_type type) {
    static ID3D12PipelineState* q4k[14] = {};
    static ID3D12PipelineState* q6k[14] = {};
    static ID3D12PipelineState* q80[14] = {};
    static ID3D12PipelineState* f16[14] = {};
    switch (type) {
    case GGML_TYPE_Q4_K:
        return q4k;
    case GGML_TYPE_Q6_K:
        return q6k;
    case GGML_TYPE_Q8_0:
        return q80;
    default:
        return f16;
    }
}

bool raw_f32x_pso(Gpu& g, ggml_type type, int idx, ID3D12PipelineState** out) {
    ID3D12PipelineState** cache = raw_f32x_cache(type);
    if (cache[idx]) {
        *out = cache[idx];
        return true;
    }
    const void* blob = nullptr;
    std::size_t size = 0;
    if (type == GGML_TYPE_Q4_K) {
        switch (idx) {
        case 0:
            blob = kGgmlD3d12MmvQ4KF32xT64Dxil;
            size = kGgmlD3d12MmvQ4KF32xT64DxilSize;
            break;
        case 1:
            blob = kGgmlD3d12MmvQ4KF32xT128Dxil;
            size = kGgmlD3d12MmvQ4KF32xT128DxilSize;
            break;
        case 2:
            blob = kGgmlD3d12GemmQ4KF32xN8Dxil;
            size = kGgmlD3d12GemmQ4KF32xN8DxilSize;
            break;
        case 3:
            blob = kGgmlD3d12GemmQ4KF32xN16Dxil;
            size = kGgmlD3d12GemmQ4KF32xN16DxilSize;
            break;
        case 5:
            blob = kGgmlD3d12GemmQ4KF32xN32Dxil;
            size = kGgmlD3d12GemmQ4KF32xN32DxilSize;
            break;
        case 6:
            #ifdef XLLAMA_D3D12_HAS_Q4K_R128
            blob = kGgmlD3d12GemmQ4KF32xR128Dxil;
            size = kGgmlD3d12GemmQ4KF32xR128DxilSize;
            break;
            #else
            return false; // no r128 blob: the dispatch keeps the 64-row tile
            #endif
        case 7:
            #ifdef XLLAMA_D3D12_HAS_Q4K_PIPE
            blob = kGgmlD3d12GemmQ4KF32xPipeDxil;
            size = kGgmlD3d12GemmQ4KF32xPipeDxilSize;
            break;
            #else
            return false; // no pipe blob: keep the shipping 64-row PSO
            #endif
        case 8:
            #ifdef XLLAMA_D3D12_HAS_Q4K_F32X_V2
            blob = kGgmlD3d12GemmQ4KF32xV2Dxil;
            size = kGgmlD3d12GemmQ4KF32xV2DxilSize;
            break;
            #else
            return false; // no q4k v2 blob: keep the pipe PSO
            #endif
        case 9:
            #ifdef XLLAMA_D3D12_HAS_Q4K_VEC2
            blob = kGgmlD3d12GemmQ4KF32xVec2Dxil;
            size = kGgmlD3d12GemmQ4KF32xVec2DxilSize;
            break;
            #else
            return false; // no vectorized q4k blob: keep the default PSO
            #endif
        case 10:
            #ifdef XLLAMA_D3D12_HAS_Q4K_VEC4
            blob = kGgmlD3d12GemmQ4KF32xVec4Dxil;
            size = kGgmlD3d12GemmQ4KF32xVec4DxilSize;
            break;
            #else
            return false; // no vectorized q4k blob: keep the default PSO
            #endif
        default:
            blob = kGgmlD3d12GemmQ4KF32xDxil;
            size = kGgmlD3d12GemmQ4KF32xDxilSize;
            break;
        }
    } else if (type == GGML_TYPE_Q6_K) {
            #ifdef XLLAMA_D3D12_HAS_Q6K_F32X
        switch (idx) {
        case 0:
            blob = kGgmlD3d12MmvQ6KF32xT64Dxil;
            size = kGgmlD3d12MmvQ6KF32xT64DxilSize;
            break;
        case 1:
            blob = kGgmlD3d12MmvQ6KF32xT128Dxil;
            size = kGgmlD3d12MmvQ6KF32xT128DxilSize;
            break;
        case 2:
            blob = kGgmlD3d12GemmQ6KF32xN8Dxil;
            size = kGgmlD3d12GemmQ6KF32xN8DxilSize;
            break;
        case 3:
            blob = kGgmlD3d12GemmQ6KF32xN16Dxil;
            size = kGgmlD3d12GemmQ6KF32xN16DxilSize;
            break;
        case 5:
            blob = kGgmlD3d12GemmQ6KF32xN32Dxil;
            size = kGgmlD3d12GemmQ6KF32xN32DxilSize;
            break;
        case 7:
                #ifdef XLLAMA_D3D12_HAS_Q6K_PIPE
            blob = kGgmlD3d12GemmQ6KF32xPipeDxil;
            size = kGgmlD3d12GemmQ6KF32xPipeDxilSize;
            break;
                #else
            return false; // no pipe blob: keep the shipping 64-row PSO
                #endif
        case 8:
                #ifdef XLLAMA_D3D12_HAS_Q6K_F32X_V2
            blob = kGgmlD3d12GemmQ6KF32xV2Dxil;
            size = kGgmlD3d12GemmQ6KF32xV2DxilSize;
            break;
                #else
            return false; // no q6k v2 blob: keep the pipe PSO
                #endif
        case 9:
                #ifdef XLLAMA_D3D12_HAS_Q6K_VEC2
            blob = kGgmlD3d12GemmQ6KF32xVec2Dxil;
            size = kGgmlD3d12GemmQ6KF32xVec2DxilSize;
            break;
                #else
            return false; // no vectorized q6k blob: keep the default PSO
                #endif
        case 10:
                #ifdef XLLAMA_D3D12_HAS_Q6K_VEC4
            blob = kGgmlD3d12GemmQ6KF32xVec4Dxil;
            size = kGgmlD3d12GemmQ6KF32xVec4DxilSize;
            break;
                #else
            return false; // no vectorized q6k blob: keep the default PSO
                #endif
        case 12:
                #ifdef XLLAMA_D3D12_HAS_Q6K_VEC2_A4
            blob = kGgmlD3d12GemmQ6KF32xVec2A4Dxil;
            size = kGgmlD3d12GemmQ6KF32xVec2A4DxilSize;
            break;
                #else
            return false; // no aligned q6k blob: keep the vec2 PSO
                #endif
        default:
            blob = kGgmlD3d12GemmQ6KF32xDxil;
            size = kGgmlD3d12GemmQ6KF32xDxilSize;
            break;
        }
            #else
        return false;
            #endif
    } else if (type == GGML_TYPE_Q8_0) {
            #ifdef XLLAMA_D3D12_HAS_VISION_MM
        switch (idx) {
        case 0:
            blob = kGgmlD3d12MmvQ80T64Dxil;
            size = kGgmlD3d12MmvQ80T64DxilSize;
            break;
        case 1:
            blob = kGgmlD3d12MmvQ80T128Dxil;
            size = kGgmlD3d12MmvQ80T128DxilSize;
            break;
        case 2:
                #ifdef XLLAMA_D3D12_HAS_Q80_NARROW
            blob = kGgmlD3d12GemmQ8_0F32xN8Dxil;
            size = kGgmlD3d12GemmQ8_0F32xN8DxilSize;
            break;
                #else
            return false;
                #endif
        case 3:
                #ifdef XLLAMA_D3D12_HAS_Q80_NARROW
            blob = kGgmlD3d12GemmQ8_0F32xN16Dxil;
            size = kGgmlD3d12GemmQ8_0F32xN16DxilSize;
            break;
                #else
            return false;
                #endif
        case 5:
                #ifdef XLLAMA_D3D12_HAS_Q80_NARROW
            blob = kGgmlD3d12GemmQ8_0F32xN32Dxil;
            size = kGgmlD3d12GemmQ8_0F32xN32DxilSize;
            break;
                #else
            return false;
                #endif
        case 9:
                #ifdef XLLAMA_D3D12_HAS_Q80_VEC2
            blob = kGgmlD3d12GemmQ80Vec2Dxil;
            size = kGgmlD3d12GemmQ80Vec2DxilSize;
            break;
                #else
            return false;
                #endif
        case 10:
                #ifdef XLLAMA_D3D12_HAS_Q80_VEC4
            blob = kGgmlD3d12GemmQ80Vec4Dxil;
            size = kGgmlD3d12GemmQ80Vec4DxilSize;
            break;
                #else
            return false;
                #endif
        case 11:
                #ifdef XLLAMA_D3D12_HAS_Q80_VEC4X8
            blob = kGgmlD3d12GemmQ80Vec4x8Dxil;
            size = kGgmlD3d12GemmQ80Vec4x8DxilSize;
            break;
                #else
            return false;
                #endif
        case 12:
                #ifdef XLLAMA_D3D12_HAS_Q80_H2
            blob = kGgmlD3d12GemmQ80H2Dxil;
            size = kGgmlD3d12GemmQ80H2DxilSize;
            break;
                #else
            return false;
                #endif
        case 13:
                #ifdef XLLAMA_D3D12_HAS_Q80_VECF16
            blob = kGgmlD3d12GemmQ80VecF16Dxil;
            size = kGgmlD3d12GemmQ80VecF16DxilSize;
            break;
                #else
            return false;
                #endif
        default:
            blob = kGgmlD3d12GemmQ80Dxil;
            size = kGgmlD3d12GemmQ80DxilSize;
            break;
        }
            #else
        return false;
            #endif
    } else {
            #ifdef XLLAMA_D3D12_HAS_VISION_MM
        switch (idx) {
        case 0:
            blob = kGgmlD3d12MmvF16T64Dxil;
            size = kGgmlD3d12MmvF16T64DxilSize;
            break;
        case 1:
            blob = kGgmlD3d12MmvF16T128Dxil;
            size = kGgmlD3d12MmvF16T128DxilSize;
            break;
        default:
            blob = kGgmlD3d12GemmF16Dxil;
            size = kGgmlD3d12GemmF16DxilSize;
            break;
        }
            #else
        return false;
            #endif
    }
    ID3D12PipelineState* raw = create_raw_pso(g, blob, size);
    if (!raw)
        return false;
    cache[idx] = raw; // process lifetime; the dispatch owns the only reference
    *out = raw;
    return true;
}
        #endif

// SWAPPED_STORE variant of the F16 GEMM (ggml_conv_2d operand order). The
// normal F16 GEMM stores Y[col*y_stride+row]; the swapped result is laid out
// [patches, OC], so this stores Y[row*y_stride+col] (see the shader).
bool raw_f32x_swapped_pso(Gpu& g, ID3D12PipelineState** out) {
    static ID3D12PipelineState* f16_swapped = nullptr;
    if (f16_swapped) {
        *out = f16_swapped;
        return true;
    }
        #ifdef XLLAMA_D3D12_HAS_F16_SWAPPED
    ID3D12PipelineState* raw =
        create_raw_pso(g, kGgmlD3d12GemmF16SwappedDxil, kGgmlD3d12GemmF16SwappedDxilSize);
    if (!raw)
        return false;
    f16_swapped = raw; // process lifetime, like raw_f32x_cache
    *out = raw;
    return true;
        #else
    (void)g;
    (void)out;
    return false;
        #endif
}

int f32x_gemm_cols(const Gpu& g, const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0])
        return 0;
    const ggml_tensor* w = node->src[0];
    // Q8_0 blocks are 32 elements, Q4_K/Q6_K chunks are 256.
    const std::int64_t unit = w->type == GGML_TYPE_Q8_0 ? 32 : kD3d12Chunk;
    if (w->ne[0] % unit != 0)
        return 0;
    return f32x_gemm_cols_for(g, w->type, node->ne[1]);
}

// Q4_0 F32X reads raw F32 activations; the chosen kernel must exist before
// the graph collector skips q8 quantization for a matmul.
bool f32x_available(const Gpu& g, const ggml_tensor* node) {
    if (!g.f32x || node->op != GGML_OP_MUL_MAT || !node->src[0])
        return false;
    const ggml_type wt = node->src[0]->type;
    if (wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_F16) {
        if (!g.vision)
            return false;
        const std::uint32_t kv = static_cast<std::uint32_t>(node->src[0]->ne[0]);
        if (wt == GGML_TYPE_Q8_0 ? (kv % 32 != 0) : (kv % 16 != 0))
            return false;
        if (wt == GGML_TYPE_Q8_0 && node->ne[1] >= 4)
            return f32x_gemm_cols(g, node) != 0;
        if (node->ne[1] >= kD3d12GemmTile)
            return wt == GGML_TYPE_Q8_0 ? g.f32x_gemm_q80_ready : g.f32x_gemm_f16_ready;
        const int wide_v = d3d12_mm_threads(kv) == kD3d12MmvThreadsLong ? 1 : 0;
        return wt == GGML_TYPE_Q8_0 ? g.f32x_mmv_q80_ready[wide_v] : g.f32x_mmv_f16_ready[wide_v];
    }
    if (wt == GGML_TYPE_Q6_K) {
        const std::uint32_t k6 = static_cast<std::uint32_t>(node->src[0]->ne[0]);
        if (!g.f32x || k6 % kD3d12Chunk != 0)
            return false;
        // The tiled Q6_K GEMM clamps the X column and guards the output, so
        // it reuses each 210 B block for 4..63 columns as well as >=64.
        if (node->ne[1] >= 4)
            return f32x_gemm_cols(g, node) != 0;
        const int wide6 = d3d12_mm_threads(k6) == kD3d12MmvThreadsLong ? 1 : 0;
        return g.f32x_mmv_q6k_ready[wide6];
    }
    if (wt != GGML_TYPE_Q4_0 && wt != GGML_TYPE_Q4_K)
        return false;
    const bool q4k = wt == GGML_TYPE_Q4_K;
    if (q4k && !g.q4k_f32x)
        return false; // q8_K is the faster Q4_K path; F32X is opt-in
    const std::uint32_t k = static_cast<std::uint32_t>(node->src[0]->ne[0]);
    // The q4_K shaders walk 256-element chunks (c[6]=K/256); a K that is not a
    // multiple would silently drop the tail. The mm gate already rejects it,
    // but keep the F32X choice honest if that gate ever loosens.
    if (q4k && k % kD3d12Chunk != 0)
        return false;
    // The tiled Q4_K GEMM clamps the X column and guards the output, so it
    // already handles 4..63 columns safely while reusing each weight block.
    if (q4k && node->ne[1] >= 4)
        return f32x_gemm_cols(g, node) != 0;
    if (node->ne[1] >= kD3d12GemmTile)
        return g.f32x_gemm_ready;
    const int wide = d3d12_mm_threads(k) == kD3d12MmvThreadsLong ? 1 : 0;
    return q4k ? g.f32x_mmv_q4k_ready[wide] : g.f32x_mmv_ready[wide];
}

bool f32x_gemm(const Gpu& g, const ggml_tensor* node) {
    const ggml_type wt = node->src[0] ? node->src[0]->type : GGML_TYPE_COUNT;
    if (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q6_K || wt == GGML_TYPE_Q8_0)
        return f32x_gemm_cols(g, node) != 0;
    // Q4_0 / F16 have only the 64-column GEMM (no narrow variant).
    return f32x_available(g, node) && node->ne[1] >= kD3d12GemmTile;
}

// Batched F32 x F32 GEMM for the CLIP attention. W [K,N,H], X [K,M,H] and a
// contiguous Y [N,M,H]; H lives in gid.z. The q/k views are strided, so the
// strides are part of the contract. H > 1 keeps the shader away from plain 2D
// projections (H == 1) that the regular matmul path handles better.
extern ggml_backend_buffer_type kHostBuft;
extern ggml_backend_buffer_type kWeightsBuft;

// ggml_conv_2d emits mul_mat(im2col, kernel): the F32 activation is src[0]
// ([K, patches]) and the F16 kernel is src[1] ([K, OC]); the result is
// [patches, OC]. Only the tiled GEMM is wired up (patches >= 64, the
// production shape); a swapped MMV variant does not exist yet, so smaller
// cases keep the CPU fallback (patch 0014 makes that path schedulable).
bool f32x_swapped_shape_ok(const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1])
        return false;
    const ggml_tensor* a = node->src[0]; // activation
    const ggml_tensor* w = node->src[1]; // kernel weight
    return a->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F16 && node->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(w) && ggml_is_contiguous(node) &&
           a->ne[0] == w->ne[0] && a->ne[0] % 16 == 0 && a->ne[1] >= kD3d12GemmTile &&
           a->ne[2] == 1 && a->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 &&
           node->ne[0] == a->ne[1] && node->ne[1] == w->ne[1] && node->ne[2] == 1 &&
           node->ne[3] == 1;
}

bool f32x_swapped_available(const Gpu& g, const ggml_tensor* node) {
    return g.f32x && g.vision && g.f32x_gemm_f16_swapped_ready && f32x_swapped_shape_ok(node);
}

bool attn_f32_shape_ok(const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1])
        return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32)
        return false;
    const std::int64_t K = w->ne[0], N = w->ne[1], M = x->ne[1], H = w->ne[2];
    // K%32 uses the fast no-tail path; K%4 (d_head=72, overview 1008) uses the
    // shader's zero-filled tail guard.
    if (K <= 0 || K % 4 != 0 || N <= 0 || M <= 0 || H <= 1 || H > 64)
        return false;
    if (x->ne[0] != K || x->ne[2] != H || w->ne[3] != 1 || x->ne[3] != 1)
        return false;
    if (w->nb[0] != sizeof(float) || w->nb[1] == 0 || w->nb[2] == 0 ||
        w->nb[1] % sizeof(float) != 0 || w->nb[2] % sizeof(float) != 0 ||
        x->nb[0] != sizeof(float) || x->nb[1] == 0 || x->nb[2] == 0 ||
        x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0)
        return false;
    if (node->ne[0] != N || node->ne[1] != M || node->ne[2] != H || node->ne[3] != 1 ||
        !ggml_is_contiguous(node) || node->nb[1] != N * 4 || node->nb[2] != N * M * 4)
        return false;
    return (N + 63) / 64 <= 65535 && (M + 63) / 64 <= 65535 && H <= 65535;
}

// supports_op runs before the scheduler allocates the tensors, so the shape
// check must accept null buffers. At compute time the operands are views whose
// buffer is the base allocation; tensor_va only works for the two buffer
// types, never for a CPU host buffer.
bool attn_f32_available(const Gpu& g, const ggml_tensor* node) {
    if (!g.vision || g.vision_attn_cpu || !g.attn_f32_ready || !attn_f32_shape_ok(node))
        return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    // W is a root SRV (t0). X is bound as UAV u1 and Y as UAV u0, so both must
    // live in D3D12_Host: D3D12_Weights is created without ALLOW_UNORDERED_ACCESS.
    const bool w_ok =
        w->buffer && (w->buffer->buft == &kHostBuft || w->buffer->buft == &kWeightsBuft);
    const bool x_ok = x->buffer && x->buffer->buft == &kHostBuft;
    const bool y_ok = node->buffer && node->buffer->buft == &kHostBuft;
    return w_ok && x_ok && y_ok;
}

// `with_rope` adds u2 (ROPE table), `with_t1` adds an SRV in t1 (elementwise
// ADD / FA Q), `with_fa` adds SRVs t2/t3/t4 for K/V/mask. With no knobs the
// signature is the original four-parameter one the other kernels were built on.
ComPtr<ID3D12RootSignature> make_root_sig(ID3D12Device* device, bool with_rope, bool with_t1,
                                          bool with_fa, std::string* err) {
    D3D12_ROOT_PARAMETER p[9] = {};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants.ShaderRegister = 0;
    p[0].Constants.Num32BitValues = 16;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; // t0 weights
    p[1].Descriptor.ShaderRegister = 0;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u0 output
    p[2].Descriptor.ShaderRegister = 0;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u1 activations
    p[3].Descriptor.ShaderRegister = 1;
    int nparams = 4;
    if (with_rope) {
        p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // u2 ROPE cos/sin table
        p[4].Descriptor.ShaderRegister = 2;
        ++nparams;
    }
    if (with_t1) {
        p[nparams].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; // t1 elementwise ADD / FA Q
        p[nparams].Descriptor.ShaderRegister = 1;
        ++nparams;
        // t2 is the layernorm bias (flags=0 today, but fxc may still load it)
        // and the FA K tensor. It must exist even without FA, or the layernorm
        // PSO fails with E_INVALIDARG.
        p[nparams].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        p[nparams].Descriptor.ShaderRegister = 2;
        ++nparams;
    }
    if (with_fa) {
        for (UINT reg = 3; reg <= 4; ++reg) {
            p[nparams].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            p[nparams].Descriptor.ShaderRegister = reg; // t3 V, t4 mask
            ++nparams;
        }
    }
    for (int i = 0; i < nparams; ++i)
        p[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = static_cast<UINT>(nparams);
    desc.pParameters = p;
    auto serialize = d3d12_dyn::SerializeRootSignature();
    if (!serialize) {
        *err = "D3D12SerializeRootSignature not available";
        return {};
    }
    ComPtr<ID3DBlob> sig, blob_err;
    HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &blob_err);
    if (FAILED(hr)) {
        *err = d3d12c::hr_message("D3D12SerializeRootSignature", hr);
        return {};
    }
    ComPtr<ID3D12RootSignature> root;
    hr = device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(),
                                     IID_PPV_ARGS(&root));
    if (FAILED(hr)) {
        *err = d3d12c::hr_message("CreateRootSignature", hr);
        return {};
    }
    return root;
}

bool init_gpu(Gpu& g) {
    std::string& err = g.error;
    if (d3d12_flag_enabled(read_local_text("d3d12-sched-debug.txt"))) {
        // Must be set before llama.cpp creates its first graph/context.
        _putenv_s("GGML_SCHED_DEBUG", "2");
        log_output("[xllama] d3d12: scheduler debug on\n");
    }
    if (d3d12_flag_enabled(read_local_text("d3d12-h20-timing.txt"))) {
        // Read once by the (future) h20 ubatch/sched timers in llama.cpp;
        // must be set before the first graph, same as GGML_SCHED_DEBUG.
        _putenv_s("XLLAMA_H20_TIMING", "1");
        log_output("[xllama] d3d12: h20_timing=1\n");
    }
    if (d3d12_flag_enabled(read_local_text("d3d12-clip-graph-cache.txt"))) {
        // Read once by clip_encode (patch 0017) on the first tower encode;
        // must be set before the first graph, same as GGML_SCHED_DEBUG.
        _putenv_s("XLLAMA_CLIP_GRAPH_CACHE", "1");
        log_output("[xllama] d3d12: clip_graph_cache=1\n");
    }
    g.device = d3d12c::create_device(&err);
    if (!g.device)
        return false;
    {
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {};
        sm.HighestShaderModel = D3D_SHADER_MODEL_6_0;
        if (SUCCEEDED(g.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
            char buf[64];
            snprintf(buf, sizeof(buf), "[xllama] d3d12: max shader model 0x%04X\n",
                     static_cast<unsigned>(sm.HighestShaderModel));
            log_output(buf);
            g.shader_model = static_cast<unsigned>(sm.HighestShaderModel);
        } else {
            log_output("[xllama] d3d12: shader model query failed\n");
        }
        D3D12_FEATURE_DATA_D3D12_OPTIONS opts = {};
        if (SUCCEEDED(
                g.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts)))) {
            char buf[160];
            snprintf(buf, sizeof(buf), "[xllama] d3d12: binding_tier=%u tiled=%u rovs=%u uma=%u\n",
                     static_cast<unsigned>(opts.ResourceBindingTier),
                     static_cast<unsigned>(opts.TiledResourcesTier),
                     static_cast<unsigned>(opts.ROVsSupported),
                     static_cast<unsigned>(opts.ResourceHeapTier));
            log_output(buf);
        }
    }
    D3D12_FEATURE_DATA_ARCHITECTURE1 arch = {};
    if (FAILED(g.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch, sizeof(arch))) ||
        !arch.CacheCoherentUMA) {
        // D3D12_Host relies on a CPU-cached GPU-visible heap (D1: cc_uma=1 on Series S).
        err = "adapter is not cache-coherent UMA";
        return false;
    }
    g.luid = g.device->GetAdapterLuid();
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    HRESULT hr = g.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&g.queue));
    if (FAILED(hr)) {
        err = d3d12c::hr_message("CreateCommandQueue", hr);
        return false;
    }
    // Opt-out (default on). Exact "0" content restores the synchronous
    // slot-0 path.
    {
        const std::string async_knob = read_local_text("d3d12-async-submit.txt");
        const auto async_first = async_knob.find_first_not_of(" \t\r\n");
        g.async_submit =
            !(async_first != std::string::npos && async_knob[async_first] == '0' &&
              async_knob.find_first_not_of(" \t\r\n", async_first + 1) == std::string::npos);
    }
    for (int i = 0; i < 2; ++i) {
        hr = g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                              IID_PPV_ARGS(&g.slots[i].alloc));
        if (SUCCEEDED(hr))
            hr = g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                             g.slots[i].alloc.Get(), nullptr,
                                             IID_PPV_ARGS(&g.slots[i].cl));
        if (FAILED(hr)) {
            if (i == 0) {
                err = d3d12c::hr_message("CreateCommandList", hr);
                return false;
            }
            // Slot 1 is best-effort: ring falls back to the synchronous slot 0.
            log_output("[xllama] d3d12: async slot 1 unavailable, async submit disabled\n");
            g.async_submit = false;
            break;
        }
        g.slots[i].cl->Close();
    }
    if (FAILED(g.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.backend_fence)))) {
        err = "CreateFence failed for the backend";
        return false;
    }
    g.backend_fence_event.h = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!g.backend_fence_event.h) {
        err = "CreateEventW failed for the backend fence";
        return false;
    }
    g.fence_timeout_ms = parse_fence_timeout_ms(read_local_text("d3d12-fence-timeout-ms.txt"));
    g.rope = d3d12_flag_enabled(read_local_text("d3d12-rope.txt"));
    {
        const std::string yarn_knob = read_local_text("d3d12-rope-yarn.txt");
        g.rope_yarn = yarn_knob.empty() || d3d12_flag_enabled(yarn_knob);
    }
        #ifdef XLLAMA_D3D12_HAS_FA
    g.flash_attn = d3d12_flash_attn_enabled();
    g.fa_split = d3d12_flag_enabled(read_local_text("d3d12-fa-splitk.txt"));
    {
        const std::string fa128_knob = read_local_text("d3d12-fa-d128.txt");
        g.fa_d128 = fa128_knob.empty() || d3d12_flag_enabled(fa128_knob);
    }
    {
        const std::string fa256_knob = read_local_text("d3d12-fa-d256.txt");
        g.fa_d256 = fa256_knob.empty() || d3d12_flag_enabled(fa256_knob);
    }
    {
        const std::string fa256dec_knob = read_local_text("d3d12-fa-d256-dec.txt");
        g.fa_d256_dec = fa256dec_knob.empty() || d3d12_flag_enabled(fa256dec_knob);
    }
    {
        const std::string fa256gdec_knob = read_local_text("d3d12-fa-d256-gdec.txt");
        g.fa_d256_gdec = fa256gdec_knob.empty() || d3d12_flag_enabled(fa256gdec_knob);
    }
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER
    {
        // Opt-out (default on): exact "0" content falls back to the generic
        // dk64 FA kernel.
        {
            const std::string fa_tower_knob = read_local_text("d3d12-fa-tower.txt");
            const auto fa_first = fa_tower_knob.find_first_not_of(" \t\r\n");
            g.fa_tower =
                !(fa_first != std::string::npos && fa_tower_knob[fa_first] == '0' &&
                  fa_tower_knob.find_first_not_of(" \t\r\n", fa_first + 1) == std::string::npos);
        }
    }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER48
    {
        // Opt-out (default on): tower48 (QT=48, transposed dispatch).
        // Exact "0" content falls back to tower32; planner precedence
        // unchanged.
        {
            const std::string t48_knob = read_local_text("d3d12-fa-tower48.txt");
            const auto t48_first = t48_knob.find_first_not_of(" \t\r\n");
            g.fa_tower48 =
                !(t48_first != std::string::npos && t48_knob[t48_first] == '0' &&
                  t48_knob.find_first_not_of(" \t\r\n", t48_first + 1) == std::string::npos);
        }
    }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER64
    {
        // tower64/v3 stay opt-in. tower_v2 (QT=48 float4-LDS, dk=64) measured
        // faster than tower48 on the One S tower, so it is default-on with
        // exact "0" as the opt-out.
        g.fa_tower64 = d3d12_flag_enabled(read_local_text("d3d12-fa-tower64.txt"));
        {
            const std::string t2_knob = read_local_text("d3d12-fa-tower-v2.txt");
            const auto t2_first = t2_knob.find_first_not_of(" \t\r\n");
            g.fa_tower_v2 =
                !(t2_first != std::string::npos && t2_knob[t2_first] == '0' &&
                  t2_knob.find_first_not_of(" \t\r\n", t2_first + 1) == std::string::npos);
        }
        g.fa_tower_v3 = d3d12_flag_enabled(read_local_text("d3d12-fa-tower-v3.txt"));
    }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_GQA_VEC
    {
        const std::string vec_knob = read_local_text("d3d12-fa-gqa-vec.txt");
        g.fa_gqa_vec = vec_knob.empty() || d3d12_flag_enabled(vec_knob);
    }
            #endif
        #endif
    // Opt-out knobs: absent/empty/"1" = on, exact "0" content = off.
    const auto knob_opt_out = [](const char* name) {
        const std::string raw = read_local_text(name);
        const auto first = raw.find_first_not_of(" \t\r\n");
        return first != std::string::npos && raw[first] == '0' &&
               raw.find_first_not_of(" \t\r\n", first + 1) == std::string::npos;
    };
        #ifdef XLLAMA_D3D12_HAS_KV_OPS
    g.kv_ops = d3d12_flag_enabled(read_local_text("d3d12-kv-ops.txt"));
        #endif
        #ifdef XLLAMA_D3D12_HAS_SHORTCONV_FUSED
    // Default on for qwen35/qwen35moe; other architectures keep the explicit
    // opt-in. Exact "0" opts out.
    g.shortconv_fused_explicit = d3d12_flag_enabled(read_local_text("d3d12-shortconv-fused.txt"));
    g.shortconv_fused = !knob_opt_out("d3d12-shortconv-fused.txt");
    g.shortconv_v2 = !knob_opt_out("d3d12-shortconv-v2.txt");
    g.shortconv_silu = !knob_opt_out("d3d12-shortconv-silu.txt");
        #endif
        #ifdef XLLAMA_D3D12_HAS_ELEM
    g.elementwise = d3d12_flag_enabled(read_local_text("d3d12-elementwise.txt"));
    {
        const std::string raw = read_local_text("d3d12-elementwise-mask.txt");
        if (!raw.empty()) {
            char* end = nullptr;
            const long v = std::strtol(raw.c_str(), &end, 0);
            if (end && end != raw.c_str() && v >= 0)
                g.elem_mask = static_cast<unsigned>(v) & 0xFFu;
        }
    }
    g.ssmconv = d3d12_flag_enabled(read_local_text("d3d12-ssmconv.txt"));
    g.softmax = d3d12_flag_enabled(read_local_text("d3d12-softmax.txt"));
    g.swiglu = d3d12_flag_enabled(read_local_text("d3d12-swiglu.txt"));
        #endif
        #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL
    g.gdn_prefill = !knob_opt_out("d3d12-gdn-prefill.txt");
        #endif
        #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL_V2
    // The v2 knob implies the feature (the root-signature shaping below keys
    // on gdn_prefill); dispatch picks the v2 PSO only when it is ready.
    g.gdn_prefill_v2 = !knob_opt_out("d3d12-gdn-v2.txt");
    if (g.gdn_prefill_v2)
        g.gdn_prefill = true;
        #endif
    // T == 1 decode through the v2 chunkwise PSO (the gate additionally
    // requires gdn_prefill_v2_ready; "0" keeps decode on the CPU).
    g.gdn_decode = !knob_opt_out("d3d12-gdn-decode.txt");
    g.gdn_decode_t1 = !knob_opt_out("d3d12-gdn-decode-t1.txt");
        #ifndef XLLAMA_D3D12_HAS_GDN_DECODE_T1
    g.gdn_decode_t1 = false;
        #endif
    g.gdn_state16 = d3d12_flag_enabled(read_local_text("d3d12-gdn-state-f16.txt"));
        #ifndef XLLAMA_D3D12_HAS_GDN_DECODE_F16STATE
    g.gdn_state16 = false;
        #endif
    g.gdn_split = d3d12_flag_enabled(read_local_text("d3d12-gdn-split.txt"));
    g.gdn_v4 = read_local_int_in("d3d12-gdn-v4.txt", 2, 0, 2);
    {
        // 0..3 accepted (bit1 = skip-solve measurement); anything else
        // (absent, garbage, out of range) keeps the normal mask 1.
        const std::string raw = read_local_text("d3d12-gdn-phase-mask.txt");
        if (!raw.empty()) {
            char* end = nullptr;
            const long v = std::strtol(raw.c_str(), &end, 0);
            if (end && end != raw.c_str() && v >= 0 && v <= 63)
                g.gdn_phase_mask = static_cast<std::uint32_t>(v);
        }
    }
    g.vision = d3d12_flag_enabled(read_local_text("d3d12-vision.txt"));
    g.gemm_v2 = !knob_opt_out("d3d12-gemm-v2.txt");
    // Init-only: the supertile PSO is created during backend initialization.
    g.gemm_q8super = d3d12_flag_enabled(read_local_text("d3d12-gemm-q8super.txt"));
    // Q4_K 128x64 GEMM tile: opt-in via d3d12-gemm-tile128.txt = 1, gated by
    // d3d12_gemm_q4k_tile128() per shape.
    g.gemm_tile128 = d3d12_flag_enabled(read_local_text("d3d12-gemm-tile128.txt"));
    // Software-pipelined Q4_K/Q6_K GEMM is default-on on SM 5.1 (One S); exact
    // "0" opts out. Other shader models keep it opt-in.
    g.gemm_pipe = g.shader_model == 0x51
                      ? !knob_opt_out("d3d12-gemm-pipe.txt")
                      : d3d12_flag_enabled(read_local_text("d3d12-gemm-pipe.txt"));
    g.gemm_f32x_v2 = d3d12_flag_enabled(read_local_text("d3d12-gemm-f32x-v2.txt"));
    g_mmv_wide_force = d3d12_flag_enabled(read_local_text("d3d12-mmv-wide.txt"));
    g.gemm_vec = read_local_int_in("d3d12-gemm-vec.txt", 2, 0, 4);
    if (g.gemm_vec != 2 && g.gemm_vec != 4)
        g.gemm_vec = 0;
    g.gemm_tile4x8 = d3d12_flag_enabled(read_local_text("d3d12-gemm-tile4x8.txt"));
    g.gemm_q80_h2 = d3d12_flag_enabled(read_local_text("d3d12-gemm-q80-h2.txt"));
    g.gemm_f16mirror = !knob_opt_out("d3d12-gemm-f16mirror.txt");
    g.gemm_epilogue = !knob_opt_out("d3d12-gemm-epilogue.txt");
    g.gemm_q8_v2 = d3d12_flag_enabled(read_local_text("d3d12-gemm-q8-v2.txt"));
    g.ln_affine = !knob_opt_out("d3d12-ln-affine.txt");
    g.plan_cache = !knob_opt_out("d3d12-plan-cache.txt");
    g.attn_noflush = d3d12_flag_enabled(read_local_text("d3d12-attn-noflush.txt"));
    g.vision_norm_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-norm-cpu.txt"));
    g.vision_attn_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-attn-cpu.txt"));
    g.vision_im2col_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-im2col-cpu.txt"));
    g.vision_gelu_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-gelu-cpu.txt"));
    g.vision_oplog = !read_local_text("d3d12-vision-oplog.txt").empty();
    g.vision_submit_each = !read_local_text("d3d12-vision-submit-each.txt").empty();
    g.upscale_v2 = !knob_opt_out("d3d12-upscale-v2.txt");
    g.gelu_vec4 = d3d12_flag_enabled(read_local_text("d3d12-elem-vec4.txt"));
    {
        const std::string raw = read_local_text("d3d12-vision-max-ops.txt");
        if (!raw.empty()) {
            char* end = nullptr;
            const long v = std::strtol(raw.c_str(), &end, 10);
            // 0 disables the per-submit cut (submit_ops checks > 0); the old
            // v > 0 silently kept the default 6 and sliced every graph.
            if (end && end != raw.c_str() && v >= 0 && v <= 4096)
                g.vision_max_ops = static_cast<int>(v);
        }
    }
    // Debug instrumentation reads staging/outputs right after a submission,
    // so it forces the synchronous ring.
    g.async_ring =
        (g.async_submit && !g.vision_oplog && !g.vision_submit_each && g.slots[1].cl) ? 2 : 1;
    log_output(std::string("[xllama] d3d12: async_submit=") + (g.async_submit ? "1" : "0") +
               " async_ring=" + std::to_string(g.async_ring) + "\n");
    const bool need_t1 = g.elementwise || g.ssmconv || g.softmax || g.swiglu || g.flash_attn ||
                         g.kv_ops || g.vision || g.gdn_prefill;
    // The GDN prefill shader binds its U scratch at u2, the slot with_rope
    // adds; without ROPE the t1 index arithmetic below must still see it.
    const bool root_u2 = g.rope || g.gdn_prefill;
    g.root = make_root_sig(g.device.Get(), root_u2, need_t1, g.flash_attn || g.gdn_prefill, &err);
    if (!g.root && need_t1) {
        // Lose the optional SRVs before losing the backend altogether.
        log_output("[xllama] d3d12: elementwise/FA signature unavailable: " + err + "\n");
        g.elementwise = false;
        g.ssmconv = false;
        g.softmax = false;
        g.flash_attn = false;
        g.kv_ops = false;
        g.gdn_prefill = false;
        g.gdn_prefill_v2 = false;
        g.gdn_decode = false;
        err.clear();
        g.root = make_root_sig(g.device.Get(), g.rope, false, false, &err);
    }
    if (!g.root && g.rope) {
        log_output("[xllama] d3d12: ROPE unavailable: " + err + "\n");
        g.rope = false;
        err.clear();
        g.root = make_root_sig(g.device.Get(), false, false, false, &err);
    }
    if (!g.root)
        return false;
    if (g.elementwise || g.ssmconv || g.softmax || g.swiglu || g.flash_attn || g.kv_ops ||
        g.vision || g.gdn_prefill) {
        g.t1_param = (g.rope || g.gdn_prefill) ? 5 : 4;
        g.t2_param = g.t1_param + 1;
        if (g.gdn_prefill) {
            // Shader registers: t0=q (generic binding), t1=k, t2=v, t3=g,
            // t4=beta. These are the root-parameter indices of t1/t3/t4; t2
            // is g.t2_param, set above.
            g.gdn_k_param = g.t1_param;
            g.gdn_g_param = g.t1_param + 2;
            g.gdn_beta_param = g.t1_param + 3;
        }
        if (g.flash_attn) {
            g.fa_k_param = g.t2_param;
            g.fa_v_param = g.t1_param + 2;
            g.fa_mask_param = g.t1_param + 3;
        }
    }
    const void* blobs[kPsoCount][2] = {{kGgmlD3d12MmvQ40T64Dxil, kGgmlD3d12MmvQ40T128Dxil},
                                       {kGgmlD3d12MmvQ4KT64Dxil, kGgmlD3d12MmvQ4KT128Dxil},
                                       {kGgmlD3d12MmvQ6KT64Dxil, kGgmlD3d12MmvQ6KT128Dxil},
                                       {kGgmlD3d12MmvQ5KT64Dxil, kGgmlD3d12MmvQ5KT128Dxil},
                                       {kGgmlD3d12MmvIq4XsT64Dxil, kGgmlD3d12MmvIq4XsT128Dxil},
                                       {kGgmlD3d12MmvIq3XxsT64Dxil, kGgmlD3d12MmvIq3XxsT128Dxil}};
    const size_t sizes[kPsoCount][2] = {
        {kGgmlD3d12MmvQ40T64DxilSize, kGgmlD3d12MmvQ40T128DxilSize},
        {kGgmlD3d12MmvQ4KT64DxilSize, kGgmlD3d12MmvQ4KT128DxilSize},
        {kGgmlD3d12MmvQ6KT64DxilSize, kGgmlD3d12MmvQ6KT128DxilSize},
        {kGgmlD3d12MmvQ5KT64DxilSize, kGgmlD3d12MmvQ5KT128DxilSize},
        {kGgmlD3d12MmvIq4XsT64DxilSize, kGgmlD3d12MmvIq4XsT128DxilSize},
        {kGgmlD3d12MmvIq3XxsT64DxilSize, kGgmlD3d12MmvIq3XxsT128DxilSize}};
    const char* pso_names[kPsoCount] = {"q4_0", "q4_k", "q6_k", "q5_k", "iq4_xs", "iq3_xxs"};
    g.optional_mmv = 0;
    for (int i = 0; i < kPsoCount; ++i) {
        bool both = true;
        for (int wd = 0; wd < 2; ++wd) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blobs[i][wd];
            pd.CS.BytecodeLength = sizes[i][wd];
            hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso[i][wd]));
            if (FAILED(hr)) {
                if (i < kPsoRequiredCount) {
                    log_output("[xllama] d3d12: required PSO " + std::string(pso_names[i]) +
                               (wd ? " t128" : " t64") + " failed: " +
                               d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
                    err = d3d12c::hr_message("CreateComputePipelineState", hr);
                    return false;
                }
                log_output("[xllama] d3d12: optional " + std::string(pso_names[i]) +
                           (wd ? " t128" : " t64") + " pipeline unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) +
                           " — type stays on CPU\n");
                both = false;
                break;
            }
        }
        if (i >= kPsoRequiredCount) {
            if (both) {
                g.optional_mmv |= 1u << (i - kPsoRequiredCount);
            } else {
                g.pso[i][0].Reset();
                g.pso[i][1].Reset();
            }
        }
    }
    g.cols2 = d3d12_flag_enabled(read_local_text("d3d12-cols2.txt"));
        #ifdef XLLAMA_D3D12_HAS_COLS2
    if (g.cols2) {
        const void* c2_blobs[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40Cols2T64Dxil, kGgmlD3d12MmvQ40Cols2T128Dxil},
            {kGgmlD3d12MmvQ4KCols2T64Dxil, kGgmlD3d12MmvQ4KCols2T128Dxil},
            {kGgmlD3d12MmvQ6KCols2T64Dxil, kGgmlD3d12MmvQ6KCols2T128Dxil}};
        const size_t c2_sizes[kPsoRequiredCount][2] = {
            {kGgmlD3d12MmvQ40Cols2T64DxilSize, kGgmlD3d12MmvQ40Cols2T128DxilSize},
            {kGgmlD3d12MmvQ4KCols2T64DxilSize, kGgmlD3d12MmvQ4KCols2T128DxilSize},
            {kGgmlD3d12MmvQ6KCols2T64DxilSize, kGgmlD3d12MmvQ6KCols2T128DxilSize}};
        int created = 0;
        for (int i = 0; i < kPsoRequiredCount; ++i) {
            for (int wd = 0; wd < 2; ++wd) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.root.Get();
                pd.CS.pShaderBytecode = c2_blobs[i][wd];
                pd.CS.BytecodeLength = c2_sizes[i][wd];
                hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_cols2[i][wd]));
                if (FAILED(hr)) {
                    log_output("[xllama] d3d12: cols2 PSO " + std::string(pso_names[i]) +
                               (wd ? " t128" : " t64") + " unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState", hr) +
                               " — baseline kept\n");
                    g.pso_cols2[i][wd].Reset();
                } else {
                    ++created;
                }
            }
        }
        log_output(std::string("[xllama] d3d12: cols2_psos=") + std::to_string(created) + "/6\n");
    }
        #else
    if (g.cols2)
        log_output("[xllama] d3d12: cols2 blobs absent; knob ignored\n");
    g.cols2 = false;
        #endif
    g.gemm = d3d12_flag_enabled(read_local_text("d3d12-gemm.txt"));
        #ifdef XLLAMA_D3D12_HAS_GEMM
    if (g.gemm) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GemmQ4KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GemmQ4KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_gemm_q4k));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: GEMM Q4_K PSO unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.pso_gemm_q4k.Reset();
        } else {
            g.gemm_ready = true;
        }
    }
        #else
    if (g.gemm)
        log_output("[xllama] d3d12: GEMM blob absent; knob ignored\n");
    g.gemm = false;
        #endif
    if (g.gemm && g.cols2) {
        log_output("[xllama] d3d12: cols2 disabled by GEMM\n");
        g.cols2 = false;
    }
    log_output(std::string("[xllama] d3d12: gemm=") + (g.gemm ? "1" : "0") +
               " gemm_ready=" + (g.gemm_ready ? "1" : "0") + "\n");
    // F32X (raw F32 weights for the Q4_0/Q4_K MMV/GEMM) is the fast path on
    // One S (SM 5.1: no dot4 intrinsic). Default ON there; the knob still
    // overrides. SM 6.x devices keep q8_K, which their dot4 accelerates.
    const std::string f32x_knob = read_local_text("d3d12-f32x.txt");
    g.f32x = !f32x_knob.empty() ? d3d12_flag_enabled(f32x_knob) : g.shader_model == 0x51;
    // One S (SM 5.1) has no dot4 intrinsic and runs Q4_K faster on raw F32.
    // The knob overrides the default; Series S/X keep q8_K.
    const std::string q4k_f32x_knob = read_local_text("d3d12-q4k-f32x.txt");
    g.q4k_f32x = !q4k_f32x_knob.empty() ? d3d12_flag_enabled(q4k_f32x_knob)
                                        : d3d12_default_q4k_f32x(g.f32x, g.shader_model);
    g.repack_q6k = !knob_opt_out("d3d12-repack-q6k.txt");
        #ifdef XLLAMA_D3D12_HAS_F32X
    if (g.f32x) {
        const void* fx_blobs[3] = {kGgmlD3d12GemmQ4_0F32xDxil, kGgmlD3d12MmvQ4_0F32xT64Dxil,
                                   kGgmlD3d12MmvQ4_0F32xT128Dxil};
        const std::size_t fx_sizes[3] = {kGgmlD3d12GemmQ4_0F32xDxilSize,
                                         kGgmlD3d12MmvQ4_0F32xT64DxilSize,
                                         kGgmlD3d12MmvQ4_0F32xT128DxilSize};
        const char* fx_names[3] = {"gemm_q4_0_f32x", "mmv_q4_0_f32x_t64", "mmv_q4_0_f32x_t128"};
        const auto make_f32x = [&](int i, ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = fx_blobs[i];
            pd.CS.BytecodeLength = fx_sizes[i];
            const HRESULT xhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
            if (FAILED(xhr)) {
                log_output(std::string("[xllama] d3d12: F32X PSO ") + fx_names[i] +
                           " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", xhr) + "\n");
                out.Reset();
                return false;
            }
            return true;
        };
        g.f32x_gemm_ready = make_f32x(0, g.pso_gemm_q40_f32x);
        g.f32x_mmv_ready[0] = make_f32x(1, g.pso_mmv_q40_f32x[0]);
        g.f32x_mmv_ready[1] = make_f32x(2, g.pso_mmv_q40_f32x[1]);
        const void* qk_blobs[3] = {kGgmlD3d12GemmQ4KF32xDxil, kGgmlD3d12MmvQ4KF32xT64Dxil,
                                   kGgmlD3d12MmvQ4KF32xT128Dxil};
        const std::size_t qk_sizes[3] = {kGgmlD3d12GemmQ4KF32xDxilSize,
                                         kGgmlD3d12MmvQ4KF32xT64DxilSize,
                                         kGgmlD3d12MmvQ4KF32xT128DxilSize};
        const char* qk_names[3] = {"gemm_q4_k_f32x", "mmv_q4_k_f32x_t64", "mmv_q4_k_f32x_t128"};
        const auto make_qk = [&](int i, ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = qk_blobs[i];
            pd.CS.BytecodeLength = qk_sizes[i];
            // Raw out + Attach: IID_PPV_ARGS(&ComPtr) under /GL is the one
            // difference between the 169 and 172 PSO creations, and the 172
            // q4_k MMV pointer came out null while the flag said ready.
            ID3D12PipelineState* raw = nullptr;
            const HRESULT xhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw));
            if (FAILED(xhr)) {
                log_output(std::string("[xllama] d3d12: F32X PSO ") + qk_names[i] +
                           " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", xhr) + "\n");
                return false;
            }
            out.Attach(raw);
            return true;
        };
        g.f32x_gemm_q4k_ready = make_qk(0, g.pso_gemm_q4k_f32x);
        g.f32x_mmv_q4k_ready[0] = make_qk(1, g.pso_mmv_q4k_f32x[0]);
        g.f32x_mmv_q4k_ready[1] = make_qk(2, g.pso_mmv_q4k_f32x[1]);
        log_output(std::string("[xllama] d3d12: q4k pso after make_qk gemm=") +
                   (g.pso_gemm_q4k_f32x ? "1" : "0") +
                   " mmv64=" + (g.pso_mmv_q4k_f32x[0] ? "1" : "0") +
                   " mmv128=" + (g.pso_mmv_q4k_f32x[1] ? "1" : "0") + "\n");
        const auto make_named = [&](const void* blob, std::size_t size, const char* name,
                                    ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blob;
            pd.CS.BytecodeLength = size;
            ID3D12PipelineState* raw = nullptr;
            const HRESULT xhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw));
            if (FAILED(xhr)) {
                log_output(std::string("[xllama] d3d12: F32X PSO ") + name + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", xhr) + "\n");
                return false;
            }
            out.Attach(raw);
            return true;
        };
        g.f32x_gemm_q4k_n8_ready =
            make_named(kGgmlD3d12GemmQ4KF32xN8Dxil, kGgmlD3d12GemmQ4KF32xN8DxilSize,
                       "gemm_q4_k_f32x_n8", g.pso_gemm_q4k_n8);
        g.f32x_gemm_q4k_n16_ready =
            make_named(kGgmlD3d12GemmQ4KF32xN16Dxil, kGgmlD3d12GemmQ4KF32xN16DxilSize,
                       "gemm_q4_k_f32x_n16", g.pso_gemm_q4k_n16);
        g.f32x_gemm_q4k_n32_ready =
            make_named(kGgmlD3d12GemmQ4KF32xN32Dxil, kGgmlD3d12GemmQ4KF32xN32DxilSize,
                       "gemm_q4_k_f32x_n32", g.pso_gemm_q4k_n32);
        log_output(std::string("[xllama] d3d12: q4k pso after narrow gemm=") +
                   (g.pso_gemm_q4k_f32x ? "1" : "0") +
                   " mmv64=" + (g.pso_mmv_q4k_f32x[0] ? "1" : "0") + " mmv128=" +
                   (g.pso_mmv_q4k_f32x[1] ? "1" : "0") + " n8=" + (g.pso_gemm_q4k_n8 ? "1" : "0") +
                   " n16=" + (g.pso_gemm_q4k_n16 ? "1" : "0") + "\n");
        {
            char ab[256];
            std::snprintf(ab, sizeof(ab), "[xllama] d3d12: q4k pso addr g=%p arr=%p v0=%p v1=%p\n",
                          static_cast<void*>(&g),
                          static_cast<void*>(std::addressof(g.pso_mmv_q4k_f32x[0])),
                          static_cast<void*>(g.pso_mmv_q4k_f32x[0].Get()),
                          static_cast<void*>(g.pso_mmv_q4k_f32x[1].Get()));
            log_output(ab);
        }
            #ifdef XLLAMA_D3D12_HAS_Q6K_F32X
        const auto make_q6k = [&](int i, ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = i == 0 ? static_cast<const void*>(kGgmlD3d12MmvQ6KF32xT64Dxil)
                                           : static_cast<const void*>(kGgmlD3d12MmvQ6KF32xT128Dxil);
            pd.CS.BytecodeLength =
                i == 0 ? kGgmlD3d12MmvQ6KF32xT64DxilSize : kGgmlD3d12MmvQ6KF32xT128DxilSize;
            ID3D12PipelineState* raw = nullptr;
            const HRESULT xhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw));
            if (FAILED(xhr)) {
                log_output(std::string("[xllama] d3d12: F32X PSO mmv_q6_k_f32x_t") +
                           (i == 0 ? "64" : "128") + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", xhr) + "\n");
                return false;
            }
            out.Attach(raw);
            return true;
        };
        g.f32x_mmv_q6k_ready[0] = make_q6k(0, g.pso_mmv_q6k_f32x[0]);
        g.f32x_mmv_q6k_ready[1] = make_q6k(1, g.pso_mmv_q6k_f32x[1]);
        g.f32x_gemm_q6k_ready = make_named(kGgmlD3d12GemmQ6KF32xDxil, kGgmlD3d12GemmQ6KF32xDxilSize,
                                           "gemm_q6_k_f32x", g.pso_gemm_q6k_f32x);
        g.f32x_gemm_q6k_n8_ready =
            make_named(kGgmlD3d12GemmQ6KF32xN8Dxil, kGgmlD3d12GemmQ6KF32xN8DxilSize,
                       "gemm_q6_k_f32x_n8", g.pso_gemm_q6k_n8);
        g.f32x_gemm_q6k_n16_ready =
            make_named(kGgmlD3d12GemmQ6KF32xN16Dxil, kGgmlD3d12GemmQ6KF32xN16DxilSize,
                       "gemm_q6_k_f32x_n16", g.pso_gemm_q6k_n16);
        g.f32x_gemm_q6k_n32_ready =
            make_named(kGgmlD3d12GemmQ6KF32xN32Dxil, kGgmlD3d12GemmQ6KF32xN32DxilSize,
                       "gemm_q6_k_f32x_n32", g.pso_gemm_q6k_n32);
            #endif
            #ifdef XLLAMA_D3D12_HAS_VISION_MM
        if (g.vision) {
            struct VisionSet {
                const void* blob[3];
                std::size_t size[3];
                const char* name[3];
                ComPtr<ID3D12PipelineState>* gemm;
                ComPtr<ID3D12PipelineState>* mmv;
                bool* gemm_ready;
                bool* mmv_ready;
            };
            const VisionSet sets[2] = {
                {{kGgmlD3d12GemmQ80Dxil, kGgmlD3d12MmvQ80T64Dxil, kGgmlD3d12MmvQ80T128Dxil},
                 {kGgmlD3d12GemmQ80DxilSize, kGgmlD3d12MmvQ80T64DxilSize,
                  kGgmlD3d12MmvQ80T128DxilSize},
                 {"gemm_q8_0", "mmv_q8_0_t64", "mmv_q8_0_t128"},
                 &g.pso_gemm_q80_f32x,
                 g.pso_mmv_q80_f32x,
                 &g.f32x_gemm_q80_ready,
                 g.f32x_mmv_q80_ready},
                {{kGgmlD3d12GemmF16Dxil, kGgmlD3d12MmvF16T64Dxil, kGgmlD3d12MmvF16T128Dxil},
                 {kGgmlD3d12GemmF16DxilSize, kGgmlD3d12MmvF16T64DxilSize,
                  kGgmlD3d12MmvF16T128DxilSize},
                 {"gemm_f16", "mmv_f16_t64", "mmv_f16_t128"},
                 &g.pso_gemm_f16_f32x,
                 g.pso_mmv_f16_f32x,
                 &g.f32x_gemm_f16_ready,
                 g.f32x_mmv_f16_ready}};
            for (const VisionSet& set : sets) {
                const auto make = [&](int i, ComPtr<ID3D12PipelineState>& out) {
                    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                    pd.pRootSignature = g.root.Get();
                    pd.CS.pShaderBytecode = set.blob[i];
                    pd.CS.BytecodeLength = set.size[i];
                    const HRESULT xhr =
                        g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
                    if (FAILED(xhr)) {
                        log_output(std::string("[xllama] d3d12: vision PSO ") + set.name[i] +
                                   " unavailable: " +
                                   d3d12c::hr_message("CreateComputePipelineState", xhr) + "\n");
                        out.Reset();
                        return false;
                    }
                    return true;
                };
                *set.gemm_ready = make(0, *set.gemm);
                set.mmv_ready[0] = make(1, set.mmv[0]);
                set.mmv_ready[1] = make(2, set.mmv[1]);
            }
                #ifdef XLLAMA_D3D12_HAS_Q80_NARROW
            const auto make_q80_n = [&](const void* blob, std::size_t size, const char* name,
                                        ComPtr<ID3D12PipelineState>& out) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.root.Get();
                pd.CS.pShaderBytecode = blob;
                pd.CS.BytecodeLength = size;
                const HRESULT nhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
                if (FAILED(nhr)) {
                    log_output(std::string("[xllama] d3d12: vision PSO ") + name +
                               " unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState", nhr) + "\n");
                    out.Reset();
                    return false;
                }
                return true;
            };
            g.f32x_gemm_q80_n8_ready =
                make_q80_n(kGgmlD3d12GemmQ8_0F32xN8Dxil, kGgmlD3d12GemmQ8_0F32xN8DxilSize,
                           "gemm_q8_0_n8", g.pso_gemm_q80_n8);
            g.f32x_gemm_q80_n16_ready =
                make_q80_n(kGgmlD3d12GemmQ8_0F32xN16Dxil, kGgmlD3d12GemmQ8_0F32xN16DxilSize,
                           "gemm_q8_0_n16", g.pso_gemm_q80_n16);
            g.f32x_gemm_q80_n32_ready =
                make_q80_n(kGgmlD3d12GemmQ8_0F32xN32Dxil, kGgmlD3d12GemmQ8_0F32xN32DxilSize,
                           "gemm_q8_0_n32", g.pso_gemm_q80_n32);
                #endif
        }
            #endif
        // The dispatch binds the raw caches; creating them on first use put
        // ~0.5 s of driver compile inside the first prefill (record_ms 458 on
        // the 183). Pay it in the load phase instead.
        for (int i = 0; i < 6; ++i) {
            ID3D12PipelineState* p = nullptr;
            raw_f32x_pso(g, GGML_TYPE_Q4_K, i, &p);
            raw_f32x_pso(g, GGML_TYPE_Q6_K, i, &p);
            raw_f32x_pso(g, GGML_TYPE_Q8_0, i, &p);
        }
        if (g.gemm_tile128) {
            ID3D12PipelineState* p = nullptr;
            g.f32x_gemm_q4k_r128_ready = raw_f32x_pso(g, GGML_TYPE_Q4_K, 6, &p);
        }
        if (g.gemm_pipe) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_pipe_q4k_ready = raw_f32x_pso(g, GGML_TYPE_Q4_K, 7, &p);
            g.gemm_pipe_q6k_ready = raw_f32x_pso(g, GGML_TYPE_Q6_K, 7, &p);
            if (!g.gemm_pipe_q4k_ready || !g.gemm_pipe_q6k_ready)
                log_output("[xllama] d3d12: GEMM pipe blob/PSO unavailable; using shipping GEMM\n");
        }
        if (g.gemm_f32x_v2) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_f32x_v2_q4k_ready = raw_f32x_pso(g, GGML_TYPE_Q4_K, 8, &p);
            g.gemm_f32x_v2_q6k_ready = raw_f32x_pso(g, GGML_TYPE_Q6_K, 8, &p);
            if (!g.gemm_f32x_v2_q4k_ready || !g.gemm_f32x_v2_q6k_ready)
                log_output("[xllama] d3d12: GEMM f32x v2 blob/PSO unavailable; using pipe GEMM\n");
        }
        if (g.gemm_vec == 2 || g.gemm_vec == 4) {
            ID3D12PipelineState* p = nullptr;
            const int vec_idx = g.gemm_vec == 2 ? 9 : 10;
            g.gemm_vec_q4k_ready = raw_f32x_pso(g, GGML_TYPE_Q4_K, vec_idx, &p);
            g.gemm_vec_q6k_ready = raw_f32x_pso(g, GGML_TYPE_Q6_K, vec_idx, &p);
            g.gemm_vec_q80_ready = raw_f32x_pso(g, GGML_TYPE_Q8_0, vec_idx, &p);
            if (!g.gemm_vec_q4k_ready || !g.gemm_vec_q6k_ready || !g.gemm_vec_q80_ready)
                log_output(std::string("[xllama] d3d12: GEMM vec") + std::to_string(g.gemm_vec) +
                           " blob/PSO unavailable; using default GEMM for missing types\n");
        }
        if (g.gemm_f16mirror && g.gemm_vec == 2) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_f16mirror_ready = raw_f32x_pso(g, GGML_TYPE_Q8_0, 13, &p);
            if (!g.gemm_f16mirror_ready)
                log_output("[xllama] d3d12: GEMM f16-mirror blob/PSO unavailable\n");
        }
        if (g.gemm_vec == 2 && g.repack_q6k) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_vec_q6k_a4_ready = raw_f32x_pso(g, GGML_TYPE_Q6_K, 12, &p);
            if (!g.gemm_vec_q6k_a4_ready)
                log_output("[xllama] d3d12: GEMM q6k aligned vec2 blob/PSO unavailable; using "
                           "generic vec2 GEMM\n");
        }
        if (g.gemm_tile4x8) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_tile4x8_q80_ready = raw_f32x_pso(g, GGML_TYPE_Q8_0, 11, &p);
            if (!g.gemm_tile4x8_q80_ready)
                log_output("[xllama] d3d12: GEMM tile4x8 Q8_0 blob/PSO unavailable; using "
                           "default Q8_0 GEMM\n");
        }
        if (g.gemm_q80_h2) {
            ID3D12PipelineState* p = nullptr;
            g.gemm_q80_h2_ready = raw_f32x_pso(g, GGML_TYPE_Q8_0, 12, &p);
            if (!g.gemm_q80_h2_ready)
                log_output("[xllama] d3d12: GEMM q80 half2 blob/PSO unavailable\n");
        }
        for (int i : {0, 1, 4}) {
            ID3D12PipelineState* p = nullptr;
            raw_f32x_pso(g, GGML_TYPE_F16, i, &p);
        }
        {
            ID3D12PipelineState* p = nullptr;
            g.f32x_gemm_f16_swapped_ready = raw_f32x_swapped_pso(g, &p);
        }
    }
        #else
    if (g.f32x)
        log_output("[xllama] d3d12: F32X blobs absent; knob ignored\n");
    g.f32x = false;
        #endif
    g.pso_guard = 0x51A7C0DE12345678ull;
    log_output(
        std::string("[xllama] d3d12: vision=") + (g.vision ? "1" : "0") +
        " f32x=" + (g.f32x ? "1" : "0") + " q4k32=" + (g.q4k_f32x ? "1" : "0") +
        " gemm=" + (g.f32x_gemm_ready ? "1" : "0") + " mmv64=" + (g.f32x_mmv_ready[0] ? "1" : "0") +
        " mmv128=" + (g.f32x_mmv_ready[1] ? "1" : "0") +
        " q4k_gemm=" + (g.f32x_gemm_q4k_ready ? "1" : "0") +
        " q4k_mmv64=" + (g.f32x_mmv_q4k_ready[0] ? "1" : "0") +
        " q4k_mmv128=" + (g.f32x_mmv_q4k_ready[1] ? "1" : "0") +
        " q4k_r128=" + (g.f32x_gemm_q4k_r128_ready ? "1" : "0") +
        " tile128=" + (g.gemm_tile128 ? "1" : "0") + " gemm_pipe=" + (g.gemm_pipe ? "1" : "0") +
        " pipe_q4=" + (g.gemm_pipe_q4k_ready ? "1" : "0") + " pipe_q6=" +
        (g.gemm_pipe_q6k_ready ? "1" : "0") + " q4k_v2=" + (g.gemm_f32x_v2_q4k_ready ? "1" : "0") +
        " q6k_v2=" + (g.gemm_f32x_v2_q6k_ready ? "1" : "0") + " gemm_vec=" +
        std::to_string(g.gemm_vec) + " vec_q4=" + (g.gemm_vec_q4k_ready ? "1" : "0") + " vec_q6=" +
        (g.gemm_vec_q6k_ready ? "1" : "0") + " vec_q80=" + (g.gemm_vec_q80_ready ? "1" : "0") +
        " q6k_a4=" + (g.gemm_vec_q6k_a4_ready ? "1" : "0") + " repack_q6k=" +
        (g.repack_q6k ? "1" : "0") + " tile4x8=" + (g.gemm_tile4x8_q80_ready ? "1" : "0") +
        " f16mirror=" + (g.gemm_f16mirror_ready ? "1" : "0") +
        " gemm_epilogue=" + (g.gemm_epilogue ? "1" : "0") +
        " q6k_mmv64=" + (g.f32x_mmv_q6k_ready[0] ? "1" : "0") + " q6k_mmv128=" +
        (g.f32x_mmv_q6k_ready[1] ? "1" : "0") + " q80_gemm=" + (g.f32x_gemm_q80_ready ? "1" : "0") +
        " q80_mmv64=" + (g.f32x_mmv_q80_ready[0] ? "1" : "0") + " q80_mmv128=" +
        (g.f32x_mmv_q80_ready[1] ? "1" : "0") + " f16_gemm=" + (g.f32x_gemm_f16_ready ? "1" : "0") +
        " f16_mmv64=" + (g.f32x_mmv_f16_ready[0] ? "1" : "0") +
        " f16_mmv128=" + (g.f32x_mmv_f16_ready[1] ? "1" : "0") +
        " f16_swapped=" + (g.f32x_gemm_f16_swapped_ready ? "1" : "0") + " vision_max_ops=" +
        std::to_string(g.vision_max_ops) + " attn_noflush=" + (g.attn_noflush ? "1" : "0") +
        " elem_mask=" + std::to_string(g.elem_mask) + "\n");
        #ifdef XLLAMA_D3D12_HAS_VISION_OPS
    if (g.vision) {
        const auto make_v = [&](const void* code, std::size_t size, const char* name,
                                ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = code;
            pd.CS.BytecodeLength = size;
            const HRESULT vhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
            if (FAILED(vhr)) {
                log_output(std::string("[xllama] d3d12: vision op PSO ") + name + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", vhr) + "\n");
                out.Reset();
                return false;
            }
            return true;
        };
        g.ln_ready = make_v(kGgmlD3d12LayerNormF32Dxil, kGgmlD3d12LayerNormF32DxilSize, "layernorm",
                            g.pso_ln);
        g.gelu_ready = make_v(kGgmlD3d12GeluF32Dxil, kGgmlD3d12GeluF32DxilSize, "gelu", g.pso_gelu);
            #ifdef XLLAMA_D3D12_HAS_GELU_VEC4
        if (g.gelu_vec4)
            g.gelu_vec4_ready = make_v(kGgmlD3d12GeluF32Vec4Dxil, kGgmlD3d12GeluF32Vec4DxilSize,
                                       "gelu_vec4", g.pso_gelu_vec4);
            #endif
        g.mulbcast_ready = make_v(kGgmlD3d12MulBcastF32Dxil, kGgmlD3d12MulBcastF32DxilSize,
                                  "mul_broadcast", g.pso_mulbcast);
        g.addbcast_ready = make_v(kGgmlD3d12AddBcastF32Dxil, kGgmlD3d12AddBcastF32DxilSize,
                                  "add_broadcast", g.pso_addbcast);
            #ifdef XLLAMA_D3D12_HAS_MUL_BCAST_TOK
        if (g.elementwise)
            g.mulbcast_tok_ready =
                make_v(kGgmlD3d12MulBcastTokF32Dxil, kGgmlD3d12MulBcastTokF32DxilSize,
                       "mul_broadcast_tok", g.pso_mulbcast_tok);
            #endif
            #ifdef XLLAMA_D3D12_HAS_ATTN_F32
        g.attn_f32_ready = make_v(kGgmlD3d12GemmF32AttnDxil, kGgmlD3d12GemmF32AttnDxilSize,
                                  "gemm_f32_attn", g.pso_attn_f32);
            #endif
            #ifdef XLLAMA_D3D12_HAS_IM2COL
        g.im2col_ready = make_v(kGgmlD3d12Im2colF16Dxil, kGgmlD3d12Im2colF16DxilSize, "im2col_f16",
                                g.pso_im2col);
            #endif
            #ifdef XLLAMA_D3D12_HAS_IM2COL_PATCH
        g.im2col_patch_ready =
            make_v(kGgmlD3d12Im2colPatchF32Dxil, kGgmlD3d12Im2colPatchF32DxilSize,
                   "im2col_patch_f32", g.pso_im2col_patch);
            #endif
            #ifdef XLLAMA_D3D12_HAS_UPSCALE
        g.upscale_ready = make_v(kGgmlD3d12UpscaleF32Dxil, kGgmlD3d12UpscaleF32DxilSize, "upscale",
                                 g.pso_upscale);
            #endif
            #ifdef XLLAMA_D3D12_HAS_UPSCALE_V2
        if (g.upscale_v2)
            g.upscale_v2_ready = make_v(kGgmlD3d12UpscaleV2F32Dxil, kGgmlD3d12UpscaleV2F32DxilSize,
                                        "upscale_v2", g.pso_upscale_v2);
            #endif
    }
        #endif
        #if defined(XLLAMA_D3D12_HAS_GEMM_Q80_V2) || defined(XLLAMA_D3D12_HAS_ATTN_F32_V2) || \
            defined(XLLAMA_D3D12_HAS_GEMM_Q80_FAST) || defined(XLLAMA_D3D12_HAS_GEMM_Q8SUPER)
    if (g.vision && (g.gemm_v2 || g.gemm_q8super)) {
        const auto make_v2 = [&](const void* code, std::size_t size, const char* name,
                                 ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = code;
            pd.CS.BytecodeLength = size;
            const HRESULT vhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
            if (FAILED(vhr)) {
                log_output(std::string("[xllama] d3d12: gemm v2 PSO ") + name + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", vhr) + "\n");
                out.Reset();
                return false;
            }
            return true;
        };
        if (g.gemm_v2) {
            #ifdef XLLAMA_D3D12_HAS_GEMM_Q80_V2
            g.gemm_q80_v2_ready = make_v2(kGgmlD3d12GemmQ80V2Dxil, kGgmlD3d12GemmQ80V2DxilSize,
                                          "gemm_q8_0_v2", g.pso_gemm_q80_v2);
            #endif
            #ifdef XLLAMA_D3D12_HAS_ATTN_F32_V2
            g.attn_f32_v2_ready =
                make_v2(kGgmlD3d12GemmF32AttnV2Dxil, kGgmlD3d12GemmF32AttnV2DxilSize,
                        "gemm_f32_attn_v2", g.pso_attn_f32_v2);
            #endif
            #ifdef XLLAMA_D3D12_HAS_GEMM_Q80_FAST
            g.gemm_q80_fast_ready =
                make_v2(kGgmlD3d12GemmQ80FastDxil, kGgmlD3d12GemmQ80FastDxilSize, "gemm_q8_0_fast",
                        g.pso_gemm_q80_fast);
            #endif
        }
            #ifdef XLLAMA_D3D12_HAS_GEMM_Q8SUPER
        if (g.gemm_q8super)
            g.gemm_q8super_ready = make_v2(kGgmlD3d12GemmQ8SuperDxil, kGgmlD3d12GemmQ8SuperDxilSize,
                                           "gemm_q8_0_super", g.pso_gemm_q8super);
            #endif
    }
        #endif
    log_output(std::string("[xllama] d3d12: gemm_v2=") + (g.gemm_v2 ? "1" : "0") + " q80_v2=" +
               (g.gemm_q80_v2_ready ? "1" : "0") + " attn_v2=" + (g.attn_f32_v2_ready ? "1" : "0") +
               " q80_fast=" + (g.gemm_q80_fast_ready ? "1" : "0") +
               " q8super=" + (g.gemm_q8super_ready ? "1" : "0") + "\n");
        #ifdef XLLAMA_D3D12_HAS_FA
    if (g.flash_attn) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12FlashAttnF16DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_fa));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: FLASH_ATTN PSO unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.pso_fa.Reset();
        } else {
            g.fa_ready = true;
        }
            #ifdef XLLAMA_D3D12_HAS_FA_D128
        if (g.flash_attn && g.fa_d128) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd128 = {};
            pd128.pRootSignature = g.root.Get();
            pd128.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16D128Dxil;
            pd128.CS.BytecodeLength = kGgmlD3d12FlashAttnF16D128DxilSize;
            const HRESULT hr128 =
                g.device->CreateComputePipelineState(&pd128, IID_PPV_ARGS(&g.pso_fa_d128));
            if (FAILED(hr128)) {
                log_output("[xllama] d3d12: FLASH_ATTN d128 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr128) + "\n");
                g.pso_fa_d128.Reset();
            } else {
                g.fa_d128_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_D256
        if (g.flash_attn && g.fa_d256) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd256 = {};
            pd256.pRootSignature = g.root.Get();
            pd256.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16D256Dxil;
            pd256.CS.BytecodeLength = kGgmlD3d12FlashAttnF16D256DxilSize;
            const HRESULT hr256 =
                g.device->CreateComputePipelineState(&pd256, IID_PPV_ARGS(&g.pso_fa_d256));
            if (FAILED(hr256)) {
                log_output("[xllama] d3d12: FLASH_ATTN d256 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr256) + "\n");
                g.pso_fa_d256.Reset();
            } else {
                g.fa_d256_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_D256_DEC
        if (g.flash_attn && g.fa_d256_dec) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd256d = {};
            pd256d.pRootSignature = g.root.Get();
            pd256d.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16D256DecDxil;
            pd256d.CS.BytecodeLength = kGgmlD3d12FlashAttnF16D256DecDxilSize;
            const HRESULT hr256d = g.device->CreateComputePipelineState(
                &pd256d, IID_PPV_ARGS(&g.pso_fa_d256_dec));
            if (FAILED(hr256d)) {
                log_output("[xllama] d3d12: FLASH_ATTN d256 dec PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr256d) + "\n");
                g.pso_fa_d256_dec.Reset();
            } else {
                g.fa_d256_dec_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_D256_GDEC
        if (g.flash_attn && g.fa_d256_gdec) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd256g = {};
            pd256g.pRootSignature = g.root.Get();
            pd256g.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16D256GdecDxil;
            pd256g.CS.BytecodeLength = kGgmlD3d12FlashAttnF16D256GdecDxilSize;
            const HRESULT hr256g = g.device->CreateComputePipelineState(
                &pd256g, IID_PPV_ARGS(&g.pso_fa_d256_gdec));
            if (FAILED(hr256g)) {
                log_output("[xllama] d3d12: FLASH_ATTN d256 gdec PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr256g) + "\n");
                g.pso_fa_d256_gdec.Reset();
            } else {
                g.fa_d256_gdec_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER
        if (g.flash_attn && g.fa_tower) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pdt = {};
            pdt.pRootSignature = g.root.Get();
            pdt.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16TowerDxil;
            pdt.CS.BytecodeLength = kGgmlD3d12FlashAttnF16TowerDxilSize;
            const HRESULT hrt =
                g.device->CreateComputePipelineState(&pdt, IID_PPV_ARGS(&g.pso_fa_tower));
            if (FAILED(hrt)) {
                log_output("[xllama] d3d12: FLASH_ATTN tower PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hrt) + "\n");
                g.pso_fa_tower.Reset();
            } else {
                g.fa_tower_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER48
        if (g.flash_attn && g.fa_tower48) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pdt48 = {};
            pdt48.pRootSignature = g.root.Get();
            pdt48.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16Tower48Dxil;
            pdt48.CS.BytecodeLength = kGgmlD3d12FlashAttnF16Tower48DxilSize;
            const HRESULT hrt48 =
                g.device->CreateComputePipelineState(&pdt48, IID_PPV_ARGS(&g.pso_fa_tower48));
            if (FAILED(hrt48)) {
                log_output("[xllama] d3d12: FLASH_ATTN tower48 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hrt48) + "\n");
                g.pso_fa_tower48.Reset();
            } else {
                g.fa_tower48_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER64
        if (g.flash_attn && g.fa_tower64) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pdt64 = {};
            pdt64.pRootSignature = g.root.Get();
            pdt64.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16Tower64Dxil;
            pdt64.CS.BytecodeLength = kGgmlD3d12FlashAttnF16Tower64DxilSize;
            const HRESULT hrt64 =
                g.device->CreateComputePipelineState(&pdt64, IID_PPV_ARGS(&g.pso_fa_tower64));
            if (FAILED(hrt64)) {
                log_output("[xllama] d3d12: FLASH_ATTN tower64 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hrt64) + "\n");
                g.pso_fa_tower64.Reset();
            } else {
                g.fa_tower64_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER_V2
        if (g.flash_attn && g.fa_tower_v2) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pdtv2 = {};
            pdtv2.pRootSignature = g.root.Get();
            pdtv2.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16TowerV2Dxil;
            pdtv2.CS.BytecodeLength = kGgmlD3d12FlashAttnF16TowerV2DxilSize;
            const HRESULT hrtv2 =
                g.device->CreateComputePipelineState(&pdtv2, IID_PPV_ARGS(&g.pso_fa_tower_v2));
            if (FAILED(hrtv2)) {
                log_output("[xllama] d3d12: FLASH_ATTN tower v2 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hrtv2) + "\n");
                g.pso_fa_tower_v2.Reset();
            } else {
                g.fa_tower_v2_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_TOWER_V3
        if (g.flash_attn && g.fa_tower_v3) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pdtv3 = {};
            pdtv3.pRootSignature = g.root.Get();
            pdtv3.CS.pShaderBytecode = kGgmlD3d12FlashAttnF16TowerV3Dxil;
            pdtv3.CS.BytecodeLength = kGgmlD3d12FlashAttnF16TowerV3DxilSize;
            const HRESULT hrtv3 =
                g.device->CreateComputePipelineState(&pdtv3, IID_PPV_ARGS(&g.pso_fa_tower_v3));
            if (FAILED(hrtv3)) {
                log_output("[xllama] d3d12: FLASH_ATTN tower v3 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hrtv3) + "\n");
                g.pso_fa_tower_v3.Reset();
            } else {
                g.fa_tower_v3_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_F32
        if (g.flash_attn) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd32 = {};
            pd32.pRootSignature = g.root.Get();
            pd32.CS.pShaderBytecode = kGgmlD3d12FlashAttnF32Dxil;
            pd32.CS.BytecodeLength = kGgmlD3d12FlashAttnF32DxilSize;
            const HRESULT hr32 =
                g.device->CreateComputePipelineState(&pd32, IID_PPV_ARGS(&g.pso_fa_f32));
            if (FAILED(hr32)) {
                log_output("[xllama] d3d12: FLASH_ATTN F32 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr32) + "\n");
                g.pso_fa_f32.Reset();
            } else {
                g.fa_f32_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_Q8
        if (g.flash_attn) {
            const auto make_fa_q8 = [&](const void* blob, std::size_t size, const char* name,
                                        ComPtr<ID3D12PipelineState>& out) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
                pd.pRootSignature = g.root.Get();
                pd.CS.pShaderBytecode = blob;
                pd.CS.BytecodeLength = size;
                ID3D12PipelineState* raw = nullptr;
                const HRESULT qhr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw));
                if (FAILED(qhr)) {
                    log_output(std::string("[xllama] d3d12: FLASH_ATTN ") + name +
                               " PSO unavailable: " +
                               d3d12c::hr_message("CreateComputePipelineState", qhr) + "\n");
                    return false;
                }
                out.Attach(raw);
                return true;
            };
            g.fa_q8_ready = make_fa_q8(kGgmlD3d12FlashAttnF16Q8Dxil,
                                       kGgmlD3d12FlashAttnF16Q8DxilSize, "q8 d64", g.pso_fa_q8);
            g.fa_d128_q8_ready =
                make_fa_q8(kGgmlD3d12FlashAttnF16D128Q8Dxil, kGgmlD3d12FlashAttnF16D128Q8DxilSize,
                           "q8 d128", g.pso_fa_d128_q8);
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_FA_SPLIT
        if (g.fa_split || g.fa_d256_gdec) {
            std::string perr;
            g.fa_partial = d3d12c::create_buffer(
                g.device.Get(), 16ull * 32ull * 130ull * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                "fa_partial", &perr);
            g.fa_split_ready = static_cast<bool>(g.fa_partial);
            if (g.fa_split_ready)
                g.fa_partial_va = g.fa_partial->GetGPUVirtualAddress();
            else
                log_output("[xllama] d3d12: FA split partial buffer unavailable: " + perr + "\n");
        }
            #endif
    }
        #else
    if (g.flash_attn)
        log_output("[xllama] d3d12: FLASH_ATTN blob absent; knob ignored\n");
    g.flash_attn = false;
        #endif
    log_output(std::string("[xllama] d3d12: flash_attn=") + (g.flash_attn ? "1" : "0") +
               " fa_ready=" + (g.fa_ready ? "1" : "0") + " fa128=" + (g.fa_d128_ready ? "1" : "0") +
               " fa32=" + (g.fa_f32_ready ? "1" : "0") + " fa256=" + (g.fa_d256_ready ? "1" : "0") +
               " fa256dec=" + (g.fa_d256_dec_ready ? "1" : "0") +
               " fa_tower=" + (g.fa_tower_ready ? "1" : "0") +
               " fa_tower48=" + (g.fa_tower48_ready ? "1" : "0") +
               " fa_tower64=" + (g.fa_tower64_ready ? "1" : "0") +
               " fa_tower_v2=" + (g.fa_tower_v2_ready ? "1" : "0") +
               " fa_tower_v3=" + (g.fa_tower_v3_ready ? "1" : "0") +
               " fa_gqa_vec=" + (g.fa_gqa_vec ? "1" : "0") + "\n");
        #ifdef XLLAMA_D3D12_HAS_KV_OPS
    if (g.kv_ops) {
        const auto make_kv_pso = [&](const void* blob, std::size_t size, const char* name,
                                     ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blob;
            pd.CS.BytecodeLength = size;
            ID3D12PipelineState* raw = nullptr;
            const HRESULT khr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&raw));
            if (FAILED(khr)) {
                log_output(std::string("[xllama] d3d12: KV PSO ") + name + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", khr) + "\n");
                return false;
            }
            out.Attach(raw);
            return true;
        };
        const bool sr = make_kv_pso(kGgmlD3d12SetRowsF32F16Dxil, kGgmlD3d12SetRowsF32F16DxilSize,
                                    "set_rows", g.pso_set_rows);
        const bool cp = make_kv_pso(kGgmlD3d12CopyStridedF32Dxil, kGgmlD3d12CopyStridedF32DxilSize,
                                    "copy_strided", g.pso_copy_strided);
        const bool cc = make_kv_pso(kGgmlD3d12ConcatF32Dxil, kGgmlD3d12ConcatF32DxilSize, "concat",
                                    g.pso_concat);
        g.kv_ops_ready = sr && cp && cc;
            #ifdef XLLAMA_D3D12_HAS_SET_ROWS_Q8
        g.set_rows_q8_ready =
            make_kv_pso(kGgmlD3d12SetRowsF32Q80Dxil, kGgmlD3d12SetRowsF32Q80DxilSize,
                        "set_rows_q8_0", g.pso_set_rows_q8);
            #endif
            #ifdef XLLAMA_D3D12_HAS_SET_ROWS_F32
        g.set_rows_f32_ready =
            make_kv_pso(kGgmlD3d12SetRowsF32F32Dxil, kGgmlD3d12SetRowsF32F32DxilSize,
                        "set_rows_f32", g.pso_set_rows_f32);
            #endif
            #ifdef XLLAMA_D3D12_HAS_COPY3D
        g.copy3d_ready =
            make_kv_pso(kGgmlD3d12CopyStrided3dF32Dxil, kGgmlD3d12CopyStrided3dF32DxilSize,
                        "copy_strided3d", g.pso_copy_strided3d);
            #endif
            #ifdef XLLAMA_D3D12_HAS_COPY4D
        g.copy4d_ready =
            make_kv_pso(kGgmlD3d12CopyStrided4dF32Dxil, kGgmlD3d12CopyStrided4dF32DxilSize,
                        "copy_strided4d", g.pso_copy_strided4d);
            #endif
            #ifdef XLLAMA_D3D12_HAS_CPY_F32_F16
        g.cpy_f32_f16_ready = make_kv_pso(kGgmlD3d12CpyF32F16Dxil, kGgmlD3d12CpyF32F16DxilSize,
                                          "cpy_f32_f16", g.pso_cpy_f32_f16);
            #endif
    }
        #else
    if (g.kv_ops)
        log_output("[xllama] d3d12: KV op blobs absent; knob ignored\n");
    g.kv_ops = false;
        #endif
    log_output(std::string("[xllama] d3d12: kv_ops=") + (g.kv_ops ? "1" : "0") + " kv_ready=" +
               (g.kv_ops_ready ? "1" : "0") + " copy3d=" + (g.copy3d_ready ? "1" : "0") +
               " copy4d=" + (g.copy4d_ready ? "1" : "0") + " set_rows_f32=" +
               (g.set_rows_f32_ready ? "1" : "0") + " attn32=" + (g.attn_f32_ready ? "1" : "0") +
               " im2col=" + (g.im2col_ready ? "1" : "0") + " im2col_patch=" +
               (g.im2col_patch_ready ? "1" : "0") + " attn_cpu=" + (g.vision_attn_cpu ? "1" : "0") +
               " norm_cpu=" + (g.vision_norm_cpu ? "1" : "0") + "\n");
        #ifdef XLLAMA_D3D12_HAS_SHORTCONV_FUSED
    if (g.shortconv_fused && g.kv_ops_ready && g.ssmconv) {
        const auto make_sc_pso = [&](const void* blob, std::size_t size, const char* name,
                                     ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blob;
            pd.CS.BytecodeLength = size;
            const HRESULT shr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
            if (FAILED(shr)) {
                log_output(std::string("[xllama] d3d12: shortconv PSO ") + name + " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", shr) + "\n");
                out.Reset();
                return false;
            }
            return true;
        };
        const bool fc =
            make_sc_pso(kGgmlD3d12ShortconvFusedF32Dxil, kGgmlD3d12ShortconvFusedF32DxilSize,
                        "fused", g.pso_shortconv_fused);
        const bool st =
            make_sc_pso(kGgmlD3d12ShortconvStateF32Dxil, kGgmlD3d12ShortconvStateF32DxilSize,
                        "state", g.pso_shortconv_state);
        g.shortconv_fused_ready = fc && st;
            #ifdef XLLAMA_D3D12_HAS_SHORTCONV_FUSED_V2
        if (g.shortconv_fused_ready && g.shortconv_v2) {
            g.shortconv_v2_ready = make_sc_pso(kGgmlD3d12ShortconvFusedV2F32Dxil,
                                               kGgmlD3d12ShortconvFusedV2F32DxilSize, "fused_v2",
                                               g.pso_shortconv_fused_v2);
            if (!g.shortconv_v2_ready)
                g.shortconv_v2 = false;
        }
            #else
        g.shortconv_v2 = false;
            #endif
    } else if (g.shortconv_fused) {
        log_output("[xllama] d3d12: shortconv fuse needs d3d12-kv-ops.txt=1 and "
                   "d3d12-ssmconv.txt=1\n");
        g.shortconv_fused = false;
    }
        #else
    if (g.shortconv_fused)
        log_output("[xllama] d3d12: shortconv blobs absent; knob ignored\n");
    g.shortconv_fused = false;
        #endif
    log_output(std::string("[xllama] d3d12: shortconv_fused=") + (g.shortconv_fused ? "1" : "0") +
               " ready=" + (g.shortconv_fused_ready ? "1" : "0") + " v2=" +
               (g.shortconv_v2 ? "1" : "0") + " v2ready=" + (g.shortconv_v2_ready ? "1" : "0") +
               " silu=" + (g.shortconv_silu ? "1" : "0") + "\n");
    log_output(std::string("[xllama] d3d12: upscale_v2=") + (g.upscale_v2 ? "1" : "0") +
               " ready=" + (g.upscale_v2_ready ? "1" : "0") + "\n");
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ6KDxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ6KDxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_get_rows));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    {
        #ifdef XLLAMA_D3D12_HAS_GET_ROWS_F32
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC f32pd = {};
            f32pd.pRootSignature = g.root.Get();
            f32pd.CS.pShaderBytecode = kGgmlD3d12GetRowsF32Dxil;
            f32pd.CS.BytecodeLength = kGgmlD3d12GetRowsF32DxilSize;
            const HRESULT f32hr =
                g.device->CreateComputePipelineState(&f32pd, IID_PPV_ARGS(&g.pso_get_rows_f32));
            if (FAILED(f32hr)) {
                log_output("[xllama] d3d12: GET_ROWS F32 PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", f32hr) + "\n");
                g.pso_get_rows_f32.Reset();
            } else {
                g.get_rows_f32_ready = true;
            }
        }
        #endif
        #ifdef XLLAMA_D3D12_HAS_GET_ROWS_Q4_K
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC q4kpd = {};
            q4kpd.pRootSignature = g.root.Get();
            q4kpd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ4KDxil;
            q4kpd.CS.BytecodeLength = kGgmlD3d12GetRowsQ4KDxilSize;
            const HRESULT q4khr =
                g.device->CreateComputePipelineState(&q4kpd, IID_PPV_ARGS(&g.pso_get_rows_q4k));
            if (FAILED(q4khr)) {
                log_output("[xllama] d3d12: GET_ROWS Q4_K PSO unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", q4khr) + "\n");
                g.pso_get_rows_q4k.Reset();
            } else {
                g.get_rows_q4k_ready = true;
            }
        }
        #else
        log_output("[xllama] d3d12: GET_ROWS Q4_K blob absent; Q4_K GET_ROWS stays on CPU\n");
        #endif
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12GetRowsQ8_0Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12GetRowsQ8_0DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_get_rows_q8_0));
        if (FAILED(hr)) {
            err = d3d12c::hr_message("CreateComputePipelineState", hr);
            return false;
        }
    }
    g.bias_add = d3d12_flag_enabled(read_local_text("d3d12-bias-add.txt"));
    if (g.bias_add) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12AddBiasF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12AddBiasF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_add_bias));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: bias ADD unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.bias_add = false;
        }
    }
    log_output(std::string("[xllama] d3d12: bias_add=") + (g.bias_add ? "1" : "0") + "\n");
    if (g.rope) { // knob read before the root signature, which it shapes
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g.root.Get();
        pd.CS.pShaderBytecode = kGgmlD3d12RopeF32Dxil;
        pd.CS.BytecodeLength = kGgmlD3d12RopeF32DxilSize;
        hr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_rope));
        if (FAILED(hr)) {
            log_output("[xllama] d3d12: ROPE unavailable: " +
                       d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            g.rope = false;
        }
        #ifdef XLLAMA_D3D12_HAS_ROPE_VISION
        if (g.rope) { // a missing vision PSO must not take NORMAL/NEOX down with it
            D3D12_COMPUTE_PIPELINE_STATE_DESC vd = {};
            vd.pRootSignature = g.root.Get();
            vd.CS.pShaderBytecode = kGgmlD3d12RopeVisionF32Dxil;
            vd.CS.BytecodeLength = kGgmlD3d12RopeVisionF32DxilSize;
            hr = g.device->CreateComputePipelineState(&vd, IID_PPV_ARGS(&g.pso_rope_vision));
            if (FAILED(hr)) {
                log_output("[xllama] d3d12: ROPE vision unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            } else {
                g.rope_vision_ready = true;
            }
        }
        #endif
        #ifdef XLLAMA_D3D12_HAS_ROPE_MROPE
        if (g.rope) { // a missing mrope PSO must not take NORMAL/NEOX/VISION down
            D3D12_COMPUTE_PIPELINE_STATE_DESC md = {};
            md.pRootSignature = g.root.Get();
            md.CS.pShaderBytecode = kGgmlD3d12RopeMropeF32Dxil;
            md.CS.BytecodeLength = kGgmlD3d12RopeMropeF32DxilSize;
            hr = g.device->CreateComputePipelineState(&md, IID_PPV_ARGS(&g.pso_rope_mrope));
            if (FAILED(hr)) {
                log_output("[xllama] d3d12: ROPE mrope unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", hr) + "\n");
            } else {
                g.rope_mrope_ready = true;
            }
        }
        #endif
    }
    log_output(std::string("[xllama] d3d12: rope=") + (g.rope ? "1" : "0") +
               " rope_vision=" + (g.rope_vision_ready ? "1" : "0") +
               " rope_mrope=" + (g.rope_mrope_ready ? "1" : "0") + "\n");
        #ifdef XLLAMA_D3D12_HAS_ELEM
    if (g.elementwise || g.ssmconv || g.softmax || g.swiglu) {
        const auto try_elem_pso = [&](const char* name, const void* blob, std::size_t size,
                                      ComPtr<ID3D12PipelineState>& out) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = blob;
            pd.CS.BytecodeLength = size;
            const HRESULT ehr = g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&out));
            if (FAILED(ehr)) {
                log_output(std::string("[xllama] d3d12: elementwise PSO ") + name +
                           " unavailable: " +
                           d3d12c::hr_message("CreateComputePipelineState", ehr) + "\n");
                out.Reset();
                return false;
            }
            return true;
        };
        g.rmsnorm_ready = try_elem_pso("rmsnorm", kGgmlD3d12RmsNormF32Dxil,
                                       kGgmlD3d12RmsNormF32DxilSize, g.pso_rmsnorm);
        g.silu_ready =
            try_elem_pso("silu", kGgmlD3d12SiluF32Dxil, kGgmlD3d12SiluF32DxilSize, g.pso_silu);
            #ifdef XLLAMA_D3D12_HAS_SOFTPLUS
        g.softplus_ready = try_elem_pso("softplus", kGgmlD3d12SoftplusF32Dxil,
                                        kGgmlD3d12SoftplusF32DxilSize, g.pso_softplus);
            #else
        log_output("[xllama] d3d12: softplus blob absent; SOFTPLUS stays on CPU\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_SIGMOID
        g.sigmoid_ready = try_elem_pso("sigmoid", kGgmlD3d12SigmoidF32Dxil,
                                       kGgmlD3d12SigmoidF32DxilSize, g.pso_sigmoid);
            #else
        log_output("[xllama] d3d12: sigmoid blob absent; SIGMOID stays on CPU\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_SCALE
        g.scale_ready =
            try_elem_pso("scale", kGgmlD3d12ScaleF32Dxil, kGgmlD3d12ScaleF32DxilSize, g.pso_scale);
            #else
        log_output("[xllama] d3d12: scale blob absent; SCALE stays on CPU\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_FILL
        g.fill_ready =
            try_elem_pso("fill", kGgmlD3d12FillF32Dxil, kGgmlD3d12FillF32DxilSize, g.pso_fill);
            #else
        log_output("[xllama] d3d12: fill blob absent; FILL stays on CPU\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_HALF2_PROBE
        {
            const bool probe_f32 =
                try_elem_pso("half2_probe_f32", kGgmlD3d12Half2ProbeF32Dxil,
                             kGgmlD3d12Half2ProbeF32DxilSize, g.pso_half2_probe_f32);
            const bool probe_f16 =
                try_elem_pso("half2_probe_f16", kGgmlD3d12Half2ProbeF16Dxil,
                             kGgmlD3d12Half2ProbeF16DxilSize, g.pso_half2_probe_f16);
            g.half2_probe_ready = probe_f32 && probe_f16;
        }
            #else
        log_output("[xllama] d3d12: half2 probe blobs absent; half2_probe case skipped\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_GEMM_F16PACKED
        g.gemm_f16packed_ready =
            try_elem_pso("gemm_f16packed", kGgmlD3d12GemmF16packedDxil,
                         kGgmlD3d12GemmF16packedDxilSize, g.pso_gemm_f16packed);
            #else
        log_output("[xllama] d3d12: gemm_f16packed blob absent; gemm_f16packed case skipped\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_GEMM_F16REG
        g.gemm_f16reg_ready = try_elem_pso("gemm_f16reg", kGgmlD3d12GemmF16regDxil,
                                           kGgmlD3d12GemmF16regDxilSize, g.pso_gemm_f16reg);
            #else
        log_output("[xllama] d3d12: gemm_f16reg blob absent; gemm_f16reg case skipped\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_GEMM_F16LDS2
        g.gemm_f16lds2_ready = try_elem_pso("gemm_f16lds2", kGgmlD3d12GemmF16lds2Dxil,
                                            kGgmlD3d12GemmF16lds2DxilSize, g.pso_gemm_f16lds2);
            #else
        log_output("[xllama] d3d12: gemm_f16lds2 blob absent; gemm_f16lds2 case skipped\n");
            #endif
            #ifdef XLLAMA_D3D12_HAS_HALF2_LDSPROBE
        {
            const bool ldsp_reg =
                try_elem_pso("half2_ldsprobe_reg", kGgmlD3d12Half2LdsprobeRegDxil,
                             kGgmlD3d12Half2LdsprobeRegDxilSize, g.pso_half2_ldsprobe_reg);
            const bool ldsp_ldsh =
                try_elem_pso("half2_ldsprobe_ldsh", kGgmlD3d12Half2LdsprobeLdshDxil,
                             kGgmlD3d12Half2LdsprobeLdshDxilSize, g.pso_half2_ldsprobe_ldsh);
            const bool ldsp_ldsu =
                try_elem_pso("half2_ldsprobe_ldsu", kGgmlD3d12Half2LdsprobeLdsuDxil,
                             kGgmlD3d12Half2LdsprobeLdsuDxilSize, g.pso_half2_ldsprobe_ldsu);
            g.half2_ldsprobe_ready = ldsp_reg && ldsp_ldsh && ldsp_ldsu;
        }
            #else
        log_output("[xllama] d3d12: half2_ldsprobe blobs absent; half2_ldsprobe case skipped\n");
            #endif
        g.elem_add_ready =
            try_elem_pso("add", kGgmlD3d12AddF32Dxil, kGgmlD3d12AddF32DxilSize, g.pso_elem_add);
        if (g.elementwise)
            g.mul_ready =
                try_elem_pso("mul", kGgmlD3d12MulF32Dxil, kGgmlD3d12MulF32DxilSize, g.pso_mul);
            #if defined(XLLAMA_D3D12_HAS_ADD_VEC4) || defined(XLLAMA_D3D12_HAS_MUL_VEC4) ||     \
                defined(XLLAMA_D3D12_HAS_SILU_VEC4) || defined(XLLAMA_D3D12_HAS_SWIGLU_VEC4) || \
                defined(XLLAMA_D3D12_HAS_RMSNORM_VEC4) || defined(XLLAMA_D3D12_HAS_SCALE_VEC4)
        if (g.gelu_vec4 && g.elementwise) {
                #ifdef XLLAMA_D3D12_HAS_ADD_VEC4
            g.add_vec4_ready = try_elem_pso("add_vec4", kGgmlD3d12AddF32Vec4Dxil,
                                            kGgmlD3d12AddF32Vec4DxilSize, g.pso_add_vec4);
                #endif
                #ifdef XLLAMA_D3D12_HAS_MUL_VEC4
            g.mul_vec4_ready = try_elem_pso("mul_vec4", kGgmlD3d12MulF32Vec4Dxil,
                                            kGgmlD3d12MulF32Vec4DxilSize, g.pso_mul_vec4);
                #endif
                #ifdef XLLAMA_D3D12_HAS_SILU_VEC4
            g.silu_vec4_ready = try_elem_pso("silu_vec4", kGgmlD3d12SiluF32Vec4Dxil,
                                             kGgmlD3d12SiluF32Vec4DxilSize, g.pso_silu_vec4);
                #endif
                #ifdef XLLAMA_D3D12_HAS_SWIGLU_VEC4
            if (g.swiglu)
                g.swiglu_vec4_ready =
                    try_elem_pso("swiglu_vec4", kGgmlD3d12SwigluF32Vec4Dxil,
                                 kGgmlD3d12SwigluF32Vec4DxilSize, g.pso_swiglu_vec4);
                #endif
                #ifdef XLLAMA_D3D12_HAS_RMSNORM_VEC4
            g.rmsnorm_vec4_ready =
                try_elem_pso("rmsnorm_vec4", kGgmlD3d12RmsNormF32Vec4Dxil,
                             kGgmlD3d12RmsNormF32Vec4DxilSize, g.pso_rmsnorm_vec4);
                #endif
                #ifdef XLLAMA_D3D12_HAS_SCALE_VEC4
            g.scale_vec4_ready = try_elem_pso("scale_vec4", kGgmlD3d12ScaleF32Vec4Dxil,
                                              kGgmlD3d12ScaleF32Vec4DxilSize, g.pso_scale_vec4);
                #endif
        }
            #endif
        if (g.ssmconv)
            g.ssmconv_ready = try_elem_pso("ssm_conv", kGgmlD3d12SsmConvF32Dxil,
                                           kGgmlD3d12SsmConvF32DxilSize, g.pso_ssm_conv);
            #ifdef XLLAMA_D3D12_HAS_SOFTMAX
        if (g.softmax)
            g.softmax_ready = try_elem_pso("softmax", kGgmlD3d12SoftmaxF32Dxil,
                                           kGgmlD3d12SoftmaxF32DxilSize, g.pso_softmax);
            #else
        if (g.softmax)
            log_output("[xllama] d3d12: softmax blob absent; knob ignored\n");
        g.softmax = false;
            #endif
            #ifdef XLLAMA_D3D12_HAS_SWIGLU
        if (g.swiglu)
            g.swiglu_ready = try_elem_pso("swiglu", kGgmlD3d12SwigluF32Dxil,
                                          kGgmlD3d12SwigluF32DxilSize, g.pso_swiglu);
            #else
        if (g.swiglu)
            log_output("[xllama] d3d12: swiglu blob absent; knob ignored\n");
        g.swiglu = false;
            #endif
    }
        #endif
    log_output(
        std::string("[xllama] d3d12: elementwise=") + (g.elementwise ? "1" : "0") +
        " ssmconv=" + (g.ssmconv ? "1" : "0") + " softmax=" + (g.softmax ? "1" : "0") +
        " rmsnorm=" + (g.rmsnorm_ready ? "1" : "0") + " silu=" + (g.silu_ready ? "1" : "0") +
        " elem_add=" + (g.elem_add_ready ? "1" : "0") + " mul=" + (g.mul_ready ? "1" : "0") +
        " ssm_conv=" + (g.ssmconv_ready ? "1" : "0") + " softmax=" + (g.softmax_ready ? "1" : "0") +
        " swiglu=" + (g.swiglu_ready ? "1" : "0") + " softplus=" + (g.softplus_ready ? "1" : "0") +
        " sigmoid=" + (g.sigmoid_ready ? "1" : "0") + " scale=" + (g.scale_ready ? "1" : "0") +
        " fill=" + (g.fill_ready ? "1" : "0") + " elem_mask=" + std::to_string(g.elem_mask) +
        " gelu_vec4=" + (g.gelu_vec4_ready ? "1" : "0") +
        " vec4r=" + std::to_string(g.add_vec4_ready) + std::to_string(g.mul_vec4_ready) +
        std::to_string(g.silu_vec4_ready) + std::to_string(g.swiglu_vec4_ready) +
        std::to_string(g.rmsnorm_vec4_ready) + std::to_string(g.scale_vec4_ready) + " ln_affine=" +
        (g.ln_affine ? "1" : "0") + " half2_probe=" + (g.half2_probe_ready ? "1" : "0") +
        " gemm_f16packed=" + (g.gemm_f16packed_ready ? "1" : "0") + " gemm_f16reg=" +
        (g.gemm_f16reg_ready ? "1" : "0") + " gemm_f16lds2=" + (g.gemm_f16lds2_ready ? "1" : "0") +
        " half2_ldsprobe=" + (g.half2_ldsprobe_ready ? "1" : "0") + "\n");
        #if defined(XLLAMA_D3D12_HAS_GDN_PREFILL) || defined(XLLAMA_D3D12_HAS_GDN_PREFILL_V2)
    if (g.gdn_prefill) {
        bool pso_ok = false;
            #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL
        {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
            pd.pRootSignature = g.root.Get();
            pd.CS.pShaderBytecode = kGgmlD3d12GdnPrefillF32Dxil;
            pd.CS.BytecodeLength = kGgmlD3d12GdnPrefillF32DxilSize;
            const HRESULT ghr =
                g.device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g.pso_gdn_prefill));
            if (FAILED(ghr)) {
                log_output(std::string("[xllama] d3d12: gdn_prefill PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr) + "\n");
                g.pso_gdn_prefill.Reset();
            } else {
                pso_ok = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL_V2
        if (g.gdn_prefill_v2) {
            // Same root signature, constants, binds and U scratch as v1: the
            // only difference is this PSO (256 threads, cooperative tiles).
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd2 = {};
            pd2.pRootSignature = g.root.Get();
            pd2.CS.pShaderBytecode = kGgmlD3d12GdnPrefillV2F32Dxil;
            pd2.CS.BytecodeLength = kGgmlD3d12GdnPrefillV2F32DxilSize;
            const HRESULT ghr2 =
                g.device->CreateComputePipelineState(&pd2, IID_PPV_ARGS(&g.pso_gdn_prefill_v2));
            if (FAILED(ghr2)) {
                log_output(std::string("[xllama] d3d12: gdn_prefill_v2 PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr2) +
                           " (falling back to v1)\n");
                g.pso_gdn_prefill_v2.Reset();
            } else {
                pso_ok = true;
                g.gdn_prefill_v2_ready = true;
            }
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL_V3
        if (g.gdn_split && g.gdn_prefill_v2 && g.gdn_prefill_v2_ready) {
            // v3: split the value columns j between two workgroups per head
            // (same root signature, constants, binds and U scratch as v2).
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd3 = {};
            pd3.pRootSignature = g.root.Get();
            pd3.CS.pShaderBytecode = kGgmlD3d12GdnPrefillV3F32Dxil;
            pd3.CS.BytecodeLength = kGgmlD3d12GdnPrefillV3F32DxilSize;
            const HRESULT ghr3 =
                g.device->CreateComputePipelineState(&pd3, IID_PPV_ARGS(&g.pso_gdn_prefill_v3));
            if (FAILED(ghr3)) {
                log_output(std::string("[xllama] d3d12: gdn_prefill_v3 PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr3) +
                           " (falling back to v2)\n");
                g.pso_gdn_prefill_v3.Reset();
            } else {
                g.gdn_prefill_v3_ready = true;
            }
        }
            #else
        g.gdn_split = false;
            #endif
            #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL_V4
        if (g.gdn_prefill && g.gdn_v4 != 0) {
            // v4: fused B/MQ, packed KQ, per-column solve, 3 WG/CU LDS.
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd4 = {};
            pd4.pRootSignature = g.root.Get();
            pd4.CS.pShaderBytecode = kGgmlD3d12GdnPrefillV4F32Dxil;
            pd4.CS.BytecodeLength = kGgmlD3d12GdnPrefillV4F32DxilSize;
            const HRESULT ghr4 =
                g.device->CreateComputePipelineState(&pd4, IID_PPV_ARGS(&g.pso_gdn_prefill_v4));
            if (FAILED(ghr4)) {
                log_output(std::string("[xllama] d3d12: gdn_prefill_v4 PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr4) +
                           " (falling back to v2)\n");
                g.pso_gdn_prefill_v4.Reset();
            } else {
                pso_ok = true;
                g.gdn_prefill_v4_ready = true;
            }
                #ifdef XLLAMA_D3D12_HAS_GDN_PREFILL_V4_SPLIT
            if (g.gdn_v4 == 2 && g.pso_gdn_prefill_v4) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC pd4s = {};
                pd4s.pRootSignature = g.root.Get();
                pd4s.CS.pShaderBytecode = kGgmlD3d12GdnPrefillV4SplitF32Dxil;
                pd4s.CS.BytecodeLength = kGgmlD3d12GdnPrefillV4SplitF32DxilSize;
                const HRESULT ghr4s = g.device->CreateComputePipelineState(
                    &pd4s, IID_PPV_ARGS(&g.pso_gdn_prefill_v4_split));
                if (FAILED(ghr4s)) {
                    log_output(
                        std::string("[xllama] d3d12: gdn_prefill_v4_split PSO unavailable: ") +
                        d3d12c::hr_message("CreateComputePipelineState", ghr4s) +
                        " (falling back to non-split v4)\n");
                    g.pso_gdn_prefill_v4_split.Reset();
                } else {
                    pso_ok = true;
                    g.gdn_prefill_v4_split_ready = true;
                }
            }
                #endif
        }
            #endif
            #ifdef XLLAMA_D3D12_HAS_GDN_DECODE_T1
        if (g.gdn_decode_t1 && g.gdn_prefill_v2 && g.gdn_prefill_v2_ready) {
            // T == 1 decode: dedicated single-token recurrence, same root
            // signature/constants/binds as v2; dispatch selects it first.
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd5 = {};
            pd5.pRootSignature = g.root.Get();
            pd5.CS.pShaderBytecode = kGgmlD3d12GdnDecodeF32Dxil;
            pd5.CS.BytecodeLength = kGgmlD3d12GdnDecodeF32DxilSize;
            const HRESULT ghr5 =
                g.device->CreateComputePipelineState(&pd5, IID_PPV_ARGS(&g.pso_gdn_decode_t1));
            if (FAILED(ghr5)) {
                log_output(std::string("[xllama] d3d12: gdn_decode_t1 PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr5) +
                           " (falling back to v2)\n");
                g.pso_gdn_decode_t1.Reset();
            } else {
                g.gdn_decode_t1_ready = true;
            }
        }
            #else
        g.gdn_decode_t1 = false;
            #endif
            #ifdef XLLAMA_D3D12_HAS_GDN_DECODE_F16STATE
        if (g.gdn_state16 && g.gdn_decode_t1 && g.gdn_decode_t1_ready && g.pso_gdn_decode_t1) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd6 = {};
            pd6.pRootSignature = g.root.Get();
            pd6.CS.pShaderBytecode = kGgmlD3d12GdnDecodeF16StateDxil;
            pd6.CS.BytecodeLength = kGgmlD3d12GdnDecodeF16StateDxilSize;
            const HRESULT ghr6 =
                g.device->CreateComputePipelineState(&pd6, IID_PPV_ARGS(&g.pso_gdn_decode_f16state));
            if (FAILED(ghr6)) {
                log_output(std::string("[xllama] d3d12: gdn_decode_f16state PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr6) +
                           " (falling back to F32 state)\n");
                g.pso_gdn_decode_f16state.Reset();
            } else {
                g.gdn_decode_f16state_ready = true;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC pd7 = {};
            pd7.pRootSignature = g.root.Get();
            pd7.CS.pShaderBytecode = kGgmlD3d12GdnDecodeF16SeedDxil;
            pd7.CS.BytecodeLength = kGgmlD3d12GdnDecodeF16SeedDxilSize;
            const HRESULT ghr7 =
                g.device->CreateComputePipelineState(&pd7, IID_PPV_ARGS(&g.pso_gdn_decode_f16seed));
            if (FAILED(ghr7)) {
                log_output(std::string("[xllama] d3d12: gdn_decode_f16seed PSO unavailable: ") +
                           d3d12c::hr_message("CreateComputePipelineState", ghr7) + "\n");
                g.pso_gdn_decode_f16seed.Reset();
            } else {
                g.gdn_decode_f16seed_ready = true;
            }
        }
            #else
        g.gdn_state16 = false;
            #endif
        if (pso_ok) {
            // Fixed U scratch: 64 workgroups x (64 tokens x 128) floats.
            // supports_op refuses Hv * n_seqs above this; see the GDN case.
            std::string serr;
            g.gdn_scratch = d3d12c::create_buffer(
                g.device.Get(), 64ull * 64ull * 128ull * 4ull, D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                "gdn_scratch", &serr);
            if (g.gdn_scratch) {
                g.gdn_scratch_va = g.gdn_scratch->GetGPUVirtualAddress();
                g.gdn_prefill_ready = true;
            } else {
                log_output("[xllama] d3d12: gdn_prefill scratch unavailable: " + serr + "\n");
                g.pso_gdn_prefill.Reset();
                g.pso_gdn_prefill_v2.Reset();
                g.pso_gdn_prefill_v3.Reset();
                g.pso_gdn_prefill_v4.Reset();
                g.pso_gdn_prefill_v4_split.Reset();
                g.pso_gdn_decode_t1.Reset();
                g.gdn_prefill_v2_ready = false;
                g.gdn_prefill_v3_ready = false;
                g.gdn_prefill_v4_ready = false;
                g.gdn_prefill_v4_split_ready = false;
                g.gdn_decode_t1_ready = false;
            }
        }
        if (!g.gdn_prefill_ready) {
            g.gdn_prefill = false;
            g.gdn_prefill_v2 = false;
            g.gdn_prefill_v2_ready = false;
            g.gdn_prefill_v3_ready = false;
            g.gdn_prefill_v4_ready = false;
            g.gdn_prefill_v4_split_ready = false;
            g.gdn_split = false;
            g.gdn_decode = false;
            g.gdn_decode_t1 = false;
            g.gdn_decode_t1_ready = false;
        }
    }
    log_output(
        std::string("[xllama] d3d12: gdn_prefill=") + (g.gdn_prefill ? "1" : "0") +
        " ready=" + (g.gdn_prefill_ready ? "1" : "0") + " v2=" + (g.gdn_prefill_v2 ? "1" : "0") +
        " v2ready=" + (g.gdn_prefill_v2_ready ? "1" : "0") + " split=" + (g.gdn_split ? "1" : "0") +
        " v3ready=" + (g.gdn_prefill_v3_ready ? "1" : "0") + " v4=" + std::to_string(g.gdn_v4) +
        " v4ready=" + (g.gdn_prefill_v4_ready ? "1" : "0") + " v4splitready=" +
        (g.gdn_prefill_v4_split_ready ? "1" : "0") + " decode=" + (g.gdn_decode ? "1" : "0") +
        " decode_t1=" + (g.gdn_decode_t1 ? "1" : "0") +
        " t1ready=" + (g.gdn_decode_t1_ready ? "1" : "0") +
        " phase_mask=" + std::to_string(g.gdn_phase_mask) + "\n");
        #endif
    if (SUCCEEDED(g.queue->GetTimestampFrequency(&g.ts_freq)) && g.ts_freq > 0) {
        for (int i = 0; i < 2; ++i) {
            D3D12_QUERY_HEAP_DESC qhd = {};
            qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            qhd.Count = 2;
            g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&g.slots[i].ts));
            g.slots[i].ts_rb = d3d12c::create_buffer(g.device.Get(), 256, D3D12_HEAP_TYPE_READBACK,
                                                     D3D12_RESOURCE_FLAG_NONE,
                                                     D3D12_RESOURCE_STATE_COPY_DEST, "ts_rb", &err);
            if (!g.slots[i].ts || !g.slots[i].ts_rb) {
                g.slots[i].ts.Reset();
                g.slots[i].ts_rb.Reset();
                err.clear();
                if (i == 1 && g.async_ring > 1) {
                    // Slot 1 without timestamps would poison gpu_ms validity;
                    // fall back to the synchronous ring instead.
                    g.async_ring = 1;
                    log_output("[xllama] d3d12: slot 1 timestamps unavailable, async_ring=1\n");
                }
            }
        }
    }
    g.dispatch_timing = d3d12_flag_enabled(read_local_text("d3d12-dispatch-timing.txt"));
    log_output(std::string("[xllama] d3d12: dispatch_timing=") + (g.dispatch_timing ? "1" : "0") +
               "\n");
    g.profile = d3d12_flag_enabled(read_local_text("d3d12-backend-profile.txt"));
    g.fence_spin = !d3d12_flag_enabled(read_local_text("d3d12-fence-event.txt"));
    // One S (SM 5.1): the GPU greedy argmax is default-on (the host sampler
    // otherwise copies the whole logits row into a token-data vector).
    g.gpu_argmax = g.shader_model == 0x51
                       ? !knob_opt_out("d3d12-gpu-argmax.txt")
                       : d3d12_flag_enabled(read_local_text("d3d12-gpu-argmax.txt"));
    g.get_rows_kv = !knob_opt_out("d3d12-getrows-kv.txt");
    log_output(std::string("[xllama] d3d12: backend_profile=") + (g.profile ? "1" : "0") +
               " fence_spin=" + (g.fence_spin ? "1" : "0") +
               " fence_timeout_ms=" + std::to_string(g.fence_timeout_ms) +
               " cols2=" + (g.cols2 ? "1" : "0") + " async_ring=" + std::to_string(g.async_ring) +
               " gpu_argmax=" + (g.gpu_argmax ? "1" : "0") + "\n");
    g.staging = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_UPLOAD,
                                      D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ,
                                      "staging", &err);
    g.readback = d3d12c::create_buffer(g.device.Get(), kStagingBytes, D3D12_HEAP_TYPE_READBACK,
                                       D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                       "readback", &err);
    if (!g.staging || !g.readback)
        return false;
    void* p = nullptr;
    if (FAILED(g.staging->Map(0, nullptr, &p)))
        return false;
    g.staging_ptr = static_cast<std::uint8_t*>(p);
    if (FAILED(g.readback->Map(0, nullptr, &p)))
        return false;
    g.readback_ptr = static_cast<std::uint8_t*>(p);
    return true;
}

Gpu& gpu() {
    static Gpu g;
    static std::once_flag once;
    std::call_once(once, [] { g.ok = init_gpu(g); });
    return g;
}

void append_removed_reason(Gpu& g) {
    if (g.device) {
        const HRESULT reason = g.device->GetDeviceRemovedReason();
        if (FAILED(reason))
            g.last_error +=
                std::string(" reason=") + d3d12c::hr_message("GetDeviceRemovedReason", reason);
    }
}

// Wait until the single monotonic backend fence reaches `v` (spin or event,
// with the fence_timeout_ms deadline in both variants: a stuck GPU must fail
// the case, not hang the process). Caller holds g.mu. On success the wait
// duration in milliseconds is reported through wait_ms_out when given; a
// removed device (GetCompletedValue == UINT64_MAX) is a failure, not a wait.
bool wait_fence_value(Gpu& g, UINT64 v, double* wait_ms_out) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(g.fence_timeout_ms);
    bool ok = true;
    if (g.fence_spin) {
        for (unsigned spins = 0; g.backend_fence->GetCompletedValue() < v; ++spins) {
            if ((spins & 1023u) == 0 && clock::now() >= deadline) {
                g.last_error = "fence timeout";
                ok = false;
                break;
            }
            YieldProcessor();
        }
    } else if (g.backend_fence->GetCompletedValue() < v) {
        g.backend_fence->SetEventOnCompletion(v, g.backend_fence_event.h);
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
        const DWORD wait = static_cast<DWORD>(std::max<std::int64_t>(0, left));
        if (WaitForSingleObject(g.backend_fence_event.h, wait) != WAIT_OBJECT_0) {
            g.last_error = "fence timeout";
            ok = false;
        }
    }
    if (wait_ms_out)
        *wait_ms_out = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    if (ok && g.backend_fence->GetCompletedValue() == UINT64_MAX) {
        g.last_error = "device removed (fence UINT64_MAX)";
        ok = false;
    }
    if (!ok)
        append_removed_reason(g);
    return ok;
}

// Record into slot 0 and run it to completion. Caller holds g.mu with no
// graph batch in flight (non-graph paths only; graph submissions go through
// submit_ops). `stats` receives the record and execute+wait times.
template <typename F> bool run_now(Gpu& g, F&& record, D3d12PhaseStats* stats = nullptr) {
    using clock = std::chrono::steady_clock;
    auto& slot = g.slots[0];
    if (slot.in_flight) {
        // Unreachable while graph_compute drains before returning, but never
        // Reset an allocator whose list may still be executing.
        double drained_ms = 0.0;
        if (!wait_fence_value(g, slot.fence_value, &drained_ms))
            return false;
        slot.in_flight = false;
    }
    const auto t0 = clock::now();
    slot.alloc->Reset();
    slot.cl->Reset(slot.alloc.Get(), nullptr);
    record(slot.cl.Get());
    slot.cl->Close();
    const auto t1 = clock::now();
    ID3D12CommandList* lists[] = {slot.cl.Get()};
    g.queue->ExecuteCommandLists(1, lists);
    const auto t2 = clock::now();
    const UINT64 v = ++g.backend_fence_value;
    const bool signal_ok = SUCCEEDED(g.queue->Signal(g.backend_fence.Get(), v));
    const auto t2b = clock::now();
    double wait_ms = 0.0;
    bool ok = signal_ok;
    if (signal_ok) {
        ok = wait_fence_value(g, v, &wait_ms);
        slot.fence_value = v;
        slot.in_flight = !ok; // a timed-out fence stays poisoned, never reused blind
    } else {
        append_removed_reason(g);
    }
    if (stats) {
        const double signal_ms = std::chrono::duration<double, std::milli>(t2b - t2).count();
        stats->record_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats->submit_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        stats->fence_ms += signal_ms + wait_ms;
        // Kept for the existing logs and parsers: submit + fence, measured once.
        stats->exec_wait_ms +=
            std::chrono::duration<double, std::milli>(t2 - t1).count() + signal_ms + wait_ms;
        ++stats->submissions;
    }
    return ok;
}

// --- Buffers ---

struct BufCtx {
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    std::uint8_t* host = nullptr; // mapped pointer (D3D12_Host only)
    bool is_host = false;
    std::size_t size = 0;
};

// Host buffers are registered so a CPU pointer (the logits row) can be mapped
// back to its resource VA for the GPU argmax. The containers are leaked on
// purpose: buffers may be freed during app shutdown, after static destructors.
std::vector<BufCtx*>& host_buf_registry() {
    static auto* v = new std::vector<BufCtx*>();
    return *v;
}
std::mutex& host_buf_registry_mutex() {
    static auto* m = new std::mutex();
    return *m;
}

void* buf_base(ggml_backend_buffer_t b) {
    auto* c = static_cast<BufCtx*>(b->context);
    return c->is_host ? static_cast<void*>(c->host)
                      : reinterpret_cast<void*>(static_cast<std::uintptr_t>(c->va));
}

void buf_free(ggml_backend_buffer_t b) {
    auto* c = static_cast<BufCtx*>(b->context);
    if (c->is_host) {
        std::lock_guard<std::mutex> lk(host_buf_registry_mutex());
        auto& v = host_buf_registry();
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (*it == c) {
                v.erase(it);
                break;
            }
        }
    }
    delete c;
}

std::size_t tensor_offset(const ggml_tensor* t) {
    return static_cast<std::size_t>(static_cast<const std::uint8_t*>(t->data) -
                                    static_cast<const std::uint8_t*>(buf_base(t->buffer)));
}

D3D12_GPU_VIRTUAL_ADDRESS tensor_va(const ggml_tensor* t) {
    return static_cast<BufCtx*>(t->buffer->context)->va + tensor_offset(t);
}

// D3D12_Host: plain memory.
void host_memset(ggml_backend_buffer_t, ggml_tensor* t, uint8_t v, size_t off, size_t size) {
    std::memset(static_cast<std::uint8_t*>(t->data) + off, v, size);
}
void host_set(ggml_backend_buffer_t, ggml_tensor* t, const void* data, size_t off, size_t size) {
    std::memcpy(static_cast<std::uint8_t*>(t->data) + off, data, size);
}
void host_get(ggml_backend_buffer_t, const ggml_tensor* t, void* data, size_t off, size_t size) {
    std::memcpy(data, static_cast<const std::uint8_t*>(t->data) + off, size);
}
bool host_cpy(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
    if (!ggml_backend_buffer_is_host(src->buffer))
        return false;
    std::memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;
}
void host_clear(ggml_backend_buffer_t b, uint8_t v) {
    std::memset(static_cast<BufCtx*>(b->context)->host, v, b->size);
}

const ggml_backend_buffer_i kHostBufIface = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ host_memset,
    /* .set_tensor    = */ host_set,
    /* .get_tensor    = */ host_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ host_cpy,
    /* .clear         = */ host_clear,
    /* .reset         = */ nullptr,
};

// D3D12_Weights: DEFAULT heap, filled through the staging ring. The buffer
// stays in COMMON; buffers promote implicitly to COPY_DEST / shader read and
// decay back at the end of each submission.
void weights_write(ggml_backend_buffer_t b, std::size_t dst_off, const void* data, std::size_t size,
                   int fill) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    auto* c = static_cast<BufCtx*>(b->context);
    for (std::size_t done = 0; done < size;) {
        const std::size_t chunk = std::min<std::size_t>(size - done, kStagingBytes);
        if (data)
            std::memcpy(g.staging_ptr, static_cast<const std::uint8_t*>(data) + done, chunk);
        else
            std::memset(g.staging_ptr, fill, chunk);
        run_now(g, [&](ID3D12GraphicsCommandList* cl) {
            cl->CopyBufferRegion(c->res.Get(), dst_off + done, g.staging.Get(), 0, chunk);
        });
        done += chunk;
    }
}
// Pre-dequantized F16 copy of a quantized GEMM weight. The tensor keeps its
// packed bytes for the narrow/MMV kernels; the mirror is only read by the F16
// vec2 GEMM, which avoids the per-block dequant work in the inner loop.
struct F16Mirror {
    const ggml_tensor* t = nullptr;
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
};
std::mutex& f16_mirror_mutex() {
    static std::mutex m;
    return m;
}
std::vector<F16Mirror>& f16_mirror_table() {
    static std::vector<F16Mirror> v;
    return v;
}
D3D12_GPU_VIRTUAL_ADDRESS f16_mirror_va(const ggml_tensor* t) {
    std::lock_guard<std::mutex> lk(f16_mirror_mutex());
    for (const F16Mirror& m : f16_mirror_table())
        if (m.t == t)
            return m.va;
    return 0;
}
bool f16_mirror_eligible(const ggml_tensor* t) {
    if (!gpu().gemm_f16mirror || !t || t->ne[2] != 1 || t->ne[3] != 1 ||
        ggml_nelements(t) <= 0)
        return false;
    if (t->name[0] && std::strstr(t->name, "token_embd"))
        return false;
    return t->type == GGML_TYPE_Q8_0 && t->ne[0] % 32 == 0;
}
// Dequantize the packed blocks into the F16 mirror through the staging ring.
void f16_mirror_upload(const ggml_tensor* t, const void* data) {
    Gpu& g = gpu();
    const ggml_type_traits* tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float)
        return;
    const std::size_t k = static_cast<std::size_t>(t->ne[0]);
    const std::size_t rows = static_cast<std::size_t>(t->ne[1]);
    const std::size_t row_src = static_cast<std::size_t>(t->nb[1]);
    if (k == 0 || rows == 0)
        return;
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    {
        std::lock_guard<std::mutex> lk(f16_mirror_mutex());
        for (const F16Mirror& m : f16_mirror_table())
            if (m.t == t) {
                res = m.res;
                va = m.va;
                break;
            }
        if (!res) {
            std::string err;
            const std::size_t bytes = rows * k * 2u + 16u;
            res = d3d12c::create_buffer(g.device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT,
                                        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
                                        "D3D12_F16Mirror", &err);
            if (res) {
                va = res->GetGPUVirtualAddress();
                F16Mirror m;
                m.t = t;
                m.res = res;
                m.va = va;
                f16_mirror_table().push_back(m);
            } else {
                log_output("[xllama] d3d12: f16 mirror allocation failed: " + err + "\n");
            }
        }
    }
    if (!res)
        return;
    const std::size_t chunk_elems = std::max<std::size_t>(1, (4u << 20));
    const std::size_t rows_per = std::max<std::size_t>(1, chunk_elems / k);
    std::vector<float> fbuf;
    std::vector<std::uint8_t> hbuf;
    for (std::size_t r0 = 0; r0 < rows;) {
        const std::size_t rn = std::min(rows_per, rows - r0);
        fbuf.resize(rn * k);
        for (std::size_t i = 0; i < rn; ++i) {
            const std::uint8_t* src =
                static_cast<const std::uint8_t*>(data) + (r0 + i) * row_src;
            tr->to_float(src, fbuf.data() + i * k, static_cast<std::int64_t>(k));
        }
        hbuf.resize(rn * k * 2u);
        auto* dst = reinterpret_cast<std::uint16_t*>(hbuf.data());
        for (std::size_t i = 0; i < rn * k; ++i)
            dst[i] = ggml_fp32_to_fp16(fbuf[i]);
        std::lock_guard<std::mutex> lock(g.mu);
        for (std::size_t done = 0; done < hbuf.size();) {
            const std::size_t chunk = std::min<std::size_t>(hbuf.size() - done, kStagingBytes);
            std::memcpy(g.staging_ptr, hbuf.data() + done, chunk);
            const std::size_t off = r0 * k * 2u + done;
            run_now(g, [&](ID3D12GraphicsCommandList* cl) {
                cl->CopyBufferRegion(res.Get(), off, g.staging.Get(), 0, chunk);
            });
            done += chunk;
        }
        r0 += rn;
    }
}
// F16 shadow of a fused GDN state row (decode reads/writes the shadow; the
// F32 row is converted into it after each prefill).
struct GdnState16 {
    D3D12_GPU_VIRTUAL_ADDRESS row_va = 0;
    ComPtr<ID3D12Resource> res;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    std::uint32_t elems = 0;
};
std::mutex& gdn_state16_mutex() {
    static std::mutex m;
    return m;
}
std::vector<GdnState16>& gdn_state16_table() {
    static std::vector<GdnState16> v;
    return v;
}
std::unordered_set<D3D12_GPU_VIRTUAL_ADDRESS>& gdn_state16_seeded() {
    static std::unordered_set<D3D12_GPU_VIRTUAL_ADDRESS> v;
    return v;
}
D3D12_GPU_VIRTUAL_ADDRESS gdn_state16_for(const ggml_tensor* row, std::uint32_t* elems_out) {
    if (!row || !row->buffer)
        return 0;
    const std::uint32_t elems = static_cast<std::uint32_t>(ggml_nelements(row));
    if (elems == 0 || elems % 8u != 0)
        return 0;
    const D3D12_GPU_VIRTUAL_ADDRESS row_va = tensor_va(row);
    if (row_va == 0)
        return 0;
    std::lock_guard<std::mutex> lk(gdn_state16_mutex());
    for (const GdnState16& s : gdn_state16_table())
        if (s.row_va == row_va) {
            if (elems_out)
                *elems_out = s.elems;
            return s.va;
        }
    Gpu& g = gpu();
    std::string err;
    ComPtr<ID3D12Resource> res = d3d12c::create_buffer(
        g.device.Get(), static_cast<UINT64>(elems) * 2ull + 16ull, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, "D3D12_GdnState16", &err);
    if (!res) {
        log_output("[xllama] d3d12: gdn state16 allocation failed: " + err + "\n");
        return 0;
    }
    GdnState16 s;
    s.row_va = row_va;
    s.res = res;
    s.va = res->GetGPUVirtualAddress();
    s.elems = elems;
    gdn_state16_table().push_back(s);
    if (elems_out)
        *elems_out = elems;
    return s.va;
}
void gdn_state16_mark_seeded(D3D12_GPU_VIRTUAL_ADDRESS va) {
    std::lock_guard<std::mutex> lk(gdn_state16_mutex());
    gdn_state16_seeded().insert(va);
}
bool gdn_state16_is_seeded(D3D12_GPU_VIRTUAL_ADDRESS va) {
    std::lock_guard<std::mutex> lk(gdn_state16_mutex());
    return gdn_state16_seeded().count(va) != 0;
}
void gdn_state16_clear_seeded() {
    std::lock_guard<std::mutex> lk(gdn_state16_mutex());
    gdn_state16_seeded().clear();
}
void weights_memset(ggml_backend_buffer_t b, ggml_tensor* t, uint8_t v, size_t off, size_t size) {
    weights_write(b, tensor_offset(t) + off, nullptr, size, v);
}
void weights_set(ggml_backend_buffer_t b, ggml_tensor* t, const void* data, size_t off,
                 size_t size) {
    if (off == 0 && size == ggml_nbytes(t) && f16_mirror_eligible(t))
        f16_mirror_upload(t, data);
    const bool repack = t->type == GGML_TYPE_Q6_K && gpu().repack_q6k && off == 0 &&
                        size == ggml_nbytes(t) &&
                        !(t->name[0] && std::strstr(t->name, "token_embd"));
    if (repack) {
        constexpr std::size_t kQ6kSrc = 210, kQ6kDst = 212;
        const std::size_t blocks = size / kQ6kSrc;
        const std::size_t per_chunk = std::max<std::size_t>(1, (8u << 20) / kQ6kDst);
        std::vector<std::uint8_t> tmp(per_chunk * kQ6kDst);
        for (std::size_t at = 0; at < blocks;) {
            const std::size_t n = std::min(per_chunk, blocks - at);
            for (std::size_t i = 0; i < n; ++i) {
                std::memcpy(tmp.data() + i * kQ6kDst,
                            static_cast<const std::uint8_t*>(data) + (at + i) * kQ6kSrc, kQ6kSrc);
                tmp[i * kQ6kDst + 210] = 0;
                tmp[i * kQ6kDst + 211] = 0;
            }
            weights_write(b, tensor_offset(t) + at * kQ6kDst, tmp.data(), n * kQ6kDst, 0);
            at += n;
        }
        return;
    }
    weights_write(b, tensor_offset(t) + off, data, size, 0);
}
void weights_get(ggml_backend_buffer_t b, const ggml_tensor* t, void* data, size_t off,
                 size_t size) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    auto* c = static_cast<BufCtx*>(b->context);
    const std::size_t src_off = tensor_offset(t) + off;
    for (std::size_t done = 0; done < size;) {
        const std::size_t chunk = std::min<std::size_t>(size - done, kStagingBytes);
        run_now(g, [&](ID3D12GraphicsCommandList* cl) {
            cl->CopyBufferRegion(g.readback.Get(), 0, c->res.Get(), src_off + done, chunk);
        });
        std::memcpy(static_cast<std::uint8_t*>(data) + done, g.readback_ptr, chunk);
        done += chunk;
    }
}
void weights_clear(ggml_backend_buffer_t b, uint8_t v) {
    weights_write(b, 0, nullptr, b->size, v);
}
// Same-buffer copy for the device heaps (KV defrag): one CopyBufferRegion
// instead of a staging round trip. Cross-buft copies fall back to ggml.
bool gpu_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor* src, ggml_tensor* dst) {
    if (src->buffer->buft != dst->buffer->buft)
        return false;
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst) ||
        ggml_nbytes(src) != ggml_nbytes(dst))
        return false;
    auto* sc = static_cast<BufCtx*>(src->buffer->context);
    auto* dc = static_cast<BufCtx*>(dst->buffer->context);
    if (!sc->res || !dc->res || sc->is_host || dc->is_host)
        return false;
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    const std::size_t bytes = ggml_nbytes(src);
    const std::size_t src_off = tensor_offset(src);
    const std::size_t dst_off = tensor_offset(dst);
    run_now(g, [&](ID3D12GraphicsCommandList* cl) {
        cl->CopyBufferRegion(dc->res.Get(), dst_off, sc->res.Get(), src_off, bytes);
    });
    return true;
}

// Greedy argmax over a host-visible logits row: one dispatch + a 4-byte
// readback. Matches llama_sampler_init_greedy's first-wins scan, including
// its NaN-at-index-0 behavior. The resource reference keeps the logits VA
// alive if another thread frees the backend buffer during the dispatch.
int32_t xllama_argmax(const float* logits, int32_t n) {
    if (logits == nullptr || n <= 0)
        return -1;
    Gpu& g = gpu();
    if (!g.ok || !g.root || !g.readback)
        return -1;
    ComPtr<ID3D12Resource> host_res;
    D3D12_GPU_VIRTUAL_ADDRESS host_va = 0;
    {
        std::lock_guard<std::mutex> lk(host_buf_registry_mutex());
        const auto* lo = reinterpret_cast<const std::uint8_t*>(logits);
        const auto* hi = lo + static_cast<std::size_t>(n) * sizeof(float);
        for (BufCtx* b : host_buf_registry()) {
            if (b->is_host && lo >= b->host && hi <= b->host + b->size) {
                const std::size_t off = static_cast<std::size_t>(lo - b->host);
                host_va = b->va + off;
                host_res = b->res;
                break;
            }
        }
    }
    if (!host_res)
        return -1;
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.gpu_argmax)
        return -1;
    if (!g.argmax_out) {
        std::string err;
        g.argmax_out = d3d12c::create_buffer(g.device.Get(), 16, D3D12_HEAP_TYPE_DEFAULT,
                                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                             D3D12_RESOURCE_STATE_COMMON, "argmax_out", &err);
        if (!g.argmax_out) {
            log_output("[xllama] d3d12: argmax buffer unavailable: " + err + "\n");
            return -1;
        }
        g.argmax_out_va = g.argmax_out->GetGPUVirtualAddress();
    }
    static ID3D12PipelineState* pso = nullptr;
    if (!pso) {
        #ifdef XLLAMA_D3D12_HAS_ARGMAX
        pso = create_raw_pso(g, kGgmlD3d12ArgmaxF32Dxil, kGgmlD3d12ArgmaxF32DxilSize);
        #endif
    }
    if (!pso)
        return -1;
    std::uint32_t c[8] = {static_cast<std::uint32_t>(n), 0, 0, 0, 0, 0, 0, 0};
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    const bool ok = run_now(g, [&](ID3D12GraphicsCommandList* cl) {
        cl->SetComputeRootSignature(g.root.Get());
        cl->SetPipelineState(pso);
        cl->SetComputeRoot32BitConstants(0, 8, c, 0);
        cl->SetComputeRootShaderResourceView(1, host_va);
        cl->SetComputeRootUnorderedAccessView(2, g.argmax_out_va);
        cl->Dispatch(1, 1, 1);
        cl->ResourceBarrier(1, &uav);
        cl->CopyBufferRegion(g.readback.Get(), 0, g.argmax_out.Get(), 0, sizeof(std::uint32_t));
    });
    if (!ok)
        return -1;
    std::uint32_t idx = 0;
    std::memcpy(&idx, g.readback_ptr, sizeof(idx));
    return idx < static_cast<std::uint32_t>(n) ? static_cast<int32_t>(idx) : -1;
}

const ggml_backend_buffer_i kWeightsBufIface = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ weights_memset,
    /* .set_tensor    = */ weights_set,
    /* .get_tensor    = */ weights_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ weights_clear,
    /* .reset         = */ nullptr,
};
const ggml_backend_buffer_i kKvBufIface = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ weights_memset,
    /* .set_tensor    = */ weights_set,
    /* .get_tensor    = */ weights_get,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ gpu_cpy_tensor,
    /* .clear         = */ weights_clear,
    /* .reset         = */ nullptr,
};

// --- Buffer types ---

ggml_backend_dev_t device_ptr();

const char* host_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Host";
}
const char* weights_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_Weights";
}
const char* kv_buft_name(ggml_backend_buffer_type_t) {
    return "D3D12_KV";
}
size_t buft_alignment(ggml_backend_buffer_type_t) {
    return 256;
}
bool buft_is_host_true(ggml_backend_buffer_type_t) {
    return true;
}
// The Q4_0/Q6_K kernels read whole aligned dwords, up to 2 bytes past a
// tensor's last block; root descriptors have no bounds check, so pad.
size_t weights_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* t) {
    const bool repack = t->type == GGML_TYPE_Q6_K && gpu().repack_q6k &&
                        !(t->name[0] && std::strstr(t->name, "token_embd"));
    const size_t pad = repack ? 2 * (ggml_nelements(t) / 256) : 0;
    return ggml_nbytes(t) + pad + 16;
}

ggml_backend_buffer_t alloc_buf(ggml_backend_buffer_type_t buft, size_t size, bool host,
                                bool uav = false) {
    Gpu& g = gpu();
    if (!g.ok)
        return nullptr;
    size = std::max<size_t>(size, 256);
    auto* c = new BufCtx;
    c->is_host = host;
    c->size = size;
    std::string err;
    if (host) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_CUSTOM;
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        c->res = d3d12c::create_buffer_props(
            g.device.Get(), size, hp, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Host", &err);
        void* p = nullptr;
        if (c->res && SUCCEEDED(c->res->Map(0, nullptr, &p)))
            c->host = static_cast<std::uint8_t*>(p);
    } else {
        c->res = d3d12c::create_buffer(
            g.device.Get(), size, D3D12_HEAP_TYPE_DEFAULT,
            uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON, uav ? "D3D12_KV" : "D3D12_Weights", &err);
    }
    if (!c->res || (host && !c->host)) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: allocation of %zu bytes failed: %s\n",
                      size, err.c_str());
        log_output(msg);
        delete c;
        return nullptr;
    }
    c->va = c->res->GetGPUVirtualAddress();
    if (size >= (1u << 20)) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12: %s buffer %.1f MiB\n",
                      host ? "D3D12_Host" : (uav ? "D3D12_KV" : "D3D12_Weights"),
                      static_cast<double>(size) / 1048576.0);
        log_output(msg);
    }
    if (host) {
        std::lock_guard<std::mutex> lk(host_buf_registry_mutex());
        host_buf_registry().push_back(c);
    }
    return ggml_backend_buffer_init(
        buft, host ? kHostBufIface : (uav ? kKvBufIface : kWeightsBufIface), c, size);
}

ggml_backend_buffer_t host_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    // The Q8_0 kernels issue a 4-byte read past the last block; keep 16 B of
    // headroom so the root SRV never reads past the resource.
    return alloc_buf(buft, size + 16, true);
}
ggml_backend_buffer_t weights_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, false);
}
ggml_backend_buffer_t kv_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    return alloc_buf(buft, size, false, true);
}
size_t kv_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor* t) {
    return ggml_nbytes(t) + 16;
}

ggml_backend_buffer_type kHostBuft = {
    /* .iface = */
    {
        /* .get_name         = */ host_buft_name,
        /* .alloc_buffer     = */ host_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ buft_is_host_true,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};
ggml_backend_buffer_type kWeightsBuft = {
    /* .iface = */
    {
        /* .get_name         = */ weights_buft_name,
        /* .alloc_buffer     = */ weights_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ weights_alloc_size,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ nullptr,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};
// D3D12_KV: DEFAULT heap with UAV access for the KV cache. SET_ROWS/ROPE
// write it and FLASH_ATTN reads it; DEFAULT avoids the CPU-snooped host
// heap, which is roughly 0.4x for GPU reads. Opt-in via
// d3d12-kv-device.txt so a regression can fall back to D3D12_Host.
ggml_backend_buffer_type kKvBuft = {
    /* .iface = */
    {
        /* .get_name         = */ kv_buft_name,
        /* .alloc_buffer     = */ kv_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ kv_alloc_size,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ nullptr,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

// Called from the clip.cpp patch (patches/0009): the mmproj is immutable, so
// allocate its 556 MiB on the DEFAULT heap instead of the CPU-snooped host
// heap. The CLIP compute buffers keep the default kHostBuft.
extern "C" ggml_backend_buffer_type_t
xllama_clip_weights_buft(ggml_backend_buffer_type_t fallback) {
    return fallback == &kHostBuft ? &kWeightsBuft : fallback;
}

bool is_ours(ggml_backend_buffer_type_t buft) {
    return buft == &kHostBuft || buft == &kWeightsBuft || buft == &kKvBuft;
}

// --- Backend ---

const char* backend_name(ggml_backend_t) {
    return "D3D12";
}
void backend_free(ggml_backend_t b) {
    Gpu& g = gpu();
    {
        std::lock_guard<std::mutex> lock(g.mu);
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12: %llu graph_compute calls, %llu dispatches, %.1f ms wall "
                      "(%.1f ms GPU)\n",
                      static_cast<unsigned long long>(g.n_calls),
                      static_cast<unsigned long long>(g.n_dispatches), g.wall_ms, g.gpu_ms);
        log_output(msg);
        g.n_calls = g.n_dispatches = 0;
        g.wall_ms = g.gpu_ms = 0.0;
    }
    delete b;
}

// Grow one slot's q8 activation scratch. Caller holds g.mu and the slot is
// idle (acquired by the collector, or never submitted): reallocating a slot
// in flight would strand the GPUVirtualAddresses its list already captured.
bool ensure_xq_slot(Gpu& g, int slot_idx, std::size_t bytes) {
    auto& s = g.slots[slot_idx];
    if (bytes <= s.xq_bytes)
        return true;
    const std::size_t want = std::max<std::size_t>(bytes, std::size_t(1) << 20);
    s.xq.Reset();
    s.xq_ptr = nullptr;
    s.xq_bytes = 0;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_CUSTOM;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    std::string err;
    s.xq = d3d12c::create_buffer_props(g.device.Get(), want, hp,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "D3D12_Xq", &err);
    void* p = nullptr;
    if (!s.xq || FAILED(s.xq->Map(0, nullptr, &p))) {
        log_output("[xllama] d3d12: q8 activation scratch allocation failed: " + err + "\n");
        s.xq.Reset();
        if (slot_idx == g.cur_slot) {
            g.xq_ptr = nullptr;
            g.xq_bytes = 0;
        }
        return false;
    }
    s.xq_ptr = static_cast<std::uint8_t*>(p);
    s.xq_bytes = want;
    if (slot_idx == g.cur_slot) {
        g.xq_ptr = s.xq_ptr;
        g.xq_bytes = s.xq_bytes;
    }
    return true;
}

// The tensor that owns a node's memory (follows view chains).
const ggml_tensor* base_of(const ggml_tensor* t) {
    while (t->view_src)
        t = t->view_src;
    return t;
}

// RMS_NORM row layout the elem==1 shader can read in place: rows dense in
// ne[0], disjoint in ne[1]/ne[2]. A contiguous tensor passes as the dense
// subcase (any ne[3], the pre-existing behaviour); a strided row layout is
// admitted only single-batch (ne[3]==1). Permuted/overlapping rows and
// strided ne[3] > 1 stay on the CPU (fail-closed). The disjointness test is
// nb[1] >= ne[0]*4 over each row and s2 beyond the last row of a token.
bool rms_rows_readable(const ggml_tensor* a) {
    if (!a || a->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float))
        return false;
    if (ggml_is_contiguous(a))
        return true;
    if (a->ne[3] != 1 || a->nb[1] % 4 != 0 || a->nb[2] % 4 != 0)
        return false;
    const std::int64_t s1 = a->nb[1] / 4;
    const std::int64_t s2 = a->ne[2] > 1 ? a->nb[2] / 4 : 0;
    if (s1 > std::numeric_limits<std::uint32_t>::max() ||
        s2 > std::numeric_limits<std::uint32_t>::max() ||
        a->ne[1] > std::numeric_limits<std::uint32_t>::max())
        return false;
    return a->nb[1] >= a->ne[0] * 4 && (a->ne[2] == 1 || s2 > (a->ne[1] - 1) * s1 + a->ne[0]);
}

// One dispatch: a MUL_MAT (u1 = its quantized input) or a GET_ROWS (u1 = its
// row ids), both staged in g.xq, or a bias ADD (u1 = its f32 input, read in
// place from D3D12_Host, or staged in g.xq when it lives elsewhere).
struct Op {
    const ggml_tensor* node;
    std::size_t xq_off;         // staged input in g.xq
    std::uint32_t xq_row;       // bytes per quantized column (MUL_MAT)
    bool staged = true;         // ADD/ROPE: false = u1 is src[0] itself
    bool staged1 = true;        // SET_ROWS ids / CONCAT src1: false = t2 is the tensor
    bool uav_before = false;    // GET_ROWS reads a tensor produced earlier in this submission
    std::size_t tab_off = 0;    // ROPE: cos/sin table in g.xq
    std::size_t params_off = 0; // broadcast MUL/ADD: packed C/N in g.xq (u1)
    int n_dims = 0;             // ROPE
    int mode = 0;               // ROPE; elem 26 probe: 0 = MODE=0 float, 1 = MODE=1 half2;
                                // elem 30 ldsprobe: 0 = REG, 1 = LDS half2, 2 = LDS uint
    // 0 none, 1 RMS_NORM, 2 SiLU, 3 ADD, 4 MUL, 5 SSM_CONV, 6 SOFT_MAX,
    // 7 SWIGLU, 8 FLASH_ATTN, 9 SET_ROWS, 10 CPY, 11 CONCAT,
    // 12 fused shortconv, 13 fused shortconv state write, 21 GDN prefill, 25 SCALE,
    // 26 half2 probe (direct submit_ops only; sc_d = iters, total = threads), 27 FILL,
    // 28 GEMM F16 packed (direct submit_ops only; sc_d = n, sc_e = k_dim,
    // sc_t = ncols, sc_s = w_row_bytes, eps_bits = x_stride bytes,
    // fa_dk = y_stride floats; t0 = src[0] weights, u1 = src[1] activation),
    // 29 GEMM F16 register fragments (same constants/binds as 28),
    // 30 half2 LDS probe (direct submit_ops only; sc_d = iters, total =
    // threads, mode = 0 REG / 1 LDS half2 / 2 LDS uint+unpack; t0 = src[0]),
    // 31 GEMM F16 LDS geometry 2 (same constants/binds as 28; dispatch is
    // 64x128 supertiles, see ggml_d3d12_gemm_f16lds2.hlsl),
    // 32 4D strided copy (adds nb3 in c[8]).
    int elem = 0;
    // Fused shortconv: b*x and the recurrent state bypass the graph views.
    // fused_state_va is the read VA (elem12 and elem13's old-state slots);
    // fused_state_wr_va is elem13's write VA (the persistent slot in the
    // build_rs pattern, the same VA in the direct pattern).
    D3D12_GPU_VIRTUAL_ADDRESS fused_bx_va = 0, fused_state_va = 0, fused_state_wr_va = 0;
    D3D12_GPU_VIRTUAL_ADDRESS gdn_state16_va = 0; // F16 GDN state shadow
    D3D12_GPU_VIRTUAL_ADDRESS fused_weight_va = 0; // fused shortconv conv weight (t1)
    // Q8_0 GEMM epilogue fusion: write the final tensor (bias/residual/GELU
    // chain) from the GEMM store instead of separate ADD/UNARY dispatches.
    const ggml_tensor* epi_out = nullptr;
    // Fused RMSNorm+SCALE: node stays the RMS_NORM (input binding), elem_out
    // is the SCALE tensor that receives the output UAV.
    const ggml_tensor* elem_out = nullptr;
    std::uint32_t epi_flags = 0; // bit0 bias, bit1 residual, bit2 GELU
    D3D12_GPU_VIRTUAL_ADDRESS epi_bias_va = 0, epi_resid_va = 0;
    const ggml_tensor* hazard_read0 = nullptr; // fused shortconv auxiliary reads
    const ggml_tensor* hazard_read1 = nullptr;
    const ggml_tensor* hazard_write = nullptr; // elem13 writes the persistent state row
    std::size_t b_off = 0;   // second input staged in g.xq (ADD/MUL/X of SSM_CONV)
    std::uint32_t total = 0; // SiLU / ADD / MUL / SSM_CONV element count
    std::uint32_t rows = 0;  // RMS_NORM: rows in this tensor
    std::uint32_t eps_bits = 0;
    std::uint32_t scale_bits = 0, bias_bits = 0;          // SCALE (elem 25): op_params {s, b}
    std::uint32_t fill_bits = 0;                          // FILL (elem 27): op_params[0] value
    std::uint32_t sc_d = 0, sc_e = 0, sc_t = 0, sc_s = 0; // SSM_CONV / SOFT_MAX constants
    std::uint32_t sc_flags = 0;                           // fused shortconv flags (bit0 SiLU)
    bool has_mask = false;                                // SOFT_MAX: t1 holds a mask
    bool vec4 = false;       // elementwise vec4 PSO selected (Load4/Store4, 256 elems/group)
    bool f32x = false;       // Q4_0 F32X: u1 is raw F32, xq_row is its byte stride
    bool swap_f32x = false;  // conv_2d F32X: src[0]=activation, src[1]=F16 kernel
    bool norm_w = false;     // fused RMSNorm+MUL: multiply by the weight in t1
    bool norm_add = false;   // fused ADD+RMSNorm: read b in t2, write the sum to u1
    bool norm_b = false;     // fused LayerNorm affine: bias in t2 (flags bit1)
    bool norm_scale = false; // fused RMSNorm+SCALE: multiply by scale_bits (flags bit3)
    // RMS_NORM strided rows (elem==1 only): X at h*rms_s1 + t*rms_s2 + i with
    // h = row % rms_ne1, t = row / rms_ne1; Y stays dense. False = dense rows.
    std::uint32_t rms_s1 = 0, rms_s2 = 0, rms_ne1 = 0;
    bool rms_strided = false;
    D3D12_GPU_VIRTUAL_ADDRESS add_b_va = 0, add_sum_va = 0;
    // Batched F32 attention GEMM (CLIP): W/X strides and the 12-head batch.
    std::uint32_t af_k = 0, af_n = 0, af_m = 0, af_h = 0;
    std::uint32_t af_w1 = 0, af_w2 = 0, af_x1 = 0, af_x2 = 0;
    bool attn_f32 = false;
    // FLASH_ATTN: Q=xq_off, K/V/mask=fa_k_off/fa_v_off/b_off; mask F16 staged.
    std::size_t fa_k_off = 0, fa_v_off = 0;
    std::uint32_t fa_dk = 64, fa_mask_stride = 0;
    std::uint32_t copy_nb3 = 0; // elem 32: source nb3 in floats
    // Strided zero-copy FA: the 16 root constants (strides in bytes).
    std::uint32_t fa_c[16] = {};
    // Split-K decode FA: gid.y is the KV split and u0 is the partial buffer.
    bool fa_split = false;
    // GQA variant: gid.x is the KV head and each group serves RATIO Q heads.
    bool fa_gqa = false;
    // dk=256 decode variant (N == 1, one workgroup per Q head).
    bool fa_d256_dec = false;
    // dk=256 GQA split-K decode variant (one workgroup per KV head and split).
    bool fa_d256_gdec = false;
    // Tower variant (dk=64, no mask, GQA 1:1): dedicated PSO, same fa_c.
    bool fa_tower = false;
    // Tower48 variant (QT=48, transposed dispatch): wins over fa_tower.
    bool fa_tower48 = false;
    // Tower64 variant (QT=32, KV=64, K/V F16 in LDS): wins over tower48.
    bool fa_tower64 = false;
    // Tower attention variants for dk=64 without mask. The planner uses the
    // first ready variant in the order v3, v2, tower64, tower48, tower32.
    bool fa_tower_v2 = false;
    bool fa_tower_v3 = false;
    std::uint32_t fa_splits = 0;
    // elem 16: b is a per-token [1,1,N] scale (input attention scale).
    bool bcast_tok = false;
    bool bcast_b_staged = false; // b_off can be zero when this is the first scratch allocation
};

// Room for `count` per-dispatch timestamps in one slot. Caller holds g.mu
// and the slot is idle (about to be recorded, never in flight).
bool ensure_dts_slot(Gpu& g, int slot_idx, UINT count) {
    auto& s = g.slots[slot_idx];
    if (count <= s.dts_cap)
        return true;
    const UINT want = std::max<UINT>(count, 256);
    s.dts.Reset();
    s.dts_rb.Reset();
    s.dts_cap = 0;
    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = want;
    std::string err;
    if (FAILED(g.device->CreateQueryHeap(&qhd, IID_PPV_ARGS(&s.dts))))
        return false;
    s.dts_rb =
        d3d12c::create_buffer(g.device.Get(), ((std::size_t(want) * 8) + 255) & ~std::size_t(255),
                              D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                              D3D12_RESOURCE_STATE_COPY_DEST, "dts_rb", &err);
    if (!s.dts_rb) {
        s.dts.Reset();
        return false;
    }
    s.dts_cap = want;
    return true;
}

bool is_elem_add(const ggml_tensor* node);

// The weight a dispatch reads: src[0] for MUL_MAT / GET_ROWS, the bias for ADD.
const ggml_tensor* dispatch_weight(const ggml_tensor* node) {
    if (node->op == GGML_OP_ADD && !is_elem_add(node))
        return node->src[1];
    if (node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F16)
        return node->src[1]; // conv_2d swapped F32X: the kernel is the weight
    if (node->op == GGML_OP_SSM_CONV)
        return node->src[1]; // conv1d weight
    return node->src[0];
}

// Shared planner/profile gate for the optional Q8_0 64x128 supertile.
bool q8super_shape_ok(const Gpu& g, const ggml_tensor* node) {
    if (!g.gemm_q8super || !g.gemm_q8super_ready || !node || node->op != GGML_OP_MUL_MAT ||
        !node->src[0])
        return false;
    const ggml_tensor* w = node->src[0];
    return w->type == GGML_TYPE_Q8_0 && w->ne[0] > 0 && w->ne[1] > 0 && node->ne[1] > 0 &&
           w->ne[1] % 64 == 0 && node->ne[1] % 128 == 0 && w->ne[0] % 32 == 0 &&
           f32x_gemm_cols(g, node) == 64;
}

// A bias ADD has a 1-D F32 weight in D3D12_Weights; the new elementwise ADD
// has two same-shaped host activations and uses the t0/t1 SRVs.
bool is_elem_add(const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_ADD || !node->src[0] || !node->src[1])
        return false;
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    const bool bias =
        b->buffer && b->buffer->buft == &kWeightsBuft && b->ne[1] <= 1 && b->ne[0] == a->ne[0];
    return !bias && ggml_are_same_shape(a, b);
}

// Vision clip: ggml_mul(x, w) / ggml_add(x, b) with w/b of shape [C] broadcast
// over [C, N]. Same-shape ADD is is_elem_add; the bias ADD (Weights) is the
// other path. This is the third one, and its operand lives in D3D12_Host.
bool is_bcast_bin(const ggml_tensor* node) {
    if (!node || (node->op != GGML_OP_MUL && node->op != GGML_OP_ADD) || !node->src[0] ||
        !node->src[1])
        return false;
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32)
        return false;
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || a->nb[0] != sizeof(float) ||
        b->nb[0] != sizeof(float))
        return false;
    if (b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1 || b->ne[0] != a->ne[0])
        return false;
    const std::int64_t total = a->ne[0] * ggml_nrows(a);
    // The broadcast kernel runs 256 threads per group (kD3d12AddThreads); using
    // the 64-thread A2 bound here refused the 1080p FFN bias ADD [4304 1024].
    return a->ne[0] > 0 && a->ne[0] <= 0xffff && ggml_nrows(a) <= 0xffff && total > 0 &&
           (total + kD3d12AddThreads - 1) / kD3d12AddThreads <= kD3d12MaxGroups;
}

// A [C0,C1,N] * B [1,1,N]: one scalar per token (input attention scale).
bool is_bcast_tok(const ggml_tensor* node) {
    if (!node || node->op != GGML_OP_MUL || !node->src[0] || !node->src[1])
        return false;
    const ggml_tensor* a = node->src[0];
    const ggml_tensor* b = node->src[1];
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32)
        return false;
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_are_same_shape(a, node) ||
        a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float))
        return false;
    const std::int64_t width = a->ne[0] * a->ne[1];
    if (b->ne[0] != 1 || b->ne[1] != 1 || b->ne[3] != 1 || b->ne[2] != a->ne[2] || width <= 0 ||
        width > 0xffff || a->ne[2] <= 0 || a->ne[2] > 0xffff)
        return false;
    const std::int64_t total = width * a->ne[2];
    return total > 0 && (total + kD3d12AddThreads - 1) / kD3d12AddThreads <= kD3d12MaxGroups;
}

bool elem_total_ok_n(const ggml_tensor* node, int threads) {
    const std::int64_t total = ggml_nelements(node);
    return total > 0 && (total + threads - 1) / threads <= kD3d12MaxGroups;
}

bool elem_total_ok(const ggml_tensor* node) {
    return elem_total_ok_n(node, kD3d12ElemThreads);
}

const char* dispatch_op_name(const ggml_tensor* node) {
    switch (node->op) {
    case GGML_OP_GET_ROWS:
        return "get_rows";
    case GGML_OP_ADD:
        return is_elem_add(node) ? "add_elem" : "add";
    case GGML_OP_ROPE:
        return "rope";
    case GGML_OP_RMS_NORM:
        return "rmsnorm";
    case GGML_OP_NORM:
        return "layernorm";
    case GGML_OP_UNARY:
        if (ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS)
            return "softplus";
        if (ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)
            return "sigmoid";
        return ggml_get_unary_op(node) == GGML_UNARY_OP_GELU ? "gelu" : "silu";
    case GGML_OP_SCALE:
        return "scale";
    case GGML_OP_FILL:
        return "fill";
    case GGML_OP_IM2COL:
        return "im2col";
    case GGML_OP_UPSCALE:
        return "upscale";
    case GGML_OP_MUL:
        return "mul";
    case GGML_OP_SSM_CONV:
        return "ssm_conv";
    case GGML_OP_GATED_DELTA_NET:
        return "gdn_prefill";
    case GGML_OP_SOFT_MAX:
        return "softmax";
    case GGML_OP_GLU:
        return "swiglu";
    case GGML_OP_FLASH_ATTN_EXT:
        return "flash_attn";
    case GGML_OP_SET_ROWS:
        return "set_rows";
    case GGML_OP_CPY:
        return "cpy";
    case GGML_OP_DUP:
        return "dup";
    case GGML_OP_CONCAT:
        return "concat";
    default:
        return "mul_mat";
    }
}

// Columns of a dispatch for the profile: tokens. A ROPE node is [head_dim,
// heads, tokens], so its ne[1] is the head count.
std::int64_t dispatch_columns(const ggml_tensor* node) {
    if (node->op == GGML_OP_ROPE)
        return node->ne[2];
    if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_SOFT_MAX)
        return ggml_nrows(node);
    return node->ne[1];
}

// What a dispatch is, for the per-dispatch profile.
D3d12DispatchKind dispatch_kind(const ggml_tensor* node, bool cols2 = false, bool gemm = false,
                                bool fx = false, bool fx_gemm = false, bool attn = false) {
    const ggml_tensor* w = dispatch_weight(node);
    const Gpu& g = gpu();
    const bool q8super = q8super_shape_ok(g, node);
    D3d12DispatchKind k;
    k.columns_per_group = (gemm || fx_gemm) ? (q8super ? 128 : kD3d12GemmTile) : (cols2 ? 2 : 1);
    k.type = ggml_type_name(w->type);
    k.cols = d3d12_cols_class(dispatch_columns(node));
    if (attn) {
        k.op = "gemm_f32_attn";
        k.threads = kD3d12GemmThreads;
    } else if (fx_gemm) {
        k.op = q8super                     ? "gemm_q8super"
               : w->type == GGML_TYPE_Q4_K ? "gemm_q4k_f32x"
               : w->type == GGML_TYPE_Q6_K ? "gemm_q6k_f32x"
                                           : "gemm_q40_f32x";
        k.threads = kD3d12GemmThreads;
    } else if (gemm) {
        k.op = "gemm_q4k";
        k.threads = kD3d12GemmThreads;
    } else if (fx) {
        k.op = w->type == GGML_TYPE_Q4_K ? "mul_mat_q4k_f32x" : "mul_mat_f32x";
        k.threads = d3d12_mm_threads(w->ne[0]);
    } else if (node->op == GGML_OP_ADD) {
        k.op = is_elem_add(node) ? "add_elem" : "add";
        k.threads = is_elem_add(node) ? kD3d12ElemThreads : kD3d12AddThreads;
    } else if (node->op == GGML_OP_RMS_NORM) {
        k.op = "rmsnorm";
        k.threads = kD3d12RmsNormThreads;
    } else if (node->op == GGML_OP_NORM) {
        k.op = "layernorm";
        k.threads = kD3d12RmsNormThreads;
    } else if (node->op == GGML_OP_IM2COL) {
        k.op = "im2col";
        k.threads = kD3d12GemmThreads;
    } else if (node->op == GGML_OP_UPSCALE) {
        k.op = "upscale";
        k.threads = 256;
    } else if (node->op == GGML_OP_UNARY) {
        const bool gelu = ggml_get_unary_op(node) == GGML_UNARY_OP_GELU;
        k.op = gelu                                                ? "gelu"
               : ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS ? "softplus"
               : ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID  ? "sigmoid"
                                                                   : "silu";
        k.threads = gelu ? 128 : kD3d12ElemThreads;
    } else if (node->op == GGML_OP_SCALE) {
        k.op = "scale";
        k.threads = kD3d12ElemThreads;
    } else if (node->op == GGML_OP_FILL) {
        k.op = "fill";
        k.threads = kD3d12ElemThreads;
    } else if (node->op == GGML_OP_MUL) {
        k.op = "mul";
        k.threads = kD3d12ElemThreads;
    } else if (node->op == GGML_OP_SSM_CONV) {
        k.op = "ssm_conv";
        k.threads = kD3d12SsmConvThreads;
    } else if (node->op == GGML_OP_GATED_DELTA_NET) {
        // dst ne[2] is always 1; the token count is v's ne[2]. Label T == 1
        // dispatches gdn_decode so the profile separates them from prefill.
        k.op = (node->src[2] && node->src[2]->ne[2] == 1) ? "gdn_decode" : "gdn_prefill";
        k.threads = ((gpu().gdn_prefill_v2 && gpu().gdn_prefill_v2_ready) ||
                     gpu().gdn_prefill_v4_ready || gpu().gdn_prefill_v4_split_ready)
                        ? kD3d12GdnPrefillV2Threads
                        : kD3d12GdnPrefillThreads;
    } else if (node->op == GGML_OP_SOFT_MAX) {
        k.op = "softmax";
        k.threads = kD3d12SoftmaxThreads;
    } else if (node->op == GGML_OP_GLU) {
        k.op = "swiglu";
        k.threads = kD3d12SwigluThreads;
    } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
        k.op = "flash_attn";
        k.threads = 256;
    } else if (node->op == GGML_OP_SET_ROWS) {
        k.op = "set_rows";
        k.threads = kD3d12SetRowsThreads;
    } else if (node->op == GGML_OP_CPY) {
        k.op = "cpy";
        k.threads = kD3d12CopyThreads;
    } else if (node->op == GGML_OP_DUP) {
        k.op = "dup";
        k.threads = kD3d12CopyThreads;
    } else if (node->op == GGML_OP_CONCAT) {
        k.op = "concat";
        k.threads = kD3d12CopyThreads;
    } else if (node->op == GGML_OP_ROPE) {
        k.op = "rope";
        k.threads = kD3d12RopeThreads;
    } else if (node->op == GGML_OP_GET_ROWS) {
        k.op = "get_rows";
    } else {
        k.op = "mul_mat";
        k.threads = d3d12_mm_threads(w->ne[0]);
    }
    return k;
}

D3d12LayerKey dispatch_layer_key(const ggml_tensor* node) {
    D3d12LayerKey k;
    k.op = dispatch_op_name(node);
    const ggml_tensor* w = dispatch_weight(node);
    const char* weight = w ? w->name : "";
    k.layer = d3d12_layer_from_names(weight, node->name);
    return k;
}

// One recorded submission awaiting its fence (async ring) or just harvested
// (synchronous path). Carries everything the deferred harvest needs: the ops
// themselves and the host timings measured at record/submit time, so phase
// counters land exactly as the old post-fence block landed them.
struct SubmittedBatch {
    int slot = 0;
    std::uint64_t seq = 0; // collector-assigned submission order
    std::vector<Op> ops;
    double record_ms = 0.0;
    double submit_ms = 0.0; // ExecuteCommandLists
    double signal_ms = 0.0; // queue Signal
    bool ts_used = false;
    bool dt_used = false;
};

// Collect one fenced submission into the phase stats. Caller holds g.mu and
// has already waited this batch's fence (or a later one: fences are
// monotonic, so earlier batches are complete too and harvest in order).
bool harvest_batch(Gpu& g, const SubmittedBatch& tok, double wait_ms) {
    auto& slot = g.slots[tok.slot];
    const std::vector<Op>& ops = tok.ops;
    const bool ts = tok.ts_used;
    const bool dt = tok.dt_used;
    g.phase.record_ms += tok.record_ms;
    g.phase.submit_ms += tok.submit_ms;
    g.phase.fence_ms += tok.signal_ms + wait_ms;
    // exec_wait is submit + fence, as run_now measured it (t3 - t1). With an
    // overlapped ring the blocked wait can be near zero when earlier batches
    // already finished during staging; wait_share below clamps at zero.
    g.phase.exec_wait_ms += tok.submit_ms + tok.signal_ms + wait_ms;
    ++g.phase.submissions;
    slot.in_flight = false;
    bool ts_ok = false;
    double submission_gpu_ms = 0.0;
    if (ts && g.ts_freq > 0) {
        void* p = nullptr;
        if (SUCCEEDED(slot.ts_rb->Map(0, nullptr, &p))) {
            const auto* t = static_cast<const std::uint64_t*>(p);
            const double ms = t[1] > t[0] ? 1000.0 * static_cast<double>(t[1] - t[0]) /
                                                static_cast<double>(g.ts_freq)
                                          : 0.0;
            g.last_gpu_ms += ms;
            ts_ok = t[1] > t[0];
            if (ts_ok) {
                g.phase.gpu_ms += ms;
                submission_gpu_ms = ms;
            }
            slot.ts_rb->Unmap(0, nullptr);
        }
    }
    ++(ts_ok ? g.phase.ts_valid : g.phase.ts_missing);
    // Per-token wait share: this batch's own submit+fence minus its GPU time,
    // split over its dispatches. Synchronously harvested this is exactly the
    // old (phase.exec_wait_ms - exec_before - gpu) delta; overlapped it is
    // the time actually blocked on this fence, clamped at zero.
    const std::optional<double> wait_share =
        g.dispatch_timing && ts_ok && !ops.empty()
            ? std::optional<double>(
                  std::max(0.0, tok.submit_ms + tok.signal_ms + wait_ms - submission_gpu_ms) /
                  static_cast<double>(ops.size()))
            : std::nullopt;
    const auto use_gemm = [&](const ggml_tensor* node) {
        return g.gemm_ready && node->op == GGML_OP_MUL_MAT &&
               node->src[0]->type == GGML_TYPE_Q4_K && node->ne[1] >= kD3d12GemmTile;
    };
    const auto use_cols2 = [&](const ggml_tensor* node) {
        if (!g.cols2 || use_gemm(node) || f32x_available(g, node) || node->op != GGML_OP_MUL_MAT ||
            node->ne[1] < 2)
            return false;
        const int pi = pso_for(node->src[0]->type);
        if (pi < 0 || pi >= kPsoRequiredCount)
            return false;
        const int wide = d3d12_mm_threads(node->src[0]->ne[0]) == kD3d12MmvThreadsLong ? 1 : 0;
        return g.pso_cols2[pi][wide] != nullptr;
    };
    const bool mapped = d3d12_read_dispatch_times(
        g.dispatch_timing, dt, ops.size(), g.ts_freq,
        [&]() -> const std::uint64_t* {
            void* p = nullptr;
            const D3D12_RANGE range = {0, (ops.size() + 1) * sizeof(std::uint64_t)};
            return SUCCEEDED(slot.dts_rb->Map(0, &range, &p)) ? static_cast<const std::uint64_t*>(p)
                                                              : nullptr;
        },
        [&](std::size_t i, const std::optional<double>& ms) {
            const ggml_tensor* node = ops[i].node;
            g.phase.layer.add(dispatch_layer_key(node), ms, wait_share);
            if (!ms) {
                g.phase.dispatch.note_missing();
                return;
            }
            const ggml_tensor* w = dispatch_weight(node);
            const double bytes = node->op == GGML_OP_ADD || node->op == GGML_OP_ROPE
                                     ? static_cast<double>(ggml_nbytes(w))
                                 : node->op == GGML_OP_GET_ROWS
                                     ? static_cast<double>(w->nb[1]) * node->ne[1]
                                     : static_cast<double>(w->nb[1]) * w->ne[1];
            g.phase.dispatch.add(dispatch_kind(node, use_cols2(node), use_gemm(node),
                                               f32x_available(g, node), f32x_gemm(g, node),
                                               ops[i].attn_f32),
                                 *ms, bytes, dispatch_columns(node));
        });
    if (mapped) {
        const D3D12_RANGE none = {0, 0};
        slot.dts_rb->Unmap(0, &none);
    }
    std::uint64_t cols = 0;
    for (const Op& op : ops) {
        const std::int64_t c = dispatch_columns(op.node);
        if (c > 0)
            cols += static_cast<std::uint64_t>(c);
    }
    g.phase.columns += cols;
    g.phase.max_ops = std::max(g.phase.max_ops, static_cast<std::uint64_t>(ops.size()));
    g.phase.max_cols = std::max(g.phase.max_cols, cols);
    g.n_dispatches += ops.size();
    g.phase.dispatches += ops.size();
    return true;
}

// Record and run one submission. Caller holds g.mu. Synchronous by default
// (record, execute, signal, wait, harvest on the given slot; slot 0 for the
// direct probes). With async_submit the batch is only recorded, executed and
// signalled: the caller owns the fence wait and the harvest through the
// token, and must have acquired the slot (idle) beforehand.
// Which ops need a UAV barrier before them: dispatched ops may overlap unless
// an address-range hazard (RAW/WAR/WAW, including allocator reuse) forces a
// fence. Special ops keep the conservative two-sided fence; simple elementwise
// and F32X ops use the precise range test.
std::vector<std::uint8_t> compute_barrier_mask(const std::vector<Op>& ops) {
    struct MemRange {
        std::uintptr_t begin = 0;
        std::uintptr_t end = 0;
        bool valid = false;
    };
    const auto range_of = [](const ggml_tensor* t) {
        MemRange r;
        if (!t)
            return r;
        const ggml_tensor* b = base_of(t);
        if (!b->data)
            return r;
        r.begin = reinterpret_cast<std::uintptr_t>(b->data);
        r.end = r.begin + ggml_nbytes(b);
        r.valid = r.end > r.begin;
        return r;
    };
    const auto overlaps = [](const MemRange& a, const MemRange& b) {
        return a.valid && b.valid && a.begin < b.end && b.begin < a.end;
    };
    const auto overlaps_any = [&](const MemRange& r, const std::vector<MemRange>& ranges) {
        for (const MemRange& p : ranges)
            if (overlaps(r, p))
                return true;
        return false;
    };
    std::vector<std::uint8_t> mask(ops.size(), 0);
    std::vector<MemRange> produced_ranges;
    std::vector<MemRange> read_ranges;
    produced_ranges.reserve(ops.size());
    read_ranges.reserve(ops.size() * GGML_MAX_SRC);
    bool prev = false, prev_force = false;
    for (std::size_t oi = 0; oi < ops.size(); ++oi) {
        const Op& op = ops[oi];
        const ggml_tensor* node = op.node;
        const bool simple_elem = op.elem == 1 || op.elem == 2 || op.elem == 3 || op.elem == 4 ||
                                 op.elem == 7 || op.elem == 25;
        const bool generic =
            (op.elem == 0 && !op.attn_f32) ||
            (simple_elem && !op.norm_w && !op.norm_add && !op.bcast_tok && !op.bcast_b_staged &&
             !op.rms_strided && op.add_b_va == 0 && op.add_sum_va == 0);
        MemRange out = range_of(op.hazard_write ? op.hazard_write : node);
        MemRange input_ranges[GGML_MAX_SRC + 2];
        std::size_t input_count = 0;
        bool unknown = !out.valid;
        bool hazard = op.uav_before;
        const auto add_input = [&](const ggml_tensor* src) {
            if (!src)
                return;
            MemRange r = range_of(src);
            input_ranges[input_count++] = r;
            unknown = unknown || !r.valid;
            if (generic && overlaps_any(r, produced_ranges))
                hazard = true; // RAW
        };
        for (int si = 0; si < GGML_MAX_SRC; ++si)
            add_input(node->src[si]);
        add_input(op.hazard_read0);
        add_input(op.hazard_read1);
        if (generic) {
            if (unknown || overlaps_any(out, read_ranges) || overlaps_any(out, produced_ranges))
                hazard = true; // unknown, WAR or WAW, including allocator reuse
        }
        const bool current_force = !generic;
        if (prev && (current_force || prev_force || hazard)) {
            mask[oi] = 1;
            produced_ranges.clear();
            read_ranges.clear();
        }
        prev = true;
        prev_force = current_force || unknown;
        if (out.valid)
            produced_ranges.push_back(out);
        for (std::size_t i = 0; i < input_count; ++i)
            if (input_ranges[i].valid)
                read_ranges.push_back(input_ranges[i]);
    }
    return mask;
}

bool submit_ops(Gpu& g, const std::vector<Op>& ops, int slot_idx = 0, bool async_submit = false,
                SubmittedBatch* token_out = nullptr, bool boundary_barrier = false,
                const std::vector<std::uint8_t>* barrier_in = nullptr,
                std::vector<std::uint8_t>* barrier_out = nullptr) {
    (void)barrier_out;
    const auto vision_batch = [&]() {
        std::string s = "ops=" + std::to_string(ops.size());
        for (const Op& o : ops) {
            s += " | ";
            s += ggml_op_name(o.node->op);
            s += ":";
            s += o.node->name;
            if (o.node->op == GGML_OP_MUL_MAT && o.node->src[0]) {
                const ggml_tensor* w = o.node->src[0];
                s += "[";
                s += ggml_type_name(w->type);
                s += " " + std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]) +
                     " nc=" + std::to_string(o.node->ne[1]);
                if (o.f32x)
                    s += " f32x";
                if (o.staged)
                    s += " staged";
                s += "]";
            } else if ((o.node->op == GGML_OP_CPY || o.node->op == GGML_OP_DUP) && o.node->src[0]) {
                const ggml_tensor* src = o.node->src[0];
                s += "[src=" + std::to_string(src->ne[0]) + "x" + std::to_string(src->ne[1]) + "x" +
                     std::to_string(src->ne[2]) + " nb2=" + std::to_string(src->nb[2]) + "]";
            }
        }
        return s;
    };
    // Bring-up only: the encoder graph is split across backends and a timeout
    // does not say which dispatch hung. The last batch line is the suspect.
    if (g.vision && g.vision_oplog)
        log_output("[xllama] d3d12 vision batch " + vision_batch() + "\n");
    // Bring-up switch: one fence per dispatch. The last one-op batch line in
    // the log is the dispatch that hung, instead of a 21-op window.
    if (async_submit && !token_out)
        return false; // the async caller owns the token (and the fence wait)
    if (!async_submit && g.vision && g.vision_submit_each && ops.size() > 1) {
        for (const Op& o : ops) {
            const std::vector<Op> one{o};
            if (!submit_ops(g, one, slot_idx))
                return false;
        }
        return true;
    }
    // The text path batches about 7 dispatches per command list; a 21-op clip
    // batch is long enough to trip the console's GPU watchdog. Keep each vision
    // submission at a text-sized window.
    // In async mode the collector slices by max_ops itself (each chunk is its
    // own ring submission); the synchronous path slices here as before.
    if (!async_submit && g.vision && g.vision_max_ops > 0 &&
        ops.size() > static_cast<std::size_t>(g.vision_max_ops)) {
        const std::size_t n = static_cast<std::size_t>(g.vision_max_ops);
        for (std::size_t i = 0; i < ops.size(); i += n) {
            const std::vector<Op> chunk(ops.begin() + i, ops.begin() + std::min(i + n, ops.size()));
            if (!submit_ops(g, chunk, slot_idx))
                return false;
        }
        return true;
    }
    auto& slot_res = g.slots[slot_idx];
    const bool ts = slot_res.ts && slot_res.ts_rb;
    const bool dt =
        ts && g.dispatch_timing && ensure_dts_slot(g, slot_idx, static_cast<UINT>(ops.size() + 1));
    // A UAV barrier before each timestamp waits for the dispatch to finish, so
    // the interval between two timestamps belongs to one dispatch.
    D3D12_RESOURCE_BARRIER uav = {};
    uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    uav.UAV.pResource = nullptr;
    bool missing_pso = false;
    // GEMM and cols2 are mutually exclusive: the tile kernel reads the same
    // q8_K staging buffer but covers 64 columns per group.
    const auto use_gemm = [&](const ggml_tensor* node) {
        return g.gemm_ready && node->op == GGML_OP_MUL_MAT &&
               node->src[0]->type == GGML_TYPE_Q4_K && node->ne[1] >= kD3d12GemmTile;
    };
    // cols2 is per weight type and thread width; a missing PSO falls back to
    // the single-column kernel for that dispatch only.
    const auto use_cols2 = [&](const ggml_tensor* node) {
        if (!g.cols2 || use_gemm(node) || f32x_available(g, node) || node->op != GGML_OP_MUL_MAT ||
            node->ne[1] < 2)
            return false;
        const int pi = pso_for(node->src[0]->type);
        if (pi < 0 || pi >= kPsoRequiredCount)
            return false;
        const int wide = d3d12_mm_threads(node->src[0]->ne[0]) == kD3d12MmvThreadsLong ? 1 : 0;
        return g.pso_cols2[pi][wide] != nullptr;
    };
    const auto record_fn = [&](ID3D12GraphicsCommandList* cl) {
        cl->SetComputeRootSignature(g.root.Get());
        // Boundary UAV barrier between ring submissions: the previous
        // list's UAV writes must be visible to this list's reads (the
        // intra-list prev/fenced rule below cannot see across lists).
        // Before the opening timestamp so the drain stays off gpu_ms.
        if (boundary_barrier)
            cl->ResourceBarrier(1, &uav);
        if (ts)
            cl->EndQuery(slot_res.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        if (dt)
            cl->EndQuery(slot_res.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
        const D3D12_GPU_VIRTUAL_ADDRESS xq_va =
            slot_res.xq ? slot_res.xq->GetGPUVirtualAddress() : 0;
        UINT stamp = 0;
        std::size_t barrier_count = boundary_barrier ? 1 : 0;
        const auto after_dispatch = [&]() {
            if (!dt)
                return;
            cl->ResourceBarrier(1, &uav);
            ++barrier_count;
            cl->EndQuery(slot_res.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ++stamp);
        };
        // Hazard plan: one UAV barrier per op that needs it. Computed once per
        // op list here or supplied by the replay-plan cache.
        const std::vector<std::uint8_t>* mask = nullptr;
        std::vector<std::uint8_t> local_mask;
        if (barrier_in && barrier_in->size() == ops.size()) {
            mask = barrier_in;
        } else if (!dt) {
            local_mask = compute_barrier_mask(ops);
            mask = &local_mask;
        }
        std::size_t hazard_count = 0;
        for (std::size_t oi = 0; oi < ops.size(); ++oi) {
            const Op& op = ops[oi];
            const ggml_tensor* node = op.node;
            const ggml_tensor* w = node->src[0];
            const bool is_rope = node->op == GGML_OP_ROPE;
            const bool is_add = node->op == GGML_OP_ADD;
            if (mask && (*mask)[oi] != 0) {
                cl->ResourceBarrier(1, &uav);
                ++barrier_count;
                ++hazard_count;
            }
            if (op.elem) {
                std::uint32_t c[11] = {};
                static ID3D12PipelineState* fa_split_raw[3] = {};
                if (op.elem == 6) {
                    c[0] = op.sc_d;
                    c[1] = op.sc_e;
                    c[2] = op.sc_t;
                    c[3] = op.eps_bits;
                    c[4] = op.has_mask ? 1u : 0u;
                    c[5] = op.sc_s;
                    c[6] = op.sc_d; // contiguous rows
                } else if (op.elem == 7) {
                    c[0] = op.sc_d; // nc
                    c[1] = op.sc_e; // rows
                    c[2] = op.sc_t; // swapped
                    c[3] = op.sc_s; // has_src1
                } else if (op.elem == 8) {
                    // Strided zero-copy FA: the 16 dwords come from
                    // op.fa_c at the root-constant write below.
                } else if (op.elem == 21) {
                    // GDN prefill: the 16 dwords come from op.fa_c too.
                } else if (op.elem == 12 || op.elem == 13) {
                    // Fused shortconv: shape, bx/weight/state strides.
                    c[0] = op.sc_d;           // n_embd
                    c[1] = op.sc_e;           // n_tokens
                    c[2] = op.sc_t;           // taps
                    c[3] = op.sc_s;           // bx token stride (floats)
                    c[4] = op.eps_bits;       // bx channel stride (floats)
                    c[5] = op.fa_mask_stride; // weight channel stride
                    c[6] = op.fa_dk;          // state channel stride (floats)
                    c[7] = op.elem == 12 ? op.sc_flags : 0u;
                } else if (op.elem >= 9 && op.elem <= 13) {
                    // KV/state kernels: total, shape, two strides.
                    // Keep 14..18 out of this branch: they have their own
                    // constant layouts below.
                    c[0] = op.total;
                    c[1] = op.sc_d;
                    c[2] = op.sc_e;
                    c[3] = op.sc_t;
                    c[4] = op.sc_s;
                    if (op.elem == 11) {
                        c[6] = op.eps_bits; // CONCAT src1 dim0 stride
                        c[7] = op.fa_dk;    // CONCAT src1 dim1 stride
                    }
                } else if (op.elem == 14) {
                    c[0] = op.total;    // n
                    c[1] = op.rows;     // rows
                    c[2] = op.eps_bits; // eps
                    c[3] = (op.norm_w ? 1u : 0u) | (op.norm_b ? 2u : 0u);
                } else if (op.elem == 15) {
                    c[0] = op.total;
                } else if (op.elem == 25) { // SCALE: total, asuint(s), asuint(b)
                    c[0] = op.total;
                    c[1] = op.scale_bits;
                    c[2] = op.bias_bits;
                } else if (op.elem == 27) { // FILL: total, asuint(c)
                    c[0] = op.total;
                    c[1] = op.fill_bits;
                } else if (op.elem == 26) { // half2 probe: total threads, iters
                    c[0] = op.total;
                    c[1] = op.sc_d;
                } else if (op.elem == 30) { // half2 LDS probe: same layout as elem 26
                    c[0] = op.total;
                    c[1] = op.sc_d;
                } else if (op.elem == 28) { // GEMM F16 packed: 8 dwords
                    c[0] = op.sc_d;         // n
                    c[1] = op.sc_e;         // k_dim
                    c[2] = op.sc_t;         // ncols
                    c[3] = op.sc_s;         // w_row_bytes
                    c[4] = op.eps_bits;     // x_stride (bytes)
                    c[5] = op.fa_dk;        // y_stride (floats)
                } else if (op.elem == 29) { // GEMM F16 reg: same 8-dword layout
                    c[0] = op.sc_d;         // n
                    c[1] = op.sc_e;         // k_dim
                    c[2] = op.sc_t;         // ncols
                    c[3] = op.sc_s;         // w_row_bytes
                    c[4] = op.eps_bits;     // x_stride (bytes)
                    c[5] = op.fa_dk;        // y_stride (floats)
                } else if (op.elem == 31) { // GEMM F16 LDS geom 2: same layout
                    c[0] = op.sc_d;         // n
                    c[1] = op.sc_e;         // k_dim
                    c[2] = op.sc_t;         // ncols
                    c[3] = op.sc_s;         // w_row_bytes
                    c[4] = op.eps_bits;     // x_stride (bytes)
                    c[5] = op.fa_dk;        // y_stride (floats)
                } else if (op.elem == 16) {
                    // The shader reads the packed C/N from u1; the cbuffer
                    // dword layout is not stable under fxc /Od on GCN2.
                    c[0] = 0;
                } else if (op.elem == 17 || op.elem == 24 ||
                           op.elem == 32) { // 24: cast, same layout
                    c[0] = op.sc_d;
                    c[1] = op.sc_e;
                    c[2] = op.sc_t;
                    c[3] = op.sc_s;
                    c[4] = op.eps_bits;
                    c[5] = op.fa_dk;
                    c[6] = op.total;
                    c[7] = op.fa_mask_stride;
                    if (op.elem == 32)
                        c[8] = op.copy_nb3;
                } else if (op.elem == 18) {
                    c[0] = op.sc_d;
                    c[1] = op.sc_e;
                    c[2] = op.sc_t;
                    c[3] = op.sc_s;
                    c[4] = op.eps_bits;
                    c[5] = op.fa_dk;
                    c[6] = op.total;
                    c[7] = op.fa_mask_stride;
                } else if (op.elem == 19) {
                    c[0] = op.sc_d;           // IW
                    c[1] = op.sc_e;           // IH
                    c[2] = op.sc_t;           // C
                    c[3] = op.sc_s;           // OW
                    c[4] = op.eps_bits;       // OH
                    c[5] = op.fa_dk;          // sf0 bits
                    c[6] = op.fa_mask_stride; // sf1 bits
                    c[7] = op.af_k;           // pixel_offset bits
                    c[8] = op.af_w1;          // input stride dim0 (elements)
                    c[9] = op.af_w2;          // input stride dim1
                    c[10] = op.af_x1;         // input stride dim2
                } else {
                    c[0] = op.elem == 1 ? static_cast<std::uint32_t>(node->ne[0])
                                        : (op.elem == 5 ? op.sc_d : op.total);
                    c[1] = op.elem == 1 ? op.rows : (op.elem == 5 ? op.sc_e : 0);
                    c[2] = op.elem == 1 ? op.eps_bits : (op.elem == 5 ? op.sc_t : 0);
                    c[3] = op.elem == 5
                               ? op.sc_s
                               : (op.elem == 14
                                      ? ((op.norm_w ? 1u : 0u) | (op.norm_b ? 2u : 0u))
                                      : ((op.norm_w ? 1u : 0u) | (op.norm_add ? 2u : 0u) |
                                         (op.rms_strided ? 4u : 0u) | (op.norm_scale ? 8u : 0u)));
                    // elem==1 only: c[4..7] are otherwise zero (the array
                    // is zero-initialised and elem 14 uses just c[0..3]).
                    if (op.elem == 1) {
                        c[4] = op.rms_strided ? op.rms_s1 : 0u;
                        c[5] = op.rms_strided ? op.rms_s2 : 0u;
                        c[6] = op.rms_strided ? op.rms_ne1 : 0u;
                        c[7] = op.norm_scale ? op.scale_bits : 0u;
                    }
                }
                if (op.elem == 1)
                    cl->SetPipelineState((op.vec4 && g.rmsnorm_vec4_ready && g.pso_rmsnorm_vec4)
                                             ? g.pso_rmsnorm_vec4.Get()
                                             : g.pso_rmsnorm.Get());
                else if (op.elem == 2)
                    cl->SetPipelineState((op.vec4 && g.silu_vec4_ready && g.pso_silu_vec4)
                                             ? g.pso_silu_vec4.Get()
                                             : g.pso_silu.Get());
                else if (op.elem == 22)
                    cl->SetPipelineState(g.pso_softplus.Get());
                else if (op.elem == 23)
                    cl->SetPipelineState(g.pso_sigmoid.Get());
                else if (op.elem == 25)
                    cl->SetPipelineState((op.vec4 && g.scale_vec4_ready && g.pso_scale_vec4)
                                             ? g.pso_scale_vec4.Get()
                                             : g.pso_scale.Get());
                else if (op.elem == 27)
                    cl->SetPipelineState(g.pso_fill.Get());
                else if (op.elem == 4)
                    cl->SetPipelineState((op.vec4 && g.mul_vec4_ready && g.pso_mul_vec4)
                                             ? g.pso_mul_vec4.Get()
                                             : g.pso_mul.Get());
                else if (op.elem == 5)
                    cl->SetPipelineState(g.pso_ssm_conv.Get());
                else if (op.elem == 6)
                    cl->SetPipelineState(g.pso_softmax.Get());
                else if (op.elem == 7)
                    cl->SetPipelineState((op.vec4 && g.swiglu_vec4_ready && g.pso_swiglu_vec4)
                                             ? g.pso_swiglu_vec4.Get()
                                             : g.pso_swiglu.Get());
                else if (op.elem == 8) {
                    const ggml_type kvt = node->src[1] ? node->src[1]->type : GGML_TYPE_F16;
                    const bool f32kv = kvt == GGML_TYPE_F32;
                    const bool q8kv = kvt == GGML_TYPE_Q8_0;
                    if (q8kv) {
        #ifdef XLLAMA_D3D12_HAS_FA_Q8
                        static ID3D12PipelineState* fa_q8_raw[2] = {};
                        const int idx = op.fa_c[4] == 128u ? 1 : 0;
                        if (!fa_q8_raw[idx]) {
                            const void* blob =
                                idx ? static_cast<const void*>(kGgmlD3d12FlashAttnF16D128Q8Dxil)
                                    : static_cast<const void*>(kGgmlD3d12FlashAttnF16Q8Dxil);
                            const std::size_t size = idx ? kGgmlD3d12FlashAttnF16D128Q8DxilSize
                                                         : kGgmlD3d12FlashAttnF16Q8DxilSize;
                            fa_q8_raw[idx] = create_raw_pso(g, blob, size);
                        }
                        if (!fa_q8_raw[idx]) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(fa_q8_raw[idx]);
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else if (op.fa_d256_gdec) {
                        cl->SetPipelineState(g.pso_fa_d256_gdec.Get());
                    } else if (op.fa_d256_dec) {
                        cl->SetPipelineState(g.pso_fa_d256_dec.Get());
                    } else if (op.fa_gqa) {
        #ifdef XLLAMA_D3D12_HAS_FA_GQA
                        static ID3D12PipelineState* fa_gqa_raw[2] = {};
            #ifdef XLLAMA_D3D12_HAS_FA_GQA_VEC
                        static ID3D12PipelineState* fa_gqa_vec_raw[2] = {};
            #endif
                        const int gidx = op.fa_c[4] == 128u ? 1 : 0;
                        bool bound = false;
            #ifdef XLLAMA_D3D12_HAS_FA_GQA_VEC
                        // Decode-only vec sibling (PerfGPU2 0005):
                        // op.fa_gqa already implies N == 1 (planner
                        // split_ok requires node->ne[2] == 1); fa_c[1]
                        // is N (planner fa_c[1] = node->ne[2]) re-checked
                        // at this selection site. Prefill (N > 1) never
                        // enters this branch.
                        if (g.fa_gqa_vec && op.fa_c[1] == 1u) {
                            if (!fa_gqa_vec_raw[gidx]) {
                                const void* blob = gidx ? static_cast<const void*>(
                                                              kGgmlD3d12FlashAttnF16D128GqaVecDxil)
                                                        : static_cast<const void*>(
                                                              kGgmlD3d12FlashAttnF16GqaVecDxil);
                                const std::size_t size =
                                    gidx ? kGgmlD3d12FlashAttnF16D128GqaVecDxilSize
                                         : kGgmlD3d12FlashAttnF16GqaVecDxilSize;
                                fa_gqa_vec_raw[gidx] = create_raw_pso(g, blob, size);
                            }
                            if (fa_gqa_vec_raw[gidx]) {
                                cl->SetPipelineState(fa_gqa_vec_raw[gidx]);
                                bound = true;
                            }
                        }
            #endif
                        if (!bound) {
                            if (!fa_gqa_raw[gidx]) {
                                const void* blob =
                                    gidx ? static_cast<const void*>(
                                               kGgmlD3d12FlashAttnF16D128GqaDxil)
                                         : static_cast<const void*>(kGgmlD3d12FlashAttnF16GqaDxil);
                                const std::size_t size = gidx
                                                             ? kGgmlD3d12FlashAttnF16D128GqaDxilSize
                                                             : kGgmlD3d12FlashAttnF16GqaDxilSize;
                                fa_gqa_raw[gidx] = create_raw_pso(g, blob, size);
                            }
                            if (!fa_gqa_raw[gidx]) {
                                missing_pso = true;
                                return;
                            }
                            cl->SetPipelineState(fa_gqa_raw[gidx]);
                        }
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else if (op.fa_split) {
        #ifdef XLLAMA_D3D12_HAS_FA_SPLIT
                        const int sidx = op.fa_c[4] == 128u ? 1 : 0;
                        if (!fa_split_raw[sidx]) {
                            const void* blob =
                                sidx
                                    ? static_cast<const void*>(kGgmlD3d12FlashAttnF16D128SplitkDxil)
                                    : static_cast<const void*>(kGgmlD3d12FlashAttnF16SplitkDxil);
                            const std::size_t size = sidx ? kGgmlD3d12FlashAttnF16D128SplitkDxilSize
                                                          : kGgmlD3d12FlashAttnF16SplitkDxilSize;
                            fa_split_raw[sidx] = create_raw_pso(g, blob, size);
                        }
                        if (!fa_split_raw[sidx]) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(fa_split_raw[sidx]);
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else if (op.fa_tower_v3) {
                        // Tower v3 dk=64 no-mask PSO (4 barriers/step).
                        cl->SetPipelineState(g.pso_fa_tower_v3.Get());
                    } else if (op.fa_tower_v2) {
                        // Tower v2 dk=64 no-mask PSO (QT=48, vectorized LDS).
                        cl->SetPipelineState(g.pso_fa_tower_v2.Get());
                    } else if (op.fa_tower64) {
                        // Tower64 dk=64 no-mask PSO (same fa_c layout,
                        // QT=32 x KVSTEP=64 transposed dispatch).
                        cl->SetPipelineState(g.pso_fa_tower64.Get());
                    } else if (op.fa_tower48) {
                        // Tower48 dk=64 no-mask PSO (same fa_c layout,
                        // transposed dispatch). The planner only sets
                        // fa_tower48 when the tower48 PSO was created,
                        // so pso_fa_tower48 is non-null here.
                        cl->SetPipelineState(g.pso_fa_tower48.Get());
                    } else if (op.fa_tower) {
                        // Tower dk=64 no-mask PSO (same fa_c layout). The
                        // planner only sets fa_tower when the tower PSO
                        // was created, so pso_fa_tower is non-null here.
                        cl->SetPipelineState(g.pso_fa_tower.Get());
                    } else {
                        // dk=256 has its own PSO. The gate (supports_op)
                        // only admits it with F16 KV and fa_d256_ready, so
                        // pso_fa_d256 is non-null on this branch.
                        cl->SetPipelineState(
                            op.fa_c[4] == 256u ? g.pso_fa_d256.Get()
                            : op.fa_c[4] == 128u
                                ? (f32kv ? g.pso_fa_f32.Get() : g.pso_fa_d128.Get())
                                : (f32kv ? g.pso_fa_f32.Get() : g.pso_fa.Get()));
                    }
                } else if (op.elem == 9) {
                    if (node->type == GGML_TYPE_Q8_0) {
        #ifdef XLLAMA_D3D12_HAS_SET_ROWS_Q8
                        static ID3D12PipelineState* sr_q8_raw = nullptr;
                        if (!sr_q8_raw)
                            sr_q8_raw = create_raw_pso(g, kGgmlD3d12SetRowsF32Q80Dxil,
                                                       kGgmlD3d12SetRowsF32Q80DxilSize);
                        if (!sr_q8_raw) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(sr_q8_raw);
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else if (node->type == GGML_TYPE_F32) {
        #ifdef XLLAMA_D3D12_HAS_SET_ROWS_F32
                        if (!g.set_rows_f32_ready) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(g.pso_set_rows_f32.Get());
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else {
                        cl->SetPipelineState(g.pso_set_rows.Get());
                    }
                } else if (op.elem == 10)
                    cl->SetPipelineState(g.pso_copy_strided.Get());
                else if (op.elem == 11)
                    cl->SetPipelineState(g.pso_concat.Get());
                else if (op.elem == 17)
                    cl->SetPipelineState(g.pso_copy_strided3d.Get());
                else if (op.elem == 32)
                    cl->SetPipelineState(g.pso_copy_strided4d.Get());
                else if (op.elem == 24)
                    cl->SetPipelineState(g.pso_cpy_f32_f16.Get());
                else if (op.elem == 18)
                    cl->SetPipelineState((node->src[0] && node->src[0]->type == GGML_TYPE_F16
                                              ? g.pso_im2col_patch
                                              : g.pso_im2col)
                                             .Get());
                else if (op.elem == 19)
                    cl->SetPipelineState((op.mode == 1 && g.pso_upscale_v2) ? g.pso_upscale_v2.Get()
                                                                            : g.pso_upscale.Get());
                else if (op.elem == 12)
                    cl->SetPipelineState(
                        (g.shortconv_v2 && g.shortconv_v2_ready && g.pso_shortconv_fused_v2)
                            ? g.pso_shortconv_fused_v2.Get()
                            : g.pso_shortconv_fused.Get());
                else if (op.elem == 13)
                    cl->SetPipelineState(g.pso_shortconv_state.Get());
                else if (op.elem == 14)
                    cl->SetPipelineState(g.pso_ln.Get());
                else if (op.elem == 15)
                    cl->SetPipelineState((g.gelu_vec4 && g.gelu_vec4_ready && g.pso_gelu_vec4)
                                             ? g.pso_gelu_vec4.Get()
                                             : g.pso_gelu.Get());
                else if (op.elem == 16) {
                    cl->SetPipelineState(
                        (op.bcast_tok ? g.pso_mulbcast_tok
                                      : (node->op == GGML_OP_ADD ? g.pso_addbcast : g.pso_mulbcast))
                            .Get());
                    cl->SetComputeRootUnorderedAccessView(3, xq_va + op.params_off);
                } else if (op.elem == 21) {
                    const int gdn_mode = g.gdn_v4_mode(op.fa_c[1], op.fa_c[4], op.fa_c[3]);
                    ID3D12PipelineState* gdn_pso = nullptr;
                    const bool gdn_s16_seeded =
                        op.gdn_state16_va && gdn_state16_is_seeded(op.gdn_state16_va);
                    if (gdn_s16_seeded && g.gdn_decode_f16state_ready &&
                        g.pso_gdn_decode_f16state) {
                        gdn_pso = g.pso_gdn_decode_f16state.Get();
                    } else if (op.gdn_state16_va && g.gdn_decode_f16seed_ready &&
                               g.pso_gdn_decode_f16seed) {
                        gdn_pso = g.pso_gdn_decode_f16seed.Get();
                    } else if (op.fa_c[3] == 1u && g.gdn_decode_t1 && g.gdn_decode_t1_ready &&
                        g.pso_gdn_decode_t1) {
                        gdn_pso = g.pso_gdn_decode_t1.Get();
                    } else if (gdn_mode == 2 && g.pso_gdn_prefill_v4_split) {
                        gdn_pso = g.pso_gdn_prefill_v4_split.Get();
                    } else if (gdn_mode == 1 && g.pso_gdn_prefill_v4) {
                        gdn_pso = g.pso_gdn_prefill_v4.Get();
                    } else {
                        const bool gdn_v3 = g.gdn_split && g.gdn_prefill_v3_ready &&
                                            g.pso_gdn_prefill_v3 &&
                                            2ull * op.fa_c[1] * op.fa_c[4] <= 64ull;
                        if (gdn_v3)
                            gdn_pso = g.pso_gdn_prefill_v3.Get();
                        else if (g.gdn_prefill_v2 && g.gdn_prefill_v2_ready && g.pso_gdn_prefill_v2)
                            gdn_pso = g.pso_gdn_prefill_v2.Get();
                        else
                            gdn_pso = g.pso_gdn_prefill.Get();
                    }
                    if (!gdn_pso) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(gdn_pso);
                } else if (op.elem == 26) {
                    ID3D12PipelineState* probe_pso =
                        op.mode ? g.pso_half2_probe_f16.Get() : g.pso_half2_probe_f32.Get();
                    if (!probe_pso) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(probe_pso);
                } else if (op.elem == 28) {
                    if (!g.pso_gemm_f16packed) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(g.pso_gemm_f16packed.Get());
                } else if (op.elem == 29) {
                    if (!g.pso_gemm_f16reg) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(g.pso_gemm_f16reg.Get());
                } else if (op.elem == 31) {
                    if (!g.pso_gemm_f16lds2) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(g.pso_gemm_f16lds2.Get());
                } else if (op.elem == 30) {
                    ID3D12PipelineState* ldsprobe_pso =
                        op.mode == 1   ? g.pso_half2_ldsprobe_ldsh.Get()
                        : op.mode == 2 ? g.pso_half2_ldsprobe_ldsu.Get()
                                       : g.pso_half2_ldsprobe_reg.Get();
                    if (!ldsprobe_pso) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(ldsprobe_pso);
                } else
                    cl->SetPipelineState((op.vec4 && g.add_vec4_ready && g.pso_add_vec4)
                                             ? g.pso_add_vec4.Get()
                                             : g.pso_elem_add.Get());
                if (op.elem == 8 || op.elem == 21)
                    cl->SetComputeRoot32BitConstants(0, 16, op.fa_c, 0);
                else if (op.elem == 19) {
                    cl->SetComputeRoot32BitConstants(0, 11, c, 0);
                    static bool logged = false;
                    if (!logged) {
                        logged = true;
                        float sf0 = 0.0f, sf1 = 0.0f, off = 0.0f;
                        std::memcpy(&sf0, &op.fa_dk, sizeof(sf0));
                        std::memcpy(&sf1, &op.fa_mask_stride, sizeof(sf1));
                        std::memcpy(&off, &op.af_k, sizeof(off));
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "[xllama] d3d12be: upscale va=%llx total=%u iw=%u ih=%u c=%u "
                                      "ow=%u oh=%u sf0=%.9g sf1=%.9g off=%.3g s=%u,%u,%u\n",
                                      static_cast<unsigned long long>(op.fused_bx_va), op.total,
                                      op.sc_d, op.sc_e, op.sc_t, op.sc_s, op.eps_bits,
                                      static_cast<double>(sf0), static_cast<double>(sf1),
                                      static_cast<double>(off), op.af_w1, op.af_w2, op.af_x1);
                        log_output(msg);
                    }
                } else if (op.elem == 32) {
                    cl->SetComputeRoot32BitConstants(0, 9, c, 0);
                } else {
                    cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                }
                const D3D12_GPU_VIRTUAL_ADDRESS src0_va =
                    op.elem == 18
                        ? tensor_va(node->src[1])
                        : (op.fused_bx_va
                               ? op.fused_bx_va
                               : (op.staged ? xq_va + op.xq_off : tensor_va(node->src[0])));
                cl->SetComputeRootShaderResourceView(1, src0_va);
                if (op.elem == 1 || op.elem == 3 || op.elem == 4 || op.elem == 5 || op.elem == 6 ||
                    op.elem == 7 || op.elem == 14 || op.elem == 16 ||
                    (op.elem >= 9 && op.elem != 17 && op.elem != 32 && op.elem != 22 &&
                     op.elem != 23 && op.elem != 24 && op.elem != 25 && op.elem != 26 &&
                     op.elem != 27 && op.elem != 28 && op.elem != 29 && op.elem != 30 &&
                     op.elem != 31)) {
                    if (g.t1_param < 0) {
                        missing_pso = true;
                        return;
                    }
                    D3D12_GPU_VIRTUAL_ADDRESS t1 = xq_va; // always a valid SRV
                    if (op.elem >= 9 && op.elem <= 13) {
                        // SET_ROWS binds ids in t1; CPY has no second input;
                        // CONCAT binds src1 in t1. Fused shortconv binds the
                        // conv weight explicitly (elem12's output node may be
                        // the fused SiLU unary, which has no src[1]).
                        if (op.elem == 12 && op.fused_weight_va)
                            t1 = op.fused_weight_va;
                        else if (op.elem != 10 && node->src[1] && !op.staged1)
                            t1 = tensor_va(node->src[1]);
                        else
                            t1 = xq_va + op.b_off;
                    } else if (op.elem == 6) {
                        if (op.has_mask)
                            t1 = (op.b_off || op.bcast_b_staged) ? xq_va + op.b_off
                                                                 : tensor_va(node->src[1]);
                    } else if (op.elem == 14) {
                        // LayerNorm affine: t1/t2 are the weight/bias
                        // when the flags ask for them; otherwise bind a
                        // valid SRV, never a null descriptor.
                        t1 = op.norm_w && op.fused_weight_va ? op.fused_weight_va : src0_va;
                    } else if (op.elem == 16 && op.bcast_b_staged) {
                        t1 = xq_va + op.b_off;
                    } else {
                        // UNARY/GELU has no src[1]; bind the input as a
                        // valid SRV instead of dereferencing null.
                        t1 = (op.b_off || op.bcast_b_staged)
                                 ? xq_va + op.b_off
                                 : (node->src[1] ? tensor_va(node->src[1]) : src0_va);
                    }
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t1_param), t1);
                }
                if (op.elem == 14) {
                    // The layernorm shader declares t2 (B); fxc may load it
                    // even with flags=0. Bind the input as a valid SRV unless
                    // the fused affine bias is present.
                    if (g.t2_param < 0) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t2_param),
                                                         op.norm_b ? op.add_b_va : src0_va);
                }
                if (op.elem == 1) {
                    // The norm shader declares t2 (B) for the fused ADD; bind
                    // a valid SRV even when flags=0.
                    if (g.t2_param < 0) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t2_param),
                                                         op.norm_add ? op.add_b_va : src0_va);
                }
                if (op.elem == 8) {
                    static bool gate0_logged = false; // guarded by g.mu
                    if (!gate0_logged) {
                        gate0_logged = true;
                        char msg[128];
                        std::snprintf(msg, sizeof(msg),
                                      "[xllama] d3d12: flash_attn dispatch N=%lld n_kv=%lld\n",
                                      static_cast<long long>(node->ne[2]),
                                      static_cast<long long>(node->src[1]->ne[1]));
                        log_output(msg);
                    }
                    if (g.t1_param < 0 || g.fa_k_param < 0 || g.fa_v_param < 0 ||
                        g.fa_mask_param < 0) {
                        missing_pso = true;
                        return;
                    }
                    // t1 is Q; t2/t3/t4 are K/V/mask.
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t1_param),
                                                         op.staged ? xq_va + op.xq_off
                                                                   : tensor_va(node->src[0]));
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.fa_k_param),
                                                         op.fa_k_off ? xq_va + op.fa_k_off
                                                                     : tensor_va(node->src[1]));
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.fa_v_param),
                                                         op.fa_v_off ? xq_va + op.fa_v_off
                                                                     : tensor_va(node->src[2]));
                    cl->SetComputeRootShaderResourceView(
                        static_cast<UINT>(g.fa_mask_param),
                        op.b_off
                            ? xq_va + op.b_off
                            : (node->src[3] ? tensor_va(node->src[3]) : tensor_va(node->src[0])));
                }
                if (op.elem == 21) {
                    // GDN prefill: t0=q was bound generically above; bind
                    // t1=k, t2=v, t3=g, t4=beta, u1=state (in place, the
                    // shortconv_state precedent) and u2=U scratch. u2 is
                    // root parameter 4 whenever the GDN knob shaped the
                    // signature (root_u2 in init_gpu).
                    if (g.gdn_k_param < 0 || g.gdn_g_param < 0 || g.gdn_beta_param < 0 ||
                        g.t2_param < 0) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.gdn_k_param),
                                                         tensor_va(node->src[1]));
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t2_param),
                                                         tensor_va(node->src[2]));
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.gdn_g_param),
                                                         tensor_va(node->src[3]));
                    cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.gdn_beta_param),
                                                         tensor_va(node->src[4]));
                    const bool gdn_s16_seeded =
                        op.gdn_state16_va && gdn_state16_is_seeded(op.gdn_state16_va);
                    cl->SetComputeRootUnorderedAccessView(
                        3, gdn_s16_seeded
                               ? op.gdn_state16_va
                               : (op.fused_state_va ? op.fused_state_va
                                                    : tensor_va(node->src[5])));
                    if (op.gdn_state16_va && !gdn_s16_seeded)
                        cl->SetComputeRootUnorderedAccessView(4, op.gdn_state16_va);
                    cl->SetComputeRootUnorderedAccessView(4, g.gdn_scratch_va);
                }
                cl->SetComputeRootUnorderedAccessView(2,
                                                      tensor_va(op.elem_out ? op.elem_out : node));
                if (op.elem == 28) {
                    // Packed GEMM: u1 = F16 activation (src[1]); the generic
                    // t0 binding above already is src[0] (weights) when
                    // staged=false.
                    if (!node->src[1]) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootUnorderedAccessView(3, tensor_va(node->src[1]));
                }
                if (op.elem == 29) {
                    // Register-fragment GEMM: same binds as elem 28 (t0 =
                    // weights, u1 = F16 activation src[1], u0 = output).
                    if (!node->src[1]) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootUnorderedAccessView(3, tensor_va(node->src[1]));
                }
                if (op.elem == 31) {
                    // Geometry-2 GEMM: same binds as elem 28 (t0 = weights,
                    // u1 = F16 activation src[1], u0 = output).
                    if (!node->src[1]) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetComputeRootUnorderedAccessView(3, tensor_va(node->src[1]));
                }
                if (op.elem == 12 || op.elem == 13)
                    cl->SetComputeRootUnorderedAccessView(3, op.elem == 13 && op.fused_state_wr_va
                                                                 ? op.fused_state_wr_va
                                                                 : op.fused_state_va);
                if (op.elem == 13 && op.fused_state_wr_va && g.t1_param >= 0)
                    // Old-state slots are read from the read VA (t1); the new
                    // state is written at the write VA (u1 above). In the
                    // direct pattern both VAs coincide.
                    cl->SetComputeRootShaderResourceView(g.t1_param, op.fused_state_va);
                if (op.elem == 1 && op.norm_add)
                    cl->SetComputeRootUnorderedAccessView(3, op.add_sum_va);
                if (op.elem == 14)
                    cl->Dispatch(1, op.rows, 1);
                else if (op.elem == 15) {
                    if (g.gelu_vec4 && g.gelu_vec4_ready && g.pso_gelu_vec4)
                        cl->Dispatch(static_cast<UINT>((op.total + 255) / 256), 1, 1);
                    else
                        cl->Dispatch(static_cast<UINT>((op.total + 127) / 128), 1, 1);
                } else if (op.elem == 16)
                    cl->Dispatch(static_cast<UINT>((op.sc_d * op.sc_e + 255) / 256), 1, 1);
                else if (op.elem == 28)
                    cl->Dispatch(static_cast<UINT>((op.sc_d + 63u) / 64u),
                                 static_cast<UINT>((op.sc_t + 63u) / 64u), 1);
                else if (op.elem == 29)
                    // Register-fragment tile is 128x64 (shader contract).
                    cl->Dispatch(static_cast<UINT>((op.sc_d + 127u) / 128u),
                                 static_cast<UINT>((op.sc_t + 63u) / 64u), 1);
                else if (op.elem == 31)
                    // Geometry-2 supertile is 64x128 (shader contract).
                    cl->Dispatch(static_cast<UINT>((op.sc_d + 63u) / 64u),
                                 static_cast<UINT>((op.sc_t + 127u) / 128u), 1);
                else if (op.elem == 17 || op.elem == 24 || op.elem == 26 || op.elem == 30 ||
                         op.elem == 32)
                    cl->Dispatch(static_cast<UINT>((op.total + 255) / 256), 1, 1);
                else if (op.elem == 18) {
                    // The IM2COL shader reads the image through t0; src[0]
                    // is the patch weight. The generic t0 binding above
                    // points at src[0], so rebind the image here.
                    cl->SetComputeRootShaderResourceView(1, tensor_va(node->src[1]));
                    // The F16-kernel variant writes one F32 per thread;
                    // the F32-kernel one packs two F16 per thread.
                    const UINT groups_x = node->src[0] && node->src[0]->type == GGML_TYPE_F16
                                              ? static_cast<UINT>((node->ne[0] + 127) / 128)
                                              : static_cast<UINT>((node->ne[0] / 2 + 127) / 128);
                    cl->Dispatch(groups_x, static_cast<UINT>(node->ne[2] * node->ne[1]), 1);
                } else if (op.elem == 19) {
                    if (op.mode == 1 && g.pso_upscale_v2)
                        cl->Dispatch(1, op.eps_bits, op.sc_t / 32u);
                    else
                        cl->Dispatch(static_cast<UINT>((op.total + 255) / 256), 1, 1);
                } else if (op.elem == 8) {
                    if (op.fa_split || op.fa_gqa) {
        #if defined(XLLAMA_D3D12_HAS_FA_SPLIT) && defined(XLLAMA_D3D12_HAS_FA_GQA)
                        if (!fa_split_raw[2])
                            fa_split_raw[2] = create_raw_pso(g, kGgmlD3d12FlashAttnReduceDxil,
                                                             kGgmlD3d12FlashAttnReduceDxilSize);
                        if (!fa_split_raw[2]) {
                            missing_pso = true;
                            return;
                        }
                        std::uint32_t fc[16];
                        std::memcpy(fc, op.fa_c, sizeof(fc));
                        fc[14] = op.fa_splits;
                        cl->SetComputeRoot32BitConstants(0, 16, fc, 0);
                        cl->SetComputeRootUnorderedAccessView(2, g.fa_partial_va);
                        cl->Dispatch(op.fa_gqa ? op.sc_s : op.sc_t, op.fa_splits, 1);
                        cl->ResourceBarrier(1, &uav);
                        after_dispatch();
                        const std::uint32_t rc[8] = {op.sc_t, op.fa_dk, op.fa_splits, 0, 0, 0,
                                                     0,       0};
                        cl->SetComputeRoot32BitConstants(0, 8, rc, 0);
                        cl->SetComputeRootShaderResourceView(1, g.fa_partial_va);
                        cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                        cl->SetPipelineState(fa_split_raw[2]);
                        cl->Dispatch(op.sc_t, 1, 1);
                        cl->ResourceBarrier(1, &uav);
                        after_dispatch();
        #else
                        missing_pso = true;
                        return;
        #endif
                        (void)fa_split_raw;
                    } else if (op.fa_d256_gdec) {
        #ifdef XLLAMA_D3D12_HAS_FA_SPLIT
                        static ID3D12PipelineState* gdec_reduce_raw = nullptr;
                        if (!gdec_reduce_raw)
                            gdec_reduce_raw = create_raw_pso(g, kGgmlD3d12FlashAttnReduceDxil,
                                                             kGgmlD3d12FlashAttnReduceDxilSize);
                        if (!gdec_reduce_raw) {
                            missing_pso = true;
                            return;
                        }
                        std::uint32_t fc[16];
                        std::memcpy(fc, op.fa_c, sizeof(fc));
                        fc[14] = op.fa_splits;
                        cl->SetComputeRoot32BitConstants(0, 16, fc, 0);
                        cl->SetComputeRootUnorderedAccessView(2, g.fa_partial_va);
                        cl->Dispatch(op.sc_s, op.fa_splits, 1);
                        cl->ResourceBarrier(1, &uav);
                        // One dispatch-timing slot per Op: the second dispatch
                        // (reduce) gets the single after_dispatch below.
                        const std::uint32_t rc[8] = {op.sc_t, op.fa_dk, op.fa_splits, 0, 0, 0,
                                                     0,       0};
                        cl->SetComputeRoot32BitConstants(0, 8, rc, 0);
                        cl->SetComputeRootShaderResourceView(1, g.fa_partial_va);
                        cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                        cl->SetPipelineState(gdec_reduce_raw);
                        cl->Dispatch(op.sc_t, 1, 1);
                        cl->ResourceBarrier(1, &uav);
        #else
                        missing_pso = true;
                        return;
        #endif
                    } else if (op.fa_d256_dec) {
                        cl->Dispatch(op.sc_t, 1, 1);
                    } else if (op.fa_tower64) {
                        // Transposed tower64 dispatch: tiles on x, heads
                        // on y (QT=32 query rows, KVSTEP=64).
                        cl->Dispatch(static_cast<UINT>((op.sc_e + 31u) / 32u),
                                     static_cast<UINT>(op.sc_t), 1);
                    } else if (op.fa_tower_v3 || op.fa_tower_v2 || op.fa_tower48) {
                        // Transposed tower48/v2 dispatch: tiles on x, heads
                        // on y (sc_e = N tokens, sc_t = n_head), so the
                        // resident window stays on one head and its K/V
                        // remains L2-resident across the head's tiles.
                        cl->Dispatch(static_cast<UINT>((op.sc_e + 47u) / 48u),
                                     static_cast<UINT>(op.sc_t), 1);
                    } else {
                        // Query tile is 16 rows for dk=64/128, 8 for dk=256,
                        // 32 for the tower PSO.
                        const UINT qtile = op.fa_tower ? 32u : op.fa_c[4] == 256u ? 8u : 16u;
                        cl->Dispatch(op.sc_t, static_cast<UINT>((op.sc_e + qtile - 1u) / qtile), 1);
                    }
                } else if (op.elem == 21) {
                    cl->Dispatch(static_cast<UINT>(op.sc_d), static_cast<UINT>(op.sc_s), 1);
                    if (op.gdn_state16_va && op.fa_c[3] == 1u && g.gdn_decode_f16seed_ready &&
                        !gdn_state16_is_seeded(op.gdn_state16_va))
                        gdn_state16_mark_seeded(op.gdn_state16_va);
                    if (op.fa_c[3] != 1u)
                        gdn_state16_clear_seeded();
                } else if (op.elem == 12) {
                    if (g.shortconv_v2 && g.shortconv_v2_ready && g.pso_shortconv_fused_v2)
                        cl->Dispatch(static_cast<UINT>((op.sc_d + 255) / 256),
                                     static_cast<UINT>((op.sc_e + 3) / 4), 1);
                    else
                        cl->Dispatch(static_cast<UINT>((op.sc_d + 255) / 256),
                                     static_cast<UINT>(op.sc_e), 1);
                } else if (op.elem == 13)
                    cl->Dispatch(static_cast<UINT>((op.sc_d + 255) / 256), 1, 1);
                else if (op.elem == 1 || op.elem == 6)
                    cl->Dispatch(1, op.rows, 1); // one group per row
                else {
                    const int threads = op.vec4         ? 64
                                        : op.elem == 5  ? kD3d12SsmConvThreads
                                        : op.elem == 22 ? kD3d12ElemThreads
                                        : op.elem == 23 ? kD3d12ElemThreads
                                        : op.elem == 25 ? kD3d12ElemThreads
                                        : op.elem == 27 ? kD3d12ElemThreads
                                        : op.elem >= 9  ? kD3d12SetRowsThreads
                                        : (op.elem == 2 || op.elem == 4 || op.elem == 7)
                                              ? 256
                                              : kD3d12ElemThreads;
                    const std::uint32_t per_group = op.vec4
                                                        ? static_cast<std::uint32_t>(threads * 4)
                                                        : static_cast<std::uint32_t>(threads);
                    cl->Dispatch(static_cast<UINT>((op.total + per_group - 1) / per_group), 1, 1);
                }
                after_dispatch();
                continue;
            }
            if (is_rope && op.mode == kD3d12RopeModeVision) {
                const ggml_tensor* x = node->src[0];
                const std::int32_t* par = node->op_params;
                float freq_base = 0.0f, freq_scale = 0.0f, attn_factor_r = 0.0f;
                std::memcpy(&freq_base, par + 5, sizeof(float));
                std::memcpy(&freq_scale, par + 6, sizeof(float));
                std::memcpy(&attn_factor_r, par + 8, sizeof(float));
                const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(op.n_dims));
                const std::uint32_t xr = op.staged ? static_cast<std::uint32_t>(x->ne[0])
                                                   : static_cast<std::uint32_t>(x->nb[1] / 4);
                const std::uint32_t xt = op.staged ? xr * static_cast<std::uint32_t>(x->ne[1])
                                                   : static_cast<std::uint32_t>(x->nb[2] / 4);
                std::uint32_t c[12] = {static_cast<std::uint32_t>(node->ne[0]),
                                       static_cast<std::uint32_t>(op.n_dims),
                                       static_cast<std::uint32_t>(par[11]),
                                       static_cast<std::uint32_t>(par[12]),
                                       xr,
                                       xt,
                                       static_cast<std::uint32_t>(node->nb[1] / 4),
                                       static_cast<std::uint32_t>(node->nb[2] / 4),
                                       static_cast<std::uint32_t>(node->ne[2]),
                                       0,
                                       0,
                                       0};
                std::memcpy(&c[9], &theta_scale, sizeof(float));
                std::memcpy(&c[10], &freq_scale, sizeof(float));
                std::memcpy(&c[11], &attn_factor_r, sizeof(float));
                cl->SetPipelineState(g.pso_rope_vision.Get());
                cl->SetComputeRoot32BitConstants(0, 12, c, 0);
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3,
                                                      op.staged ? xq_va + op.xq_off : tensor_va(x));
                cl->SetComputeRootUnorderedAccessView(4, xq_va + op.tab_off);
                const std::int64_t span = d3d12_rope_vision_span(op.n_dims, node->ne[0]);
                cl->Dispatch(static_cast<UINT>((span + kD3d12RopeThreads - 1) / kD3d12RopeThreads),
                             static_cast<UINT>(node->ne[1]), static_cast<UINT>(node->ne[2]));
                after_dispatch();
                continue;
            }
            if (is_rope && (op.mode == kD3d12RopeModeMrope || op.mode == kD3d12RopeModeImrope)) {
                const ggml_tensor* x = node->src[0];
                const std::int32_t* par = node->op_params;
                float freq_base = 0.0f, freq_scale = 0.0f, attn_factor_r = 0.0f;
                std::memcpy(&freq_base, par + 5, sizeof(float));
                std::memcpy(&freq_scale, par + 6, sizeof(float));
                std::memcpy(&attn_factor_r, par + 8, sizeof(float));
                const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(op.n_dims));
                const std::uint32_t xr = op.staged ? static_cast<std::uint32_t>(x->ne[0])
                                                   : static_cast<std::uint32_t>(x->nb[1] / 4);
                const std::uint32_t xt = op.staged ? xr * static_cast<std::uint32_t>(x->ne[1])
                                                   : static_cast<std::uint32_t>(x->nb[2] / 4);
                std::uint32_t c[16] = {static_cast<std::uint32_t>(node->ne[0]),
                                       static_cast<std::uint32_t>(op.n_dims),
                                       static_cast<std::uint32_t>(op.mode),
                                       static_cast<std::uint32_t>(par[11]),
                                       static_cast<std::uint32_t>(par[12]),
                                       static_cast<std::uint32_t>(par[13]),
                                       static_cast<std::uint32_t>(par[14]),
                                       xr,
                                       xt,
                                       static_cast<std::uint32_t>(node->nb[1] / 4),
                                       static_cast<std::uint32_t>(node->nb[2] / 4),
                                       static_cast<std::uint32_t>(node->ne[2]),
                                       0,
                                       0,
                                       0,
                                       0};
                std::memcpy(&c[12], &theta_scale, sizeof(float));
                std::memcpy(&c[13], &freq_scale, sizeof(float));
                std::memcpy(&c[14], &attn_factor_r, sizeof(float));
                cl->SetPipelineState(g.pso_rope_mrope.Get());
                cl->SetComputeRoot32BitConstants(0, 16, c, 0);
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3,
                                                      op.staged ? xq_va + op.xq_off : tensor_va(x));
                cl->SetComputeRootUnorderedAccessView(4, xq_va + op.tab_off);
                const std::int64_t span = d3d12_rope_span(op.n_dims, node->ne[0]);
                cl->Dispatch(static_cast<UINT>((span + kD3d12RopeThreads - 1) / kD3d12RopeThreads),
                             static_cast<UINT>(node->ne[1]), static_cast<UINT>(node->ne[2]));
                after_dispatch();
                continue;
            }
            if (is_rope) {
                const ggml_tensor* x = node->src[0];
                const std::uint32_t nd = static_cast<std::uint32_t>(op.n_dims);
                const std::uint32_t xr = op.staged ? static_cast<std::uint32_t>(x->ne[0])
                                                   : static_cast<std::uint32_t>(x->nb[1] / 4);
                const std::uint32_t xt = op.staged ? xr * static_cast<std::uint32_t>(x->ne[1])
                                                   : static_cast<std::uint32_t>(x->nb[2] / 4);
                const std::uint32_t c[8] = {static_cast<std::uint32_t>(node->ne[0]),
                                            nd,
                                            static_cast<std::uint32_t>(op.mode),
                                            xr,
                                            xt,
                                            static_cast<std::uint32_t>(node->nb[1] / 4),
                                            static_cast<std::uint32_t>(node->nb[2] / 4),
                                            0};
                cl->SetPipelineState(g.pso_rope.Get());
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3,
                                                      op.staged ? xq_va + op.xq_off : tensor_va(x));
                cl->SetComputeRootUnorderedAccessView(4, xq_va + op.tab_off);
                const std::int64_t span = d3d12_rope_span(nd, node->ne[0]);
                cl->Dispatch(static_cast<UINT>((span + kD3d12RopeThreads - 1) / kD3d12RopeThreads),
                             static_cast<UINT>(node->ne[1]), static_cast<UINT>(node->ne[2]));
                after_dispatch();
                continue;
            }
            if (is_add) {
                const ggml_tensor* b = node->src[1];
                const std::uint32_t c[8] = {
                    static_cast<std::uint32_t>(node->ne[0]),
                    static_cast<std::uint32_t>(op.staged ? node->ne[0] : w->nb[1] / sizeof(float)),
                    static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                    0,
                    0,
                    0,
                    0,
                    0};
                cl->SetPipelineState(g.pso_add_bias.Get());
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->SetComputeRootShaderResourceView(1, tensor_va(b));
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3,
                                                      op.staged ? xq_va + op.xq_off : tensor_va(w));
                cl->Dispatch(
                    static_cast<UINT>((node->ne[0] + kD3d12AddThreads - 1) / kD3d12AddThreads),
                    static_cast<UINT>(node->ne[1]), 1);
                after_dispatch();
                continue;
            }
            if (node->op == GGML_OP_GET_ROWS) {
                const bool q8 = w->type == GGML_TYPE_Q8_0;
                const bool q4k = w->type == GGML_TYPE_Q4_K;
                const bool f32rows = w->type == GGML_TYPE_F32;
                const std::int64_t chunk = f32rows ? kD3d12Chunk : (q8 ? 32 : kD3d12Chunk);
                const bool repack_q6k = gpu().repack_q6k && w->type == GGML_TYPE_Q6_K &&
                                        !(w->name[0] && std::strstr(w->name, "token_embd"));
                const std::uint32_t wrow =
                    repack_q6k ? static_cast<std::uint32_t>((w->ne[0] / kD3d12Chunk) * 212)
                               : static_cast<std::uint32_t>(w->nb[1]);
                const std::uint32_t c[8] = {static_cast<std::uint32_t>(node->ne[1]),
                                            static_cast<std::uint32_t>(w->ne[0]),
                                            static_cast<std::uint32_t>(w->ne[0] / chunk),
                                            wrow,
                                            0,
                                            static_cast<std::uint32_t>(node->nb[1] / sizeof(float)),
                                            0,
                                            0};
                cl->SetPipelineState(
                    f32rows ? g.pso_get_rows_f32.Get()
                            : (q4k ? g.pso_get_rows_q4k.Get()
                                   : (q8 ? g.pso_get_rows_q8_0.Get() : g.pso_get_rows.Get())));
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->SetComputeRootShaderResourceView(1, tensor_va(w));
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3, xq_va + op.xq_off);
                cl->Dispatch(
                    static_cast<UINT>(f32rows ? (w->ne[0] + 1023) / 1024 : w->ne[0] / chunk),
                    static_cast<UINT>(node->ne[1]), 1);
                after_dispatch();
                continue;
            }
            if (op.attn_f32) {
                const std::uint32_t c[8] = {op.af_k,  op.af_n,  op.af_m,  op.af_h,
                                            op.af_w1, op.af_w2, op.af_x1, op.af_x2};
                cl->SetPipelineState((g.gemm_v2 && g.attn_f32_v2_ready) ? g.pso_attn_f32_v2.Get()
                                                                        : g.pso_attn_f32.Get());
                cl->SetComputeRoot32BitConstants(0, 8, c, 0);
                cl->SetComputeRootShaderResourceView(1, tensor_va(node->src[0]));
                cl->SetComputeRootUnorderedAccessView(2, tensor_va(node));
                cl->SetComputeRootUnorderedAccessView(3, tensor_va(node->src[1]));
                cl->Dispatch((op.af_n + 63u) / 64u, (op.af_m + 63u) / 64u, op.af_h);
                after_dispatch();
                continue;
            }
            const bool gemm = use_gemm(node);
            const bool fx = op.f32x;
            // Swapped (conv_2d): src[1] is the F16 kernel, src[0] the F32
            // activation. sw_w/sw_x name the shader's W (t0) and X (u1);
            // they equal w/src[1] on every non-swapped dispatch.
            const ggml_tensor* sw_w = op.swap_f32x ? node->src[1] : w;
            const ggml_tensor* sw_x = op.swap_f32x ? w : node->src[1];
            const bool fx_gemm =
                fx && (op.swap_f32x ? f32x_swapped_available(g, node) : f32x_gemm(g, node));
            const int fx_cols = fx_gemm ? f32x_gemm_cols(g, node) : 0;
            const bool cols2 = use_cols2(node);
            // One-shot shape trace: proves which ncols reaches the kernel
            // selector and why the tiled GEMM did or did not engage.
            static int matmul_trace = 0;
            if (matmul_trace < 6) {
                ++matmul_trace;
                char tb[256];
                std::snprintf(tb, sizeof(tb),
                              "[xllama] d3d12: matmul %s %lldx%lld x ncols=%lld "
                              "gemm=%d cols2=%d f32x=%d\n",
                              ggml_type_name(sw_w->type), static_cast<long long>(sw_w->ne[0]),
                              static_cast<long long>(sw_w->ne[1]),
                              static_cast<long long>(node->ne[1]), gemm ? 1 : 0, cols2 ? 1 : 0,
                              fx ? 1 : 0);
                log_output(tb);
            }
            const bool repack_q6k = gpu().repack_q6k && sw_w->type == GGML_TYPE_Q6_K &&
                                    !(sw_w->name[0] && std::strstr(sw_w->name, "token_embd"));
            // 64-column GEMM on the pre-dequantized F16 mirror.
            const bool fx_wf16 =
                fx_gemm && fx_cols == 64 && g.gemm_f16mirror_ready &&
                sw_w->type == GGML_TYPE_Q8_0 &&
                !q8super_shape_ok(g, node) && !g.gemm_q80_h2 && f16_mirror_va(sw_w) != 0;
            const std::uint32_t w_row_bytes =
                fx_wf16     ? static_cast<std::uint32_t>(sw_w->ne[0] * 2u)
                : repack_q6k ? static_cast<std::uint32_t>((sw_w->ne[0] / kD3d12Chunk) * 212)
                             : static_cast<std::uint32_t>(sw_w->nb[1]);
            const D3d12Dispatch d =
                gemm ? D3d12Dispatch{} : d3d12_mm_dispatch(node->ne[0], node->ne[1], cols2);
            const ggml_tensor* out_tensor = op.epi_out ? op.epi_out : node;
            std::uint32_t c[8] = {static_cast<std::uint32_t>(sw_w->ne[1]),
                                  static_cast<std::uint32_t>(sw_w->ne[0]),
                                  gemm ? static_cast<std::uint32_t>(node->ne[1])
                                       : static_cast<std::uint32_t>(sw_w->ne[0] / kD3d12Chunk),
                                  w_row_bytes,
                                  op.xq_row,
                                  static_cast<std::uint32_t>(out_tensor->nb[1] / sizeof(float)),
                                  gemm ? static_cast<std::uint32_t>(sw_w->ne[0] / kD3d12Chunk)
                                       : (cols2 ? static_cast<std::uint32_t>(node->ne[1])
                                                : 0), // pad0 = ncols for cols2
                                  op.epi_out ? op.epi_flags : 0u};
            const bool fx_q4k = fx && sw_w->type == GGML_TYPE_Q4_K;
            // The 128-row Q4_K tile replaces the 64-row one
            // only on the 64-column GEMM path (fx_cols == 64; the narrow
            // tiles and the MMV never see it), where the wave predicate
            // admits the shape and the opt-out knob is on. Q6_K is untouched.
            bool fx_q4k_tile128 = fx_q4k && fx_cols == 64 && g.gemm_tile128 &&
                                  d3d12_gemm_q4k_tile128(sw_w->ne[1], node->ne[1]);
            bool fx_pipe = g.gemm_pipe && fx_gemm && fx_cols == 64 && !fx_q4k_tile128 &&
                           !fx_wf16 &&
                           (sw_w->type == GGML_TYPE_Q4_K || sw_w->type == GGML_TYPE_Q6_K);
            bool fx_q8super = false;
            bool fx_tile4x8 = false;
            if (fx) {
                // F32X: x_stride is bytes. The q4_0 MMV loops 256-element
                // chunks and indexes their eight 32-weight blocks; the q4_K
                // shaders use c[6]=K/256 for both MMV and GEMM (their own
                // block layout), and its GEMM uses c[2]=ncols.
                // Swapped: c[2] is the activation column count (patches),
                // not node->ne[1] (which is OC in conv_2d order).
                c[2] = op.swap_f32x ? static_cast<std::uint32_t>(sw_x->ne[1])
                       : fx_gemm    ? static_cast<std::uint32_t>(node->ne[1])
                                    : static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk);
                c[4] = op.xq_row;
                const bool fx_vision = sw_w->type == GGML_TYPE_Q8_0 || sw_w->type == GGML_TYPE_F16;
                if (fx_q4k)
                    c[6] = static_cast<std::uint32_t>(w->ne[0] / kD3d12Chunk);
                else if (fx_vision)
                    c[6] = 0; // reserved; the q8_0/f16 shaders derive it
                else
                    c[6] = fx_gemm ? static_cast<std::uint32_t>(w->ne[0] / 32) : 0;
            }
            const int wide = d3d12_mm_threads(sw_w->ne[0]) == kD3d12MmvThreadsLong ? 1 : 0;
            const int pi = fx ? -1 : pso_for(w->type);
            if (!fx && (pi < 0 || !g.pso[pi][wide])) {
                missing_pso = true;
                return;
            }
            if (fx) {
                if (fx_wf16) {
                    ID3D12PipelineState* pso = nullptr;
                    if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, 13, &pso)) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(pso);
                } else if (fx_pipe) {
                    ID3D12PipelineState* pso = nullptr;
                    bool selected = false;
                    if (!selected && g.gemm_vec == 2 && g.repack_q6k && sw_w->type == GGML_TYPE_Q6_K &&
                        g.gemm_vec_q6k_a4_ready && raw_f32x_pso(g, GGML_TYPE_Q6_K, 12, &pso)) {
                        cl->SetPipelineState(pso);
                        selected = true;
                    }
                    const bool vec_ready = !selected && g.gemm_vec != 0 &&
                                           (sw_w->type == GGML_TYPE_Q4_K ? g.gemm_vec_q4k_ready
                                                                         : g.gemm_vec_q6k_ready);
                    if (vec_ready && raw_f32x_pso(g, sw_w->type, g.gemm_vec == 2 ? 9 : 10, &pso)) {
                        cl->SetPipelineState(pso);
                        selected = true;
                    }
                    if (!selected) {
                        const bool pipe_ready = sw_w->type == GGML_TYPE_Q4_K
                                                    ? g.gemm_pipe_q4k_ready
                                                    : g.gemm_pipe_q6k_ready;
                        const bool v2_ready = g.gemm_f32x_v2 && (sw_w->type == GGML_TYPE_Q4_K
                                                                     ? g.gemm_f32x_v2_q4k_ready
                                                                     : g.gemm_f32x_v2_q6k_ready);
                        if (pipe_ready) {
                            if (v2_ready && raw_f32x_pso(g, sw_w->type, 8, &pso)) {
                                cl->SetPipelineState(pso);
                                selected = true;
                            } else if (raw_f32x_pso(g, sw_w->type, 7, &pso)) {
                                cl->SetPipelineState(pso);
                                selected = true;
                            }
                        }
                    }
                    fx_pipe = selected;
                    if (!fx_pipe) {
                        static bool fallback_logged = false;
                        if (!fallback_logged) {
                            fallback_logged = true;
                            log_output("[xllama] d3d12: GEMM pipe PSO unavailable; using "
                                       "shipping GEMM\n");
                        }
                    }
                }
                if (fx_pipe || fx_wf16) {
                    // The pipeline PSO was selected above; fallback already ran on failure.
                } else if (fx_q4k) {
                    ID3D12PipelineState* pso = nullptr;
                    bool ok = false;
                    if (fx_q4k_tile128)
                        ok = raw_f32x_pso(g, GGML_TYPE_Q4_K, 6, &pso);
                    if (!ok) {
                        // No r128 blob (or its PSO failed): the 64-row tile
                        // covers the same shape, so fall back instead of
                        // failing the graph.
                        fx_q4k_tile128 = false;
                        const int idx = fx_cols == 8    ? 2
                                        : fx_cols == 16 ? 3
                                        : fx_cols == 32 ? 5
                                        : fx_cols == 64 ? 4
                                                        : wide;
                        ok = raw_f32x_pso(g, GGML_TYPE_Q4_K, idx, &pso);
                    }
                    if (!ok) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(pso);
                } else if (w->type == GGML_TYPE_Q6_K) {
                    const int idx = fx_cols == 8    ? 2
                                    : fx_cols == 16 ? 3
                                    : fx_cols == 32 ? 5
                                    : fx_cols == 64 ? 4
                                                    : wide;
                    ID3D12PipelineState* pso = nullptr;
                    if (!raw_f32x_pso(g, GGML_TYPE_Q6_K, idx, &pso)) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(pso);
                } else if (w->type == GGML_TYPE_Q8_0) {
                    fx_q8super = q8super_shape_ok(g, node);
                    if (fx_q8super) {
                        static bool q8super_logged = false;
                        if (!q8super_logged) {
                            q8super_logged = true;
                            log_output("[xllama] d3d12: gemm_q8_0_super dispatch\n");
                        }
                        cl->SetPipelineState(g.pso_gemm_q8super.Get());
                    } else if (fx_wf16) {
                        // 64x64 vec2 GEMM reading the pre-dequantized F16 mirror.
                        ID3D12PipelineState* pso = nullptr;
                        if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, 13, &pso)) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(pso);
                    } else if (fx_cols == 64 && g.gemm_q80_h2 && g.gemm_q80_h2_ready) {
                        ID3D12PipelineState* pso = nullptr;
                        if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, 12, &pso)) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(pso);
                    } else if (fx_cols == 64 && g.gemm_tile4x8_q80_ready &&
                               (node->ne[1] % 128) == 0) {
                        // 4x8 thread-tile Q8_0 (64x128 tile, 256 threads).
                        ID3D12PipelineState* pso = nullptr;
                        if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, 11, &pso)) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(pso);
                        fx_tile4x8 = true;
                    } else if (fx_cols == 64 && g.gemm_vec_q80_ready) {
                        // Row-major vectorized-LDS Q8_0 (float2/float4).
                        ID3D12PipelineState* pso = nullptr;
                        if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, g.gemm_vec == 2 ? 9 : 10, &pso)) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(pso);
                    } else if (fx_cols == 64 && g.gemm_q8_v2 && g.gemm_q80_v2_ready) {
                        // float4-LDS Q8 variant.
                        cl->SetPipelineState(g.pso_gemm_q80_v2.Get());
                    } else if (fx_cols == 64 && g.gemm_v2 && g.gemm_q80_fast_ready) {
                        // gemm_q8_0_fast: same root constants, bindings and
                        // dispatch as the v1 gemm_q8_0 (raw idx 4); PSO swap
                        // only. Narrow tiles and MMV keep their paths.
                        cl->SetPipelineState(g.pso_gemm_q80_fast.Get());
                    } else {
                        const int idx = fx_cols == 8    ? 2
                                        : fx_cols == 16 ? 3
                                        : fx_cols == 32 ? 5
                                        : fx_cols == 64 ? 4
                                                        : wide;
                        ID3D12PipelineState* pso = nullptr;
                        if (!raw_f32x_pso(g, GGML_TYPE_Q8_0, idx, &pso)) {
                            missing_pso = true;
                            return;
                        }
                        cl->SetPipelineState(pso);
                    }
                } else if (op.swap_f32x) {
                    ID3D12PipelineState* pso = nullptr;
                    if (!raw_f32x_swapped_pso(g, &pso)) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(pso);
                } else if (w->type == GGML_TYPE_F16) {
                    const int idx = fx_gemm ? 4 : wide;
                    ID3D12PipelineState* pso = nullptr;
                    if (!raw_f32x_pso(g, GGML_TYPE_F16, idx, &pso)) {
                        missing_pso = true;
                        return;
                    }
                    cl->SetPipelineState(pso);
                } else
                    cl->SetPipelineState(fx_gemm ? g.pso_gemm_q40_f32x.Get()
                                                 : g.pso_mmv_q40_f32x[wide].Get());
            } else if (gemm)
                cl->SetPipelineState(g.pso_gemm_q4k.Get());
            else
                cl->SetPipelineState(cols2 ? g.pso_cols2[pi][wide].Get() : g.pso[pi][wide].Get());
            cl->SetComputeRoot32BitConstants(0, 8, c, 0);
            cl->SetComputeRootShaderResourceView(
                1, fx_wf16 ? f16_mirror_va(sw_w) : tensor_va(sw_w));
            cl->SetComputeRootUnorderedAccessView(2, tensor_va(out_tensor));
            cl->SetComputeRootUnorderedAccessView(3,
                                                  op.staged ? xq_va + op.xq_off : tensor_va(sw_x));
            const bool epi_q8 = sw_w->type == GGML_TYPE_Q8_0 && fx_gemm && fx_cols == 64 &&
                                !fx_q8super &&
                                ((g.gemm_v2 && g.gemm_q80_fast_ready) || g.gemm_vec_q80_ready ||
                                 g.gemm_tile4x8_q80_ready || fx_wf16);
            const bool epi_qk =
                (sw_w->type == GGML_TYPE_Q4_K || sw_w->type == GGML_TYPE_Q6_K) && fx_gemm &&
                fx_cols == 64 &&
                (fx_wf16 || (g.gemm_vec != 0 && g.gemm_pipe && !fx_q4k_tile128 &&
                             (sw_w->type == GGML_TYPE_Q4_K ? g.gemm_vec_q4k_ready
                                                           : g.gemm_vec_q6k_ready)));
            if (g.t1_param >= 0 && g.t2_param >= 0 && (epi_q8 || epi_qk)) {
                // The epilogue-capable Q8/Q4_K/Q6_K vec shaders declare t1/t2;
                // bind valid SRVs even when the flags are off.
                const D3D12_GPU_VIRTUAL_ADDRESS xsv =
                    op.staged ? xq_va + op.xq_off : tensor_va(sw_x);
                cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t1_param),
                                                     op.epi_bias_va ? op.epi_bias_va : xsv);
                cl->SetComputeRootShaderResourceView(static_cast<UINT>(g.t2_param),
                                                     op.epi_resid_va ? op.epi_resid_va : xsv);
            }
            if (gemm || fx_gemm) {
                // Q4_0/F16 have no narrow variant: fx_cols is 0 there and
                // the 64-column tile is the one the PSO expects.
                const std::int64_t col_tile =
                    fx_q8super ? 128
                               : (fx_tile4x8 ? 128
                                             : (fx_gemm ? (fx_cols > 0 ? fx_cols : kD3d12GemmTile)
                                                        : kD3d12GemmTile));
                // The r128 Q4_K variant covers 128 rows per group; every
                // other GEMM here keeps the 64-row grid.
                const std::int64_t row_tile =
                    fx_q4k_tile128 ? kD3d12GemmTileRows128 : kD3d12GemmTile;
                cl->Dispatch(
                    static_cast<UINT>((sw_w->ne[1] + row_tile - 1) / row_tile),
                    static_cast<UINT>(((op.swap_f32x ? sw_x->ne[1] : node->ne[1]) + col_tile - 1) /
                                      col_tile),
                    1);
            } else
                cl->Dispatch(d.groups_x, d.groups_y, 1);
            after_dispatch();
        }
        if (g.vision && g.vision_oplog) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12be: barrier-plan ops=%zu barriers=%zu hazards=%zu\n",
                          ops.size(), barrier_count, hazard_count);
            log_output(msg);
        }
        if (dt)
            cl->ResolveQueryData(slot_res.dts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                 static_cast<UINT>(ops.size() + 1), slot_res.dts_rb.Get(), 0);
        if (ts) {
            cl->EndQuery(slot_res.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
            cl->ResolveQueryData(slot_res.ts.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 slot_res.ts_rb.Get(), 0);
        }
    };
    using clock = std::chrono::steady_clock;
    if (!async_submit && slot_res.in_flight) {
        // Direct/diagnostic entry has no token for the batch in flight; drain
        // its fence without harvesting rather than Reset under it. Unreachable
        // while graph_compute drains at graph end (I1/I9).
        double drained_ms = 0.0;
        if (!wait_fence_value(g, slot_res.fence_value, &drained_ms))
            return false;
        slot_res.in_flight = false;
    }
    const auto t0 = clock::now();
    slot_res.alloc->Reset();
    slot_res.cl->Reset(slot_res.alloc.Get(), nullptr);
    record_fn(slot_res.cl.Get());
    slot_res.cl->Close();
    const auto t1 = clock::now();
    if (missing_pso) {
        // Detected during record, before Execute: this slot never runs. The
        // caller drains earlier ring batches and fails the graph (I8).
        if (g.vision && g.vision_oplog)
            log_output("[xllama] d3d12 vision batch FAILED (" + g.last_error + ") " +
                       vision_batch() + "\n");
        return false;
    }
    ID3D12CommandList* lists[] = {slot_res.cl.Get()};
    g.queue->ExecuteCommandLists(1, lists);
    const auto t2 = clock::now();
    const UINT64 v = ++g.backend_fence_value;
    const bool signal_ok = SUCCEEDED(g.queue->Signal(g.backend_fence.Get(), v));
    const auto t2b = clock::now();
    if (!signal_ok) {
        append_removed_reason(g);
        if (g.vision && g.vision_oplog)
            log_output("[xllama] d3d12 vision batch FAILED (" + g.last_error + ") " +
                       vision_batch() + "\n");
        return false;
    }
    slot_res.fence_value = v;
    slot_res.in_flight = true;
    SubmittedBatch tok;
    tok.slot = slot_idx;
    tok.ops = ops;
    tok.record_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tok.submit_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    tok.signal_ms = std::chrono::duration<double, std::milli>(t2b - t2).count();
    tok.ts_used = ts;
    tok.dt_used = dt;
    if (async_submit) {
        *token_out = std::move(tok);
        return true;
    }
    double wait_ms = 0.0;
    if (!wait_fence_value(g, v, &wait_ms))
        return false; // slot stays in_flight (poisoned), unharvested as before
    return harvest_batch(g, tok, wait_ms);
}

struct FusedShortconv {
    const ggml_tensor* ssm;
    const ggml_tensor* bx;
    const ggml_tensor* state;
    const ggml_tensor* state_dst;
    const ggml_tensor* silu;
};
struct FusedGdnState {
    const ggml_tensor* gr;
    const ggml_tensor* cpy;
    const ggml_tensor* row;
};
struct LnAffine {
    const ggml_tensor* w;
    const ggml_tensor* b;
    const ggml_tensor* out;
};
struct GemmEpi {
    const ggml_tensor* out;
    const ggml_tensor* bias;
    const ggml_tensor* resid;
    std::uint32_t flags;
};
struct GraphFusionPlan {
    bool valid = false;
    std::uint64_t sig = 0;
    std::size_t n_sc = 0, n_scale = 0, n_epi = 0, n_ln = 0;
    std::unordered_map<const ggml_tensor*, FusedShortconv> sc_fuse;
    std::unordered_set<const ggml_tensor*> sc_skip;
    std::unordered_map<const ggml_tensor*, FusedGdnState> gdn_fuse;
    std::unordered_set<const ggml_tensor*> gdn_skip;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> norm_mul;
    std::unordered_set<const ggml_tensor*> norm_mul_skip;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> norm_add;
    std::unordered_set<const ggml_tensor*> norm_add_skip;
    std::unordered_map<const ggml_tensor*, const ggml_tensor*> norm_scale;
    std::unordered_set<const ggml_tensor*> norm_scale_skip;
    std::unordered_map<const ggml_tensor*, LnAffine> ln_affine;
    std::unordered_set<const ggml_tensor*> ln_affine_skip;
    std::unordered_map<const ggml_tensor*, GemmEpi> gemm_epi;
    std::unordered_set<const ggml_tensor*> gemm_epi_skip;
};

struct ReplayPlan {
    bool valid = false;
    std::uint64_t key = 0;
    const std::uint8_t* xq_base = nullptr;
    std::size_t xq_bytes = 0;
    std::uint64_t cols = 0;
    std::vector<Op> ops;
    std::vector<std::function<void()>> restage;
    // UAV barrier positions (one byte per op), computed when the plan is built.
    std::vector<std::uint8_t> barriers;
    // GDN state row ids are baked into the fused plan; check them before replay.
    std::vector<std::pair<const std::int32_t*, std::int32_t>> row_ids;
};
static ReplayPlan replay_plan;

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph* cgraph) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    const auto plan_t0 = std::chrono::steady_clock::now();
    std::uint64_t replay_key = 0;
    {
        const int rn = ggml_graph_n_nodes(cgraph);
        std::uint64_t h = reinterpret_cast<std::uintptr_t>(cgraph);
        const auto mix = [&h](std::uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<std::uint64_t>(rn));
        // Evenly spaced node sample: pointers and shapes discriminate a new
        // graph that happens to reuse the same addresses (e.g. selftests or a
        // prefill-after-decode rebuild).
        const int step = rn > 16 ? rn / 16 : 1;
        for (int i = 0; i < rn; i += step) {
            const ggml_tensor* n = ggml_graph_node(cgraph, i);
            mix(reinterpret_cast<std::uintptr_t>(n));
            mix(static_cast<std::uint64_t>(n->op));
            mix(static_cast<std::uint64_t>(n->ne[0]));
            mix(static_cast<std::uint64_t>(n->ne[1]));
            mix(static_cast<std::uint64_t>(n->ne[2]));
            mix(static_cast<std::uint64_t>(n->ne[3]));
            mix(reinterpret_cast<std::uintptr_t>(n->src[0]));
            mix(reinterpret_cast<std::uintptr_t>(n->src[1]));
        }
        if (rn > 0)
            mix(reinterpret_cast<std::uintptr_t>(ggml_graph_node(cgraph, rn - 1)));
        mix(g.config_gen);
        mix(static_cast<std::uint64_t>(g_model_arch));
        replay_key = h;
    }
    bool replay_ids_ok = replay_plan.valid;
    for (const auto& e : replay_plan.row_ids)
        if (!e.first || *e.first != e.second)
            replay_ids_ok = false;
    if (replay_ids_ok && replay_plan.key == replay_key &&
        replay_plan.xq_base == g.slots[0].xq_ptr &&
        replay_plan.xq_bytes == g.slots[0].xq_bytes && !g.dispatch_timing && !g.vision_oplog &&
        !g.vision_submit_each && g.vision_max_ops == 0 && g.plan_cache) {
        // Cached single-submission plan: refresh the dynamic host inputs and
        // re-record the command list (the GPU only accepts fresh recordings).
        g.xq_ptr = g.slots[0].xq_ptr;
        g.xq_bytes = g.slots[0].xq_bytes;
        g.cur_slot = 0;
        for (auto& fn : replay_plan.restage)
            fn();
        g.last_gpu_ms = 0.0;
        g.last_error.clear();
        if (submit_ops(g, replay_plan.ops, 0, false, nullptr, false, &replay_plan.barriers)) {
            static bool replay_logged = false;
            if (!replay_logged) {
                replay_logged = true;
                log_output("[xllama] d3d12: plan replay active\n");
            }
            const double call_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - plan_t0)
                                       .count();
            ++g.n_calls;
            g.gpu_ms += g.last_gpu_ms;
            g.wall_ms += call_ms;
            ++g.phase.calls;
            g.phase.wall_ms += call_ms;
            return GGML_STATUS_SUCCESS;
        }
        replay_plan.valid = false;
        return GGML_STATUS_FAILED;
    }
    std::vector<const ggml_tensor*> mm;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
        const ggml_tensor* node = ggml_graph_node(cgraph, i);
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)
            continue;
        switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_GET_ROWS:
        case GGML_OP_ADD:
        case GGML_OP_ROPE:
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_MUL:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_GLU:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CONCAT:
        case GGML_OP_IM2COL:
            mm.push_back(node);
            break;
        case GGML_OP_UPSCALE:
            mm.push_back(node);
            break;
        case GGML_OP_UNARY:
            if (ggml_get_unary_op(node) != GGML_UNARY_OP_SILU &&
                ggml_get_unary_op(node) != GGML_UNARY_OP_GELU &&
                ggml_get_unary_op(node) != GGML_UNARY_OP_SOFTPLUS &&
                ggml_get_unary_op(node) != GGML_UNARY_OP_SIGMOID)
                GGML_ABORT("d3d12: unsupported unary op %s", ggml_op_desc(node));
            mm.push_back(node);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            break;
        default:
            GGML_ABORT("d3d12: unsupported op %s", ggml_op_desc(node));
        }
    }
    if (mm.empty())
        return GGML_STATUS_SUCCESS;

    // The fusion prescan depends only on the graph structure (and the GDN
    // state row ids), so cache it: llama.cpp replays the same decode graph
    // token after token. config_gen invalidates after a knob refresh.
    std::uint64_t plan_sig = 1469598103934665603ull;
    const auto sig_mix = [&](std::uint64_t v) {
        plan_sig ^= v;
        plan_sig *= 1099511628211ull;
    };
    for (const ggml_tensor* n : mm) {
        sig_mix(reinterpret_cast<std::uintptr_t>(n));
        sig_mix(reinterpret_cast<std::uintptr_t>(n->data));
        sig_mix(static_cast<std::uint64_t>(n->op));
        sig_mix(static_cast<std::uint64_t>(n->ne[0]));
        sig_mix(static_cast<std::uint64_t>(n->ne[1]));
        sig_mix(static_cast<std::uint64_t>(n->ne[2]));
        sig_mix(static_cast<std::uint64_t>(n->ne[3]));
        for (int si = 0; si < 4; ++si)
            sig_mix(reinterpret_cast<std::uintptr_t>(n->src[si]));
        sig_mix(reinterpret_cast<std::uintptr_t>(n->buffer ? n->buffer->buft : nullptr));
    }
    for (const ggml_tensor* n : mm) {
        if (n->op != GGML_OP_GATED_DELTA_NET || !n->src[5])
            continue;
        const ggml_tensor* gr = base_of(n->src[5]);
        if (gr->op == GGML_OP_GET_ROWS && gr->src[1] && gr->src[1]->data)
            sig_mix(static_cast<std::uint64_t>(
                *static_cast<const std::int32_t*>(gr->src[1]->data)));
    }
    sig_mix(g.config_gen);
    sig_mix(static_cast<std::uint64_t>(g_model_arch));
    static GraphFusionPlan plan;
    const bool plan_dirty = !plan.valid || plan.sig != plan_sig;
    if (plan_dirty) {
        plan = GraphFusionPlan{};
        plan.sig = plan_sig;
        plan.valid = true;
        auto& sc_fuse = plan.sc_fuse;
        auto& sc_skip = plan.sc_skip;
        auto& gdn_fuse = plan.gdn_fuse;
        auto& gdn_skip = plan.gdn_skip;
        auto& norm_mul = plan.norm_mul;
        auto& norm_mul_skip = plan.norm_mul_skip;
        auto& norm_add = plan.norm_add;
        auto& norm_add_skip = plan.norm_add_skip;
        auto& norm_scale = plan.norm_scale;
        auto& norm_scale_skip = plan.norm_scale_skip;
        auto& ln_affine = plan.ln_affine;
        auto& ln_affine_skip = plan.ln_affine_skip;
        auto& gemm_epi = plan.gemm_epi;
        auto& gemm_epi_skip = plan.gemm_epi_skip;
        // Recognise the shortconv chain (CONCAT(state,bx) -> CPY(state)
        // and SSM_CONV; LFM2 taps=3, qwen35 taps=4) and replace it with two
        // kernels that read the state directly. Anything other than the
        // single-slot, n_seq=1 causal path is left untouched; this only builds
        // a plan.
        // Arch-aware shortconv fusion: default on for qwen35/qwen35moe (the builder
        // pins the reads); lfm2/lfm2moe stay opt-in via d3d12-shortconv-fused.txt=1.
        // Other architectures keep the knob ignored.
        const bool shortconv_qwen35 = g_model_arch == static_cast<model_arch_t>(LLM_ARCH_QWEN35) ||
                                      g_model_arch == static_cast<model_arch_t>(LLM_ARCH_QWEN35MOE);
        const bool shortconv_lfm2 = g_model_arch == static_cast<model_arch_t>(LLM_ARCH_LFM2) ||
                                    g_model_arch == static_cast<model_arch_t>(LLM_ARCH_LFM2MOE);
        const bool shortconv_arch_ok =
            shortconv_qwen35 || (shortconv_lfm2 && g.shortconv_fused_explicit);

        if (g.shortconv_fused_ready && shortconv_arch_ok) {
            for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
                const ggml_tensor* node = ggml_graph_node(cgraph, i);
                if (node->op != GGML_OP_CONCAT || !node->src[0] || !node->src[1] ||
                    node->op_params[0] != 0)
                    continue;
                const ggml_tensor* ssm = nullptr;
                const ggml_tensor* cpy = nullptr;
                int cpy_count = 0;
                bool other_consumer = false;
                for (const ggml_tensor* m : mm) {
                    if (m == node)
                        continue;
                    if (m->op == GGML_OP_SSM_CONV && m->src[0] == node) {
                        ssm = m;
                    } else if (m->op == GGML_OP_CPY && m->src[0] && base_of(m->src[0]) == node) {
                        cpy = m;
                        ++cpy_count;
                    } else {
                        for (int s = 0; s < GGML_MAX_SRC; ++s)
                            if (m->src[s] == node)
                                other_consumer = true;
                    }
                }
                if (!ssm || !cpy || cpy_count != 1 || other_consumer)
                    continue;
                const ggml_tensor* state = base_of(node->src[0]);
                const ggml_tensor* bx = node->src[1];
                const ggml_tensor* weight = ssm->src[1];
                if (!bx->buffer || bx->buffer->buft != &kHostBuft || !weight)
                    continue;
                const std::int64_t taps = weight->ne[0];
                if (taps < 2 || taps > 4 || node->src[0]->ne[0] != taps - 1 || node->ne[2] != 1 ||
                    ssm->ne[2] != 1 || ssm->ne[0] <= 0 || ssm->ne[0] % 256 != 0 || ssm->ne[1] <= 0)
                    continue;
                // The shaders use scalar F32 addressing. Admit only the
                // contiguous k-major state/weight layouts and byte strides that
                // those addresses can represent; everything else stays unfused.
                if (node->src[0]->type != GGML_TYPE_F32 || bx->type != GGML_TYPE_F32 ||
                    weight->type != GGML_TYPE_F32 || !ggml_is_contiguous(node->src[0]) ||
                    !ggml_is_contiguous(weight) || node->src[0]->nb[0] != sizeof(float) ||
                    weight->nb[0] != sizeof(float) || weight->nb[1] != taps * sizeof(float) ||
                    weight->ne[1] != ssm->ne[0] || bx->nb[0] == 0 || bx->nb[1] == 0 ||
                    bx->nb[0] % sizeof(float) != 0 || bx->nb[1] % sizeof(float) != 0)
                    continue;
                // Only slot 0 (default n_rs_seq=0) may be written; rollback slots
                // still need the real CPY and are left on the existing path.
                const ggml_tensor* cpy_dst = cpy->src[1];
                if (!cpy_dst)
                    continue;
                const ggml_tensor* dst_base = base_of(cpy_dst);
                const ggml_tensor* state_dst = nullptr;
                if (base_of(cpy_dst) == state && cpy_dst->data == state->data &&
                    node->src[0]->data == state->data) {
                    // Direct pattern (selftest): read and write are one tensor,
                    // and the CONCAT input starts at that same offset.
                } else {
                    // build_rs pattern (production): concat.src[0] chains down to
                    // the GET_ROWS output (ggml_get_rows in build_rs, one gathered
                    // row); cpy_dst is the persistent slot of the same cache.
                    // NRS: the gather must be the single seq row, its source must
                    // be the same persistent tensor the CPY writes, and the state
                    // view must sit at offset 0 of the temporary. Rollback
                    // (n_rs gathered > n_seqs) and extra consumers reject.
                    const ggml_tensor* gr = state; // base_of(concat.src[0])
                    if (gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1] ||
                        base_of(gr->src[0]) != dst_base || gr->ne[1] != node->ne[2] ||
                        gr->ne[0] != node->src[0]->ne[0] * node->src[0]->ne[1] ||
                        node->src[0]->data != gr->data || cpy_dst->ne[0] != gr->ne[0] ||
                        cpy_dst->ne[1] != node->ne[2])
                        continue;
                    bool gr_other = false;
                    for (const ggml_tensor* m : mm) {
                        if (m == gr || m == node || m == cpy || m == ssm)
                            continue;
                        if (m->op == GGML_OP_CPY && m->src[0] && base_of(m->src[0]) == gr)
                            // These CPYs remain in mm and read the gather temporary;
                            // the fused plan does not skip gr itself.
                            continue;
                        for (int s = 0; s < GGML_MAX_SRC; ++s)
                            if (m->src[s] && base_of(m->src[s]) == gr)
                                gr_other = true;
                    }
                    if (gr_other)
                        continue;
                    // Prove which persistent row the gather and CPY denote and
                    // keep the original temporary read. This preserves rollback
                    // and the RS selftest semantics without aliasing the state
                    // read and write in elem13.
                    const ggml_tensor* ids = gr->src[1];
                    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != 1 || !ids->data || !ids->buffer ||
                        !ggml_backend_buffer_is_host(ids->buffer) ||
                        (ids->op != GGML_OP_NONE && ids->op != GGML_OP_VIEW) || !gr->src[0]->data ||
                        !cpy_dst->data)
                        continue;
                    std::int32_t row = 0;
                    std::memcpy(&row, ids->data, sizeof(row));
                    if (row < 0 || row >= gr->src[0]->ne[1])
                        continue;
                    state_dst = cpy_dst;
                    // Keep the gather temporary as the read side. Reading and
                    // writing the same persistent row in elem13 would alias
                    // StateR and State without a snapshot proof; that optimization
                    // is deliberately not admitted here.
                }
                const ggml_tensor* state_write = state_dst ? state_dst : state;
                if (state->type != GGML_TYPE_F32 || state_write->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(state) || !ggml_is_contiguous(state_write) ||
                    state->nb[0] != sizeof(float) || state->nb[1] != state->ne[0] * sizeof(float) ||
                    state_write->nb[0] != sizeof(float) ||
                    state_write->nb[1] != state_write->ne[0] * sizeof(float) || !state->buffer ||
                    state->buffer->buft != &kHostBuft || !state_write->buffer ||
                    !is_ours(state_write->buffer->buft))
                    continue;
                // Optional SiLU fusion: only with the v2 shortconv kernel and the
                // explicit shortconv-silu knob. The SSM_CONV output must have the
                // single UNARY(SILU) consumer (any view/other reader rejects).
                const ggml_tensor* silu_node = nullptr;
                if (g.shortconv_v2 && g.shortconv_v2_ready && g.shortconv_silu) {
                    const ggml_tensor* unary = nullptr;
                    bool only = true;
                    for (const ggml_tensor* m : mm) {
                        if (m == ssm)
                            continue;
                        bool refs = m->view_src == ssm;
                        for (int s = 0; s < GGML_MAX_SRC; ++s)
                            if (m->src[s] == ssm)
                                refs = true;
                        if (!refs)
                            continue;
                        if (!unary && m->op == GGML_OP_UNARY &&
                            ggml_get_unary_op(m) == GGML_UNARY_OP_SILU && m->src[0] == ssm) {
                            unary = m;
                            continue;
                        }
                        only = false;
                        break;
                    }
                    if (only && unary && unary->type == GGML_TYPE_F32 && ggml_is_contiguous(unary) &&
                        ggml_are_same_shape(unary, ssm) && unary->buffer &&
                        is_ours(unary->buffer->buft)) {
                        silu_node = unary;
                    }
                }
                const ggml_tensor* sc_out = silu_node ? silu_node : ssm;
                // The allocator planned drops for the unfused graph: the
                // temporary (and bx) die at the CONCAT, so SSM_CONV's output
                // may reuse their storage. Elem12 reads both while writing
                // that output in parallel threads, so any overlap between
                // the output range and either read range rejects (fail
                // closed; verified on a CPU gallocr replica of this graph).
                const auto ranges_overlap = [](const ggml_tensor* a, const ggml_tensor* b) {
                    if (!a->data || !b->data)
                        return true;
                    const auto abeg = reinterpret_cast<std::uintptr_t>(a->data);
                    const auto bbeg = reinterpret_cast<std::uintptr_t>(b->data);
                    return abeg < bbeg + ggml_nbytes(b) && bbeg < abeg + ggml_nbytes(a);
                };
                if (ranges_overlap(sc_out, base_of(state)) || ranges_overlap(sc_out, base_of(bx)) ||
                    ranges_overlap(base_of(state), base_of(bx))) {
                    if (g.vision_oplog) {
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                                      "[xllama] d3d12be: shortconv fuse REJECT overlap ssm=%s state=%s "
                                      "bx=%s ssm_bytes=%zu state_bytes=%zu bx_bytes=%zu\n",
                                      sc_out->name, base_of(state)->name, base_of(bx)->name,
                                      ggml_nbytes(sc_out), ggml_nbytes(base_of(state)),
                                      ggml_nbytes(base_of(bx)));
                        log_output(msg);
                    }
                    continue;
                }
                sc_fuse.emplace(ssm, FusedShortconv{ssm, bx, state, state_dst, silu_node});
                sc_skip.insert(node);
                sc_skip.insert(cpy);
                if (silu_node)
                    sc_skip.insert(silu_node);
            }
            if (!sc_fuse.empty()) {
                static bool fuse_logged = false;
                if (!fuse_logged && g.shortconv_fused_seen + sc_fuse.size() >= 10) {
                    fuse_logged = true;
                    char msg[160];
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] d3d12: shortconv_fused layers=%zu arch=%s v2=%d silu=%d\n",
                                  g.shortconv_fused_seen,
                                  llm_arch_name(static_cast<llm_arch>(g_model_arch)),
                                  g.shortconv_v2 ? 1 : 0, g.shortconv_silu ? 1 : 0);
                    log_output(msg);
                }
            }
        }

        // GDN state direct-cache fusion (decode T == 1): llama.cpp gathers the
        // persistent recurrent-state row into a temporary (GET_ROWS), updates the
        // temporary in place, writes the new state into the GDN result's snapshot
        // slot and copies that snapshot back into the persistent row (CPY). When
        // the gather is one row of a persistent cache and the sole CPY writes the
        // same row, bind the GDN state pointer to that row directly, keep the
        // state write in place and skip the gather, the copy and the snapshot.
        if (g.gdn_decode_t1 && g.gdn_decode_t1_ready && g.pso_gdn_decode_t1) {
            for (const ggml_tensor* gdn : mm) {
                if (gdn->op != GGML_OP_GATED_DELTA_NET)
                    continue;
                const ggml_tensor* v = gdn->src[2];
                const ggml_tensor* state = gdn->src[5];
                if (!v || !state || v->ne[2] != 1 || v->ne[3] != 1)
                    continue;
                if (state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state))
                    continue;
                const ggml_tensor* gr = base_of(state);
                if (gr->op != GGML_OP_GET_ROWS || !gr->src[0] || !gr->src[1])
                    continue;
                const ggml_tensor* cache = gr->src[0];
                const ggml_tensor* cache_base = base_of(cache);
                const ggml_tensor* ids = gr->src[1];
                if (!cache->buffer || !is_ours(cache->buffer->buft) || !cache->data ||
                    cache->ne[1] <= 0 || !cache->nb[1])
                    continue;
                if (ids->type != GGML_TYPE_I32 || ids->ne[0] != 1 || !ids->data || !ids->buffer ||
                    !ggml_backend_buffer_is_host(ids->buffer))
                    continue;
                std::int32_t row = 0;
                std::memcpy(&row, ids->data, sizeof(row));
                if (row < 0 || row >= cache->ne[1])
                    continue;
                const std::size_t row_bytes = static_cast<std::size_t>(ggml_nbytes(gr));
                if (row_bytes == 0 || ggml_nbytes(state) != row_bytes ||
                    row_bytes != static_cast<std::size_t>(cache->nb[1]))
                    continue;
                const std::uint8_t* row_ptr = static_cast<const std::uint8_t*>(cache->data) +
                                              static_cast<std::size_t>(row) * cache->nb[1];
                const ggml_tensor* cpy = nullptr;
                const ggml_tensor* keepalive = nullptr;
                bool bad = false;
                int cpy_matches = 0;
                for (const ggml_tensor* m : mm) {
                    if (m == gdn || m == gr || m->op != GGML_OP_CPY || !m->src[0] || !m->src[1])
                        continue;
                    const ggml_tensor* s0 = base_of(m->src[0]);
                    if (s0 == base_of(gdn)) {
                        if (m->src[0]->data && ggml_nbytes(m->src[0]) == row_bytes &&
                            m->src[1]->data == row_ptr && base_of(m->src[1]) == cache_base) {
                            cpy = m;
                            ++cpy_matches;
                        } else {
                            bad = true;
                        }
                    } else if (s0 == gr) {
                        if (ggml_nbytes(m->src[0]) == 0 && !keepalive)
                            keepalive = m;
                        else
                            bad = true;
                    }
                }
                if (bad || cpy_matches != 1)
                    continue;
                for (const ggml_tensor* m : mm) {
                    if (m == gdn || m == gr || m == cpy || m == keepalive)
                        continue;
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor* src = m->src[s];
                        if (!src)
                            continue;
                        const ggml_tensor* b = base_of(src);
                        if (b == gr)
                            bad = true;
                        if (b == cache_base) {
                            const bool noop_fill =
                                m->op == GGML_OP_FILL && ggml_nbytes(m->src[0]) == 0;
                            if (!noop_fill)
                                bad = true;
                        }
                    }
                }
                if (bad)
                    continue;
                gdn_fuse.emplace(gdn, FusedGdnState{gr, cpy, cpy->src[1]});
                gdn_skip.insert(gr);
                gdn_skip.insert(cpy);
                if (keepalive)
                    gdn_skip.insert(keepalive);
            }
            if (!gdn_fuse.empty()) {
                static bool gdn_fuse_logged = false;
                if (!gdn_fuse_logged) {
                    gdn_fuse_logged = true;
                    char msg[128];
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] d3d12: gdn_state_fused layers=%zu\n", gdn_fuse.size());
                    log_output(msg);
                }
            }
        }

        // RMSNorm followed by a same-shape MUL(weight): fold the weight into the
        // norm shader and skip the MUL dispatch. Only when the norm's output has
        // exactly one consumer (the MUL) and the weight is a contiguous F32 row.
        if (g.elementwise && g.rmsnorm_ready && g.t1_param >= 0) {
            for (const ggml_tensor* node : mm) {
                if (node->op != GGML_OP_MUL || !node->src[0] || !node->src[1])
                    continue;
                const ggml_tensor* norm = node->src[0];
                if (norm->op != GGML_OP_RMS_NORM || !norm->src[0])
                    continue;
                const ggml_tensor* w = node->src[1];
                if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != node->ne[0] ||
                    w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1)
                    continue;
                if (node->ne[0] != norm->ne[0] || ggml_nrows(node) != ggml_nrows(norm))
                    continue;
                if (!norm->buffer || norm->buffer->buft != &kHostBuft || !node->buffer ||
                    !is_ours(node->buffer->buft))
                    continue;
                if (node->data == norm->src[0]->data)
                    continue; // the output aliases the norm's input
                if (!norm->src[0]->buffer || !ggml_backend_buffer_is_host(norm->src[0]->buffer))
                    continue; // the fused shader reads the norm input in place
                int uses = 0;
                bool other = false;
                for (const ggml_tensor* m : mm) {
                    for (int s = 0; s < 4; ++s) {
                        if (m->src[s] == norm) {
                            ++uses;
                            if (m != node)
                                other = true;
                        }
                    }
                }
                if (uses != 1 || other)
                    continue;
                // The fused dispatch is emitted when the collector reaches the
                // norm, so the pairing is only valid when the norm itself runs on
                // this backend. With the norm on the CPU the MUL would be skipped
                // here and the fused dispatch never emitted.
                if (std::find(mm.begin(), mm.end(), norm) == mm.end())
                    continue;
                norm_mul.emplace(norm, node);
                norm_mul_skip.insert(node);
            }
        }

        // ADD + RMSNorm: the norm chain starts at add(residual, x). Read both
        // summands in the norm shader and also write the sum, which the later
        // residual add consumes. Every other consumer must come after the norm.
        if (g.elementwise && g.rmsnorm_ready && g.t2_param >= 0 && !norm_mul.empty()) {
        std::unordered_map<const ggml_tensor*, int> node_pos;
        for (int i = 0; i < static_cast<int>(mm.size()); ++i)
            node_pos.emplace(mm[static_cast<std::size_t>(i)], i);
            for (const ggml_tensor* node : mm) {
                if (node->op != GGML_OP_RMS_NORM || !node->src[0] ||
                    norm_mul.find(node) == norm_mul.end())
                    continue;
                const ggml_tensor* add = node->src[0];
                if (add->op != GGML_OP_ADD || !add->src[0] || !add->src[1])
                    continue;
                const ggml_tensor* a = add->src[0];
                const ggml_tensor* b = add->src[1];
                if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
                    !ggml_is_contiguous(b))
                    continue;
                if (a->ne[0] != node->ne[0] || a->ne[1] != node->ne[1] || a->ne[2] != node->ne[2] ||
                    a->ne[3] != node->ne[3])
                    continue;
                if (b->ne[0] != a->ne[0] || b->ne[1] != a->ne[1] || b->ne[2] != a->ne[2] ||
                    b->ne[3] != a->ne[3])
                    continue;
                if (!a->buffer || !ggml_backend_buffer_is_host(a->buffer) || !b->buffer ||
                    b->buffer->buft != &kHostBuft)
                    continue;
                if (!add->buffer || add->buffer->buft != &kHostBuft)
                    continue;
                // Same rule for the ADD: if it still runs (e.g. the CPU backend
                // owns it), it writes the sum in place over src[0] before this
                // dispatch, and the fused norm would add the residual twice.
                if (std::find(mm.begin(), mm.end(), add) == mm.end())
                    continue;
                const auto it = node_pos.find(node);
                if (it == node_pos.end())
                    continue;
                bool ok = true;
                for (const ggml_tensor* m : mm) {
                    if (m == node)
                        continue;
                    for (int s = 0; s < 4; ++s) {
                        if (m->src[s] != add)
                            continue;
                        const auto mt = node_pos.find(m);
                        if (mt == node_pos.end() || mt->second <= it->second) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok)
                        break;
                }
                if (!ok)
                    continue;
                norm_add.emplace(node, add);
                norm_add_skip.insert(add);
            }
        }

        // RMSNorm + SCALE: the GDN l2-norm chain is RMS_NORM -> SCALE(1/sqrt(n))
        // with zero bias. Fold the scalar multiply into the RMSNorm store and skip
        // the SCALE dispatch. Only the plain RMS_NORM path (no norm_mul/norm_add)
        // is claimed here.
        if (g.elementwise && g.rmsnorm_ready) {
            for (const ggml_tensor* node : mm) {
                if (node->op != GGML_OP_SCALE || !node->src[0])
                    continue;
                const ggml_tensor* norm = node->src[0];
                if (norm->op != GGML_OP_RMS_NORM || !norm->src[0])
                    continue;
                if (norm_mul.count(norm) || norm_add.count(norm))
                    continue;
                float s = 0.0f, b = 0.0f;
                std::memcpy(&s, node->op_params, sizeof(s));
                std::memcpy(&b, node->op_params + 1, sizeof(b));
                if (b != 0.0f)
                    continue;
                if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
                    node->nb[0] != sizeof(float) || node->ne[0] != norm->ne[0] ||
                    node->ne[1] != norm->ne[1] || node->ne[2] != norm->ne[2] ||
                    node->ne[3] != norm->ne[3] || !node->buffer || !is_ours(node->buffer->buft))
                    continue;
                if (!norm->buffer || !is_ours(norm->buffer->buft))
                    continue;
                int uses = 0;
                bool other = false;
                for (const ggml_tensor* m : mm) {
                    if (m == norm)
                        continue;
                    bool refs = m->view_src == norm;
                    for (int k = 0; k < 4; ++k)
                        if (m->src[k] == norm)
                            refs = true;
                    if (!refs)
                        continue;
                    ++uses;
                    if (m != node)
                        other = true;
                }
                if (uses != 1 || other)
                    continue;
                if (std::find(mm.begin(), mm.end(), norm) == mm.end())
                    continue;
                norm_scale.emplace(norm, node);
                norm_scale_skip.insert(node);
            }
            if (!norm_scale.empty()) {
                static bool ns_logged = false;
                if (!ns_logged) {
                    ns_logged = true;
                    char msg[128];
                    std::snprintf(msg, sizeof(msg), "[xllama] d3d12: rmsnorm_scale fused=%zu\n",
                                  norm_scale.size());
                    log_output(msg);
                }
            }
        }

        // LayerNorm affine: NORM -> MUL(1-D weight) [-> ADD(1-D bias)] folded
        // into the existing layernorm shader (flags bit0/bit1). Only when each
        // output has exactly one consumer and the weight/bias are readable
        // F32 rows in the host or weight buffer.
        if (g.vision && g.ln_affine && g.ln_ready && g.t1_param >= 0 && g.t2_param >= 0) {
            const auto readable_row = [](const ggml_tensor* t) {
                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->buffer &&
                       (ggml_backend_buffer_is_host(t->buffer) || t->buffer->buft == &kWeightsBuft);
            };
            for (const ggml_tensor* ln : mm) {
                if (ln->op != GGML_OP_NORM || !ln->src[0])
                    continue;
                const ggml_tensor* mul = nullptr;
                int uses = 0;
                bool other = false;
                for (const ggml_tensor* m : mm) {
                    if (m == ln)
                        continue;
                    bool refs = m->view_src == ln;
                    for (int s = 0; s < 4; ++s)
                        if (m->src[s] == ln)
                            refs = true;
                    if (!refs)
                        continue;
                    ++uses;
                    if (!mul && m->op == GGML_OP_MUL && m->src[0] == ln && m->src[1])
                        mul = m;
                    else
                        other = true;
                }
                if (uses != 1 || other || !mul)
                    continue;
                const ggml_tensor* x = ln->src[0];
                const ggml_tensor* w = mul->src[1];
                if (!readable_row(w) || w->ne[0] != mul->ne[0] || w->ne[1] != 1 || w->ne[2] != 1 ||
                    w->ne[3] != 1)
                    continue;
                if (ln->type != GGML_TYPE_F32 || ln->nb[0] != sizeof(float) || !ln->src[0] ||
                    x->type != GGML_TYPE_F32 || !x->buffer || !ggml_backend_buffer_is_host(x->buffer) ||
                    x->nb[0] != sizeof(float) || !ggml_is_contiguous(x) || mul->ne[0] != ln->ne[0] ||
                    mul->ne[1] != ln->ne[1] || mul->ne[2] != ln->ne[2] || mul->ne[3] != ln->ne[3] ||
                    !mul->buffer || !is_ours(mul->buffer->buft) || mul->type != GGML_TYPE_F32 ||
                    mul->nb[0] != sizeof(float))
                    continue;
                if (mul->data == x->data || ln->data == x->data)
                    continue; // fused shader reads x and writes the final output
                const ggml_tensor* bias = nullptr;
                const ggml_tensor* add = nullptr;
                for (const ggml_tensor* m : mm) {
                    if (m->op != GGML_OP_ADD || !m->src[0] || !m->src[1])
                        continue;
                    if (m->src[0] != mul && m->src[1] != mul)
                        continue;
                    const ggml_tensor* b = m->src[0] == mul ? m->src[1] : m->src[0];
                    if (!readable_row(b) || b->ne[0] != m->ne[0] || b->ne[1] != 1 || b->ne[2] != 1 ||
                        b->ne[3] != 1)
                        continue;
                    if (m->type != GGML_TYPE_F32 || !ggml_is_contiguous(m) ||
                        m->nb[0] != sizeof(float) || m->ne[0] != mul->ne[0] || m->ne[1] != mul->ne[1] ||
                        m->ne[2] != mul->ne[2] || m->ne[3] != mul->ne[3] || !m->buffer ||
                        !is_ours(m->buffer->buft))
                        continue;
                    bool mul_sole = true;
                    for (const ggml_tensor* o : mm) {
                        if (o == mul || o == m)
                            continue;
                        bool refs = o->view_src == mul;
                        for (int s = 0; s < 4; ++s)
                            if (o->src[s] == mul)
                                refs = true;
                        if (refs) {
                            mul_sole = false;
                            break;
                        }
                    }
                    if (!mul_sole)
                        continue;
                    add = m;
                    bias = b;
                    break;
                }
                ln_affine.emplace(ln, LnAffine{w, bias, add ? add : mul});
                ln_affine_skip.insert(mul);
                if (add)
                    ln_affine_skip.insert(add);
            }
        }

        // Q8_0 fast GEMM epilogue: fuse bias ADD, optional residual ADD and
        // optional GELU after it into the GEMM store. The GEMM writes the final
        // tensor directly and the absorbed nodes are skipped.
        if (g.gemm_epilogue && g.vision && g.t1_param >= 0 && g.t2_param >= 0) {
            const auto sole_consumer = [&](const ggml_tensor* t) -> const ggml_tensor* {
                const ggml_tensor* only = nullptr;
                int uses = 0;
                for (const ggml_tensor* m : mm) {
                    if (m == t)
                        continue;
                    bool refs = m->view_src == t;
                    for (int s = 0; s < 4; ++s)
                        if (m->src[s] == t)
                            refs = true;
                    if (!refs)
                        continue;
                    only = m;
                    if (++uses > 1)
                        return nullptr;
                }
                return uses == 1 ? only : nullptr;
            };
            for (const ggml_tensor* mat : mm) {
                if (mat->op != GGML_OP_MUL_MAT || !mat->src[0] || !mat->src[1])
                    continue;
                const ggml_type wt = mat->src[0]->type;
                bool epi_ok = false;
                if (wt == GGML_TYPE_Q8_0) {
                    epi_ok = f32x_available(g, mat) && f32x_gemm(g, mat) &&
                             f32x_gemm_cols(g, mat) == 64 &&
                             ((g.gemm_v2 && g.gemm_q80_fast_ready) || g.gemm_tile4x8_q80_ready) &&
                             !g.gemm_q8_v2 && !q8super_shape_ok(g, mat);
                } else if (wt == GGML_TYPE_Q4_K || wt == GGML_TYPE_Q6_K) {
                    const bool vec_ready =
                        g.gemm_vec != 0 &&
                        (wt == GGML_TYPE_Q4_K ? g.gemm_vec_q4k_ready : g.gemm_vec_q6k_ready);
                    epi_ok = vec_ready && g.gemm_pipe && f32x_available(g, mat) && f32x_gemm(g, mat) &&
                             f32x_gemm_cols(g, mat) == 64 &&
                             !(wt == GGML_TYPE_Q4_K && g.gemm_tile128 &&
                               d3d12_gemm_q4k_tile128(mat->src[0]->ne[1], mat->ne[1]));
                }
                if (!epi_ok)
                    continue;
                const ggml_tensor* add = sole_consumer(mat);
                if (!add || add->op != GGML_OP_ADD || !add->src[0] || !add->src[1] ||
                    (add->src[0] != mat && add->src[1] != mat))
                    continue;
                if (norm_add_skip.count(add))
                    continue; // already fused into RMSNorm; the norm reads both addends
                const ggml_tensor* other = add->src[0] == mat ? add->src[1] : add->src[0];
                if (!other || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other) ||
                    !other->buffer ||
                    !(ggml_backend_buffer_is_host(other->buffer) ||
                      other->buffer->buft == &kWeightsBuft))
                    continue;
                if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
                    add->nb[0] != sizeof(float) || add->ne[0] != mat->ne[0] ||
                    add->ne[1] != mat->ne[1] || add->ne[2] != mat->ne[2] || add->ne[3] != mat->ne[3] ||
                    !add->buffer || !is_ours(add->buffer->buft))
                    continue;
                const bool other_bias = other->ne[0] == mat->ne[0] && other->ne[1] == 1 &&
                                        other->ne[2] == 1 && other->ne[3] == 1;
                const bool other_resid = other->ne[0] == mat->ne[0] && other->ne[1] == mat->ne[1] &&
                                         other->ne[2] == mat->ne[2] && other->ne[3] == mat->ne[3];
                if (!other_bias && !other_resid)
                    continue;
                std::uint32_t flags = 0;
                const ggml_tensor* out = add;
                const ggml_tensor* bias = nullptr;
                const ggml_tensor* resid = nullptr;
                if (other_bias) {
                    flags = 1u;
                    bias = other;
                    const ggml_tensor* next = sole_consumer(add);
                    if (next && next->op == GGML_OP_ADD && next->src[0] && next->src[1] &&
                        (next->src[0] == add || next->src[1] == add)) {
                        const ggml_tensor* r = next->src[0] == add ? next->src[1] : next->src[0];
                        if (r && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) &&
                            r->ne[0] == add->ne[0] && r->ne[1] == add->ne[1] &&
                            r->ne[2] == add->ne[2] && r->ne[3] == add->ne[3] && r->buffer &&
                            (ggml_backend_buffer_is_host(r->buffer) ||
                             r->buffer->buft == &kWeightsBuft) &&
                            next->type == GGML_TYPE_F32 && ggml_is_contiguous(next) &&
                            next->nb[0] == sizeof(float) && next->ne[0] == add->ne[0] &&
                            next->ne[1] == add->ne[1] && next->ne[2] == add->ne[2] &&
                            next->ne[3] == add->ne[3] && next->buffer && is_ours(next->buffer->buft)) {
                            flags |= 2u;
                            resid = r;
                            out = next;
                            gemm_epi_skip.insert(next);
                        }
                    }
                } else {
                    flags = 2u;
                    resid = other;
                }
                const ggml_tensor* n2 = sole_consumer(out);
                if (n2 && n2->op == GGML_OP_UNARY && ggml_get_unary_op(n2) == GGML_UNARY_OP_GELU &&
                    n2->src[0] == out && n2->type == GGML_TYPE_F32 && ggml_is_contiguous(n2) &&
                    n2->nb[0] == sizeof(float) && n2->ne[0] == out->ne[0] && n2->ne[1] == out->ne[1] &&
                    n2->ne[2] == out->ne[2] && n2->ne[3] == out->ne[3] && n2->buffer &&
                    is_ours(n2->buffer->buft)) {
                    flags |= 4u;
                    out = n2;
                    gemm_epi_skip.insert(n2);
                }
                if (g.vision_oplog) {
                    char msg[512];
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] d3d12: epi %s k=%lld n=%lld nc=%lld flags=%u "
                                  "bias=%s resid=%s out=%s resid_alias_out=%d\n",
                                  ggml_type_name(wt), static_cast<long long>(mat->src[0]->ne[0]),
                                  static_cast<long long>(mat->src[0]->ne[1]),
                                  static_cast<long long>(mat->ne[1]), flags, bias ? bias->name : "-",
                                  resid ? resid->name : "-", out->name,
                                  resid && out && resid->data == out->data ? 1 : 0);
                    log_output(msg);
                }
                gemm_epi.emplace(mat, GemmEpi{out, bias, resid, flags});
                gemm_epi_skip.insert(add);
            }
            if (!gemm_epi.empty()) {
                static bool epi_logged = false;
                if (!epi_logged) {
                    epi_logged = true;
                    char msg[128];
                    std::snprintf(msg, sizeof(msg), "[xllama] d3d12: gemm_epilogue fused=%zu\n",
                                  gemm_epi.size());
                    log_output(msg);
                }
            }
        }
        if (!ln_affine.empty()) {
            static bool ln_logged = false;
            if (!ln_logged) {
                ln_logged = true;
                char msg[128];
                std::snprintf(msg, sizeof(msg), "[xllama] d3d12: ln_affine fused=%zu\n",
                              ln_affine.size());
                log_output(msg);
            }
        }

        plan.n_sc = plan.sc_fuse.size();
        plan.n_scale = plan.norm_scale.size();
        plan.n_epi = plan.gemm_epi.size();
        plan.n_ln = plan.ln_affine.size();
    }
    const auto& sc_fuse = plan.sc_fuse;
    const auto& sc_skip = plan.sc_skip;
    const auto& gdn_fuse = plan.gdn_fuse;
    const auto& gdn_skip = plan.gdn_skip;
    const auto& norm_mul = plan.norm_mul;
    const auto& norm_mul_skip = plan.norm_mul_skip;
    const auto& norm_add = plan.norm_add;
    const auto& norm_add_skip = plan.norm_add_skip;
    const auto& norm_scale = plan.norm_scale;
    const auto& norm_scale_skip = plan.norm_scale_skip;
    const auto& ln_affine = plan.ln_affine;
    const auto& ln_affine_skip = plan.ln_affine_skip;
    const auto& gemm_epi = plan.gemm_epi;
    const auto& gemm_epi_skip = plan.gemm_epi_skip;
    g.shortconv_fused_seen += plan.n_sc;
    g.norm_scale_seen += plan.n_scale;
    g.gemm_epi_seen += plan.n_epi;
    g.ln_affine_seen += plan.n_ln;
    const auto t0 = std::chrono::steady_clock::now();
    g.phase.plan_ms +=
        std::chrono::duration<double, std::milli>(t0 - plan_t0).count();
    g.last_gpu_ms = 0.0;
    g.last_error.clear();
    // Activations are quantized on the CPU before the GPU reads them, so a
    // matmul whose input another matmul of the same batch produces (a dependent
    // chain) waits for that batch. Matmuls sharing an input (q/k/v, gate/up)
    // share one quantized copy.
    std::vector<Op> ops;
    std::vector<const ggml_tensor*> produced; // outputs of `ops`
    D3d12QuantCache done;
    struct RopeTable { // a cos/sin table staged in this submission
        const void* pos;
        std::int64_t n;
        D3d12RopeParams p;
        std::size_t off;
    };
    std::vector<RopeTable> tables;
    struct FaMaskTable { // one F16 mask staged per graph, reused by all layers
        const void* data;
        std::size_t bytes, stride, off;
    };
    std::vector<FaMaskTable> fa_masks;
    std::size_t used = 0;
    // Dynamic host -> xq copies done by planning; replayed before re-executing
    // the cached command list. Unsupported staging forms disable the cache.
    std::vector<std::function<void()>> restage;
    bool restage_ok = true;
    const auto restage_memcpy = [&](std::size_t off, const ggml_tensor* src, std::size_t bytes) {
        const std::uint8_t* base = g.xq_ptr;
        restage.push_back([base, off, src, bytes]() {
            std::memcpy(const_cast<std::uint8_t*>(base) + off, src->data, bytes);
        });
    };
    // Async ring: `produced` tracks the batch being collected;
    // produced_inflight tracks outputs of submitted-but-not-yet-harvested
    // batches by owning token. The collector stages into slots[cur_slot]
    // only (g.xq_ptr/g.xq_bytes mirror it); flush advances cur_slot and
    // acquires the next slot before returning, so staging never touches a
    // slot still in flight. Any CPU read of an inflight-produced tensor goes
    // through hazard_guard, which waits that producer's fence first.
    const bool async_mode = g.async_ring > 1;
    int cur_slot = 0;
    const auto set_cur_slot = [&](int s) {
        cur_slot = s;
        g.cur_slot = s;
        g.xq_ptr = g.slots[s].xq_ptr;
        g.xq_bytes = g.slots[s].xq_bytes;
    };
    set_cur_slot(0);
    std::vector<SubmittedBatch> inflight; // submission order
    struct InflightProd {
        const ggml_tensor* base;
        std::uint64_t seq;
    };
    std::vector<InflightProd> produced_inflight;
    std::uint64_t next_seq = 0;
    bool any_submitted = false;
    bool drain_failed = false;
    // Wait the fence of token `seq` and harvest it plus every earlier token
    // (monotonic fence: completing the later value completes the earlier
    // ones, and their readbacks map safely in submission order).
    const auto wait_up_to = [&](std::uint64_t seq) -> bool {
        std::size_t pos = inflight.size();
        for (std::size_t i = 0; i < inflight.size(); ++i)
            if (inflight[i].seq == seq) {
                pos = i;
                break;
            }
        if (pos == inflight.size())
            return true; // already harvested
        double wait_ms = 0.0;
        if (!wait_fence_value(g, g.slots[inflight[pos].slot].fence_value, &wait_ms)) {
            drain_failed = true;
            return false;
        }
        for (std::size_t i = 0; i <= pos; ++i)
            harvest_batch(g, inflight[i], i == pos ? wait_ms : 0.0);
        inflight.erase(inflight.begin(), inflight.begin() + static_cast<std::ptrdiff_t>(pos + 1));
        produced_inflight.erase(std::remove_if(produced_inflight.begin(), produced_inflight.end(),
                                               [&](const InflightProd& e) { return e.seq <= seq; }),
                                produced_inflight.end());
        return true;
    };
    const auto drain_inflight = [&]() -> bool {
        if (inflight.empty())
            return true;
        if (drain_failed)
            return false;
        return wait_up_to(inflight.back().seq);
    };
    // A slot may only be recorded into (Reset) or reallocated once its fence
    // completed and its batch was harvested.
    const auto acquire_slot = [&](int s) -> bool {
        if (!g.slots[s].in_flight)
            return true;
        for (const SubmittedBatch& b : inflight)
            if (b.slot == s)
                return wait_up_to(b.seq);
        double untouched_ms = 0.0; // untracked poisoned slot: wait, never Reset blind
        if (!wait_fence_value(g, g.slots[s].fence_value, &untouched_ms)) {
            drain_failed = true;
            return false;
        }
        g.slots[s].in_flight = false;
        return true;
    };
    // Before any CPU read of a tensor's data: if its latest producer is still
    // in flight, wait + harvest that producer (and everything before it).
    const auto hazard_guard = [&](const ggml_tensor* t) -> bool {
        if (!async_mode || !t)
            return true;
        const ggml_tensor* b = base_of(t);
        for (std::size_t i = produced_inflight.size(); i-- > 0;)
            if (produced_inflight[i].base == b)
                return wait_up_to(produced_inflight[i].seq);
        return true;
    };
    // Every graph-failure return drains the ring first: no list may still be
    // executing after graph_compute returns (synchronize stays nullptr).
    const auto fail = [&]() -> ggml_status {
        drain_inflight();
        return GGML_STATUS_FAILED;
    };
    // Pre-grow to the previous calls' high-water: nothing is staged yet
    // and the previous call's fences completed, so reallocating here
    // cannot strand pending offsets. Both ring slots, so a mid-graph
    // ensure_xq_slot stays off the hot path after warmup.
    if (g.xq_peak > g.slots[0].xq_bytes && !ensure_xq_slot(g, 0, g.xq_peak))
        return fail();
    if (async_mode && g.xq_peak > g.slots[1].xq_bytes && !ensure_xq_slot(g, 1, g.xq_peak))
        return fail();
    set_cur_slot(0);
    int flushes_done = 0;
    auto flush = [&]() -> bool {
        if (ops.empty())
            return true;
        ++flushes_done;
        g.xq_peak = std::max(g.xq_peak, used);
        if (!async_mode) {
            const bool ok = submit_ops(g, ops, cur_slot);
            ops.clear();
            produced.clear();
            done.clear();
            tables.clear();
            fa_masks.clear();
            used = 0;
            return ok;
        }
        // max_ops slices on top of the ring submission (the collector owns
        // slicing here; the synchronous submit_ops slices recursively).
        std::size_t chunk_n = ops.size();
        if (g.vision && g.vision_max_ops > 0)
            chunk_n = static_cast<std::size_t>(g.vision_max_ops);
        // The whole batch was staged into cur_slot's xq, so every chunk must
        // record against that same slot (acquiring it between chunks serializes
        // the chunks, but keeps their xq offsets valid; with the default
        // max_ops=0 there is a single chunk and nothing serializes).
        std::uint64_t last_seq = next_seq;
        for (std::size_t begin = 0; begin < ops.size(); begin += chunk_n) {
            const std::size_t end = std::min(begin + chunk_n, ops.size());
            const std::vector<Op> chunk(ops.begin() + static_cast<std::ptrdiff_t>(begin),
                                        ops.begin() + static_cast<std::ptrdiff_t>(end));
            if (!acquire_slot(cur_slot))
                return false;
            SubmittedBatch tok;
            if (!submit_ops(g, chunk, cur_slot, true, &tok, any_submitted))
                return false;
            tok.seq = next_seq++;
            last_seq = tok.seq;
            any_submitted = true;
            inflight.push_back(std::move(tok));
        }
        // Advance and acquire the next slot before staging into it: this is
        // the only backpressure point besides hazard guards.
        set_cur_slot((cur_slot + 1) % 2);
        if (!acquire_slot(cur_slot))
            return false;
        for (const ggml_tensor* p : produced)
            produced_inflight.push_back(InflightProd{p, last_seq});
        ops.clear();
        produced.clear();
        done.clear();
        tables.clear();
        fa_masks.clear();
        used = 0;
        return true;
    };
    // Debug: why a submission ended, so a small batch size can be traced to
    // its trigger instead of guessed. Capped per process, and behind the
    // d3d12-verbose-log.txt knob (default off: silent on the hot path).
    const bool verbose_log = d3d12_verbose_log_enabled();
    int flush_log = 0;
    auto flush_r = [&](const char* why) -> bool {
        if (verbose_log && !ops.empty() && flush_log < 300) {
            ++flush_log;
            char msg[192];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12be: flush reason=%s ops=%zu first=%s last=%s\n", why,
                          ops.size(), ops.front().node->name, ops.back().node->name);
            log_output(msg);
        }
        return flush();
    };
    for (const ggml_tensor* node : mm) {
        if (sc_skip.count(node) || gdn_skip.count(node))
            continue;
        const auto fused = sc_fuse.find(node);
        if (fused != sc_fuse.end()) {
            const FusedShortconv& f = fused->second;
            const ggml_tensor* weight = node->src[1];
            const ggml_tensor* out_node = f.silu ? f.silu : node;
            // b*x, weight and state are all device-visible; the CONCAT output
            // they used to go through is not written at all.
            Op o{out_node, 0, 0, false};
            o.elem = 12;
            o.staged = false;
            o.staged1 = false;
            o.sc_d = static_cast<std::uint32_t>(node->ne[0]);   // channels
            o.sc_e = static_cast<std::uint32_t>(node->ne[1]);   // tokens
            o.sc_t = static_cast<std::uint32_t>(weight->ne[0]); // taps
            o.sc_s = static_cast<std::uint32_t>(f.bx->nb[0] / sizeof(float));
            o.eps_bits = static_cast<std::uint32_t>(f.bx->nb[1] / sizeof(float));
            o.fa_mask_stride = static_cast<std::uint32_t>(weight->nb[1] / sizeof(float));
            o.sc_flags = f.silu ? 1u : 0u;
            // Every admitted state layout is [taps-1, C] (or a flattened
            // row of that tensor): the channel stride is taps-1 floats. The
            // CONCAT itself has taps rows (state plus new tokens), and a
            // build_rs reshape can expose the flattened row stride instead.
            o.fa_dk = static_cast<std::uint32_t>(weight->ne[0] - 1);
            o.fused_bx_va = tensor_va(f.bx);
            o.fused_state_va = tensor_va(f.state);
            o.fused_weight_va = tensor_va(weight);
            o.hazard_read0 = f.bx;
            o.hazard_read1 = f.state;
            ops.push_back(o);
            // The state write must follow the convolution's state reads: a UAV
            // barrier before elem 13 orders the two dispatches.
            Op s{node, 0, 0, false};
            s.elem = 13;
            s.staged = false;
            s.staged1 = false;
            s.sc_d = o.sc_d;
            s.sc_e = o.sc_e;
            s.sc_t = o.sc_t;
            s.sc_s = o.sc_s;
            s.eps_bits = o.eps_bits;
            s.fa_dk = o.fa_dk;
            s.fused_bx_va = o.fused_bx_va;
            s.fused_state_va = o.fused_state_va;
            s.fused_state_wr_va = f.state_dst ? tensor_va(f.state_dst) : o.fused_state_va;
            s.hazard_read0 = f.bx;
            s.hazard_read1 = f.state;
            s.hazard_write = f.state_dst ? f.state_dst : f.state;
            ops.push_back(s);
            produced.push_back(base_of(out_node));
            done.clear();
            continue;
        }
        if (norm_mul_skip.count(node))
            continue; // emitted by the fused RMSNorm below
        if (norm_add_skip.count(node))
            continue; // emitted by the fused ADD+RMSNorm below
        if (norm_scale_skip.count(node))
            continue; // emitted by the fused RMSNorm+SCALE on the RMS_NORM node
        if (ln_affine_skip.count(node))
            continue; // emitted by the fused LayerNorm affine on the NORM node
        if (gemm_epi_skip.count(node))
            continue; // emitted by the fused Q8_0 GEMM epilogue
        {
            const auto la = ln_affine.find(node);
            if (la != ln_affine.end()) {
                const ggml_tensor* x = node->src[0];
                Op o{la->second.out, 0, 0, false};
                o.elem = 14;
                o.staged = false;
                o.total = static_cast<std::uint32_t>(node->ne[0]);
                o.rows = static_cast<std::uint32_t>(ggml_nrows(node));
                float eps = 0.0f;
                std::memcpy(&eps, node->op_params, sizeof(eps));
                std::memcpy(&o.eps_bits, &eps, sizeof(eps));
                o.fused_bx_va = tensor_va(x);
                o.fused_weight_va = tensor_va(la->second.w);
                o.norm_w = true;
                o.hazard_read0 = x;
                if (la->second.b) {
                    o.add_b_va = tensor_va(la->second.b);
                    o.norm_b = true;
                    o.hazard_read1 = la->second.b;
                }
                ops.push_back(o);
                produced.push_back(base_of(la->second.out));
                continue;
            }
        }
        {
            const auto nm = norm_mul.find(node);
            if (nm != norm_mul.end()) {
                const ggml_tensor* mul = nm->second;
                const ggml_tensor* x = node->src[0];
                const auto na = norm_add.find(node);
                const ggml_tensor* add = na != norm_add.end() ? na->second : nullptr;
                if (add)
                    x = add->src[0];
                if (!x || !x->buffer)
                    return fail();
                Op o{mul, 0, 0, false};
                o.elem = 1;
                o.total = static_cast<std::uint32_t>(ggml_nelements(mul));
                o.rows = static_cast<std::uint32_t>(ggml_nrows(mul));
                float eps = 0.0f;
                std::memcpy(&eps, node->op_params, sizeof(eps));
                std::uint32_t eps_bits = 0;
                std::memcpy(&eps_bits, &eps, sizeof(eps_bits));
                o.eps_bits = eps_bits;
                // Strided rows the shader can read in place are bound by VA
                // (host buft); anything else is gathered dense by rows into
                // the scratch -- never a raw span copy, which would mix the
                // interleaved neighbour data into the rows.
                const bool x_strided = !ggml_is_contiguous(x);
                const bool x_bind = x->buffer->buft == &kHostBuft && rms_rows_readable(x);
                if (x_bind) {
                    o.staged = false;
                    if (x_strided) {
                        o.rms_strided = true;
                        o.rms_s1 = static_cast<std::uint32_t>(x->nb[1] / 4);
                        o.rms_s2 = static_cast<std::uint32_t>(x->ne[2] > 1 ? x->nb[2] / 4 : 0);
                        o.rms_ne1 = static_cast<std::uint32_t>(x->ne[1]);
                    }
                } else {
                    if (x_strided &&
                        std::find(produced.begin(), produced.end(), base_of(x)) != produced.end() &&
                        !flush_r("rms-fused-gather"))
                        return fail();
                    const std::size_t bytes =
                        x_strided ? static_cast<std::size_t>(ggml_nelements(x)) * sizeof(float)
                                  : static_cast<std::size_t>(ggml_nbytes(x));
                    if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                        return fail();
                    if (!ensure_xq_slot(g, cur_slot, used + bytes))
                        return fail();
                    if (!hazard_guard(x))
                        return fail();
                    if (x_strided) {
                        const std::size_t row_bytes =
                            static_cast<std::size_t>(x->ne[0]) * sizeof(float);
                        float* dstp = reinterpret_cast<float*>(g.xq_ptr + used);
                        for (std::int64_t s = 0; s < x->ne[3]; ++s)
                            for (std::int64_t t = 0; t < x->ne[2]; ++t)
                                for (std::int64_t h = 0; h < x->ne[1]; ++h)
                                    std::memcpy(dstp +
                                                    ((static_cast<std::size_t>(s * x->ne[2] + t) *
                                                          static_cast<std::size_t>(x->ne[1]) +
                                                      static_cast<std::size_t>(h)) *
                                                     static_cast<std::size_t>(x->ne[0])),
                                                static_cast<const std::uint8_t*>(x->data) +
                                                    s * x->nb[3] + t * x->nb[2] + h * x->nb[1],
                                                row_bytes);
                        restage_ok = false;
                    } else {
                        std::memcpy(g.xq_ptr + used, x->data, bytes);
                        restage_memcpy(used, x, bytes);
                    }
                    o.xq_off = used;
                    used += (bytes + 255) & ~std::size_t(255);
                    o.staged = true;
                }
                o.fused_bx_va = o.staged ? 0 : tensor_va(x);
                o.norm_w = true;
                if (add) {
                    o.norm_add = true;
                    o.add_b_va = tensor_va(add->src[1]);
                    o.add_sum_va = tensor_va(add);
                }
                if (g.gelu_vec4 && g.elementwise && g.rmsnorm_vec4_ready) {
                    const auto aligned16 = [](const ggml_tensor* t) {
                        return !t || !t->data ||
                               (reinterpret_cast<std::uintptr_t>(t->data) & 15u) == 0u;
                    };
                    const ggml_tensor* w = mul->src[1];
                    const ggml_tensor* b = add ? add->src[1] : nullptr;
                    const bool x_ok = o.staged || aligned16(x);
                    const bool add_ok = !add || (aligned16(add) && aligned16(b));
                    if (aligned16(mul) && aligned16(w) && x_ok && add_ok)
                        o.vec4 = true;
                }
                ops.push_back(o);
                produced.push_back(base_of(mul));
                if (add)
                    produced.push_back(base_of(add));
                continue;
            }
        }
        if (node->op == GGML_OP_IM2COL) {
            const ggml_tensor* w = node->src[0];
            const ggml_tensor* img = node->src[1];
            if (!img || !w)
                return fail();
            Op o{node, 0, 0, false};
            o.elem = 18;
            o.staged = false;
            o.sc_d = static_cast<std::uint32_t>(img->ne[0]);
            o.sc_e = static_cast<std::uint32_t>(img->ne[1]);
            o.sc_t = static_cast<std::uint32_t>(img->ne[2]);
            o.sc_s = static_cast<std::uint32_t>(w->ne[0] * w->ne[1]);
            o.eps_bits = static_cast<std::uint32_t>(w->ne[0]);
            o.fa_dk = static_cast<std::uint32_t>(node->ne[1]);
            o.total = static_cast<std::uint32_t>(node->ne[2]);
            o.fa_mask_stride = static_cast<std::uint32_t>(node->ne[1] * node->ne[2]);
            ops.push_back(o);
            produced.push_back(base_of(node));
            done.clear();
            continue;
        }
        if (node->op == GGML_OP_UPSCALE) {
            const ggml_tensor* a = node->src[0];
            if (!a)
                return fail();
            const std::int64_t IW = a->ne[0], IH = a->ne[1], C = a->ne[2];
            const std::int64_t OW = node->ne[0], OH = node->ne[1];
            const int32_t flags = node->op_params[0];
            const bool align = (flags & GGML_SCALE_FLAG_ALIGN_CORNERS) != 0;
            const float off = align ? 0.0f : 0.5f;
            const float sf0 =
                align && OW > 1 && IW > 1 ? (float)(OW - 1) / (IW - 1) : (float)OW / IW;
            const float sf1 =
                align && OH > 1 && IH > 1 ? (float)(OH - 1) / (IH - 1) : (float)OH / IH;
            std::uint32_t sf0b = 0, sf1b = 0, offb = 0;
            std::memcpy(&sf0b, &sf0, sizeof(sf0b));
            std::memcpy(&sf1b, &sf1, sizeof(sf1b));
            std::memcpy(&offb, &off, sizeof(offb));
            // pos_embd is a permuted view. Its buffer is inherited from the
            // root tensor after ggml_backend_view_init; resolve the root here
            // too so a view the scheduler did not init still binds a valid VA.
            const ggml_tensor* src0 = a;
            while (!src0->buffer && src0->view_src)
                src0 = src0->view_src;
            if (!src0->buffer || !is_ours(src0->buffer->buft))
                return fail();
            Op o{node, 0, 0, false};
            o.elem = 19;
            o.fused_bx_va = tensor_va(src0) +
                            static_cast<std::size_t>(static_cast<const std::uint8_t*>(a->data) -
                                                     static_cast<const std::uint8_t*>(src0->data));
            o.sc_d = static_cast<std::uint32_t>(IW);
            o.sc_e = static_cast<std::uint32_t>(IH);
            o.sc_t = static_cast<std::uint32_t>(C);
            o.sc_s = static_cast<std::uint32_t>(OW);
            o.eps_bits = static_cast<std::uint32_t>(OH);
            o.fa_dk = sf0b;
            o.fa_mask_stride = sf1b;
            o.af_k = offb;
            o.af_w1 = static_cast<std::uint32_t>(a->nb[0] / sizeof(float));
            o.af_w2 = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
            o.af_x1 = static_cast<std::uint32_t>(a->nb[2] / sizeof(float));
            o.total = static_cast<std::uint32_t>(OW * OH * C);
            // v2 (LDS-tiled, coalesced): channel-contiguous input, align-corners
            // highlight mapping (off==0), OW==32, C a multiple of 32 and the
            // input x slots inside the 64-entry LDS tile. Otherwise keep v1.
            if (g.upscale_v2 && g.upscale_v2_ready && off == 0.0f && o.af_x1 == 1u && OW == 32 &&
                C % 32 == 0 && IW <= 64)
                o.mode = 1;
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        if (node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_CPY || node->op == GGML_OP_CONT ||
            node->op == GGML_OP_DUP || node->op == GGML_OP_CONCAT) {
            // KV writes, CONT (clip attention v permute) and shortconv
            // state snapshots/copies. The sources are D3D12_Host views in
            // production (offload_kqv=true); the index vector of SET_ROWS may
            // come from a CPU host buffer and is staged.
            const ggml_tensor* a = node->src[0];
            const bool set_rows = node->op == GGML_OP_SET_ROWS;
            const bool concat = node->op == GGML_OP_CONCAT;
            const ggml_tensor* second = set_rows ? node->src[1] : (concat ? node->src[1] : nullptr);
            // The shader binds both sides by GPU VA, so any of the heaps
            // works (D3D12_Host or the device-local D3D12_KV). The ids of
            // SET_ROWS are still CPU-staged, hence the host check on second.
            const auto gpu_tensor = [](const ggml_tensor* t) {
                return !t->buffer || is_ours(t->buffer->buft);
            };
            const bool cast_f16 =
                !set_rows && !concat && a->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F16;
            const bool set_rows_f32 = set_rows && node->type == GGML_TYPE_F32;
            const bool set_rows_q8 = set_rows && node->type == GGML_TYPE_Q8_0;
            if ((!cast_f16 && !g.kv_ops_ready) || (cast_f16 && !g.cpy_f32_f16_ready) ||
                (set_rows_f32 && !g.set_rows_f32_ready) || (set_rows_q8 && !g.set_rows_q8_ready) ||
                !gpu_tensor(a) || !gpu_tensor(node) ||
                (second && (!second->buffer || !ggml_backend_buffer_is_host(second->buffer)))) {
                log_output("[xllama] d3d12: KV op refused at compute time; graph failed\n");
                return fail();
            }
            if (ggml_nelements(node) == 0)
                continue;
            Op o{node, 0, 0, false};
            o.elem = set_rows ? 9 : (concat ? 11 : 10);
            o.staged = false;
            o.staged1 = false;
            const auto stage_second = [&]() -> bool {
                if (!second->buffer || second->buffer->buft == &kHostBuft)
                    return true;
                const std::size_t bytes = static_cast<std::size_t>(ggml_nbytes(second));
                if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                    return false;
                if (!ensure_xq_slot(g, cur_slot, used + bytes))
                    return false;
                if (!hazard_guard(second))
                    return false;
                std::memcpy(g.xq_ptr + used, second->data, bytes);
                restage_memcpy(used, second, bytes);
                o.b_off = used;
                o.staged1 = true;
                used += (bytes + 255) & ~std::size_t(255);
                return true;
            };
            if (set_rows) {
                if (!second->data) {
                    log_output("[xllama] d3d12: SET_ROWS ids unavailable at compute time; "
                               "graph failed\n");
                    return fail();
                }
                // The ids are read by the CPU before the shader dispatch. If a
                // GPU op in this batch produced them, submit that op first and
                // then wait for its fence; otherwise validation can read stale
                // host data while the GPU later reads fresh ids.
                if (std::find(produced.begin(), produced.end(), base_of(second)) !=
                    produced.end()) {
                    if (!flush_r("setrows-dep"))
                        return fail();
                }
                if (!hazard_guard(second))
                    return fail();
                const auto* id_bytes = static_cast<const std::uint8_t*>(second->data);
                for (std::int64_t i = 0; i < second->ne[0]; ++i) {
                    std::int64_t slot = 0;
                    if (second->type == GGML_TYPE_I64) {
                        std::memcpy(&slot, id_bytes + i * sizeof(std::int64_t), sizeof(slot));
                    } else {
                        std::int32_t v = 0;
                        std::memcpy(&v, id_bytes + i * sizeof(std::int32_t), sizeof(v));
                        slot = v;
                    }
                    if (slot < 0 || slot >= node->ne[1]) {
                        log_output("[xllama] d3d12: SET_ROWS id out of range at compute time; "
                                   "graph failed\n");
                        return fail();
                    }
                }
                if (!stage_second())
                    return fail();
                const std::int64_t nc = a->ne[0];
                const bool q8dst = node->type == GGML_TYPE_Q8_0;
                const bool f32dst = node->type == GGML_TYPE_F32;
                const std::int64_t step = q8dst ? 64 : (f32dst ? 1 : 2);
                o.total = static_cast<std::uint32_t>((nc / step) * a->ne[1]);
                o.sc_d = static_cast<std::uint32_t>(nc / step);
                o.sc_e = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.sc_t = second->type == GGML_TYPE_I64 ? 8u : 4u;
                o.sc_s = static_cast<std::uint32_t>(node->nb[1] / sizeof(float));
            } else if (concat) {
                o.total = static_cast<std::uint32_t>(node->ne[0] * node->ne[1]);
                o.sc_d = static_cast<std::uint32_t>(node->ne[0]);
                o.sc_e = static_cast<std::uint32_t>(node->ne[1]);
                o.sc_t = static_cast<std::uint32_t>(a->ne[0]); // split (src0 rows)
                o.sc_s = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.eps_bits = static_cast<std::uint32_t>(second->nb[0] / sizeof(float));
                o.fa_dk = static_cast<std::uint32_t>(second->nb[1] / sizeof(float));
            } else if (cast_f16) {
                // F32 -> F16 cast of a permuted view (tower K/V): like the
                // 3D copy below, but one thread per pair and an F16 dst.
                if (a->nb[0] == 0 || a->nb[1] == 0 || a->nb[2] == 0 ||
                    a->nb[0] % sizeof(float) != 0 || a->nb[1] % sizeof(float) != 0 ||
                    a->nb[2] % sizeof(float) != 0 || a->ne[3] > 1 || node->ne[3] > 1 ||
                    a->ne[0] % 2 != 0)
                    return fail();
                const std::int64_t last = (static_cast<std::int64_t>(a->ne[0] - 1) * a->nb[0] +
                                           static_cast<std::int64_t>(a->ne[1] - 1) * a->nb[1] +
                                           static_cast<std::int64_t>(a->ne[2] - 1) * a->nb[2]) /
                                          static_cast<std::int64_t>(sizeof(float));
                if (last < 0 ||
                    last > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max() / 4))
                    return fail();
                o.elem = 24;
                o.sc_d = static_cast<std::uint32_t>(a->ne[0]);
                o.sc_e = static_cast<std::uint32_t>(a->ne[1]);
                o.sc_t = static_cast<std::uint32_t>(a->ne[2]);
                o.sc_s = static_cast<std::uint32_t>(a->nb[0] / sizeof(float));
                o.eps_bits = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.fa_dk = static_cast<std::uint32_t>(a->nb[2] / sizeof(float));
                o.total = static_cast<std::uint32_t>(ggml_nelements(a) / 2);
                o.fa_mask_stride = static_cast<std::uint32_t>(last);
            } else if (a->ne[2] > 1 || a->ne[3] > 1 || a->nb[0] != sizeof(float) ||
                       a->nb[1] > a->ne[0] * static_cast<std::int64_t>(sizeof(float)) ||
                       node->ne[2] > 1 || node->ne[3] > 1) {
                // 3D/4D strided copy: source dims and strides in floats, total
                // and the last valid source index. The destination is
                // contiguous. Transposed, row-padded and 4D views take this
                // path; the 4D kernel is separate so a missing blob fails safe.
                std::int64_t last = 0;
                if (a->ne[3] > 1) {
                    if (!g.copy4d_ready || node->ne[3] > 1 || a->nb[0] == 0 || a->nb[1] == 0 ||
                        a->nb[2] == 0 || a->nb[3] == 0 || a->nb[0] % sizeof(float) != 0 ||
                        a->nb[1] % sizeof(float) != 0 || a->nb[2] % sizeof(float) != 0 ||
                        a->nb[3] % sizeof(float) != 0)
                        return fail();
                    last = (static_cast<std::int64_t>(a->ne[0] - 1) * a->nb[0] +
                            static_cast<std::int64_t>(a->ne[1] - 1) * a->nb[1] +
                            static_cast<std::int64_t>(a->ne[2] - 1) * a->nb[2] +
                            static_cast<std::int64_t>(a->ne[3] - 1) * a->nb[3]) /
                           static_cast<std::int64_t>(sizeof(float));
                    o.elem = 32;
                    o.copy_nb3 = static_cast<std::uint32_t>(a->nb[3] / sizeof(float));
                } else {
                    if (!g.copy3d_ready || node->ne[3] > 1 || a->nb[0] == 0 || a->nb[1] == 0 ||
                        a->nb[2] == 0 || a->nb[0] % sizeof(float) != 0 ||
                        a->nb[1] % sizeof(float) != 0 || a->nb[2] % sizeof(float) != 0)
                        return fail();
                    last = (static_cast<std::int64_t>(a->ne[0] - 1) * a->nb[0] +
                            static_cast<std::int64_t>(a->ne[1] - 1) * a->nb[1] +
                            static_cast<std::int64_t>(a->ne[2] - 1) * a->nb[2]) /
                           static_cast<std::int64_t>(sizeof(float));
                    o.elem = 17;
                }
                if (last < 0 ||
                    last > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max() / 4))
                    return fail();
                o.sc_d = static_cast<std::uint32_t>(a->ne[0]);
                o.sc_e = static_cast<std::uint32_t>(a->ne[1]);
                o.sc_t = static_cast<std::uint32_t>(a->ne[2]);
                o.sc_s = static_cast<std::uint32_t>(a->nb[0] / sizeof(float));
                o.eps_bits = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.fa_dk = static_cast<std::uint32_t>(a->nb[2] / sizeof(float));
                o.total = static_cast<std::uint32_t>(ggml_nelements(a));
                // src_last is the largest byte offset/4, not total-1: a sparse
                // view can reach beyond its element count.
                o.fa_mask_stride = static_cast<std::uint32_t>(last);
            } else {
                // The 2D copy shader has no nb[2]/nb[3]; nelements is ne0*ne1.
                // COPY_MODE 0 reads src0_nb1 from c[4] (sc_s), not c[3].
                o.sc_d = static_cast<std::uint32_t>(a->ne[0]);
                o.sc_e = static_cast<std::uint32_t>(a->ne[1]);
                o.sc_t = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.sc_s = static_cast<std::uint32_t>(a->nb[1] / sizeof(float));
                o.total = static_cast<std::uint32_t>(ggml_nelements(a));
            }
            ops.push_back(o);
            produced.push_back(base_of(node));
            done.clear(); // this op writes memory a cached q8 copy could alias
            continue;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            const ggml_tensor* q = node->src[0];
            const ggml_tensor* k = node->src[1];
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* mask = node->src[3];
            if (ggml_nelements(node) == 0)
                continue;
            Op o{node, 0, 0, false};
            o.elem = 8;
            o.sc_d = static_cast<std::uint32_t>(k->ne[1]);    // n_kv
            o.sc_e = static_cast<std::uint32_t>(node->ne[2]); // N
            o.fa_dk = static_cast<std::uint32_t>(q->ne[0]);
            o.fa_mask_stride = mask ? static_cast<std::uint32_t>(mask->nb[1]) : 0;
            o.sc_t = static_cast<std::uint32_t>(q->ne[2]); // n_head
            o.sc_s = static_cast<std::uint32_t>(k->ne[2]); // n_head_kv
            o.total = static_cast<std::uint32_t>(q->ne[2] * node->ne[2]);
            o.rows = static_cast<std::uint32_t>(node->ne[2]);
            float scale = 1.0f;
            std::memcpy(&scale, node->op_params, sizeof(scale));
            std::uint32_t scale_bits = 0;
            std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
            o.eps_bits = scale_bits;
            o.fa_c[0] = static_cast<std::uint32_t>(k->ne[1]);
            o.fa_c[1] = static_cast<std::uint32_t>(node->ne[2]);
            o.fa_c[2] = static_cast<std::uint32_t>(q->ne[2]);
            o.fa_c[3] = static_cast<std::uint32_t>(k->ne[2]);
            o.fa_c[4] = static_cast<std::uint32_t>(q->ne[0]);
            o.fa_c[5] = scale_bits;
            o.fa_c[6] = static_cast<std::uint32_t>(q->nb[1]);
            o.fa_c[7] = static_cast<std::uint32_t>(q->nb[2]);
            o.fa_c[8] = static_cast<std::uint32_t>(k->nb[1]);
            o.fa_c[9] = static_cast<std::uint32_t>(k->nb[2]);
            o.fa_c[10] = static_cast<std::uint32_t>(v->nb[1]);
            o.fa_c[11] = static_cast<std::uint32_t>(v->nb[2]);
            o.fa_c[12] = mask ? static_cast<std::uint32_t>(mask->nb[1]) : 0;
            o.fa_c[13] = mask ? 1u : 0u;
            {
                const bool f16kv = k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16;
                const bool split_ok = g.fa_split && g.fa_split_ready && f16kv && node->ne[2] == 1 &&
                                      q->ne[2] <= 32 && (q->ne[0] == 64 || q->ne[0] == 128) &&
                                      k->ne[1] >= 512 && mask != nullptr;
                bool gqa_ok = false;
        #ifdef XLLAMA_D3D12_HAS_FA_GQA
                gqa_ok = split_ok && k->ne[2] > 0 && q->ne[2] == k->ne[2] * 4 && k->ne[1] >= 512;
        #endif
                o.fa_gqa = gqa_ok;
                o.fa_split = split_ok && !gqa_ok;
                o.fa_d256_gdec = g.fa_d256_gdec && g.fa_d256_gdec_ready && g.fa_partial_va &&
                                 f16kv && node->ne[2] == 1 && q->ne[0] == 256 &&
                                 k->ne[2] > 0 && q->ne[2] == k->ne[2] * 4 &&
                                 (!mask || mask->type == GGML_TYPE_F16) && !o.fa_split &&
                                 !o.fa_gqa &&
                                 6ull * static_cast<std::uint64_t>(q->ne[2]) * 258ull * 4ull <=
                                     16ull * 32ull * 130ull * 4ull;
                o.fa_d256_dec = g.fa_d256_dec && g.fa_d256_dec_ready && f16kv &&
                                node->ne[2] == 1 && q->ne[0] == 256 && !o.fa_split &&
                                !o.fa_gqa && !o.fa_d256_gdec;
                o.fa_splits =
                    o.fa_d256_gdec
                        ? static_cast<std::uint32_t>(std::min<std::int64_t>(
                              6, std::max<std::int64_t>(1, k->ne[1] / 32)))
                        : gqa_ok
                              ? static_cast<std::uint32_t>(std::min<std::int64_t>(
                                    16, std::max<std::int64_t>(2, (k->ne[1] + 255) / 256)))
                              : (o.fa_split
                                     ? static_cast<std::uint32_t>(std::min<std::int64_t>(
                                           8, std::max<std::int64_t>(
                                                  2, (k->ne[1] + 255) / 256)))
                                     : 0);
            }
            // Tower FA (dk=64, bidirectional, GQA 1:1, F16 KV): same fa_c
            // layout as the generic kernel, dedicated PSO behind the
            // opt-in knob. The planner only sets this when the PSO was
            // created, so dispatch can trust pso_fa_tower is non-null.
            // Tower48 uses the same shape predicate plus its own opt-in
            // knob/PSO and wins over tower32 (precedence tower48 >
            // tower > generic); tower32 stays selected only when
            // tower48 did not claim the op.
            o.fa_tower_v3 = g.fa_tower_v3 && g.fa_tower_v3_ready && k->type == GGML_TYPE_F16 &&
                            v->type == GGML_TYPE_F16 && q->ne[0] == 64 && mask == nullptr &&
                            q->ne[2] == k->ne[2] && !o.fa_split && !o.fa_gqa;
            o.fa_tower_v2 = !o.fa_tower_v3 && g.fa_tower_v2 && g.fa_tower_v2_ready &&
                            k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                            q->ne[0] == 64 && mask == nullptr && q->ne[2] == k->ne[2] &&
                            !o.fa_split && !o.fa_gqa;
            o.fa_tower64 = !o.fa_tower_v3 && !o.fa_tower_v2 && g.fa_tower64 && g.fa_tower64_ready &&
                           k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && q->ne[0] == 64 &&
                           mask == nullptr && q->ne[2] == k->ne[2] && !o.fa_split && !o.fa_gqa;
            o.fa_tower48 = !o.fa_tower_v3 && !o.fa_tower_v2 && !o.fa_tower64 && g.fa_tower48 &&
                           g.fa_tower48_ready && k->type == GGML_TYPE_F16 &&
                           v->type == GGML_TYPE_F16 && q->ne[0] == 64 && mask == nullptr &&
                           q->ne[2] == k->ne[2] && !o.fa_split && !o.fa_gqa;
            o.fa_tower = !o.fa_tower_v3 && !o.fa_tower_v2 && !o.fa_tower48 && !o.fa_tower64 &&
                         g.fa_tower && g.fa_tower_ready && k->type == GGML_TYPE_F16 &&
                         v->type == GGML_TYPE_F16 && q->ne[0] == 64 && mask == nullptr &&
                         q->ne[2] == k->ne[2] && !o.fa_split && !o.fa_gqa;
            // No CPU pack: submit_ops binds Q/K/V/mask as their tensor VAs.
            // The ROPE/SET_ROWS writes in this command list are ordered by the
            // UAV barrier before the FA dispatch.
            done.clear(); // the FA writes a tensor; drop cached q8 aliases
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            // No CPU pack: q/k/v/g/beta are bound as their tensor VAs (the
            // shader takes the ggml byte strides from fa_c), the state is
            // updated in place at u1 and the final state also lands in the
            // dst snapshot slot the graph's CPY reads. The UAV barrier
            // before this dispatch orders the producing writes.
            const ggml_tensor* v = node->src[2];
            const ggml_tensor* state = node->src[5];
            if (ggml_nelements(node) == 0)
                continue;
            Op o{node, 0, 0, false};
            o.elem = 21;
            o.fa_c[0] = static_cast<std::uint32_t>(v->ne[0]);            // S
            o.fa_c[1] = static_cast<std::uint32_t>(v->ne[1]);            // Hv
            o.fa_c[2] = static_cast<std::uint32_t>(node->src[0]->ne[1]); // Hk
            o.fa_c[3] = static_cast<std::uint32_t>(v->ne[2]);            // T
            o.fa_c[4] = static_cast<std::uint32_t>(v->ne[3]);            // B
            o.fa_c[5] = static_cast<std::uint32_t>(state->nb[3] / sizeof(float));
            o.fa_c[6] = g.gdn_phase_mask; // ksnap: phase mask (1 = normal)
            o.fa_c[7] = static_cast<std::uint32_t>(node->src[0]->nb[1] / sizeof(float));
            o.fa_c[8] = static_cast<std::uint32_t>(node->src[0]->nb[2] / sizeof(float));
            o.fa_c[9] = static_cast<std::uint32_t>(node->src[0]->nb[3] / sizeof(float));
            o.fa_c[10] = static_cast<std::uint32_t>(node->src[1]->nb[1] / sizeof(float));
            o.fa_c[11] = static_cast<std::uint32_t>(node->src[1]->nb[2] / sizeof(float));
            o.fa_c[12] = static_cast<std::uint32_t>(node->src[1]->nb[3] / sizeof(float));
            o.fa_c[13] = static_cast<std::uint32_t>(v->nb[1] / sizeof(float));
            o.fa_c[14] = static_cast<std::uint32_t>(v->nb[2] / sizeof(float));
            o.fa_c[15] = static_cast<std::uint32_t>(v->nb[3] / sizeof(float));
            const std::uint32_t gdn_hv = static_cast<std::uint32_t>(v->ne[1]);
            const std::uint32_t gdn_ns = static_cast<std::uint32_t>(v->ne[3]);
            const int gdn_mode =
                g.gdn_v4_mode(gdn_hv, gdn_ns, static_cast<std::uint32_t>(v->ne[2]));
            const bool gdn_t1 = g.gdn_decode_t1 && g.gdn_decode_t1_ready && g.pso_gdn_decode_t1 &&
                                v->ne[2] == 1;
            const bool gdn_v3 = !gdn_t1 && gdn_mode == 0 && g.gdn_split &&
                                g.gdn_prefill_v3_ready && g.pso_gdn_prefill_v3 &&
                                2ull * gdn_hv * gdn_ns <= 64ull;
            // Decode T==1 uses two row-split groups per head (see the shader).
            o.sc_d = gdn_t1 ? gdn_hv * 2u
                            : gdn_hv * ((gdn_mode == 2 || gdn_v3) ? 2u : 1u); // Hv x split
            o.sc_s = static_cast<std::uint32_t>(v->ne[3]);           // B: dispatch y
            o.total = static_cast<std::uint32_t>(ggml_nelements(node));
            const auto gsf = gdn_fuse.find(node);
            if (gsf != gdn_fuse.end()) {
                // State is the persistent cache row: update in place and drop
                // the snapshot write (ksnap bit3), matching the skipped CPY.
                o.fused_state_va = tensor_va(gsf->second.row);
                o.fa_c[6] |= 8u;
                o.hazard_read0 = gsf->second.row;
                o.hazard_write = gsf->second.row;
                if (g.gdn_state16 && g.gdn_decode_f16state_ready &&
                    g.gdn_decode_f16seed_ready) {
                    std::uint32_t se = 0;
                    const D3D12_GPU_VIRTUAL_ADDRESS sva = gdn_state16_for(gsf->second.row, &se);
                    if (sva)
                        o.gdn_state16_va = sva;
                }
            }
            done.clear(); // the GDN writes state/dst; drop cached q8 aliases
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        if (node->op == GGML_OP_GLU) {
            const ggml_tensor* a = node->src[0];
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            if (ggml_nelements(node) == 0)
                continue;
            // No produced flush: the next dispatch's UAV barrier orders this.
            const std::size_t bytes = static_cast<std::size_t>(ggml_nbytes(a));
            Op o{node, 0, 0, true};
            o.elem = 7;
            o.sc_d = static_cast<std::uint32_t>(node->ne[0]); // nc
            o.sc_e = static_cast<std::uint32_t>(node->ne[1]); // rows
            o.sc_t = node->op_params[1] != 0 ? 1u : 0u;       // swapped
            o.sc_s = node->src[1] != nullptr ? 1u : 0u;       // has_src1
            o.total = static_cast<std::uint32_t>(ggml_nelements(node));
            o.rows = static_cast<std::uint32_t>(node->ne[1]);
            if (g.gelu_vec4 && g.elementwise && g.swiglu_vec4_ready) {
                const auto aligned16 = [](const ggml_tensor* t) {
                    return !t || !t->data ||
                           (reinterpret_cast<std::uintptr_t>(t->data) & 15u) == 0u;
                };
                if (aligned16(node) && aligned16(a) && aligned16(node->src[1]))
                    o.vec4 = true;
            }
            if (a->buffer->buft == &kHostBuft) {
                o.staged = false;
            } else {
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                    return fail();
                if (!ensure_xq_slot(g, cur_slot, used + bytes))
                    return fail();
                if (!hazard_guard(a))
                    return fail();
                std::memcpy(g.xq_ptr + used, a->data, bytes);
                o.xq_off = used;
                used += (bytes + 255) & ~std::size_t(255);
            }
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_NORM || node->op == GGML_OP_UNARY ||
            is_elem_add(node) || is_bcast_bin(node) || is_bcast_tok(node) ||
            node->op == GGML_OP_MUL || node->op == GGML_OP_SSM_CONV ||
            node->op == GGML_OP_SOFT_MAX || node->op == GGML_OP_GLU || node->op == GGML_OP_SCALE ||
            node->op == GGML_OP_FILL) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = (is_elem_add(node) || is_bcast_bin(node) || is_bcast_tok(node) ||
                                    node->op == GGML_OP_MUL || node->op == GGML_OP_SSM_CONV ||
                                    node->op == GGML_OP_SOFT_MAX)
                                       ? node->src[1]
                                       : nullptr;
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
            // SSM_CONV's K may live in D3D12_Weights: bind it as an SRV, no staging.
            if (b)
                GGML_ASSERT(b->buffer && (ggml_backend_buffer_is_host(b->buffer) ||
                                          b->buffer->buft == &kWeightsBuft));
            if (ggml_nelements(node) == 0)
                continue;
            const bool is_bcast = is_bcast_bin(node) || is_bcast_tok(node);
            const bool b_from_gpu =
                b && std::find(produced.begin(), produced.end(), base_of(b)) != produced.end();
            // A CPU copy of a GPU-produced broadcast operand would be stale
            // until its submission completes. When the output cannot overlap b,
            // read b in place instead: the UAV barrier before this dispatch
            // orders the producing write, and no CPU snapshot is taken.
            bool b_in_place = false;
            if (is_bcast && b_from_gpu && b->buffer && b->buffer->buft == &kHostBuft && b->data &&
                node->data) {
                const auto* b0 = static_cast<const std::uint8_t*>(b->data);
                const auto* b1 = b0 + ggml_nbytes(b);
                const auto* y0 = static_cast<const std::uint8_t*>(node->data);
                const auto* y1 = y0 + ggml_nbytes(node);
                // Disjoint reads-before-write; an exact same-shape alias is
                // also safe because every thread reads its own b element
                // before overwriting it (decode T == 1 makes the broadcast
                // operand the same shape as the output).
                const bool b_exact =
                    b0 == y0 && b1 == y1 && ggml_are_same_shape(b, node);
                b_in_place = y1 <= b0 || b1 <= y0 || b_exact;
            }
            if (is_bcast && b_from_gpu && !b_in_place && !flush_r("bcast-b-gpu"))
                return fail();
            // D3D12_Host inputs are read in place (t0 = tensor_va(a)): a
            // producer in this batch, a finished earlier submission, and a
            // CPU segment all leave coherent data in the mapped buffer
            // (run_now fences every submission). Stage only when the output
            // overlaps `a` without being its exact alias. gallocr either
            // keeps dst disjoint from a live src or reuses its exact address
            // (inplace-capable ops, same layout), so partial/shifted overlap
            // is the unsafe remainder; SSM_CONV falls in it too (dst is
            // shorter than `a` and re-reads a sliding window, so it never
            // passes `exact`). Exact alias is safe because every elem shader
            // reads before writing (per-element owner, or row staged in LDS).
            // A broadcast operand written by another backend is staged below
            // instead: its buffer may alias the output and no barrier orders
            // it. The fused RMS_NORM (elem == 1, norm_w) is unaffected,
            // because it is only emitted when the RMS_NORM itself runs here.
            const bool a_host = a->buffer->buft == &kHostBuft;
            bool a_overlap_bad = false;
            if (a_host && a->buffer == node->buffer && a->data && node->data) {
                const auto* a0 = static_cast<const std::uint8_t*>(a->data);
                const auto* a1 = a0 + ggml_nbytes(a);
                const auto* y0 = static_cast<const std::uint8_t*>(node->data);
                const auto* y1 = y0 + ggml_nbytes(node);
                const bool overlap = a0 < y1 && y0 < a1;
                const bool exact =
                    a0 == y0 && ggml_nbytes(a) == ggml_nbytes(node) && ggml_are_same_shape(a, node);
                a_overlap_bad = overlap && !exact;
            }
            // RMS_NORM over strided rows (design A): bind by VA with row
            // strides when the rows are readable in place; otherwise gather
            // dense by rows (never a raw span copy). Rows the shader cannot
            // read in place are forced to the gather. The exact-alias test
            // above already fails for a strided src (span != dst bytes), so
            // a dst inside the src span stages instead of corrupting unread
            // rows.
            const bool is_rms = node->op == GGML_OP_RMS_NORM;
            const bool rms_strided_src = is_rms && !ggml_is_contiguous(a) && rms_rows_readable(a);
            if (is_rms && !ggml_is_contiguous(a) && !rms_rows_readable(a))
                a_overlap_bad = true;
            // FILL never reads src[0] (shape template only), so it stages
            // nothing: abytes stays 0 and the P1 staging guards above do not
            // apply to a tensor the kernel does not consume.
            const std::size_t abytes =
                node->op == GGML_OP_FILL
                    ? 0
                    : ((a_host && !a_overlap_bad)
                           ? 0
                           : (is_rms && !ggml_is_contiguous(a)
                                  ? static_cast<std::size_t>(ggml_nelements(a)) * sizeof(float)
                                  : ggml_nbytes(a)));
            if (is_rms && !ggml_is_contiguous(a) && abytes > 0 &&
                std::find(produced.begin(), produced.end(), base_of(a)) != produced.end() &&
                !flush_r("rms-gather"))
                return fail();
            // A CPU-written broadcast input can share gallocr storage with the
            // output. Preserve b before dispatch so the output UAV cannot
            // overwrite the values that the shader is still reading. A b that
            // this submission produced is read in place when disjoint.
            const bool stage_b = !b_in_place && b && b->buffer &&
                                 ggml_backend_buffer_is_host(b->buffer) &&
                                 (is_bcast || b->buffer->buft != &kHostBuft);
            const std::size_t bbytes = stage_b ? ggml_nbytes(b) : 0;
            const std::size_t need = ((abytes + 255) & ~std::size_t(255)) +
                                     ((bbytes + 255) & ~std::size_t(255)) + (is_bcast ? 256 : 0);
            if (need && used + need > g.xq_bytes && !flush_r("xq-full-need"))
                return fail();
            if (need && !ensure_xq_slot(g, cur_slot, used + need))
                return fail();
            const auto ns_it = norm_scale.find(node);
            const ggml_tensor* out_node = ns_it != norm_scale.end() ? ns_it->second : node;
            Op o{node, 0, 0, true};
            if (ns_it != norm_scale.end())
                o.elem_out = out_node;
            if (abytes && !hazard_guard(a))
                return fail();
            if (bbytes && !hazard_guard(b))
                return fail();
            if (abytes) {
                if (is_rms && !ggml_is_contiguous(a)) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(a->ne[0]) * sizeof(float);
                    float* dstp = reinterpret_cast<float*>(g.xq_ptr + used);
                    for (std::int64_t s = 0; s < a->ne[3]; ++s)
                        for (std::int64_t t = 0; t < a->ne[2]; ++t)
                            for (std::int64_t h = 0; h < a->ne[1]; ++h)
                                std::memcpy(dstp + ((static_cast<std::size_t>(s * a->ne[2] + t) *
                                                         static_cast<std::size_t>(a->ne[1]) +
                                                     static_cast<std::size_t>(h)) *
                                                    static_cast<std::size_t>(a->ne[0])),
                                            static_cast<const std::uint8_t*>(a->data) +
                                                s * a->nb[3] + t * a->nb[2] + h * a->nb[1],
                                            row_bytes);
                    restage_ok = false;
                } else {
                    std::memcpy(g.xq_ptr + used, a->data, abytes);
                    restage_memcpy(used, a, abytes);
                }
                g.phase.staged_bytes += abytes;
                o.xq_off = used;
                used += (abytes + 255) & ~std::size_t(255);
            } else {
                o.staged = false;
            }
            if (bbytes) {
                std::memcpy(g.xq_ptr + used, b->data, bbytes);
                restage_memcpy(used, b, bbytes);
                g.phase.staged_bytes += bbytes;
                o.b_off = used;
                o.bcast_b_staged = stage_b;
                used += (bbytes + 255) & ~std::size_t(255);
            }
            o.elem = node->op == GGML_OP_RMS_NORM ? 1
                     : node->op == GGML_OP_UNARY
                         ? (ggml_get_unary_op(node) == GGML_UNARY_OP_GELU       ? 15
                            : ggml_get_unary_op(node) == GGML_UNARY_OP_SOFTPLUS ? 22
                            : ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID  ? 23
                                                                                : 2)
                     : is_elem_add(node)                                                     ? 3
                     : node->op == GGML_OP_MUL && !is_bcast_bin(node) && !is_bcast_tok(node) ? 4
                     : node->op == GGML_OP_SSM_CONV                                          ? 5
                     : node->op == GGML_OP_NORM                                              ? 14
                     : (is_bcast_bin(node) || is_bcast_tok(node))                            ? 16
                     : node->op == GGML_OP_SCALE                                             ? 25
                     : node->op == GGML_OP_FILL                                              ? 27
                     : node->op == GGML_OP_GLU ? 7
                                               : 6; // SOFT_MAX
            o.bcast_tok = is_bcast_tok(node);
            o.total = static_cast<std::uint32_t>(ggml_nelements(node));
            o.rows = static_cast<std::uint32_t>((o.elem == 1 || o.elem == 6) ? ggml_nrows(node)
                                                                             : node->ne[1]);
            if (g.gelu_vec4 && g.elementwise) {
                const auto aligned16 = [](const ggml_tensor* t) {
                    return !t || !t->data ||
                           (reinterpret_cast<std::uintptr_t>(t->data) & 15u) == 0u;
                };
                const ggml_tensor* va = node->src[0];
                const ggml_tensor* vb = node->src[1];
                if (aligned16(node) && aligned16(va) && aligned16(vb)) {
                    if (o.elem == 1 && g.rmsnorm_vec4_ready && ns_it == norm_scale.end())
                        o.vec4 = true;
                    else if (o.elem == 2 && g.silu_vec4_ready)
                        o.vec4 = true;
                    else if (o.elem == 3 && g.add_vec4_ready)
                        o.vec4 = true;
                    else if (o.elem == 4 && g.mul_vec4_ready)
                        o.vec4 = true;
                    else if (o.elem == 7 && g.swiglu_vec4_ready)
                        o.vec4 = true;
                    else if (o.elem == 25 && g.scale_vec4_ready)
                        o.vec4 = true;
                }
            }
            if (o.elem == 5) {
                // dst is [d_inner, n_tokens, n_seqs]; K is [d_conv, d_inner].
                o.sc_d = static_cast<std::uint32_t>(b->ne[0]);
                o.sc_e = static_cast<std::uint32_t>(node->ne[0]);
                o.sc_t = static_cast<std::uint32_t>(node->ne[1]);
                o.sc_s = static_cast<std::uint32_t>(node->ne[2]);
            }
            if (o.elem == 1 || o.elem == 6 || o.elem == 14) {
                float eps = 0.0f;
                std::memcpy(&eps, node->op_params, sizeof(eps));
                std::memcpy(&o.eps_bits, &eps, sizeof(eps));
            }
            if (o.elem == 1 && ns_it != norm_scale.end()) {
                float s = 0.0f;
                std::memcpy(&s, ns_it->second->op_params, sizeof(s));
                std::memcpy(&o.scale_bits, &s, sizeof(s));
                o.norm_scale = true;
            }
            if (o.elem == 25) { // SCALE: op_params are the floats {s, b}
                float s = 0.0f, b = 0.0f;
                std::memcpy(&s, node->op_params, sizeof(s));
                std::memcpy(&b, node->op_params + 1, sizeof(b));
                std::memcpy(&o.scale_bits, &s, sizeof(s));
                std::memcpy(&o.bias_bits, &b, sizeof(b));
            }
            if (o.elem == 27) { // FILL: op_params[0] is the float value c
                float v = 0.0f;
                std::memcpy(&v, node->op_params, sizeof(v));
                std::memcpy(&o.fill_bits, &v, sizeof(v));
            }
            if (o.elem == 1 && rms_strided_src && !o.staged) {
                o.rms_strided = true;
                o.rms_s1 = static_cast<std::uint32_t>(a->nb[1] / 4);
                o.rms_s2 = static_cast<std::uint32_t>(a->ne[2] > 1 ? a->nb[2] / 4 : 0);
                o.rms_ne1 = static_cast<std::uint32_t>(a->ne[1]);
            }
            if (o.elem == 14) {
                o.total = static_cast<std::uint32_t>(node->ne[0]);
                o.rows = static_cast<std::uint32_t>(ggml_nrows(node));
            }
            if (o.elem == 16) {
                if (o.bcast_tok) {
                    o.sc_d = static_cast<std::uint32_t>(a->ne[0] * a->ne[1]); // C0*C1
                    o.sc_e = static_cast<std::uint32_t>(a->ne[2]);            // tokens
                } else {
                    o.sc_d = static_cast<std::uint32_t>(node->ne[0]); // C
                    o.sc_e = static_cast<std::uint32_t>(ggml_nrows(node));
                }
                o.eps_bits = node->op == GGML_OP_ADD ? 1u : 0u;
                const std::uint32_t packed = (o.sc_d & 0xffffu) | ((o.sc_e & 0xffffu) << 16);
                if (used + sizeof(packed) > g.xq_bytes && !flush_r("xq-full-params"))
                    return fail();
                if (!ensure_xq_slot(g, cur_slot, used + sizeof(packed)))
                    return fail();
                std::memcpy(g.xq_ptr + used, &packed, sizeof(packed));
                o.params_off = used;
                used += 256;
            }
            if (o.elem == 6) {
                o.sc_d = static_cast<std::uint32_t>(node->ne[0]); // n_kv
                o.sc_e = static_cast<std::uint32_t>(node->ne[1]); // n_head
                o.sc_t = static_cast<std::uint32_t>(node->ne[2]); // n_tokens
                o.sc_s = b ? static_cast<std::uint32_t>(b->nb[1] / sizeof(float)) : 0;
                o.has_mask = b != nullptr;
            }
            if (o.elem == 7) {
                o.sc_d = static_cast<std::uint32_t>(node->src[0]->ne[0] / 2); // nc
                o.sc_e = static_cast<std::uint32_t>(ggml_nrows(node));        // rows
                o.sc_t = static_cast<std::uint32_t>(node->op_params[1]);      // swapped
            }
            if (std::strcmp(node->name, "bcast_test") == 0) {
                char msg[192];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12be: bcast op=%s elem=%d eps=%u sc_d=%u sc_e=%u "
                              "total=%u\n",
                              ggml_op_name(node->op), o.elem, o.eps_bits, o.sc_d, o.sc_e, o.total);
                log_output(msg);
            }
            if (g.vision_oplog && o.elem == 16 && g.bcast_seen.size() < 16) {
                const auto buft_name = [](const ggml_tensor* t) -> const char* {
                    if (!t || !t->buffer)
                        return "none";
                    if (t->buffer->buft == &kHostBuft)
                        return "host";
                    if (t->buffer->buft == &kWeightsBuft)
                        return "weights";
                    if (ggml_backend_buffer_is_host(t->buffer))
                        return "cpu";
                    return "device";
                };
                const ggml_tensor* ba = node->src[0];
                const ggml_tensor* bb = node->src[1];
                char sig[256];
                std::snprintf(sig, sizeof(sig),
                              "op=%s a=%s b=%s a=[%lld,%lld] b=[%lld,%lld] total=%u"
                              " staged=%d b_staged=%d xq_off=%zu b_off=%zu params_off=%zu"
                              " y=%p a=%p b=%p",
                              ggml_op_name(node->op), buft_name(ba), buft_name(bb),
                              static_cast<long long>(ba ? ba->ne[0] : -1),
                              static_cast<long long>(ba ? ba->ne[1] : -1),
                              static_cast<long long>(bb ? bb->ne[0] : -1),
                              static_cast<long long>(bb ? bb->ne[1] : -1), o.total,
                              o.staged ? 1 : 0, o.bcast_b_staged ? 1 : 0, o.xq_off, o.b_off,
                              o.params_off, node->data, ba ? ba->data : nullptr,
                              bb ? bb->data : nullptr);
                if (std::find(g.bcast_seen.begin(), g.bcast_seen.end(), sig) ==
                    g.bcast_seen.end()) {
                    g.bcast_seen.emplace_back(sig);
                    log_output(std::string("[xllama] d3d12be: bcast ") + sig + "\n");
                }
            }
            ops.push_back(o);
            produced.push_back(base_of(out_node));
            continue;
        }
        if (node->op == GGML_OP_ROPE) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* pos = node->src[1];
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            GGML_ASSERT(pos->buffer && ggml_backend_buffer_is_host(pos->buffer));
            if (ggml_nelements(node) == 0)
                continue;
            const std::int32_t* op_params = node->op_params;
            D3d12RopeParams rp;
            rp.n_dims = op_params[1];
            rp.n_ctx_orig = op_params[4];
            std::memcpy(&rp.freq_base, op_params + 5, sizeof(float));
            std::memcpy(&rp.freq_scale, op_params + 6, sizeof(float));
            std::memcpy(&rp.ext_factor, op_params + 7, sizeof(float));
            std::memcpy(&rp.attn_factor, op_params + 8, sizeof(float));
            std::memcpy(&rp.beta_fast, op_params + 9, sizeof(float));
            std::memcpy(&rp.beta_slow, op_params + 10, sizeof(float));
            const std::int64_t nt = node->ne[2];
            const bool vision = op_params[2] == kD3d12RopeModeVision;
            const bool mrope =
                op_params[2] == kD3d12RopeModeMrope || op_params[2] == kD3d12RopeModeImrope;
            // VISION/MROPE/IMROPE compute pow/cos/sin in the kernel from the
            // positions (staged into g.xq below, in the u2 slot the table
            // would use); NORMAL/NEOX stage a CPU cos/sin table instead.
            const bool staged_pos = vision || mrope;
            const std::size_t pos_bytes = static_cast<std::size_t>(ggml_nbytes(pos));
            const std::size_t tab_bytes =
                staged_pos ? pos_bytes : static_cast<std::size_t>(nt) * rp.n_dims * sizeof(float);
            const bool direct = a->buffer->buft == &kHostBuft;
            std::size_t xbytes = 0;
            if (!direct) {
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                xbytes = static_cast<std::size_t>(ggml_nbytes(a));
            }
            // Same positions and rope parameters share one table (q and k of a
            // layer) within this graph evaluation; the next layer's starts anew.
            const auto find_table = [&]() -> const RopeTable* {
                for (const RopeTable& t : tables)
                    if (t.pos == pos->data && t.n == nt && t.p.n_dims == rp.n_dims &&
                        t.p.n_ctx_orig == rp.n_ctx_orig && t.p.freq_base == rp.freq_base &&
                        t.p.freq_scale == rp.freq_scale && t.p.ext_factor == rp.ext_factor &&
                        t.p.attn_factor == rp.attn_factor && t.p.beta_fast == rp.beta_fast &&
                        t.p.beta_slow == rp.beta_slow)
                        return &t;
                return nullptr;
            };
            const auto need_bytes = [&](bool has_table) {
                return ((xbytes + 255) & ~std::size_t(255)) +
                       (has_table ? 0 : ((tab_bytes + 255) & ~std::size_t(255)));
            };
            const RopeTable* tab = staged_pos ? nullptr : find_table();
            if (used + need_bytes(tab != nullptr) > g.xq_bytes) {
                if (!flush_r("rope-table"))
                    return fail();
                tab = nullptr; // flush() dropped the staged tables
            }
            Op o{node, 0, 0, true};
            o.n_dims = rp.n_dims;
            o.mode = op_params[2];
            if (!ensure_xq_slot(g, cur_slot, used + need_bytes(tab != nullptr)))
                return fail();
            if (!direct && staged_pos) {
                if (!hazard_guard(a))
                    return fail();
                // Strided source (the tower's / LM's Q/K views): gather rows into the
                // dense [ne0, rows, tokens] layout the shader strides describe.
                const std::size_t row_bytes = static_cast<std::size_t>(a->ne[0]) * sizeof(float);
                float* dstp = reinterpret_cast<float*>(g.xq_ptr + used);
                for (std::int64_t t = 0; t < a->ne[2]; ++t)
                    for (std::int64_t r = 0; r < a->ne[1]; ++r)
                        std::memcpy(dstp + (t * a->ne[1] + r) * a->ne[0],
                                    static_cast<const std::uint8_t*>(a->data) + t * a->nb[2] +
                                        r * a->nb[1],
                                    row_bytes);
                restage_ok = false;
                o.xq_off = used;
                used += (xbytes + 255) & ~std::size_t(255);
            } else if (!direct) {
                if (!hazard_guard(a))
                    return fail();
                // Another host buffer: a dense copy (contiguous, so one memcpy).
                std::memcpy(g.xq_ptr + used, a->data, xbytes);
                restage_memcpy(used, a, xbytes);
                o.xq_off = used;
                used += (xbytes + 255) & ~std::size_t(255);
            } else {
                o.staged = false;
            }
            if (!hazard_guard(pos))
                return fail();
            if (!staged_pos && !tab) {
                const auto* ids = static_cast<const std::int32_t*>(pos->data);
                auto* t = reinterpret_cast<float*>(g.xq_ptr + used);
                for (std::int64_t i = 0; i < nt; ++i)
                    d3d12_rope_cache(rp, ids[i], t + i * rp.n_dims);
                tables.push_back({pos->data, nt, rp, used});
                tab = &tables.back();
                {
                    const std::uint8_t* base = g.xq_ptr;
                    const std::size_t toff = used;
                    const ggml_tensor* pt = pos;
                    const D3d12RopeParams prp = rp;
                    const std::int64_t pnt = nt;
                    restage.push_back([base, toff, pt, prp, pnt]() {
                        const auto* ids = static_cast<const std::int32_t*>(pt->data);
                        auto* t = reinterpret_cast<float*>(const_cast<std::uint8_t*>(base) + toff);
                        for (std::int64_t i = 0; i < pnt; ++i)
                            d3d12_rope_cache(prp, ids[i], t + i * prp.n_dims);
                    });
                }
                used += (tab_bytes + 255) & ~std::size_t(255);
            }
            if (staged_pos) {
                std::memcpy(g.xq_ptr + used, pos->data, pos_bytes);
                restage_memcpy(used, pos, pos_bytes);
                o.tab_off = used; // u2 for the vision/mrope kernel: staged positions
                used += (pos_bytes + 255) & ~std::size_t(255);
            } else {
                o.tab_off = tab->off;
            }
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        if (node->op == GGML_OP_ADD) {
            const ggml_tensor* a = node->src[0];
            const ggml_tensor* b = node->src[1];
            // The clip puts its biases in the default host buffer; the vision
            // shader reads them through the same root SRV as D3D12_Weights.
            GGML_ASSERT(b->buffer && (b->buffer->buft == &kWeightsBuft ||
                                      (g.vision && b->buffer->buft == &kHostBuft)));
            GGML_ASSERT(a->buffer && node->buffer && is_ours(node->buffer->buft));
            if (ggml_nelements(node) == 0)
                continue;
            if (is_ours(a->buffer->buft)) { // D3D12_Host: the GPU reads it in place
                ops.push_back({node, 0, 0, false});
            } else {
                // Another host buffer: stage a dense copy. Not produced by this
                // batch (its outputs are all ours), so it is already computed.
                GGML_ASSERT(ggml_backend_buffer_is_host(a->buffer));
                const std::size_t row = static_cast<std::size_t>(a->ne[0]) * sizeof(float);
                const std::size_t bytes = row * static_cast<std::size_t>(a->ne[1]);
                if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                    return fail();
                if (!ensure_xq_slot(g, cur_slot, used + bytes))
                    return fail();
                if (!hazard_guard(a))
                    return fail();
                for (std::int64_t c = 0; c < a->ne[1]; ++c)
                    std::memcpy(g.xq_ptr + used + c * row,
                                static_cast<const std::uint8_t*>(a->data) + c * a->nb[1], row);
                restage_ok = false;
                ops.push_back({node, used, 0, true});
                used += (bytes + 255) & ~std::size_t(255);
            }
            produced.push_back(base_of(node));
            continue;
        }
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        // Attention-shaped F32 nodes are assigned here by supports_op before
        // allocation. Refuse them before the buffer asserts if a compute-time
        // operand is not one of the GPU-visible buffers: the quantized path
        // aborts on F32.
        if (node->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_F32 && attn_f32_shape_ok(node) &&
            !attn_f32_available(g, node)) {
            log_output("[xllama] d3d12: F32 attention refused at compute time\n");
            return fail();
        }
        if (node->op == GGML_OP_MUL_MAT && f32x_swapped_available(g, node)) {
            // conv_2d order: w (src[0]) is the F32 activation, x (src[1]) the
            // F16 kernel. Stage the activation exactly like the normal F32X
            // path stages src[1]; the kernel is bound as the root SRV (t0).
            GGML_ASSERT(x->buffer &&
                        (x->buffer->buft == &kWeightsBuft || x->buffer->buft == &kHostBuft));
            GGML_ASSERT(w->buffer && ggml_backend_buffer_is_host(w->buffer));
            GGML_ASSERT(node->buffer && is_ours(node->buffer->buft));
            if (ggml_nelements(node) == 0)
                continue;
            Op o{node, 0, 0, true};
            o.f32x = true;
            o.swap_f32x = true;
            o.xq_row = static_cast<std::uint32_t>(w->nb[1]); // activation row, bytes
            const std::size_t bytes = static_cast<std::size_t>(ggml_nbytes(w));
            if (w->buffer->buft == &kHostBuft) {
                o.staged = false; // bind tensor_va(w) directly as u1
            } else {
                if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                    return fail();
                if (!ensure_xq_slot(g, cur_slot, used + bytes))
                    return fail();
                if (!hazard_guard(w))
                    return fail();
                std::memcpy(g.xq_ptr + used, w->data, bytes);
                restage_memcpy(used, w, bytes);
                o.xq_off = used;
                used += (bytes + 255) & ~std::size_t(255);
            }
            ops.push_back(o);
            produced.push_back(base_of(node));
            continue;
        }
        // mmproj tensors live in the default host buffer (see the Q8_0/F16
        // vision gate); the F32X kernels bind them as a root SRV.
        const bool host_f32_get_rows = node->op == GGML_OP_GET_ROWS && w->type == GGML_TYPE_F32 &&
                                       w->buffer && w->buffer->buft == &kHostBuft;
        const bool placement_ok =
            w->buffer &&
            (w->buffer->buft == &kWeightsBuft || (g.vision && w->buffer->buft == &kHostBuft) ||
             host_f32_get_rows ||
             (node->op == GGML_OP_GET_ROWS && g.get_rows_kv && w->buffer->buft == &kKvBuft));
        if (node->op == GGML_OP_GET_ROWS) {
            if (!placement_ok || !x->buffer || !ggml_backend_buffer_is_host(x->buffer) ||
                !node->buffer || !is_ours(node->buffer->buft)) {
                log_output("[xllama] d3d12: GET_ROWS placement refused at compute time; graph "
                           "failed\n");
                return fail();
            }
        } else {
            GGML_ASSERT(placement_ok);
            GGML_ASSERT(x->buffer && ggml_backend_buffer_is_host(x->buffer));
            GGML_ASSERT(node->buffer && is_ours(node->buffer->buft));
        }
        if (ggml_nelements(node) == 0)
            continue; // a ubatch without output rows: nothing to compute
        if (node->op == GGML_OP_GET_ROWS) {
            // Row ids are CPU-staged below. Order any producer before the
            // staging memcpy and the id validation, just as for SET_ROWS.
            if (std::find(produced.begin(), produced.end(), base_of(x)) != produced.end()) {
                if (!flush_r("getrows-dep"))
                    return fail();
            }
            if (!hazard_guard(x))
                return fail();
            if (!ggml_is_contiguous(x) || x->nb[0] != sizeof(std::int32_t)) {
                log_output("[xllama] d3d12: GET_ROWS ids are not contiguous at compute time; graph "
                           "failed\n");
                return fail();
            }
            // Row ids are tiny: stage them next to the quantized activations.
            const std::size_t bytes = static_cast<std::size_t>(x->ne[0]) * sizeof(std::int32_t);
            if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                return fail();
            if (!ensure_xq_slot(g, cur_slot, used + bytes))
                return fail();
            if (!hazard_guard(x))
                return fail();
            std::memcpy(g.xq_ptr + used, x->data, bytes);
            restage_memcpy(used, x, bytes);
            // The kernel does not bound-check rows; ggml-cpu asserts the same.
            const auto* ids = reinterpret_cast<const std::int32_t*>(g.xq_ptr + used);
            for (std::int64_t i = 0; i < x->ne[0]; ++i)
                GGML_ASSERT(ids[i] >= 0 && ids[i] < w->ne[1]);
            Op o{node, used, 0, true};
            o.uav_before =
                std::find(produced.begin(), produced.end(), base_of(w)) != produced.end();
            ops.push_back(o);
            produced.push_back(base_of(node));
            used += (bytes + 255) & ~std::size_t(255);
            continue;
        }
        if (attn_f32_available(g, node)) {
            // One attention GEMM per submission: the 64x64 tile and the
            // 48 MiB kq keep it close to the fence deadline. NL-02 can keep
            // it inside the batch; submit_ops fences it on both sides.
            if (!g.attn_noflush && !flush_r("attn-fence"))
                return fail();
            Op o{node, 0, 0, true};
            o.attn_f32 = true;
            o.af_k = static_cast<std::uint32_t>(w->ne[0]);
            o.af_n = static_cast<std::uint32_t>(w->ne[1]);
            o.af_m = static_cast<std::uint32_t>(x->ne[1]);
            o.af_h = static_cast<std::uint32_t>(w->ne[2]);
            o.af_w1 = static_cast<std::uint32_t>(w->nb[1]);
            o.af_w2 = static_cast<std::uint32_t>(w->nb[2]);
            o.af_x1 = static_cast<std::uint32_t>(x->nb[1]);
            o.af_x2 = static_cast<std::uint32_t>(x->nb[2]);
            ops.push_back(o);
            produced.push_back(base_of(node));
            if (!g.attn_noflush && !flush_r("attn-fence"))
                return fail();
            continue;
        }
        if (f32x_available(g, node)) {
            // Raw F32 activations: no q8 copy, no dependency flush. A UAV
            // barrier before the next dispatch orders this matmul when needed.
            Op o{node, 0, 0, true};
            o.f32x = true;
            o.xq_row = static_cast<std::uint32_t>(x->nb[1]); // bytes
            const std::size_t bytes = static_cast<std::size_t>(ggml_nbytes(x));
            if (x->buffer->buft == &kHostBuft) {
                o.staged = false; // bind tensor_va(x) directly
            } else {
                if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                    return fail();
                if (!ensure_xq_slot(g, cur_slot, used + bytes))
                    return fail();
                if (!hazard_guard(x))
                    return fail();
                std::memcpy(g.xq_ptr + used, x->data, bytes);
                restage_memcpy(used, x, bytes);
                o.xq_off = used;
                used += (bytes + 255) & ~std::size_t(255);
            }
            if (g.vision_oplog && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F16)) {
                const bool gemm = f32x_gemm(g, node);
                char sig[512];
                std::snprintf(sig, sizeof(sig),
                              "[xllama] d3d12 mm %s %s K=%lld N=%lld ncols=%lld %s t=%d "
                              "x=%s staged=%d nb1=%lld w_nb1=%lld",
                              ggml_type_name(w->type), node->name, static_cast<long long>(w->ne[0]),
                              static_cast<long long>(w->ne[1]), static_cast<long long>(node->ne[1]),
                              gemm ? "gemm" : "mmv", d3d12_mm_threads(w->ne[0]),
                              x->buffer->buft == &kHostBuft ? "host" : "own", o.staged ? 1 : 0,
                              static_cast<long long>(x->nb[1]), static_cast<long long>(w->nb[1]));
                if (std::find(g.vision_mm_seen.begin(), g.vision_mm_seen.end(), sig) ==
                    g.vision_mm_seen.end()) {
                    g.vision_mm_seen.emplace_back(sig);
                    log_output(std::string(sig) + "\n");
                }
            }
            const auto epi = gemm_epi.find(node);
            if (epi != gemm_epi.end()) {
                o.epi_out = epi->second.out;
                o.epi_flags = epi->second.flags;
                if (epi->second.bias)
                    o.epi_bias_va = tensor_va(epi->second.bias);
                if (epi->second.resid)
                    o.epi_resid_va = tensor_va(epi->second.resid);
                o.hazard_read0 = epi->second.bias;
                o.hazard_read1 = epi->second.resid;
                o.hazard_write = epi->second.out;
            }
            ops.push_back(o);
            produced.push_back(base_of(node));
            if (o.epi_out)
                produced.push_back(base_of(o.epi_out));
            continue;
        }
        const ggml_tensor* xb = base_of(x);
        for (const ggml_tensor* p : produced)
            if (p == xb) {
                if (!flush_r("matmul-dep"))
                    return fail();
                break;
            }
        const ggml_type at = d3d12_activation_type(w->type);
        const int k = static_cast<int>(x->ne[0]);
        const int ncols = static_cast<int>(x->ne[1]);
        const std::uint32_t row = static_cast<std::uint32_t>(ggml_row_size(at, k));
        // Keyed by tensor identity (owner, data, stride, type, row), not address
        // alone. The cache is correct on its own; it does not rely on flush()
        // when a MUL_MAT consumes a tensor in `produced`.
        const D3d12QuantKey qk{xb, x->data, x->nb[1], at, row};
        std::optional<D3d12QuantHit> q = done.find(qk, ncols);
        if (!q) {
            const std::size_t bytes = static_cast<std::size_t>(row) * ncols;
            if (used + bytes > g.xq_bytes && !flush_r("xq-full"))
                return fail();
            if (!ensure_xq_slot(g, cur_slot, used + bytes))
                return fail();
            // The producer may sit in the previous ring batch (matmul-dep
            // flushed it into inflight above, or an earlier flush did): the
            // CPU quantize below must not read it until its fence completes.
            if (!hazard_guard(x))
                return fail();
            const auto tq = std::chrono::steady_clock::now();
            d3d12_quantize_activations(w->type, static_cast<const float*>(x->data),
                                       x->nb[1] / sizeof(float), k, ncols, g.xq_ptr + used);
            g.phase.quant_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq)
                    .count();
            ++g.phase.quant_calls;
            g.phase.quant_columns += static_cast<std::uint64_t>(ncols);
            g.phase.quant_bytes += bytes;
            q = done.insert(qk, used, ncols);
            used += (bytes + 255) & ~std::size_t(255); // root UAV addresses stay aligned
        }
        ops.push_back({node, q->off, q->row, true});
        produced.push_back(base_of(node));
    }
    std::optional<ReplayPlan> pending_plan;
    if (restage_ok && flushes_done == 0 && !g.dispatch_timing && !g.vision_oplog &&
        !g.vision_submit_each && g.vision_max_ops == 0 && g.plan_cache && !ops.empty()) {
        ReplayPlan rp;
        rp.valid = true;
        rp.key = replay_key;
        rp.xq_base = g.xq_ptr;
        rp.xq_bytes = g.xq_bytes;
        rp.ops.assign(ops.begin(), ops.end());
        for (const Op& o : rp.ops) {
            const std::int64_t c = dispatch_columns(o.node);
            if (c > 0)
                rp.cols += static_cast<std::uint64_t>(c);
        }
        rp.restage = restage;
        rp.barriers = compute_barrier_mask(rp.ops);
        for (const ggml_tensor* n : mm) {
            if (n->op != GGML_OP_GATED_DELTA_NET || !n->src[5])
                continue;
            const ggml_tensor* gr = base_of(n->src[5]);
            if (gr->op == GGML_OP_GET_ROWS && gr->src[1] && gr->src[1]->data)
                rp.row_ids.emplace_back(static_cast<const std::int32_t*>(gr->src[1]->data),
                                        *static_cast<const std::int32_t*>(gr->src[1]->data));
        }
        pending_plan = std::move(rp);
    }
    if (!flush_r("end"))
        return fail();
    // Ring drain: wait + harvest every remaining batch in submission order.
    // Only past this point may the CPU read host-visible outputs again.
    if (!drain_inflight())
        return fail();
    if (pending_plan)
        replay_plan = std::move(*pending_plan);
    const double call_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++g.n_calls;
    g.gpu_ms += g.last_gpu_ms;
    g.wall_ms += call_ms;
    ++g.phase.calls;
    g.phase.wall_ms += call_ms;
    return GGML_STATUS_SUCCESS;
}

} // namespace

bool ggml_d3d12_take_stats(D3d12PhaseStats* out) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    const D3d12PhaseStats taken = g.ok ? g.phase : D3d12PhaseStats{};
    if (out)
        *out = taken;
    if (g.profile && taken.calls)
        log_output(format_d3d12_backend_profile(taken));
    g.phase = D3d12PhaseStats{};
    return g.ok;
}

// Per-request tier-S refresh. File reads happen
// before the lock; the pure resolvers map each content to the value to store
// or nullopt (discard). The writes land under g.mu, the same mutex
// graph_compute holds for its whole compute: acquiring it here is the proof
// that no graph is in flight (graph_compute also drains the async ring
// before returning), so flipping async_submit/async_ring, dispatch_timing
// or gpu_argmax between requests cannot tear a graph. No device resource is
// created here: both ring slots, their allocators/command lists and their
// timestamp heaps are built at init unconditionally, the q8 scratch and the
// per-dispatch timestamp heaps grow on demand under g.mu inside the
// collector, and the argmax buffer/PSO are created lazily under g.mu on
// first use. Slot 1 is the one boot-time contingency: if its command list
// failed at init it was never retried, so async stays disabled exactly as
// init left it (the snapshot then reports the backend truth).
bool ggml_d3d12_refresh_knobs_for_request(D3d12RequestKnobs* out) {
    if (out)
        *out = D3d12RequestKnobs{};
    Gpu& g = gpu();
    if (!g.ok)
        return false;

    const std::string c_elem = read_local_text("d3d12-elementwise-mask.txt");
    const std::string c_yarn = read_local_text("d3d12-rope-yarn.txt");
    const std::string c_gqa = read_local_text("d3d12-fa-gqa-vec.txt");
    const std::string c_vnorm = read_local_text("d3d12-vision-norm-cpu.txt");
    const std::string c_vattn = read_local_text("d3d12-vision-attn-cpu.txt");
    const std::string c_vim2col = read_local_text("d3d12-vision-im2col-cpu.txt");
    const std::string c_vgelu = read_local_text("d3d12-vision-gelu-cpu.txt");
    const std::string c_vmax = read_local_text("d3d12-vision-max-ops.txt");
    const std::string c_noflush = read_local_text("d3d12-attn-noflush.txt");
    const std::string c_ftimeout = read_local_text("d3d12-fence-timeout-ms.txt");
    const std::string c_fevent = read_local_text("d3d12-fence-event.txt");
    const std::string c_dtiming = read_local_text("d3d12-dispatch-timing.txt");
    const std::string c_profile = read_local_text("d3d12-backend-profile.txt");
    const std::string c_async = read_local_text("d3d12-async-submit.txt");
    const std::string c_argmax = read_local_text("d3d12-gpu-argmax.txt");
    const std::string c_grkv = read_local_text("d3d12-getrows-kv.txt");

    const auto r_elem = d3d12_refresh_elem_mask(std::string_view(c_elem));
    const auto r_yarn = d3d12_refresh_default_on_flag(std::string_view(c_yarn));
    const auto r_gqa = d3d12_refresh_default_on_flag(std::string_view(c_gqa));
    const auto r_vnorm = d3d12_refresh_opt_in_flag(std::string_view(c_vnorm));
    const auto r_vattn = d3d12_refresh_opt_in_flag(std::string_view(c_vattn));
    const auto r_vim2col = d3d12_refresh_opt_in_flag(std::string_view(c_vim2col));
    const auto r_vgelu = d3d12_refresh_opt_in_flag(std::string_view(c_vgelu));
    const auto r_vmax = d3d12_refresh_vision_max_ops(std::string_view(c_vmax));
    const auto r_noflush = d3d12_refresh_opt_in_flag(std::string_view(c_noflush));
    const auto r_ftimeout = d3d12_refresh_fence_timeout_ms(std::string_view(c_ftimeout));
    const auto r_fevent = d3d12_refresh_opt_in_flag(std::string_view(c_fevent));
    const auto r_dtiming = d3d12_refresh_opt_in_flag(std::string_view(c_dtiming));
    const auto r_profile = d3d12_refresh_opt_in_flag(std::string_view(c_profile));
    const auto r_async = d3d12_refresh_default_on_flag(std::string_view(c_async));
    const auto r_argmax = d3d12_refresh_opt_in_flag(std::string_view(c_argmax));
    const auto r_grkv = d3d12_refresh_default_on_flag(std::string_view(c_grkv));

    std::lock_guard<std::mutex> lock(g.mu);
    ++g.config_gen;
    const auto put = [](const char* file, const auto& resolved, auto& field) {
        if (resolved) {
            field = *resolved;
        } else {
            log_output(std::string("[xllama] knob-refresh: discard ") + file +
                       " (invalid content; keep current)\n");
        }
    };
    put("d3d12-elementwise-mask.txt", r_elem, g.elem_mask);
    put("d3d12-rope-yarn.txt", r_yarn, g.rope_yarn);
    put("d3d12-fa-gqa-vec.txt", r_gqa, g.fa_gqa_vec);
    put("d3d12-vision-norm-cpu.txt", r_vnorm, g.vision_norm_cpu);
    put("d3d12-vision-attn-cpu.txt", r_vattn, g.vision_attn_cpu);
    put("d3d12-vision-im2col-cpu.txt", r_vim2col, g.vision_im2col_cpu);
    put("d3d12-vision-gelu-cpu.txt", r_vgelu, g.vision_gelu_cpu);
    put("d3d12-vision-max-ops.txt", r_vmax, g.vision_max_ops);
    put("d3d12-attn-noflush.txt", r_noflush, g.attn_noflush);
    put("d3d12-fence-timeout-ms.txt", r_ftimeout, g.fence_timeout_ms);
    if (r_fevent) {
        g.fence_spin = !*r_fevent;
    } else {
        log_output("[xllama] knob-refresh: discard d3d12-fence-event.txt (invalid content; keep "
                   "current)\n");
    }
    put("d3d12-dispatch-timing.txt", r_dtiming, g.dispatch_timing);
    put("d3d12-backend-profile.txt", r_profile, g.profile);
    put("d3d12-gpu-argmax.txt", r_argmax, g.gpu_argmax);
    put("d3d12-getrows-kv.txt", r_grkv, g.get_rows_kv);
    // async_submit mirrors the init failure line: a slot 1 without a command
    // list at boot disables async for the process lifetime.
    if (r_async) {
        g.async_submit = *r_async && g.slots[1].cl != nullptr;
    } else {
        log_output("[xllama] knob-refresh: discard d3d12-async-submit.txt (invalid content; keep "
                   "current)\n");
        g.async_submit = g.async_submit && g.slots[1].cl != nullptr;
    }
    const bool slot1_ready = g.slots[1].cl && g.slots[1].ts && g.slots[1].ts_rb;
    g.async_ring =
        d3d12_async_ring_for(g.async_submit, g.vision_oplog, g.vision_submit_each, slot1_ready);

    if (out) {
        out->elem_mask = g.elem_mask;
        out->rope_yarn = g.rope_yarn;
        out->fa_gqa_vec = g.fa_gqa_vec;
        out->vision_norm_cpu = g.vision_norm_cpu;
        out->vision_attn_cpu = g.vision_attn_cpu;
        out->vision_im2col_cpu = g.vision_im2col_cpu;
        out->vision_gelu_cpu = g.vision_gelu_cpu;
        out->vision_max_ops = g.vision_max_ops;
        out->attn_noflush = g.attn_noflush;
        out->fence_timeout_ms = g.fence_timeout_ms;
        out->fence_spin = g.fence_spin;
        out->dispatch_timing = g.dispatch_timing;
        out->backend_profile = g.profile;
        out->async_submit = g.async_submit;
        out->async_ring = g.async_ring;
        out->gpu_argmax = g.gpu_argmax;
        out->get_rows_kv = g.get_rows_kv;
        out->valid = true;
    }
    return true;
}

namespace {

ggml_guid_t backend_guid() {
    static ggml_guid guid = {0x78, 0x6c, 0x6c, 0x61, 0x6d, 0x61, 0x2d, 0x64,
                             0x33, 0x64, 0x31, 0x32, 0x2d, 0x76, 0x30, 0x31};
    return &guid;
}

const ggml_backend_i kBackendIface = {
    /* .get_name            = */ backend_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr, // graph_compute completes before returning
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

// --- Device ---

const char* dev_name(ggml_backend_dev_t) {
    return "D3D12";
}
const char* dev_description(ggml_backend_dev_t) {
    return "xllama D3D12 compute (Q4_0/Q4_K/Q6_K/Q5_K/IQ4_XS/IQ3_XXS matmul, Q6_K get_rows, F32 "
           "bias add and ROPE)";
}
void dev_memory(ggml_backend_dev_t, size_t* free, size_t* total) {
    *free = *total = 0;
    Gpu& g = gpu();
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter3> adapter;
    if (!g.ok || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
        FAILED(factory->EnumAdapterByLuid(g.luid, IID_PPV_ARGS(&adapter))))
        return;
    DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        *total = static_cast<size_t>(info.Budget);
        *free = info.Budget > info.CurrentUsage
                    ? static_cast<size_t>(info.Budget - info.CurrentUsage)
                    : 0;
    }
}
// An integrated GPU using host memory: init_gpu refuses an adapter that is not
// cache-coherent UMA, so every D3D12 buffer lives in the process's system
// memory and counts against the app's limit (the session admission relies on
// this, memory_admission.h). xllama always passes the device explicitly
// (apply_gguf_gpu_layers), so llama.cpp's GPU-before-iGPU device pick never runs.
enum ggml_backend_dev_type dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;
}
void dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props* props) {
    props->name = dev_name(dev);
    props->description = dev_description(dev);
    props->type = dev_type(dev);
    props->device_id = nullptr;
    dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {/* async */ false, /* host_buffer */ false, /* buffer_from_host_ptr */ false,
                   /* events */ false, /* mmap_support */ false};
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char*) {
    if (!gpu().ok)
        return nullptr;
    return new ggml_backend{backend_guid(), kBackendIface, dev, nullptr};
}
ggml_backend_buffer_type_t dev_buffer_type(ggml_backend_dev_t) {
    return &kHostBuft;
}

bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor* op) {
    // The scheduler asks supports_op before it assigns output buffers, and an
    // activation may still be unallocated. Accept null buffers here; a tensor
    // already living in a device-only buffer is refused because the elementwise
    // path expects host-visible data (it stages CPU-host tensors itself).
    const auto f32_host = [](const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
               (!t->buffer || t->buffer->buft == &kHostBuft ||
                ggml_backend_buffer_is_host(t->buffer));
    };
    // RMS_NORM only: same placement as f32_host, but the row layout (dense
    // rows, disjoint strides) is checked separately by rms_rows_readable.
    const auto f32_host_rows = [](const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               (!t->buffer || t->buffer->buft == &kHostBuft ||
                ggml_backend_buffer_is_host(t->buffer));
    };
    // A read-only operand (bias / norm weight / patch weight) may live in the
    // D3D12_Weights heap: the kernels bind it as a root SRV, never as UAV.
    const auto f32_read = [](const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
               (!t->buffer || t->buffer->buft == &kHostBuft || t->buffer->buft == &kWeightsBuft ||
                ggml_backend_buffer_is_host(t->buffer));
    };
    // Same placement rule for the F16 patch kernel of the vision tower. The
    // im2col reads only the image, but the following F32X GEMM binds this
    // weight as a root SRV, so it must sit in a host-visible buffer.
    const auto f16_read = [](const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t) &&
               (!t->buffer || t->buffer->buft == &kHostBuft || t->buffer->buft == &kWeightsBuft ||
                ggml_backend_buffer_is_host(t->buffer));
    };
    switch (op->op) {
    case GGML_OP_NONE:
    case GGML_OP_RESHAPE:
    case GGML_OP_VIEW:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
        return true;
    case GGML_OP_MUL_MAT: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* x = op->src[1];
        // Q8_0/F16 weights are the vision F32X path; the shape contract for
        // them is checked below with the other matmul requirements. This case
        // must not return f32x_available() early: that probe only checks the
        // weight type, K divisibility and PSO readiness, so a non-F32 or
        // non-contiguous CLIP activation was accepted and read by a kernel
        // that assumes F32 contiguous 2D (the wrong Pixtral embeddings).
        D3d12MatmulDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.ne10 = x->ne[0];
        d.ne11 = x->ne[1];
        d.ne12 = x->ne[2];
        d.ne13 = x->ne[3];
        d.src1_type = x->type;
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(x);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        // supports_op runs before allocation: use the shape contract only.
        if (w->type == GGML_TYPE_F32 && gpu().vision && !gpu().vision_attn_cpu &&
            gpu().attn_f32_ready && attn_f32_shape_ok(op))
            return true;
        if (w->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F16 && f32x_swapped_shape_ok(op)) {
            // conv_2d swapped F32X (see f32x_swapped_shape_ok). Null buffers
            // are pre-allocation; a placed operand must sit where the
            // dispatch binds it: kernel as root SRV, activation host-visible.
            const bool kern_ok =
                !x->buffer || x->buffer->buft == &kHostBuft || x->buffer->buft == &kWeightsBuft;
            const bool act_ok = !w->buffer || w->buffer->buft == &kHostBuft ||
                                ggml_backend_buffer_is_host(w->buffer);
            const bool avail = kern_ok && act_ok && f32x_swapped_available(gpu(), op);
            if (!avail && gpu().vision) {
                static int logged_swapped = 0;
                if (logged_swapped < 4) {
                    ++logged_swapped;
                    char msg[256];
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] d3d12 vision MUL_MAT swapped refused: K=%lld OC=%lld "
                                  "patches=%lld kern_ok=%d act_ok=%d swapped_ready=%d\n",
                                  static_cast<long long>(x->ne[0]),
                                  static_cast<long long>(x->ne[1]),
                                  static_cast<long long>(w->ne[1]), kern_ok ? 1 : 0, act_ok ? 1 : 0,
                                  gpu().f32x_gemm_f16_swapped_ready ? 1 : 0);
                    log_output(msg);
                }
            }
            return avail;
        }
        if (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F16) {
            // Vision mmproj weights live in the Host buffer type (clip.cpp
            // allocates with the backend default), and K is 1152/4304, so the
            // q4_K gate does not apply. The F32X kernels read X raw and the
            // weights through a root SRV, so the only requirements are the
            // shapes, the F32 activation and the PSOs.
            const bool shape_ok = x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                                  ggml_is_contiguous(w) && ggml_is_contiguous(x) && w->ne[2] == 1 &&
                                  w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
                                  w->ne[0] == x->ne[0] &&
                                  w->ne[0] % (w->type == GGML_TYPE_Q8_0 ? 32 : 16) == 0;
            const bool avail = gpu().vision && shape_ok && f32x_available(gpu(), op);
            static int logged_vision = 0;
            if (!avail && gpu().vision && logged_vision < 8) {
                ++logged_vision;
                const bool q80 = w->type == GGML_TYPE_Q8_0;
                char msg[320];
                std::snprintf(
                    msg, sizeof(msg),
                    "[xllama] d3d12 vision MUL_MAT refused: %s K=%lld N=%lld ncols=%lld "
                    "shape=%d f32x_avail=%d w_buf=%s x_buf=%s contig_x=%d gemm=%d mmv64=%d "
                    "mmv128=%d\n",
                    ggml_type_name(w->type), static_cast<long long>(w->ne[0]),
                    static_cast<long long>(w->ne[1]), static_cast<long long>(x->ne[1]),
                    shape_ok ? 1 : 0, f32x_available(gpu(), op) ? 1 : 0,
                    w->buffer && w->buffer->buft == &kWeightsBuft ? "weights" : "host",
                    x->buffer && x->buffer->buft == &kHostBuft ? "host" : "own",
                    ggml_is_contiguous(x) ? 1 : 0,
                    (q80 ? gpu().f32x_gemm_q80_ready : gpu().f32x_gemm_f16_ready) ? 1 : 0,
                    (q80 ? gpu().f32x_mmv_q80_ready[0] : gpu().f32x_mmv_f16_ready[0]) ? 1 : 0,
                    (q80 ? gpu().f32x_mmv_q80_ready[1] : gpu().f32x_mmv_f16_ready[1]) ? 1 : 0);
                log_output(msg);
            }
            return avail;
        }
        const bool ok = d3d12_mm_supported(d, gpu().optional_mmv);
        // A refused matmul whose weight already sits in D3D12_Weights means a
        // placement the backend then cannot run — log the first few (D2b #309).
        static int logged = 0;
        if (!ok && w->buffer && w->buffer->buft == &kWeightsBuft && logged < 8) {
            ++logged;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] d3d12: MUL_MAT refused: %s %lldx%lld x [%lld,%lld,%lld,%lld] "
                          "src1=%s dst=%s\n",
                          ggml_type_name(w->type), static_cast<long long>(w->ne[0]),
                          static_cast<long long>(w->ne[1]), static_cast<long long>(x->ne[0]),
                          static_cast<long long>(x->ne[1]), static_cast<long long>(x->ne[2]),
                          static_cast<long long>(x->ne[3]), ggml_type_name(x->type),
                          ggml_type_name(op->type));
            log_output(msg);
        }
        return ok;
    }
    case GGML_OP_GET_ROWS: {
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* ids = op->src[1];
        if (w->type == GGML_TYPE_F32) {
            // supports_op runs before allocation. Resolve view owners when
            // they already have a buffer and accept unallocated activations,
            // like the other gates. Compute-time placement is checked by the
            // collector assertions below.
            const ggml_tensor* w_owner = base_of(w);
            const ggml_tensor* ids_owner = base_of(ids);
            const bool w_host = !w_owner->buffer || w_owner->buffer->buft == &kHostBuft;
            const bool w_kv =
                w_owner->buffer && w_owner->buffer->buft == &kKvBuft && gpu().get_rows_kv;
            const bool ids_host =
                !ids_owner->buffer || ggml_backend_buffer_is_host(ids_owner->buffer);
            return gpu().get_rows_f32_ready && (w_host || w_kv) && ids_host &&
                   ggml_is_contiguous(ids) && ids->nb[0] == sizeof(std::int32_t) &&
                   ids->type == GGML_TYPE_I32 && ids->ne[0] >= 0 && ids->ne[0] <= kD3d12MaxGroups &&
                   ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                   op->type == GGML_TYPE_F32 && w->ne[0] > 0 && w->ne[0] % kD3d12Chunk == 0 &&
                   w->ne[2] == 1 && w->ne[3] == 1 && w->nb[0] == sizeof(float) &&
                   w->nb[1] == w->ne[0] * static_cast<std::int64_t>(sizeof(float)) &&
                   op->ne[0] == w->ne[0] && op->ne[1] == ids->ne[0] &&
                   op->nb[1] == w->ne[0] * static_cast<std::int64_t>(sizeof(float));
        }
        D3d12GetRowsDesc d;
        d.src0_type = w->type;
        d.ne00 = w->ne[0];
        d.ne01 = w->ne[1];
        d.ne02 = w->ne[2];
        d.ne03 = w->ne[3];
        d.src1_type = ids->type;
        d.ne10 = ids->ne[0];
        d.ne11 = ids->ne[1];
        d.ne12 = ids->ne[2];
        d.dst_type = op->type;
        d.src0_contiguous = ggml_is_contiguous(w);
        d.src1_contiguous = ggml_is_contiguous(ids);
        d.src0_in_weight_buffer = w->buffer && w->buffer->buft == &kWeightsBuft;
        return d3d12_get_rows_supported(d) &&
               (w->type != GGML_TYPE_Q4_K || gpu().get_rows_q4k_ready);
    }
    case GGML_OP_ROPE: {
        if (!gpu().rope)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* pos = op->src[1];
        D3d12RopeDesc d;
        d.src0_type = a->type;
        d.ne0 = a->ne[0];
        d.ne1 = a->ne[1];
        d.ne2 = a->ne[2];
        d.ne3 = a->ne[3];
        d.dst_type = op->type;
        d.same_shape = ggml_are_same_shape(a, op);
        d.src0_contiguous = ggml_is_contiguous(a);
        d.dst_contiguous = ggml_is_contiguous(op);
        d.src0_in_weight_buffer = a->buffer && a->buffer->buft == &kWeightsBuft;
        d.src0_in_non_host_buffer = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
        d.pos_in_non_host_buffer = pos->buffer && !ggml_backend_buffer_is_host(pos->buffer);
        d.pos_type = pos->type;
        d.ne_pos = pos->ne[0] * pos->ne[1] * pos->ne[2] * pos->ne[3];
        d.has_freq_factors = op->src[2] != nullptr;
        d.n_dims = op->op_params[1];
        d.mode = op->op_params[2];
        d.n_offs = op->op_params[15];
        std::memcpy(&d.ext_factor, op->op_params + 7, sizeof(float));
        std::memcpy(d.sections, op->op_params + 11, sizeof(d.sections));
        d.src0_rows_contiguous = a->nb[0] == sizeof(float);
        d.dst_rows_contiguous = op->nb[0] == sizeof(float);
        if (d.mode == kD3d12RopeModeVision && !gpu().rope_vision_ready)
            return false; // no PSO: generated DXIL header missing or PSO creation failed
        if ((d.mode == kD3d12RopeModeMrope || d.mode == kD3d12RopeModeImrope) &&
            !gpu().rope_mrope_ready)
            return false; // no PSO: generated DXIL header missing or PSO creation failed
        return d3d12_rope_supported(d) && (d.ext_factor == 0.0f || gpu().rope_yarn);
    }
    case GGML_OP_RMS_NORM: {
        // One group per row (ne[1..3] are all rows); each thread strides over
        // the whole row, so n is not limited by the group width. Strided
        // disjoint rows are admitted behind the same elem bit0 knob; the
        // collector passes their strides and the shader reads X[h*s1+t*s2+i].
        if (!gpu().rmsnorm_ready || (gpu().elem_mask & 1u) == 0 || !f32_host_rows(op->src[0]) ||
            !rms_rows_readable(op->src[0]))
            return false;
        const ggml_tensor* a = op->src[0];
        float eps = 0.0f;
        std::memcpy(&eps, op->op_params, sizeof(eps));
        return op->type == GGML_TYPE_F32 && ggml_are_same_shape(a, op) && ggml_is_contiguous(op) &&
               a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) && a->ne[0] > 0 &&
               a->ne[0] <= std::numeric_limits<std::uint32_t>::max() && ggml_nrows(op) > 0 &&
               ggml_nrows(op) <= kD3d12MaxGroups && eps >= 0.0f;
    }
    case GGML_OP_NORM: {
        if (!gpu().vision || gpu().vision_norm_cpu || !gpu().ln_ready || !f32_host(op->src[0]))
            return false;
        const ggml_tensor* a = op->src[0];
        float eps = 0.0f;
        std::memcpy(&eps, op->op_params, sizeof(eps));
        return op->type == GGML_TYPE_F32 && ggml_are_same_shape(a, op) && ggml_is_contiguous(op) &&
               a->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) && a->ne[0] > 0 &&
               a->ne[0] <= 8192 && ggml_nrows(op) > 0 && ggml_nrows(op) <= kD3d12MaxGroups &&
               eps >= 0.0f;
    }
    case GGML_OP_UNARY: {
        const bool silu = ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && gpu().silu_ready &&
                          (gpu().elem_mask & 2u) != 0;
        const bool gelu = ggml_get_unary_op(op) == GGML_UNARY_OP_GELU && gpu().vision &&
                          !gpu().vision_gelu_cpu && gpu().gelu_ready;
        const bool softplus = ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS &&
                              gpu().softplus_ready &&
                              (gpu().elem_mask & 2u) != 0; // same debug bit as SiLU (see elem_mask)
        const bool sigmoid = ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
                             gpu().sigmoid_ready &&
                             (gpu().elem_mask & 2u) != 0; // same debug bit as SiLU/SOFTPLUS
        if ((!silu && !gelu && !softplus && !sigmoid) || !f32_host(op->src[0]))
            return false;
        // The GELU shader is 128-threaded, SiLU/SOFTPLUS/SIGMOID 64. elem_total_ok() assumes the
        // 64-thread A2 bound and refused the 1080p FFN GELU [4304 1024]; the
        // same check keeps a 12M-element GELU (SmolVLM ffn_up) on the CPU.
        const int unary_threads = gelu ? 128 : kD3d12ElemThreads;
        const bool ret = op->type == GGML_TYPE_F32 && ggml_are_same_shape(op->src[0], op) &&
                         ggml_is_contiguous(op) && op->nb[0] == sizeof(float) &&
                         elem_total_ok_n(op, unary_threads);
        if (!ret && gpu().vision && ggml_nelements(op) > 1000000) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                char msg[256];
                std::snprintf(
                    msg, sizeof(msg),
                    "[xllama] d3d12 vision UNARY refused total=%lld silu=%d gelu=%d softplus=%d "
                    "sigmoid=%d elem_ok=%d host=%d same=%d contig=%d nb0=%lld type=%s\n",
                    static_cast<long long>(ggml_nelements(op)), silu ? 1 : 0, gelu ? 1 : 0,
                    softplus ? 1 : 0, sigmoid ? 1 : 0, elem_total_ok_n(op, unary_threads) ? 1 : 0,
                    f32_host(op->src[0]) ? 1 : 0, ggml_are_same_shape(op->src[0], op) ? 1 : 0,
                    ggml_is_contiguous(op) ? 1 : 0, static_cast<long long>(op->nb[0]),
                    ggml_type_name(op->type));
                log_output(msg);
            }
        }
        return ret;
    }
    case GGML_OP_SCALE: {
        // Dense F32 only, mirroring the UNARY case: the production SCALE
        // (GDN-l2) sits on the dense RMS_NORM output with b = 0. Inplace or
        // padded/strided layouts stay on the CPU (fail-closed), as do
        // placements the generic collector cannot read in place.
        if (!gpu().scale_ready || (gpu().elem_mask & 64u) == 0 || !f32_host(op->src[0]))
            return false;
        const ggml_tensor* a = op->src[0];
        return op->type == GGML_TYPE_F32 && ggml_are_same_shape(a, op) && ggml_is_contiguous(op) &&
               op->nb[0] == sizeof(float) && elem_total_ok(op);
    }
    case GGML_OP_FILL: {
        // Dense F32 only. ggml_fill_impl (ggml.c) asserts src contiguous and
        // builds dst as ggml_dup_tensor(a) (or a view for the inplace form),
        // so dst is dense with src's shape by construction; the checks stay
        // as fail-closed guards. src[0] is a shape template the kernel never
        // reads, but f32_host keeps the collector's placement invariant.
        if (!gpu().fill_ready || (gpu().elem_mask & 128u) == 0 || !f32_host(op->src[0]))
            return false;
        const ggml_tensor* a = op->src[0];
        // A zero-element FILL writes nothing and the collector skips it
        // without dispatching, so only the total>0 leg of elem_total_ok
        // is waived for it; every other predicate still applies.
        const bool zero = ggml_nelements(op) == 0;
        return op->type == GGML_TYPE_F32 && ggml_are_same_shape(a, op) && ggml_is_contiguous(op) &&
               op->nb[0] == sizeof(float) && (zero || elem_total_ok(op));
    }
    case GGML_OP_MUL: {
        if (is_bcast_tok(op)) {
            return gpu().mulbcast_tok_ready && f32_host(op->src[0]) && f32_read(op->src[1]);
        }
        if (is_bcast_bin(op)) {
            return gpu().vision && (gpu().elem_mask & 16u) != 0 && gpu().mulbcast_ready &&
                   f32_host(op->src[0]) && f32_read(op->src[1]);
        }
        if (!gpu().mul_ready || (gpu().elem_mask & 8u) == 0)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* b = op->src[1];
        return op->type == GGML_TYPE_F32 && ggml_are_same_shape(a, op) &&
               ggml_are_same_shape(b, op) && f32_host(a) && f32_host(b) && ggml_is_contiguous(op) &&
               op->nb[0] == sizeof(float) && elem_total_ok(op);
    }
    case GGML_OP_SSM_CONV: {
        if (!gpu().ssmconv_ready)
            return false;
        const ggml_tensor* x = op->src[0];
        const ggml_tensor* k = op->src[1];
        if (!x || !k || x->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32)
            return false;
        const bool k_ok = k->buffer && (ggml_backend_buffer_is_host(k->buffer) ||
                                        k->buffer->buft == &kWeightsBuft);
        // The multi-sequence scheduler reserve probe (512 tokens x 3 seqs)
        // exceeds the elementwise group cap; accept it so the reserve graph
        // stays on D3D12 (real dispatches are bounded by the prefill shape).
        const bool c_grp = elem_total_ok_n(op, kD3d12SsmConvThreads) || x->ne[2] > 1;
        return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
               ggml_is_contiguous(k) && f32_host(x) && k_ok &&
               op->nb[0] == sizeof(float) && x->nb[0] == sizeof(float) &&
               x->nb[1] == x->ne[0] * sizeof(float) && k->nb[0] == sizeof(float) &&
               x->ne[0] == k->ne[0] + op->ne[1] - 1 && x->ne[1] == op->ne[0] &&
               x->ne[2] == op->ne[2] && k->ne[1] == op->ne[0] && op->ne[3] == 1 &&
               x->ne[0] > 0 && op->ne[0] > 0 && op->ne[1] > 0 && op->ne[2] > 0 && c_grp;
    }
    case GGML_OP_SOFT_MAX: {
        if (!gpu().softmax_ready)
            return false;
        const ggml_tensor* x = op->src[0];
        const ggml_tensor* m = op->src[1];
        float scale = 1.0f, max_bias = 0.0f;
        std::memcpy(&scale, op->op_params, sizeof(scale));
        std::memcpy(&max_bias, op->op_params + 1, sizeof(max_bias));
        if (max_bias != 0.0f || op->src[2] != nullptr || !f32_host(x))
            return false;
        if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || !ggml_are_same_shape(x, op) ||
            x->ne[0] <= 0 || x->ne[0] > 2048 || op->ne[3] != 1 || ggml_nrows(op) <= 0 ||
            ggml_nrows(op) > kD3d12MaxGroups)
            return false;
        if (m) {
            // The mask token index is row / op->ne[1]. The text/LLM layout is
            // [n_kv, n_head, n_tokens], where m->ne[1] == op->ne[2] (n_tokens).
            // The CLIP layout [n_kv, n_tokens, n_head] would use the head as
            // the token; reject it unless the mask is broadcast (ne[1] == 1).
            if (m->type != GGML_TYPE_F32 || !f32_host(m) || !ggml_is_contiguous(m) ||
                m->ne[0] != x->ne[0] || (m->ne[1] != 1 && m->ne[1] != op->ne[2]) || m->ne[2] != 1 ||
                m->ne[3] != 1 || m->nb[0] != sizeof(float) || m->nb[1] != x->ne[0] * sizeof(float))
                return false;
        }
        return true;
    }
    case GGML_OP_FLASH_ATTN_EXT: {
        if (!gpu().fa_ready && !gpu().fa_d128_ready && !gpu().fa_d256_ready &&
            !gpu().fa_f32_ready && !gpu().fa_q8_ready && !gpu().fa_d128_q8_ready)
            return false;
        const ggml_tensor* q = op->src[0];
        const ggml_tensor* k = op->src[1];
        const ggml_tensor* v = op->src[2];
        const ggml_tensor* mask = op->src[3];
        if (!q || !k || !v || op->src[4] != nullptr)
            return false;
        float scale = 1.0f, max_bias = 0.0f, softcap = 0.0f;
        std::memcpy(&scale, op->op_params, sizeof(scale));
        std::memcpy(&max_bias, op->op_params + 1, sizeof(max_bias));
        std::memcpy(&softcap, op->op_params + 2, sizeof(softcap));
        // clip.cpp emits ggml_flash_attn_ext with the default precision; the
        // shader always accumulates in F32, so DEFAULT is safe there too.
        if (max_bias != 0.0f || softcap != 0.0f ||
            (op->op_params[3] != static_cast<int32_t>(GGML_PREC_F32) &&
             op->op_params[3] != static_cast<int32_t>(GGML_PREC_DEFAULT)))
            return false;
        // Q/K/V are strided views in production (r47 §1). The strided shader
        // reads them in place, so the byte strides must keep the Load4/Load2
        // accesses aligned and the V dim stride must be 2 bytes.
        const auto view_host = [](const ggml_tensor* t, ggml_type type, std::size_t elem_bytes) {
            return t && t->type == type && t->nb[0] == static_cast<std::int64_t>(elem_bytes) &&
                   (!t->buffer || t->buffer->buft == &kHostBuft || t->buffer->buft == &kKvBuft ||
                    ggml_backend_buffer_is_host(t->buffer));
        };
        const std::int64_t dk = q->ne[0];
        const bool dk_ok = dk == 64 || dk == 128 || dk == 256;
        const bool f32kv = k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32;
        const bool q8kv = k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0;
        // dk=256 is F16-KV only in this variant (no F32/Q8 dk=256 PSO yet).
        const bool pso_ok = dk == 256  ? (!f32kv && !q8kv && gpu().fa_d256_ready)
                            : dk == 64 ? (f32kv  ? gpu().fa_f32_ready
                                          : q8kv ? gpu().fa_q8_ready
                                                 : gpu().fa_ready)
                                       : (q8kv ? gpu().fa_d128_q8_ready : gpu().fa_d128_ready);
        const auto host_buf = [](const ggml_tensor* t) {
            return t->buffer == nullptr || t->buffer->buft == &kHostBuft ||
                   t->buffer->buft == &kKvBuft || ggml_backend_buffer_is_host(t->buffer);
        };
        const bool kv_ok = f32kv  ? (view_host(k, GGML_TYPE_F32, sizeof(float)) &&
                                     view_host(v, GGML_TYPE_F32, sizeof(float)))
                           : q8kv ? (host_buf(k) && host_buf(v))
                                  : (view_host(k, GGML_TYPE_F16, sizeof(std::uint16_t)) &&
                                     view_host(v, GGML_TYPE_F16, sizeof(std::uint16_t)));
        if (!dk_ok || !pso_ok || !kv_ok)
            return false;
        const std::int64_t n_tokens = q->ne[1], n_kv = k->ne[1];
        const std::int64_t n_head = q->ne[2], n_head_kv = k->ne[2];
        // The CLIP encoder calls ggml_flash_attn_ext with no mask
        // (bidirectional full attention); the text/vision LLM always masks.
        const bool mask_ok =
            !mask || (view_host(mask, GGML_TYPE_F16, sizeof(std::uint16_t)) &&
                      mask->ne[0] == n_kv && mask->nb[1] == n_kv * sizeof(std::uint16_t) &&
                      mask->ne[1] == n_tokens && mask->ne[2] == 1 && mask->ne[3] <= 1);
        const bool ok =
            op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
            view_host(q, GGML_TYPE_F32, sizeof(float)) && q->ne[0] == dk && n_head > 0 &&
            q->ne[3] == 1 && n_tokens >= 1 && n_kv > 0 && n_kv <= 8192 && k->ne[1] == n_kv &&
            n_head_kv > 0 && n_head % n_head_kv == 0 && q->nb[1] % 4 == 0 && q->nb[2] % 4 == 0 &&
            k->ne[0] == dk && k->ne[2] == n_head_kv && k->ne[3] == 1 && k->nb[1] % 4 == 0 &&
            k->nb[2] % 4 == 0 && v->ne[0] == dk && v->ne[2] == n_head_kv && v->ne[3] == 1 &&
            v->ne[1] == n_kv && v->nb[1] % 4 == 0 && v->nb[2] % 4 == 0 && mask_ok &&
            op->ne[0] == dk && op->ne[1] == n_head && op->ne[2] == n_tokens && op->ne[3] == 1;
        if (ok) {
            // Gate 0 (r47): prove the production strides reached the GPU path,
            // not a contiguous fallback. One line per process, under the knob.
            static bool gate_logged = false;
            if (!gate_logged) {
                gate_logged = true;
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12: flash_attn gate N=%lld n_kv=%lld "
                              "q_nb=[%lld,%lld] k_nb=[%lld,%lld] v_nb=[%lld,%lld] mask_nb=%lld\n",
                              static_cast<long long>(n_tokens), static_cast<long long>(n_kv),
                              static_cast<long long>(q->nb[1]), static_cast<long long>(q->nb[2]),
                              static_cast<long long>(k->nb[1]), static_cast<long long>(k->nb[2]),
                              static_cast<long long>(v->nb[1]), static_cast<long long>(v->nb[0]),
                              static_cast<long long>(mask ? mask->nb[1] : 0));
                log_output(msg);
            }
        }
        return ok;
    }
    case GGML_OP_GATED_DELTA_NET: {
        // PREFILL, plus decode T == 1 through the v2 chunkwise kernel: with
        // clen == 1 its phases degenerate exactly to the single-token
        // recurrence (A == 0, trivial solve; same PSO/binds/dispatch as
        // prefill, no new kernel).
        // Shape contract from ggml_gated_delta_net + the CPU reference in
        // ggml-cpu ops.cpp: scalar gate (g->ne[0] == 1), K == 1 snapshot,
        // S_k == S_v == 128 (the shader is compiled for 128), Hk divides Hv
        // (the CPU reads head % Hk for q/k). Dst rows are tokens + K*S_v (one
        // snapshot slot is S_v rows of width S_v*H_v; ggml.c
        // ggml_gated_delta_net) — rows, not elements. Buffers may still be null here
        // (pre-allocation); a known non-ours buffer is refused because the
        // shader binds tensor VAs, and the state additionally as a UAV.
        if (!gpu().gdn_prefill_ready)
            return false;
        const ggml_tensor* q = op->src[0];
        const ggml_tensor* k = op->src[1];
        const ggml_tensor* v = op->src[2];
        const ggml_tensor* gt = op->src[3];
        const ggml_tensor* beta = op->src[4];
        const ggml_tensor* state = op->src[5];
        if (!q || !k || !v || !gt || !beta || !state)
            return false;
        const std::int64_t s_v = v->ne[0], h_v = v->ne[1], n_tok = v->ne[2], n_seq = v->ne[3];
        const std::int64_t h_k = q->ne[1];
        const auto ours = [](const ggml_tensor* t) {
            return !t->buffer || t->buffer->buft == &kHostBuft || t->buffer->buft == &kKvBuft;
        };
        const auto view_ok = [&](const ggml_tensor* t, std::int64_t ne1) {
            return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[1] == ne1 &&
                   t->ne[2] == n_tok && t->ne[3] == n_seq && t->nb[1] % sizeof(float) == 0 &&
                   t->nb[2] % sizeof(float) == 0 && t->nb[3] % sizeof(float) == 0 && ours(t);
        };
        const bool state_ok = state->type == GGML_TYPE_F32 && ggml_is_contiguous(state) &&
                              state->ne[0] == s_v && state->ne[1] == s_v && state->ne[2] == h_v &&
                              state->ne[3] == n_seq &&
                              (!state->buffer || state->buffer->buft == &kHostBuft ||
                               state->buffer->buft == &kKvBuft);
        // T > 1 keeps the prefill admission unchanged; T == 1 is admitted
        // only on the v2 PSO behind its own opt-out knob (v1 is not audited
        // for T == 1, so decode stays on the CPU without a ready v2).
        const bool t1_pso = (gpu().gdn_prefill_v2 && gpu().gdn_prefill_v2_ready) ||
                            (gpu().gdn_decode_t1 && gpu().gdn_decode_t1_ready);
        const bool tok_ok = n_tok > 1 || (n_tok == 1 && gpu().gdn_decode && t1_pso);
        const bool ok = op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ours(op) &&
                        static_cast<std::int32_t>(op->op_params[0]) == 1 && tok_ok && s_v == 128 &&
                        q->ne[0] == 128 && k->ne[0] == 128 && h_v > 0 && h_k > 0 &&
                        h_v % h_k == 0 && k->ne[1] == h_k && n_seq >= 1 && h_v * n_seq <= 64 &&
                        view_ok(q, h_k) && view_ok(k, h_k) && view_ok(v, h_v) &&
                        gt->type == GGML_TYPE_F32 && ggml_is_contiguous(gt) && gt->ne[0] == 1 &&
                        gt->ne[1] == h_v && gt->ne[2] == n_tok && gt->ne[3] == n_seq && ours(gt) &&
                        beta->type == GGML_TYPE_F32 && ggml_is_contiguous(beta) &&
                        beta->ne[0] == 1 && beta->ne[1] == h_v && beta->ne[2] == n_tok &&
                        beta->ne[3] == n_seq && ours(beta) && state_ok && op->ne[0] == s_v * h_v &&
                        op->ne[1] == n_tok * n_seq + s_v * n_seq && ggml_nelements(op) > 0 &&
                        ggml_nelements(op) <= 0x7fffffffLL;
        if (ok && gpu().gdn_prefill_v2 && gpu().gdn_prefill_v2_ready) {
            // v2 (256 threads) loads float4 from Q/K/V through byte buffers:
            // every row base must be 16B aligned and byte offsets must fit
            // the uint32 Load4 address. Production tensors are contiguous
            // with ne[0] = 128 and head/token strides in multiples of 16B.
            const auto aligned16 = [](const ggml_tensor* t) {
                return t->nb[1] % (4 * sizeof(float)) == 0 && t->nb[2] % (4 * sizeof(float)) == 0 &&
                       t->nb[3] % (4 * sizeof(float)) == 0 && ggml_nbytes(t) < 0x100000000ull;
            };
            if (!aligned16(q) || !aligned16(k) || !aligned16(v))
                return false;
        }
        if (ok) {
            // Gate 0 (flash_attn precedent): prove the fused node reached the
            // GPU path with the model dims, one line per process.
            static bool gate_logged = false;
            if (!gate_logged) {
                gate_logged = true;
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12: gdn_prefill gate S=%lld Hv=%lld Hk=%lld "
                              "T=%lld B=%lld\n",
                              static_cast<long long>(s_v), static_cast<long long>(h_v),
                              static_cast<long long>(h_k), static_cast<long long>(n_tok),
                              static_cast<long long>(n_seq));
                log_output(msg);
            }
        }
        return ok;
    }
    case GGML_OP_GLU: {
        if (!gpu().swiglu_ready || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* b = op->src[1];
        if (!f32_host(a) || (b && !f32_host(b)))
            return false;
        const bool split = b == nullptr;
        if (!split && op->op_params[1] != 0)
            return false; // swapped only exists in split mode
        const std::int64_t nc = split ? a->ne[0] / 2 : a->ne[0];
        return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && nc > 0 &&
               (!split || a->ne[0] % 2 == 0) && a->ne[1] > 0 && a->ne[2] == 1 && a->ne[3] == 1 &&
               (!b || (b->ne[0] == nc && b->ne[1] == a->ne[1] && b->ne[2] == 1 && b->ne[3] == 1)) &&
               op->ne[0] == nc && op->ne[1] == a->ne[1] && op->ne[2] == 1 && op->ne[3] == 1 &&
               nc * a->ne[1] > 0 &&
               nc * a->ne[1] <= static_cast<std::int64_t>(kD3d12MaxGroups) * 64;
    }
    case GGML_OP_SET_ROWS: {
        const bool q8dst = op->type == GGML_TYPE_Q8_0;
        const bool f32dst = op->type == GGML_TYPE_F32;
        if (!gpu().kv_ops_ready || (q8dst && !gpu().set_rows_q8_ready) ||
            (f32dst && !gpu().set_rows_f32_ready))
            return false;
        const ggml_tensor* src = op->src[0];
        const ggml_tensor* ids = op->src[1];
        if (!src || !ids || src->type != GGML_TYPE_F32 ||
            (op->type != GGML_TYPE_F16 && !q8dst && !f32dst) ||
            (ids->type != GGML_TYPE_I32 && ids->type != GGML_TYPE_I64))
            return false;
        const auto ours = [](const ggml_tensor* t) {
            return !t->buffer || t->buffer->buft == &kHostBuft || t->buffer->buft == &kKvBuft;
        };
        const bool ids_ok = ggml_is_contiguous(ids) && ids->ne[0] == src->ne[1] &&
                            ids->ne[1] <= 1 && ids->ne[2] <= 1 && ids->ne[3] <= 1 &&
                            ids->nb[0] == (ids->type == GGML_TYPE_I64 ? 8 : 4) &&
                            (!ids->buffer || ggml_backend_buffer_is_host(ids->buffer));
        // Q8_0 writes two 34 B blocks per thread (68 B, dword aligned); F16
        // writes one value pair per thread; F32 writes one value per thread.
        const std::int64_t step = q8dst ? 64 : (f32dst ? 1 : 2);
        const std::int64_t pairs = src->ne[0] / step;
        return ours(src) && ours(op) && ids_ok && src->ne[0] > 0 && src->ne[0] % step == 0 &&
               src->ne[1] > 0 && src->nb[0] == sizeof(float) && src->nb[1] % sizeof(float) == 0 &&
               op->ne[0] == src->ne[0] && op->ne[1] >= src->ne[1] && op->ne[2] <= 1 &&
               op->ne[3] <= 1 &&
               (q8dst ||
                (f32dst ? op->nb[0] == sizeof(float) : op->nb[0] == sizeof(std::uint16_t))) &&
               op->nb[1] % sizeof(std::uint32_t) == 0 &&
               pairs * src->ne[1] <=
                   static_cast<std::int64_t>(kD3d12MaxGroups) * kD3d12SetRowsThreads;
    }
    case GGML_OP_CPY:
    case GGML_OP_CONT:
    case GGML_OP_DUP: {
        const ggml_tensor* src = op->src[0];
        const bool cast_f16 =
            op->op == GGML_OP_CPY && src && src->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16;
        if (!cast_f16 && !gpu().kv_ops_ready)
            return false;
        if (!cast_f16 && (!src || src->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
                          !ggml_is_contiguous(op) || op->nb[0] != sizeof(float)))
            return false;
        // DUP is an out-of-place copy. Admit only the contiguous 2D case used
        // by the mixed image embedding; other layouts keep the CPU fallback.
        if (op->op == GGML_OP_DUP &&
            (src->ne[2] > 1 || src->ne[3] > 1 || op->ne[2] > 1 || op->ne[3] > 1))
            return false;
        const auto ours = [](const ggml_tensor* t) {
            return !t->buffer || t->buffer->buft == &kHostBuft;
        };
        if (cast_f16) {
            // ggml_cast(K/V, F16) of the clip FA branch: permuted F32 view
            // in, contiguous F16 out, elem 23 (one thread per pair).
            const std::int64_t last = (static_cast<std::int64_t>(src->ne[0] - 1) * src->nb[0] +
                                       static_cast<std::int64_t>(src->ne[1] - 1) * src->nb[1] +
                                       static_cast<std::int64_t>(src->ne[2] - 1) * src->nb[2]) /
                                      static_cast<std::int64_t>(sizeof(float));
            const bool ok =
                gpu().cpy_f32_f16_ready && ours(src) && ours(op) && ggml_is_contiguous(op) &&
                op->nb[0] == static_cast<std::int64_t>(sizeof(std::uint16_t)) &&
                src->ne[0] == op->ne[0] && src->ne[1] == op->ne[1] && src->ne[2] == op->ne[2] &&
                src->ne[3] == 1 && op->ne[3] == 1 && src->ne[0] > 0 && src->ne[0] % 2 == 0 &&
                src->nb[0] > 0 && src->nb[1] > 0 && src->nb[2] > 0 &&
                src->nb[0] % sizeof(float) == 0 && src->nb[1] % sizeof(float) == 0 &&
                src->nb[2] % sizeof(float) == 0 && last >= 0 &&
                last <= static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max() / 4) &&
                ggml_nelements(src) / 2 <=
                    static_cast<std::int64_t>(kD3d12MaxGroups) * kD3d12CopyThreads;
            if (!ok && gpu().vision) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    log_output("[xllama] d3d12 vision CPY F32->F16 cast refused; "
                               "see cpy_f32_f16_ready / shape gate\n");
                }
            }
            return ok;
        }
        const std::int64_t total = ggml_nelements(src);
        // A zero-element copy (build_rs states-extra at n_rs == n_seqs)
        // moves no bytes and the collector skips nelements==0 without
        // dispatching, so accept it here instead of letting the
        // src3d/2D routing below reject the empty shape. The kv-ops,
        // F32 and contiguity checks above already passed.
        if (total == 0)
            return ours(src) && ours(op) && ggml_nelements(op) == 0;
        // Route transposed, row-padded or 4D sources and 3D destinations to
        // the strided kernels. The 2D kernel assumes nb0 == 4, tight rows and
        // a 2D destination.
        const bool src3d = src->ne[2] > 1 || src->ne[3] > 1 || src->nb[0] != sizeof(float) ||
                           src->nb[1] > src->ne[0] * static_cast<std::int64_t>(sizeof(float)) ||
                           op->ne[2] > 1 || op->ne[3] > 1;
        if (src3d) {
            std::int64_t last = 0;
            if (src->ne[3] > 1) {
                if (!gpu().copy4d_ready || op->ne[3] > 1 || src->nb[0] == 0 || src->nb[1] == 0 ||
                    src->nb[2] == 0 || src->nb[3] == 0 || src->nb[0] % sizeof(float) != 0 ||
                    src->nb[1] % sizeof(float) != 0 || src->nb[2] % sizeof(float) != 0 ||
                    src->nb[3] % sizeof(float) != 0)
                    return false;
                last = (static_cast<std::int64_t>(src->ne[0] - 1) * src->nb[0] +
                        static_cast<std::int64_t>(src->ne[1] - 1) * src->nb[1] +
                        static_cast<std::int64_t>(src->ne[2] - 1) * src->nb[2] +
                        static_cast<std::int64_t>(src->ne[3] - 1) * src->nb[3]) /
                       static_cast<std::int64_t>(sizeof(float));
            } else {
                if (!gpu().copy3d_ready || op->ne[3] > 1 || src->nb[0] == 0 || src->nb[1] == 0 ||
                    src->nb[2] == 0 || src->nb[0] % sizeof(float) != 0 ||
                    src->nb[1] % sizeof(float) != 0 || src->nb[2] % sizeof(float) != 0)
                    return false;
                last = (static_cast<std::int64_t>(src->ne[0] - 1) * src->nb[0] +
                        static_cast<std::int64_t>(src->ne[1] - 1) * src->nb[1] +
                        static_cast<std::int64_t>(src->ne[2] - 1) * src->nb[2]) /
                       static_cast<std::int64_t>(sizeof(float));
            }
            if (last < 0 ||
                last > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max() / 4))
                return false;
        } else if (!gpu().pso_copy_strided || src->ne[3] > 1 || op->ne[2] > 1 || op->ne[3] > 1 ||
                   src->nb[1] % sizeof(float) != 0) {
            return false;
        }
        return ours(src) && ours(op) && src->ne[0] > 0 && src->ne[1] > 0 && total > 0 &&
               total == ggml_nelements(op) &&
               total <= static_cast<std::int64_t>(kD3d12MaxGroups) * kD3d12CopyThreads;
    }
    case GGML_OP_CONCAT: {
        if (!gpu().kv_ops_ready)
            return false;
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* b = op->src[1];
        if (!a || !b || op->op_params[0] != 0 || a->type != GGML_TYPE_F32 ||
            b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
            op->nb[0] != sizeof(float))
            return false;
        const auto ours = [](const ggml_tensor* t) {
            return !t->buffer || t->buffer->buft == &kHostBuft;
        };
        return ours(a) && ours(b) && ours(op) && a->nb[0] == sizeof(float) &&
               a->nb[1] % sizeof(float) == 0 && b->nb[0] % sizeof(float) == 0 &&
               b->nb[1] % sizeof(float) == 0 && a->ne[0] > 0 && b->ne[0] > 0 &&
               a->ne[1] == b->ne[1] && a->ne[1] == op->ne[1] && a->ne[2] <= 1 && b->ne[2] <= 1 &&
               op->ne[2] <= 1 && op->ne[3] <= 1 && a->ne[0] + b->ne[0] == op->ne[0] &&
               op->ne[0] * op->ne[1] <=
                   static_cast<std::int64_t>(kD3d12MaxGroups) * kD3d12CopyThreads;
    }
    case GGML_OP_ADD: {
        const ggml_tensor* a = op->src[0];
        const ggml_tensor* b = op->src[1];
        if (is_bcast_bin(op)) {
            const bool ret = gpu().vision && (gpu().elem_mask & 32u) != 0 && gpu().addbcast_ready &&
                             f32_host(a) && f32_read(b);
            if (!ret && gpu().vision && ggml_nelements(op) > 1000000) {
                static bool logged = false;
                if (!logged) {
                    logged = true;
                    char msg[256];
                    std::snprintf(
                        msg, sizeof(msg),
                        "[xllama] d3d12 vision ADD bcast refused total=%lld mask=%u "
                        "ready=%d a_host=%d b_host=%d b_buf=%s a=[%lld %lld] b=[%lld %lld]\n",
                        static_cast<long long>(ggml_nelements(op)),
                        static_cast<unsigned>(gpu().elem_mask), gpu().addbcast_ready ? 1 : 0,
                        f32_host(a) ? 1 : 0, f32_host(b) ? 1 : 0,
                        (b && b->buffer && b->buffer->buft == &kWeightsBuft)
                            ? "weights"
                            : ((b && b->buffer && ggml_backend_buffer_is_host(b->buffer))
                                   ? "host"
                                   : "other"),
                        static_cast<long long>(a ? a->ne[0] : -1),
                        static_cast<long long>(a ? a->ne[1] : -1),
                        static_cast<long long>(b ? b->ne[0] : -1),
                        static_cast<long long>(b ? b->ne[1] : -1));
                    log_output(msg);
                }
            }
            return ret;
        }
        if (is_elem_add(op)) {
            if ((gpu().elem_mask & 4u) == 0 || !gpu().elem_add_ready || !f32_host(a) ||
                !f32_host(b) || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
                op->nb[0] != sizeof(float) || !elem_total_ok(op))
                return false;
            return true;
        }
        if (!gpu().bias_add)
            return false;
        D3d12AddDesc d;
        d.src0_type = a->type;
        d.ne00 = a->ne[0];
        d.ne01 = a->ne[1];
        d.ne02 = a->ne[2];
        d.ne03 = a->ne[3];
        d.src1_type = b->type;
        d.ne10 = b->ne[0];
        d.ne11 = b->ne[1];
        d.ne12 = b->ne[2];
        d.ne13 = b->ne[3];
        d.dst_type = op->type;
        d.src0_rows_contiguous = a->nb[0] == sizeof(float);
        d.src1_contiguous = ggml_is_contiguous(b);
        d.src1_in_weight_buffer = b->buffer && b->buffer->buft == &kWeightsBuft;
        return d3d12_add_supported(d);
    }
    case GGML_OP_IM2COL: {
        if (!gpu().vision || gpu().vision_im2col_cpu)
            return false;
        const ggml_tensor* w = op->src[0];
        const ggml_tensor* img = op->src[1];
        if (!w || !img || img->type != GGML_TYPE_F32)
            return false;
        // Two kernel variants, selected by the weight/output type pair. The
        // SmolVLM patch (F32 kernel) expands to F16; the Qwen-VL tower patch
        // (F16 kernel) expands to F32 so the following F32X GEMM (which
        // requires an F32 activation) accepts it without a CPU island.
        const bool f16_out =
            w->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16 && gpu().im2col_ready;
        const bool f32_out =
            w->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32 && gpu().im2col_patch_ready;
        if (!f16_out && !f32_out)
            return false;
        const std::int32_t* p = op->op_params;
        const std::int64_t KW = w->ne[0], KH = w->ne[1], IC = w->ne[2];
        if (KW <= 0 || KH <= 0 || IC <= 0 || w->ne[3] <= 0)
            return false;
        if (KW != KH)
            return false; // the shader uses KW on both axes
        if (static_cast<std::int64_t>(p[0]) != KW || static_cast<std::int64_t>(p[1]) != KH ||
            p[2] != 0 || p[3] != 0 || p[4] != 1 || p[5] != 1 || p[6] != 1)
            return false;
        if (op->ne[0] != KW * KH * IC || op->ne[1] <= 0 || op->ne[2] <= 0 || op->ne[3] != 1)
            return false;
        if (img->ne[0] != op->ne[1] * KW || img->ne[1] != op->ne[2] * KH || img->ne[2] != IC ||
            img->ne[3] != 1)
            return false;
        if (f16_out && (op->ne[0] % 2) != 0)
            return false; // the kernel writes F16 pairs with one 32-bit store
        if (op->ne[1] * op->ne[2] > 65535)
            return false; // one dispatch group per output patch
        if ((f32_out ? !f16_read(w) : !f32_read(w)) || !f32_host(img) || !ggml_is_contiguous(w) ||
            !ggml_is_contiguous(img) || op->nb[0] != (f32_out ? sizeof(float) : 2))
            return false;
        return ggml_nelements(op) <= 65535 * 128;
    }
    case GGML_OP_UPSCALE: {
        const ggml_tensor* a = op->src[0];
        const bool ready = gpu().vision && gpu().upscale_ready;
        const bool type = a && a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        const std::int64_t IW = a ? a->ne[0] : 0, IH = a ? a->ne[1] : 0, C = a ? a->ne[2] : 0;
        const std::int64_t OW = op->ne[0], OH = op->ne[1];
        // The CLIP default is BILINEAR | ANTIALIAS. With sf >= 1 the area
        // filter reduces exactly to the bilinear kernel (weights sum to 1 and
        // the out-of-range taps renormalize to edge replication), so accept
        // the flag only when both axes upscale.
        const std::uint32_t flags = static_cast<std::uint32_t>(op->op_params[0]);
        const bool antialias = (flags & GGML_SCALE_FLAG_ANTIALIAS) != 0;
        const bool mode =
            (flags & 0xFF) == GGML_SCALE_MODE_BILINEAR && (!antialias || (OW >= IW && OH >= IH));
        const bool shape = IW > 0 && IH > 0 && C > 0 && OW > 0 && OH > 0 && op->ne[2] == C &&
                           a->ne[3] == 1 && op->ne[3] == 1;
        // pos_embd arrives as a permuted view of the [C, IH, IW] table, so the
        // shader takes explicit strides instead of a contiguous [IW, IH, C].
        // supports_op runs before the scheduler allocates; a view carries its
        // buffer only after ggml_backend_view_init (which inherits the root
        // pos_embd buffer), so accept the null here as f32_host does.
        const bool buf =
            a && (!a->buffer || a->buffer->buft == &kHostBuft || a->buffer->buft == &kWeightsBuft);
        const bool strides =
            a && (a->nb[0] % 4) == 0 && (a->nb[1] % 4) == 0 && (a->nb[2] % 4) == 0 &&
            (IW - 1) * (a->nb[0] / 4) + (IH - 1) * (a->nb[1] / 4) + (C - 1) * (a->nb[2] / 4) <=
                0xFFFFFFFFull;
        const bool out = ggml_is_contiguous(op) && op->nb[0] == 4 && elem_total_ok_n(op, 256);
        const bool ret = ready && type && mode && shape && buf && strides && out;
        if (!ret && gpu().vision) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                char msg[256];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] d3d12 vision UPSCALE refused ready=%d type=%d mode=%d "
                              "shape=%d buf=%d buft=%s strides=%d out=%d a=[%lld %lld %lld] "
                              "o=[%lld %lld] nb=[%lld %lld %lld] total=%lld\n",
                              ready ? 1 : 0, type ? 1 : 0, mode ? 1 : 0, shape ? 1 : 0, buf ? 1 : 0,
                              (a && a->buffer) ? ggml_backend_buft_name(a->buffer->buft) : "null",
                              strides ? 1 : 0, out ? 1 : 0, static_cast<long long>(IW),
                              static_cast<long long>(IH), static_cast<long long>(C),
                              static_cast<long long>(OW), static_cast<long long>(OH),
                              static_cast<long long>(a ? a->nb[0] : 0),
                              static_cast<long long>(a ? a->nb[1] : 0),
                              static_cast<long long>(a ? a->nb[2] : 0),
                              static_cast<long long>(ggml_nelements(op)));
                log_output(msg);
            }
        }
        return ret;
    }
    default:
        return false;
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return is_ours(buft);
}

const ggml_backend_device_i kDeviceIface = {
    /* .get_name             = */ dev_name,
    /* .get_description      = */ dev_description,
    /* .get_memory           = */ dev_memory,
    /* .get_type             = */ dev_type,
    /* .get_props            = */ dev_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_buffer_type,
    // The default buft doubles as the host buft: llama.cpp then allocates the
    // CPU backend's compute buffer in D3D12_Host, which supports_buft accepts,
    // so the scheduler stops copying every matmul input into a second buffer.
    /* .get_host_buffer_type = */ dev_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// --- Registry ---

const char* reg_name(ggml_backend_reg_t) {
    return "D3D12";
}
size_t reg_device_count(ggml_backend_reg_t) {
    return 1;
}
ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return device_ptr();
}

// Weights live in the extra buft; llama.cpp lists it after the default one.
ggml_backend_buffer_type_t* dev_extra_bufts(ggml_backend_dev_t) {
    static ggml_backend_buffer_type_t list[] = {&kWeightsBuft, nullptr};
    return list;
}

// llama.cpp asks for this at KV-cache init; null keeps D3D12_Host.
ggml_backend_buffer_type_t kv_buft_if_enabled() {
    static const bool on = d3d12_flag_enabled(read_local_text("d3d12-kv-device.txt"));
    return on ? &kKvBuft : nullptr;
}

void* reg_proc_address(ggml_backend_reg_t, const char* name) {
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0)
        return reinterpret_cast<void*>(dev_extra_bufts);
    if (std::strcmp(name, "xllama_kv_buft") == 0)
        return reinterpret_cast<void*>(kv_buft_if_enabled);
    if (std::strcmp(name, "xllama_argmax") == 0)
        return reinterpret_cast<void*>(xllama_argmax);
    return nullptr;
}

const ggml_backend_reg_i kRegIface = {
    /* .get_name         = */ reg_name,
    /* .get_device_count = */ reg_device_count,
    /* .get_device       = */ reg_device,
    /* .get_proc_address = */ reg_proc_address,
};

ggml_backend_reg kReg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ kRegIface,
    /* .context     = */ nullptr,
};

ggml_backend_device kDevice = {
    /* .iface   = */ kDeviceIface,
    /* .reg     = */ &kReg,
    /* .context = */ nullptr,
};

ggml_backend_dev_t device_ptr() {
    return &kDevice;
}

} // namespace

bool ggml_d3d12_register() {
    static std::once_flag once;
    static bool registered = false;
    std::call_once(once, [] {
        Gpu& g = gpu();
        if (!g.ok) {
            log_output(("[xllama] d3d12: backend unavailable: " + g.error + "\n").c_str());
            return;
        }
        kHostBuft.device = &kDevice;
        kWeightsBuft.device = &kDevice;
        kKvBuft.device = &kDevice;
        ggml_backend_register(&kReg);
        registered = true;
    });
    return registered;
}

ggml_backend_buffer_type_t ggml_d3d12_weights_buft() {
    return ggml_d3d12_register() ? &kWeightsBuft : nullptr;
}

// --- Selftest ---

namespace {

constexpr int kSelftestTimedRuns = 5;

struct SelftestCase {
    ggml_type type;
    const char* name;
    int n, k, ncols;
};

// Max |gpu - cpu| / max |cpu| against the CPU backend's own path: the
// vec_dot type's from_float, then ggml's vec_dot (#312, gate A).
double reference_rel_err(ggml_type t, const std::vector<std::uint8_t>& q, std::size_t row_bytes,
                         const std::vector<float>& x, const std::vector<float>& y, int n, int k,
                         int ncols) {
    ggml_cpu_init();
    const auto* wt = ggml_get_type_traits_cpu(t);
    std::vector<std::uint8_t> xq(ggml_row_size(wt->vec_dot_type, k));
    double max_ref = 0.0, max_diff = 0.0;
    for (int c = 0; c < ncols; ++c) {
        ggml_get_type_traits_cpu(wt->vec_dot_type)
            ->from_float(x.data() + static_cast<std::size_t>(c) * k, xq.data(), k);
        for (int r = 0; r < n; ++r) {
            float ref = 0.f;
            wt->vec_dot(k, &ref, 0, q.data() + static_cast<std::size_t>(r) * row_bytes, 0,
                        xq.data(), 0, 1);
            const double got = y[static_cast<std::size_t>(c) * n + r];
            // std::max ignores a NaN operand, which would hide corrupt output.
            if (!std::isfinite(ref) || !std::isfinite(got))
                return std::numeric_limits<double>::infinity();
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref) - got));
        }
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

// F32X reads raw F32 activations, so its reference dequantizes W to F32
// instead of going through the CPU vec_dot type's q8_0 from_float.
double reference_rel_err_f32(ggml_type t, const std::vector<std::uint8_t>& q, std::size_t row_bytes,
                             const std::vector<float>& x, const std::vector<float>& y, int n, int k,
                             int ncols) {
    const auto* traits = ggml_get_type_traits(t);
    std::vector<float> w(static_cast<std::size_t>(k));
    double max_ref = 0.0, max_diff = 0.0;
    for (int r = 0; r < n; ++r) {
        traits->to_float(q.data() + static_cast<std::size_t>(r) * row_bytes, w.data(), k);
        for (int c = 0; c < ncols; ++c) {
            const float* xc = x.data() + static_cast<std::size_t>(c) * k;
            float ref = 0.0f;
            for (int i = 0; i < k; ++i)
                ref += w[static_cast<std::size_t>(i)] * xc[i];
            const double got = y[static_cast<std::size_t>(c) * n + r];
            if (!std::isfinite(ref) || !std::isfinite(got))
                return std::numeric_limits<double>::infinity();
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref)));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref) - got));
        }
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

D3d12SelftestRow run_case(ggml_backend_t backend, const SelftestCase& sc) {
    D3d12SelftestRow row;
    row.type = sc.name;
    row.n = sc.n;
    row.k = sc.k;
    row.ncols = sc.ncols;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, sc.type, sc.k, sc.n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, sc.k, sc.ncols);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;

    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_x);
        ggml_free(ctx_w);
    };
    if (!wbuf || !xbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }

    std::mt19937 rng(1234u + static_cast<unsigned>(sc.n + sc.k + sc.ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(sc.n) * sc.k);
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    ggml_quantize_chunk(sc.type, wf.data(), q.data(), 0, sc.n, sc.k, nullptr);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    std::vector<float> xf(static_cast<std::size_t>(sc.k) * sc.ncols);
    for (float& v : xf)
        v = uni(rng);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_tensor* y = ggml_mul_mat(ctx_g, w, x);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    // Warm-up, then the median of kSelftestTimedRuns: one sample of a ~9 MB
    // matmul swung from 78 to 109 GB/s across back-to-back selftests (CI
    // 1.6.0.1154, same blob).
    log_output(std::string("[xllama] d3d12be: case ") + sc.name + " n=" + std::to_string(sc.n) +
               " k=" + std::to_string(sc.k) + " ncols=" + std::to_string(sc.ncols) +
               " compute start\n");
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    log_output(std::string("[xllama] d3d12be: case compute rc=") +
               std::to_string(static_cast<int>(st)) + "\n");
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(q.size()) / 1e6 / row.gpu_ms : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(sc.n) * sc.ncols);
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));
    log_output("[xllama] d3d12be: case reference start\n");
    const double q8_ref_err = reference_rel_err(sc.type, q, w->nb[1], xf, yf, sc.n, sc.k, sc.ncols);
    log_output("[xllama] d3d12be: case reference done\n");
    // The f32x kernels read raw F32 activations, so the q8 vec_dot reference
    // measures the activation quantization, not the kernel. Gate Q8_0/F16 and
    // Q4_0-with-f32x against the dequantized-F32 reference instead.
    const int sel_wide = d3d12_mm_threads(sc.k) == kD3d12MmvThreadsLong ? 1 : 0;
    const bool q4k_f32x_case =
        sc.type == GGML_TYPE_Q4_K && gpu().q4k_f32x &&
        (sc.ncols >= 4 ? f32x_gemm_cols_for(gpu(), GGML_TYPE_Q4_K, sc.ncols) != 0
                       : gpu().f32x_mmv_q4k_ready[sel_wide]);
    const bool q6k_f32x_case =
        sc.type == GGML_TYPE_Q6_K && gpu().f32x &&
        (sc.ncols >= 4 ? f32x_gemm_cols_for(gpu(), GGML_TYPE_Q6_K, sc.ncols) != 0
                       : gpu().f32x_mmv_q6k_ready[sel_wide]);
    const bool f32x_case =
        gpu().f32x && (sc.type == GGML_TYPE_Q4_0 || sc.type == GGML_TYPE_Q8_0 ||
                       sc.type == GGML_TYPE_F16 || q4k_f32x_case || q6k_f32x_case);
    row.rel_err = f32x_case
                      ? reference_rel_err_f32(sc.type, q, w->nb[1], xf, yf, sc.n, sc.k, sc.ncols)
                      : q8_ref_err;
    if (f32x_case) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: f32x %s n=%d k=%d ncols=%d q8_rel_err=%.3g "
                      "f32_rel_err=%.3g\n",
                      sc.name, sc.n, sc.k, sc.ncols, q8_ref_err, row.rel_err);
        log_output(msg);
    }
    // The vision plan gates Q8_0/F16 at 1e-4 against the dequantized-F32
    // reference; the text cases keep the 1e-5 q8 vec_dot gate.
    constexpr double kSelftestVisionRelTol = 1e-4;
    const bool vision_case = sc.type == GGML_TYPE_Q8_0 || sc.type == GGML_TYPE_F16;
    row.ok = row.rel_err <= (vision_case ? kSelftestVisionRelTol : kD3d12SelftestRelTol);
    if (!row.ok)
        row.error = vision_case ? "mismatch vs the dequantized-F32 reference"
                                : "mismatch vs the CPU backend (q8 vec_dot)";
    cleanup();
    return row;
}

// GET_ROWS from a Q6_K weight (the tied token_embd path, #309) or a Q4_K
// weight (the VisionPsy2 tied token_embd): the GPU must equal ggml's
// dequantizer bit for bit, as the host emulation does.
D3d12SelftestRow run_get_rows_case(ggml_backend_t backend, int n, int k,
                                   ggml_type type = GGML_TYPE_Q6_K,
                                   ggml_backend_buffer_type_t wbuft = nullptr) {
    D3d12SelftestRow row;
    row.type = type == GGML_TYPE_Q4_K                         ? "get_rows_q4_k"
               : type == GGML_TYPE_F32 && wbuft == &kHostBuft ? "get_rows_host"
               : type == GGML_TYPE_F32 && wbuft               ? "get_rows_kv"
                                                              : "get_rows_q6_k";
    row.n = n;
    row.k = k;
    const std::int32_t ids_v[] = {0, 1, n / 2 + 1, n - 1, 7, n / 3};
    const int n_ids = static_cast<int>(sizeof(ids_v) / sizeof(ids_v[0]));
    row.ncols = n_ids;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_i = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, type, k, n);
    ggml_tensor* ids = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, n_ids);
    ggml_backend_buffer_t wbuf =
        ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, wbuft ? wbuft : &kWeightsBuft);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (ibuf)
            ggml_backend_buffer_free(ibuf);
        ggml_free(ctx_g);
        ggml_free(ctx_i);
        ggml_free(ctx_w);
    };
    if (!wbuf || !ibuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(99u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(n) * k);
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> q(ggml_nbytes(w));
    if (type == GGML_TYPE_F32)
        std::memcpy(q.data(), wf.data(), q.size()); // raw F32 rows, no quantize
    else
        ggml_quantize_chunk(type, wf.data(), q.data(), 0, n, k, nullptr);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    ggml_backend_tensor_set(ids, ids_v, 0, sizeof(ids_v));

    ggml_tensor* y = ggml_get_rows(ctx_g, w, ids);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(static_cast<std::size_t>(k) * n_ids), ref(static_cast<std::size_t>(k));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    double max_ref = 0.0, max_diff = 0.0;
    for (int i = 0; i < n_ids; ++i) {
        ggml_get_type_traits(type)->to_float(
            q.data() + static_cast<std::size_t>(ids_v[i]) * w->nb[1], ref.data(), k);
        for (int j = 0; j < k; ++j) {
            const double actual = got[static_cast<std::size_t>(i) * k + j];
            if (!std::isfinite(ref[j]) || !std::isfinite(actual)) {
                row.rel_err = std::numeric_limits<double>::infinity();
                row.error = "non-finite get_rows reference or output";
                cleanup();
                return row;
            }
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[j])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref[j]) - actual));
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = max_diff == 0.0; // bit-exact, like the host emulation
    if (!row.ok)
        row.error = type == GGML_TYPE_Q4_K ? "mismatch vs ggml dequantize_row_q4_K"
                                           : "mismatch vs ggml dequantize_row_q6_K";
    cleanup();
    return row;
}

// "cold_scratch=1" means no op has allocated the staging buffer yet: the op
// about to run is the first one to reach it, and bench-d3d12-selftest.sh gates on it.
void log_cold_scratch(const char* what) {
    Gpu& g = gpu();
    std::lock_guard<std::mutex> lock(g.mu);
    log_output(std::string("[xllama] d3d12be: ") + what +
               " cold_scratch=" + (g.slots[0].xq ? "0" : "1") + "\n");
}

// Broadcast MUL/ADD over the leading dimension: y[i] = x[i] (*|+) w[i % width].
// Production reads w from D3D12_Weights (norm weight / clip bias) and x from
// D3D12_Host, or from a CPU buffer that the collector stages into the q8
// scratch. Each buffer pair is a separate receipt row: the host-host case
// alone did not cover the weights read.
D3d12SelftestRow run_bcast_case(ggml_backend_t backend, const char* type, int width, int columns,
                                bool add, ggml_backend_buffer_type_t w_buft,
                                ggml_backend_buffer_type_t x_buft) {
    D3d12SelftestRow row;
    row.type = type;
    row.n = width;
    row.k = columns;
    row.ncols = 1;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init(params), ggml_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> inputs(ggml_init(params), ggml_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!weights || !inputs || !activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    ggml_tensor* x = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, width, columns);
    ggml_tensor* y = add ? ggml_add(activations.get(), x, w) : ggml_mul(activations.get(), x, w);
    ggml_set_name(y, "bcast_test");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> wbuf(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), w_buft), ggml_backend_buffer_free);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> xbuf(
        ggml_backend_alloc_ctx_tensors_from_buft(inputs.get(), x_buft), ggml_backend_buffer_free);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> ybuf(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!wbuf || !xbuf || !ybuf) {
        row.error = "buffer allocation failed";
        return row;
    }
    std::vector<float> wv(static_cast<std::size_t>(width));
    std::vector<float> xv(static_cast<std::size_t>(width) * columns);
    std::vector<float> expected(xv.size());
    for (int i = 0; i < width; ++i)
        wv[static_cast<std::size_t>(i)] = static_cast<float>(i - 64) * 0.25f;
    for (int i = 0; i < width * columns; ++i) {
        xv[static_cast<std::size_t>(i)] = static_cast<float>(i - width) * 0.125f;
        expected[static_cast<std::size_t>(i)] =
            add ? xv[static_cast<std::size_t>(i)] + wv[i % width]
                : xv[static_cast<std::size_t>(i)] * wv[i % width];
    }
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, y);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    row.ok = std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
    if (!row.ok) {
        double max_diff = 0.0, max_ref = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) {
                max_diff = std::numeric_limits<double>::infinity();
                break;
            }
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
        row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
        char note[160];
        std::snprintf(note, sizeof(note), "mismatch vs F32 reference (exp=%.3f,%.3f got=%.3f,%.3f)",
                      expected[0], expected[1], actual[0], actual[1]);
        row.error = note;
    }
    return row;
}

// The text tail: result_norm = RMS_NORM * output_norm.weight. gallocr reuses
// the norm buffer for the product (y == a), both operands live in
// D3D12_Host, and the collector stages both. The generic cases above keep y
// separate, and the width*nrows == 1 pair reads the weight from
// D3D12_Weights, so this exact combination needs its own row.
D3d12SelftestRow run_bcast_inplace_case(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "bcast_inplace";
    const int width = 3072;
    row.n = width;
    row.k = 1;
    row.ncols = 1;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 1);
    ggml_tensor* w = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    ggml_tensor* y = ggml_mul_inplace(ctx.get(), x, w);
    ggml_set_name(y, "bcast_test");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    if (y->data != x->data) {
        row.error = "in-place view did not alias the input";
        return row;
    }
    std::vector<float> xv(static_cast<std::size_t>(width));
    std::vector<float> wv(static_cast<std::size_t>(width));
    std::vector<float> expected(xv.size());
    for (int i = 0; i < width; ++i) {
        wv[static_cast<std::size_t>(i)] = static_cast<float>(i - 64) * 0.25f;
        xv[static_cast<std::size_t>(i)] = static_cast<float>(i - width) * 0.125f;
        expected[static_cast<std::size_t>(i)] =
            xv[static_cast<std::size_t>(i)] * wv[static_cast<std::size_t>(i)];
    }
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    row.ok = std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
    if (!row.ok) {
        double max_diff = 0.0, max_ref = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i])) {
                max_diff = std::numeric_limits<double>::infinity();
                break;
            }
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
        row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
        char note[160];
        std::snprintf(note, sizeof(note), "mismatch vs F32 reference (exp=%.3f,%.3f got=%.3f,%.3f)",
                      expected[0], expected[1], actual[0], actual[1]);
        row.error = note;
    }
    return row;
}

// Bilinear UPSCALE of a vision pos_embd: the source is a [C, IH, IW] table
// permuted to [IW, IH, C], exactly the view clip.cpp interpolates. The shader
// takes explicit strides, so a mismatch here isolates the constant mapping and
// the coordinate math from the encoder. ANTIALIAS is accepted because sf >= 1
// reduces the area filter to the same four taps (checked against the copied
// CPU formula in the loop below).
D3d12SelftestRow run_upscale_case(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "upscale";
    const int IW = 16, IH = 16, C = 1152;
    const int OW = 32, OH = 32;
    row.n = IW;
    row.k = IH;
    row.ncols = C;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* src = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, C, IH, IW);
    ggml_tensor* perm = ggml_permute(ctx.get(), src, 2, 0, 1, 3);
    ggml_tensor* y = ggml_interpolate(ctx.get(), perm, OW, OH, C, 1,
                                      GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS);
    ggml_set_name(y, "upscale_test");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    const std::size_t n_src = static_cast<std::size_t>(C) * IH * IW;
    const std::size_t n_dst = static_cast<std::size_t>(C) * OW * OH;
    std::vector<float> srcv(n_src);
    for (std::size_t i = 0; i < n_src; ++i)
        srcv[i] = static_cast<float>(i % 997) * 0.01f + static_cast<float>(i / 997) * 0.25f;
    ggml_backend_tensor_set(src, srcv.data(), 0, srcv.size() * sizeof(float));

    // Same layout as the shader: (x, y, c) at c + x*C + y*C*IH.
    const auto at = [&](int x, int y, int c) -> float {
        return srcv[static_cast<std::size_t>(c) + static_cast<std::size_t>(x) * C +
                    static_cast<std::size_t>(y) * C * IH];
    };
    const float sf0 = static_cast<float>(OW) / IW;
    const float sf1 = static_cast<float>(OH) / IH;
    const float off = 0.5f;
    std::vector<float> expected(n_dst);
    for (int oh = 0; oh < OH; ++oh) {
        const float yf = (static_cast<float>(oh) + off) / sf1 - off;
        int y0 = static_cast<int>(std::floor(yf));
        int y1 = y0 + 1;
        y0 = std::max(0, std::min(y0, IH - 1));
        y1 = std::max(0, std::min(y1, IH - 1));
        const float dy = std::max(0.0f, std::min(yf - static_cast<float>(y0), 1.0f));
        for (int ow = 0; ow < OW; ++ow) {
            const float xf = (static_cast<float>(ow) + off) / sf0 - off;
            int x0 = static_cast<int>(std::floor(xf));
            int x1 = x0 + 1;
            x0 = std::max(0, std::min(x0, IW - 1));
            x1 = std::max(0, std::min(x1, IW - 1));
            const float dx = std::max(0.0f, std::min(xf - static_cast<float>(x0), 1.0f));
            for (int c = 0; c < C; ++c) {
                const float a = at(x0, y0, c), b = at(x1, y0, c);
                const float cc = at(x0, y1, c), d = at(x1, y1, c);
                expected[static_cast<std::size_t>(ow) + static_cast<std::size_t>(oh) * OW +
                         static_cast<std::size_t>(c) * OW * OH] =
                    a * (1.0f - dx) * (1.0f - dy) + b * dx * (1.0f - dy) + cc * (1.0f - dx) * dy +
                    d * dx * dy;
            }
        }
    }
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(n_dst);
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    double max_diff = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            max_diff = std::numeric_limits<double>::infinity();
            break;
        }
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = max_diff <= 1e-5 * std::max(1.0, max_ref);
    if (!row.ok) {
        char note[160];
        std::snprintf(note, sizeof(note), "mismatch vs bilinear reference (exp=%.3f got=%.3f)",
                      expected[0], actual[0]);
        row.error = note;
    }
    return row;
}

// Patch embed of the Qwen-VL tower at 512x512: 16x16 patches over a
// [512, 512, 3] F32 image expand to [768, 32, 32] F32 (the F16-kernel
// variant). The kernel weight only fixes the shape here, exactly as in
// production; the copy itself is bit-exact.
D3d12SelftestRow run_im2col_patch_case(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "im2col_patch";
    const int IW = 512, IH = 512, IC = 3;
    const int KW = 16, KH = 16, OC = 768;
    const int OW = IW / KW, OH = IH / KH;
    const int K = KW * KH * IC;
    const int NPATCH = OW * OH;
    row.n = IW;
    row.k = IH;
    row.ncols = IC;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, KW, KH, IC, OC);
    ggml_tensor* img = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, IW, IH, IC);
    ggml_tensor* y = ggml_im2col(ctx.get(), w, img, KW, KH, 0, 0, 1, 1, true, GGML_TYPE_F32);
    ggml_set_name(y, "im2col_patch_test");
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    const std::size_t n_img = static_cast<std::size_t>(IC) * IH * IW;
    std::vector<float> imgv(n_img);
    for (std::size_t i = 0; i < n_img; ++i)
        imgv[i] = static_cast<float>(i % 997) * 0.01f + static_cast<float>(i / 997) * 0.25f;
    ggml_backend_tensor_set(img, imgv.data(), 0, imgv.size() * sizeof(float));
    const std::size_t n_dst = static_cast<std::size_t>(K) * NPATCH;
    std::vector<float> expected(n_dst);
    for (int patch = 0; patch < NPATCH; ++patch) {
        const int ow = patch % OW, oh = patch / OW;
        for (int kk = 0; kk < K; ++kk) {
            const int ic = kk / (KW * KH);
            const int r = kk % (KW * KH);
            const int kh = r / KW, kw = r % KW;
            expected[static_cast<std::size_t>(patch) * K + kk] =
                imgv[static_cast<std::size_t>(ic) * IW * IH +
                     static_cast<std::size_t>(oh * KH + kh) * IW + (ow * KW + kw)];
        }
    }
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(n_dst);
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    double max_diff = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            max_diff = std::numeric_limits<double>::infinity();
            break;
        }
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = max_diff <= 1e-5 * std::max(1.0, max_ref);
    if (!row.ok) {
        char note[160];
        std::snprintf(note, sizeof(note), "mismatch vs im2col reference (exp=%.3f got=%.3f)",
                      expected[0], actual[0]);
        row.error = note;
    }
    return row;
}

// Swapped F32X GEMM of ggml_conv_2d: mul_mat(activation F32 [768, 1024],
// kernel F16 [768, 768]) -- src[0] is the activation, src[1] the kernel, the
// reverse of the convention every other MUL_MAT here uses. Encodes n=OC
// (768), k=K (768), ncols=patches (1024). Reference: the same graph on
// ggml-cpu (ggml_graph_compute_with_ctx); gate 1e-4 like the vision cases.
D3d12SelftestRow run_swapped_f16_case(ggml_backend_t backend) {
    constexpr int kDim = 768, nOut = 768, nCols = 1024;
    D3d12SelftestRow row;
    row.type = "f16_swapped";
    row.n = nOut;
    row.k = kDim;
    row.ncols = nCols;

    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_w || !ctx_x || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_x);
        ggml_free(ctx_w);
        return row;
    }
    ggml_tensor* kern = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, kDim, nOut);
    ggml_tensor* act = ggml_new_tensor_2d(ctx_x, GGML_TYPE_F32, kDim, nCols);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&]() {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_x);
        ggml_free(ctx_w);
    };
    if (!wbuf || !xbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }

    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(nOut) * kDim);
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> q(ggml_nbytes(kern));
    ggml_quantize_chunk(GGML_TYPE_F16, wf.data(), q.data(), 0, nOut, kDim, nullptr);
    ggml_backend_tensor_set(kern, q.data(), 0, q.size());
    std::vector<float> xf(static_cast<std::size_t>(kDim) * nCols);
    for (float& v : xf)
        v = uni(rng);
    ggml_backend_tensor_set(act, xf.data(), 0, xf.size() * sizeof(float));

    ggml_tensor* y = ggml_mul_mat(ctx_g, act, kern); // conv_2d operand order
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(static_cast<std::size_t>(nCols) * nOut);
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

    // Reference: the same operands in the same order on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size =
        static_cast<std::size_t>(kDim * nCols + kDim * nOut) * sizeof(float) + (16u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* ract = ggml_new_tensor_2d(rc, GGML_TYPE_F32, kDim, nCols);
    ggml_tensor* rkern = ggml_new_tensor_2d(rc, GGML_TYPE_F16, kDim, nOut);
    std::memcpy(ract->data, xf.data(), xf.size() * sizeof(float));
    std::memcpy(rkern->data, q.data(), q.size());
    ggml_tensor* ry = ggml_mul_mat(rc, ract, rkern);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double max_diff = 0.0, max_ref = 0.0;
    bool finite = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref[i]) - got[i]));
        }
    }
    ggml_free(rc);
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = ref_ok && finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = !ref_ok  ? "cpu reference failed"
                    : finite ? "mismatch vs ggml-cpu swapped mul_mat"
                             : "non-finite f16_swapped output";
    cleanup();
    return row;
}

// Run before the staged cases so a direct ADD cannot rely on an existing scratch buffer.
D3d12SelftestRow run_bias_add_case(ggml_backend_t backend) {
    constexpr int width = 129;
    constexpr int columns = 2;
    D3d12SelftestRow row;
    row.type = "add_f32";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init(params), ggml_free);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!weights || !activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* bias = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    ggml_tensor* input = ggml_new_tensor_2d(activations.get(), GGML_TYPE_F32, width, columns);
    ggml_tensor* output = ggml_add(activations.get(), input, bias);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> bias_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), &kWeightsBuft),
        ggml_backend_buffer_free);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!bias_buffer || !host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    float bias_values[width], input_values[width * columns], expected[width * columns];
    for (int i = 0; i < width; ++i)
        bias_values[i] = static_cast<float>(i - 64) * 0.25f;
    for (int i = 0; i < width * columns; ++i) {
        input_values[i] = static_cast<float>(i - width) * 0.125f;
        expected[i] = input_values[i] + bias_values[i % width];
    }
    ggml_backend_tensor_set(bias, bias_values, 0, sizeof(bias_values));
    ggml_backend_tensor_set(input, input_values, 0, sizeof(input_values));
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("bias ADD");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[width * columns];
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    row.ok = std::memcmp(actual, expected, sizeof(expected)) == 0;
    if (!row.ok) {
        double max_diff = 0.0;
        double max_ref = 0.0;
        for (int i = 0; i < width * columns; ++i) {
            if (!std::isfinite(actual[i])) {
                max_diff = std::numeric_limits<double>::infinity();
                break;
            }
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
        row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
        row.error = "mismatch vs F32 reference";
    }
    return row;
}

// ROPE on the GPU against ggml-cpu's ggml_rope_ext (G2: NMSE <= 1e-7, the
// test-backend-ops bound). `staged` puts the activations in a plain CPU buffer so
// the backend copies them into xq; otherwise it reads the D3D12_Host buffer in
// place. n = head_dim, k = heads, ncols = tokens. Max |diff| and bit identity go
// in the note (the error column) whatever the verdict.
D3d12SelftestRow run_rope_case(ggml_backend_t backend, int mode, bool staged, int head_dim,
                               int heads, int tokens, int n_dims) {
    D3d12SelftestRow row;
    row.type = std::string(mode == kD3d12RopeModeNeox ? "rope_neox" : "rope_norm") +
               (staged ? "_staged" : "");
    row.n = head_dim;
    row.k = heads;
    row.ncols = tokens;
    const float freq_base = 1000000.0f, freq_scale = 1.0f, attn_factor = 1.0f;
    const std::size_t count = static_cast<std::size_t>(head_dim) * heads * tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_p = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_x || !ctx_p || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_3d(ctx_x, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx_p, GGML_TYPE_I32, tokens);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(
        ctx_x, staged ? ggml_backend_cpu_buffer_type() : &kHostBuft);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (pbuf)
            ggml_backend_buffer_free(pbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
    };
    if (!xbuf || !pbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(4242u + static_cast<unsigned>(mode * 17 + tokens));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> xf(count);
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::int32_t> pv(static_cast<std::size_t>(tokens));
    for (int i = 0; i < tokens; ++i)
        pv[static_cast<std::size_t>(i)] = 311 + 5 * i; // decode-like positions
    ggml_backend_tensor_set(x, xf.data(), 0, count * sizeof(float));
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(std::int32_t));

    ggml_tensor* y = ggml_rope_ext(ctx_g, x, pos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                   0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, count * sizeof(float));

    // Reference: the same ROPE on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size = count * sizeof(float) * 2 + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_3d(rc, GGML_TYPE_F32, head_dim, heads, tokens);
    ggml_tensor* rpos = ggml_new_tensor_1d(rc, GGML_TYPE_I32, tokens);
    std::memcpy(rx->data, xf.data(), count * sizeof(float));
    std::memcpy(rpos->data, pv.data(), pv.size() * sizeof(std::int32_t));
    ggml_tensor* ry = ggml_rope_ext(rc, rx, rpos, nullptr, n_dims, mode, 0, freq_base, freq_scale,
                                    0.0f, attn_factor, 32.0f, 1.0f);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double num = 0.0, den = 0.0, max_abs = 0.0;
    bool finite = ref_ok, identical = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            const double e = static_cast<double>(got[i]) - ref[i];
            num += e * e;
            den += static_cast<double>(ref[i]) * ref[i];
            max_abs = std::max(max_abs, std::fabs(e));
            identical = identical && std::memcmp(&got[i], &ref[i], sizeof(float)) == 0;
        }
    }
    ggml_free(rc);
    const double nmse = den > 0.0 ? num / den : num;
    row.rel_err = nmse; // NMSE for the rope rows
    row.ok = ref_ok && finite && nmse <= 1e-7;
    char note[96];
    std::snprintf(note, sizeof(note), "nmse=%.3g max_abs=%.3g bit_identical=%d", nmse, max_abs,
                  identical ? 1 : 0);
    row.error = !ref_ok ? "cpu reference failed" : !finite ? "non-finite rope output" : note;
    cleanup();
    return row;
}

// FLASH_ATTN F16 generic path (elem == 8; neither split-K, which needs
// N == 1, nor GQA-vec): a prefill shape dk=128, 32 Q heads /
// 8 KV heads, n_tokens = n_kv = 256, causal F16 mask. Row encoding mirrors
// run_rope_case: n = dk, k = n_head, ncols = n_tokens; the shape
// parameters come from the caller and n_kv == n_tokens always (the case
// contract). packed_gbs stays 0
// (there is no packed weight row); gpu_ms is the median of 5 timed computes.
// Reference: manual causal attention over the F16-rounded K/V the GPU reads,
// with the same max|diff| / max|ref| metric as run_case.
D3d12SelftestRow run_flash_attn_case(ggml_backend_t backend, int dk, int n_head, int n_head_kv,
                                     int n_tokens, const char* type) {
    const int n_kv = n_tokens;
    constexpr double kFlashAttnRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = type;
    row.n = dk;
    row.k = n_head;
    row.ncols = n_tokens;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dk)));
    const std::size_t q_count = static_cast<std::size_t>(dk) * n_tokens * n_head;
    const std::size_t kv_count = static_cast<std::size_t>(dk) * n_kv * n_head_kv;
    const std::size_t mask_count = static_cast<std::size_t>(n_kv) * n_tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_in || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* q = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, dk, n_tokens, n_head);
    ggml_tensor* k = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, dk, n_kv, n_head_kv);
    ggml_tensor* v = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, dk, n_kv, n_head_kv);
    ggml_tensor* mask = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_kv, n_tokens);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261211u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> qf(q_count);
    for (float& x : qf)
        x = uni(rng);
    std::vector<float> kf(kv_count), vf(kv_count);
    for (float& x : kf)
        x = uni(rng);
    for (float& x : vf)
        x = uni(rng);
    // The GPU reads F16 K/V; keep F32 copies of the rounded values.
    std::vector<ggml_fp16_t> kh(kv_count), vh(kv_count);
    for (std::size_t i = 0; i < kv_count; ++i) {
        kh[i] = ggml_fp32_to_fp16(kf[i]);
        kf[i] = ggml_fp16_to_fp32(kh[i]);
        vh[i] = ggml_fp32_to_fp16(vf[i]);
        vf[i] = ggml_fp16_to_fp32(vh[i]);
    }
    std::vector<ggml_fp16_t> mh(mask_count);
    for (int t = 0; t < n_tokens; ++t)
        for (int kv = 0; kv < n_kv; ++kv)
            mh[static_cast<std::size_t>(t) * n_kv + kv] =
                ggml_fp32_to_fp16(kv <= t ? 0.0f : -65504.0f);
    ggml_backend_tensor_set(q, qf.data(), 0, q_count * sizeof(float));
    ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, vh.data(), 0, vh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));

    ggml_tensor* y = ggml_flash_attn_ext(ctx_g, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    {
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: case %s dk=%d n_head=%d n_head_kv=%d n_tokens=%d "
                      "compute start\n",
                      type, dk, n_head, n_head_kv, n_tokens);
        log_output(msg);
    }
    ggml_status st = ggml_backend_graph_compute(backend, gf); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(q_count);
    ggml_backend_tensor_get(y, got.data(), 0, q_count * sizeof(float));

    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    std::vector<float> logits(static_cast<std::size_t>(n_kv));
    std::vector<float> probs(static_cast<std::size_t>(n_kv));
    for (int head = 0; head < n_head; ++head) {
        const int kv_head = head * n_head_kv / n_head;
        for (int t = 0; t < n_tokens; ++t) {
            const float* qp = qf.data() + (static_cast<std::size_t>(head) * n_tokens + t) * dk;
            double lmax = -std::numeric_limits<double>::infinity();
            for (int kv = 0; kv <= t; ++kv) {
                const float* kp = kf.data() + (static_cast<std::size_t>(kv_head) * n_kv + kv) * dk;
                double dot = 0.0;
                for (int d = 0; d < dk; ++d)
                    dot += static_cast<double>(qp[d]) * kp[d];
                logits[static_cast<std::size_t>(kv)] = static_cast<float>(dot) * scale;
                lmax = std::max(lmax, static_cast<double>(logits[static_cast<std::size_t>(kv)]));
            }
            double lsum = 0.0;
            for (int kv = 0; kv <= t; ++kv) {
                probs[static_cast<std::size_t>(kv)] = static_cast<float>(
                    std::exp(static_cast<double>(logits[static_cast<std::size_t>(kv)]) - lmax));
                lsum += probs[static_cast<std::size_t>(kv)];
            }
            for (int d = 0; d < dk; ++d) {
                double ref = 0.0;
                for (int kv = 0; kv <= t; ++kv) {
                    const float* vp =
                        vf.data() + (static_cast<std::size_t>(kv_head) * n_kv + kv) * dk;
                    ref += static_cast<double>(probs[static_cast<std::size_t>(kv)]) * vp[d];
                }
                ref /= lsum;
                const double g = got[(static_cast<std::size_t>(t) * n_head + head) * dk + d];
                if (!std::isfinite(ref) || !std::isfinite(g))
                    finite = false;
                max_ref = std::max(max_ref, std::fabs(ref));
                max_diff = std::max(max_diff, std::fabs(ref - g));
            }
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= kFlashAttnRelTol;
    if (!row.ok)
        row.error = finite ? "mismatch vs manual causal flash_attn reference"
                           : "non-finite flash_attn output";
    cleanup();
    return row;
}

// dk=256 decode FLASH_ATTN (N == 1, 8 Q / 2 KV heads, n_kv with a valid
// prefix n_valid and -inf padding after it): reference is a manual F16-rounded
// softmax pass over the valid prefix; tolerance 1e-4.
D3d12SelftestRow run_flash_attn_d256_decode_case(ggml_backend_t backend, int n_kv, int n_valid,
                                                 const char* type) {
    constexpr int dk = 256, n_head = 8, n_head_kv = 2;
    constexpr double kFlashAttnRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = type;
    row.n = dk;
    row.k = n_head;
    row.ncols = n_kv;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dk)));
    const std::size_t q_count = static_cast<std::size_t>(dk) * n_head;
    const std::size_t kv_count = static_cast<std::size_t>(dk) * n_kv * n_head_kv;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_in || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* q = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, dk, 1, n_head);
    ggml_tensor* k = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, dk, n_kv, n_head_kv);
    ggml_tensor* v = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, dk, n_kv, n_head_kv);
    ggml_tensor* mask = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_kv, 1);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261215u + static_cast<unsigned>(n_valid));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> qf(q_count);
    for (float& x : qf)
        x = uni(rng);
    std::vector<float> kf(kv_count), vf(kv_count);
    for (float& x : kf)
        x = uni(rng);
    for (float& x : vf)
        x = uni(rng);
    std::vector<ggml_fp16_t> kh(kv_count), vh(kv_count);
    for (std::size_t i = 0; i < kv_count; ++i) {
        kh[i] = ggml_fp32_to_fp16(kf[i]);
        kf[i] = ggml_fp16_to_fp32(kh[i]);
        vh[i] = ggml_fp32_to_fp16(vf[i]);
        vf[i] = ggml_fp16_to_fp32(vh[i]);
    }
    std::vector<ggml_fp16_t> mh(static_cast<std::size_t>(n_kv));
    for (int kv = 0; kv < n_kv; ++kv)
        mh[static_cast<std::size_t>(kv)] = ggml_fp32_to_fp16(kv < n_valid ? 0.0f : -65504.0f);
    ggml_backend_tensor_set(q, qf.data(), 0, q_count * sizeof(float));
    ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, vh.data(), 0, vh.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));

    ggml_tensor* y = ggml_flash_attn_ext(ctx_g, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    {
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: case %s dk=%d n_head=%d n_head_kv=%d n_kv=%d valid=%d "
                      "compute start\n",
                      type, dk, n_head, n_head_kv, n_kv, n_valid);
        log_output(msg);
    }
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(q_count);
    ggml_backend_tensor_get(y, got.data(), 0, q_count * sizeof(float));

    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    for (int head = 0; head < n_head; ++head) {
        const int kv_head = head * n_head_kv / n_head;
        const float* qp = qf.data() + static_cast<std::size_t>(head) * dk;
        std::vector<double> logits(static_cast<std::size_t>(n_valid));
        double lmax = -std::numeric_limits<double>::infinity();
        for (int kv = 0; kv < n_valid; ++kv) {
            const float* kp = kf.data() + (static_cast<std::size_t>(kv_head) * n_kv + kv) * dk;
            double dot = 0.0;
            for (int d = 0; d < dk; ++d)
                dot += static_cast<double>(qp[d]) * kp[d];
            logits[static_cast<std::size_t>(kv)] = static_cast<double>(dot) * scale;
            lmax = std::max(lmax, logits[static_cast<std::size_t>(kv)]);
        }
        double lsum = 0.0;
        for (int kv = 0; kv < n_valid; ++kv)
            lsum += std::exp(logits[static_cast<std::size_t>(kv)] - lmax);
        for (int d = 0; d < dk; ++d) {
            double ref = 0.0;
            for (int kv = 0; kv < n_valid; ++kv) {
                const float* vp =
                    vf.data() + (static_cast<std::size_t>(kv_head) * n_kv + kv) * dk;
                ref += std::exp(logits[static_cast<std::size_t>(kv)] - lmax) * vp[d];
            }
            ref /= lsum;
            const double g = got[static_cast<std::size_t>(head) * dk + d];
            if (!std::isfinite(ref) || !std::isfinite(g))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(ref));
            max_diff = std::max(max_diff, std::fabs(ref - g));
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= kFlashAttnRelTol;
    if (!row.ok)
        row.error = finite ? "mismatch vs manual decode flash_attn reference"
                           : "non-finite decode flash_attn output";
    cleanup();
    return row;
}

// Tower FLASH_ATTN (d=64, H=12, T=1024, bidirectional; the qwen3vl shape):
// the graph permutes F32 Q/K/V to [dk, n_tokens, n_head], casts K/V to F16
// and runs ggml_flash_attn_ext with no mask, as clip.cpp build_attn does
// with the tower FA knob on. Reference is a manual full-attention pass in
// double over the F16-rounded K/V the kernels read (the flash_attn-case
// convention), tolerance 1e-4 on max|diff|/max|ref|; the same pass over
// the unrounded F32 K/V is reported in the error note so the F16 rounding
// cost stays visible. The double reference is ~3.2 GOPS on the host.
D3d12SelftestRow run_flash_attn_tower_case(ggml_backend_t backend) {
    constexpr int dk = 64, n_head = 12, n_tokens = 1024, n_kv = 1024;
    constexpr double kFlashAttnTowerRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = "flash_attn_tower";
    row.n = dk;
    row.k = n_head;
    row.ncols = n_tokens;
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dk)));
    const std::size_t count = static_cast<std::size_t>(dk) * n_head * n_tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_in || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        return row;
    }
    // Base tensors are [dk, n_head, n_tokens]; the graph permutes them to
    // the FA layout [dk, n_tokens, n_head], exercising the strided cast.
    ggml_tensor* q = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, dk, n_head, n_tokens);
    ggml_tensor* k = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, dk, n_head, n_tokens);
    ggml_tensor* v = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, dk, n_head, n_tokens);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> qf(count), kf(count), vf(count);
    for (float& x : qf)
        x = uni(rng);
    for (float& x : kf)
        x = uni(rng);
    for (float& x : vf)
        x = uni(rng);
    // F16-rounded copies for the reference (the GPU reads rounded K/V).
    std::vector<float> kr = kf, vr = vf;
    for (std::size_t i = 0; i < count; ++i) {
        kr[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(kf[i]));
        vr[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(vf[i]));
    }
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));
    ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * sizeof(float));
    ggml_backend_tensor_set(v, vf.data(), 0, vf.size() * sizeof(float));

    ggml_tensor* qp = ggml_permute(ctx_g, q, 0, 2, 1, 3);
    ggml_tensor* kp = ggml_permute(ctx_g, k, 0, 2, 1, 3);
    ggml_tensor* vp = ggml_permute(ctx_g, v, 0, 2, 1, 3);
    ggml_tensor* kc = ggml_cast(ctx_g, kp, GGML_TYPE_F16);
    ggml_tensor* vc = ggml_cast(ctx_g, vp, GGML_TYPE_F16);
    ggml_tensor* y = ggml_flash_attn_ext(ctx_g, qp, kc, vc, nullptr, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    log_output("[xllama] d3d12be: case flash_attn_tower dk=64 n_head=12 "
               "n_tokens=1024 compute start\n");
    ggml_status st = ggml_backend_graph_compute(backend, gf); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, qf.size() * sizeof(float));

    double max_ref_r = 0.0, max_diff_r = 0.0, max_ref_f = 0.0, max_diff_f = 0.0;
    bool finite = true;
    std::vector<double> lr(n_kv), lf(n_kv), pr(n_kv), pf(n_kv);
    // Reference indexing follows the BASE tensor layout [dk, n_head, n_tokens]:
    // element (d, head, tok) sits at (tok*n_head + head)*dk + d. (Indexing it
    // head-major like the [dk, n_tokens, n_head] base of run_flash_attn_case
    // compared against transposed Q/K/V and reported rel ~1.41 while the
    // kernel and the real tower were correct.)
    for (int head = 0; head < n_head; ++head) {
        for (int t = 0; t < n_tokens; ++t) {
            const float* qp_ref = qf.data() + (static_cast<std::size_t>(t) * n_head + head) * dk;
            double lmax_r = -std::numeric_limits<double>::infinity();
            double lmax_f = -std::numeric_limits<double>::infinity();
            for (int kv = 0; kv < n_kv; ++kv) {
                const float* krp = kr.data() + (static_cast<std::size_t>(kv) * n_head + head) * dk;
                const float* kfp = kf.data() + (static_cast<std::size_t>(kv) * n_head + head) * dk;
                double dot_r = 0.0, dot_f = 0.0;
                for (int d = 0; d < dk; ++d) {
                    dot_r += static_cast<double>(qp_ref[d]) * krp[d];
                    dot_f += static_cast<double>(qp_ref[d]) * kfp[d];
                }
                lr[kv] = dot_r * scale;
                lf[kv] = dot_f * scale;
                lmax_r = std::max(lmax_r, lr[kv]);
                lmax_f = std::max(lmax_f, lf[kv]);
            }
            double sum_r = 0.0, sum_f = 0.0;
            for (int kv = 0; kv < n_kv; ++kv) {
                pr[kv] = std::exp(lr[kv] - lmax_r);
                pf[kv] = std::exp(lf[kv] - lmax_f);
                sum_r += pr[kv];
                sum_f += pf[kv];
            }
            for (int d = 0; d < dk; ++d) {
                double ref_r = 0.0, ref_f = 0.0;
                for (int kv = 0; kv < n_kv; ++kv) {
                    const std::size_t base =
                        (static_cast<std::size_t>(kv) * n_head + head) * dk + d;
                    ref_r += pr[kv] * vr[base];
                    ref_f += pf[kv] * vf[base];
                }
                ref_r /= sum_r;
                ref_f /= sum_f;
                const double g = got[(static_cast<std::size_t>(t) * n_head + head) * dk + d];
                if (!std::isfinite(ref_r) || !std::isfinite(g))
                    finite = false;
                max_ref_r = std::max(max_ref_r, std::fabs(ref_r));
                max_diff_r = std::max(max_diff_r, std::fabs(ref_r - g));
                max_ref_f = std::max(max_ref_f, std::fabs(ref_f));
                max_diff_f = std::max(max_diff_f, std::fabs(ref_f - g));
            }
        }
    }
    const double rel_r = max_ref_r > 0.0 ? max_diff_r / max_ref_r : max_diff_r;
    const double rel_f = max_ref_f > 0.0 ? max_diff_f / max_ref_f : max_diff_f;
    row.rel_err = rel_r;
    row.ok = finite && rel_r <= kFlashAttnTowerRelTol;
    if (!row.ok) {
        char note[160];
        std::snprintf(note, sizeof(note), "rel_f16=%.3g rel_f32=%.3g", rel_r, rel_f);
        row.error = finite ? note : "non-finite flash_attn_tower output";
    }
    cleanup();
    return row;
}

// GDN prefill case (elem 21): model dims S=128, Hv=Hk=16, T=256, scalar gate.
// Reference is the sequential recurrence of the CPU implementation
// (ggml-cpu ops.cpp) in double, including the final state. The kernel
// updates the state tensor in place, so the timed runs reset it from the
// initial host copy before every compute (the graph itself is stateless).
D3d12SelftestRow run_gdn_prefill_case(ggml_backend_t backend) {
    constexpr int S = 128, H = 16, T = 256;
    // Same order as the flash_attn case tolerance: the reassociation over
    // 256 decay steps is looser than the matmul gate (1e-5).
    constexpr double kGdnPrefillRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = "gdn_prefill";
    row.n = S;
    row.k = H;
    row.ncols = T;
    const std::size_t qkv_count = static_cast<std::size_t>(S) * H * T;
    const std::size_t gate_count = static_cast<std::size_t>(H) * T;
    const std::size_t state_count = static_cast<std::size_t>(S) * S * H;
    const std::size_t attn_count = qkv_count;
    const std::size_t total_count = attn_count + state_count;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_in || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* q = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor* k = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor* v = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor* g = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, T, 1);
    ggml_tensor* beta = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, T, 1);
    ggml_tensor* state = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, S, H, 1);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261213u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> qf(qkv_count), kf(qkv_count), vf(qkv_count), state0(state_count);
    for (float& x : qf)
        x = uni(rng);
    for (float& x : kf)
        x = uni(rng);
    for (float& x : vf)
        x = uni(rng);
    for (float& x : state0)
        x = 0.25f * uni(rng);
    // Stable regime: unscaled U(-1,1) keys have ||k||^2 ~= 42.7 at S=128, so
    // with beta up to 0.95 the delta recurrence amplifies by roughly
    // |1 - beta*||k||^2| per token and FP32 overflows well before T=256 (the
    // FP64 reference ends near 1e59; host simulation of the chunkwise form
    // matches). Scale keys to ||k||^2 ~= 1/3, as normalized projections do.
    const float kscale = 1.0f / std::sqrt(static_cast<float>(S));
    for (float& x : kf)
        x *= kscale;
    std::vector<float> gf(gate_count), bf(gate_count);
    for (float& x : gf)
        x = 0.04f * uni(rng) - 0.04f; // exp(g) in (0.92, 1)
    for (float& x : bf)
        x = 0.05f + 0.45f * (uni(rng) + 1.0f); // beta in (0.05, 0.95)
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));
    ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * sizeof(float));
    ggml_backend_tensor_set(v, vf.data(), 0, vf.size() * sizeof(float));
    ggml_backend_tensor_set(g, gf.data(), 0, gf.size() * sizeof(float));
    ggml_backend_tensor_set(beta, bf.data(), 0, bf.size() * sizeof(float));
    ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));

    ggml_tensor* y = ggml_gated_delta_net(ctx_g, q, k, v, g, beta, state, 1);
    ggml_cgraph* gf_graph = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf_graph, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf_graph)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    const auto reset_state = [&] {
        ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));
    };
    log_output("[xllama] d3d12be: case gdn_prefill S=128 H=16 T=256 compute start\n");
    ggml_status st = ggml_backend_graph_compute(backend, gf_graph); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        reset_state();
        st = ggml_backend_graph_compute(backend, gf_graph);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(total_count);
    ggml_backend_tensor_get(y, got.data(), 0, total_count * sizeof(float));

    // Sequential CPU recurrence in double, stored-transposed state layout.
    const double scale = 1.0 / std::sqrt(static_cast<double>(S));
    std::vector<double> ref_attn(qkv_count), ref_state(state_count);
    std::vector<double> m(static_cast<std::size_t>(S) * S), delta(S);
    for (int head = 0; head < H; ++head) {
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < S; ++i)
                m[static_cast<std::size_t>(j) * S + i] =
                    state0[(static_cast<std::size_t>(head) * S + j) * S + i];
        for (int t = 0; t < T; ++t) {
            const double gamma =
                std::exp(static_cast<double>(gf[static_cast<std::size_t>(t) * H + head]));
            const double b = bf[static_cast<std::size_t>(t) * H + head];
            const float* kp = kf.data() + (static_cast<std::size_t>(t) * H + head) * S;
            const float* vp = vf.data() + (static_cast<std::size_t>(t) * H + head) * S;
            const float* qp = qf.data() + (static_cast<std::size_t>(t) * H + head) * S;
            for (double& x : m)
                x *= gamma;
            for (int j = 0; j < S; ++j) {
                double dot = 0.0;
                for (int i = 0; i < S; ++i)
                    dot += m[static_cast<std::size_t>(j) * S + i] * kp[i];
                delta[j] = b * (static_cast<double>(vp[j]) - dot);
            }
            for (int j = 0; j < S; ++j)
                for (int i = 0; i < S; ++i)
                    m[static_cast<std::size_t>(j) * S + i] += delta[j] * kp[i];
            for (int j = 0; j < S; ++j) {
                double dot = 0.0;
                for (int i = 0; i < S; ++i)
                    dot += m[static_cast<std::size_t>(j) * S + i] * qp[i];
                ref_attn[(static_cast<std::size_t>(t) * H + head) * S + j] = dot * scale;
            }
        }
        for (int j = 0; j < S; ++j)
            for (int i = 0; i < S; ++i)
                ref_state[(static_cast<std::size_t>(head) * S + j) * S + i] =
                    m[static_cast<std::size_t>(j) * S + i];
    }
    // Separate attn/state errors and ref/got finiteness, and log the first
    // bad index of each half (attn linear in t*H*S + head*S + j).
    double max_ref_a = 0.0, max_diff_a = 0.0, max_ref_s = 0.0, max_diff_s = 0.0;
    bool ref_finite = true, got_finite = true;
    long first_bad_a = -1, first_bad_s = -1;
    for (std::size_t i = 0; i < qkv_count; ++i) {
        const double gv = got[i];
        if (!std::isfinite(ref_attn[i]))
            ref_finite = false;
        if (!std::isfinite(gv))
            got_finite = false;
        if (first_bad_a < 0 && (!std::isfinite(gv) || std::fabs(ref_attn[i] - gv) >
                                                          1e-3 * (1.0 + std::fabs(ref_attn[i]))))
            first_bad_a = static_cast<long>(i);
        max_ref_a = std::max(max_ref_a, std::fabs(ref_attn[i]));
        max_diff_a = std::max(max_diff_a, std::fabs(ref_attn[i] - gv));
    }
    for (std::size_t i = 0; i < state_count; ++i) {
        const double gv = got[attn_count + i];
        if (!std::isfinite(ref_state[i]))
            ref_finite = false;
        if (!std::isfinite(gv))
            got_finite = false;
        if (first_bad_s < 0 && (!std::isfinite(gv) || std::fabs(ref_state[i] - gv) >
                                                          1e-3 * (1.0 + std::fabs(ref_state[i]))))
            first_bad_s = static_cast<long>(i);
        max_ref_s = std::max(max_ref_s, std::fabs(ref_state[i]));
        max_diff_s = std::max(max_diff_s, std::fabs(ref_state[i] - gv));
    }
    const double rel_a = max_ref_a > 0.0 ? max_diff_a / max_ref_a : max_diff_a;
    const double rel_s = max_ref_s > 0.0 ? max_diff_s / max_ref_s : max_diff_s;
    row.rel_err = std::max(rel_a, rel_s);
    row.ok = ref_finite && got_finite && row.rel_err <= kGdnPrefillRelTol;
    {
        char msg[384];
        std::snprintf(msg, sizeof(msg),
                      "gdn_prefill diag: rel_a=%.3g rel_s=%.3g ref_finite=%d got_finite=%d "
                      "refmax_a=%.3g refmax_s=%.3g first_bad_a=%ld first_bad_s=%ld",
                      rel_a, rel_s, static_cast<int>(ref_finite), static_cast<int>(got_finite),
                      max_ref_a, max_ref_s, first_bad_a, first_bad_s);
        log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    }
    if (!row.ok)
        row.error = !ref_finite   ? "reference non-finite (unstable test regime)"
                    : !got_finite ? "non-finite gdn_prefill output"
                                  : "mismatch vs sequential CPU gated_delta_net reference";
    cleanup();
    return row;
}

// Sequential CPU recurrence in double over contiguous [S, H, T, B] inputs
// (flat index ((b * T + t) * H + head) * S + i, gate ((b * T + t) * H + head))
// and the stored-transposed state [S, S, H, B] (flat ((b * H + head) * S + j) *
// S + i holds math S[i][j] at stored row j). Shared by the gdn_decode cases
// below; the prefill case above keeps its own inline copy.
void gdn_sequential_reference(int S, int H, int T, int B, const float* qf, const float* kf,
                              const float* vf, const float* gf, const float* bf,
                              const float* state0, std::vector<double>* ref_scores,
                              std::vector<double>* ref_state) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(S));
    if (ref_scores)
        ref_scores->assign(static_cast<std::size_t>(S) * H * T * B, 0.0);
    ref_state->assign(static_cast<std::size_t>(S) * S * H * B, 0.0);
    std::vector<double> m(static_cast<std::size_t>(S) * S), delta(S);
    for (int b = 0; b < B; ++b) {
        for (int head = 0; head < H; ++head) {
            const std::size_t state_slice =
                (static_cast<std::size_t>(b) * H + head) * static_cast<std::size_t>(S) * S;
            for (int j = 0; j < S; ++j)
                for (int i = 0; i < S; ++i)
                    m[static_cast<std::size_t>(j) * S + i] =
                        state0[state_slice + static_cast<std::size_t>(j) * S + i];
            for (int t = 0; t < T; ++t) {
                const std::size_t base = ((static_cast<std::size_t>(b) * T + t) * H + head) *
                                         static_cast<std::size_t>(S);
                const std::size_t gb = (static_cast<std::size_t>(b) * T + t) * H + head;
                const double gamma = std::exp(static_cast<double>(gf[gb]));
                const double beta = static_cast<double>(bf[gb]);
                const float* kp = kf + base;
                const float* vp = vf + base;
                const float* qp = qf + base;
                for (double& x : m)
                    x *= gamma;
                for (int j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < S; ++i)
                        dot += m[static_cast<std::size_t>(j) * S + i] * kp[i];
                    delta[j] = beta * (static_cast<double>(vp[j]) - dot);
                }
                for (int j = 0; j < S; ++j)
                    for (int i = 0; i < S; ++i)
                        m[static_cast<std::size_t>(j) * S + i] += delta[j] * kp[i];
                for (int j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < S; ++i)
                        dot += m[static_cast<std::size_t>(j) * S + i] * qp[i];
                    if (ref_scores)
                        (*ref_scores)[base + j] = dot * scale;
                }
            }
            for (int j = 0; j < S; ++j)
                for (int i = 0; i < S; ++i)
                    (*ref_state)[state_slice + static_cast<std::size_t>(j) * S + i] =
                        m[static_cast<std::size_t>(j) * S + i];
        }
    }
}

// rel = max|ref - got| / max|ref| over one segment; also reports finiteness
// and the first index past 1e-3 * (1 + |ref|), segment-relative.
double gdn_compare_segment(const double* ref, const float* got, std::size_t count, bool* finite,
                           long* first_bad) {
    double max_ref = 0.0, max_diff = 0.0;
    *finite = true;
    *first_bad = -1;
    for (std::size_t i = 0; i < count; ++i) {
        const double gv = static_cast<double>(got[i]);
        if (!std::isfinite(ref[i]) || !std::isfinite(gv))
            *finite = false;
        if (*first_bad < 0 &&
            (!std::isfinite(gv) || std::fabs(ref[i] - gv) > 1e-3 * (1.0 + std::fabs(ref[i]))))
            *first_bad = static_cast<long>(i);
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        max_diff = std::max(max_diff, std::fabs(ref[i] - gv));
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

// GDN decode case (elem 21, v2 chunkwise at clen == 1): model dims S=128,
// Hv=Hk=16, T=1, K=1, scalar gate. Same stable regime as the prefill case
// (keys scaled by 1/sqrt(S), g in (-0.04, 0), beta in (0.05, 0.95)); the
// reference is the single sequential double step, comparing the scores and
// the dst snapshot slot 0 (the transposed final state) separately. B=1 is
// the production decode shape; B=2 runs a distinct state per sequence so a
// hard-coded seq offset cannot pass. The kernel updates the state in
// place, so the timed runs reset it from the initial host copy (as the
// prefill case does); the last timed run's output is compared.
D3d12SelftestRow run_gdn_decode_case(ggml_backend_t backend, int B) {
    constexpr int S = 128, H = 16, T = 1;
    constexpr double kGdnDecodeRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = B == 1 ? "gdn_decode" : "gdn_decode_b2";
    row.n = S;
    row.k = H;
    row.ncols = T;
    const std::size_t qkv_count = static_cast<std::size_t>(S) * H * T * B;
    const std::size_t gate_count = static_cast<std::size_t>(H) * T * B;
    const std::size_t state_count = static_cast<std::size_t>(S) * S * H * B;
    const std::size_t total_count = qkv_count + state_count;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_in || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* q = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
    ggml_tensor* k = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
    ggml_tensor* v = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
    ggml_tensor* g = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, T, B);
    ggml_tensor* beta = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, T, B);
    ggml_tensor* state = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, S, H, B);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261214u + static_cast<unsigned>(B));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> qf(qkv_count), kf(qkv_count), vf(qkv_count), state0(state_count);
    for (float& x : qf)
        x = uni(rng);
    for (float& x : kf)
        x = uni(rng);
    for (float& x : vf)
        x = uni(rng);
    for (float& x : state0)
        x = 0.25f * uni(rng);
    const float kscale = 1.0f / std::sqrt(static_cast<float>(S));
    for (float& x : kf)
        x *= kscale;
    std::vector<float> gf(gate_count), bf(gate_count);
    for (float& x : gf)
        x = 0.04f * uni(rng) - 0.04f; // exp(g) in (0.92, 1)
    for (float& x : bf)
        x = 0.05f + 0.45f * (uni(rng) + 1.0f); // beta in (0.05, 0.95)
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * sizeof(float));
    ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * sizeof(float));
    ggml_backend_tensor_set(v, vf.data(), 0, vf.size() * sizeof(float));
    ggml_backend_tensor_set(g, gf.data(), 0, gf.size() * sizeof(float));
    ggml_backend_tensor_set(beta, bf.data(), 0, bf.size() * sizeof(float));
    ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));

    ggml_tensor* y = ggml_gated_delta_net(ctx_g, q, k, v, g, beta, state, 1);
    ggml_cgraph* gf_graph = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf_graph, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf_graph)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    const auto reset_state = [&] {
        ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));
    };
    {
        char msg[128];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: case %s S=128 H=16 T=1 B=%d compute start\n",
                      row.type.c_str(), B);
        log_output(msg);
    }
    ggml_status st = ggml_backend_graph_compute(backend, gf_graph); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        reset_state();
        st = ggml_backend_graph_compute(backend, gf_graph);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(total_count);
    ggml_backend_tensor_get(y, got.data(), 0, total_count * sizeof(float));

    std::vector<double> ref_scores, ref_state;
    gdn_sequential_reference(S, H, T, B, qf.data(), kf.data(), vf.data(), gf.data(), bf.data(),
                             state0.data(), &ref_scores, &ref_state);
    bool finite_a = true, finite_s = true;
    long first_bad_a = -1, first_bad_s = -1;
    const double rel_a =
        gdn_compare_segment(ref_scores.data(), got.data(), qkv_count, &finite_a, &first_bad_a);
    const double rel_s = gdn_compare_segment(ref_state.data(), got.data() + qkv_count, state_count,
                                             &finite_s, &first_bad_s);
    row.rel_err = std::max(rel_a, rel_s);
    row.ok = finite_a && finite_s && row.rel_err <= kGdnDecodeRelTol;
    {
        char msg[384];
        std::snprintf(msg, sizeof(msg),
                      "%s diag: rel_a=%.3g rel_s=%.3g first_bad_a=%ld first_bad_s=%ld B=%d",
                      row.type.c_str(), rel_a, rel_s, first_bad_a, first_bad_s, B);
        log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    }
    if (!row.ok)
        row.error = !finite_a || !finite_s ? "non-finite gdn_decode output or reference"
                                           : "mismatch vs sequential CPU gated_delta_net reference";
    cleanup();
    return row;
}

// GDN chaining case (elem 21): a T=256 prefill graph (v2) followed by 8
// single-token decode graphs over the SAME state tensor, vs the sequential
// double reference over all 264 steps. This is the prefill -> decode state
// layout compatibility gate: the state the chunkwise prefill leaves in
// place must be exactly what the T=1 steps read (and vice versa for the
// next ubatch). Scores of both phases and both snapshots (after prefill
// and after the last decode step) are compared; ncols encodes the total
// chronological step count (256 + 8). gpu_ms is the median total chain
// time (9 graph computes summed per run).
D3d12SelftestRow run_gdn_decode_chain_case(ggml_backend_t backend) {
    constexpr int S = 128, H = 16, TP = 256, TSTEP = 8;
    constexpr int TTOT = TP + TSTEP;
    constexpr double kGdnDecodeChainRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = "gdn_decode_chain";
    row.n = S;
    row.k = H;
    row.ncols = TTOT;
    const std::size_t step_count = static_cast<std::size_t>(S) * H;
    const std::size_t gate_step = static_cast<std::size_t>(H);
    const std::size_t attn_pref = step_count * TP;
    const std::size_t attn_tot = step_count * TTOT;
    const std::size_t state_count = static_cast<std::size_t>(S) * S * H;
    const std::size_t total_pref = attn_pref + state_count;
    const std::size_t total_dec = step_count + state_count;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_gp = ggml_init(ip);
    ggml_context* ctx_gd = ggml_init(ip);
    if (!ctx_in || !ctx_gp || !ctx_gd) {
        row.error = "context allocation failed";
        ggml_free(ctx_gd);
        ggml_free(ctx_gp);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* qp = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, TP, 1);
    ggml_tensor* kp = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, TP, 1);
    ggml_tensor* vp = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, TP, 1);
    ggml_tensor* gp = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, TP, 1);
    ggml_tensor* bp = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, TP, 1);
    ggml_tensor* qd = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, 1, 1);
    ggml_tensor* kd = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, 1, 1);
    ggml_tensor* vd = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, 1, 1);
    ggml_tensor* gd = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, 1, 1);
    ggml_tensor* bd = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H, 1, 1);
    ggml_tensor* state = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, S, H, 1);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t gallocp = nullptr;
    ggml_gallocr_t gallocd = nullptr;
    auto cleanup = [&] {
        if (gallocd)
            ggml_gallocr_free(gallocd);
        if (gallocp)
            ggml_gallocr_free(gallocp);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_gd);
        ggml_free(ctx_gp);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    // One host stream of TTOT steps in (t * H + head) * S layout: the first
    // TP steps are the prefill tensor, each later step is staged into the
    // shared T=1 decode tensors before its compute.
    std::mt19937 rng(20261215u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> q_all(attn_tot), k_all(attn_tot), v_all(attn_tot), state0(state_count);
    for (float& x : q_all)
        x = uni(rng);
    for (float& x : k_all)
        x = uni(rng);
    for (float& x : v_all)
        x = uni(rng);
    for (float& x : state0)
        x = 0.25f * uni(rng);
    const float kscale = 1.0f / std::sqrt(static_cast<float>(S));
    for (float& x : k_all)
        x *= kscale;
    std::vector<float> g_all(gate_step * TTOT), b_all(gate_step * TTOT);
    for (float& x : g_all)
        x = 0.04f * uni(rng) - 0.04f;
    for (float& x : b_all)
        x = 0.05f + 0.45f * (uni(rng) + 1.0f);
    ggml_backend_tensor_set(qp, q_all.data(), 0, attn_pref * sizeof(float));
    ggml_backend_tensor_set(kp, k_all.data(), 0, attn_pref * sizeof(float));
    ggml_backend_tensor_set(vp, v_all.data(), 0, attn_pref * sizeof(float));
    ggml_backend_tensor_set(gp, g_all.data(), 0, gate_step * TP * sizeof(float));
    ggml_backend_tensor_set(bp, b_all.data(), 0, gate_step * TP * sizeof(float));
    ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));

    ggml_tensor* yp = ggml_gated_delta_net(ctx_gp, qp, kp, vp, gp, bp, state, 1);
    ggml_cgraph* graphp = ggml_new_graph(ctx_gp);
    ggml_build_forward_expand(graphp, yp);
    ggml_tensor* yd = ggml_gated_delta_net(ctx_gd, qd, kd, vd, gd, bd, state, 1);
    ggml_cgraph* graphd = ggml_new_graph(ctx_gd);
    ggml_build_forward_expand(graphd, yd);
    gallocp = ggml_gallocr_new(&kHostBuft);
    gallocd = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(gallocp, graphp) || !ggml_gallocr_alloc_graph(gallocd, graphd)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    const auto reset_state = [&] {
        ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));
    };
    std::vector<float> got_scores(attn_tot), got_snap_pref(state_count),
        got_snap_final(state_count);
    const auto run_chain = [&](bool capture, double* ms_out) {
        reset_state();
        double total_ms = 0.0;
        if (ggml_backend_graph_compute(backend, graphp) != GGML_STATUS_SUCCESS)
            return false;
        total_ms += gpu().last_gpu_ms;
        if (capture) {
            std::vector<float> buf(total_pref);
            ggml_backend_tensor_get(yp, buf.data(), 0, total_pref * sizeof(float));
            std::memcpy(got_scores.data(), buf.data(), attn_pref * sizeof(float));
            std::memcpy(got_snap_pref.data(), buf.data() + attn_pref, state_count * sizeof(float));
        }
        for (int s = 0; s < TSTEP; ++s) {
            const std::size_t off = static_cast<std::size_t>(TP + s) * step_count;
            const std::size_t goff = static_cast<std::size_t>(TP + s) * gate_step;
            ggml_backend_tensor_set(qd, q_all.data() + off, 0, step_count * sizeof(float));
            ggml_backend_tensor_set(kd, k_all.data() + off, 0, step_count * sizeof(float));
            ggml_backend_tensor_set(vd, v_all.data() + off, 0, step_count * sizeof(float));
            ggml_backend_tensor_set(gd, g_all.data() + goff, 0, gate_step * sizeof(float));
            ggml_backend_tensor_set(bd, b_all.data() + goff, 0, gate_step * sizeof(float));
            if (ggml_backend_graph_compute(backend, graphd) != GGML_STATUS_SUCCESS)
                return false;
            total_ms += gpu().last_gpu_ms;
            if (capture) {
                std::vector<float> buf(total_dec);
                ggml_backend_tensor_get(yd, buf.data(), 0, total_dec * sizeof(float));
                std::memcpy(got_scores.data() + off, buf.data(), step_count * sizeof(float));
                std::memcpy(got_snap_final.data(), buf.data() + step_count,
                            state_count * sizeof(float));
            }
        }
        *ms_out = total_ms;
        return true;
    };
    log_output("[xllama] d3d12be: case gdn_decode_chain S=128 H=16 T=256+8 compute start\n");
    double warm_ms = 0.0;
    const bool warm_ok = run_chain(false, &warm_ms); // warm-up
    (void)warm_ms;
    std::vector<double> ms;
    bool ok_chain = warm_ok;
    for (int i = 0; i < kSelftestTimedRuns && ok_chain; ++i) {
        double run_ms = 0.0;
        ok_chain = run_chain(true, &run_ms);
        if (ok_chain)
            ms.push_back(run_ms);
    }
    row.d3d12_ran = ok_chain;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];

    std::vector<double> ref_scores, ref_state_tot, ref_state_pref;
    gdn_sequential_reference(S, H, TTOT, 1, q_all.data(), k_all.data(), v_all.data(), g_all.data(),
                             b_all.data(), state0.data(), &ref_scores, &ref_state_tot);
    gdn_sequential_reference(S, H, TP, 1, q_all.data(), k_all.data(), v_all.data(), g_all.data(),
                             b_all.data(), state0.data(), nullptr, &ref_state_pref);
    bool fin_p = true, fin_d = true, fin_sp = true, fin_sf = true;
    long bad_p = -1, bad_d = -1, bad_sp = -1, bad_sf = -1;
    const double rel_p =
        gdn_compare_segment(ref_scores.data(), got_scores.data(), attn_pref, &fin_p, &bad_p);
    const double rel_d =
        gdn_compare_segment(ref_scores.data() + attn_pref, got_scores.data() + attn_pref,
                            attn_tot - attn_pref, &fin_d, &bad_d);
    const double rel_sp = gdn_compare_segment(ref_state_pref.data(), got_snap_pref.data(),
                                              state_count, &fin_sp, &bad_sp);
    const double rel_sf = gdn_compare_segment(ref_state_tot.data(), got_snap_final.data(),
                                              state_count, &fin_sf, &bad_sf);
    const bool finite = fin_p && fin_d && fin_sp && fin_sf;
    row.rel_err = std::max(std::max(rel_p, rel_d), std::max(rel_sp, rel_sf));
    row.ok = finite && row.rel_err <= kGdnDecodeChainRelTol;
    {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "gdn_decode_chain diag: rel_pref=%.3g rel_dec=%.3g rel_snap_pref=%.3g "
                      "rel_snap_final=%.3g bad_pref=%ld bad_dec=%ld bad_sp=%ld bad_sf=%ld",
                      rel_p, rel_d, rel_sp, rel_sf, bad_p, bad_d, bad_sp, bad_sf);
        log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    }
    if (!row.ok)
        row.error = !finite ? "non-finite gdn_decode_chain output or reference"
                            : "mismatch vs sequential CPU gated_delta_net reference (264 steps)";
    cleanup();
    return row;
}

// Fused shortconv (elem 12/13) over the production chain
// CONCAT(state, transpose(bx)) -> CPY(state slot 0) + SSM_CONV, chained as
// two graph computes over one [taps-1, C] state tensor: a T-token block,
// then a T=1 decode block that reads the state the first block wrote.
// C=256 is the smallest channel count the prescan admits (ne[0] % 256).
// Encodes n=C, k=taps, ncols=T of the first block (the decode block adds
// one token on top). Reference: sequential double convolution over the
// virtual concat [state0; bx_all], with state snapshots after each block.
// Verdict: rel_err <= 1e-4 against max|ref| on both outputs and both
// snapshots, and the prescan counter must advance on every block (the
// unfused chain is numerically equivalent, so a pass without engagement
// would prove nothing).
D3d12SelftestRow run_shortconv_fused_case(ggml_backend_t backend, int taps, int tokens) {
    constexpr int C = 256;
    constexpr double kShortconvFusedRelTol = 1e-4;
    const int rows = taps - 1;
    const int total_tok = tokens + 1;
    D3d12SelftestRow row;
    row.type = "shortconv_fused";
    row.n = C;
    row.k = taps;
    row.ncols = tokens;
    const std::size_t state_count = static_cast<std::size_t>(rows) * C;
    const std::size_t y1_count = static_cast<std::size_t>(tokens) * C;
    const std::size_t y2_count = C;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g1 = ggml_init(ip);
    ggml_context* ctx_g2 = ggml_init(ip);
    if (!ctx_in || !ctx_g1 || !ctx_g2) {
        row.error = "context allocation failed";
        ggml_free(ctx_g2);
        ggml_free(ctx_g1);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* state = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, rows, C, 1);
    ggml_tensor* weight = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, taps, C);
    ggml_tensor* bx1_base = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, C, tokens, 1);
    ggml_tensor* bx2_base = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, C, 1, 1);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc1 = nullptr;
    ggml_gallocr_t galloc2 = nullptr;
    auto cleanup = [&] {
        if (galloc2)
            ggml_gallocr_free(galloc2);
        if (galloc1)
            ggml_gallocr_free(galloc1);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g2);
        ggml_free(ctx_g1);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261216u + static_cast<unsigned>(taps * 131 + tokens));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> state0(state_count), wf(static_cast<std::size_t>(taps) * C),
        bx_all(static_cast<std::size_t>(total_tok) * C);
    for (float& x : state0)
        x = uni(rng);
    for (float& x : wf)
        x = uni(rng);
    for (float& x : bx_all)
        x = uni(rng);
    ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));
    ggml_backend_tensor_set(weight, wf.data(), 0, wf.size() * sizeof(float));
    ggml_backend_tensor_set(bx1_base, bx_all.data(), 0, y1_count * sizeof(float));
    ggml_backend_tensor_set(bx2_base, bx_all.data() + y1_count, 0, y2_count * sizeof(float));

    // One production block in its own graph context: the CPY is expanded
    // before SSM_CONV exists, as in build_conv_state.
    const auto build_block = [&](ggml_context* gx, ggml_tensor* bx_base, int toks,
                                 ggml_tensor** y_out, ggml_cgraph** graph_out) {
        ggml_tensor* bx = ggml_transpose(gx, bx_base);
        ggml_tensor* concat = ggml_concat(gx, state, bx, 0);
        ggml_tensor* last = ggml_view_3d(gx, concat, rows, C, 1, concat->nb[1], concat->nb[2],
                                         static_cast<std::size_t>(toks) * sizeof(float));
        ggml_tensor* cpy = ggml_cpy(gx, last, state);
        ggml_cgraph* graph = ggml_new_graph(gx);
        ggml_build_forward_expand(graph, cpy);
        *y_out = ggml_ssm_conv(gx, concat, weight);
        ggml_build_forward_expand(graph, *y_out);
        *graph_out = graph;
    };
    ggml_tensor* y1 = nullptr;
    ggml_tensor* y2 = nullptr;
    ggml_cgraph* graph1 = nullptr;
    ggml_cgraph* graph2 = nullptr;
    build_block(ctx_g1, bx1_base, tokens, &y1, &graph1);
    build_block(ctx_g2, bx2_base, 1, &y2, &graph2);
    galloc1 = ggml_gallocr_new(&kHostBuft);
    galloc2 = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc1, graph1) || !ggml_gallocr_alloc_graph(galloc2, graph2)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    const auto reset_state = [&] {
        ggml_backend_tensor_set(state, state0.data(), 0, state0.size() * sizeof(float));
    };
    std::vector<float> got_y1(y1_count), got_y2(y2_count), got_mid(state_count),
        got_final(state_count);
    const auto run_chain = [&](bool capture, double* ms_out) {
        reset_state();
        double total_ms = 0.0;
        if (ggml_backend_graph_compute(backend, graph1) != GGML_STATUS_SUCCESS)
            return false;
        total_ms += gpu().last_gpu_ms;
        if (capture) {
            ggml_backend_tensor_get(y1, got_y1.data(), 0, y1_count * sizeof(float));
            ggml_backend_tensor_get(state, got_mid.data(), 0, state_count * sizeof(float));
        }
        if (ggml_backend_graph_compute(backend, graph2) != GGML_STATUS_SUCCESS)
            return false;
        total_ms += gpu().last_gpu_ms;
        if (capture) {
            ggml_backend_tensor_get(y2, got_y2.data(), 0, y2_count * sizeof(float));
            ggml_backend_tensor_get(state, got_final.data(), 0, state_count * sizeof(float));
        }
        *ms_out = total_ms;
        return true;
    };
    {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: case shortconv_fused C=256 taps=%d T=%d+1 compute start\n",
                      taps, tokens);
        log_output(msg);
    }
    const std::size_t fused_before = gpu().shortconv_fused_seen;
    int chains = 0;
    double warm_ms = 0.0;
    bool ok_chain = run_chain(false, &warm_ms);
    if (ok_chain)
        ++chains;
    (void)warm_ms;
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && ok_chain; ++i) {
        double run_ms = 0.0;
        ok_chain = run_chain(true, &run_ms);
        if (ok_chain) {
            ms.push_back(run_ms);
            ++chains;
        }
    }
    row.d3d12_ran = ok_chain;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];

    // Sequential double reference over the virtual concat.
    const auto concat_at = [&](int ci, int ch) -> double {
        return ci < rows
                   ? static_cast<double>(state0[static_cast<std::size_t>(ch) * rows + ci])
                   : static_cast<double>(bx_all[static_cast<std::size_t>(ci - rows) * C + ch]);
    };
    std::vector<double> ref_y(static_cast<std::size_t>(total_tok) * C), ref_mid(state_count),
        ref_final(state_count);
    for (int t = 0; t < total_tok; ++t) {
        for (int ch = 0; ch < C; ++ch) {
            double sum = 0.0;
            for (int k = 0; k < taps; ++k)
                sum += static_cast<double>(wf[static_cast<std::size_t>(ch) * taps + k]) *
                       concat_at(t + k, ch);
            ref_y[static_cast<std::size_t>(t) * C + ch] = sum;
        }
    }
    for (int ch = 0; ch < C; ++ch) {
        for (int s = 0; s < rows; ++s) {
            ref_mid[static_cast<std::size_t>(ch) * rows + s] = concat_at(tokens + s, ch);
            ref_final[static_cast<std::size_t>(ch) * rows + s] = concat_at(total_tok + s, ch);
        }
    }
    bool fin1 = true, fin2 = true, finm = true, finf = true;
    long bad1 = -1, bad2 = -1, badm = -1, badf = -1;
    const double rel1 = gdn_compare_segment(ref_y.data(), got_y1.data(), y1_count, &fin1, &bad1);
    const double rel2 =
        gdn_compare_segment(ref_y.data() + y1_count, got_y2.data(), y2_count, &fin2, &bad2);
    const double relm =
        gdn_compare_segment(ref_mid.data(), got_mid.data(), state_count, &finm, &badm);
    const double relf =
        gdn_compare_segment(ref_final.data(), got_final.data(), state_count, &finf, &badf);
    const bool finite = fin1 && fin2 && finm && finf;
    row.rel_err = std::max(std::max(rel1, rel2), std::max(relm, relf));
    const std::size_t fused_delta = gpu().shortconv_fused_seen - fused_before;
    const bool engaged = fused_delta == static_cast<std::size_t>(2 * chains);
    row.ok = finite && engaged && row.rel_err <= kShortconvFusedRelTol;
    {
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "shortconv_fused diag: taps=%d T=%d rel_y1=%.3g rel_y2=%.3g rel_mid=%.3g "
                      "rel_final=%.3g fused_delta=%zu chains=%d bad_y1=%ld bad_y2=%ld "
                      "bad_mid=%ld bad_final=%ld",
                      taps, tokens, rel1, rel2, relm, relf, fused_delta, chains, bad1, bad2, badm,
                      badf);
        log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    }
    if (!row.ok)
        row.error = !finite    ? "non-finite shortconv_fused output or reference"
                    : !engaged ? "shortconv fused prescan did not engage on every block"
                               : "mismatch vs sequential CPU shortconv reference";
    cleanup();
    return row;
}

// Fused shortconv over the production build_rs pattern (the shape the
// direct case above cannot reach): a persistent cache of 4 lines, where
// block 1 is a new sequence (FILL zeroes the rs_z line 0, GET_ROWS gathers
// it, the fused kernels read that temporary and write line 1) and block 2
// is a T=1 continuation (GET_ROWS gathers line 1, the fused kernels read
// that temporary and write line 2). Read line != write line in both
// blocks, and every unwritten line starts poisoned, so a single-VA
// prescan reads stale state and a write-to-temporary prescan leaves the
// persistent lines unchanged: both fail here. Asserts: y1/y2, the
// persistent write lines, the read lines intact after the write, the
// GET_ROWS temporaries intact after the write, the rs_z line zeroed, and
// the untouched line unchanged. Reference: sequential double convolution
// over [zero state; bx_all]. Engagement is required on every block.
D3d12SelftestRow run_shortconv_fused_rs_case(ggml_backend_t backend, int taps, int tokens) {
    constexpr int C = 256;
    constexpr int kLines = 4;
    constexpr double kShortconvFusedRsRelTol = 1e-4;
    const int rows = taps - 1;
    const int row_count = rows * C;
    const int total_tok = tokens + 1;
    D3d12SelftestRow row;
    row.type = "shortconv_fused_rs";
    row.n = C;
    row.k = taps;
    row.ncols = tokens;
    const std::size_t state_count = static_cast<std::size_t>(row_count);
    const std::size_t cache_count = state_count * kLines;
    const std::size_t y1_count = static_cast<std::size_t>(tokens) * C;
    const std::size_t y2_count = C;

    ggml_init_params ip = {};
    ip.mem_size = 32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g1 = ggml_init(ip);
    ggml_context* ctx_g2 = ggml_init(ip);
    if (!ctx_in || !ctx_g1 || !ctx_g2) {
        row.error = "context allocation failed";
        ggml_free(ctx_g2);
        ggml_free(ctx_g1);
        ggml_free(ctx_in);
        return row;
    }
    ggml_tensor* cache = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, row_count, kLines);
    ggml_tensor* weight = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, taps, C);
    ggml_tensor* bx1_base = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, C, tokens, 1);
    ggml_tensor* bx2_base = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, C, 1, 1);
    ggml_tensor* ids1 = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, 1);
    ggml_tensor* ids2 = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, 1);
    ggml_tensor* temp_copy1 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, row_count, 1);
    ggml_tensor* temp_copy2 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, row_count, 1);
    ggml_backend_buffer_t inbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_gallocr_t galloc1 = nullptr;
    ggml_gallocr_t galloc2 = nullptr;
    auto cleanup = [&] {
        if (galloc2)
            ggml_gallocr_free(galloc2);
        if (galloc1)
            ggml_gallocr_free(galloc1);
        if (inbuf)
            ggml_backend_buffer_free(inbuf);
        ggml_free(ctx_g2);
        ggml_free(ctx_g1);
        ggml_free(ctx_in);
    };
    if (!inbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261217u + static_cast<unsigned>(taps * 131 + tokens));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(taps) * C),
        bx_all(static_cast<std::size_t>(total_tok) * C), cache_init(cache_count);
    for (float& x : wf)
        x = uni(rng);
    for (float& x : bx_all)
        x = uni(rng);
    for (int line = 0; line < kLines; ++line) {
        for (int i = 0; i < row_count; ++i) {
            // Line 0 is the rs_z poison the FILL must clear; lines 1..3
            // are distinct stale values no read may observe.
            cache_init[static_cast<std::size_t>(line) * row_count + i] =
                line == 0 ? 1000.0f + static_cast<float>(i)
                          : static_cast<float>((line + 1) * 10000 + i);
        }
    }
    ggml_backend_tensor_set(cache, cache_init.data(), 0, cache_count * sizeof(float));
    ggml_backend_tensor_set(weight, wf.data(), 0, wf.size() * sizeof(float));
    ggml_backend_tensor_set(bx1_base, bx_all.data(), 0, y1_count * sizeof(float));
    ggml_backend_tensor_set(bx2_base, bx_all.data() + y1_count, 0, y2_count * sizeof(float));
    const std::int32_t id1 = 0;
    const std::int32_t id2 = 1;
    ggml_backend_tensor_set(ids1, &id1, 0, sizeof(id1));
    ggml_backend_tensor_set(ids2, &id2, 0, sizeof(id2));

    // One build_rs block: FILL(rs_z) -> GET_ROWS(read line) -> reshape ->
    // CONCAT(temp, bx) -> CPY(tail -> write line) + SSM_CONV, plus the
    // zero-size states_extra CPY of the real builder (n_rs == n_seqs) and
    // a post-SSM_CONV CPY of the temporary into a scratch leaf: it keeps
    // the allocator from recycling the temporary for the conv output
    // (the prescan overlap guard would then rightly reject), and copies
    // out the read line so the test can prove it survived the fused
    // write untouched.
    const auto build_block = [&](ggml_context* gx, ggml_tensor* bx_base, ggml_tensor* ids,
                                 ggml_tensor* scratch, int toks, int write_line,
                                 ggml_tensor** y_out, ggml_tensor** temp_out,
                                 ggml_cgraph** graph_out) {
        ggml_tensor* states = ggml_reshape_2d(gx, cache, row_count, kLines);
        ggml_tensor* state_zero = ggml_view_1d(gx, states, row_count, 0);
        ggml_tensor* fill = ggml_fill_inplace(gx, state_zero, 0.0f);
        ggml_cgraph* graph = ggml_new_graph(gx);
        ggml_build_forward_expand(graph, fill);
        ggml_tensor* gathered = ggml_get_rows(gx, states, ids);
        ggml_tensor* output_states = ggml_view_2d(gx, gathered, row_count, 1, gathered->nb[1], 0);
        ggml_build_forward_expand(graph, output_states);
        ggml_tensor* states_extra =
            ggml_view_2d(gx, gathered, row_count, 0, gathered->nb[1], gathered->nb[1]);
        ggml_tensor* extra_dst = ggml_view_2d(gx, cache, row_count, 0, cache->nb[1],
                                              static_cast<std::size_t>(kLines - 1) * cache->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(gx, states_extra, extra_dst));
        ggml_tensor* conv_states = ggml_reshape_3d(gx, output_states, rows, C, 1);
        ggml_tensor* bx = ggml_transpose(gx, bx_base);
        ggml_tensor* concat = ggml_concat(gx, conv_states, bx, 0);
        ggml_tensor* last = ggml_view_3d(gx, concat, rows, C, 1, concat->nb[1], concat->nb[2],
                                         static_cast<std::size_t>(toks) * sizeof(float));
        ggml_tensor* cpy_dst = ggml_view_2d(gx, cache, row_count, 1, cache->nb[1],
                                            static_cast<std::size_t>(write_line) * cache->nb[1]);
        ggml_build_forward_expand(graph, ggml_cpy(gx, last, cpy_dst));
        *y_out = ggml_ssm_conv(gx, concat, weight);
        ggml_build_forward_expand(graph, *y_out);
        ggml_build_forward_expand(graph, ggml_cpy(gx, output_states, scratch));
        *temp_out = scratch;
        *graph_out = graph;
    };
    ggml_tensor* y1 = nullptr;
    ggml_tensor* y2 = nullptr;
    ggml_tensor* temp1 = nullptr;
    ggml_tensor* temp2 = nullptr;
    ggml_cgraph* graph1 = nullptr;
    ggml_cgraph* graph2 = nullptr;
    build_block(ctx_g1, bx1_base, ids1, temp_copy1, tokens, 1, &y1, &temp1, &graph1);
    build_block(ctx_g2, bx2_base, ids2, temp_copy2, 1, 2, &y2, &temp2, &graph2);
    galloc1 = ggml_gallocr_new(&kHostBuft);
    galloc2 = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc1, graph1) || !ggml_gallocr_alloc_graph(galloc2, graph2)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    std::vector<float> got_y1(y1_count), got_y2(y2_count), got_temp1(state_count),
        got_temp2(state_count), got_cache1(cache_count), got_cache2(cache_count);
    const auto run_chain = [&](bool capture, double* ms_out) {
        ggml_backend_tensor_set(cache, cache_init.data(), 0, cache_count * sizeof(float));
        double total_ms = 0.0;
        if (ggml_backend_graph_compute(backend, graph1) != GGML_STATUS_SUCCESS)
            return false;
        total_ms += gpu().last_gpu_ms;
        if (capture) {
            ggml_backend_tensor_get(y1, got_y1.data(), 0, y1_count * sizeof(float));
            ggml_backend_tensor_get(temp1, got_temp1.data(), 0, state_count * sizeof(float));
            ggml_backend_tensor_get(cache, got_cache1.data(), 0, cache_count * sizeof(float));
        }
        if (ggml_backend_graph_compute(backend, graph2) != GGML_STATUS_SUCCESS)
            return false;
        total_ms += gpu().last_gpu_ms;
        if (capture) {
            ggml_backend_tensor_get(y2, got_y2.data(), 0, y2_count * sizeof(float));
            ggml_backend_tensor_get(temp2, got_temp2.data(), 0, state_count * sizeof(float));
            ggml_backend_tensor_get(cache, got_cache2.data(), 0, cache_count * sizeof(float));
        }
        *ms_out = total_ms;
        return true;
    };
    {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] d3d12be: case shortconv_fused_rs C=256 taps=%d T=%d+1 compute "
                      "start\n",
                      taps, tokens);
        log_output(msg);
    }
    const std::size_t fused_before = gpu().shortconv_fused_seen;
    int chains = 0;
    double warm_ms = 0.0;
    bool ok_chain = run_chain(false, &warm_ms);
    if (ok_chain)
        ++chains;
    (void)warm_ms;
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && ok_chain; ++i) {
        double run_ms = 0.0;
        ok_chain = run_chain(true, &run_ms);
        if (ok_chain) {
            ms.push_back(run_ms);
            ++chains;
        }
    }
    row.d3d12_ran = ok_chain;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];

    // Sequential double reference over [zero state; bx_all].
    const auto concat_at = [&](int ci, int ch) -> double {
        return ci < rows
                   ? 0.0
                   : static_cast<double>(bx_all[static_cast<std::size_t>(ci - rows) * C + ch]);
    };
    std::vector<double> ref_y(static_cast<std::size_t>(total_tok) * C), ref_mid(state_count),
        ref_final(state_count), ref_zero(state_count, 0.0), ref_line2_init(state_count),
        ref_line3_init(state_count);
    for (int t = 0; t < total_tok; ++t) {
        for (int ch = 0; ch < C; ++ch) {
            double sum = 0.0;
            for (int k = 0; k < taps; ++k)
                sum += static_cast<double>(wf[static_cast<std::size_t>(ch) * taps + k]) *
                       concat_at(t + k, ch);
            ref_y[static_cast<std::size_t>(t) * C + ch] = sum;
        }
    }
    for (int ch = 0; ch < C; ++ch) {
        for (int s = 0; s < rows; ++s) {
            ref_mid[static_cast<std::size_t>(ch) * rows + s] = concat_at(tokens + s, ch);
            ref_final[static_cast<std::size_t>(ch) * rows + s] = concat_at(total_tok + s, ch);
        }
    }
    for (std::size_t i = 0; i < state_count; ++i) {
        ref_line2_init[i] = static_cast<double>(cache_init[2 * state_count + i]);
        ref_line3_init[i] = static_cast<double>(cache_init[3 * state_count + i]);
    }
    const auto line_of = [&](const std::vector<float>& c, int line) -> const float* {
        return c.data() + static_cast<std::size_t>(line) * state_count;
    };
    bool fin = true;
    long bad = -1;
    const auto seg = [&](const double* ref, const float* got) {
        bool f = true;
        long b = -1;
        const double r = gdn_compare_segment(ref, got, state_count, &f, &b);
        fin = fin && f;
        if (bad < 0)
            bad = b;
        return r;
    };
    bool fin_y1 = true, fin_y2 = true;
    long bad_y1 = -1, bad_y2 = -1;
    const double rel_y1 =
        gdn_compare_segment(ref_y.data(), got_y1.data(), y1_count, &fin_y1, &bad_y1);
    const double rel_y2 =
        gdn_compare_segment(ref_y.data() + y1_count, got_y2.data(), y2_count, &fin_y2, &bad_y2);
    fin = fin && fin_y1 && fin_y2;
    if (bad < 0)
        bad = bad_y1 < 0 ? bad_y2 : bad_y1;
    const double rel_zero1 = seg(ref_zero.data(), line_of(got_cache1, 0));
    const double rel_mid1 = seg(ref_mid.data(), line_of(got_cache1, 1));
    const double rel_line2 = seg(ref_line2_init.data(), line_of(got_cache1, 2));
    const double rel_temp1 = seg(ref_zero.data(), got_temp1.data());
    const double rel_zero2 = seg(ref_zero.data(), line_of(got_cache2, 0));
    const double rel_line1 = seg(ref_mid.data(), line_of(got_cache2, 1));
    const double rel_final = seg(ref_final.data(), line_of(got_cache2, 2));
    const double rel_line3 = seg(ref_line3_init.data(), line_of(got_cache2, 3));
    const double rel_temp2 = seg(ref_mid.data(), got_temp2.data());
    double rel_max = std::max(rel_y1, rel_y2);
    for (double r : {rel_zero1, rel_mid1, rel_line2, rel_temp1, rel_zero2, rel_line1, rel_final,
                     rel_line3, rel_temp2})
        rel_max = std::max(rel_max, r);
    row.rel_err = rel_max;
    const std::size_t fused_delta = gpu().shortconv_fused_seen - fused_before;
    const bool engaged = fused_delta == static_cast<std::size_t>(2 * chains);
    row.ok = fin && engaged && row.rel_err <= kShortconvFusedRsRelTol;
    {
        char msg[640];
        std::snprintf(msg, sizeof(msg),
                      "shortconv_fused_rs diag: taps=%d T=%d rel_y1=%.3g rel_y2=%.3g "
                      "rel_zero=%.3g rel_mid=%.3g rel_final=%.3g rel_temp1=%.3g rel_temp2=%.3g "
                      "rel_rd1=%.3g rel_rd2=%.3g rel_untouched=%.3g fused_delta=%zu chains=%d "
                      "bad=%ld",
                      taps, tokens, rel_y1, rel_y2, std::max(rel_zero1, rel_zero2), rel_mid1,
                      rel_final, rel_temp1, rel_temp2, rel_line1, rel_line2, rel_line3, fused_delta,
                      chains, bad);
        log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    }
    if (!row.ok)
        row.error = !fin       ? "non-finite shortconv_fused_rs output or reference"
                    : !engaged ? "shortconv fused rs prescan did not engage on every block"
                               : "mismatch vs sequential CPU build_rs shortconv reference";
    cleanup();
    return row;
}

// ROPE mode VISION (24) at the tower shape: ne0 = d_head = 64, 12 heads,
// 1024 patches, n_dims = 32, sections 16/16/16/16, freq_base 10000 -- the
// qwen3vl.cpp:104-109 call (n_ctx_orig 32768, freq_scale/attn_factor 1).
// Positions are the [h, w, h, w] blocks over a 32x32 patch grid. Reference
// is the same ggml_rope_multi on ggml-cpu; tolerance follows the
// gdn_prefill case (max|diff| / max|ref| <= 1e-4, median of timed runs)
// because this kernel computes pow/cos/sin on the GPU, not a CPU table.
D3d12SelftestRow run_rope_vision_case(ggml_backend_t backend) {
    constexpr int kHeadDim = 64, kHeads = 12, kTokens = 1024, kNDims = 32;
    constexpr double kRopeVisionRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = "rope_vision";
    row.n = kHeadDim;
    row.k = kHeads;
    row.ncols = kTokens;
    const std::size_t count = static_cast<std::size_t>(kHeadDim) * kHeads * kTokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_p = ggml_init(ip);
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_x || !ctx_p || !ctx_w || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_3d(ctx_x, GGML_TYPE_F32, kHeadDim, kHeads, kTokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx_p, GGML_TYPE_I32, 4 * kTokens);
    ggml_tensor* bias = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, kHeadDim);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, &kHostBuft);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (pbuf)
            ggml_backend_buffer_free(pbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
    };
    if (!xbuf || !pbuf || !wbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(4242u + 24u * 17u + static_cast<unsigned>(kTokens));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> xf(count);
    for (float& v : xf)
        v = uni(rng);
    std::vector<float> biasv(kHeadDim);
    for (float& v : biasv)
        v = uni(rng) * 0.25f;
    std::vector<std::int32_t> pv(static_cast<std::size_t>(4 * kTokens));
    for (int t = 0; t < kTokens; ++t) {
        const int hgt = t / 32, wid = t % 32; // 32x32 patch grid at 512^2
        pv[static_cast<std::size_t>(t)] = hgt;
        pv[static_cast<std::size_t>(kTokens + t)] = wid;
        pv[static_cast<std::size_t>(2 * kTokens + t)] = hgt;
        pv[static_cast<std::size_t>(3 * kTokens + t)] = wid;
    }
    ggml_backend_tensor_set(x, xf.data(), 0, count * sizeof(float));
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(std::int32_t));
    ggml_backend_tensor_set(bias, biasv.data(), 0, biasv.size() * sizeof(float));

    int sections[4] = {16, 16, 16, 16};
    ggml_tensor* y =
        ggml_rope_multi(ctx_g, x, pos, nullptr, kNDims, sections, GGML_ROPE_TYPE_VISION, 32768,
                        10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    // The broadcast ADD after the ROPE forces another xq slot in the same
    // batch; the staged position block must survive it.
    ggml_tensor* y2 = ggml_add(ctx_g, y, bias);
    ggml_cgraph* gf_graph = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf_graph, y2);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf_graph)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    log_output("[xllama] d3d12be: case rope_vision d=64 H=12 T=1024 compute start\n");
    ggml_status st = ggml_backend_graph_compute(backend, gf_graph); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf_graph);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(count);
    ggml_backend_tensor_get(y2, got.data(), 0, count * sizeof(float));

    // Reference: the same ROPE VISION on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size = count * sizeof(float) * 2 + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_3d(rc, GGML_TYPE_F32, kHeadDim, kHeads, kTokens);
    ggml_tensor* rpos = ggml_new_tensor_1d(rc, GGML_TYPE_I32, 4 * kTokens);
    std::memcpy(rx->data, xf.data(), count * sizeof(float));
    std::memcpy(rpos->data, pv.data(), pv.size() * sizeof(std::int32_t));
    int rsections[4] = {16, 16, 16, 16};
    ggml_tensor* ry =
        ggml_rope_multi(rc, rx, rpos, nullptr, kNDims, rsections, GGML_ROPE_TYPE_VISION, 32768,
                        10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < count; ++i) {
            const double expected =
                static_cast<double>(ref[i]) + static_cast<double>(biasv[i % kHeadDim]);
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(expected));
            max_diff = std::max(max_diff, std::fabs(expected - got[i]));
        }
    }
    ggml_free(rc);
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = ref_ok && finite && row.rel_err <= kRopeVisionRelTol;
    if (!row.ok)
        row.error = !ref_ok  ? "cpu reference failed"
                    : finite ? "mismatch vs ggml-cpu rope_multi VISION"
                             : "non-finite rope_vision output";
    cleanup();
    return row;
}

// ROPE MROPE (8) / IMROPE (40) at LM shapes: ne0 = 256, 8 heads. The mode 8
// case uses n_dims = 128 with sections 16/16/16/16 (sum = n_dims/2 pairs,
// one chunk per position block); the IMROPE case is the upstream Qwen3.5
// shape (n_dims = 64, sections [11, 11, 10, 0], partial rotation over a
// 256-wide head). Positions are the [t, block1, block2, e] blocks of
// set_position_mrope_2d on a 2D grid (block1 = column, block2 = row,
// block3 = 0, block0 = sequential index), as an image span lays them out.
// Reference is the same ggml_rope_multi on ggml-cpu; tolerance 1e-4 (the
// VISION case), because this kernel computes pow/cos/sin on the GPU.
D3d12SelftestRow run_rope_mrope_case(ggml_backend_t backend, int mode, int n_dims,
                                     const int sections_in[4], int tokens, const char* type) {
    constexpr int kHeadDim = 256, kHeads = 8;
    constexpr double kRopeMropeRelTol = 1e-4;
    D3d12SelftestRow row;
    row.type = type;
    row.n = kHeadDim;
    row.k = kHeads;
    row.ncols = tokens;
    const std::size_t count = static_cast<std::size_t>(kHeadDim) * kHeads * tokens;

    ggml_init_params ip = {};
    ip.mem_size = 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx_x = ggml_init(ip);
    ggml_context* ctx_p = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_x || !ctx_p || !ctx_g) {
        row.error = "context allocation failed";
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
        return row;
    }
    ggml_tensor* x = ggml_new_tensor_3d(ctx_x, GGML_TYPE_F32, kHeadDim, kHeads, tokens);
    ggml_tensor* pos = ggml_new_tensor_1d(ctx_p, GGML_TYPE_I32, 4 * tokens);
    ggml_backend_buffer_t xbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, &kHostBuft);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_p, &kHostBuft);
    ggml_gallocr_t galloc = nullptr;
    auto cleanup = [&] {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (xbuf)
            ggml_backend_buffer_free(xbuf);
        if (pbuf)
            ggml_backend_buffer_free(pbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_p);
        ggml_free(ctx_x);
    };
    if (!xbuf || !pbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(4242u + 8u * 17u + static_cast<unsigned>(tokens));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> xf(count);
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::int32_t> pv(static_cast<std::size_t>(4 * tokens));
    const int width = tokens == 64 ? 8 : 19; // 64 = 8x8, 304 = 16x19
    for (int t = 0; t < tokens; ++t) {
        pv[static_cast<std::size_t>(t)] = t;                      // block 0: sequential
        pv[static_cast<std::size_t>(tokens + t)] = t % width;     // block 1: column
        pv[static_cast<std::size_t>(2 * tokens + t)] = t / width; // block 2: row
        pv[static_cast<std::size_t>(3 * tokens + t)] = 0;         // block 3: extra
    }
    ggml_backend_tensor_set(x, xf.data(), 0, count * sizeof(float));
    ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(std::int32_t));

    int sections[4] = {sections_in[0], sections_in[1], sections_in[2], sections_in[3]};
    ggml_tensor* y = ggml_rope_multi(ctx_g, x, pos, nullptr, n_dims, sections, mode, 32768,
                                     10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_cgraph* gf_graph = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf_graph, y);
    galloc = ggml_gallocr_new(&kHostBuft);
    if (!ggml_gallocr_alloc_graph(galloc, gf_graph)) {
        row.error = "graph allocation failed";
        cleanup();
        return row;
    }
    log_output(std::string("[xllama] d3d12be: case ") + type +
               " d=256 H=8 T=" + std::to_string(tokens) + " compute start\n");
    ggml_status st = ggml_backend_graph_compute(backend, gf_graph); // warm-up
    std::vector<double> ms;
    for (int i = 0; i < kSelftestTimedRuns && st == GGML_STATUS_SUCCESS; ++i) {
        st = ggml_backend_graph_compute(backend, gf_graph);
        ms.push_back(gpu().last_gpu_ms);
    }
    row.d3d12_ran = st == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    std::vector<float> got(count);
    ggml_backend_tensor_get(y, got.data(), 0, count * sizeof(float));

    // Reference: the same ROPE mode on ggml-cpu.
    ggml_init_params rp = {};
    rp.mem_size = count * sizeof(float) * 2 + (4u << 20);
    ggml_context* rc = ggml_init(rp);
    if (!rc) {
        row.error = "reference context allocation failed";
        cleanup();
        return row;
    }
    ggml_tensor* rx = ggml_new_tensor_3d(rc, GGML_TYPE_F32, kHeadDim, kHeads, tokens);
    ggml_tensor* rpos = ggml_new_tensor_1d(rc, GGML_TYPE_I32, 4 * tokens);
    std::memcpy(rx->data, xf.data(), count * sizeof(float));
    std::memcpy(rpos->data, pv.data(), pv.size() * sizeof(std::int32_t));
    int rsections[4] = {sections_in[0], sections_in[1], sections_in[2], sections_in[3]};
    ggml_tensor* ry = ggml_rope_multi(rc, rx, rpos, nullptr, n_dims, rsections, mode, 32768,
                                      10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    ggml_cgraph* rg = ggml_new_graph(rc);
    ggml_build_forward_expand(rg, ry);
    const bool ref_ok = ggml_graph_compute_with_ctx(rc, rg, 1) == GGML_STATUS_SUCCESS;
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = ref_ok;
    if (ref_ok) {
        const auto* ref = static_cast<const float*>(ry->data);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(ref[i]) - got[i]));
        }
    }
    ggml_free(rc);
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = ref_ok && finite && row.rel_err <= kRopeMropeRelTol;
    if (!row.ok)
        row.error = !ref_ok  ? "cpu reference failed"
                    : finite ? std::string("mismatch vs ggml-cpu rope_multi ") + type
                             : std::string("non-finite ") + type + " output";
    cleanup();
    return row;
}

// SOFTPLUS vs the ggml-cpu definition (llama.cpp/ggml/src/ggml-cpu/
// unary-ops.cpp): y = x > 20 ? x : log(1 + exp(x)). The ramp covers both
// branches and the first lanes pin the extremes. Verdict: rel_err <= 1e-4
// against max|ref| (the vision-case tolerance), because the GPU exp/log
// differ from libm in the last ulps and log(1+exp(x)) loses relative
// precision for x << 0 in f32 on both sides.
D3d12SelftestRow run_softplus_case(ggml_backend_t backend) {
    constexpr int width = 257;
    constexpr int columns = 2;
    constexpr int count = width * columns;
    D3d12SelftestRow row;
    row.type = "softplus";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_2d(activations.get(), GGML_TYPE_F32, width, columns);
    ggml_tensor* output = ggml_softplus(activations.get(), input);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    float input_values[count], expected[count];
    const float extremes[] = {-100.f, -50.f, -20.f, -1.f, 0.f, 1.f, 20.f, 20.5f, 50.f, 100.f};
    const int n_extremes = static_cast<int>(sizeof(extremes) / sizeof(extremes[0]));
    for (int i = 0; i < count; ++i) {
        const float x = i < n_extremes ? extremes[i] : static_cast<float>(i - 64) * 0.25f;
        input_values[i] = x;
        expected[i] =
            x > 20.f ? x : static_cast<float>(std::log(1.0 + std::exp(static_cast<double>(x))));
    }
    ggml_backend_tensor_set(input, input_values, 0, sizeof(input_values));
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("softplus");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[count];
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    double max_diff = 0.0;
    double max_ref = 0.0;
    bool finite = true;
    for (int i = 0; i < count; ++i) {
        finite = finite && std::isfinite(actual[i]);
        if (std::isfinite(actual[i])) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
    }
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = finite ? "mismatch vs CPU softplus reference" : "non-finite softplus output";
    return row;
}

// SIGMOID vs the ggml-cpu definition (llama.cpp/ggml/src/ggml-cpu/
// unary-ops.cpp): y = 1 / (1 + exp(-x)), no clamp. The ramp covers the
// transition and the first lanes pin the extremes (saturation at 0/1).
// Verdict: rel_err <= 1e-4 against max|ref| (the vision-case tolerance);
// max|ref| is 1 here, so this bounds the absolute error, because the GPU
// exp differs from libm in the last ulps.
D3d12SelftestRow run_sigmoid_case(ggml_backend_t backend) {
    constexpr int width = 257;
    constexpr int columns = 2;
    constexpr int count = width * columns;
    D3d12SelftestRow row;
    row.type = "sigmoid";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_2d(activations.get(), GGML_TYPE_F32, width, columns);
    ggml_tensor* output = ggml_sigmoid(activations.get(), input);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    float input_values[count], expected[count];
    const float extremes[] = {-100.f, -50.f, -20.f, -1.f, 0.f, 1.f, 20.f, 20.5f, 50.f, 100.f};
    const int n_extremes = static_cast<int>(sizeof(extremes) / sizeof(extremes[0]));
    for (int i = 0; i < count; ++i) {
        const float x = i < n_extremes ? extremes[i] : static_cast<float>(i - 64) * 0.25f;
        input_values[i] = x;
        expected[i] = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
    }
    ggml_backend_tensor_set(input, input_values, 0, sizeof(input_values));
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("sigmoid");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[count];
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    double max_diff = 0.0;
    double max_ref = 0.0;
    bool finite = true;
    for (int i = 0; i < count; ++i) {
        finite = finite && std::isfinite(actual[i]);
        if (std::isfinite(actual[i])) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
    }
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = finite ? "mismatch vs sigmoid reference" : "non-finite sigmoid output";
    return row;
}

// SCALE vs the ggml-cpu definition (llama.cpp/ggml/src/ggml-cpu/ops.cpp
// ggml_compute_forward_scale_f32): y = x * s + b with {s, b} in op_params.
// The dense case drives a nonzero bias through ggml_scale_bias, so a dropped
// bias constant fails here even though the GDN-l2 builder passes b = 0 (see
// run_scale_gdn_case). Verdict: rel_err <= 1e-4 against max|ref|.
D3d12SelftestRow run_scale_case(ggml_backend_t backend) {
    constexpr int width = 257;
    constexpr int columns = 2;
    constexpr int count = width * columns;
    constexpr float scale = -1.75f;
    constexpr float bias = 0.5f;
    D3d12SelftestRow row;
    row.type = "scale";
    row.n = width;
    row.ncols = columns;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> activations(ggml_init(params),
                                                                          ggml_free);
    if (!activations) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_2d(activations.get(), GGML_TYPE_F32, width, columns);
    ggml_tensor* output = ggml_scale_bias(activations.get(), input, scale, bias);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(activations.get(), &kHostBuft),
        ggml_backend_buffer_free);
    if (!host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }

    float input_values[count], expected[count];
    const float extremes[] = {-100.f, -50.f, -20.f, -1.f, 0.f, 1.f, 20.f, 20.5f, 50.f, 100.f};
    const int n_extremes = static_cast<int>(sizeof(extremes) / sizeof(extremes[0]));
    for (int i = 0; i < count; ++i) {
        const float x = i < n_extremes ? extremes[i] : static_cast<float>(i - 64) * 0.25f;
        input_values[i] = x;
        expected[i] = static_cast<float>(static_cast<double>(x) * scale + bias);
    }
    ggml_backend_tensor_set(input, input_values, 0, sizeof(input_values));
    ggml_cgraph* graph = ggml_new_graph(activations.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch("scale");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }

    row.gpu_ms = gpu().last_gpu_ms;
    float actual[count];
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    double max_diff = 0.0;
    double max_ref = 0.0;
    bool finite = true;
    for (int i = 0; i < count; ++i) {
        finite = finite && std::isfinite(actual[i]);
        if (std::isfinite(actual[i])) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
    }
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = finite ? "mismatch vs scale reference" : "non-finite scale output";
    return row;
}

// SCALE chained after RMS_NORM over the GDN strided view: the production
// build_gdn_l2_norm chain (models.h:14-18) on a [128, 16, 64, 1] view of a
// [6144, 64] base (s1 = 128f, s2 = 6144f, sibling k/v blocks poisoned), with
// eps/n and the 1/sqrt(n) scale of the builder. Proves the two dispatches
// chain in one submission: the dense RMS output feeds the SCALE dispatch.
// Encodes n=ne0, k=ne1, ncols=ne2. Verdict: rel_err <= 1e-4 against max|ref|.
D3d12SelftestRow run_scale_gdn_case(ggml_backend_t backend) {
    constexpr int ne0 = 128, ne1 = 16, ne2 = 64;
    constexpr float eps = 1e-6f / ne0; // build_gdn_l2_norm passes eps/n
    D3d12SelftestRow row;
    row.type = "scale_gdn";
    row.n = ne0;
    row.k = ne1;
    row.ncols = ne2;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3 * ne0 * ne1, ne2);
    ggml_tensor* input =
        ggml_view_4d(ctx.get(), base, ne0, ne1, ne2, 1, ne0 * sizeof(float),
                     3 * ne0 * ne1 * sizeof(float), 3 * ne0 * ne1 * ne2 * sizeof(float), 0);
    ggml_tensor* normed = ggml_rms_norm(ctx.get(), input, eps);
    ggml_tensor* output = ggml_scale(ctx.get(), normed, 1.0f / std::sqrt(static_cast<float>(ne0)));
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    std::vector<float> base_vals(static_cast<std::size_t>(ggml_nelements(base)));
    std::mt19937 rng(20261215u + 777u);
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    for (float& v : base_vals)
        v = uni(rng);
    for (int t = 0; t < ne2; ++t) // poison the sibling k/v blocks of every token
        for (std::size_t i = static_cast<std::size_t>(t) * 3 * ne0 * ne1 + ne0 * ne1;
             i < static_cast<std::size_t>(t + 1) * 3 * ne0 * ne1; ++i)
            base_vals[i] += 100.f;
    std::vector<float> expected(static_cast<std::size_t>(ne0) * ne1 * ne2);
    const double outer = 1.0 / std::sqrt(static_cast<double>(ne0));
    for (int t = 0; t < ne2; ++t) {
        for (int h = 0; h < ne1; ++h) {
            const std::size_t off =
                static_cast<std::size_t>(t) * 3 * ne0 * ne1 + static_cast<std::size_t>(h) * ne0;
            double ss = 0.0;
            for (int i = 0; i < ne0; ++i) {
                const double v = base_vals[off + i];
                ss += v * v;
            }
            const double gain = outer / std::sqrt(ss / ne0 + static_cast<double>(eps));
            for (int i = 0; i < ne0; ++i) {
                const std::size_t idx =
                    static_cast<std::size_t>(i) +
                    static_cast<std::size_t>(ne0) *
                        (static_cast<std::size_t>(h) + static_cast<std::size_t>(t) * ne1);
                expected[idx] = static_cast<float>(base_vals[off + i] * gain);
            }
        }
    }
    ggml_backend_tensor_set(base, base_vals.data(), 0, base_vals.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double max_diff = 0.0, max_ref = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        finite = finite && std::isfinite(actual[i]);
        if (std::isfinite(actual[i])) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
    }
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = finite ? "mismatch vs scale_gdn reference" : "non-finite scale_gdn output";
    return row;
}

// FILL vs the ggml-cpu definition (ggml_compute_forward_fill_f32): every
// element of dst is the constant in op_params[0]; src[0] is a shape template
// that is never read. The template is poisoned with values distinct from the
// fill constant, so a kernel that drops the write (or the constant) fails.
// Verdict is bit-exact: a constant write has no rounding, so rel_err must be
// 0 (the verify gate applies tolerance 0 to these rows).
D3d12SelftestRow run_fill_case_impl(ggml_backend_t backend, const char* type, int ne0, int ne1,
                                    int ne2, float value, int enc_n, int enc_k, int enc_ncols) {
    D3d12SelftestRow row;
    row.type = type;
    row.n = enc_n;
    row.k = enc_k;
    row.ncols = enc_ncols;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne0, ne1, ne2);
    ggml_tensor* output = ggml_fill(ctx.get(), input, value);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    const std::size_t count = static_cast<std::size_t>(ggml_nelements(input));
    std::vector<float> poisoned(count);
    for (std::size_t i = 0; i < count; ++i)
        poisoned[i] = 1000.0f + static_cast<float>(i);
    ggml_backend_tensor_set(input, poisoned.data(), 0, poisoned.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    log_cold_scratch(type);
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(count);
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    std::uint32_t value_bits = 0;
    std::memcpy(&value_bits, &value, sizeof(value_bits));
    std::size_t mismatches = 0;
    double max_diff = 0.0;
    double max_ref = std::fabs(static_cast<double>(value));
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &actual[i], sizeof(bits));
        if (bits != value_bits) {
            ++mismatches;
            if (std::isfinite(actual[i]))
                max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - value));
            else
                max_diff = std::numeric_limits<double>::infinity();
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = mismatches == 0;
    if (!row.ok)
        row.error = "mismatch vs fill reference (bit-exact)";
    return row;
}

// FILL dense case: [257, 2] shape template, nonzero constant. Encodes
// n=width, k=0, ncols=columns (the unary-case convention).
D3d12SelftestRow run_fill_case(ggml_backend_t backend) {
    return run_fill_case_impl(backend, "fill", 257, 2, 1, -2.5f, 257, 0, 2);
}

// FILL at the production cache_s shape: [128, 16, 64] template (the GDN
// recurrent state), nonzero constant. Encodes n=ne0, k=ne1, ncols=ne2.
D3d12SelftestRow run_fill_cache_case(ggml_backend_t backend) {
    return run_fill_case_impl(backend, "fill_cache", 128, 16, 64, -7.75f, 128, 16, 64);
}

// Zero-element CPY + FILL (the build_rs pattern at n_rs == n_seqs): both
// ops are views with 0 rows over a nonzero base, so the collector must
// skip them without dispatching and the graph must complete. The base is
// poisoned and read back, so a stray dispatch would show. Encodes n=ne0,
// k=ne1 (0), ncols=0. No element is compared, so rel_err stays 0.
D3d12SelftestRow run_zero_elem_case(ggml_backend_t backend) {
    D3d12SelftestRow row;
    row.type = "cpy_fill_zero";
    row.n = 128;
    row.k = 0;
    row.ncols = 0;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 128, 2);
    ggml_tensor* src = ggml_view_2d(ctx.get(), base, 128, 0, base->nb[1], base->nb[1]);
    ggml_tensor* dst = ggml_view_2d(ctx.get(), base, 128, 0, base->nb[1], 0);
    ggml_tensor* cpy = ggml_cpy(ctx.get(), src, dst);
    ggml_tensor* fill = ggml_fill(ctx.get(), src, 0.0f);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    constexpr std::size_t count = 128 * 2;
    std::vector<float> poisoned(count);
    for (std::size_t i = 0; i < count; ++i)
        poisoned[i] = 1000.0f + static_cast<float>(i);
    ggml_backend_tensor_set(base, poisoned.data(), 0, poisoned.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, cpy);
    ggml_build_forward_expand(graph, fill);
    log_cold_scratch("cpy_fill_zero");
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(count);
    ggml_backend_tensor_get(base, actual.data(), 0, actual.size() * sizeof(float));
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < count; ++i)
        if (actual[i] != poisoned[i])
            ++mismatches;
    row.ok = mismatches == 0;
    if (!row.ok)
        row.error = "zero-element op touched the base tensor";
    return row;
}

// RMS_NORM over dense and strided-row inputs (elem==1). Encodes n=ne0,
// k=ne1, ncols=ne2. Layouts: 0 = dense [ne0,ne1,ne2] input; 1 = Q-like
// Q+gate interleave (base [2*ne0*ne1, ne2], view nb1=2*ne0 floats, the gate
// half poisoned so a dense misread is loud); 2 = GDN-like 4D view (base
// [3*ne0*ne1, ne2], s2 = 3*ne0*ne1 floats, sibling blocks poisoned). fused
// adds the MUL(weight) the collector folds into the norm dispatch; without
// it the generic elem==1 dispatch runs. Reference: RMSNorm (eps=1e-6) over
// the logical rows read from the base values, times the weight when fused.
// Verdict: rel_err <= 1e-4 against max|ref| (the vision-case tolerance).
D3d12SelftestRow run_rmsnorm_case(ggml_backend_t backend, const char* type, int ne0, int ne1,
                                  int ne2, int layout, bool fused) {
    D3d12SelftestRow row;
    row.type = type;
    row.n = ne0;
    row.k = ne1;
    row.ncols = ne2;
    const ggml_init_params params = {8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* base = nullptr;
    ggml_tensor* input = nullptr;
    const auto row_off = [&](int h, int t) -> std::size_t {
        if (layout == 1)
            return static_cast<std::size_t>(t) * 2u * ne0 * ne1 +
                   static_cast<std::size_t>(h) * 2u * ne0;
        if (layout == 2)
            return static_cast<std::size_t>(t) * 3u * ne0 * ne1 + static_cast<std::size_t>(h) * ne0;
        return static_cast<std::size_t>(t) * ne0 * ne1 + static_cast<std::size_t>(h) * ne0;
    };
    if (layout == 1) {
        base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2 * ne0 * ne1, ne2);
        input = ggml_view_3d(ctx.get(), base, ne0, ne1, ne2, 2 * ne0 * sizeof(float),
                             2 * ne0 * ne1 * sizeof(float), 0);
    } else if (layout == 2) {
        base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3 * ne0 * ne1, ne2);
        input = ggml_view_4d(ctx.get(), base, ne0, ne1, ne2, 1, ne0 * sizeof(float),
                             3 * ne0 * ne1 * sizeof(float), 3 * ne0 * ne1 * ne2 * sizeof(float), 0);
    } else {
        base = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne0, ne1, ne2);
        input = base;
    }
    ggml_tensor* w = fused ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0) : nullptr;
    ggml_tensor* normed = ggml_rms_norm(ctx.get(), input, 1e-6f);
    ggml_tensor* y = fused ? ggml_mul(ctx.get(), normed, w) : normed;
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!buf) {
        row.error = "buffer allocation failed";
        return row;
    }
    std::vector<float> base_vals(static_cast<std::size_t>(ggml_nelements(base)));
    std::mt19937 rng(20261215u + static_cast<unsigned>(layout * 1000 + ne2));
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    for (float& v : base_vals)
        v = uni(rng);
    if (layout == 1) { // poison the gate half of every head block
        for (int t = 0; t < ne2; ++t)
            for (int h = 0; h < ne1; ++h)
                for (int i = ne0; i < 2 * ne0; ++i)
                    base_vals[row_off(h, t) + i] += 100.f;
    } else if (layout == 2) { // poison the sibling k/v blocks of every token
        for (int t = 0; t < ne2; ++t)
            for (std::size_t i = static_cast<std::size_t>(t) * ne0 * ne1;
                 i < base_vals.size() && i < static_cast<std::size_t>(t + 1) * 3 * ne0 * ne1; ++i)
                if (i >= static_cast<std::size_t>(t) * 3 * ne0 * ne1 + ne0 * ne1)
                    base_vals[i] += 100.f;
    }
    std::vector<float> wv(fused ? static_cast<std::size_t>(ne0) : 0);
    for (int i = 0; fused && i < ne0; ++i)
        wv[static_cast<std::size_t>(i)] = 0.75f + 0.05f * static_cast<float>(i % 13);
    std::vector<float> expected(static_cast<std::size_t>(ne0) * ne1 * ne2);
    for (int t = 0; t < ne2; ++t) {
        for (int h = 0; h < ne1; ++h) {
            const std::size_t off = row_off(h, t);
            double ss = 0.0;
            for (int i = 0; i < ne0; ++i) {
                const double v = base_vals[off + i];
                ss += v * v;
            }
            const double scale = 1.0 / std::sqrt(ss / ne0 + 1e-6);
            for (int i = 0; i < ne0; ++i) {
                const std::size_t idx =
                    static_cast<std::size_t>(i) +
                    static_cast<std::size_t>(ne0) *
                        (static_cast<std::size_t>(h) + static_cast<std::size_t>(t) * ne1);
                expected[idx] = static_cast<float>(base_vals[off + i] * scale *
                                                   (fused ? wv[static_cast<std::size_t>(i)] : 1.0));
            }
        }
    }
    ggml_backend_tensor_set(base, base_vals.data(), 0, base_vals.size() * sizeof(float));
    if (fused)
        ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_cgraph* graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "[xllama] d3d12be: case %s compute start\n", type);
        log_output(msg);
    }
    row.d3d12_ran = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    double max_diff = 0.0, max_ref = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        finite = finite && std::isfinite(actual[i]);
        if (std::isfinite(actual[i])) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(actual[i]) - expected[i]));
            max_ref = std::max(max_ref, std::fabs(static_cast<double>(expected[i])));
        }
    }
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= 1e-4;
    if (!row.ok)
        row.error = finite ? "mismatch vs rmsnorm reference" : "non-finite rmsnorm output";
    return row;
}

// half2 probe (elem 26; direct submit_ops, not a ggml op, so no
// dev_supports_op gate). Runs MODE=0 (float) and MODE=1 (half2) on the same
// buffers with equal scalar-equivalent FMA work (8 scalar chains vs 4 packed
// chains per iteration; see shaders/ggml_d3d12_half2_probe.hlsl), times each
// submission via last_gpu_ms and reports "f32_ms=X half2_ms=Y ratio=Z" with
// ratio = f32_ms / half2_ms in the error/note field (the rope_* precedent).
// ok=1 iff both measured dispatches ran and overwrote the sentinel-prefilled
// checksum with a finite value; this row is a measurement, not a numeric
// gate, so rel_err stays 0. Encodes n=k=ncols=1 by convention (the probe has
// no tensor shape; the measurement travels in the note). row.gpu_ms carries
// the MODE=0 time.
D3d12SelftestRow run_half2_probe_case() {
    constexpr std::uint32_t kThreads = 65536; // 256 workgroups x 256 threads
    constexpr std::uint32_t kIters = 131072;
    constexpr float kSentinel = 12345.678f;
    D3d12SelftestRow row;
    row.type = "half2_probe";
    row.n = 1;
    row.k = 1;
    row.ncols = 1;
    const ggml_init_params params = {4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2 * kThreads);
    ggml_tensor* output = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kThreads);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }
    std::vector<float> values(2 * static_cast<std::size_t>(kThreads));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(i * 2654435761u);
        values[i] = static_cast<float>(static_cast<int>(h % 2001u) - 1000) * 0.001f;
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    output->src[0] = input; // submit_ops elem path: staged=false reads src[0]

    Gpu& g = gpu();
    const auto run_mode = [&](int mode, std::uint32_t iters, double* ms_out) {
        float sentinel = kSentinel;
        ggml_backend_tensor_set(output, &sentinel, 0, sizeof(sentinel));
        Op op{};
        op.node = output;
        op.elem = 26;
        op.mode = mode;
        op.staged = false;
        op.staged1 = false;
        op.total = kThreads;
        op.sc_d = iters;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            g.last_gpu_ms = 0.0;
            g.last_error.clear();
            ok = submit_ops(g, std::vector<Op>{op});
            *ms_out = g.last_gpu_ms;
        }
        float checksum = kSentinel;
        if (ok)
            ggml_backend_tensor_get(output, &checksum, 0, sizeof(checksum));
        return ok && std::isfinite(checksum) && checksum != kSentinel;
    };
    double warm_ms = 0.0;
    const bool warm_f32 = run_mode(0, 1024, &warm_ms);
    const bool warm_f16 = run_mode(1, 1024, &warm_ms);
    if (!warm_f32 || !warm_f16)
        log_output("[xllama] d3d12be: half2_probe warmup dispatch failed\n");
    double f32_ms = 0.0;
    double half2_ms = 0.0;
    const bool ran_f32 = run_mode(0, kIters, &f32_ms);
    const bool ran_f16 = run_mode(1, kIters, &half2_ms);
    row.d3d12_ran = ran_f32 && ran_f16;
    row.ok = row.d3d12_ran;
    row.gpu_ms = f32_ms;
    const double ratio = half2_ms > 0.0 ? f32_ms / half2_ms : 0.0;
    char note[96];
    std::snprintf(note, sizeof(note), "f32_ms=%.3f half2_ms=%.3f ratio=%.3f", f32_ms, half2_ms,
                  ratio);
    row.error = note;
    if (!row.ok)
        log_output("[xllama] d3d12be: half2_probe failed: " + gpu().last_error + "\n");
    return row;
}

// half2 LDS probe (elem 30; direct submit_ops, not a ggml op, so no
// dev_supports_op gate). Same dressed 4x4 half2 core in three arms - MODE=0
// register fragments, MODE=1 groupshared half2 fragments, MODE=2 groupshared
// uint fragments unpacked on read - on the same buffers with the same work
// (see shaders/ggml_d3d12_half2_ldsprobe.hlsl). Times each arm via
// last_gpu_ms (median of 3 measured runs after a 1024-iter warmup per arm;
// the half2 probe above times a single run) and reports
// "reg_ms=X ldsh_ms=Y ldsu_ms=Z tf_reg=.. tf_ldsh=.. tf_ldsu=.." in the
// note, tf being scalar-equivalent TFLOPS over the fixed ~137 GFLOP funnel
// (65536 threads x 32768 iters x 64 FLOP). ok=1 iff all nine measured
// dispatches ran and overwrote the sentinel checksum; a measurement row, so
// rel_err stays 0. Encodes n=k=ncols=1 by convention (the probe has no
// tensor shape; the measurement travels in the note). row.gpu_ms carries the
// MODE=0 (register) time.
D3d12SelftestRow run_half2_ldsprobe_case() {
    constexpr std::uint32_t kThreads = 65536; // 256 workgroups x 256 threads
    constexpr std::uint32_t kIters = 32768;   // measured; ~137 GFLOP total
    constexpr std::uint32_t kWarmIters = 1024;
    constexpr float kSentinel = 12345.678f;
    constexpr double kFlops = 65536.0 * 32768.0 * 64.0; // threads x iters x 64
    D3d12SelftestRow row;
    row.type = "half2_ldsprobe";
    row.n = 1;
    row.k = 1;
    row.ncols = 1;
    const ggml_init_params params = {4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr,
                                     true};
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kThreads);
    ggml_tensor* output = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, kThreads);
    const std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host_buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), &kHostBuft), ggml_backend_buffer_free);
    if (!host_buffer) {
        row.error = "buffer allocation failed";
        return row;
    }
    // +/-0.05: the 16-deep accH partial stays in half range.
    std::vector<float> values(static_cast<std::size_t>(kThreads));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::uint32_t h = static_cast<std::uint32_t>(i * 2654435761u);
        values[i] = static_cast<float>(static_cast<int>(h % 2001u) - 1000) * 0.00005f;
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    output->src[0] = input; // submit_ops elem path: staged=false reads src[0]

    Gpu& g = gpu();
    const auto run_mode = [&](int mode, std::uint32_t iters, double* ms_out) {
        float sentinel = kSentinel;
        ggml_backend_tensor_set(output, &sentinel, 0, sizeof(sentinel));
        Op op{};
        op.node = output;
        op.elem = 30;
        op.mode = mode;
        op.staged = false;
        op.staged1 = false;
        op.total = kThreads;
        op.sc_d = iters;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            g.last_gpu_ms = 0.0;
            g.last_error.clear();
            ok = submit_ops(g, std::vector<Op>{op});
            *ms_out = g.last_gpu_ms;
        }
        float checksum = kSentinel;
        if (ok)
            ggml_backend_tensor_get(output, &checksum, 0, sizeof(checksum));
        return ok && std::isfinite(checksum) && checksum != kSentinel;
    };
    const auto median_ms = [&](int mode, double* ms_out) {
        std::vector<double> runs;
        bool ran = true;
        for (int i = 0; i < 3; ++i) {
            double run_ms = 0.0;
            ran = run_mode(mode, kIters, &run_ms) && ran;
            runs.push_back(run_ms);
        }
        std::nth_element(runs.begin(), runs.begin() + runs.size() / 2, runs.end());
        *ms_out = runs[runs.size() / 2];
        return ran;
    };
    double warm_ms = 0.0;
    const bool warm_reg = run_mode(0, kWarmIters, &warm_ms);
    const bool warm_ldsh = run_mode(1, kWarmIters, &warm_ms);
    const bool warm_ldsu = run_mode(2, kWarmIters, &warm_ms);
    if (!warm_reg || !warm_ldsh || !warm_ldsu)
        log_output("[xllama] d3d12be: half2_ldsprobe warmup dispatch failed\n");
    double reg_ms = 0.0;
    double ldsh_ms = 0.0;
    double ldsu_ms = 0.0;
    const bool ran_reg = median_ms(0, &reg_ms);
    const bool ran_ldsh = median_ms(1, &ldsh_ms);
    const bool ran_ldsu = median_ms(2, &ldsu_ms);
    row.d3d12_ran = ran_reg && ran_ldsh && ran_ldsu;
    row.ok = row.d3d12_ran;
    row.gpu_ms = reg_ms;
    const double tf_reg = reg_ms > 0.0 ? kFlops / (reg_ms * 1e9) : 0.0;
    const double tf_ldsh = ldsh_ms > 0.0 ? kFlops / (ldsh_ms * 1e9) : 0.0;
    const double tf_ldsu = ldsu_ms > 0.0 ? kFlops / (ldsu_ms * 1e9) : 0.0;
    char note[192];
    std::snprintf(note, sizeof(note),
                  "reg_ms=%.3f ldsh_ms=%.3f ldsu_ms=%.3f tf_reg=%.3f tf_ldsh=%.3f tf_ldsu=%.3f",
                  reg_ms, ldsh_ms, ldsu_ms, tf_reg, tf_ldsh, tf_ldsu);
    row.error = note;
    if (!row.ok)
        log_output("[xllama] d3d12be: half2_ldsprobe failed: " + gpu().last_error + "\n");
    return row;
}

// Packed F16 GEMM (elem 28; direct submit_ops, not a ggml op, so no
// dev_supports_op gate and no collector/repack yet). F16-native weights and
// F16-rounded activations in the real tower shapes (contract: n % 64 == 0,
// k % 32 == 0, ncols % 64 == 0; see shaders/ggml_d3d12_gemm_f16packed.hlsl).
// Reference in double over the F16-rounded operands (both operands dequantized
// from their F16 bytes exactly), so the gate measures the kernel's half2
// accumulation error, not the F32->F16 format error: rel <= 3e-3. gpu_ms is
// the median of kSelftestTimedRuns like run_case, and
// the success note carries tflops=<value> (the verify gate re-derives it from
// gpu_ms and the shape), mirroring the half2_probe measurement row.
D3d12SelftestRow run_gemm_f16packed_case(int n, int k, int ncols) {
    constexpr double kPackedRelTol = 3e-3;
    D3d12SelftestRow row;
    row.type = "gemm_f16packed";
    row.n = n;
    row.k = k;
    row.ncols = ncols;
    if (n % 64 != 0 || k % 32 != 0 || ncols % 64 != 0) {
        row.error = "shape violates the packed GEMM contract";
        return row;
    }
    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, ncols);
    ggml_tensor* y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, ncols);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, &kHostBuft);
    if (!buf) {
        row.error = "buffer allocation failed";
        ggml_free(ctx);
        return row;
    }
    std::mt19937 rng(1234u + static_cast<unsigned>(n + k + ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_F16, wf.data(), wq.data(), 0, n, k, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    std::vector<float> xf(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::uint8_t> xq(ggml_nbytes(x));
    ggml_quantize_chunk(GGML_TYPE_F16, xf.data(), xq.data(), 0, ncols, k, nullptr);
    ggml_backend_tensor_set(x, xq.data(), 0, xq.size());
    y->src[0] = w; // submit_ops elem 28: t0 = weights, u1 = src[1] activation
    y->src[1] = x;

    Gpu& g = gpu();
    const auto run_once = [&](double* ms_out) {
        Op op{};
        op.node = y;
        op.elem = 28;
        op.staged = false;
        op.staged1 = false;
        op.sc_d = static_cast<std::uint32_t>(n);
        op.sc_e = static_cast<std::uint32_t>(k);
        op.sc_t = static_cast<std::uint32_t>(ncols);
        op.sc_s = static_cast<std::uint32_t>(k) * 2u;
        op.eps_bits = static_cast<std::uint32_t>(k) * 2u;
        op.fa_dk = static_cast<std::uint32_t>(n);
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            g.last_gpu_ms = 0.0;
            g.last_error.clear();
            ok = submit_ops(g, std::vector<Op>{op});
            *ms_out = g.last_gpu_ms;
        }
        return ok;
    };
    double warm_ms = 0.0;
    if (!run_once(&warm_ms))
        log_output("[xllama] d3d12be: gemm_f16packed warmup dispatch failed\n");
    std::vector<double> ms;
    bool ran = true;
    for (int i = 0; i < kSelftestTimedRuns; ++i) {
        double run_ms = 0.0;
        ran = run_once(&run_ms) && ran;
        ms.push_back(run_ms);
    }
    row.d3d12_ran = ran;
    if (!ran) {
        row.error = gpu().last_error.empty() ? "submit_ops failed" : gpu().last_error;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(wq.size()) / 1e6 / row.gpu_ms : 0.0;
    const double tflops = row.gpu_ms > 0.0 ? 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                                                 static_cast<double>(ncols) / (row.gpu_ms * 1e9)
                                           : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(n) * static_cast<std::size_t>(ncols));
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));

    // Double reference over the F16-rounded operands: dequantize each operand
    // from its F16 bytes once (exact), then accumulate the dot in double.
    const auto* traits = ggml_get_type_traits(GGML_TYPE_F16);
    std::vector<float> w_ref(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    std::vector<float> x_ref(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (int r = 0; r < n; ++r)
        traits->to_float(
            wq.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(w->nb[1]),
            w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k), k);
    for (int c = 0; c < ncols; ++c)
        traits->to_float(
            xq.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(x->nb[1]),
            x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k), k);
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k);
        for (int r = 0; r < n; ++r) {
            const float* wr =
                w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
            double ref = 0.0;
            for (int i = 0; i < k; ++i)
                ref += static_cast<double>(wr[i]) * static_cast<double>(xc[i]);
            const double got = yf[static_cast<std::size_t>(c) * static_cast<std::size_t>(n) +
                                  static_cast<std::size_t>(r)];
            if (!std::isfinite(ref) || !std::isfinite(got))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(ref));
            max_diff = std::max(max_diff, std::fabs(ref - got));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= kPackedRelTol;
    char note[256];
    std::snprintf(note, sizeof(note),
                  "[xllama] d3d12be: gemm_f16packed n=%d k=%d ncols=%d gpu_ms=%.4f "
                  "tflops=%.3f rel_err=%.3g\n",
                  n, k, ncols, row.gpu_ms, tflops, row.rel_err);
    log_output(note);
    if (!row.ok) {
        row.error = finite ? "mismatch vs double reference on F16-rounded operands"
                           : "non-finite gemm_f16packed output or reference";
    } else {
        std::snprintf(note, sizeof(note), "tflops=%.3f", tflops);
        row.error = note;
    }
    return row;
}

// Register-fragment F16 GEMM (elem 29; direct submit_ops, not a ggml op, so
// no dev_supports_op gate and no collector/repack yet). Same F16-native
// operands, same 7 tower shapes and same double reference as the packed
// case above - only the kernel differs: packed half2 fragments in registers,
// no LDS operand passing (see shaders/ggml_d3d12_gemm_f16reg.hlsl;
// contract: n % 128 == 0, k % 32 == 0, ncols % 64 == 0). The RNG seed is
// identical to the packed case's so the two rows of a receipt see the same
// operands and stay directly comparable. The accumulation segmentation is
// also the packed case's (half2 lanes reduced to F32 every 32 k), so the
// tolerance stays 3e-3 and the success note carries tflops=<value>.
D3d12SelftestRow run_gemm_f16reg_case(int n, int k, int ncols) {
    constexpr double kRegRelTol = 3e-3;
    D3d12SelftestRow row;
    row.type = "gemm_f16reg";
    row.n = n;
    row.k = k;
    row.ncols = ncols;
    if (n % 128 != 0 || k % 32 != 0 || ncols % 64 != 0) {
        row.error = "shape violates the register-fragment GEMM contract";
        return row;
    }
    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, ncols);
    ggml_tensor* y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, ncols);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, &kHostBuft);
    if (!buf) {
        row.error = "buffer allocation failed";
        ggml_free(ctx);
        return row;
    }
    std::mt19937 rng(1234u + static_cast<unsigned>(n + k + ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_F16, wf.data(), wq.data(), 0, n, k, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    std::vector<float> xf(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::uint8_t> xq(ggml_nbytes(x));
    ggml_quantize_chunk(GGML_TYPE_F16, xf.data(), xq.data(), 0, ncols, k, nullptr);
    ggml_backend_tensor_set(x, xq.data(), 0, xq.size());
    y->src[0] = w; // submit_ops elem 29: t0 = weights, u1 = src[1] activation
    y->src[1] = x;

    Gpu& g = gpu();
    const auto run_once = [&](double* ms_out) {
        Op op{};
        op.node = y;
        op.elem = 29;
        op.staged = false;
        op.staged1 = false;
        op.sc_d = static_cast<std::uint32_t>(n);
        op.sc_e = static_cast<std::uint32_t>(k);
        op.sc_t = static_cast<std::uint32_t>(ncols);
        op.sc_s = static_cast<std::uint32_t>(k) * 2u;
        op.eps_bits = static_cast<std::uint32_t>(k) * 2u;
        op.fa_dk = static_cast<std::uint32_t>(n);
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            g.last_gpu_ms = 0.0;
            g.last_error.clear();
            ok = submit_ops(g, std::vector<Op>{op});
            *ms_out = g.last_gpu_ms;
        }
        return ok;
    };
    double warm_ms = 0.0;
    if (!run_once(&warm_ms))
        log_output("[xllama] d3d12be: gemm_f16reg warmup dispatch failed\n");
    std::vector<double> ms;
    bool ran = true;
    for (int i = 0; i < kSelftestTimedRuns; ++i) {
        double run_ms = 0.0;
        ran = run_once(&run_ms) && ran;
        ms.push_back(run_ms);
    }
    row.d3d12_ran = ran;
    if (!ran) {
        row.error = gpu().last_error.empty() ? "submit_ops failed" : gpu().last_error;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(wq.size()) / 1e6 / row.gpu_ms : 0.0;
    const double tflops = row.gpu_ms > 0.0 ? 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                                                 static_cast<double>(ncols) / (row.gpu_ms * 1e9)
                                           : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(n) * static_cast<std::size_t>(ncols));
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));

    // Double reference over the F16-rounded operands, as in the packed case.
    const auto* traits = ggml_get_type_traits(GGML_TYPE_F16);
    std::vector<float> w_ref(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    std::vector<float> x_ref(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (int r = 0; r < n; ++r)
        traits->to_float(
            wq.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(w->nb[1]),
            w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k), k);
    for (int c = 0; c < ncols; ++c)
        traits->to_float(
            xq.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(x->nb[1]),
            x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k), k);
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k);
        for (int r = 0; r < n; ++r) {
            const float* wr =
                w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
            double ref = 0.0;
            for (int i = 0; i < k; ++i)
                ref += static_cast<double>(wr[i]) * static_cast<double>(xc[i]);
            const double got = yf[static_cast<std::size_t>(c) * static_cast<std::size_t>(n) +
                                  static_cast<std::size_t>(r)];
            if (!std::isfinite(ref) || !std::isfinite(got))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(ref));
            max_diff = std::max(max_diff, std::fabs(ref - got));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= kRegRelTol;
    char note[256];
    std::snprintf(note, sizeof(note),
                  "[xllama] d3d12be: gemm_f16reg n=%d k=%d ncols=%d gpu_ms=%.4f "
                  "tflops=%.3f rel_err=%.3g\n",
                  n, k, ncols, row.gpu_ms, tflops, row.rel_err);
    log_output(note);
    if (!row.ok) {
        row.error = finite ? "mismatch vs double reference on F16-rounded operands"
                           : "non-finite gemm_f16reg output or reference";
    } else {
        std::snprintf(note, sizeof(note), "tflops=%.3f", tflops);
        row.error = note;
    }
    return row;
}

// Geometry 2 packed F16 GEMM (elem 31; direct submit_ops, not a ggml op, so
// no gate yet). Same F16 operands, same 7 tower shapes, same RNG seed and
// same double reference as the packed/register cases, and the same 3e-3
// gate; only the kernel differs: 64x128 supertile over LDS half2, W tile
// filled once per 64k chunk and reused across both column tiles, K_TILE=64
// reduce segmentation (see shaders/ggml_d3d12_gemm_f16lds2.hlsl;
// contract: n % 64 == 0, k % 64 == 0, ncols % 128 == 0). The success note
// carries tflops=<value>.
D3d12SelftestRow run_gemm_f16lds2_case(int n, int k, int ncols) {
    constexpr double kLds2RelTol = 3e-3;
    D3d12SelftestRow row;
    row.type = "gemm_f16lds2";
    row.n = n;
    row.k = k;
    row.ncols = ncols;
    if (n % 64 != 0 || k % 64 != 0 || ncols % 128 != 0) {
        row.error = "shape violates the geometry-2 packed GEMM contract";
        return row;
    }
    ggml_init_params ip = {};
    ip.mem_size = 8 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context* ctx = ggml_init(ip);
    if (!ctx) {
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, n);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, ncols);
    ggml_tensor* y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, ncols);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, &kHostBuft);
    if (!buf) {
        row.error = "buffer allocation failed";
        ggml_free(ctx);
        return row;
    }
    std::mt19937 rng(1234u + static_cast<unsigned>(n + k + ncols));
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_F16, wf.data(), wq.data(), 0, n, k, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    std::vector<float> xf(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (float& v : xf)
        v = uni(rng);
    std::vector<std::uint8_t> xq(ggml_nbytes(x));
    ggml_quantize_chunk(GGML_TYPE_F16, xf.data(), xq.data(), 0, ncols, k, nullptr);
    ggml_backend_tensor_set(x, xq.data(), 0, xq.size());
    y->src[0] = w; // submit_ops elem 31: t0 = weights, u1 = src[1] activation
    y->src[1] = x;

    Gpu& g = gpu();
    const auto run_once = [&](double* ms_out) {
        Op op{};
        op.node = y;
        op.elem = 31;
        op.staged = false;
        op.staged1 = false;
        op.sc_d = static_cast<std::uint32_t>(n);
        op.sc_e = static_cast<std::uint32_t>(k);
        op.sc_t = static_cast<std::uint32_t>(ncols);
        op.sc_s = static_cast<std::uint32_t>(k) * 2u;
        op.eps_bits = static_cast<std::uint32_t>(k) * 2u;
        op.fa_dk = static_cast<std::uint32_t>(n);
        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(g.mu);
            g.last_gpu_ms = 0.0;
            g.last_error.clear();
            ok = submit_ops(g, std::vector<Op>{op});
            *ms_out = g.last_gpu_ms;
        }
        return ok;
    };
    double warm_ms = 0.0;
    if (!run_once(&warm_ms))
        log_output("[xllama] d3d12be: gemm_f16lds2 warmup dispatch failed\n");
    std::vector<double> ms;
    bool ran = true;
    for (int i = 0; i < kSelftestTimedRuns; ++i) {
        double run_ms = 0.0;
        ran = run_once(&run_ms) && ran;
        ms.push_back(run_ms);
    }
    row.d3d12_ran = ran;
    if (!ran) {
        row.error = gpu().last_error.empty() ? "submit_ops failed" : gpu().last_error;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return row;
    }
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    row.gpu_ms = ms[ms.size() / 2];
    row.packed_gbs = row.gpu_ms > 0.0 ? static_cast<double>(wq.size()) / 1e6 / row.gpu_ms : 0.0;
    const double tflops = row.gpu_ms > 0.0 ? 2.0 * static_cast<double>(n) * static_cast<double>(k) *
                                                 static_cast<double>(ncols) / (row.gpu_ms * 1e9)
                                           : 0.0;
    std::vector<float> yf(static_cast<std::size_t>(n) * static_cast<std::size_t>(ncols));
    ggml_backend_tensor_get(y, yf.data(), 0, yf.size() * sizeof(float));

    // Double reference over the F16-rounded operands, as in the packed case.
    const auto* traits = ggml_get_type_traits(GGML_TYPE_F16);
    std::vector<float> w_ref(static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    std::vector<float> x_ref(static_cast<std::size_t>(k) * static_cast<std::size_t>(ncols));
    for (int r = 0; r < n; ++r)
        traits->to_float(
            wq.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(w->nb[1]),
            w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k), k);
    for (int c = 0; c < ncols; ++c)
        traits->to_float(
            xq.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(x->nb[1]),
            x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k), k);
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x_ref.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(k);
        for (int r = 0; r < n; ++r) {
            const float* wr =
                w_ref.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
            double ref = 0.0;
            for (int i = 0; i < k; ++i)
                ref += static_cast<double>(wr[i]) * static_cast<double>(xc[i]);
            const double got = yf[static_cast<std::size_t>(c) * static_cast<std::size_t>(n) +
                                  static_cast<std::size_t>(r)];
            if (!std::isfinite(ref) || !std::isfinite(got))
                finite = false;
            max_ref = std::max(max_ref, std::fabs(ref));
            max_diff = std::max(max_diff, std::fabs(ref - got));
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!finite)
        max_diff = std::numeric_limits<double>::infinity();
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && row.rel_err <= kLds2RelTol;
    char note[256];
    std::snprintf(note, sizeof(note),
                  "[xllama] d3d12be: gemm_f16lds2 n=%d k=%d ncols=%d gpu_ms=%.4f "
                  "tflops=%.3f rel_err=%.3g\n",
                  n, k, ncols, row.gpu_ms, tflops, row.rel_err);
    log_output(note);
    if (!row.ok) {
        row.error = finite ? "mismatch vs double reference on F16-rounded operands"
                           : "non-finite gemm_f16lds2 output or reference";
    } else {
        std::snprintf(note, sizeof(note), "tflops=%.3f", tflops);
        row.error = note;
    }
    return row;
}

} // namespace

// LayerNorm affine fusion: NORM -> MUL(1-D weight) -> ADD(1-D bias) in one
// dispatch. The synthetic graph mimics the vision tower chain (x in
// D3D12_Host, w/b in D3D12_Weights); the reference is computed in double.
D3d12SelftestRow run_ln_affine_case(ggml_backend_t backend) {
    constexpr int C = 768, ROWS = 1024;
    constexpr double kEps = 1e-5;
    D3d12SelftestRow row;
    row.type = "ln_affine";
    row.n = C;
    row.k = ROWS;
    row.ncols = 1;
    const ggml_init_params ip = {16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr,
                                 true};
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_w || !ctx_g) {
        if (ctx_g)
            ggml_free(ctx_g);
        if (ctx_w)
            ggml_free(ctx_w);
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, C);
    ggml_tensor* b = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, C);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, C, ROWS);
    ggml_tensor* norm = ggml_norm(ctx_g, x, static_cast<float>(kEps));
    ggml_tensor* mul = ggml_mul(ctx_g, norm, w);
    ggml_tensor* add = ggml_add(ctx_g, mul, b);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, &kHostBuft);
    auto cleanup = [&] {
        if (gbuf)
            ggml_backend_buffer_free(gbuf);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
    };
    if (!wbuf || !gbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261223u + 17u);
    std::uniform_real_distribution<float> uni(-2.f, 2.f);
    std::vector<float> wv(C), bv(C), xv(static_cast<std::size_t>(C) * ROWS);
    for (float& v : wv)
        v = uni(rng) * 0.25f + 1.0f;
    for (float& v : bv)
        v = uni(rng) * 0.1f;
    for (float& v : xv)
        v = uni(rng);
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    std::vector<double> expected(xv.size());
    for (int r = 0; r < ROWS; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * C;
        double mean = 0.0;
        for (int i = 0; i < C; ++i)
            mean += xv[base + i];
        mean /= C;
        double var = 0.0;
        for (int i = 0; i < C; ++i) {
            const double d = xv[base + i] - mean;
            var += d * d;
        }
        var /= C;
        const double inv = 1.0 / std::sqrt(var + kEps);
        for (int i = 0; i < C; ++i)
            expected[base + i] = (double(xv[base + i]) - mean) * inv * wv[i] + bv[i];
    }
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, add);
    const std::size_t before = gpu().ln_affine_seen;
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    const std::size_t engaged = gpu().ln_affine_seen - before;
    std::vector<float> got(xv.size());
    ggml_backend_tensor_get(add, got.data(), 0, got.size() * sizeof(float));
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    std::size_t bad = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]))
            finite = false;
        max_ref = std::max(max_ref, std::fabs(expected[i]));
        const double d = std::fabs(double(got[i]) - expected[i]);
        if (d > max_diff) {
            max_diff = d;
            bad = i;
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && engaged > 0 && row.rel_err <= 1e-4;
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "ln_affine diag: engaged=%zu rel=%.3g bad=%zu got=%.6f ref=%.6f got0=%.4f "
                  "ref0=%.4f",
                  engaged, row.rel_err, bad, bad < got.size() ? got[bad] : 0.f,
                  bad < got.size() ? expected[bad] : 0.0, got[0], expected[0]);
    log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    if (!row.ok)
        row.error = !finite        ? "non-finite ln_affine output"
                    : engaged == 0 ? "ln_affine fusion did not engage"
                                   : "mismatch vs double LayerNorm reference";
    cleanup();
    return row;
}

// Q8_0/Q4_K/Q6_K GEMM epilogue: bias ADD + residual ADD + GELU in one
// dispatch. Reproduces the tower/LM chain at a compact shape with bias in
// D3D12_Weights and the residual/activation in D3D12_Host.
D3d12SelftestRow run_gemm_epilogue_case(ggml_backend_t backend, ggml_type type, int N, int K,
                                        int NCOLS, const char* name) {
    D3d12SelftestRow row;
    row.type = name;
    row.n = N;
    row.k = K;
    row.ncols = NCOLS;
    const ggml_init_params ip = {16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr,
                                 true};
    ggml_context* ctx_w = ggml_init(ip);
    ggml_context* ctx_in = ggml_init(ip);
    ggml_context* ctx_g = ggml_init(ip);
    if (!ctx_w || !ctx_in || !ctx_g) {
        if (ctx_g)
            ggml_free(ctx_g);
        if (ctx_in)
            ggml_free(ctx_in);
        if (ctx_w)
            ggml_free(ctx_w);
        row.error = "context allocation failed";
        return row;
    }
    ggml_tensor* w = ggml_new_tensor_2d(ctx_w, type, K, N);
    ggml_tensor* bias = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, N);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, &kWeightsBuft);
    ggml_tensor* x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, NCOLS);
    ggml_tensor* resid = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, N, NCOLS);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, &kHostBuft);
    ggml_tensor* mm = ggml_mul_mat(ctx_g, w, x);
    ggml_tensor* add1 = ggml_add(ctx_g, mm, bias);
    ggml_tensor* add2 = ggml_add(ctx_g, add1, resid);
    ggml_tensor* out = ggml_gelu(ctx_g, add2);
    ggml_backend_buffer_t gbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_g, &kHostBuft);
    auto cleanup = [&] {
        if (gbuf)
            ggml_backend_buffer_free(gbuf);
        if (ibuf)
            ggml_backend_buffer_free(ibuf);
        if (wbuf)
            ggml_backend_buffer_free(wbuf);
        ggml_free(ctx_g);
        ggml_free(ctx_in);
        ggml_free(ctx_w);
    };
    if (!wbuf || !ibuf || !gbuf) {
        row.error = "buffer allocation failed";
        cleanup();
        return row;
    }
    std::mt19937 rng(20261223u + 99u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::vector<float> wf(static_cast<std::size_t>(N) * K);
    for (float& v : wf)
        v = uni(rng);
    std::vector<std::uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(type, wf.data(), wq.data(), 0, N, K, nullptr);
    std::vector<float> biasf(N), xf(static_cast<std::size_t>(K) * NCOLS),
        residf(static_cast<std::size_t>(N) * NCOLS);
    for (float& v : biasf)
        v = uni(rng) * 0.2f;
    for (float& v : xf)
        v = uni(rng);
    for (float& v : residf)
        v = uni(rng);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(bias, biasf.data(), 0, biasf.size() * sizeof(float));
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(resid, residf.data(), 0, residf.size() * sizeof(float));
    std::vector<float> wr(K);
    std::vector<double> expected(static_cast<std::size_t>(N) * NCOLS);
    for (int r = 0; r < N; ++r) {
        ggml_get_type_traits(type)->to_float(wq.data() + static_cast<std::size_t>(r) * w->nb[1],
                                             wr.data(), K);
        for (int c = 0; c < NCOLS; ++c) {
            double sum = 0.0;
            const float* xc = xf.data() + static_cast<std::size_t>(c) * K;
            for (int kk = 0; kk < K; ++kk)
                sum += double(wr[kk]) * double(xc[kk]);
            const double v = sum + biasf[r] + residf[static_cast<std::size_t>(c) * N + r];
            const double t = 0.7978845608 * v * (1.0 + 0.044715 * v * v);
            const double th = 1.0 - 2.0 / (std::exp(2.0 * t) + 1.0);
            expected[static_cast<std::size_t>(c) * N + r] = 0.5 * v * (1.0 + th);
        }
    }
    ggml_cgraph* gf = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf, out);
    const std::size_t before = gpu().gemm_epi_seen;
    row.d3d12_ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (!row.d3d12_ran) {
        row.error = gpu().last_error.empty() ? "graph_compute failed" : gpu().last_error;
        cleanup();
        return row;
    }
    row.gpu_ms = gpu().last_gpu_ms;
    const std::size_t engaged = gpu().gemm_epi_seen - before;
    std::vector<float> got(expected.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    double max_ref = 0.0, max_diff = 0.0;
    bool finite = true;
    std::size_t bad = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]))
            finite = false;
        max_ref = std::max(max_ref, std::fabs(expected[i]));
        const double d = std::fabs(double(got[i]) - expected[i]);
        if (d > max_diff) {
            max_diff = d;
            bad = i;
        }
    }
    row.rel_err = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    row.ok = finite && engaged > 0 && row.rel_err <= 1e-4;
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "gemm_epilogue diag: engaged=%zu rel=%.3g bad=%zu got=%.6f ref=%.6f got0=%.4f "
                  "ref0=%.4f",
                  engaged, row.rel_err, bad, bad < got.size() ? got[bad] : 0.f,
                  bad < got.size() ? expected[bad] : 0.0, got[0], expected[0]);
    log_output(std::string("[xllama] d3d12be: ") + msg + "\n");
    if (!row.ok)
        row.error = !finite        ? "non-finite gemm_epilogue output"
                    : engaged == 0 ? "gemm epilogue fusion did not engage"
                                   : "mismatch vs double GEMM reference";
    cleanup();
    return row;
}

void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out) {
    if (!out)
        return;
    if (!ggml_d3d12_register()) {
        D3d12SelftestRow r;
        r.type = "-";
        r.error = gpu().error.empty() ? "d3d12 backend unavailable" : gpu().error;
        out->push_back(std::move(r));
        return;
    }
    ggml_backend_t backend = dev_init_backend(&kDevice, nullptr);
    // The selftest exercises every kernel; the vision bring-up mask only
    // applies to model graphs.
    gpu().elem_mask = 0xFFu;
    // The headless selftest has no GGUF model to set the architecture; expose
    // the qwen35 shortconv fusion so its synthetic cases prove engagement.
    const model_arch_t saved_arch = get_model_arch();
    set_model_arch(static_cast<model_arch_t>(LLM_ARCH_QWEN35));
    const std::string selected = read_local_text("d3d12-selftest-cases.txt");
    const bool no_filter = selected.find_first_not_of(" \t\r\n,") == std::string::npos;
    const auto include = [&](const char* type, int n = 0, int k = 0, int ncols = 0) {
        return no_filter || d3d12_selftest_cases_match(selected, type, n, k, ncols);
    };
    if (gpu().bias_add && include("add_f32"))
        out->push_back(run_bias_add_case(backend));
    if (gpu().mulbcast_ready && include("bcast")) {
        out->push_back(run_bcast_case(backend, "bcast", 576, 64, false, &kHostBuft, &kHostBuft));
        out->push_back(run_bcast_case(backend, "bcast", 768, 1024, false, &kHostBuft, &kHostBuft));
        // Production: the norm weight lives in D3D12_Weights; the text norm
        // input is either a host activation or a CPU tensor the collector
        // stages. 3072 is the reference n_embd, 1152 the clip LayerNorm width.
        out->push_back(
            run_bcast_case(backend, "bcast_w", 3072, 1, false, &kWeightsBuft, &kHostBuft));
        out->push_back(
            run_bcast_case(backend, "bcast_w", 1152, 1024, false, &kWeightsBuft, &kHostBuft));
        out->push_back(run_bcast_case(backend, "bcast_cpu", 3072, 1, false, &kWeightsBuft,
                                      ggml_backend_cpu_buffer_type()));
    }
    if (gpu().mulbcast_ready && include("bcast_inplace"))
        out->push_back(run_bcast_inplace_case(backend));
    if (gpu().addbcast_ready && include("bcast_add")) {
        out->push_back(
            run_bcast_case(backend, "bcast_add", 1152, 1024, true, &kHostBuft, &kHostBuft));
        out->push_back(
            run_bcast_case(backend, "bcast_add_w", 1152, 1024, true, &kWeightsBuft, &kHostBuft));
        out->push_back(run_bcast_case(backend, "bcast_add_cpu", 3072, 1, true, &kWeightsBuft,
                                      ggml_backend_cpu_buffer_type()));
    }
    if (gpu().upscale_ready && include("upscale"))
        out->push_back(run_upscale_case(backend));
    if (gpu().im2col_patch_ready && include("im2col_patch"))
        out->push_back(run_im2col_patch_case(backend));
    if (gpu().f32x_gemm_f16_swapped_ready && include("f16_swapped"))
        out->push_back(run_swapped_f16_case(backend));
    // The first ROPE of the process, before any matmul has allocated the staging
    // buffer: its cos/sin table is the first thing staged there.
    if (gpu().rope && include("rope")) {
        log_cold_scratch("rope");
        out->push_back(run_rope_case(backend, kD3d12RopeModeNeox, false, 128, 16, 1, 128));
    }
    // Shapes of the D2 target models; q6_k 2048x11008 has 2-byte-aligned rows.
    const SelftestCase cases[] = {
        {GGML_TYPE_Q4_0, "q4_0", 8192, 2048, 1},
        {GGML_TYPE_Q4_0, "q4_0", 2048, 8192, 1},
        {GGML_TYPE_Q4_K, "q4_k", 11008, 2048, 1},
        {GGML_TYPE_Q4_K, "q4_k", 2048, 11008, 1},
        // Reference text shapes (Q4_K_M): QKV K=N=3072, FFN 9216x3072,
        // down 3072x9216, and the 31-token prefill GEMM. None of the older
        // cases covered K=3072 or K=9216.
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 1},
        {GGML_TYPE_Q4_K, "q4_k", 9216, 3072, 1},
        {GGML_TYPE_Q4_K, "q4_k", 3072, 9216, 1},
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 31},
        {GGML_TYPE_Q4_K, "q4_k", 9216, 3072, 31},
        // Short-prefill and narrow widths: the 8/16-column tiles.
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 8},
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 16},
        {GGML_TYPE_Q4_K, "q4_k", 9216, 3072, 8},
        {GGML_TYPE_Q4_K, "q4_k", 9216, 3072, 16},
        {GGML_TYPE_Q6_K, "q6_k", 9216, 3072, 8},
        {GGML_TYPE_Q6_K, "q6_k", 9216, 3072, 16},
        {GGML_TYPE_Q6_K, "q6_k", 3072, 9216, 31},
        // ncols >= kD3d12GemmTile (64) takes the tiled GEMM shader.
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 64},
        // Prefill ubatch 256 in the production shapes (tile-64 GEMM):
        // QKV/O 3072x3072, gate/up 9216x3072, down 3072x9216.
        {GGML_TYPE_Q4_K, "q4_k", 3072, 3072, 256},
        {GGML_TYPE_Q4_K, "q4_k", 9216, 3072, 256},
        {GGML_TYPE_Q4_K, "q4_k", 3072, 9216, 256},
        {GGML_TYPE_Q6_K, "q6_k", 2048, 11008, 1},
        {GGML_TYPE_Q6_K, "q6_k", 65536, 1024, 1},
        {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 7},
        {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 7},
        {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 7},
        {GGML_TYPE_Q4_0, "q4_0", 1024, 1024, 512},
        {GGML_TYPE_Q4_K, "q4_k", 1024, 1024, 512},
        {GGML_TYPE_Q6_K, "q6_k", 1024, 1024, 512},
        // VisionPsy2 LM shapes at ncols=304, the single-batch prefill width
        // (tile-64 GEMM, last column tile padded): all five projections.
        // Q6_K and Q4_K share these shapes; rows with N>=2048 dispatch the
        // 128-row Q4_K tile when d3d12-gemm-tile128.txt = 1 (1024/512 stay
        // 64x64).
        {GGML_TYPE_Q6_K, "q6_k", 6144, 1024, 304},
        {GGML_TYPE_Q6_K, "q6_k", 2048, 1024, 304},
        {GGML_TYPE_Q6_K, "q6_k", 1024, 2048, 304},
        {GGML_TYPE_Q6_K, "q6_k", 4096, 1024, 304},
        {GGML_TYPE_Q6_K, "q6_k", 512, 1024, 304},
        {GGML_TYPE_Q4_K, "q4_k", 6144, 1024, 304},
        {GGML_TYPE_Q4_K, "q4_k", 2048, 1024, 304},
        {GGML_TYPE_Q4_K, "q4_k", 1024, 2048, 304},
        {GGML_TYPE_Q4_K, "q4_k", 4096, 1024, 304},
        {GGML_TYPE_Q4_K, "q4_k", 512, 1024, 304},
        {GGML_TYPE_Q5_K, "q5_k", 11008, 2048, 1},
        {GGML_TYPE_Q5_K, "q5_k", 2048, 11008, 1},
        {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 7},
        {GGML_TYPE_Q5_K, "q5_k", 1024, 1024, 512},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 2048, 2048, 1},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 7},
        {GGML_TYPE_IQ4_XS, "iq4_xs", 1024, 1024, 512},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 2048, 2048, 1},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 1024, 1024, 7},
        // 98-byte rows, 2-byte aligned. Correctness only: packed GB/s is not
        // a throughput signal (d3d12_selftest_speed_gated).
        {GGML_TYPE_IQ3_XXS, "iq3_xxs", 3, 256, 1},
        // Vision LLM (SmolVLM-256M Q8_0) shapes: K=576 is three 256-chunks
        // with a 64-element tail, which is where the per-block guard in the
        // q8_0 MMV matters. ncols=64 exercises the GEMM path.
        {GGML_TYPE_Q8_0, "q8_0", 576, 576, 1},
        {GGML_TYPE_Q8_0, "q8_0", 576, 576, 8},
        {GGML_TYPE_Q8_0, "q8_0", 576, 576, 16},
        {GGML_TYPE_Q8_0, "q8_0", 576, 576, 24},
        {GGML_TYPE_Q8_0, "q8_0", 576, 576, 64},
        {GGML_TYPE_Q8_0, "q8_0", 192, 576, 1},
        {GGML_TYPE_Q8_0, "q8_0", 1536, 576, 64},
        {GGML_TYPE_Q8_0, "q8_0", 576, 1536, 1},
        // The real output projection is N=49280, K=576 (tied token_embd). The
        // argument order is n first, k second; the reverse shape is not a
        // model matmul.
        {GGML_TYPE_Q8_0, "q8_0", 49280, 576, 1},
        // Vision tower shapes (768-wide ViT @256 patches, merger @64): the
        // 64-column GEMM tile with K=768/3072, where w_row_bytes%8==0 makes
        // the per-block alignment cycle exercise both Q8_0 fill paths
        // (aligned Load2 for blk%4==3, ld32u funnel otherwise).
        {GGML_TYPE_Q8_0, "q8_0", 2304, 768, 256},
        {GGML_TYPE_Q8_0, "q8_0", 3072, 768, 256},
        {GGML_TYPE_Q8_0, "q8_0", 768, 3072, 256},
        {GGML_TYPE_Q8_0, "q8_0", 3072, 3072, 64},
        // The same tower shapes at the production 1024 columns, plus a
        // 65-row ragged case that exercises the row clamp off-tile. With
        // d3d12-gemm-q8super.txt=1, the 1024-column rows exercise the
        // supertile; the 64-column and ragged rows keep the fallback path.
        {GGML_TYPE_Q8_0, "q8_0", 768, 768, 1024},
        {GGML_TYPE_Q8_0, "q8_0", 2304, 768, 1024},
        {GGML_TYPE_Q8_0, "q8_0", 768, 3072, 1024},
        {GGML_TYPE_Q8_0, "q8_0", 3072, 768, 1024},
        {GGML_TYPE_Q8_0, "q8_0", 65, 768, 64},
        // F16 is the mmproj/vision-weight path; K=4304 ends with a 16-element
        // tail that only lanes 0..12 of the last chunk may read.
        {GGML_TYPE_F16, "f16", 1152, 4304, 1},
        {GGML_TYPE_F16, "f16", 1152, 4304, 64},
    };
    const bool vision_mm = gpu().vision && gpu().f32x;
    bool warned_vision_mm = false;
    for (const auto& sc : cases) {
        if (!d3d12_optional_mmv_ready(sc.type, gpu().optional_mmv) ||
            !include(sc.name, sc.n, sc.k, sc.ncols))
            continue;
        if ((sc.type == GGML_TYPE_Q8_0 || sc.type == GGML_TYPE_F16) && !vision_mm) {
            if (!warned_vision_mm) {
                log_output("[xllama] d3d12be: q8_0/f16 cases need d3d12-vision.txt and "
                           "d3d12-f32x.txt\n");
                warned_vision_mm = true;
            }
            continue;
        }
        out->push_back(run_case(backend, sc));
    }
    if (include("get_rows")) {
        out->push_back(run_get_rows_case(backend, 151936, 2048)); // Coder-3B tied token_embd
        out->push_back(run_get_rows_case(backend, 65536, 1024));  // a 65536-row embedding
    }
    if (gpu().get_rows_f32_ready && include("get_rows_kv", 2048, 1024, 6)) {
        // F32 rows read from the D3D12 KV buffer (recurrent cache state):
        // the LM cache_r/cache_s GET_ROWS that used to be CPU islands.
        out->push_back(run_get_rows_case(backend, 2048, 1024, GGML_TYPE_F32, &kKvBuft));
    }
    if (gpu().get_rows_f32_ready && include("get_rows_host", 2048, 1024, 6)) {
        // The scheduler-admitted production path also reads the mapped host
        // heap for recurrent state and activations.
        out->push_back(run_get_rows_case(backend, 2048, 1024, GGML_TYPE_F32, &kHostBuft));
    }
    if (gpu().get_rows_f32_ready && include("get_rows_host_tail", 2048, 768, 6)) {
        // 768 is a multiple of the 256-float gate chunk but not of the 1024-
        // float float4 group, exercising the early-return tail threads.
        out->push_back(run_get_rows_case(backend, 2048, 768, GGML_TYPE_F32, &kHostBuft));
    }
    if (gpu().get_rows_q4k_ready && (include("get_rows") || include("get_rows_q4_k"))) {
        // VisionPsy2 tied token_embd: Q4_K at K=1024; n reuses the 65536-row
        // shape above.
        out->push_back(run_get_rows_case(backend, 65536, 1024, GGML_TYPE_Q4_K));
    }
    // ROPE (d3d12-rope.txt): head_dim 128, q (16 heads) and GQA k (2), decode and
    // a 512-token ubatch; NEOX (Qwen2.5) and NORMAL; in-place and staged input.
    for (const int mode : {kD3d12RopeModeNeox, kD3d12RopeModeNormal}) {
        if (!gpu().rope || !include("rope"))
            break;
        if (mode != kD3d12RopeModeNeox) // the NEOX decode q row ran first, above
            out->push_back(run_rope_case(backend, mode, false, 128, 16, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 1, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 2, 512, 128));
        out->push_back(run_rope_case(backend, mode, true, 128, 16, 7, 128));
        out->push_back(run_rope_case(backend, mode, false, 128, 4, 3, 64)); // n_dims < head_dim
    }
    // Prefill FA (generic, N > 1): only when the d128 F16 PSO was built, which
    // needs d3d12-flash-attn.txt at backend init. Without it the case would
    // fail in submit_ops (missing PSO), not skip.
    if (gpu().fa_d128_ready && include("flash_attn"))
        out->push_back(run_flash_attn_case(backend, 128, 32, 8, 256, "flash_attn"));
    // Tower FA (d=64, H=12, T=1024, bidirectional, with the F32->F16 casts):
    // needs the d64 F16 PSO and the cast PSO, both under their knobs.
    if (gpu().fa_ready && gpu().cpy_f32_f16_ready && include("flash_attn_tower"))
        out->push_back(run_flash_attn_tower_case(backend));
    // dk=256 (VisionPsy2 LM attention): 8 Q / 2 KV GQA heads, causal mask,
    // 64-token and full 304-token KV shapes. Same manual F16 reference and
    // 1e-4 tolerance as the dk=128 case above.
    if (gpu().fa_d256_ready && include("flash_attn_d256")) {
        out->push_back(run_flash_attn_case(backend, 256, 8, 2, 64, "flash_attn_d256"));
        out->push_back(run_flash_attn_case(backend, 256, 8, 2, 304, "flash_attn_d256"));
    }
    if (gpu().fa_d256_dec_ready && include("flash_attn_d256_dec")) {
        out->push_back(
            run_flash_attn_d256_decode_case(backend, 304, 200, "flash_attn_d256_dec"));
        out->push_back(
            run_flash_attn_d256_decode_case(backend, 304, 304, "flash_attn_d256_dec"));
    }
    if (gpu().gdn_prefill_ready && include("gdn_prefill"))
        out->push_back(run_gdn_prefill_case(backend));
    // GDN decode (elem 21 v2 at T == 1): only behind the decode knob and a
    // ready v2 PSO, mirroring the production gate. The bare "gdn_decode"
    // cases token selects all three rows via the matcher prefix rule.
    if (gpu().gdn_prefill_ready && gpu().gdn_decode && gpu().gdn_prefill_v2 &&
        gpu().gdn_prefill_v2_ready) {
        if (include("gdn_decode", 128, 16, 1))
            out->push_back(run_gdn_decode_case(backend, 1));
        if (include("gdn_decode_b2", 128, 16, 1))
            out->push_back(run_gdn_decode_case(backend, 2));
        if (include("gdn_decode_chain", 128, 16, 264))
            out->push_back(run_gdn_decode_chain_case(backend));
    }
    // Fused shortconv (elem 12/13): only behind the fused PSOs, mirroring
    // the production gate (knob + kv_ops_ready + ssmconv at init). The bare
    // "shortconv_fused" token selects all six taps/T rows.
    if (gpu().shortconv_fused_ready && gpu().kv_ops_ready && gpu().ssmconv_ready) {
        for (const int taps : {3, 4}) {
            for (const int toks : {1, 2, 304}) {
                if (include("shortconv_fused", 256, taps, toks))
                    out->push_back(run_shortconv_fused_case(backend, taps, toks));
            }
        }
    }
    // Fused shortconv over the build_rs pattern: additionally needs the
    // F32 GET_ROWS kernel (the gather) and the FILL kernel (the rs_z
    // zeroing), mirroring the production gates for those nodes.
    if (gpu().shortconv_fused_ready && gpu().kv_ops_ready && gpu().ssmconv_ready &&
        gpu().get_rows_f32_ready && gpu().fill_ready && (gpu().elem_mask & 128u) != 0) {
        for (const int taps : {3, 4}) {
            for (const int toks : {1, 2, 304}) {
                if (include("shortconv_fused_rs", 256, taps, toks))
                    out->push_back(run_shortconv_fused_rs_case(backend, taps, toks));
            }
        }
    }
    if (gpu().rope_vision_ready && include("rope_vision"))
        out->push_back(run_rope_vision_case(backend));
    // LM ROPE (dk=256, 8 Q heads): mode 8 chunked sections at 64/304 tokens,
    // plus the upstream Qwen3.5 IMROPE shape (n_dims=64, tail copied).
    if (gpu().rope_mrope_ready && include("rope_mrope")) {
        const int s8[4] = {16, 16, 16, 16};
        out->push_back(
            run_rope_mrope_case(backend, GGML_ROPE_TYPE_MROPE, 128, s8, 64, "rope_mrope"));
        out->push_back(
            run_rope_mrope_case(backend, GGML_ROPE_TYPE_MROPE, 128, s8, 304, "rope_mrope"));
    }
    if (gpu().rope_mrope_ready && include("rope_imrope")) {
        const int s40[4] = {11, 11, 10, 0};
        out->push_back(
            run_rope_mrope_case(backend, GGML_ROPE_TYPE_IMROPE, 64, s40, 304, "rope_imrope"));
    }
    if (gpu().softplus_ready && include("softplus"))
        out->push_back(run_softplus_case(backend));
    if (gpu().sigmoid_ready && include("sigmoid"))
        out->push_back(run_sigmoid_case(backend));
    // SCALE (elem==25): the dense case drives the bias parameter; the chained
    // case is the production GDN-l2 shape (RMS_NORM over the strided 4D view,
    // then SCALE 1/sqrt(128)), so it also needs the rmsnorm PSO and bit0.
    if (gpu().scale_ready && (gpu().elem_mask & 64u) != 0 && include("scale"))
        out->push_back(run_scale_case(backend));
    if (gpu().scale_ready && gpu().rmsnorm_ready && (gpu().elem_mask & 64u) != 0 &&
        (gpu().elem_mask & 1u) != 0 && include("scale_gdn"))
        out->push_back(run_scale_gdn_case(backend));
    // FILL (elem==27): dense case at the unary shape, plus the production
    // cache_s shape [128, 16, 64]. Both behind the fill PSO and bit7.
    if (gpu().fill_ready && (gpu().elem_mask & 128u) != 0 && include("fill"))
        out->push_back(run_fill_case(backend));
    if (gpu().fill_ready && (gpu().elem_mask & 128u) != 0 && include("fill_cache", 128, 16, 64))
        out->push_back(run_fill_cache_case(backend));
    // Zero-element CPY + FILL: the collector skips both without
    // dispatching, but the CPY branch still refuses the graph unless
    // kv-ops is ready, so mirror the production gates.
    if (gpu().kv_ops_ready && gpu().fill_ready && (gpu().elem_mask & 128u) != 0 &&
        include("cpy_fill_zero", 128, 0, 0))
        out->push_back(run_zero_elem_case(backend));
    // half2 probe (elem 26): emitted when both probe PSOs exist, which
    // needs the elementwise block at init (d3d12-elementwise.txt). Direct
    // submit_ops measurement, no ggml graph; see run_half2_probe_case.
    if (gpu().half2_probe_ready && include("half2_probe", 1, 1, 1))
        out->push_back(run_half2_probe_case());
    // half2 LDS probe (elem 30): emitted when all three
    // ldsprobe PSOs exist, which needs the elementwise block at init
    // (d3d12-elementwise.txt). Direct submit_ops measurement, no ggml graph;
    // see run_half2_ldsprobe_case.
    if (gpu().half2_ldsprobe_ready && include("half2_ldsprobe", 1, 1, 1))
        out->push_back(run_half2_ldsprobe_case());
    // Packed F16 GEMM (elem 28): emitted when its PSO exists, which
    // needs the elementwise block at init (d3d12-elementwise.txt). Direct
    // submit_ops on the 7 real tower shapes (the four @1024 first); no
    // production gate/repack/collector routes here.
    if (gpu().gemm_f16packed_ready) {
        const int packed_shapes[][3] = {{2304, 768, 1024}, {768, 768, 1024},  {3072, 768, 1024},
                                        {768, 3072, 1024}, {3072, 3072, 256}, {1024, 3072, 256},
                                        {2304, 768, 256}};
        for (const auto& s : packed_shapes) {
            if (include("gemm_f16packed", s[0], s[1], s[2]))
                out->push_back(run_gemm_f16packed_case(s[0], s[1], s[2]));
        }
    }
    // Register-fragment F16 GEMM (elem 29): the same 7 tower shapes as the
    // packed case, emitted when its PSO exists (elementwise block at init).
    // No production gate/repack/collector routes here.
    if (gpu().gemm_f16reg_ready) {
        const int reg_shapes[][3] = {{2304, 768, 1024}, {768, 768, 1024},  {3072, 768, 1024},
                                     {768, 3072, 1024}, {3072, 3072, 256}, {1024, 3072, 256},
                                     {2304, 768, 256}};
        for (const auto& s : reg_shapes) {
            if (include("gemm_f16reg", s[0], s[1], s[2]))
                out->push_back(run_gemm_f16reg_case(s[0], s[1], s[2]));
        }
    }
    // Geometry 2 packed F16 GEMM (elem 31): the same 7 tower shapes as the
    // packed/register cases (same seed), emitted when its PSO exists
    // (elementwise block at init).
    if (gpu().gemm_f16lds2_ready) {
        const int lds2_shapes[][3] = {{2304, 768, 1024}, {768, 768, 1024},  {3072, 768, 1024},
                                      {768, 3072, 1024}, {3072, 3072, 256}, {1024, 3072, 256},
                                      {2304, 768, 256}};
        for (const auto& s : lds2_shapes) {
            if (include("gemm_f16lds2", s[0], s[1], s[2]))
                out->push_back(run_gemm_f16lds2_case(s[0], s[1], s[2]));
        }
    }
    // RMS_NORM (elem==1): dense fused regression, the Q+gate strided fused
    // shape (prefill and T=1 decode), the strided unfused generic dispatch,
    // and the GDN-like 4D view. All behind the same rmsnorm PSO/elem bit0
    // the production gate uses; no extra knob.
    if (gpu().rmsnorm_ready && (gpu().elem_mask & 1u) != 0) {
        if (include("rmsnorm", 256, 8, 304))
            out->push_back(run_rmsnorm_case(backend, "rmsnorm", 256, 8, 304, 0, true));
        if (include("rmsnorm_strided", 256, 8, 304))
            out->push_back(run_rmsnorm_case(backend, "rmsnorm_strided", 256, 8, 304, 1, true));
        if (include("rmsnorm_strided", 256, 8, 1))
            out->push_back(run_rmsnorm_case(backend, "rmsnorm_strided", 256, 8, 1, 1, true));
        if (include("rmsnorm_strided_unfused", 256, 8, 304))
            out->push_back(
                run_rmsnorm_case(backend, "rmsnorm_strided_unfused", 256, 8, 304, 1, false));
        if (include("rmsnorm_strided", 128, 16, 64))
            out->push_back(run_rmsnorm_case(backend, "rmsnorm_strided", 128, 16, 64, 2, false));
    }
    if (gpu().vision && gpu().ln_affine && gpu().ln_ready && gpu().t1_param >= 0 &&
        gpu().t2_param >= 0 && include("ln_affine"))
        out->push_back(run_ln_affine_case(backend));
    if (gpu().vision && gpu().gemm_epilogue && gpu().f32x && gpu().gemm_q80_fast_ready &&
        gpu().t1_param >= 0 && gpu().t2_param >= 0 && include("gemm_epilogue"))
        out->push_back(
            run_gemm_epilogue_case(backend, GGML_TYPE_Q8_0, 64, 768, 64, "gemm_epilogue"));
    if (gpu().vision && gpu().gemm_epilogue && gpu().f32x && gpu().gemm_pipe &&
        gpu().gemm_vec != 0 && gpu().gemm_vec_q4k_ready && gpu().t1_param >= 0 &&
        gpu().t2_param >= 0 && include("gemm_epilogue_q4k"))
        out->push_back(
            run_gemm_epilogue_case(backend, GGML_TYPE_Q4_K, 64, 1024, 64, "gemm_epilogue_q4k"));
    if (gpu().vision && gpu().gemm_epilogue && gpu().f32x && gpu().gemm_pipe &&
        gpu().gemm_vec != 0 && gpu().gemm_vec_q6k_ready && gpu().t1_param >= 0 &&
        gpu().t2_param >= 0 && include("gemm_epilogue_q6k"))
        out->push_back(
            run_gemm_epilogue_case(backend, GGML_TYPE_Q6_K, 64, 1024, 64, "gemm_epilogue_q6k"));
    if (!no_filter && out->empty())
        log_output("[xllama] d3d12be: no cases matched d3d12-selftest-cases.txt\n");
    set_model_arch(saved_arch);
    ggml_backend_free(backend);
}

} // namespace xllama

    #endif // _WIN32

#endif // XLLAMA_USE_LLAMA
