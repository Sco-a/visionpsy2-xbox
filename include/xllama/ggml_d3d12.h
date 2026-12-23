// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// ggml backend "d3d12" — GGUF GPU decode D2 (docs/gguf-gpu-decode.md).
//
// A GPU-type ggml device, registered at runtime, that runs MUL_MAT with
// Q4_0 / Q4_K / Q6_K / Q5_K / IQ4_XS / IQ3_XXS weights, GET_ROWS from a Q6_K
// weight, the F32 bias ADD after a projection and (opt-in) plain F32 ROPE on
// our D3D12 compute shaders; matmul inputs are quantized to q8 on the CPU
// first, exactly as the CPU backend does.
// Two buffer types:
//   D3D12_Weights  DEFAULT heap, holds matmul weights (exposed as an extra buft)
//   D3D12_Host     CUSTOM WRITE_BACK heap, is_host — the device default buft, so
//                  the scheduler's activations are CPU-visible: CPU<->GPU copies
//                  are memcpy and the CPU reads results in place.
// supports_op accepts an op only when its weight already lives in
// D3D12_Weights, which steers llama.cpp's per-weight buft probe past the host
// buft; every other op and weight falls back to the CPU.
//
// This header is WinRT- and D3D12-free: the pure rules below are host-tested on
// Linux, where ggml_d3d12_register() returns false.
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

// Model architecture type (matches llm_arch from llama-arch.h).
// Using int to avoid including llama-arch.h in this header.
using model_arch_t = int;
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"

namespace xllama {

// Rows per thread group and threads per group of every mmv kernel
// (shaders/ggml_d3d12_mmv_*.hlsl).
inline constexpr int kD3d12MmvRows = 4;
// Threads per group: 64 or 128, chosen per matmul by d3d12_mm_threads(). 16
// threads share one 256-element chunk, so threads/16 chunks are in flight.
inline constexpr int kD3d12MmvThreadsShort = 64;
inline constexpr int kD3d12MmvThreadsLong = 128;
inline constexpr int kD3d12LongKChunks = 16; // K >= 4096 → 128 threads
// Every kernel walks K in 256-element chunks (one Q4_K/Q6_K super-block, eight
// Q4_0 blocks).
inline constexpr int kD3d12Chunk = 256;
inline constexpr std::uint32_t kD3d12MaxGroups = 65535;

// Weight types the backend runs when their pipelines exist.
bool d3d12_weight_type_supported(ggml_type t);

// PSO slots 0–2 (Q4_0, Q4_K, Q6_K) are required at backend init. Slots 3–5
// (Q5_K, IQ4_XS, IQ3_XXS) are optional: one failed CreateComputePipelineState
// leaves that type on the CPU and keeps the rest of the backend.
inline constexpr unsigned kD3d12OptionalMmvQ5K = 1u << 0;
inline constexpr unsigned kD3d12OptionalMmvIq4Xs = 1u << 1;
inline constexpr unsigned kD3d12OptionalMmvIq3Xxs = 1u << 2;
inline constexpr unsigned kD3d12OptionalMmvAll =
    kD3d12OptionalMmvQ5K | kD3d12OptionalMmvIq4Xs | kD3d12OptionalMmvIq3Xxs;

inline unsigned d3d12_optional_mmv_bit(ggml_type t) {
    switch (t) {
    case GGML_TYPE_Q5_K:
        return kD3d12OptionalMmvQ5K;
    case GGML_TYPE_IQ4_XS:
        return kD3d12OptionalMmvIq4Xs;
    case GGML_TYPE_IQ3_XXS:
        return kD3d12OptionalMmvIq3Xxs;
    default:
        return 0;
    }
}

inline bool d3d12_optional_mmv_ready(ggml_type t, unsigned ready) {
    const unsigned bit = d3d12_optional_mmv_bit(t);
    return bit == 0 || (ready & bit) != 0;
}

// 3×256 IQ3_XXS is a 98-byte unaligned-row correctness case. Packed GB/s is
// launch-overhead dominated, so the decode speed gate skips it.
inline bool d3d12_selftest_speed_gated(std::string_view type, int n, int k, int ncols) {
    if (ncols != 1)
        return false;
    return !(type == "iq3_xxs" && n == 3 && k == 256);
}

// Packed decode GB/s floors (scripts/bench-d3d12-selftest.sh, same numbers).
// Q4 / Q5 / Q6 / IQ4_XS stay at the STREAM-class 100 GB/s kill. IQ3_XXS
// decodes a 256-entry grid per nibble, so it is compute-bound: the 55 GB/s
// floor is measured, not a target. It is derived from the committed Series S
// receipt bench/results/d3d12-selftest-151804d-20261124.csv (IQ3_XXS 2048×2048
// = 61.89 GB/s packed at 151804d), with about 11% margin for run-to-run
// variance (two pre-optimisation runs differed by about 1–2%) and for
// thermal/clock noise. A kernel regression below 55 GB/s fails. These floors
// are a gate, not a product speed claim.
inline constexpr double kD3d12SelftestDecodeMinGbs = 100.0;
inline constexpr double kD3d12SelftestIq3XxsDecodeMinGbs = 55.0;

inline double d3d12_selftest_decode_min_gbs(std::string_view type) {
    if (type == "iq3_xxs")
        return kD3d12SelftestIq3XxsDecodeMinGbs;
    return kD3d12SelftestDecodeMinGbs;
}

// What supports_op sees, as plain data (no ggml_tensor needed in tests).
struct D3d12MatmulDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // weight [K, N]
    std::int64_t ne10 = 0, ne11 = 0, ne12 = 1, ne13 = 1; // activations [K, M]
    ggml_type src1_type = GGML_TYPE_F32;
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_contiguous = true;
    bool src1_contiguous = true;
    bool src0_in_weight_buffer = false; // weight lives in a D3D12_Weights buffer
};

// The MUL_MAT rules of supports_op. `optional_ready` is the mask of optional
// MMV pipelines that created (kD3d12OptionalMmvAll when every shader loaded).
bool d3d12_mm_supported(const D3d12MatmulDesc& d, unsigned optional_ready = kD3d12OptionalMmvAll);

struct D3d12Dispatch {
    std::uint32_t groups_x = 0; // ceil(N / kD3d12MmvRows)
    std::uint32_t groups_y = 0; // one per activation column (0: nothing to run)
    bool ok = false;            // within the 65535 group limit
};

// `cols2` selects the opt-in two-columns-per-group kernel: groups_y becomes
// ceil(ncols/2) and the shader's pad0 root constant carries ncols. ncols <= 1
// always uses the single-column geometry.
D3d12Dispatch d3d12_mm_dispatch(std::int64_t n, std::int64_t ncols, bool cols2 = false);

// Kernel width for a K: 128 threads (8 chunks in flight) once K has at least
// kD3d12LongKChunks chunks, else 64 — measured both ways in D2a runs 1 and 2.
int d3d12_mm_threads(std::int64_t k);

// Activations go to the GPU the way the CPU backend feeds its own vec_dot:
// quantized by ggml's from_float of the weight's vec_dot type (Q4_0 → q8_0,
// Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_XXS → q8_K), one row of ggml blocks per
// column. The kernels then
// sum integers exactly, so GPU and CPU differ only in float summation order
// (#312: f32 activations changed greedy text).
ggml_type d3d12_activation_type(ggml_type weight);
void d3d12_quantize_activations(ggml_type weight, const float* x, std::size_t x_stride, int k,
                                int ncols, std::uint8_t* out);

// Host emulation of the shaders' per-thread lane mapping, unaligned loads and
// algebra, on activations quantized as above: y[c*y_stride + r] ≈ W[r,:] · x_c.
// `w` holds N rows of `w_row_bytes` packed ggml blocks. Tests and the console
// selftest compare against the CPU backend's vec_dot.
void d3d12_mmv_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes, const float* x,
                       std::size_t x_stride, float* y, std::size_t y_stride, int n, int k,
                       int ncols);

// --- GET_ROWS on a weight in D3D12_Weights (#309) ---
// A tied model reuses token_embd as the lm_head; llama.cpp then keeps the
// input copy on the CPU and duplicates the tensor into D3D12_Weights. With
// GET_ROWS on the GPU the embedding can live in D3D12_Weights once.

// Embedding types the GET_ROWS kernel dequantizes (the catalogue's tied
// embeddings are Q6_K: Coder-3B, LFM2.5-1.2B, LFM2.5-350M).
bool d3d12_get_rows_type_supported(ggml_type t);

struct D3d12GetRowsDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // weight [K, rows]
    ggml_type src1_type = GGML_TYPE_I32;
    std::int64_t ne10 = 0, ne11 = 1, ne12 = 1; // row ids
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_contiguous = true;
    bool src1_contiguous = true; // ids are staged with one memcpy
    bool src0_in_weight_buffer = false;
};

bool d3d12_get_rows_supported(const D3d12GetRowsDesc& d);

// Host emulation of shaders/ggml_d3d12_get_rows_q6_k.hlsl: y[i*y_stride + j] =
// dequantized W[ids[i], j]. Tests compare it with ggml's to_float bit for bit.
void d3d12_get_rows_emulate(ggml_type t, const std::uint8_t* w, std::size_t w_row_bytes,
                            const std::int32_t* ids, int n_ids, int k, float* y,
                            std::size_t y_stride);

// Whether llama_gpu.h places a model's token_embd in D3D12_Weights: only a
// tied embedding (no output.weight) of a type GET_ROWS supports, so the one
// copy serves both the input lookup and the lm_head. Q8_0 GET_ROWS is a vision
// path (the Q8_0 matmul PSOs exist only with the vision backend), so the
// caller opts in with allow_q8_0.
bool d3d12_place_tied_embedding(ggml_type embd_type, bool has_output_weight,
                                bool allow_q8_0 = false);

// --- Bias ADD on a weight in D3D12_Weights ---
// build_qkv and build_ffn add an F32 bias right after a projection. On the CPU
// each such ADD cuts the scheduler's split, so a model with q/k/v biases
// (Qwen2.5) pays one submission per projection instead of one for all three.
// Only the bias form runs here: src1 a 1-D F32 weight in D3D12_Weights added to
// every column of a 2-D F32 activation. Residual adds (two activations) stay on
// the CPU. fp32 add is correctly rounded on D3D12 (D3D11.3 spec §3.1.3.1) and
// the shader preserves denormals, so the GPU result matches the CPU bit for bit.

inline constexpr int kD3d12AddThreads = 256; // threads per group of the ADD kernel

struct D3d12AddDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne00 = 0, ne01 = 0, ne02 = 1, ne03 = 1; // activations [N, M]
    ggml_type src1_type = GGML_TYPE_F32;
    std::int64_t ne10 = 0, ne11 = 1, ne12 = 1, ne13 = 1; // bias [N]
    ggml_type dst_type = GGML_TYPE_F32;
    bool src0_rows_contiguous = true; // nb00 == sizeof(float)
    bool src1_contiguous = true;
    bool src1_in_weight_buffer = false; // bias lives in a D3D12_Weights buffer
};

bool d3d12_add_supported(const D3d12AddDesc& d);

// --- ROPE on an F32 activation ---
// build_qkv rotates Q and K right after the bias ADD. On the CPU each ROPE cuts
// the scheduler's split, so q/k/v end up in two submissions. Here ROPE runs in
// the same submission as the projections. Only the plain form is placed: F32
// contiguous src0/dst of one shape, I32 positions (one per token), no
// freq_factors, no YaRN (ext_factor == 0), mode NORMAL or NEOX, n_offs == 0.
// Everything else stays on the CPU.
// The cos/sin table is computed on the CPU with the ggml-cpu formulas
// (rope_yarn, ggml_rope_cache_init) and read by the shader: sinf/cosf/powf on
// the GPU are not bit-exact against libm, the table costs n_dims/2 pairs per token.
// VISION (24) is an exception: no table, the kernel computes theta from
// the two position blocks (see shaders/ggml_d3d12_rope_vision_f32.hlsl).
// MROPE (8) and IMROPE (40) are the other exceptions: four position blocks
// [t, block1, block2, e] staged in the table slot, NEOX pairs
// (x[j], x[j + n_dims/2]) with the global pair index as the theta exponent
// (no per-section reset), sections counting pairs
// (shaders/ggml_d3d12_rope_mrope_f32.hlsl). Rows-contiguous strided Q/K
// views are accepted for VISION/MROPE/IMROPE (the prep gathers them when
// the source is not in D3D12_Host); NORMAL/NEOX keep full contiguity.

inline constexpr int kD3d12RopeThreads = 128;         // threads per group of the ROPE kernel
inline constexpr int kD3d12RmsNormThreads = 128;      // A2 F32 RMSNorm kernel
inline constexpr int kD3d12ElemThreads = 64;          // A2 F32 SiLU / ADD / MUL kernels
inline constexpr int kD3d12SsmConvThreads = 128;      // A2 F32 SSM_CONV kernel
inline constexpr int kD3d12GdnPrefillThreads = 128;   // GDN prefill, one group per (head, seq)
inline constexpr int kD3d12GdnPrefillV2Threads = 256; // GDN prefill v2 (d3d12-gdn-v2.txt)
inline constexpr int kD3d12GemmThreads = 256;         // A2 tiled Q4_K GEMM
inline constexpr int kD3d12GemmTile = 64;             // rows / columns per GEMM group
// On SM 5.1 (Xbox One S), the H78 software-pipelined Q4_K/Q6_K PSO at this
// 64x64 shape is default-on; exact "0" in d3d12-gemm-pipe.txt opts out. Other
// shader models keep it opt-in. A missing or failed blob keeps the shipping PSO.
inline constexpr int kD3d12GemmTileRows128 = 128; // rows per group of the Q4_K 128x64 variant
// H47 section 5.4 wave predicate for the Q4_K 128-row tile (256 threads, 8x4
// accumulators, 25.3 KiB of LDS so 2 workgroups resident per CU, 24 across
// the One S's 12 CUs): dispatch it only where the tile-128 grid covers at
// least three full waves, ceil(N/128) * ceil(ncols/64) >= 72, and keep the
// 64x64 tile everywhere else. At ncols=304 (5 column tiles) that is
// ceil(N/128) >= 15, i.e. N >= 1793 -- the LM shapes 2048/4096/6144 take the
// variant, 1024/512 stay on 64x64. Pure shape rule; the knob
// (d3d12-gemm-tile128.txt) and PSO availability gate it at the dispatch.
inline bool d3d12_gemm_q4k_tile128(std::int64_t n_rows, std::int64_t ncols) {
    if (n_rows <= 0 || ncols <= 0)
        return false;
    const std::int64_t groups = ((n_rows + kD3d12GemmTileRows128 - 1) / kD3d12GemmTileRows128) *
                                ((ncols + kD3d12GemmTile - 1) / kD3d12GemmTile);
    return groups >= 72;
}
// The One S is SM 5.1 (0x51) and has no dot4 intrinsic, so Q4_K is faster on
// the raw-F32 path there. Series S/X stay on q8_K. d3d12-q4k-f32x.txt overrides.
inline bool d3d12_default_q4k_f32x(bool f32x, unsigned shader_model) {
    return f32x && shader_model > 0 && shader_model <= 0x51;
}
inline constexpr int kD3d12SoftmaxThreads = 128; // A2 F32 SOFT_MAX kernel
inline constexpr int kD3d12SwigluThreads = 64;   // A2 F32 fused SWIGLU kernel
// C8: KV writes (SET_ROWS) and strided state copies (CPY/CONCAT) stay in the
// same submission as the graph instead of opening CPU splits.
inline constexpr int kD3d12SetRowsThreads = 256;
inline constexpr int kD3d12CopyThreads = 256;
inline constexpr int kD3d12RopeModeNormal = 0;
inline constexpr int kD3d12RopeModeNeox = 2;
inline constexpr int kD3d12RopeModeVision = 24;
inline constexpr int kD3d12RopeModeMrope = 8;
inline constexpr int kD3d12RopeModeImrope = 40;
static_assert(kD3d12RopeModeNormal == GGML_ROPE_TYPE_NORMAL &&
                  kD3d12RopeModeNeox == GGML_ROPE_TYPE_NEOX &&
                  kD3d12RopeModeMrope == GGML_ROPE_TYPE_MROPE &&
                  kD3d12RopeModeVision == GGML_ROPE_TYPE_VISION &&
                  kD3d12RopeModeImrope == GGML_ROPE_TYPE_IMROPE,
              "ROPE mode values must match ggml.h");

struct D3d12RopeDesc {
    ggml_type src0_type = GGML_TYPE_F32;
    std::int64_t ne0 = 0, ne1 = 1, ne2 = 1, ne3 = 1; // [head_dim, heads, tokens, batch]
    ggml_type dst_type = GGML_TYPE_F32;
    bool same_shape = true; // dst has src0's shape
    bool src0_contiguous = true;
    bool dst_contiguous = true;
    // D3D12_Weights has no UAV flag, and the kernel binds src0 as a UAV: a
    // weight-buffer activation is refused (D3D12_Host and other host buffers
    // are fine; the latter are staged).
    bool src0_in_weight_buffer = false;
    // The compute path reads the positions, and an input outside D3D12_Host,
    // through the CPU: one already in a buffer that is not host-visible when
    // supports_op runs is refused here instead of reaching its asserts.
    bool src0_in_non_host_buffer = false;
    bool pos_in_non_host_buffer = false;
    ggml_type pos_type = GGML_TYPE_I32;
    std::int64_t ne_pos = 0; // positions
    bool has_freq_factors = false;
    int mode = kD3d12RopeModeNeox;
    int n_dims = 0;
    int n_offs = 0;
    float ext_factor = 0.0f;
    // VISION (24) / MROPE (8) / IMROPE (40): raw op_params[11..14]. Sections
    // count PAIRS (ggml.h: sum of a well-formed LM graph is n_dims/2);
    // VISION reads sections[0..1] over two position blocks, MROPE/IMROPE
    // read all four over the [t, block1, block2, e] blocks. Rows-contiguous
    // strides are enough because the kernel takes x/y row and token strides
    // as constants.
    int sections[4] = {};
    bool src0_rows_contiguous = true; // nb[0] == sizeof(float)
    bool dst_rows_contiguous = true;
};

bool d3d12_rope_supported(const D3d12RopeDesc& d);

// Threads along the x-dimension of a ROPE dispatch: the rotated pairs or the
// copied tail of a row, whichever is longer. The MROPE/IMROPE dispatch
// reuses this span unchanged (pairs = n_dims/2, tail = ne0 - n_dims).
inline std::int64_t d3d12_rope_span(std::int64_t n_dims, std::int64_t ne0) {
    return n_dims / 2 > ne0 - n_dims ? n_dims / 2 : ne0 - n_dims;
}

// VISION span: n_dims pairs are rotated (2*n_dims elements), the rest copies.
inline std::int64_t d3d12_rope_vision_span(std::int64_t n_dims, std::int64_t ne0) {
    const std::int64_t tail = ne0 - 2 * n_dims;
    return n_dims > tail ? n_dims : tail;
}

struct D3d12RopeParams {
    int n_dims = 0;
    int n_ctx_orig = 0;
    float freq_base = 10000.0f;
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
};

// Fill `table` (2 * n_dims / 2 floats: cos, sin per rotated pair) for one
// position, as ggml_rope_cache_init does with ext_factor == 0.
void d3d12_rope_cache(const D3d12RopeParams& p, std::int32_t pos, float* table);

// Host emulation of shaders/ggml_d3d12_rope_f32.hlsl over a dense [ne0, rows,
// tokens] activation (tests): x/y have ne0 * rows * tokens floats.
void d3d12_rope_emulate(const D3d12RopeParams& p, int mode, std::int64_t ne0, std::int64_t rows,
                        std::int64_t tokens, const std::int32_t* pos, const float* x, float* y);

// The D3D12_Weights buffer type, for llama's tensor_buft_overrides. Null
// until ggml_d3d12_register() succeeds (always on non-Windows).
ggml_backend_buffer_type_t ggml_d3d12_weights_buft();

// --- Attributable request counters (#421) ---

// Backend activity between two ggml_d3d12_take_stats() calls. The caller
// brackets a phase (prompt prefill, then decode) by taking once before and
// once after it. Times are measured on the CPU around each step, except
// gpu_ms, which sums GPU timestamp pairs (start/end of each submission) and is
// only meaningful when every submission had a valid pair: gpu_time_valid().
// No field derives CPU compute time from wall minus GPU time.
// --- Per-dispatch GPU timing (#421), opt-in ---
// With LocalState\d3d12-dispatch-timing.txt = "1" when the backend starts,
// every dispatch is followed by a UAV barrier and a GPU timestamp, so each
// dispatch's GPU time can be attributed to its kind below and to a layer
// derived from the weight or graph-node name. Nodes with no layer go in the
// explicit `unattributed` bucket. The barriers serialise dispatches that
// could otherwise overlap: that changes what is measured, so read absolute
// times only next to a run without the knob. Off, the backend path allocates
// and logs nothing extra.

// "1" (surrounding whitespace allowed) enables a LocalState flag file.
bool d3d12_flag_enabled(std::string_view config);

// LocalState\d3d12-verbose-log.txt = "1" restores the hot-path per-request
// log lines gated by it (backend flush reasons, the vision pre-prefill and
// decode-token lines). Read once per process on first use, like the other
// backend-start knobs; absent (the default) keeps them silent.
bool d3d12_verbose_log_enabled();

// LocalState\d3d12-flash-attn.txt (default off). Context setup uses this to
// keep the KV cache in a D3D12_Host buffer; false on non-Windows.
bool d3d12_flash_attn_enabled();

// Column classes of a dispatch: "1" (decode), "2-63", "64-511", "512+".
const char* d3d12_cols_class(std::int64_t ncols);

struct D3d12DispatchKind {
    std::string op;            // "mul_mat" | "get_rows" | "add" | "rope"
    std::string type;          // weight type name, e.g. "q4_0"
    int threads = 0;           // 64 | 128 for mul_mat, kD3d12AddThreads for add, 0 for get_rows
    int columns_per_group = 1; // kernel variant (the single-column kernel is 1)
    std::string cols;          // d3d12_cols_class(ncols)
    bool operator==(const D3d12DispatchKind& o) const {
        return op == o.op && type == o.type && threads == o.threads &&
               columns_per_group == o.columns_per_group && cols == o.cols;
    }
};

struct D3d12DispatchRow {
    D3d12DispatchKind kind;
    std::uint64_t count = 0;
    double gpu_ms = 0.0;
    double weight_bytes = 0.0; // packed weight bytes the dispatches address
    std::uint64_t columns = 0; // activation columns (rows fetched for GET_ROWS)
};

class D3d12DispatchProfile {
  public:
    void add(const D3d12DispatchKind& kind, double gpu_ms, double weight_bytes, std::int64_t ncols);
    // A dispatch with an unavailable or non-increasing timestamp pair.
    void note_missing() {
        ++missing_;
    }
    std::uint64_t missing() const {
        return missing_;
    }
    bool empty() const {
        return rows_.empty() && missing_ == 0;
    }
    const std::vector<D3d12DispatchRow>& rows() const {
        return rows_;
    }
    // Rows by descending GPU time, ties in insertion order.
    std::vector<D3d12DispatchRow> sorted() const;

  private:
    std::vector<D3d12DispatchRow> rows_;
    std::uint64_t missing_ = 0;
};

// One "[xllama] d3d12-dispatch ..." line per kind, by descending GPU time, and
// a closing summary line with the number of untimed dispatches. Empty when
// the profile is empty (the knob is off or nothing ran).
std::string format_d3d12_dispatch_profile(const char* phase, const D3d12DispatchProfile& p);

// Label written for a missing layer index: nodes with no `blk.N` / `*-N`.
inline constexpr const char* kD3d12UnattributedLayer = "unattributed";

// Layer index from a GGUF tensor name or a llama.cpp graph node. Strips a
// scheduler wrap (`D3D12#blk.0.attn_q.weight#0`). Prefers `blk.<n>`; otherwise
// a trailing `-<n>` (`Qcur-0`, `l_out-15`). nullopt → unattributed. Never
// invents an index for `token_embd.weight`, `output.weight`, or similar.
std::optional<int> d3d12_layer_from_name(std::string_view name);
// Weight name first, then the graph node. nullopt if neither has a layer.
std::optional<int> d3d12_layer_from_names(std::string_view tensor_name, std::string_view node_name);
// "unattributed" or the decimal index. Host-tested so the log line stays stable.
std::string d3d12_layer_label(std::optional<int> layer);

// Aggregation key: one transformer layer (or unattributed) × one op.
struct D3d12LayerKey {
    std::optional<int> layer; // nullopt = unattributed
    std::string op;           // "mul_mat" | "get_rows" | "add" | "rope"
    bool operator==(const D3d12LayerKey& o) const {
        return layer == o.layer && op == o.op;
    }
};

struct D3d12LayerRow {
    D3d12LayerKey key;
    std::uint64_t count = 0;        // dispatches in this bucket
    std::uint64_t gpu_timed = 0;    // dispatches with an increasing timestamp pair
    std::uint64_t gpu_missing = 0;  // pair missing or not increasing
    std::uint64_t wait_timed = 0;   // dispatches whose submission had exec_wait and GPU timestamps
    std::uint64_t wait_missing = 0; // wait not reported: that submission's GPU timestamps missing
    double gpu_ms = 0.0;            // sum of valid per-dispatch GPU times; ignore if gpu_timed==0
    double wait_ms = 0.0; // sum of (exec_wait_ms − gpu_ms) shares; ignore if wait_timed==0
};

// Per phase × layer × op. gpu_ms is never filled in from wall time; wait_ms is
// never filled in when the submission's GPU timestamps are missing.
class D3d12LayerProfile {
  public:
    void add(const D3d12LayerKey& key, const std::optional<double>& gpu_ms,
             const std::optional<double>& wait_ms);
    bool empty() const {
        return rows_.empty();
    }
    const std::vector<D3d12LayerRow>& rows() const {
        return rows_;
    }
    // Layer index ascending, unattributed last; op name for ties.
    std::vector<D3d12LayerRow> sorted() const;

  private:
    std::vector<D3d12LayerRow> rows_;
};

// One "[xllama] d3d12-layer ..." line per (layer, op), then a summary. gpu_ms
// and wait_ms print as "missing" when that bucket has no valid timestamps —
// never 0. Empty when the profile is empty (knob off or nothing ran).
std::string format_d3d12_layer_profile(const char* phase, const D3d12LayerProfile& p);

// Deliver a timing (or a missing value) for every completed dispatch in an
// opted-in submission. Allocation failure skips map; Map failure returns null.
template <typename Map, typename Record>
bool d3d12_read_dispatch_times(bool requested, bool queries_recorded, std::size_t count,
                               std::uint64_t frequency, Map map, Record record) {
    if (!requested || count == 0)
        return false;
    const std::uint64_t* ticks = queries_recorded ? map() : nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        std::optional<double> ms;
        if (ticks && frequency && ticks[i + 1] > ticks[i])
            ms = 1000.0 * static_cast<double>(ticks[i + 1] - ticks[i]) /
                 static_cast<double>(frequency);
        record(i, ms);
    }
    return ticks != nullptr; // caller must unmap the successful readback
}

struct D3d12PhaseStats {
    std::uint64_t calls = 0;       // graph_compute calls that ran at least one op
    std::uint64_t submissions = 0; // ExecuteCommandLists + fence wait
    std::uint64_t dispatches = 0;  // MUL_MAT + GET_ROWS + ADD + ROPE
    // Cheap unconditional counters (#A1): no queries, barriers or allocations.
    std::uint64_t columns = 0;       // activation columns addressed by dispatches
    std::uint64_t quant_calls = 0;   // CPU from_float batches actually run
    std::uint64_t quant_columns = 0; // columns quantized by those batches
    std::uint64_t quant_bytes = 0;   // bytes written to the q8 scratch
    std::uint64_t staged_bytes = 0;  // elem a/b bytes copied to the xq scratch
    std::uint64_t max_ops = 0;       // most ops in a single submission
    std::uint64_t max_cols = 0;      // most columns in a single submission
    std::uint64_t ts_valid = 0;      // submissions with an increasing timestamp pair
    std::uint64_t ts_missing = 0;    // unsupported, unmapped or non-increasing pair
    double wall_ms = 0.0;            // whole graph_compute calls
    double quant_ms = 0.0;           // CPU q8 activation quantization
    double record_ms = 0.0;          // command-list reset/record/close
    double submit_ms = 0.0;          // ExecuteCommandLists only
    double fence_ms = 0.0;           // fence signal+wait only; submit+fence ≈ exec_wait
    double exec_wait_ms = 0.0;       // ExecuteCommandLists through fence completion
    double gpu_ms = 0.0;             // GPU timestamps; see gpu_time_valid()
    D3d12DispatchProfile dispatch;   // per-dispatch timing, empty unless enabled
    D3d12LayerProfile layer;         // phase × layer × op; empty unless enabled
    bool gpu_time_valid() const {
        return submissions > 0 && ts_missing == 0;
    }
};

// One machine-readable log line, e.g.
// "[xllama] d3d12-phase phase=prefill calls=2 submissions=2 ... gpu_ms=12.345"
// gpu_ms is printed as "unavailable" unless gpu_time_valid().
std::string format_d3d12_phase(const char* phase, const D3d12PhaseStats& s);

// --- Derived backend profile line (#A1), opt-in ---
// With LocalState\d3d12-backend-profile.txt = "1" when the backend starts,
// ggml_d3d12_take_stats() logs one "[xllama] d3d12-profile ..." line per phase
// boundary with per-op/per-column ratios. The counters above are unconditional
// and cheap; only this extra log line is gated. No query, barrier or scheduler
// behaviour changes with the knob.
std::string format_d3d12_backend_profile(const D3d12PhaseStats& s);

// Return the counters accumulated since the previous call and reset them.
// False (and zeroed stats) when the backend is not available on this
// platform, so a missing measurement is never reported as zero activity.
bool ggml_d3d12_take_stats(D3d12PhaseStats* out);

// --- Per-request knob refresh (H59 section 3.1, slice 1) ---
// Pure tier-S knobs only: no PSO or root-signature creation is tied to them,
// so a flip between requests needs no new device resource. The helpers take
// the raw knob-file content (nullopt = file absent) and return the value to
// store. Strict parse (H59 section 3.1a): only the exact trimmed "0"/"1"
// (bools) or a whole-content in-range integer (numbers) applies; absent or
// empty content applies the knob's init default; anything else is nullopt
// (discard: the caller keeps the current backend value and logs the discard).
// This deliberately diverges from the init reads, which partial-parse with
// strtol and map garbage to the default: a torn WDP upload mid-request must
// not silently flip a backend field for one request.
inline std::string_view d3d12_knob_trimmed(std::string_view s) {
    const std::size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
        return {};
    const std::size_t last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

// Opt-in flag (init: d3d12_flag_enabled): exact "1" on, exact "0" or
// absent/empty off.
inline std::optional<bool> d3d12_refresh_opt_in_flag(std::optional<std::string_view> content) {
    const std::string_view t = content ? d3d12_knob_trimmed(*content) : std::string_view{};
    if (t.empty())
        return false;
    if (t == "1")
        return true;
    if (t == "0")
        return false;
    return std::nullopt;
}

// Default-on flag (init: absent/empty on, exact "0" off; also the
// async-submit exact-zero opt-out): absent/empty or exact "1" on, exact "0"
// off.
inline std::optional<bool> d3d12_refresh_default_on_flag(std::optional<std::string_view> content) {
    const std::string_view t = content ? d3d12_knob_trimmed(*content) : std::string_view{};
    if (t.empty())
        return true;
    if (t == "1")
        return true;
    if (t == "0")
        return false;
    return std::nullopt;
}

inline std::optional<long long> d3d12_refresh_whole_int(std::string_view t, int base) {
    if (t.empty())
        return std::nullopt;
    const std::string s(t);
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, base);
    if (errno == ERANGE || end == s.c_str() || *end != '\0')
        return std::nullopt;
    return v;
}

// d3d12-elementwise-mask.txt: init default 0xFF; base-0 whole-content parse
// (accepts 0x.. like init), masked to 8 bits; negative is a discard.
inline std::optional<unsigned> d3d12_refresh_elem_mask(std::optional<std::string_view> content) {
    const std::string_view t = content ? d3d12_knob_trimmed(*content) : std::string_view{};
    if (t.empty())
        return 0xFFu;
    const auto v = d3d12_refresh_whole_int(t, 0);
    if (!v || *v < 0)
        return std::nullopt;
    return static_cast<unsigned>(*v) & 0xFFu;
}

// d3d12-vision-max-ops.txt: init default 0 (no per-submit cut); whole decimal
// in 0..4096 (init bounds).
inline std::optional<int> d3d12_refresh_vision_max_ops(std::optional<std::string_view> content) {
    const std::string_view t = content ? d3d12_knob_trimmed(*content) : std::string_view{};
    if (t.empty())
        return 0;
    const auto v = d3d12_refresh_whole_int(t, 10);
    if (!v || *v < 0 || *v > 4096)
        return std::nullopt;
    return static_cast<int>(*v);
}

// d3d12-fence-timeout-ms.txt: init default 30000; whole decimal in
// 1..600000. Out of range is a discard here (init clamps above the max and
// defaults below 1; a refresh must not silently clamp an operator value).
inline std::optional<std::uint64_t>
d3d12_refresh_fence_timeout_ms(std::optional<std::string_view> content) {
    const std::string_view t = content ? d3d12_knob_trimmed(*content) : std::string_view{};
    if (t.empty())
        return std::uint64_t{30000};
    const auto v = d3d12_refresh_whole_int(t, 10);
    if (!v || *v < 1 || *v > 600000)
        return std::nullopt;
    return static_cast<std::uint64_t>(*v);
}

// Init precedences, kept here so the refresh and the future super-set boot
// share one definition. Only the async ring is applied in slice 1 (the GDN
// and cols2/gemm bools gate PSO/root creation at boot; flipping them without
// the super-set boot would be a silent no-op).
inline bool d3d12_gdn_prefill_effective(bool gdn_prefill, bool gdn_v2) {
    return gdn_prefill || gdn_v2;
}

inline bool d3d12_cols2_effective(bool cols2, bool gemm) {
    return cols2 && !gemm;
}

// async_ring derivation (init): 2 only when async submit is on, no debug
// path forces the synchronous ring, and slot 1 exists with its timestamp
// readback (the init downgrade for a slot 1 without timestamps is folded in
// here, so a refresh can never re-enable the ring without them).
inline int d3d12_async_ring_for(bool async_submit, bool vision_oplog, bool vision_submit_each,
                                bool slot1_ready) {
    return (async_submit && !vision_oplog && !vision_submit_each && slot1_ready) ? 2 : 1;
}

// Effective pure-knob values after a refresh: exactly what the backend
// stores, so the request-boundary snapshot line (vision_session.cpp) logs
// backend truth, not file opinion. `valid` is false when the backend is
// unavailable (non-Windows, or init failed): defaults only, nothing applied.
struct D3d12RequestKnobs {
    unsigned elem_mask = 0xFFu;
    bool rope_yarn = true;
    bool fa_gqa_vec = false;
    bool vision_norm_cpu = false;
    bool vision_attn_cpu = false;
    bool vision_im2col_cpu = false;
    bool vision_gelu_cpu = false;
    int vision_max_ops = 0;
    bool attn_noflush = false;
    std::uint64_t fence_timeout_ms = 30000;
    bool fence_spin = true;
    bool dispatch_timing = false;
    bool backend_profile = false;
    bool async_submit = true;
    int async_ring = 1;
    bool gpu_argmax = false;
    // GET_ROWS may read its rows from the D3D12 KV buffer (recurrent cache
    // state), not only host/Weights. Opt-out; tier-S (read per request).
    bool get_rows_kv = true;
    bool valid = false;
};

// Reread the pure tier-S knob files, resolve them with the strict helpers
// above, discard (and log) invalid contents keeping the current value, and
// store the rest under the backend mutex. The caller must be at a request
// boundary (no graph in flight: graph_compute holds the same mutex for its
// whole compute and drains the async ring before returning, so taking it
// here proves the boundary). Returns true when the backend is up and the
// values were applied; `out` (nullable) receives the effective values.
// False on non-Windows and when backend init failed.
bool ggml_d3d12_refresh_knobs_for_request(D3d12RequestKnobs* out);

// Register the backend with ggml (idempotent). False when D3D12 is unavailable
// (always on non-Windows). The device appears as a GPU device named "D3D12".
bool ggml_d3d12_register();

// --- Console selftest (d3d12be.flag) ---

struct D3d12SelftestRow {
    std::string type; // q4_0 | q4_k | q6_k | q5_k | iq4_xs | iq3_xxs | get_rows_q6_k | add_f32 |
                      // rope_{neox,norm}[_staged] | rope_vision | rope_mrope | rope_imrope
    int n = 0, k = 0, ncols = 0;
    // max |gpu - ref| / max |ref|; NMSE (sum e^2 / sum ref^2) for the rope_* rows
    double rel_err = 0.0;
    // GPU timestamp time (ms): median of 5 timed computes for the MUL_MAT rows,
    // one compute for get_rows, add and rope
    double gpu_ms = 0.0;
    double packed_gbs = 0.0;
    bool ok = false;
    bool d3d12_ran = false;
    // The failure reason; empty (written "-" in the CSV) when none. The rope_* rows carry
    // "nmse=… max_abs=… bit_identical=0|1", also when ok is true.
    std::string error;
};

// Against the CPU backend (q8 activations + ggml vec_dot): only float
// summation order may differ (#312, predeclared gate A).
inline constexpr double kD3d12SelftestRelTol = 1e-5;

const char* d3d12_selftest_csv_header();
std::string format_d3d12_selftest_row(const D3d12SelftestRow& r, const char* host_label);

// Selector file `d3d12-selftest-cases.txt` (comma/whitespace separated): a bare
// type selects every shape of that type (`q4_0`, `get_rows`, `rope`, `add`), or
// `type:n:k:ncols` selects one exact case. An empty file selects all cases.
// Forward declaration of the D3D12 GPU state (defined in ggml_d3d12.cpp).
struct Gpu;

// Pure so the host tests can check the grammar without a D3D12 device.
bool d3d12_selftest_cases_match(std::string_view config, std::string_view type, int n = 0,
                                int k = 0, int ncols = 0);

// Windows: run every type x shape through the backend and append rows.
// Non-Windows: one row with d3d12_ran=false.
void run_d3d12_selftest(std::vector<D3d12SelftestRow>* out);

// Global Gpu instance accessor (initialized by apply_gguf_gpu_layers).
Gpu& gpu();

// Global model architecture variable, set by apply_gguf_gpu_layers.
// inline (C++17) so it's defined in every TU that includes this header.
// Initialized to 0 (LLM_ARCH_UNKNOWN = 0 in llama-arch.h).
inline model_arch_t g_model_arch = static_cast<model_arch_t>(0);

} // namespace xllama
