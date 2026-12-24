// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// xllama::VisionBridge implementation. Built as safe stubs unless the build
// defines XLLAMA_USE_MTMD. mtmd's helper state (and its output embedding
// buffer) is not thread-safe, so every operation takes the same mutex.

#include "xllama/vision_bridge.h"

#include "xllama/platform.h"

#ifdef XLLAMA_USE_MTMD

    #include "llama.h"
    #include "llama_gpu.h"
    #include "mtmd-helper.h"
    #include "mtmd.h"
    #include "sampler_chain.h"
    #include "stb/stb_image.h"
    #include "xllama/ggml_d3d12.h"
    #include "xllama/llama_raii.h"
    #include "xllama/local_knob.h"
    #include "xllama/memory_admission.h"

    #include <algorithm>
    #include <atomic>
    #include <chrono>
    #include <climits>
    #include <cmath>
    #include <cstddef>
    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <functional>
    #include <mutex>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <unordered_set>
    #include <utility>
    #include <vector>

namespace xllama {

// Defined in session.cpp (XLLAMA_USE_LLAMA). Declared here instead of a shared
// header so the vision TU does not become part of Session's public surface.
std::optional<SessionMemory> estimate_session_memory(const std::string& path,
                                                     const llama_model_params& mparams,
                                                     const llama_context_params& cparams,
                                                     bool weights_resident = false);
MemoryVerdict admit_memory(const std::optional<SessionMemory>& need, int n_ctx);

namespace {

// llama-context.cpp:252 forces n_outputs_max = n_batch for encoder models, so
// the logits reserve scales with the batch. Keep the batch small; the context
// itself is cheap in KV (SmolVLM: ~23 KB/token, LFM2.5-VL: ~12 KB/token) and
// the console budget leaves room for 8192. The model GGUF still caps it.
constexpr int kVisionCtxCap = 8192;
constexpr int kVisionBatchCap = 512;
// Game mode leaves six of the eight cores to the app; ggml livelocks at
// t7/t8 (platform.h), so six is the ceiling for the CPU encoder and the CPU
// fallback nodes. The process reports four through hardware_concurrency(), so
// set it explicitly instead of relying on llama.cpp's min(4, hw) default.
constexpr int kVisionCpuThreads = 6;
// More than any current model's layer count; llama.cpp clamps to n_layer.
constexpr int kVisionAllLayers = 1024;
// A tiny compressed PNG can expand to hundreds of MB of RGB in the decoder.
// Reference vision encoders tile at 512 px with at most 10 tiles, so 4096 px
// and 16 MP keep all usable detail and bound the RGB buffer to 48 MB before
// preprocessing.
constexpr std::size_t kVisionImageMaxBytes = 6u * 1024u * 1024u;
constexpr int kVisionImageMaxDim = 4096;
constexpr std::size_t kVisionImageMaxPixels = 16u * 1024u * 1024u;

bool is_png_or_jpeg(const std::vector<std::uint8_t>& bytes) {
    static const std::uint8_t kPng[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (bytes.size() >= sizeof(kPng) && std::memcmp(bytes.data(), kPng, sizeof(kPng)) == 0)
        return true;
    return bytes.size() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff;
}

void append_piece(std::string& out, const llama_vocab* vocab, llama_token token, bool special) {
    char small[128];
    int n = llama_token_to_piece(vocab, token, small, sizeof(small) - 1, 0, special);
    if (n > 0) {
        out.append(small, static_cast<size_t>(n));
        return;
    }
    if (n >= 0)
        return;
    std::vector<char> large(static_cast<size_t>(-n));
    n = llama_token_to_piece(vocab, token, large.data(), large.size(), 0, special);
    if (n > 0)
        out.append(large.data(), static_cast<size_t>(n));
}

// One log line must stay on one line: model pieces are arbitrary bytes.
std::string escape_log(std::string_view in, std::size_t max) {
    std::string out;
    out.reserve(std::min(in.size(), max) + 8);
    for (char c : in) {
        if (out.size() >= max) {
            out += "...";
            break;
        }
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '\\' || c == '"') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (u < 0x20 || u == 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", u);
            out += buf;
        } else {
            out += c;
        }
    }
    return out;
}

// Mirror of llm_arch_supports_mixed_batch (llama.cpp/src/llama-arch.cpp:1182-1194).
// This pin exposes no llama_model_arch(), so compare the public
// general.architecture metadata (llama.h llama_model_meta_val_str) against the
// arch-name strings from llama-arch.cpp: gemma4-assistant:61, deepseek4:84,
// graniteswitch:107, cogvlm:142, eagle3/dflash:146-147. An unknown or
// truncated arch fails closed (treated as blocked).
bool arch_blocks_mixed_batch(const llama_model* model) {
    if (!model)
        return true;
    char arch[64] = {};
    const int32_t n = llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    if (n < 0 || static_cast<size_t>(n) >= sizeof(arch) || arch[0] == '\0')
        return true;
    static const char* const kBlocked[] = {"cogvlm", "deepseek4", "graniteswitch",
                                           "eagle3", "dflash",    "gemma4-assistant"};
    for (const char* blocked : kBlocked)
        if (std::strcmp(arch, blocked) == 0)
            return true;
    return false;
}

// One line per process per distinct effective route: a repeated gen with the
// same outcome stays silent, a knob toggle (A/B in one session) logs again.
void log_single_batch_route(bool on, const char* reason) {
    static std::atomic<int> logged{-1};
    const int desired = on ? 1 : 0;
    if (logged.exchange(desired, std::memory_order_acq_rel) == desired)
        return;
    if (on) {
        log_output("[xllama] vision: single-batch=1\n");
    } else if (reason && *reason) {
        log_output(std::string("[xllama] vision: single-batch=0 reason=") + reason + "\n");
    } else {
        log_output("[xllama] vision: single-batch=0\n");
    }
}

// H59 section 3.1 knob snapshot + refresh (slice 1): at each vision request
// boundary, call ggml_d3d12_refresh_knobs_for_request (strict parse, invalid
// content discarded keeping the current value, applied under the backend
// mutex with no graph in flight) and log one `knob-snapshot:` line with the
// values the backend now holds and applied=1. Pure = H59 tier S classified
// "no creation" and consulted per graph/op by the planner (elem_mask,
// rope_yarn, fa_gqa_vec, vision_*_cpu, vision_max_ops, attn_noflush,
// fence_timeout_ms, fence_spin, dispatch_timing, backend_profile,
// async_submit (+ring), gpu_argmax). PSO/root-tied tier-S knobs
// (elementwise/ssmconv/softmax/swiglu, rope, kv-ops/shortconv, fa-d128/
// d256/splitk/tower, gdn-*, gemm-v2/cols2/gemm/f32x/q4k-f32x, bias-add,
// vision) and tier L/X are not reread: they need the H59 section 3.2
// super-set boot first. When the backend is unavailable the refresh refuses
// (applied=0) and the line falls back to the file-effective values reread
// below (H69 behaviour). Gated by d3d12-h20-timing.txt at the call site: with
// the test knob off nothing is reread and no flip is applied. Only called
// from vision_generate, which holds VisionRuntime.mu, so the previous
// snapshot needs no lock of its own (the refresh adds the backend mutex
// inside that boundary, the same lock order as the computes it precedes).
struct KnobSnapshot {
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
    bool get_rows_kv = true;
    bool valid = false;
};

bool snap_flag(const char* name) {
    return d3d12_flag_enabled(read_local_text(name));
}

bool snap_flag_empty_on(const char* name) {
    const std::string raw = read_local_text(name);
    return raw.empty() || d3d12_flag_enabled(raw);
}

bool snap_exact_zero(const char* name) {
    const std::string raw = read_local_text(name);
    const auto first = raw.find_first_not_of(" \t\r\n");
    return first != std::string::npos && raw[first] == '0' &&
           raw.find_first_not_of(" \t\r\n", first + 1) == std::string::npos;
}

unsigned snap_elem_mask() {
    const std::string raw = read_local_text("d3d12-elementwise-mask.txt");
    if (!raw.empty()) {
        char* end = nullptr;
        const long v = std::strtol(raw.c_str(), &end, 0);
        if (end && end != raw.c_str() && v >= 0)
            return static_cast<unsigned>(v) & 0xFFu;
    }
    return 0xFFu;
}

int snap_vision_max_ops() {
    const std::string raw = read_local_text("d3d12-vision-max-ops.txt");
    if (!raw.empty()) {
        char* end = nullptr;
        const long v = std::strtol(raw.c_str(), &end, 10);
        if (end && end != raw.c_str() && v >= 0 && v <= 4096)
            return static_cast<int>(v);
    }
    return 0;
}

std::uint64_t snap_fence_timeout_ms() {
    const std::string raw = read_local_text("d3d12-fence-timeout-ms.txt");
    const auto first = raw.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || raw[first] < '0' || raw[first] > '9')
        return 30000;
    const auto v = parse_knob_int(raw);
    if (!v || *v < 1 || *v > 600000)
        return 30000;
    return static_cast<std::uint64_t>(*v);
}

void log_knob_snapshot(bool enabled) {
    if (!enabled)
        return;
    // The refresh is the boundary write: reread + strict resolve + store
    // under the backend mutex. When it applies, log backend truth; when the
    // backend is unavailable the line keeps the H69 file-effective reread
    // and applied=0 so the two cases can never be confused.
    D3d12RequestKnobs eff;
    const bool applied = ggml_d3d12_refresh_knobs_for_request(&eff);
    KnobSnapshot cur;
    if (applied && eff.valid) {
        cur.elem_mask = eff.elem_mask;
        cur.rope_yarn = eff.rope_yarn;
        cur.fa_gqa_vec = eff.fa_gqa_vec;
        cur.vision_norm_cpu = eff.vision_norm_cpu;
        cur.vision_attn_cpu = eff.vision_attn_cpu;
        cur.vision_im2col_cpu = eff.vision_im2col_cpu;
        cur.vision_gelu_cpu = eff.vision_gelu_cpu;
        cur.vision_max_ops = eff.vision_max_ops;
        cur.attn_noflush = eff.attn_noflush;
        cur.fence_timeout_ms = eff.fence_timeout_ms;
        cur.fence_spin = eff.fence_spin;
        cur.dispatch_timing = eff.dispatch_timing;
        cur.backend_profile = eff.backend_profile;
        cur.async_submit = eff.async_submit;
        cur.async_ring = eff.async_ring;
        cur.gpu_argmax = eff.gpu_argmax;
        cur.get_rows_kv = eff.get_rows_kv;
    } else {
        cur.elem_mask = snap_elem_mask();
        cur.rope_yarn = snap_flag_empty_on("d3d12-rope-yarn.txt");
        cur.fa_gqa_vec = snap_flag_empty_on("d3d12-fa-gqa-vec.txt");
        cur.vision_norm_cpu = snap_flag("d3d12-vision-norm-cpu.txt");
        cur.vision_attn_cpu = snap_flag("d3d12-vision-attn-cpu.txt");
        cur.vision_im2col_cpu = snap_flag("d3d12-vision-im2col-cpu.txt");
        cur.vision_gelu_cpu = snap_flag("d3d12-vision-gelu-cpu.txt");
        cur.vision_max_ops = snap_vision_max_ops();
        cur.attn_noflush = snap_flag("d3d12-attn-noflush.txt");
        cur.fence_timeout_ms = snap_fence_timeout_ms();
        cur.fence_spin = !snap_flag("d3d12-fence-event.txt");
        cur.dispatch_timing = snap_flag("d3d12-dispatch-timing.txt");
        cur.backend_profile = snap_flag("d3d12-backend-profile.txt");
        cur.async_submit = !snap_exact_zero("d3d12-async-submit.txt");
        cur.gpu_argmax = snap_flag("d3d12-gpu-argmax.txt");
        cur.get_rows_kv = !snap_exact_zero("d3d12-getrows-kv.txt");
    }
    cur.valid = true;

    static KnobSnapshot prev;
    const auto b01 = [](bool v) { return v ? "1" : "0"; };
    char mask_a[8] = {};
    char mask_b[8] = {};
    std::snprintf(mask_a, sizeof(mask_a), "0x%02x", cur.elem_mask);
    std::snprintf(mask_b, sizeof(mask_b), "0x%02x", prev.elem_mask);
    std::string diff;
    const auto add_diff = [&](const char* name, const std::string& was, const std::string& now) {
        if (was == now)
            return;
        if (!diff.empty())
            diff += ",";
        diff += name;
        diff += ":";
        diff += was;
        diff += "->";
        diff += now;
    };
    if (!prev.valid) {
        diff = "first";
    } else {
        add_diff("elem_mask", mask_b, mask_a);
        add_diff("rope_yarn", b01(prev.rope_yarn), b01(cur.rope_yarn));
        add_diff("fa_gqa_vec", b01(prev.fa_gqa_vec), b01(cur.fa_gqa_vec));
        add_diff("vision_norm_cpu", b01(prev.vision_norm_cpu), b01(cur.vision_norm_cpu));
        add_diff("vision_attn_cpu", b01(prev.vision_attn_cpu), b01(cur.vision_attn_cpu));
        add_diff("vision_im2col_cpu", b01(prev.vision_im2col_cpu), b01(cur.vision_im2col_cpu));
        add_diff("vision_gelu_cpu", b01(prev.vision_gelu_cpu), b01(cur.vision_gelu_cpu));
        add_diff("vision_max_ops", std::to_string(prev.vision_max_ops),
                 std::to_string(cur.vision_max_ops));
        add_diff("attn_noflush", b01(prev.attn_noflush), b01(cur.attn_noflush));
        add_diff("fence_timeout_ms", std::to_string(prev.fence_timeout_ms),
                 std::to_string(cur.fence_timeout_ms));
        add_diff("fence_spin", b01(prev.fence_spin), b01(cur.fence_spin));
        add_diff("dispatch_timing", b01(prev.dispatch_timing), b01(cur.dispatch_timing));
        add_diff("backend_profile", b01(prev.backend_profile), b01(cur.backend_profile));
        add_diff("async_submit", b01(prev.async_submit), b01(cur.async_submit));
        add_diff("async_ring", std::to_string(prev.async_ring), std::to_string(cur.async_ring));
        add_diff("gpu_argmax", b01(prev.gpu_argmax), b01(cur.gpu_argmax));
        add_diff("get_rows_kv", b01(prev.get_rows_kv), b01(cur.get_rows_kv));
        if (diff.empty())
            diff = "none";
    }
    prev = cur;
    std::string line = "[xllama] knob-snapshot:";
    line += " elem_mask=";
    line += mask_a;
    line += " rope_yarn=";
    line += b01(cur.rope_yarn);
    line += " fa_gqa_vec=";
    line += b01(cur.fa_gqa_vec);
    line += " vision_norm_cpu=";
    line += b01(cur.vision_norm_cpu);
    line += " vision_attn_cpu=";
    line += b01(cur.vision_attn_cpu);
    line += " vision_im2col_cpu=";
    line += b01(cur.vision_im2col_cpu);
    line += " vision_gelu_cpu=";
    line += b01(cur.vision_gelu_cpu);
    line += " vision_max_ops=";
    line += std::to_string(cur.vision_max_ops);
    line += " attn_noflush=";
    line += b01(cur.attn_noflush);
    line += " fence_timeout_ms=";
    line += std::to_string(cur.fence_timeout_ms);
    line += " fence_spin=";
    line += b01(cur.fence_spin);
    line += " dispatch_timing=";
    line += b01(cur.dispatch_timing);
    line += " backend_profile=";
    line += b01(cur.backend_profile);
    line += " async_submit=";
    line += b01(cur.async_submit);
    line += " async_ring=";
    line += std::to_string(cur.async_ring);
    line += " gpu_argmax=";
    line += b01(cur.gpu_argmax);
    line += " get_rows_kv=";
    line += b01(cur.get_rows_kv);
    line += " applied=";
    line += applied ? "1" : "0";
    line += " diff=";
    line += diff;
    line += "\n";
    log_output(line);
}

// Single mixed batch for the vision caller: [text, image, text] on seq 0 with
// a freshly cleared memory (the caller owns llama_memory_clear). Positions
// replicate mtmd_helper_eval_chunks exactly: text tokens advance the scalar
// cursor one by one (mtmd-helper.cpp:227-228, only pos[0] is read for a token
// entry, llama-batch.cpp:1246), image rows use {t, y, x, z} from
// mtmd_image_tokens_get_decoder_pos (section 1 = y, section 2 = x,
// mtmd-helper-common.h:108-111), and the scalar advances by
// mtmd_input_chunk_get_n_pos (max(nx, ny) for M-RoPE, mtmd.cpp:2539-2540),
// not by the image row count. Returns 0 on success; -2 when a precondition
// fails before any llama_process (memory untouched, caller falls back to
// mtmd_helper_eval_chunks); any other negative/positive code means the
// encode/process step failed (caller must clear memory before falling back).
// H20 timing segments (knob d3d12-h20-timing.txt, default off): host-side
// intervals around encode/batch/process so the tower/LM "outside" time
// (build/split/alloc) can be subtracted from the phase walls (H20 design).
struct H20Segments {
    double tower_ms = 0.0;
    double batch_ms = 0.0;
    double lm_ms = 0.0;
};

int32_t vision_eval_chunks_single_batch(mtmd_context* mctx, llama_context* ctx,
                                        const mtmd_input_chunks* chunks, llama_pos n_past0,
                                        llama_seq_id seq_id, bool logits_last,
                                        llama_pos* new_n_past, const char** fallback_reason,
                                        H20Segments* seg = nullptr,
                                        const std::function<void()>* on_encode_done = nullptr) {
    auto bail = [&](const char* reason) {
        if (fallback_reason)
            *fallback_reason = reason;
        return int32_t{-2};
    };
    if (!mctx || !ctx || !chunks || !new_n_past)
        return bail("bad-args");
    if (n_past0 != 0)
        return bail("n-past");
    if (mtmd_input_chunks_size(chunks) != 3)
        return bail("chunk-count");
    const mtmd_input_chunk* c0 = mtmd_input_chunks_get(chunks, 0);
    const mtmd_input_chunk* c1 = mtmd_input_chunks_get(chunks, 1);
    const mtmd_input_chunk* c2 = mtmd_input_chunks_get(chunks, 2);
    if (!c0 || !c1 || !c2 || mtmd_input_chunk_get_type(c0) != MTMD_INPUT_CHUNK_TYPE_TEXT ||
        mtmd_input_chunk_get_type(c1) != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
        mtmd_input_chunk_get_type(c2) != MTMD_INPUT_CHUNK_TYPE_TEXT)
        return bail("chunk-types");
    // Non-causal attention is ctx-global (mtmd-helper.cpp:95-115): a mixed
    // ubatch cannot express "image non-causal, text causal".
    if (mtmd_decode_use_non_causal(mctx, c1))
        return bail("non-causal");
    // Fail closed on non-M-RoPE models until a second vision model needs the
    // normal-position branch (see h14-single-batch.md section 8.6).
    if (!mtmd_decode_use_mrope(mctx))
        return bail("non-mrope");
    const llama_model* model = llama_get_model(ctx);
    if (!model)
        return bail("no-model");
    if (arch_blocks_mixed_batch(model))
        return bail("arch-blacklist");
    const int32_t n_embd = llama_model_n_embd_inp(model);
    if (n_embd <= 0)
        return bail("n-embd-inp");
    const mtmd_image_tokens* img = mtmd_input_chunk_get_tokens_image(c1);
    if (!img)
        return bail("image-tokens");
    const size_t n_img = mtmd_input_chunk_get_n_tokens(c1);
    if (n_img == 0 || n_img != mtmd_image_tokens_get_n_tokens(img))
        return bail("image-tokens");
    size_t n0 = 0, n2 = 0;
    const llama_token* t0 = mtmd_input_chunk_get_tokens_text(c0, &n0);
    const llama_token* t2 = mtmd_input_chunk_get_tokens_text(c2, &n2);
    if ((n0 > 0 && !t0) || (n2 > 0 && !t2) || (logits_last && n2 == 0) ||
        n0 != mtmd_input_chunk_get_n_tokens(c0) || n2 != mtmd_input_chunk_get_n_tokens(c2))
        return bail("text-tokens");
    // One ubatch or nothing: the helper splits per chunk, this route must fit
    // a single graph (vision ctx sets n_ubatch == n_batch, see vision_load).
    const size_t n_rows = mtmd_helper_get_n_tokens(chunks);
    if (n_rows == 0 || n0 > n_rows || n_img > n_rows - n0 || n2 != n_rows - n0 - n_img)
        return bail("row-count");
    const uint32_t n_batch = llama_n_batch(ctx);
    const uint32_t n_ubatch = llama_n_ubatch(ctx);
    if (n_rows > n_batch || (n_ubatch > 0 && n_rows > n_ubatch))
        return bail("batch-cap");
    const llama_pos total_pos = mtmd_helper_get_n_pos(chunks);
    const uint32_t n_ctx = llama_n_ctx(ctx);
    if (total_pos <= 0 ||
        (n_ctx > 0 && static_cast<int64_t>(total_pos) >= static_cast<int64_t>(n_ctx)))
        return bail("ctx-cap");

    struct BatchGuard {
        BatchGuard() = default;
        llama_batch_ext* batch = nullptr;
        ~BatchGuard() {
            if (batch)
                llama_batch_ext_free(batch);
        }
        BatchGuard(const BatchGuard&) = delete;
        BatchGuard& operator=(const BatchGuard&) = delete;
    } guard;
    guard.batch = llama_batch_ext_init(ctx);
    llama_batch_ext* batch = guard.batch;
    if (!batch)
        return bail("batch-init");

    llama_pos pos = n_past0;
    int32_t last_idx = -1;
    const auto add_text = [&](const mtmd_input_chunk* chunk) -> bool {
        size_t n = 0;
        const llama_token* toks = mtmd_input_chunk_get_tokens_text(chunk, &n);
        if (n > 0 && !toks)
            return false;
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, toks[i]);
            if (idx < 0)
                return false;
            const llama_pos p[GGML_MROPE_SECTIONS] = {pos, pos, pos, 0};
            if (!llama_batch_ext_set_pos(batch, idx, p))
                return false;
            ++pos;
            last_idx = idx;
        }
        return true;
    };
    if (!add_text(c0))
        return bail("batch-full");

    // Encode before adding image rows: add_embd copies the row into the batch
    // (llama-batch.cpp:1231), so the encoder buffer only needs to live here.
    const auto t_enc0 =
        seg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (mtmd_encode_chunk(mctx, c1) != 0) {
        if (fallback_reason)
            *fallback_reason = "encode-failed";
        return int32_t{-1};
    }
    const auto t_enc1 = seg ? std::chrono::steady_clock::now() : t_enc0;
    if (seg)
        seg->tower_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    if (on_encode_done && *on_encode_done)
        (*on_encode_done)();
    const float* embd = mtmd_get_output_embd(mctx);
    if (!embd)
        return bail("embd-null");
    for (size_t i = 0; i < n_img; ++i) {
        const int32_t idx = llama_batch_ext_add_embd(
            batch, seq_id,
            {embd + i * static_cast<size_t>(n_embd), 1, static_cast<size_t>(n_embd)});
        if (idx < 0)
            return bail("batch-full");
        const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(img, pos, i);
        const llama_pos p[GGML_MROPE_SECTIONS] = {
            static_cast<llama_pos>(rel.t), static_cast<llama_pos>(rel.y),
            static_cast<llama_pos>(rel.x), static_cast<llama_pos>(rel.z)};
        if (!llama_batch_ext_set_pos(batch, idx, p))
            return bail("set-pos");
        last_idx = idx;
    }
    pos += mtmd_input_chunk_get_n_pos(c1);

    if (!add_text(c2))
        return bail("batch-full");
    if (logits_last) {
        if (last_idx < 0)
            return bail("no-logits");
        if (!llama_batch_ext_set_output_logits(batch, last_idx, true))
            return bail("set-logits");
    }

    // batch_ms covers encode-end -> process-start (add_embd loop, trailing
    // text add, logits flag); lm_ms covers llama_process itself.
    const auto t_lm0 =
        seg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (seg)
        seg->batch_ms = std::chrono::duration<double, std::milli>(t_lm0 - t_enc1).count();
    const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (seg)
        seg->lm_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0)
                .count();
    if (ret != 0) {
        if (fallback_reason)
            *fallback_reason = "process-failed";
        return ret;
    }
    *new_n_past = pos;
    return 0;
}

struct VisionState {
    // Reverse destruction order: sampler, mctx, ctx, pools, model. mctx and ctx
    // hold non-owning pointers into model and into the threadpools.
    GgufCpuThreadpools pools;
    LlamaModelPtr model;
    LlamaContextPtr ctx;
    mtmd::context_ptr mctx;
    LlamaSamplerPtr sampler;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 0;
    std::string gguf_path;
    std::string mmproj_path;

    void reset() noexcept {
        sampler.reset();
        mctx.reset();
        ctx.reset();
        pools.reset();
        model.reset();
        vocab = nullptr;
        n_ctx = 0;
        gguf_path.clear();
        mmproj_path.clear();
    }
};

struct VisionRuntime {
    std::mutex mu;
    std::atomic<bool> ready{false};
    VisionState state;
};

VisionRuntime& runtime() {
    static VisionRuntime r;
    return r;
}

void init_backend_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        install_llama_log();
        mtmd_helper_log_set(llama_bridge_log, nullptr);
        mtmd_log_set(llama_bridge_log, nullptr);
        llama_backend_init();
    });
}

} // namespace

bool vision_available() {
    return runtime().ready.load(std::memory_order_acquire);
}

bool vision_load(const std::string& gguf_path, const std::string& mmproj_path, std::string* error) {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    auto fail = [&](const char* msg) {
        r.ready.store(false, std::memory_order_release);
        r.state.reset();
        if (error)
            *error = msg;
        return false;
    };
    if (gguf_path.empty() || mmproj_path.empty())
        return fail("vision_load needs both a GGUF and an mmproj path");
    if (r.state.model && r.state.ctx && r.state.mctx && r.state.gguf_path == gguf_path &&
        r.state.mmproj_path == mmproj_path) {
        r.ready.store(true, std::memory_order_release);
        return true;
    }
    r.ready.store(false, std::memory_order_release);
    r.state.reset();

    try {
        init_backend_once();
        llama_model_params mp = llama_model_default_params();
        // The LLM goes to D3D12 when registered; apply_gguf_gpu_layers leaves
        // mparams device-free (CPU) elsewhere, including the Linux host.
        // d3d12-vision-cpu.txt forces the vision LLM onto the CPU while the
        // mtmd encoder is CPU anyway; used to isolate backend failures.
        const bool vision_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-cpu.txt"));
        // The Q8_0 matmul PSOs only exist with f32x; without them a Q8_0 tied
        // embedding in D3D12_Weights would be unreadable by the CPU fallback.
        const bool allow_q8_tied = d3d12_flag_enabled(read_local_text("d3d12-f32x.txt"));
        const int applied = vision_cpu
                                ? 0
                                : apply_gguf_gpu_layers(kVisionAllLayers, mp, gguf_path,
                                                        /*allow_q8_tied_embd=*/allow_q8_tied);
        log_output(std::string("[xllama] vision: llm_gpu=") + (applied > 0 ? "1" : "0") + "\n");
        int n_ctx = gguf_context_length(gguf_path);
        const int model_ctx = n_ctx;
        if (n_ctx <= 0)
            n_ctx = kVisionCtxCap;
        n_ctx = std::min(n_ctx, kVisionCtxCap);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(n_ctx);
        cp.n_batch = static_cast<uint32_t>(std::min(kVisionBatchCap, n_ctx));
        cp.n_ubatch = cp.n_batch;
        cp.n_threads = kVisionCpuThreads;
        cp.n_threads_batch = kVisionCpuThreads;
        apply_gguf_gpu_context(applied, cp, /*outputs_max=*/1);
        log_output(
            std::string("[xllama] vision: ctx=") + std::to_string(n_ctx) +
            " model_ctx=" + std::to_string(model_ctx) + " batch=" + std::to_string(cp.n_batch) +
            " threads=" + std::to_string(cp.n_threads) +
            " threads_batch=" + std::to_string(cp.n_threads_batch) + " f32x=" +
            (d3d12_flag_enabled(read_local_text("d3d12-f32x.txt")) ? "1" : "0") + " flash_attn=" +
            (d3d12_flag_enabled(read_local_text("d3d12-flash-attn.txt")) ? "1" : "0") + "\n");

        // Admission runs before any real allocation (session.cpp:528-563).
        // A failed dry run fails closed: never load outside the console budget.
        const auto need = estimate_session_memory(gguf_path, mp, cp, /*weights_resident=*/false);
        if (!need)
            return fail("cannot size the vision model before load");
        const MemoryVerdict verdict = admit_memory(need, n_ctx);
        if (!verdict.ok)
            return fail(verdict.message.c_str());

        llama_model* raw_model = llama_model_load_from_file(gguf_path.c_str(), mp);
        if (!raw_model)
            return fail("failed to load vision GGUF");
        r.state.model.reset(raw_model);

        llama_context* raw_ctx = llama_init_from_model(r.state.model.get(), cp);
        if (!raw_ctx)
            return fail("failed to create vision context");
        r.state.ctx.reset(raw_ctx);
        r.state.pools.attach(applied, r.state.ctx.get(), static_cast<int>(cp.n_threads),
                             static_cast<int>(cp.n_threads_batch));
        r.state.n_ctx = n_ctx;
        r.state.vocab = llama_model_get_vocab(r.state.model.get());
        if (!r.state.vocab)
            return fail("vision GGUF has no vocabulary");

        mtmd_context_params vp = mtmd_context_params_default();
        // P6: opt-in encoder on the xllama D3D12 backend. The mtmd context
        // needs the device registered before mtmd_init; apply_gguf_gpu_layers
        // does that as a side effect, but the vision CPU knob skips it.
        bool encoder_gpu = d3d12_flag_enabled(read_local_text("d3d12-vision.txt"));
        // The backend's Q8_0/F16 matmul support is tied to d3d12-vision.txt, so
        // the vision LLM can stay on D3D12 while the clip encoder falls back to
        // the CPU for bring-up/comparison.
        if (encoder_gpu && d3d12_flag_enabled(read_local_text("d3d12-vision-encoder-cpu.txt"))) {
            encoder_gpu = false;
            log_output("[xllama] vision: encoder forced to CPU by knob\n");
        }
        if (encoder_gpu && !ggml_d3d12_register()) {
            encoder_gpu = false;
            log_output("[xllama] vision: encoder gpu=1 requested but D3D12 register failed\n");
        }
        vp.use_gpu = encoder_gpu;
        vp.device = nullptr;
        log_output(std::string("[xllama] vision: encoder_gpu=") + (encoder_gpu ? "1" : "0") + "\n");
        vp.print_timings = false;
        vp.warmup = false;
        vp.n_threads = kVisionCpuThreads;
        // The vision tower keeps the scores (48 MiB/layer) in D3D12_Host on
        // the explicit path; ggml_flash_attn_ext fuses QK^T, softmax and P·V.
        // Default ON (opt-out, like the other accel knobs): the dk64 tower FA
        // porteiro passed on console (cast elem 24 + FA rel_err=1.95e-06,
        // TTFT 2.17s -> ~1.6s). Exact "0" content disables; nodes the D3D12
        // FA gate rejects (dk outside {64,128,256}, PSO absent) still fall
        // back through the sched, so other towers stay correct.
        {
            const std::string fa_knob = read_local_text("d3d12-vision-fa.txt");
            const auto fa_first = fa_knob.find_first_not_of(" \t\r\n");
            const bool fa_opt_out =
                fa_first != std::string::npos && fa_knob[fa_first] == '0' &&
                fa_knob.find_first_not_of(" \t\r\n", fa_first + 1) == std::string::npos;
            vp.flash_attn_type =
                fa_opt_out ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
    #ifdef _WIN32
        // Parity debugging: clip.cpp dumps the final image embeddings
        // (shape/stats/first 16 values) when this env var is set. The knob
        // keeps it off in production; mtmd_log_set routes the lines to the
        // app log.
        if (d3d12_flag_enabled(read_local_text("d3d12-vision-embd-dump.txt")))
            _putenv_s("MTMD_DEBUG_EMBEDDINGS", "1");
    #endif
        mtmd_context* raw_mctx = mtmd_init_from_file(mmproj_path.c_str(), r.state.model.get(), vp);
        if (!raw_mctx)
            return fail("failed to load mmproj");
        r.state.mctx.reset(raw_mctx);
        if (!mtmd_support_vision(r.state.mctx.get()))
            return fail("mmproj does not support vision input");

        r.state.sampler.reset(llama_sampler_init_greedy());
        if (!r.state.sampler)
            return fail("failed to create vision sampler");
        r.state.gguf_path = gguf_path;
        r.state.mmproj_path = mmproj_path;
    } catch (const std::exception& e) {
        const std::string msg = std::string("vision load failed: ") + e.what();
        log_output("[xllama] vision: " + msg + "\n");
        return fail(msg.c_str());
    } catch (...) {
        return fail("vision load failed (unknown exception)");
    }
    r.ready.store(true, std::memory_order_release);
    return true;
}

bool vision_generate(const VisionRequest& request, VisionResult* result) {
    if (!result)
        return false;
    auto set_err = [&](const char* msg) {
        result->ok = false;
        result->text.clear();
        result->error = msg;
        return false;
    };
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    if (!r.ready.load(std::memory_order_acquire) || !r.state.ctx || !r.state.mctx ||
        !r.state.sampler)
        return set_err("vision model is not loaded");

    try {
        // H74 R1: the per-request progress lines below (and the decode
        // token= line in the loop) stay silent unless
        // d3d12-verbose-log.txt = "1"; the knob is read once per process.
        const bool verbose_log = d3d12_verbose_log_enabled();
        if (verbose_log)
            log_output("[xllama] vision: generate begin\n");
        const auto t_begin = std::chrono::steady_clock::now();
        const auto elapsed_ms = [](std::chrono::steady_clock::time_point a,
                                   std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        // H20 outside-residual timers (knob, default off): partition the
        // prefill window into decode/tokenize/tower/batch/lm host segments so
        // tower_ms - vision_tower wall = tower build/split/alloc (idem LM).
        const bool h20 = d3d12_flag_enabled(read_local_text("d3d12-h20-timing.txt"));
        if (h20)
            ggml_d3d12_take_stats(nullptr); // discard residual; tower take counts only the tower
        double h20_decode_ms = 0.0;
        double h20_tokenize_ms = 0.0;
        const auto h20_now = [] { return std::chrono::steady_clock::now(); };
        // H52 R2 gap sub-timers, same knob and mold (clock reads only under
        // h20): knob_ms = h20 read above (from t_begin, stamped before the
        // read) + the single-batch read below; clear_ms = the
        // llama_memory_clear calls; eval_ms = tokenize-end -> eval entry
        // (contains the first clear and the single-batch read).
        double h20_gap_knob_ms = h20 ? elapsed_ms(t_begin, h20_now()) : 0.0;
        double h20_gap_clear_ms = 0.0;
        double h20_gap_eval_ms = 0.0;
        std::chrono::steady_clock::time_point t_h20_dec_end = t_begin;
        std::chrono::steady_clock::time_point t_h20_tok_end = t_begin;
        log_knob_snapshot(h20);
        // Phase stats: take_stats resets the backend counters, so the prefill
        // line covers the encoder + LLM prefill and the decode line the loop.
        const auto log_phase = [&](const char* phase) {
            D3d12PhaseStats stats;
            if (!ggml_d3d12_take_stats(&stats) || stats.calls == 0)
                return;
            log_output(format_d3d12_phase(phase, stats));
            const std::string per = format_d3d12_dispatch_profile(phase, stats.dispatch);
            if (!per.empty())
                log_output(per);
            const std::string layer = format_d3d12_layer_profile(phase, stats.layer);
            if (!layer.empty())
                log_output(layer);
        };
        const char* marker = mtmd_get_marker(r.state.mctx.get());
        if (!marker || !*marker || request.prompt.find(marker) == std::string::npos)
            return set_err("prompt is missing the media marker");
        if (!is_png_or_jpeg(request.image))
            return set_err("image must be PNG or JPEG bytes");
        if (request.image.size() > kVisionImageMaxBytes)
            return set_err("image too large: 6 MiB byte limit");
        // Header-only parse: reject huge dimensions before stb allocates RGB.
        int nx = 0, ny = 0, nc = 0;
        if (!stbi_info_from_memory(request.image.data(), static_cast<int>(request.image.size()),
                                   &nx, &ny, &nc))
            return set_err("invalid image header");
        if (nx <= 0 || ny <= 0 || nx > kVisionImageMaxDim || ny > kVisionImageMaxDim ||
            static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) > kVisionImageMaxPixels)
            return set_err("image too large: max 4096x4096 and 16 MP");
        if (verbose_log)
            log_output(std::string("[xllama] vision: image=") + std::to_string(nx) + "x" +
                       std::to_string(ny) + " channels=" + std::to_string(nc) +
                       " bytes=" + std::to_string(request.image.size()) + "\n");

        // mtmd-helper.cpp:404 decodes with stb_image (3 channels) and calls
        // mtmd_bitmap_init(nx, ny, rgb) at line 406; it also sets a SHA-256 id.
        mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        if (verbose_log)
            log_output("[xllama] vision: decode image\n");
        const auto t_h20_dec = h20 ? h20_now() : t_begin;
        auto decoded = mtmd_helper_bitmap_init_from_buf(r.state.mctx.get(), request.image.data(),
                                                        request.image.size(), false, opt);
        if (h20) {
            t_h20_dec_end = h20_now();
            h20_decode_ms = elapsed_ms(t_h20_dec, t_h20_dec_end);
        }
        if (!decoded.bitmap)
            return set_err("failed to decode image bytes");
        mtmd::bitmap_ptr bitmap(decoded.bitmap);

        mtmd_input_text text{request.prompt.data(), request.prompt.size(), /*add_special=*/true,
                             /*parse_special=*/true};
        const mtmd_bitmap* bitmaps[1] = {bitmap.get()};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (!chunks.ptr)
            return set_err("failed to allocate input chunks");
        if (verbose_log)
            log_output("[xllama] vision: prompt=\"" + escape_log(request.prompt, 512) + "\"\n");
        if (verbose_log)
            log_output("[xllama] vision: tokenize\n");
        const auto t_h20_tok = h20 ? h20_now() : t_begin;
        if (mtmd_tokenize(r.state.mctx.get(), chunks.ptr.get(), &text, bitmaps, 1) != 0)
            return set_err("mtmd_tokenize failed");
        if (h20) {
            t_h20_tok_end = h20_now();
            h20_tokenize_ms = elapsed_ms(t_h20_tok, t_h20_tok_end);
        }
        // eval_chunks requests logits on the last TEXT chunk only. A trailing
        // image chunk would leave no logits for the first sampled token.
        const size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
        if (n_chunks == 0 || mtmd_input_chunk_get_type(mtmd_input_chunks_get(
                                 chunks.ptr.get(), n_chunks - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT)
            return set_err("prompt must end with text after the media marker");

        const llama_pos need = mtmd_helper_get_n_pos(chunks.ptr.get());
        if (need <= 0 || need >= r.state.n_ctx)
            return set_err("prompt + image exceeds the vision context budget");

        // One image turn per call: a fresh KV, not a persistent chat session.
        // data=false skips the 107MiB memset (H72: recurrent state self-zeros
        // via the build_rs FILL on rs_z; attention KV is written by SET_ROWS
        // before any read and masked padding is skipped by the FA kernel).
        // Opt-out knob d3d12-vision-clear-data.txt exact "0" restores the
        // full memset (rollback). Metadata reset is identical either way.
        bool clear_data = false;
        if (const auto cc = read_local_file("d3d12-vision-clear-data.txt")) {
            const auto& s = *cc;
            const auto cf = s.find_first_not_of(" \t\r\n");
            if (cf != std::string::npos && s[cf] == '0' &&
                s.find_first_not_of(" \t\r\n", cf + 1) == std::string::npos)
                clear_data = true;
        }
        const auto t_h20_clear0 = h20 ? h20_now() : t_begin;
        llama_memory_clear(llama_get_memory(r.state.ctx.get()), clear_data);
        if (h20)
            h20_gap_clear_ms += elapsed_ms(t_h20_clear0, h20_now());
        llama_pos n_past = 0;
        if (verbose_log)
            log_output("[xllama] vision: eval chunks\n");
        // Opt-out knob: absent/empty/"1" enables the single mixed batch; an
        // exact "0" content leaves the helper path in charge. Preconditions
        // inside the function still fail closed to the helper.
        const auto t_h20_sknob0 = h20 ? h20_now() : t_begin;
        const auto single_content = read_local_file("d3d12-vision-single-batch.txt");
        if (h20)
            h20_gap_knob_ms += elapsed_ms(t_h20_sknob0, h20_now());
        bool single_opt_out = false;
        if (single_content) {
            const auto& s = *single_content;
            const auto first = s.find_first_not_of(" \t\r\n");
            single_opt_out = first != std::string::npos && s[first] == '0' &&
                             s.find_first_not_of(" \t\r\n", first + 1) == std::string::npos;
        }
        const bool single_batch = !single_opt_out;
        const char* single_reason = nullptr;
        int32_t rc = -2;
        if (request.on_prompt_progress)
            request.on_prompt_progress(static_cast<int>(need), 0, 0,
                                       elapsed_ms(t_begin, std::chrono::steady_clock::now()));
        bool single_ok = false;
        H20Segments h20_seg;
        const std::function<void()> on_tower_done = [&] { log_phase("vision_tower"); };
        const auto t_h20_eval0 = h20 ? h20_now() : t_begin;
        if (h20)
            h20_gap_eval_ms = elapsed_ms(t_h20_tok_end, t_h20_eval0);
        if (single_batch) {
            rc = vision_eval_chunks_single_batch(
                r.state.mctx.get(), r.state.ctx.get(), chunks.ptr.get(), 0, 0, /*logits_last=*/true,
                &n_past, &single_reason, h20 ? &h20_seg : nullptr, h20 ? &on_tower_done : nullptr);
            single_ok = (rc == 0);
            if (rc != 0 && rc != -2) {
                // Encode/process may have left partial ubatches behind; the
                // fresh-KV context makes clear + helper retry safe.
                const auto t_h20_clear1 = h20 ? h20_now() : t_begin;
                llama_memory_clear(llama_get_memory(r.state.ctx.get()), clear_data);
                if (h20)
                    h20_gap_clear_ms += elapsed_ms(t_h20_clear1, h20_now());
            }
        }
        log_single_batch_route(single_ok, single_ok ? nullptr : single_reason);
        if (rc != 0) {
            rc = mtmd_helper_eval_chunks(r.state.mctx.get(), r.state.ctx.get(), chunks.ptr.get(), 0,
                                         0, static_cast<int32_t>(llama_n_batch(r.state.ctx.get())),
                                         /*logits_last=*/true, &n_past);
        }
        if (rc != 0)
            return set_err("failed to evaluate prompt + image");
        const auto t_prefill = std::chrono::steady_clock::now();
        const double prefill_ms = elapsed_ms(t_begin, t_prefill);
        if (request.on_prompt_progress)
            request.on_prompt_progress(static_cast<int>(n_past), 0, static_cast<int>(n_past),
                                       prefill_ms);
        {
            const double ms = prefill_ms;
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] vision: prefill tokens=%d ms=%.0f tok_s=%.2f\n",
                          static_cast<int>(n_past), ms,
                          ms > 0.0 ? static_cast<double>(n_past) * 1000.0 / ms : 0.0);
            log_output(msg);
        }
        if (h20) {
            const double seg_sum = h20_decode_ms + h20_tokenize_ms + h20_seg.tower_ms +
                                   h20_seg.batch_ms + h20_seg.lm_ms;
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] h20-vision single=%d decode_ms=%.3f tokenize_ms=%.3f "
                          "tower_ms=%.3f batch_ms=%.3f lm_ms=%.3f gap_ms=%.3f prefill_ms=%.3f\n",
                          single_ok ? 1 : 0, h20_decode_ms, h20_tokenize_ms, h20_seg.tower_ms,
                          h20_seg.batch_ms, h20_seg.lm_ms, prefill_ms - seg_sum, prefill_ms);
            log_output(msg);
            // Gap partition (H52 section 4.3): pre = t_begin->decode-begin
            // (h20 knob read, snapshot rereads, header parse, logs), mid =
            // decode-end->tokenize-begin, eval = tokenize-end->eval entry,
            // resid = single-batch preamble before its tower timer + route
            // log (the whole helper eval when single-batch fell back, where
            // tower/batch/lm stay zero). eval contains the first clear and
            // the single-batch read: do not sum every field.
            const double gap_all = prefill_ms - seg_sum;
            const double pre_gap = elapsed_ms(t_begin, t_h20_dec);
            const double mid_gap = elapsed_ms(t_h20_dec_end, t_h20_tok);
            const double resid_gap = gap_all - (pre_gap + mid_gap + h20_gap_eval_ms);
            char gmsg[320];
            std::snprintf(gmsg, sizeof(gmsg),
                          "[xllama] h20-gap clear_ms=%.3f knob_ms=%.3f eval_ms=%.3f "
                          "pre_ms=%.3f mid_ms=%.3f resid_ms=%.3f gap_ms=%.3f\n",
                          h20_gap_clear_ms, h20_gap_knob_ms, h20_gap_eval_ms, pre_gap, mid_gap,
                          resid_gap, gap_all);
            log_output(gmsg);
        }
        log_phase("vision_prefill");

        const int budget =
            std::max(1, std::min(request.max_tokens, r.state.n_ctx - static_cast<int>(n_past)));
        std::string out;
        llama_batch batch = llama_batch_init(1, 0, 1);
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            llama_batch_free(batch);
            return set_err("failed to allocate vision decode batch");
        }
        const bool trace = d3d12_flag_enabled(read_local_text("d3d12-vision-oplog.txt"));
        const int n_vocab = llama_vocab_n_tokens(r.state.vocab);
        // reasoning_effort: resolve the template's delimiters to single token
        // ids, exactly as Session::generate does. Anything else leaves the cap
        // off (the reply still splits on text).
        llama_token reasoning_open = -1;
        llama_token reasoning_close = -1;
        if (request.reasoning_budget > 0 && !request.reasoning_open_tag.empty() &&
            !request.reasoning_close_tag.empty()) {
            const auto one = [&](const std::string& text) -> llama_token {
                llama_token id = -1;
                if (llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                   &id, 1, false, true) != 1)
                    return -1;
                return id;
            };
            reasoning_open = one(request.reasoning_open_tag);
            reasoning_close = one(request.reasoning_close_tag);
            if (reasoning_open < 0 || reasoning_close < 0) {
                log_output(
                    "[xllama] vision: reasoning delimiters are not single tokens; cap off\n");
                reasoning_open = -1;
                reasoning_close = -1;
            }
        }
        // The tool template's grammar (ADR 0005), built as llama-server does:
        // lazy with its trigger, or full from the first token. The reasoning
        // cap stays off with a grammar: a forced closer could violate it.
        LlamaSamplerPtr grammar(make_grammar_sampler(r.state.vocab, request.grammar));
        if (!request.grammar.empty()) {
            if (!grammar)
                return set_err("tool grammar did not parse");
            if (!request.grammar.lazy &&
                !prefill_grammar(grammar.get(), r.state.vocab, request.grammar.generation_prompt))
                return set_err("tool grammar rejected the generation prompt");
        }
        const bool reasoning_cap =
            !grammar && request.reasoning_budget > 0 && reasoning_open >= 0 && reasoning_close >= 0;
        // Special tokens the template emits as text (the reasoning delimiters
        // and the tool markers) must reach the splitter/parser, not vanish.
        std::unordered_set<llama_token> preserved;
        for (const std::string& text : request.preserved_tokens) {
            llama_token id = 0;
            if (llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()), &id,
                               1, false, true) == 1)
                preserved.insert(id);
        }
        // One token through the chain, checked against the grammar on rejection
        // exactly as decode_loop's sample_with_grammar does.
        std::vector<llama_token_data> grammar_cur(static_cast<size_t>(n_vocab > 0 ? n_vocab : 0));
        const auto sample_grammar = [&]() -> llama_token {
            auto fill = [&] {
                const float* logits = llama_get_logits_ith(r.state.ctx.get(), -1);
                for (llama_token i = 0; i < n_vocab; ++i)
                    grammar_cur[static_cast<size_t>(i)] = llama_token_data{i, logits[i], 0.0f};
                return llama_token_data_array{grammar_cur.data(), grammar_cur.size(), -1, false};
            };
            llama_token_data_array all = fill();
            llama_sampler_apply(r.state.sampler.get(), &all);
            llama_token id = all.data[all.selected].id;
            llama_token_data one_data{id, 1.0f, 0.0f};
            llama_token_data_array one{&one_data, 1, -1, false};
            llama_sampler_apply(grammar.get(), &one);
            if (one.data[0].logit == -INFINITY) {
                all = fill();
                llama_sampler_apply(grammar.get(), &all);
                llama_sampler_apply(r.state.sampler.get(), &all);
                id = all.data[all.selected].id;
            }
            llama_sampler_accept(grammar.get(), id);
            llama_sampler_accept(r.state.sampler.get(), id);
            return id;
        };
        // The template's generation prompt ends at [/INST]: the model emits
        // its own opener, so the budget starts outside the block.
        bool in_reasoning = false;
        int reasoning_tokens = 0;
        log_output("[xllama] vision: sample\n");
        const int n_prompt = static_cast<int>(n_past);
        std::chrono::steady_clock::time_point t_first{};
        double ttft_ms = 0.0;
        int n_out = 0;
        bool aborted = false;
        for (int i = 0; i < budget; ++i) {
            if (request.abort_flag && request.abort_flag->load()) {
                aborted = true;
                break;
            }
            const bool force_close =
                reasoning_cap && in_reasoning && reasoning_tokens >= request.reasoning_budget;
            llama_token tok;
            if (force_close) {
                tok = reasoning_close;
                llama_sampler_accept(r.state.sampler.get(), tok);
            } else if (grammar) {
                tok = sample_grammar();
            } else {
                tok = llama_sampler_sample(r.state.sampler.get(), r.state.ctx.get(), -1);
                llama_sampler_accept(r.state.sampler.get(), tok);
            }
            if (llama_vocab_is_eog(r.state.vocab, tok))
                break;
            std::string piece;
            append_piece(piece, r.state.vocab, tok, preserved.count(tok) > 0);
            out += piece;
            if (request.on_token)
                request.on_token(piece);
            if (reasoning_cap) {
                if (tok == reasoning_open) {
                    if (!in_reasoning) {
                        in_reasoning = true;
                        reasoning_tokens = 0;
                    }
                } else if (tok == reasoning_close) {
                    in_reasoning = false;
                } else if (in_reasoning) {
                    ++reasoning_tokens;
                }
            }
            if (n_out == 0) {
                t_first = std::chrono::steady_clock::now();
                const double ttft = elapsed_ms(t_begin, t_first);
                ttft_ms = ttft;
                char msg[192];
                const float* logits = llama_get_logits_ith(r.state.ctx.get(), -1);
                if (logits && n_vocab > 0 && tok >= 0 && tok < n_vocab) {
                    int argmax = 0;
                    float best = logits[0];
                    for (int v = 1; v < n_vocab; ++v)
                        if (logits[v] > best) {
                            best = logits[v];
                            argmax = v;
                        }
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] vision: ttft_ms=%.0f first token=%d logit=%.3f "
                                  "argmax=%d argmax_logit=%.3f\n",
                                  ttft, tok, logits[tok], argmax, best);
                } else {
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] vision: ttft_ms=%.0f first token=%d (no logits)\n",
                                  ttft, tok);
                }
                log_output(msg);
            }
            ++n_out;
            if (request.on_generation_timings) {
                GenerationTimings timings;
                timings.cache_n = 0;
                timings.prompt_n = n_prompt;
                timings.prompt_ms = prefill_ms;
                timings.predicted_n = n_out;
                timings.predicted_ms = elapsed_ms(t_prefill, std::chrono::steady_clock::now());
                timings.ttft_ms = ttft_ms;
                request.on_generation_timings(timings);
            }
            if (trace) {
                char msg[192];
                const std::string shown = escape_log(piece, 40);
                std::snprintf(msg, sizeof(msg), "[xllama] vision: token[%d] id=%d piece=\"%s\"\n",
                              i, tok, shown.c_str());
                log_output(msg);
            }
            if (i + 1 == budget)
                break;
            // llama_batch_get_one leaves pos/logits null; this loop needs both.
            batch.n_tokens = 1;
            batch.token[0] = tok;
            batch.pos[0] = n_past++;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            if (verbose_log)
                log_output("[xllama] vision: decode token=" + std::to_string(tok) + "\n");
            const auto t_dec = std::chrono::steady_clock::now();
            if (llama_decode(r.state.ctx.get(), batch) != 0) {
                llama_batch_free(batch);
                return set_err("vision decode failed");
            }
            if (trace) {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "[xllama] vision: decoded token=%d ms=%.1f\n", tok,
                              elapsed_ms(t_dec, std::chrono::steady_clock::now()));
                log_output(msg);
            }
        }
        llama_batch_free(batch);
        log_phase("vision_decode");
        const auto t_end = std::chrono::steady_clock::now();
        {
            const double ms = n_out > 1 ? elapsed_ms(t_first, t_end) : 0.0;
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] vision: decode tokens=%d ms=%.0f tok_s=%.2f%s\n", n_out, ms,
                          ms > 0.0 ? static_cast<double>(n_out - 1) * 1000.0 / ms : 0.0,
                          aborted ? " aborted=1" : "");
            log_output(msg);
        }
        {
            const std::string shown = escape_log(out, 240);
            log_output("[xllama] vision: text=\"" + shown + "\"\n");
        }
        result->text = std::move(out);
        result->error.clear();
        result->n_prompt = n_prompt;
        result->n_generated = n_out;
        result->hit_limit = n_out >= budget;
        result->n_p_eval = n_prompt;
        result->t_p_eval_ms = prefill_ms;
        result->t_eval_ms = elapsed_ms(t_prefill, t_end);
        result->t_first_token_ms = ttft_ms;
        result->ok = true;
        return true;
    } catch (const std::exception& e) {
        result->ok = false;
        result->text.clear();
        result->error = std::string("vision generation failed: ") + e.what();
        log_output("[xllama] vision: " + result->error + "\n");
        return false;
    } catch (...) {
        return set_err("vision generation failed (unknown exception)");
    }
}

const void* vision_llama_model() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.ready.load(std::memory_order_acquire) && r.state.model ? r.state.model.get() : nullptr;
}

int vision_context_size() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.ready.load(std::memory_order_acquire) ? r.state.n_ctx : 0;
}

int vision_count_tokens(const std::string& text) {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    if (!r.ready.load(std::memory_order_acquire) || !r.state.vocab)
        return 0;
    const int32_t n = llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     nullptr, 0, true, true);
    return n < 0 ? -n : n;
}

void vision_unload() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    r.ready.store(false, std::memory_order_release);
    r.state.reset();
}

} // namespace xllama

#else // !XLLAMA_USE_MTMD

namespace xllama {

bool vision_available() {
    return false;
}

bool vision_load(const std::string&, const std::string&, std::string* error) {
    if (error)
        *error = "vision support is not compiled in (XLLAMA_USE_MTMD is undefined)";
    return false;
}

bool vision_generate(const VisionRequest&, VisionResult* result) {
    if (result) {
        result->ok = false;
        result->error = "vision support is not compiled in (XLLAMA_USE_MTMD is undefined)";
    }
    return false;
}

const void* vision_llama_model() {
    return nullptr;
}

int vision_context_size() {
    return 0;
}

int vision_count_tokens(const std::string&) {
    return 0;
}

void vision_unload() {}

} // namespace xllama

#endif
