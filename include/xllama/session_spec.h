// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// One resolver from catalogue data to session load parameters (ADR 0007, audit
// F03). GUI chat, LAN chat, embeddings and pull all build their session here, so
// a model loads the same way whichever surface asks first, and the hub can tell
// whether the resident session is the one being asked for. WinRT-free: the UWP
// side only copies its wide-string manifest entry into CatalogueLoad.
#pragma once

#include "xllama/app_settings.h"   // settings.json context keys
#include "xllama/local_knob.h"     // read_local_file
#include "xllama/routing_policy.h" // catalogue_n_ctx, resolve_gguf_gpu_layers
#include "xllama/session.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <string>

namespace xllama {

// Declared in ggml_d3d12.h; repeated here so this WinRT-free resolver does not
// pull the ggml headers into every surface that builds SessionParams.
bool d3d12_flash_attn_enabled();

// C4 — context/batch catalogues and the one resolver from an operator request
// to the values a llama.cpp context is opened with (r63, docs/10).
namespace context_batch {

// Safe defaults when the D3D12 flash-attention path is on: 8k fits 96 MiB of
// LFM2.5 KV on the device (and another ~96 MiB in host memory), 256 logical
// columns submitted 256-wide (measured +6% prefill vs 64-wide submits on the
// Xbox One; the load-time dry-run still admits or refuses). With FA off the
// caller's
// current values stand, so no existing configuration regresses.
inline constexpr int kFaCtxDefault = 8192;
inline constexpr int kFaBatchDefault = 256;
inline constexpr int kFaUbatchDefault = 256;
inline constexpr int kMaxChunkFa = 256;
inline constexpr int kMaxChunkNoFa = 64;
inline constexpr int kDefaultChunkCpu = 2048;
inline constexpr int kDefaultUbatchCpu = 512;

// LFM2.5-1.2B: 6 attention layers * 512 (8 kv heads * 64) * 2 (K+V) * 2 bytes
// = 12 KiB per token INCLUDING both caches: 2k=24, 4k=48, 8k=96, 16k=192 MiB.
inline constexpr std::size_t kKvBytesPerTokenLfm25 = 6 * 512 * 2 * 2;
inline constexpr std::size_t kv_bytes_estimate(int n_ctx) {
    return n_ctx > 0 ? static_cast<std::size_t>(n_ctx) * kKvBytesPerTokenLfm25 : 0;
}
inline constexpr std::size_t kv_mib_estimate(int n_ctx) {
    return kv_bytes_estimate(n_ctx) / (1024u * 1024u);
}

inline bool in_choices(const int* choices, std::size_t n, int value) {
    for (std::size_t i = 0; i < n; ++i)
        if (choices[i] == value)
            return true;
    return false;
}
inline bool is_ctx_choice(int value) {
    return in_choices(
        settings_limits::kCtxChoices,
        sizeof(settings_limits::kCtxChoices) / sizeof(settings_limits::kCtxChoices[0]), value);
}
inline bool is_batch_choice(int value) {
    return in_choices(
        settings_limits::kBatchChoices,
        sizeof(settings_limits::kBatchChoices) / sizeof(settings_limits::kBatchChoices[0]), value);
}

struct Resolved {
    int n_ctx = 0;    // allowed context, before the model's trained-context cap
    int n_batch = 0;  // logical batch as configured
    int n_ubatch = 0; // physical ubatch as configured
    int chunk = 0;    // max tokens in one llama_decode (logical submit)
    bool fa = false;  // the D3D12 flash-attention path is available
};

// A request of 0 inherits |*_fallback|; a non-zero value outside the catalogue
// also falls back (never silently widens the memory budget). On the D3D12 path
// the logical batch and the physical ubatch are both capped (256 FA on, 64 FA
// off); llama.cpp splits the rest. The FA cap is a submit-size limit, not a
// memory promise: the session dry-run still admits or refuses the load.
inline Resolved resolve(int ctx, int batch, int ubatch, int ctx_fallback, int batch_fallback,
                        int ubatch_fallback, bool fa_on, bool gpu_on) {
    Resolved r;
    r.fa = fa_on && gpu_on;
    r.n_ctx = ctx > 0 && is_ctx_choice(ctx) ? ctx : ctx_fallback;
    r.n_batch = batch > 0 && is_batch_choice(batch) ? batch : batch_fallback;
    r.n_ubatch = ubatch > 0 && is_batch_choice(ubatch) ? ubatch : ubatch_fallback;
    r.chunk = r.n_batch > 0 ? r.n_batch : kDefaultChunkCpu;
    if (gpu_on) {
        const int cap = r.fa ? kMaxChunkFa : kMaxChunkNoFa;
        r.chunk = std::min(r.chunk, cap);
        r.n_ubatch = r.n_ubatch > 0 ? std::min(r.n_ubatch, cap) : cap;
    } else if (r.n_ubatch <= 0) {
        r.n_ubatch = kDefaultUbatchCpu;
    }
    return r;
}

// One home for the settings -> SessionParams step. Every surface builds its
// params through resolve_session_params, so GUI, API, embeddings and pull all
// honour the same context/batch choice. A corrupt or absent file leaves the
// catalogue/FA defaults intact (fail-closed).
inline void apply_settings(SessionParams& sp) {
    const auto text = read_local_file(kSettingsFileName);
    if (!text)
        return;
    const AppSettingsLoad loaded = parse_app_settings(*text);
    if (!loaded.error.empty())
        return;
    const AppSettings& s = loaded.settings;
    const bool fa_on = sp.n_gpu_layers > 0 && d3d12_flash_attn_enabled();
    const Resolved r = resolve(s.n_ctx, s.n_batch, s.n_ubatch, fa_on ? kFaCtxDefault : sp.n_ctx,
                               fa_on ? kFaBatchDefault : sp.n_batch,
                               fa_on ? kFaUbatchDefault : sp.n_ubatch, fa_on, sp.n_gpu_layers > 0);
    sp.n_ctx = r.n_ctx;
    sp.n_batch = r.n_batch;
    sp.n_ubatch = r.n_ubatch;
}

} // namespace context_batch

// The catalogue fields that decide how a model is loaded.
struct CatalogueLoad {
    bool found = false; // false: not in the catalogue, load with the defaults
    bool gguf = false;  // kind "gguf" (llama.cpp); else ORT GenAI
    int n_ctx = 0;      // raw catalogue value, bounded by catalogue_n_ctx
    int gpu_layers = 0; // catalogue default; the operator knob may override it
    std::string lora;   // adapter file relative to the model directory
    float lora_scale = 1.0f;
};

// Operator override for llama.cpp thread count on interactive GGUF sessions
// (GUI and LAN API). Absent, 0, any non-positive value, or a value above
// kGgufNThreadsMax keeps SessionParams::n_threads at 0 (auto). Any other count
// is used as-is: the UWP auto cap of 6 (platform.cpp) is deliberately not
// applied, so an operator can measure past it.
inline constexpr int kGgufNThreadsKnobAbsent = -1;
// GGML_MAX_N_THREADS at the pinned llama.cpp; ggml-cpu sizes fixed arrays by
// it. session.cpp static_asserts the two agree.
inline constexpr int kGgufNThreadsMax = 512;

inline constexpr int resolve_gguf_n_threads(int knob) {
    return (knob < 1 || knob > kGgufNThreadsMax) ? 0 : knob;
}

// `model_dir` is where the model's files live (resolve_model_path on the bare
// name); the adapter is resolved against it. `gpu_layers_knob` is the operator
// override read by the caller (-1 = none, see resolve_gguf_gpu_layers).
// `threads_knob` is the same for llama.cpp thread count (0 = auto when
// absent, zero, or invalid).
inline SessionParams resolve_session_params(const std::string& model, const CatalogueLoad& c,
                                            const std::string& model_dir, int gpu_layers_knob,
                                            int threads_knob = kGgufNThreadsKnobAbsent) {
    SessionParams sp;
    sp.model_path = model;
    sp.n_ctx = kDefaultNCtx;
    sp.n_threads = resolve_gguf_n_threads(threads_knob);
    if (c.found) {
        sp.n_ctx = catalogue_n_ctx(c.n_ctx, c.gguf);
        if (c.gguf) {
            sp.backend = Backend::LlamaCpp;
            sp.n_gpu_layers = resolve_gguf_gpu_layers(c.gpu_layers, gpu_layers_knob);
            if (!c.lora.empty()) {
                sp.lora_path = model_dir;
                constexpr char sep = static_cast<char>(std::filesystem::path::preferred_separator);
                if (!sp.lora_path.empty() && sp.lora_path.back() != sep &&
                    sp.lora_path.back() != '/')
                    sp.lora_path.push_back(sep);
                sp.lora_path += c.lora;
                sp.lora_scale = c.lora_scale;
            }
        }
    }
    // The catalogue (or CLI) request is the default; settings.json may raise
    // it up to the C4 catalogue, subject to the model cap (bound_gguf_n_ctx) and
    // the memory admission at load. options.num_ctx on the API still reduces it.
    context_batch::apply_settings(sp);
    return sp;
}

// Two parameter sets load the same thing into RAM. Sampling is per generate
// and threads are a tuning knob, so neither is part of the load identity.
// C4: n_batch/n_ubatch size the KV and compute buffers, so changing one is a
// different load and must not silently reuse the resident session.
inline bool same_load(const SessionParams& a, const SessionParams& b) {
    // draft_max is a load parameter only while a draft model is configured:
    // draft-k.txt alone must not force a reload of the resident session.
    const bool same_draft = a.draft_model_path == b.draft_model_path &&
                            (a.draft_model_path.empty() || a.draft_max == b.draft_max);
    return a.model_path == b.model_path && a.backend == b.backend && a.n_ctx == b.n_ctx &&
           a.n_batch == b.n_batch && a.n_ubatch == b.n_ubatch && a.n_gpu_layers == b.n_gpu_layers &&
           a.lora_path == b.lora_path && a.lora_scale == b.lora_scale && a.kv_q8 == b.kv_q8 &&
           a.prefix_snapshots == b.prefix_snapshots && same_draft;
}

} // namespace xllama
