// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Internal: the opt-in draft model of speculative decoding. One place resolves
// its catalogue id, sizes its CPU-only context, admits it beside the main model
// and loads it, shared by the resident session and the one-shot inference path.
// Needs llama.h, so it stays out of the public include/ tree.
#pragma once

#include "llama.h"
#include "llama_gpu.h" // gguf_context_length, apply_gguf_gpu_layers
#include "memory_estimate.h"
#include "xllama/llama_raii.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/speculative.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>

namespace xllama {

// Everything a draft model load is decided from, built before any weight is
// read so the admission can charge the pair (main + draft) up front.
struct DraftSpecPlan {
    std::string id;   // catalogue id or path as configured, for logs
    std::string path; // resolved .gguf
    llama_model_params mparams;
    llama_context_params cparams;
    int k = 0;     // draft depth for this load
    int n_ctx = 0; // context actually requested
};

// Token ids are only interchangeable when both vocabularies map every id to
// the same piece; the draft's tokenizer is otherwise never used (it only reads
// ids), so this is the whole compatibility contract.
inline bool same_vocabulary(const llama_vocab* a, const llama_vocab* b) {
    const int n = llama_vocab_n_tokens(a);
    if (n != llama_vocab_n_tokens(b))
        return false;
    for (llama_token t = 0; t < n; ++t) {
        char pa[256] = {};
        char pb[256] = {};
        const int la = llama_token_to_piece(a, t, pa, sizeof(pa), 0, true);
        const int lb = llama_token_to_piece(b, t, pb, sizeof(pb), 0, true);
        if (la != lb)
            return false;
        if (la >= 0) {
            if (std::memcmp(pa, pb, static_cast<std::size_t>(la)) != 0)
                return false;
            continue;
        }
        // Piece longer than the stack buffer: both report -required length.
        std::string sa(static_cast<std::size_t>(-la) + 1, '\0');
        std::string sb(static_cast<std::size_t>(-lb) + 1, '\0');
        const int fa = llama_token_to_piece(a, t, sa.data(), static_cast<int>(sa.size()), 0, true);
        const int fb = llama_token_to_piece(b, t, sb.data(), static_cast<int>(sb.size()), 0, true);
        if (fa != fb || fa < 0 ||
            sa.compare(0, static_cast<std::size_t>(fa), sb, 0, static_cast<std::size_t>(fb)) != 0)
            return false;
    }
    return true;
}

// Resolve |model_id| like a main model, size a CPU-only draft context for
// |main_n_ctx| plus k speculative cells, and cap it at the draft model's
// trained context. nullopt with *err set when a configured draft cannot be
// used: the knob is explicit, so a typo fails the load instead of silently
// doing nothing. Empty id = off, nullopt with *err untouched.
inline std::optional<DraftSpecPlan> plan_draft_spec(const std::string& model_id, int main_n_ctx,
                                                    int n_threads, int k, std::string* err) {
    if (model_id.empty())
        return std::nullopt;
    DraftSpecPlan plan;
    plan.id = model_id;
    plan.k = std::clamp(k, 1, kDraftSpecKMax);
    plan.path = first_gguf_in_dir(resolve_model_path(model_id));
    if (plan.path.empty()) {
        if (err)
            *err = "draft model not found: " + model_id;
        return std::nullopt;
    }

    plan.mparams = llama_model_default_params();
    // CPU only: on the console the main model owns the GPU budget, and a
    // second D3D12 context would compete with it for the same device.
    apply_gguf_gpu_layers(0, plan.mparams, plan.path);

    plan.cparams = llama_context_default_params();
    // One verify batch of k tokens can sit past the main sequence, so the
    // draft needs k extra cells; +2 keeps the bonus token's slot.
    plan.n_ctx = main_n_ctx + plan.k + 2;
    const int trained = gguf_context_length(plan.path);
    if (trained > 0 && plan.n_ctx > trained) {
        plan.n_ctx = trained;
        log_output("[xllama] draft model context " + std::to_string(trained) +
                   " is shorter than the main one: speculation stops when it fills\n");
    }
    plan.cparams.n_ctx = static_cast<uint32_t>(plan.n_ctx);
    plan.cparams.n_threads = static_cast<uint32_t>(std::max(n_threads, 1));
    plan.cparams.n_threads_batch = plan.cparams.n_threads;
    // Modest prefill tiles: a draft is small, and its compute buffers scale
    // with the physical batch.
    plan.cparams.n_batch = static_cast<uint32_t>(std::min(plan.n_ctx, 512));
    plan.cparams.n_ubatch =
        static_cast<uint32_t>(std::min(static_cast<int>(plan.cparams.n_batch), 128));
    return plan;
}

// Charge a planned draft (weights + context + compute) into |need|. False when
// the dry run fails: the caller refuses rather than loading blind.
inline bool estimate_draft_spec(const DraftSpecPlan& plan, SessionMemory* need) {
    const std::optional<SessionMemory> draft =
        estimate_session_memory(plan.path, plan.mparams, plan.cparams);
    if (!draft)
        return false;
    *need = add_session_memory(*need, *draft);
    return true;
}

// Load the draft weights, refuse a vocabulary that does not match the main
// model (token-id verification would be meaningless), and create its context.
// Fails closed with *err; on success logs the one init line.
inline bool load_draft_spec(const DraftSpecPlan& plan, const llama_vocab* main_vocab,
                            LlamaModelPtr* model, LlamaContextPtr* ctx, std::string* err) {
    llama_model* raw = llama_model_load_from_file(plan.path.c_str(), plan.mparams);
    if (!raw) {
        if (err)
            *err = "failed to load draft model: " + plan.id;
        return false;
    }
    LlamaModelPtr draft(raw);
    if (!same_vocabulary(main_vocab, llama_model_get_vocab(raw))) {
        if (err)
            *err = "draft model vocabulary differs from the main model: " + plan.id;
        return false;
    }
    llama_context* raw_ctx = llama_init_from_model(raw, plan.cparams);
    if (!raw_ctx) {
        if (err)
            *err = "failed to create draft context: " + plan.id;
        return false;
    }
    ctx->reset(raw_ctx);
    *model = std::move(draft);
    log_output("[xllama] draft_spec=ready k=" + std::to_string(plan.k) + " model=" + plan.id +
               "\n");
    return true;
}

} // namespace xllama
