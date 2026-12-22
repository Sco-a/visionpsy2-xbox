// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Prompt-budget constants, context-size resolution, catalogue role checks and
// the chars-per-token estimation shared by the UI prompt plan and the
// KV-reuse overflow guess. The per-turn EP routing policy this file used to
// own was removed with the DML lane: this fork ships no DML backend, and a
// GGUF catalogue model runs directly on the D3D12 backend.
#pragma once

#include "xllama/inference_params.h" // kDefaultNCtx

#include <cstddef>
#include <string_view>

#include "xllama/inference_params.h" // kDefaultNCtx

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace xllama {

// ---------------------------------------------------------------------------
// Prompt budget
// ---------------------------------------------------------------------------
// estimate_tokens_from_chars sizes a prompt when no tokenizer is resident yet
// (the UI prompt plan and the KV-reuse overflow guess). Nothing that decides
// what the model sees uses it: fit_prompt counts tokens. Measured 2026-07-21
// on the console with a small reference tokenizer: 7100 chars of English prose ->
// 1329 real tokens = 5.34 chars/token (bench/prompts/standard-512.txt gives
// 4.84 with its ChatML markup counted).
//
// 5.0 is deliberately below the measured 5.34: underestimating chars-per-token
// means overestimating tokens, so the KV-reuse overflow guess errs toward the
// long-prompt path. Erring this way costs a reuse attempt or a retry, not
// correctness. Non-Latin scripts tokenize far denser and this estimate does
// not model them.
inline constexpr double kEstimatedCharsPerToken = 5.0;

// Coding workloads (source, diffs, stack traces) tokenize denser / less
// predictably than prose. A lower chars-per-token overestimates tokens — same
// direction as the prose constant.
inline constexpr double kEstimatedCharsPerTokenCoding = 3.5;

// Token budget for the prompt itself, sized against kDefaultNCtx
// (inference_params.h) with ~250 tokens left for generation —
// tests/test_routing_policy.cpp pins the relation (#171).
inline constexpr int kMaxPromptTokens = 1800;

// Room reserved for the model reply. Owned by xllama::fit_prompt
// (prompt_budget.h), which enforces it EXACTLY with the model's tokenizer; this
// floor is capped at half the loaded context for short models.
//
// It deliberately does NOT enter the estimate ceiling below: they are two
// different constraints with two different owners, and conflating them once
// put the ceiling under the number the long-prompt path compares against.
inline constexpr int kReservedGenerationTokens = 250;

// Catalogue n_ctx: 0 / omit means kDefaultNCtx, and requests start at
// kMinSessionNCtx. A GGUF can open smaller than requested. There is no fixed maximum here (#570).
// Each backend applies its own bound when the session opens:
//   - GGUF: bound_gguf_n_ctx caps the request at the model's trained context.
//     The memory admission (memory_admission.h) then sizes the real KV and
//     recurrent state at that n_ctx and refuses a load that would not fit.
//   - A session with no memory admission keeps kMaxUnadmittedNCtx
//     (bound_unadmitted_n_ctx): every ORT GenAI session, and a GGUF load whose
//     no_alloc dry run failed. There this cap is all that keeps a bad override
//     from exhausting the console KV pool.
inline constexpr int kMinSessionNCtx = 512;
inline constexpr int kMaxUnadmittedNCtx = 8192;

// Resolve a catalogue (or CLI) n_ctx request: 0 means shipping default.
inline constexpr int resolve_n_ctx(int requested) {
    if (requested <= 0)
        return kDefaultNCtx;
    if (requested < kMinSessionNCtx)
        return kMinSessionNCtx;
    return requested;
}

// A session's own n_ctx request: 0 means kDefaultNCtx, anything else stands.
// The kMinSessionNCtx floor is a catalogue rule (resolve_n_ctx, applied by
// catalogue_n_ctx). SessionParams from the SDK, the CLI or a test keep a small
// context on purpose, e.g. 128 tokens to force a context shift.
inline constexpr int session_n_ctx(int requested) {
    return requested > 0 ? requested : kDefaultNCtx;
}

// A GGUF session's context: the request, capped at the model's trained context
// (GGUF `<arch>.context_length`). Above it, llama.cpp only warns and the model
// runs past what it was trained on. If n_ctx_train is unknown (<= 0) the request
// stands, because the admission still bounds memory.
inline constexpr int bound_gguf_n_ctx(int requested, int n_ctx_train) {
    const int n = session_n_ctx(requested);
    return (n_ctx_train > 0 && n > n_ctx_train) ? n_ctx_train : n;
}

// The context of a session that no memory admission checked: ORT GenAI
// (max_length), or a GGUF load whose dry run failed.
inline constexpr int bound_unadmitted_n_ctx(int requested) {
    const int n = session_n_ctx(requested);
    return n > kMaxUnadmittedNCtx ? kMaxUnadmittedNCtx : n;
}

// The n_ctx a catalogue entry asks its session for, before the model file is
// read: the catalogue's default and floor (resolve_n_ctx), then the backend's
// pre-load bound. Used by the resolver and by the surfaces that plan a prompt
// before loading. A GGUF session can still open smaller (bound_gguf_n_ctx);
// after the load, Session::context_length() is the context that holds.
inline constexpr int catalogue_n_ctx(int requested, bool gguf) {
    const int n = resolve_n_ctx(requested);
    return gguf ? n : bound_unadmitted_n_ctx(n);
}

// GGUF layers on the d3d12 backend for a session (docs/gguf-gpu-decode.md, D3).
// The catalogue entry carries the per-model default (`gpu_layers`, 0 = CPU),
// set only for models whose D2-r2 gate passed at their catalogue n_ctx. The
// operator knob LocalState\gguf_gpu_layers.txt, when present, always wins — 0
// included, so the CPU can be forced without a catalogue change.
inline constexpr int kGgufGpuLayersKnobAbsent = -1;

inline constexpr int resolve_gguf_gpu_layers(int catalogue_layers, int knob) {
    if (knob >= 0)
        return knob;
    return catalogue_layers > 0 ? catalogue_layers : 0;
}

// Estimate ceiling for a session opened at |n_ctx|: the bound the CONTEXT puts
// on a prompt (the KV-reuse overflow guess compares against it). Not the
// reply's budget — that is fit_prompt's, applied exactly and later. The
// shipping default keeps the historical kMaxPromptTokens constant (not n-250)
// so the #171 pin cannot drift by arithmetic alone when kDefaultNCtx is
// retuned with it.
inline constexpr int max_prompt_tokens_for_n_ctx(int n_ctx) {
    const int n = resolve_n_ctx(n_ctx);
    if (n == kDefaultNCtx)
        return kMaxPromptTokens;
    const int budget = n - kReservedGenerationTokens;
    return budget < 256 ? 256 : budget;
}

// Catalogue `role` field (ASCII, case-insensitive). Only "coding" is special
// today: denser token estimate in the UI trimmer. The system prompt is one
// text for every role (chat_prompt.h); the Settings box is never rewritten
// from this flag.
inline bool role_is_coding(std::string_view role) {
    if (role.size() != 6)
        return false;
    constexpr char kCoding[] = "coding";
    for (size_t i = 0; i < 6; ++i) {
        char c = role[i];
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
        if (c != kCoding[i])
            return false;
    }
    return true;
}

// Catalogue role "embedding" marks models that must not appear in the chat
// picker and must not be sent to Session::generate (POST /v1/chat/completions
// returns 400). Exact match, case-insensitive.
inline bool role_is_embedding(std::string_view role) {
    if (role.size() != 9)
        return false;
    constexpr char kEmbedding[] = "embedding";
    for (size_t i = 0; i < 9; ++i) {
        char c = role[i];
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
        if (c != kEmbedding[i])
            return false;
    }
    return true;
}

inline double chars_per_token_for_role(std::string_view role) {
    return role_is_coding(role) ? kEstimatedCharsPerTokenCoding : kEstimatedCharsPerToken;
}

inline constexpr int estimate_tokens_from_chars(std::size_t chars, double chars_per_token) {
    if (chars_per_token <= 0.0)
        chars_per_token = kEstimatedCharsPerToken;
    return static_cast<int>(static_cast<double>(chars) / chars_per_token);
}

inline constexpr int estimate_tokens_from_chars(std::size_t chars) {
    return estimate_tokens_from_chars(chars, kEstimatedCharsPerToken);
}
