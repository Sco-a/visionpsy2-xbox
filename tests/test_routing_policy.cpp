// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/inference_params.h" // kDefaultNCtx (#171)
#include "xllama/routing_policy.h"

#include <string>

using namespace xllama;

TEST_CASE("resolve_n_ctx clamps and defaults") {
    CHECK(resolve_n_ctx(0) == kDefaultNCtx);
    CHECK(resolve_n_ctx(-1) == kDefaultNCtx);
    CHECK(resolve_n_ctx(4096) == 4096);
    CHECK(resolve_n_ctx(kMinSessionNCtx - 1) == kMinSessionNCtx);
    // No fixed maximum: each backend bounds the context when the session opens.
    CHECK(resolve_n_ctx(32768) == 32768);
}

TEST_CASE("bound_gguf_n_ctx caps at the trained context, not at a constant") {
    CHECK(bound_gguf_n_ctx(0, 32768) == kDefaultNCtx);
    CHECK(bound_gguf_n_ctx(16384, 32768) == 16384); // below n_ctx_train
    CHECK(bound_gguf_n_ctx(32768, 32768) == 32768); // at n_ctx_train
    CHECK(bound_gguf_n_ctx(65536, 32768) == 32768); // above: capped
    CHECK(bound_gguf_n_ctx(131072, 0) == 131072);   // unknown: admission decides
    CHECK(bound_gguf_n_ctx(131072, -1) == 131072);
    CHECK(bound_gguf_n_ctx(2048, 256) == 256); // a tiny trained context still caps
    // A session's own small context stands: the 512 floor is the catalogue's.
    CHECK(bound_gguf_n_ctx(128, 32768) == 128);
    CHECK(bound_gguf_n_ctx(kMinSessionNCtx - 1, 32768) == kMinSessionNCtx - 1);
}

TEST_CASE("bound_unadmitted_n_ctx: the fixed cap where no admission checks the KV") {
    CHECK(bound_unadmitted_n_ctx(0) == kDefaultNCtx);
    CHECK(bound_unadmitted_n_ctx(4096) == 4096);
    CHECK(bound_unadmitted_n_ctx(kMaxUnadmittedNCtx) == kMaxUnadmittedNCtx);
    CHECK(bound_unadmitted_n_ctx(kMaxUnadmittedNCtx + 1) == kMaxUnadmittedNCtx);
    CHECK(bound_unadmitted_n_ctx(256) == 256); // no catalogue floor here either
}

TEST_CASE("catalogue_n_ctx applies the backend's pre-load bound") {
    CHECK(catalogue_n_ctx(0, true) == kDefaultNCtx);
    CHECK(catalogue_n_ctx(32768, true) == 32768); // GGUF: bounded at load
    CHECK(catalogue_n_ctx(32768, false) == kMaxUnadmittedNCtx);
    CHECK(catalogue_n_ctx(4096, false) == 4096);
    // The catalogue keeps its floor on both backends.
    CHECK(catalogue_n_ctx(256, true) == kMinSessionNCtx);
    CHECK(catalogue_n_ctx(256, false) == kMinSessionNCtx);
}

TEST_CASE("max_prompt_tokens_for_n_ctx tracks session size") {
    // Shipping default keeps the historical constant (not n-250 arithmetic).
    CHECK(max_prompt_tokens_for_n_ctx(0) == kMaxPromptTokens);
    CHECK(max_prompt_tokens_for_n_ctx(kDefaultNCtx) == kMaxPromptTokens);
    // Coding catalogue n_ctx=4096 leaves ~250 for generation.
    CHECK(max_prompt_tokens_for_n_ctx(4096) == 4096 - kReservedGenerationTokens);
    CHECK(max_prompt_tokens_for_n_ctx(4096) > kMaxPromptTokens);
    CHECK(max_prompt_tokens_for_n_ctx(4096) < 4096);
}

TEST_CASE("role_is_coding and denser token estimate") {
    CHECK(role_is_coding("coding"));
    CHECK(role_is_coding("Coding"));
    CHECK(role_is_coding("CODING"));
    CHECK_FALSE(role_is_coding(""));
    CHECK_FALSE(role_is_coding("chat"));
    CHECK_FALSE(role_is_coding("code"));

    CHECK(chars_per_token_for_role("coding") == doctest::Approx(kEstimatedCharsPerTokenCoding));
    CHECK(chars_per_token_for_role("") == doctest::Approx(kEstimatedCharsPerToken));

    // Same char count → more estimated tokens for coding (trims earlier).
    CHECK(estimate_tokens_from_chars(3500, kEstimatedCharsPerTokenCoding) == 1000);
    CHECK(estimate_tokens_from_chars(3500) == 700);
    CHECK(estimate_tokens_from_chars(3500, kEstimatedCharsPerTokenCoding) >
          estimate_tokens_from_chars(3500));
}

TEST_CASE("resolve_gguf_gpu_layers: operator knob overrides the catalogue default (D3)") {
    // No knob file: the catalogue entry decides (0 = CPU).
    CHECK(resolve_gguf_gpu_layers(0, kGgufGpuLayersKnobAbsent) == 0);
    CHECK(resolve_gguf_gpu_layers(99, kGgufGpuLayersKnobAbsent) == 99);
    // A knob file always wins, 0 included: the operator can force the CPU.
    CHECK(resolve_gguf_gpu_layers(99, 0) == 0);
    CHECK(resolve_gguf_gpu_layers(0, 99) == 99);
    CHECK(resolve_gguf_gpu_layers(99, 12) == 12);
    // A negative catalogue value is a bad entry, not a request.
    CHECK(resolve_gguf_gpu_layers(-5, kGgufGpuLayersKnobAbsent) == 0);
}
