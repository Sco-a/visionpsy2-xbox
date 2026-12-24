// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Vision bridge: the API layer calls this interface when a chat request
// contains image content. The implementation lives in src/bridge/vision_session.cpp
// and uses llama.cpp's libmtmd (tools/mtmd) plus the GGUF multimodal projector.
#pragma once

#include "xllama/grammar_spec.h"
#include "xllama/inference_params.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

struct VisionRequest {
    // Prompt already rendered with the model's chat template. The media marker
    // must be present where the image belongs (mtmd_default_marker()).
    std::string prompt;
    // Encoded image bytes (PNG/JPEG). The implementation decodes them to RGB.
    std::vector<std::uint8_t> image;
    int max_tokens = 256;
    // reasoning_effort cap, the same fields DecodeLoopParams uses: the model's
    // square/angle block delimiters and the maximum reasoning tokens. A tag
    // that is not one token disables the cap (the reply still splits on text).
    int reasoning_budget = -2;
    std::string reasoning_open_tag;
    std::string reasoning_close_tag;
    // Special tokens emitted as text (GenerateParams::preserved_tokens), so
    // the tool markers and reasoning delimiters reach the parser/splitter.
    std::vector<std::string> preserved_tokens;
    // The template's tool grammar (ADR 0005). Empty for plain vision.
    GrammarSpec grammar;
    // Set by a streaming caller whose client left; the loop stops early.
    const std::atomic<bool>* abort_flag = nullptr;
    // Every generated piece, in order, before generation returns.
    std::function<void(std::string_view)> on_token;
    // Prefill progress for streaming clients (cache is always 0: vision uses
    // a fresh KV per turn).
    std::function<void(int total, int cache, int processed, double time_ms)> on_prompt_progress;
    // Per-token timing snapshot for streaming clients that ask
    // timings_per_token.
    std::function<void(const GenerationTimings&)> on_generation_timings;
};

struct VisionResult {
    bool ok = false;
    std::string text;
    std::string error;
    int n_prompt = 0;
    int n_generated = 0;
    bool hit_limit = false;
    // The image turn starts from a fresh KV, so every prompt token is prefilled:
    // n_p_eval equals n_prompt. Times are milliseconds; t_first_token_ms is
    // TTFT from the start of the turn (image decode included).
    int n_p_eval = 0;
    double t_p_eval_ms = 0.0;
    double t_eval_ms = 0.0;
    double t_first_token_ms = 0.0;
};

// True when a multimodal model + mmproj is configured and loaded.
bool vision_available();

// Load the model + mmproj on first use. Returns false and fills |error| on failure.
bool vision_load(const std::string& gguf_path, const std::string& mmproj_path, std::string* error);

// Run one image+text turn. Thread-safe only if the caller serialises calls.
bool vision_generate(const VisionRequest& request, VisionResult* result);

// The loaded llama_model, for the tool template renderer/parser. nullptr when
// no vision model is resident.
const void* vision_llama_model();

// The loaded vision context size, or 0 when no vision model is resident.
int vision_context_size();

// Token count with the loaded vision model's vocabulary (template special
// tokens parsed, as Session::count_tokens). 0 when no model is resident.
int vision_count_tokens(const std::string& text);

void vision_unload();

} // namespace xllama
