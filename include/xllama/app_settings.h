// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The app's persisted settings (LocalState\settings.json): one model, one
// parser and one writer, WinRT-free and host-tested. MainPage only binds it to
// the UI.
//
// The previous hand-written reader skipped unknown keys up to the next
// whitespace (an unknown string value with spaces, or a nested object,
// desynchronised it), parsed numbers with stoi/stof unguarded (a corrupt file
// threw out of page init) and applied no range; the writer rounded floats to
// two decimals. Here every field is validated on its own: a missing, mistyped
// or out-of-range value takes that field's default, unknown keys are ignored
// at any depth, and malformed JSON yields the defaults plus an error to log.
//
// Sampling holds only the values the user chose: an unset field inherits the
// model's value, then the global default (model_sampling.h, the "user" layer).
// Files before schema 2 wrote all four values whether chosen or not; a value
// equal to the old global default reads back unset, so it inherits.
// Schema 3 adds the "context" object: n_ctx / n_batch / n_ubatch. 0 =
// auto; the old flat keys are still read as a fallback.
#pragma once

#include "xllama/chat_prompt.h" // kDefaultSystemPrompt
#include "xllama/model_sampling.h"
#include "xllama/sampling.h" // sampling_defaults

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Ranges the Settings dialog offers and settings.json must respect. The
// dialog builds its sliders from these, so the two cannot drift.
namespace settings_limits {
inline constexpr float kTemperatureMin = 0.0f;
inline constexpr float kTemperatureMax = 2.0f;
inline constexpr float kTopPMin = 0.0f;
inline constexpr float kTopPMax = 1.0f;
inline constexpr float kRepetitionPenaltyMin = 1.0f;
inline constexpr float kRepetitionPenaltyMax = 2.0f;
inline constexpr int kTopKMin = 1;
inline constexpr int kTopKMax = 200;
inline constexpr int kNPredictMin = 16;
inline constexpr int kNPredictMax = 2048;
// Context/batch are choices, not ranges. 0 means "auto" (the backend picks
// from the flash-attention state); anything else must be one of these values.
inline constexpr int kNCtxMin = 2048;
inline constexpr int kNCtxMax = 16384;
inline constexpr int kNBatchMin = 64;
inline constexpr int kNBatchMax = 512;
inline constexpr int kNUbatchMin = 64;
inline constexpr int kNUbatchMax = 512;
// The exact allowlists (session_spec.h resolves against these, the parser
// rejects anything else). Kept here so the dialog, the parser and the session
// cannot drift apart.
inline constexpr int kCtxChoices[] = {2048, 4096, 8192, 16384};
inline constexpr int kBatchChoices[] = {64, 128, 256, 512};
} // namespace settings_limits

inline constexpr int kDefaultNPredict = 512;
inline constexpr const char kSettingsFileName[] = "settings.json";
// Written as "schema"; 2 = sampling holds only the user's own values,
// 3 = adds the context (n_ctx/n_batch/n_ubatch) object.
inline constexpr int kAppSettingsSchema = 3;

struct AppSettings {
    std::string system_prompt = kDefaultSystemPrompt;
    std::string model; // UTF-8 catalogue id; empty = not chosen (caller falls back)
    bool kv_reuse = true;
    bool debug_dashboard = false;
    SamplingOverrides sampling; // the user's own values; unset = the model's
    int n_predict = kDefaultNPredict;
    // Stored under settings.json "context"; 0 = auto (backend decides from
    // the flash-attention state). Non-zero values are validated against the
    // catalogues in session_spec.h before a session is opened.
    int n_ctx = 0;
    int n_batch = 0;
    int n_ubatch = 0;

    bool operator==(const AppSettings& o) const;
};

struct AppSettingsLoad {
    AppSettings settings;
    // Non-empty when the text is not a JSON object: every field is default.
    std::string error;
    // Keys present but rejected (wrong type or out of range), so they took the
    // default, e.g. "sampling.top_k". For the log, not for the user.
    std::vector<std::string> rejected;
};

AppSettingsLoad parse_app_settings(std::string_view json);

// FNV-1a 64-bit hash of a system prompt. The settings parser compares it
// with the retired built-in default hash so the retired text is not kept in
// the tree.
std::uint64_t system_prompt_text_hash(std::string_view text);

// Clear |prompt| when its hash equals |retired_hash|. Exposed so the
// retirement rule is host-testable with a synthetic prompt.
void drop_retired_system_prompt(std::string& prompt, std::uint64_t retired_hash);

// Pretty-printed JSON object with a trailing newline. Floats are written with
// the shortest text that reads back as the same float.
std::string format_app_settings(const AppSettings& s);

} // namespace xllama
