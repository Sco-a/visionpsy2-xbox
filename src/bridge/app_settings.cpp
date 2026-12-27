// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/app_settings.h"

#include "xllama/debug_dashboard.h" // kDebugDashboardSettingsKey

#include <nlohmann/json.hpp>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>

namespace xllama {
namespace {

using json = nlohmann::json;

// Retired built-in default: recognised by the FNV-1a 64-bit hash of its UTF-8
// text so the persona text is not kept in the tree. Files that saved it verbatim
// keep no system prompt now that requests without one render no system turn.
constexpr std::uint64_t kRetiredDefaultSystemPromptHash = 0xdb0a5b5dfc69904fULL;

class Reader {
  public:
    Reader(const json& obj, std::string prefix, std::vector<std::string>& rejected)
        : obj_(obj), prefix_(std::move(prefix)), rejected_(rejected) {}

    void text(const char* key, std::string& out) {
        const json* v = find(key);
        if (!v)
            return;
        if (v->is_string())
            out = v->get<std::string>();
        else
            reject(key);
    }

    // true/false, plus the 1/0 an early writer used.
    void flag(const char* key, bool& out) {
        const json* v = find(key);
        if (!v)
            return;
        if (v->is_boolean())
            out = v->get<bool>();
        else if (const std::optional<long long> n = whole(*v); n && (*n == 0 || *n == 1))
            out = *n == 1;
        else
            reject(key);
    }

    template <typename Int> void integer(const char* key, Int& out, long long lo, long long hi) {
        const json* v = find(key);
        if (!v)
            return;
        const std::optional<long long> n = whole(*v);
        if (n && *n >= lo && *n <= hi)
            out = static_cast<Int>(*n);
        else
            reject(key);
    }

    // A stable choice, not a range: only a listed value is accepted. Anything
    // else (including a plausible but unmeasured value) keeps the default and
    // is reported in `rejected`, so it cannot silently widen the memory budget.
    void choice(const char* key, int& out, const int* choices, std::size_t count) {
        const json* v = find(key);
        if (!v)
            return;
        const std::optional<long long> n = whole(*v);
        if (n) {
            for (std::size_t i = 0; i < count; ++i) {
                if (*n == choices[i]) {
                    out = static_cast<int>(*n);
                    return;
                }
            }
        }
        reject(key);
    }

    // 0 is the documented "auto" value for the context/batch knobs: the writer
    // always emits the keys (0 included, keep them stable in the file), so the
    // parser must accept 0 instead of rejecting it as an unlisted choice.
    void choice_auto(const char* key, int& out, const int* choices, std::size_t count) {
        const json* v = find(key);
        if (!v)
            return;
        const std::optional<long long> n = whole(*v);
        if (n && *n == 0) {
            out = 0;
            return;
        }
        choice(key, out, choices, count);
    }

    template <typename T> void maybe(const char* key, std::optional<T>& out, T lo, T hi) {
        T value{};
        const std::size_t before = rejected_.size();
        if constexpr (std::is_integral_v<T>)
            integer(key, value, lo, hi);
        else
            real(key, value, lo, hi);
        if (find(key) && rejected_.size() == before)
            out = value;
    }

    void real(const char* key, float& out, float lo, float hi) {
        const json* v = find(key);
        if (!v)
            return;
        if (v->is_number()) {
            const double d = v->get<double>();
            if (std::isfinite(d) && d >= lo && d <= hi) {
                out = static_cast<float>(d);
                return;
            }
        }
        reject(key);
    }

    const json* object(const char* key) {
        const json* v = find(key);
        if (v && !v->is_object()) {
            reject(key);
            return nullptr;
        }
        return v;
    }

  private:
    const json* find(const char* key) const {
        const auto it = obj_.find(key);
        return it == obj_.end() ? nullptr : &*it;
    }

    // A JSON number with no fractional part (1 and 1.0 both count), in range
    // of long long.
    static std::optional<long long> whole(const json& v) {
        if (v.is_number_integer())
            return v.get<long long>();
        if (v.is_number_float()) {
            const double d = v.get<double>();
            if (std::isfinite(d) && std::trunc(d) == d && std::fabs(d) < 9.0e15)
                return static_cast<long long>(d);
        }
        return std::nullopt;
    }

    void reject(const char* key) {
        rejected_.push_back(prefix_ + key);
    }

    const json& obj_;
    std::string prefix_;
    std::vector<std::string>& rejected_;
};

// The shortest decimal that reads back as |f|, as a double for the writer:
// 0.925f is written as 0.925, not 0.925000011920929.
double shortest(float f) {
    char buf[32];
    const auto res = std::to_chars(buf, std::end(buf), f);
    *res.ptr = '\0';
    return std::strtod(buf, nullptr);
}

} // namespace

bool AppSettings::operator==(const AppSettings& o) const {
    return system_prompt == o.system_prompt && model == o.model && kv_reuse == o.kv_reuse &&
           debug_dashboard == o.debug_dashboard && sampling == o.sampling &&
           n_predict == o.n_predict && n_ctx == o.n_ctx && n_batch == o.n_batch &&
           n_ubatch == o.n_ubatch;
}

std::uint64_t system_prompt_text_hash(std::string_view text) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const unsigned char c : text) {
        h ^= c;
        h *= 0x100000001b3ULL;
    }
    return h;
}

void drop_retired_system_prompt(std::string& prompt, std::uint64_t retired_hash) {
    if (system_prompt_text_hash(prompt) == retired_hash)
        prompt.clear();
}

AppSettingsLoad parse_app_settings(std::string_view text) {
    namespace lim = settings_limits;
    AppSettingsLoad out;
    const json root = json::parse(text.begin(), text.end(), nullptr, /*allow_exceptions=*/false);
    if (root.is_discarded() || !root.is_object()) {
        out.error = root.is_discarded() ? "settings.json is not valid JSON"
                                        : "settings.json is not a JSON object";
        return out;
    }
    AppSettings& s = out.settings;
    Reader top(root, "", out.rejected);
    top.text("system_prompt", s.system_prompt);
    drop_retired_system_prompt(s.system_prompt, kRetiredDefaultSystemPromptHash);
    top.text("model", s.model);
    top.flag("kv_reuse", s.kv_reuse);
    top.flag(kDebugDashboardSettingsKey, s.debug_dashboard);

    // "context" is the stable home. The flat keys were never written by
    // this parser, but operators edited settings.json by hand, so they stay a
    // fallback for files without the object.
    const auto read_context = [&](const json& obj, const char* prefix) {
        Reader r(obj, prefix, out.rejected);
        r.choice_auto("n_ctx", s.n_ctx, lim::kCtxChoices, sizeof(lim::kCtxChoices) / sizeof(int));
        r.choice_auto("n_batch", s.n_batch, lim::kBatchChoices,
                      sizeof(lim::kBatchChoices) / sizeof(int));
        r.choice_auto("n_ubatch", s.n_ubatch, lim::kBatchChoices,
                      sizeof(lim::kBatchChoices) / sizeof(int));
    };
    if (const json* context = top.object("context"))
        read_context(*context, "context.");
    else
        read_context(root, "");
    if (const json* sampling = top.object("sampling")) {
        Reader r(*sampling, "sampling.", out.rejected);
        SamplingOverrides& u = s.sampling;
        r.maybe("temperature", u.temperature, lim::kTemperatureMin, lim::kTemperatureMax);
        r.maybe("top_p", u.top_p, lim::kTopPMin, lim::kTopPMax);
        r.maybe("top_k", u.top_k, lim::kTopKMin, lim::kTopKMax);
        r.maybe("repetition_penalty", u.repetition_penalty, lim::kRepetitionPenaltyMin,
                lim::kRepetitionPenaltyMax);
        r.integer("n_predict", s.n_predict, lim::kNPredictMin, lim::kNPredictMax);
    }
    // Before schema 2 the writer saved every sampling value, chosen or not. A
    // value equal to that writer's default was not a choice: it inherits.
    const auto schema = root.find("schema");
    if (schema == root.end() || !schema->is_number() || schema->get<double>() < 2) {
        SamplingOverrides& u = s.sampling;
        if (u.temperature == sampling_defaults::kTemperature)
            u.temperature.reset();
        if (u.top_p == sampling_defaults::kTopP)
            u.top_p.reset();
        if (u.top_k == sampling_defaults::kTopK)
            u.top_k.reset();
        if (u.repetition_penalty == sampling_defaults::kRepetitionPenalty)
            u.repetition_penalty.reset();
    }
    return out;
}

std::string format_app_settings(const AppSettings& s) {
    nlohmann::ordered_json root;
    root["schema"] = kAppSettingsSchema;
    root["system_prompt"] = s.system_prompt;
    root["model"] = s.model;
    root["kv_reuse"] = s.kv_reuse;
    root[kDebugDashboardSettingsKey] = s.debug_dashboard;

    nlohmann::ordered_json sampling;
    // Only the user's own values: an unset one inherits the model's.
    if (s.sampling.temperature)
        sampling["temperature"] = shortest(*s.sampling.temperature);
    if (s.sampling.top_p)
        sampling["top_p"] = shortest(*s.sampling.top_p);
    if (s.sampling.top_k)
        sampling["top_k"] = *s.sampling.top_k;
    if (s.sampling.repetition_penalty)
        sampling["repetition_penalty"] = shortest(*s.sampling.repetition_penalty);
    sampling["n_predict"] = s.n_predict;
    root["sampling"] = std::move(sampling);
    // 0 = auto: the session resolver chooses from the flash-attention state.
    // Writing the keys explicitly keeps them stable and reviewable in the file.
    nlohmann::ordered_json context;
    context["n_ctx"] = s.n_ctx;
    context["n_batch"] = s.n_batch;
    context["n_ubatch"] = s.n_ubatch;
    root["context"] = std::move(context);
    return root.dump(2) + "\n";
}

} // namespace xllama
