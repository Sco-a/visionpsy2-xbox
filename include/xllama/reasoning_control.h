// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Per-request reasoning control (#648, extended by C5): whether a request may
// turn a model's reasoning on or off, how many thinking tokens it may spend,
// and the one effective decision that plain chat (chat_format_for_decision)
// and a tool proposal (the template's enable_thinking) both render. The
// model's own behaviour stays model_is_thinking (chat_prompt.h); a request
// overrides it only where the template has both paths, or — for the LFM2.5
// no-switch family — where the prompt's thinking marker can steer it.
// The LAN API reads OpenAI `reasoning_effort` and
// `chat_template_kwargs.enable_thinking`, and Ollama `think` maps onto them
// (api_ollama.h). WinRT-free: the GUI can call the same decision.
#pragma once

#include "xllama/chat_prompt.h"

#include <charconv>
#include <string>
#include <string_view>
#include <utility>

namespace xllama {

// True when a request can switch this model's reasoning both ways via the
// template: a model that does not reason by default (model_is_thinking false)
// whose template has a thinking path and a no-think path that chat_format_for
// renders — Qwen3 and Qwen3.5 hybrids (not Qwen3 Coder or Instruct ids, which
// have no thinking path), MiniCPM5 and SmolLM3. False for a thinking-only model
// (LFM2.5 Thinking, lfm25-8b-a1b, Ministral 3 Reasoning: no off switch), for a
// model without reasoning, and for Gemma 4 (plain chat does not split its
// thought channel).
// /v1/models reports it as capabilities.reasoning_control.
bool model_supports_reasoning_control(const std::string& model_id);

// True for the LFM2.5 1.2B Instruct ids: they reason but their template has no
// on/off switch, so C5 steers them through the prompt's thinking marker rather
// than a template switch. False for the thinking-only ids ("-thinking", "a1b")
// and for models without reasoning; those keep the legacy 400 on a request
// that changes their behaviour. Declared here, defined in chat_prompt.cpp next
// to the templates it drives.
bool model_supports_additive_reasoning(const std::string& model_id);

// One requested switch, as the JSON parser saw it.
enum class ReasoningSwitch {
    Absent,  // not given, or null
    Off,     // reasoning_effort "none", enable_thinking false
    On,      // reasoning_effort "low" / "medium" / "high", enable_thinking true
    Invalid, // wrong type or unknown value
};

// reasoning_effort: "none" is Off; "low", "medium" and "high" are On (the
// level itself is not modelled by this legacy parser: an On model reasons as
// its template does). Anything else is Invalid. C5 callers should use
// reasoning_budget_from_effort to keep the level as a token budget.
ReasoningSwitch reasoning_effort_switch(std::string_view value);

// C5 token budgets for the thinking phase. The count is reasoning tokens: 0
// means off, 512 is "low", 2048 is "medium", -1 is "high" (unlimited).
// kReasoningBudgetUnset means no level was requested and the model has no
// catalogue default, so the historical template and model_is_thinking decide.
// thinking_budget may carry any other non-negative count.
inline constexpr int kReasoningBudgetOff = 0;
inline constexpr int kReasoningBudgetLow = 512;
inline constexpr int kReasoningBudgetMedium = 2048;
inline constexpr int kReasoningBudgetUnlimited = -1;
inline constexpr int kReasoningBudgetUnset = -2;

// Extended, header-only effort table: "off"/"none" -> 0, "minimal"/"low" ->
// 512, "medium" -> 2048, "high" -> unlimited, a decimal count -> itself.
// Returns false for anything else. Both front ends use this one table; it does
// not change reasoning_effort_switch (legacy callers keep their behaviour).
inline bool reasoning_budget_from_effort(std::string_view value, int& budget) {
    if (value == "off" || value == "none") {
        budget = kReasoningBudgetOff;
        return true;
    }
    if (value == "minimal" || value == "low") {
        budget = kReasoningBudgetLow;
        return true;
    }
    if (value == "medium") {
        budget = kReasoningBudgetMedium;
        return true;
    }
    if (value == "high") {
        budget = kReasoningBudgetUnlimited;
        return true;
    }
    if (!value.empty()) {
        int count = 0;
        const char* first = value.data();
        const char* last = first + value.size();
        const auto parsed = std::from_chars(first, last, count);
        if (parsed.ec == std::errc() && parsed.ptr == last && count >= 0) {
            budget = count;
            return true;
        }
    }
    return false;
}

// The reasoning fields of a chat request body.
struct ReasoningFields {
    ReasoningSwitch effort = ReasoningSwitch::Absent;          // reasoning_effort
    ReasoningSwitch enable_thinking = ReasoningSwitch::Absent; // chat_template_kwargs.…
    bool kwargs_not_object = false; // chat_template_kwargs present, not null, not an object
    std::string kwargs_unknown_key; // first chat_template_kwargs key other than enable_thinking

    // C5 additive fields. Legacy read_reasoning_fields leaves them at their
    // defaults: existing callers see no change. The API layer fills them from
    // the request body before calling decide_reasoning_with_budget.
    std::string effort_value;             // raw reasoning_effort, including new aliases
    bool thinking_budget_present = false; // thinking_budget was a JSON number
    int thinking_budget = 0;              // 0 off, >0 token cap
};

// Reads the fields from an OpenAI-shaped chat body (the canonical body for
// the Ollama routes too). A body that is not a JSON object yields no fields:
// the chat handler reports it. C5 additive fields are filled by the API layer,
// not here, so this parser and every existing decision stay unchanged.
ReasoningFields read_reasoning_fields(std::string_view body);

inline constexpr const char* kReasoningUnsupportedCode = "reasoning_control_unsupported";

struct ReasoningDecision {
    bool thinking = false; // render the thinking path (valid when error is empty)
    std::string error;     // non-empty: 400 with this message
    const char* code = ""; // OpenAI error code
    const char* param = "";

    // C5 additive: effective thinking-token budget, appended last so existing
    // readers of thinking/error/code/param keep their source and behaviour.
    // Unlimited matches today's uncapped replies; unset means "keep the
    // model's own template" (see chat_format_for_decision).
    int budget = kReasoningBudgetUnlimited;
};

// Effective thinking for |model_id|: the request's switch when it is
// honoured, else model_is_thinking(model_id). A switch that restates the
// model's own behaviour is always honoured; one that changes it needs
// model_supports_reasoning_control, otherwise 400 with
// kReasoningUnsupportedCode. reasoning_effort and enable_thinking given
// together must agree. Checked before compute admission.
ReasoningDecision decide_reasoning(const std::string& model_id, const ReasoningFields& fields);

// C5 additive decision for the API layer (header-only, WinRT-free). Mirrors
// decide_reasoning's validation so existing 400s keep their code, param and
// message, and adds the budget with priority:
//   thinking_budget > enable_thinking:false > reasoning_effort > model_default
// |model_default| is reasoning.default from the catalogue (kReasoningBudgetUnset
// when the model has no declaration). A no-switch LFM2.5 Instruct model honours
// every level through the prompt's thinking marker; every other model keeps the
// legacy capability refusal. Call before compute admission.
inline ReasoningDecision decide_reasoning_with_budget(const std::string& model_id,
                                                      const ReasoningFields& fields,
                                                      int model_default) {
    using Switch = ReasoningSwitch;
    const auto refuse = [](std::string message, const char* param) {
        ReasoningDecision d;
        d.error = std::move(message);
        d.code = "invalid_value";
        d.param = param;
        return d;
    };

    if (fields.thinking_budget_present && fields.thinking_budget < 0)
        return refuse("thinking_budget must be a non-negative integer", "thinking_budget");

    int effort_budget = kReasoningBudgetUnset;
    if (!fields.effort_value.empty() &&
        !reasoning_budget_from_effort(fields.effort_value, effort_budget))
        return refuse("reasoning_effort must be \"off\", \"none\", \"minimal\", \"low\", "
                      "\"medium\", \"high\" or a token count",
                      "reasoning_effort");

    if (fields.effort == Switch::Invalid && fields.effort_value.empty())
        return refuse("reasoning_effort must be \"none\", \"low\", \"medium\" or \"high\"",
                      "reasoning_effort");
    if (fields.kwargs_not_object)
        return refuse("chat_template_kwargs must be an object", "chat_template_kwargs");
    if (!fields.kwargs_unknown_key.empty())
        return refuse("chat_template_kwargs supports only enable_thinking (got '" +
                          fields.kwargs_unknown_key + "')",
                      "chat_template_kwargs");
    if (fields.enable_thinking == Switch::Invalid)
        return refuse("chat_template_kwargs.enable_thinking must be a boolean",
                      "chat_template_kwargs.enable_thinking");

    const Switch effort_switch =
        fields.effort_value.empty()
            ? fields.effort
            : (effort_budget == kReasoningBudgetOff ? Switch::Off : Switch::On);
    if (effort_switch != Switch::Absent && fields.enable_thinking != Switch::Absent &&
        effort_switch != fields.enable_thinking)
        return refuse("reasoning_effort and chat_template_kwargs.enable_thinking disagree",
                      "reasoning_effort");

    int budget = model_default;
    if (fields.thinking_budget_present)
        budget = fields.thinking_budget;
    else if (fields.enable_thinking == Switch::Off)
        budget = kReasoningBudgetOff;
    else if (!fields.effort_value.empty())
        budget = effort_budget;
    else if (fields.effort == Switch::Off)
        budget = kReasoningBudgetOff;
    else if (fields.effort == Switch::On)
        budget = kReasoningBudgetUnlimited; // legacy On does not model the level

    Switch requested = fields.thinking_budget_present
                           ? (budget == kReasoningBudgetOff ? Switch::Off : Switch::On)
                       : fields.enable_thinking != Switch::Absent ? fields.enable_thinking
                                                                  : effort_switch;
    if (requested == Switch::Absent && model_default != kReasoningBudgetUnset)
        requested = (model_default == kReasoningBudgetOff) ? Switch::Off : Switch::On;

    ReasoningDecision d;
    d.budget = budget;
    if (model_supports_additive_reasoning(model_id)) {
        // The prompt's thinking marker is this family's switch: every level is
        // honoured, including off. The decode loop enforces the token cap.
        d.thinking = requested != Switch::Off;
        if (!d.thinking)
            d.budget = kReasoningBudgetOff;
        return d;
    }

    d.thinking = model_is_thinking(model_id);
    if (requested == Switch::Absent || requested == (d.thinking ? Switch::On : Switch::Off)) {
        if (!d.thinking)
            d.budget = kReasoningBudgetOff;
        return d; // restates the model's own behaviour
    }
    if (!model_supports_reasoning_control(model_id)) {
        ReasoningDecision e;
        e.error = d.thinking ? "model '" + model_id +
                                   "' always reasons: its template cannot turn reasoning off "
                                   "(capabilities.reasoning_control in /v1/models)"
                             : "model '" + model_id +
                                   "' does not reason: its template cannot turn reasoning on "
                                   "(capabilities.reasoning_control in /v1/models)";
        e.code = kReasoningUnsupportedCode;
        e.param = fields.thinking_budget_present
                      ? "thinking_budget"
                      : (effort_switch != Switch::Absent ? "reasoning_effort"
                                                         : "chat_template_kwargs.enable_thinking");
        return e;
    }
    d.thinking = requested == Switch::On;
    if (!d.thinking)
        d.budget = kReasoningBudgetOff;
    return d;
}

// True once a thinking cap has been spent: the reply must leave the thinking
// phase. Unlimited (-1) and unset (-2) never force it. Used by the decode loop
// with ReasoningTokenCounter's count; the closer itself is kThinkCloseTag
// (thinking_split.h) — never written to logs, filenames or error messages.
inline bool reasoning_budget_reached(int budget, int reasoning_tokens) {
    return budget > kReasoningBudgetOff && reasoning_tokens >= budget;
}

// Render the template for an effective decision. For models with a template
// switch this is chat_format_for(model_id, decision.thinking). For the
// no-switch LFM2.5 family it prefills the thinking marker: a closed block for
// off, an open one for on. A decision with budget == kReasoningBudgetUnset
// keeps the model's historical template. Defined in chat_prompt.cpp.
ChatFormat chat_format_for_decision(const std::string& model_id, const ReasoningDecision& decision);

} // namespace xllama
