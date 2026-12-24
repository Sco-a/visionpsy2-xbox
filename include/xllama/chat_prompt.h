// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Chat prompt / output helpers shared by UWP UI and unit tests.
#pragma once

#include "xllama/thinking_split.h"

#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Default system prompt for chat models that do not carry a required format.
inline constexpr const char kDefaultSystemPrompt[] =
    "Você é a Sarah, uma assistente de IA criada pelo Alison. Responda em português brasileiro.";

// Ministral 3 Reasoning default system: asks the model for the angle think
// block. The splitter recognises both the angle and the square family
// (thinking_split.h), so a reply tagged either way still splits correctly. The
// Instruct model does not get it.
inline constexpr const char kMistralReasoningSystem[] =
    "Você é a Sarah, uma assistente de IA especializada em português brasileiro. Sempre antes de "
    "responder ao usuário construa seu processo de pensamento (monólogo interno) até que chege na "
    "resposta. Seu processo de pensamento deve seguir o seguinte formato: <think>Seus "
    "pensamentos/rascunhos. Seja casual e de tamanho o suficiente para estar confiante de gerar a "
    "resposta final ao usuário.</think>Aqui, dê a resposta final ao usuário.";

// True for catalogue ids or filenames that refer to a Qwen GGUF chat model.
bool model_is_qwen(const std::string& model_id);

// True for Qwen3.x (thinking-capable) ids — not Qwen2.5 / Qwen2.5-Coder.
// Substring "qwen3" / "qwen-3" on the basename (catalogue id qwen35-0.8b matches).
// Also true for VisionPsy2-490M, the Qwen3.5-pruned VLM product model.
bool model_is_qwen3(const std::string& model_id);

// True for Qwen3.5 ids or filenames ("qwen35", "qwen3.5", "qwen3_5" or
// "qwen-3.5" in the basename; catalogue id qwen35-0.8b matches). Its template
// opens <think> in the generation prompt when thinking is on; Qwen3 leaves it
// to the model. VisionPsy2-490M uses the same hybrid template.
bool model_is_qwen35(const std::string& model_id);

// True for VisionPsy2-490M ids and filenames ("visionpsy2" in the basename),
// the Qwen3.5-pruned VLM that is this repository's product model. It shares the
// Qwen3.5 hybrid chat template: reasoning is off by default and a request can
// switch it on or off.
bool model_is_visionpsy2(const std::string& model_id);

// True for catalogue ids or filenames that refer to a Gemma chat model
// (substring "gemma", case-insensitive).
bool model_is_gemma(const std::string& model_id);

// True for Gemma 4 ids or filenames ("gemma4", "gemma-4" or "gemma_4" in the
// basename; catalogue id gemma4-e2b matches). Gemma 4 replaced Gemma 3's
// <start_of_turn> / <end_of_turn> with <|turn> / <turn|> and has a system turn.
bool model_is_gemma4(const std::string& model_id);

// True for Llama / Llama-3.x catalogue ids or filenames (substring "llama",
// case-insensitive). Used to select the Llama-3 instruct header template.
bool model_is_llama(const std::string& model_id);

// True for Phi / Phi-3.x catalogue ids or filenames (substring "phi",
// case-insensitive). Selects the Phi-3 instruct template (<|user|>…<|end|>).
bool model_is_phi(const std::string& model_id);

// True for Granite 4.x (and 3.x instruct) catalogue ids or filenames
// (substring "granite", case-insensitive). Selects
// <|start_of_role|>…<|end_of_role|>…<|end_of_text|>. Shared by #525
// (Granite-4.0-H-Tiny) and #521 (Granite 4.2-3B). Basename only — a cache
// dir named "granite" must not select this template.
bool model_is_granite(const std::string& model_id);

// True for OLMoE ids or filenames containing "olmoe", "olmo-e", or
// "olmo_e", case-insensitive and basename only.
bool model_is_olmoe(const std::string& model_id);

// True for SmolLM3 ids or filenames ("smollm3", "smol-lm3" or "smol_lm3",
// case-insensitive, basename only).
bool model_is_smollm3(const std::string& model_id);

// True for SmolVLM ids or filenames ("smolvlm", case-insensitive, basename
// only). SmolVLM shares SmolLM2's vocabulary but not the ChatML template: its
// turns are "User: …<end_of_utterance>" and a bare "Assistant:" header.
bool model_is_smolvlm(const std::string& model_id);

// True for Mistral / Ministral GGUF ids and filenames (basename contains
// "mistral" or "ministral", case-insensitive). Selects the Mistral-3 template
// ([INST]/[SYSTEM_PROMPT] turns, square THINK reasoning, EOS closer).
bool model_is_mistral(const std::string& model_id);

// The one system text a request with no system message gets, for every model
// and route. |model_id|, |coding| and |reasoning| stay in the signature for
// the existing callers but no longer select a different prompt.
std::string default_system_for(const std::string& model_id, bool coding, bool reasoning = true);

// True for models that emit chain-of-thought inside <think>…</think> before the
// user-visible answer (basename contains "thinking", e.g. lfm25-1.2b-thinking).
// These keep plain ChatML with no Qwen3 no-think prefill; postprocess strips
// think blocks for display/persist.
//
// The one answer to "does this model reason on a request" (#655). Plain chat
// (chat_format_for: no-think prefill off, think stripping on), a tool proposal
// (tool_template.cpp: the Jinja `enable_thinking`) and /v1/models
// `capabilities.reasoning` all read it. A model that is not thinking gets its
// template's no-think path (Qwen3, MiniCPM5, SmolLM3); a template without a
// thinking switch ignores it. It is the default a request overrides where the
// template can switch (decide_reasoning in reasoning_control.h, #648).
bool model_is_thinking(const std::string& model_id);

// Qwen3.x no-think generation prefill (matches Qwen3.5 Jinja with enable_thinking=false).
// Empty when the model is not Qwen3 (Qwen2.5-Coder must not receive <think> markers).
std::string qwen_no_think_gen_suffix(const std::string& model_id);

// MiniCPM5 (Phase 16 H16.1d). Plain ChatML plus TWO things nothing else needs:
// its template emits a literal <s> while the GGUF sets add_bos_token=false, and
// it reasons per turn unless given the same empty-think prefill Qwen3 uses.
// Measured, not assumed: without <s> the model closes the turn immediately; with
// <s> alone it opens <think>; with both it answers cleanly (0/3 leaks).
bool model_is_minicpm5(const std::string& model_id);

// Remove leading empty </think> blocks (whitespace-only inside tags).
std::string strip_empty_thinking_tags(std::string text);

// split_thinking(text).content (thinking_split.h). Removes complete
// <think>…</think> blocks (any content). If an unclosed
// <think> remains (n_predict cut mid-thought), drop from that open to EOF so
// the UI does not keep raw reasoning — which can leave an EMPTY string, and
// callers must handle that (see the empty-after-postprocess path in
// MainPage.cpp). A </think> with no opener before it (the model's template
// opened the reasoning) drops everything up to and including that closer.
// Leading/trailing whitespace cleaned.
std::string strip_thinking_blocks(std::string text);

// Stop-sequence check for streamed generation. Call after each token is appended
// to `output`: if `output` now ENDS WITH any (non-empty) stop sequence, trim that
// trailing match off `output` and return true. Suffix-match (not substring) is
// the correct streaming semantics and handles multi-piece stop tokens (e.g.
// Gemma's <end_of_turn>, split across llama_token_to_piece calls). Shared by the
// llama and ORT decode loops so their stop behaviour can't diverge.
bool apply_stop_sequences(std::string& output, const std::vector<std::string>& stops);

// ---------------------------------------------------------------------------
// Per-architecture chat template
//
// Data-driven, backend-agnostic. Supported formats differ in delimiters, the
// assistant role label, how the system prompt is placed, the stop sequence and
// a per-model generation suffix. Built via chat_format_for().
// ---------------------------------------------------------------------------

enum class ChatFormatKind {
    ChatML,
    Gemma,
    Llama3,
    Phi3,
    Granite,
    Olmoe,
    SmolLM3,
    SmolVLM,
    Mistral
};

// How the system prompt is emitted.
// - DedicatedTurn: its own turn (ChatML / Llama-3 / Gemma 4 system role).
// - MergeIntoFirstUser: prepended to the first user turn (Gemma 3 has no system role).
enum class SystemStyle { DedicatedTurn, MergeIntoFirstUser };

// One completed exchange used when rendering a full multi-turn prompt.
struct ChatTurn {
    std::string user;
    std::string assistant;
};

struct ChatFormat {
    ChatFormatKind kind = ChatFormatKind::ChatML;

    // Delimiters / role labels.
    // Layout: turn_open + role_tag + role_sep + content + turn_close
    // Gemma 4 uses "<|turn>" and "<turn|>\n" with the Gemma 3 role layout.
    std::string turn_open;  // "<|im_start|>" | "<start_of_turn>" | "<|start_header_id|>"
    std::string turn_close; // "<|im_end|>\n" | "<end_of_turn>\n" | "<|eot_id|>"
    // Empty means assistant turns use turn_close.
    std::string assistant_turn_close;
    const std::string& assistant_close() const {
        return assistant_turn_close.empty() ? turn_close : assistant_turn_close;
    }
    std::string role_sep;      // "\n" | "\n" | "<|end_header_id|>\n\n"
    std::string user_tag;      // "user"
    std::string assistant_tag; // "assistant" | "model"
    std::string system_tag;    // "system"    | "" (Gemma 3: unused)
    std::string system_sep;    // ""          | "\n\n" (merge separator)
    SystemStyle system_style = SystemStyle::DedicatedTurn;

    std::vector<std::string> stop_sequences; // stop token(s); may be a prefix of assistant_close()
    std::string gen_suffix;                  // Qwen/MiniCPM5 no-think prefill; else ""

    // Include the generation prefill in completed assistant turns when required.
    bool gen_suffix_in_history = false;

    // Literal BOS the TEMPLATE must emit, for models whose GGUF declines to add
    // one (add_bos_token=false). Empty everywhere else — Gemma and Llama-3 GGUF
    // add BOS in the tokenizer, so emitting it here would double it. It lives
    // inside render_system_prefix so #169's pinned head counts it automatically
    // and cannot drift from render_prompt.
    std::string bos;

    // When true, postprocess_output strips full <think>…</think> reasoning
    // (the format renders the thinking path). Empty-think stripping for a
    // no-think prefill always runs.
    bool strip_thinking_content = false;

    // The generation prefill opens the reasoning block (gen_suffix ends with
    // "<think>\n": the Qwen3.5 and MiniCPM5 templates with thinking on), so
    // the reply starts inside it. split_output, ThinkingStreamSplitter and
    // ReasoningTokenCounter read the reply after reasoning_prefill().
    bool reasoning_opened = false;
    // The reasoning delimiters this template uses. Empty = the angle family
    // (kThinkOpenTag / kThinkCloseTag); Mistral / Ministral set the square
    // [THINK] / [/THINK] pair, which is also what it must preserve so the
    // tokens reach the output text instead of being dropped as special.
    std::string reasoning_open_tag;
    std::string reasoning_close_tag;
    std::string_view reasoning_prefill() const {
        if (!reasoning_opened)
            return {};
        return reasoning_open_tag.empty() ? std::string_view{kThinkOpenTag}
                                          : std::string_view{reasoning_open_tag};
    }
    std::string_view reasoning_close() const {
        return reasoning_close_tag.empty() ? std::string_view{kThinkCloseTag}
                                           : std::string_view{reasoning_close_tag};
    }

    // Special tokens the template emits as text (GenerateParams::
    // preserved_tokens). Mistral / Ministral mark reasoning with [THINK] and
    // [/THINK], which the tokenizer treats as special: without preserving
    // them the decode loop drops them and the reply arrives as one undivided
    // block. Empty = the model's specials stay dropped.
    std::vector<std::string> preserved_tokens;

    // Full multi-turn prompt ending with the assistant generation header +
    // gen_suffix. History assistant headers also carry it when
    // gen_suffix_in_history is true. History turns are complete
    // (user + assistant) exchanges.
    std::string render_prompt(const std::string& system, const std::vector<ChatTurn>& history,
                              const std::string& final_user) const;

    // Delta appended onto a reused KV cache. prev_ended_with_stop == the previous
    // generation stopped on the stop token (turn already closed) vs cut short by
    // the n_predict cap.
    std::string render_delta(const std::string& user, bool prev_ended_with_stop) const;

    // #169: the exact prefix render_prompt emits before the first user turn —
    // what a context shift must pin (GenerateParams::n_keep is its token
    // count). Empty for MergeIntoFirstUser formats (Gemma 3), whose system text
    // lives inside the first user turn and cannot be pinned separately;
    // count_tokens("") still pins the BOS.
    std::string render_system_prefix(const std::string& system) const;

    // Output post-processing before display/persist: empty Qwen3 no-think tags;
    // full think blocks when strip_thinking_content (thinking catalogue models).
    std::string postprocess_output(std::string text) const;
    // The same, keeping what it removes: reasoning (thinking models only) and
    // the displayed content. postprocess_output(t) == split_output(t).content.
    ThinkingSplit split_output(std::string text) const;
};

// Select the chat format for a catalogue id / filename (as model_is_qwen does
// today). |thinking| picks the template's thinking or no-think path where it
// has both (Qwen3 / Qwen3.5, MiniCPM5, SmolLM3); any other template only
// splits <think> blocks off the reply with it. Callers take it from
// decide_reasoning (reasoning_control.h). The one-argument form is the
// model's own behaviour, model_is_thinking(model_id).
ChatFormat chat_format_for(const std::string& model_id, bool thinking);
ChatFormat chat_format_for(const std::string& model_id);

} // namespace xllama
