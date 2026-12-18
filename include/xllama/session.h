// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// xllama::Session — persistent model session for multi-turn applications.
// Keeps the model and tokenizer loaded between generate() calls,
// eliminating the ~1-2s per-call reload overhead of run_inference().
#pragma once

#include "xllama/embedding.h"
#include "xllama/grammar_spec.h"
#include "xllama/inference_params.h"
#include "xllama/memory_admission.h"
#include "xllama/speculative.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xllama {

// Which inference backend a session uses. This fork builds llama.cpp only,
// so Auto resolves to LlamaCpp; the explicit value exists for call-site
// clarity (CLI/API params), not for backend selection.
enum class Backend { Auto, LlamaCpp };

struct SessionParams {
    std::string model_path;   // same semantics as InferenceParams::model_path
    int n_ctx = kDefaultNCtx; // one home, inference_params.h (#171)
    int n_threads = 0;        // 0 = auto
    // C4 (session_spec.h): n_batch is the LOGICAL prefill batch (tokens in one
    // llama_decode); n_ubatch is the PHYSICAL chiplet (tokens in one submit).
    // With FA GPU on the safe defaults are 256 / 64 and n_ctx 8192; with FA
    // off, 0 / 0 keep the previous 2048 / 512 behaviour. Non-zero values must
    // be in the C4 catalogues; make_context_params caps the effective chunk at
    // 128 with FA, 64 without, so 512 tokens never enter one submit.
    int n_batch = 0;  // llama.cpp only; 0 = default (2048)
    int n_ubatch = 0; // llama.cpp only; 0 = default (512)
    Backend backend = Backend::Auto;
    int n_gpu_layers = 0; // llama.cpp only; 0 = CPU; > 0 = d3d12 backend (docs/gguf-gpu-decode.md)

    // Optional GGUF LoRA adapter (llama.cpp only). Empty = base model only.
    // Loaded via llama_adapter_lora_init + llama_set_adapters_lora (inference-time;
    // not training). Scale defaults to 1.0. ORT GenAI sessions ignore this field.
    std::string lora_path;
    float lora_scale = 1.0f;

    // #171: quantize the llama.cpp KV cache to q8_0 (halves its footprint) and
    // force flash attention, which quantized V requires — the pin throws at
    // context creation otherwise. On any context-creation failure the session
    // checks the default cache against the current memory budget before
    // retrying, so a supported fallback can fit differing KV requirements.
    // Default off until the on-console measurement decides (#171).
    bool kv_q8 = false;

    // #130: run a throwaway generate at load for DirectML models, paying the
    // one-time per-process cost (§5e: cold→warm prefill 1.64-1.72×) inside the
    // "loading model" phase instead of on the user's first turn. Ignored for
    // CPU models (§5e control: 1.00×) and by the llama.cpp backend.
    bool dml_warmup = true;

    // Phase 15 W2 (#210): draft-free prompt-lookup speculative decoding on the
    // GGUF path. Default OFF — product default is decided after console M3.
    // ORT sessions ignore this field. Hybrid caches that refuse tail rewind
    // disable speculation at runtime for that generation (no KV corruption).
    bool prompt_lookup = false;

    // Draft-model speculative decoding (opt-in, GGUF path, greedy only). A
    // second, smaller model drafts up to draft_max tokens; the main model
    // verifies them in one batched forward and the matching prefix is
    // accepted. draft_model_path is a catalogue model id or a .gguf path,
    // resolved exactly like model_path; empty = off (current behaviour). The
    // draft context is admitted against the same memory budget as the main
    // model and fails closed when the pair does not fit.
    std::string draft_model_path;
    int draft_max = kDraftSpecKDefault;

    // Hybrid/recurrent GGUF sessions keep an in-memory post-prefill prefix
    // snapshot (prefix_snapshot.h) so a later full prompt can restore that
    // prefix instead of prefilling from scratch. On a long prompt the snapshot
    // starts a few tokens before the end, so a later turn that diverges only
    // in that tail can still restore. Default on; set false (or
    // LocalState\hybrid-prefix-snapshots.txt = 0) to opt out.
    bool prefix_snapshots = true;

    // P4: ask for the opt-in Pithos forward path. Session::create ORs this with
    // LocalState\pithos-backend.flag, then gates on an LFM2.5 Q4_K_M GGUF with
    // no projector and on a build that actually linked P3. Anything else keeps
    // the ggml graph. Query pithos_backend()/pithos_backend_reason() on the
    // result to know which path was chosen.
    bool pithos_backend = false;
};

struct GenerateParams {
    std::string prompt;
    int n_predict = 96;
    // Shared with InferenceParams via xllama/sampling.h — see #125. The two
    // surfaces ran different samplers until these were made one source.
    float temperature = sampling_defaults::kTemperature;
    float top_p = sampling_defaults::kTopP;
    int top_k = sampling_defaults::kTopK;
    float repetition_penalty = sampling_defaults::kRepetitionPenalty;
    uint32_t seed = sampling_defaults::kSeed;

    SamplingConfig sampling() const {
        return SamplingConfig{temperature, top_p, top_k, repetition_penalty, seed, false};
    }

    // Stop sequences: checked as substrings of accumulated output.
    // Generation stops and the matching sequence is stripped.
    std::vector<std::string> stop_sequences;

    // Special tokens rendered as text instead of dropped (ADR 0004: a tool
    // template's call markers). Each must tokenize to one token; others are
    // ignored, as llama-server does. Empty = no special token reaches the text.
    std::vector<std::string> preserved_tokens;

    // Finite reasoning cap for this turn (reasoning_effort / thinking_budget).
    // kReasoningBudgetUnset (-2, the default) leaves the model's own template
    // in charge; 0 means the prompt already carries a closed thinking block;
    // >0 arms the reasoning-budget sampler, which forces |reasoning_close_tag|
    // once that many reasoning tokens have been produced. The tags are the
    // template's own delimiters (ChatFormat::reasoning_open_tag / close).
    int reasoning_budget = -2;
    std::string reasoning_open_tag;
    std::string reasoning_close_tag;
    // True when the prompt already ends inside the reasoning block (the
    // generation prefill opened it), so the budget sampler starts counting.
    bool reasoning_open_prefilled = false;

    // A tool template's own grammar (ADR 0005). Empty `gbnf` = unconstrained.
    GrammarSpec grammar;

    // Continuous decoding / KV-cache reuse. Honored by BOTH backends now: the
    // ORT path (persistent generator) and the llama.cpp path (persistent
    // llama_context, KV cache retained across turns — turn-2 prefill 4.07×).
    //   reuse_kv = false           → legacy stateless turn: a fresh generator is
    //                                created and destroyed; `prompt` is the full
    //                                context. Proven default.
    //   reuse_kv = true,  reset_kv = false → continuation turn: `prompt` is only
    //                                the NEW turn's tokens; they are appended to
    //                                the generator kept alive from the previous
    //                                turn, so the per-turn prefill covers just the
    //                                delta (the multi-turn TTFT win).
    //   reuse_kv = true,  reset_kv = true  → start/refresh the persistent
    //                                generator (new conversation, context
    //                                eviction, or sampling change); `prompt` is
    //                                the full context. Subsequent turns pass
    //                                reset_kv = false to reuse it.
    // A refused continuation can set InferenceResult::retry_full_prompt before
    // generation, allowing a retry with reset_kv and the complete conversation.
    // Exception (#169): when the session supports context shift
    // (can_context_shift()), a continuation turn that would overflow n_ctx
    // evicts the oldest tokens past n_keep from the resident KV instead of
    // failing, so long chats stay in the reuse regime past the token budget.
    // Hybrid caches (LFM2) cannot always rewind a divergent tail; LlamaSession
    // then restores an in-memory post-prefill prefix snapshot when the new
    // prompt is a strict extension of that saved prefix, so API/multi-turn
    // turns re-prefill only the suffix (prefix_snapshot.h). The snapshot may
    // start a few tokens before the previous prompt end (a partial-state
    // checkpoint: the recurrent cells only; the attention prefix stays
    // resident), so an exact regenerate also re-prefills just that tail. Set
    // SessionParams::prefix_snapshots false to opt out. Non-hybrid #170a
    // rewind is unchanged.
    bool reuse_kv = false;
    bool reset_kv = false;

    // Continuation guard: the Session::kv_epoch() the caller saw when it last
    // left the KV. A continuation turn whose session reports another epoch
    // fails before touching the KV (success=false, n_eval=0, the caller's
    // usual full-prompt retry), because another caller — the LAN API, a
    // reload, an embedding or a disk-snapshot load — rewrote the resident
    // context in between, and appending this delta would continue THEIR
    // conversation. 0 = no guard (callers that do not continue).
    uint64_t expected_kv_epoch = 0;

    // #169: number of leading prompt tokens pinned across context shifts —
    // the system prompt (plus BOS), which must survive any eviction. 0 = no
    // pinned head. Callers compute it once per conversation via
    // count_tokens() on the system-only render. Ignored by sessions that
    // cannot shift (ORT, and any arch where llama_memory_can_shift is
    // false — those keep the fail-fast path). Attention-only caches shift
    // in-place; hybrid/recurrent caches rebuild from a checkpoint <= n_keep
    // (or clear) and re-prefill the surviving window so evicted history does
    // not remain in the recurrent state (#723).
    int n_keep = 0;

    // #169: the chat format's turn terminator (ChatFormat::turn_close, e.g.
    // "<|im_end|>\n"). A context shift evicts whole turns, ending right after
    // one of these, so it never cuts a message or a template marker in half.
    // Empty = the caller has no turn structure: the continuation fails fast on
    // overflow (#173) instead of shifting.
    std::string turn_close;

    // on_token receives a view into a per-iteration buffer: copy it before
    // the callback returns.
    std::function<void(std::string_view)> on_token;
    std::function<void(const std::string&)> on_status;
    std::atomic<bool>* abort_flag = nullptr;

    int decode_log_every_n = kDefaultDecodeLogEveryN;
    int decode_log_every_ms = kDefaultDecodeLogEveryMs;
    int stall_timeout_s = kDefaultInferStallTimeoutS;

    InferenceProgressConfig progress() const {
        InferenceProgressConfig cfg{decode_log_every_n, decode_log_every_ms, stall_timeout_s};
        overlay_progress_env(cfg);
        return cfg;
    }
};

struct Session;

// P4/P3 contract. The forward port (src/bridge/pithos/pithos_forward.*) owns
// the device, kernels, KV and logits; the Session owns admission, the chat
// template, the snapshot format and the API surface. Kept deliberately small
// so P3 can be dropped in without changing any caller. A build without
// XLLAMA_USE_PITHOS gets the stub in session.cpp, which returns nullptr and
// makes Session::create keep the ggml graph.
namespace pithos {

struct Forward {
    virtual ~Forward() = default;
    // Load weights from the resolved GGUF file. n_ctx/n_batch/n_ubatch are the
    // C4-resolved values already used for admission; the forward may chunk
    // prefill at its own physical tile but must honour n_ctx.
    virtual bool load(const std::string& gguf_path, int n_ctx, int n_batch, int n_ubatch,
                      std::string* err) = 0;
    virtual InferenceResult generate(const GenerateParams& params) = 0;
    virtual int count_tokens(const std::string& prompt) = 0;
    // Persistence uses the same v1 blob as the ggml path (C6 sidecars work on
    // both). A P3 implementation that cannot persist reports false and the
    // caller falls back to a plain prefill, never a corrupt restore.
    virtual bool save_state(const std::string& path, std::size_t max_bytes, std::string* err) = 0;
    virtual bool load_state(const std::string& path, std::string* err) = 0;
};

// Defined by the P4 adapter when XLLAMA_USE_PITHOS is set; stubbed in
// session.cpp otherwise. |base| supplies the tokenizer, sampler and snapshot
// identity so the adapter never duplicates a chat template or a sampler chain.
std::unique_ptr<Forward> make_forward(Session* base);

} // namespace pithos

// Session owns the loaded model and tokenizer.
// Thread safety: generate() must not be called concurrently.
struct Session {
    // Resolve the compiled backend without loading or replacing a session.
    static Backend backend_for(const SessionParams& params);

    // Create a session by loading the model once.
    // On failure returns nullptr and sets *err.
    static std::unique_ptr<Session> create(const SessionParams& params, std::string* err = nullptr);

    // What a GGUF session with these parameters would need (llama.cpp's no_alloc
    // dry run: weights, context, compute; memory_admission.h), without loading
    // it. create() admits against this. nullopt with *err for non-GGUF sessions
    // or when the dry run fails.
    static std::optional<SessionMemory> estimate_memory(const SessionParams& params,
                                                        std::string* err = nullptr);

    virtual InferenceResult generate(const GenerateParams& params) = 0;

    // Identity of the resident KV content. It changes on every KV change that
    // is not a continuation of the current content (full-prompt turns, clears,
    // embeddings, load_state, a rebuilt generator) and never on a successful
    // continuation, so "same epoch" means "the KV is still the one I left".
    // Unique across Session instances: a reloaded session never reuses an
    // epoch. Read it under the same lock that serialises generate().
    uint64_t kv_epoch() const {
        return m_kv_epoch;
    }

    // P4: which forward path the resident session actually uses. "off" means
    // the ggml graph, including every fallback (flag off, unsupported model,
    // vision, no P3 linked, forward refused to load). The reason is a short
    // operator-facing string, also logged as "pithos_backend=off reason=...".
    bool pithos_backend() const {
        return m_pithos_backend;
    }
    const std::string& pithos_backend_reason() const {
        return m_pithos_reason;
    }
    // Set by Session::create before the session is handed to SessionHub.
    void set_pithos_backend(bool on, std::string reason) {
        m_pithos_backend = on;
        m_pithos_reason = std::move(reason);
    }

    // P4 hooks used only by the Pithos adapter. The ggml path never calls them.
    // Defaults are fail-closed: an adapter whose base does not implement a
    // hook refuses the turn instead of inventing a tokenizer or a sampler.
    virtual bool pithos_tokenize(const std::string& prompt, bool add_special,
                                 std::vector<int32_t>* out) {
        (void)prompt;
        (void)add_special;
        (void)out;
        return false;
    }
    virtual int pithos_sample(const GenerateParams& params, const float* logits, int n_vocab) {
        (void)params;
        (void)logits;
        (void)n_vocab;
        return -1;
    }
    virtual bool pithos_detokenize(int32_t token, std::string* out) {
        (void)token;
        (void)out;
        return false;
    }
    virtual std::string pithos_state_fingerprint() const {
        return {};
    }
    virtual bool pithos_write_snapshot_manifest(const std::string& path, std::size_t bytes,
                                                std::size_t tokens) {
        (void)path;
        (void)bytes;
        (void)tokens;
        return false;
    }
    virtual bool pithos_check_snapshot(const std::string& path) {
        (void)path;
        return true;
    }

    // Token count for routing/heuristics (encode-only; no generation).
    virtual int count_tokens(const std::string& prompt) = 0;

    // Encode one input with an embedding-capable backend. Text-generation-only
    // backends report an explicit unsupported error by default.
    virtual EmbeddingResult embed(const EmbeddingParams& params) {
        (void)params;
        EmbeddingResult result;
        result.error_msg = "embeddings are not supported by this backend";
        return result;
    }

    virtual int context_length() const {
        return 0;
    }

    // C4: sizes the resident llama.cpp context actually opened (0 until it is
    // created, and 0 on the ORT backend). Surfaces that report configuration
    // read these instead of re-parsing settings.json.
    virtual int batch_size() const {
        return 0;
    }
    virtual int ubatch_size() const {
        return 0;
    }

    // #169: whether a continuation turn that would overflow n_ctx evicts the
    // oldest tokens (RoPE shift) instead of failing. False for ORT and for
    // llama archs whose cache cannot shift (llama_memory_can_shift). Callers
    // use it to keep the KV-reuse path for long chats instead of falling back
    // to trimmed full prefills.
    virtual bool can_context_shift() const {
        return false;
    }

    // #170b: persist / restore the resident KV (sequence 0) so switching away
    // from a conversation and back — or restarting the app — does not re-read
    // the whole history. The file carries a fingerprint of the model and the
    // context configuration: load_state refuses one that does not match,
    // because the llama.cpp per-sequence state path validates cache SHAPE only
    // (layer count, cell count, K/V types) — two different models of the same
    // shape would load each other's cache and generate silent garbage.
    // Both return false with *err on any failure, "unsupported backend"
    // included; a caller must treat that as "no cache, prefill normally",
    // never as a hard error.
    // save_state refuses, before allocating anything, a state larger than
    // max_bytes (0 = the reader's own ceiling): a long dense context can hold
    // gigabytes of KV, which would be copied in RAM next to the resident model
    // only to be refused at load or pruned from the pool right after.
    virtual bool save_state(const std::string& path, std::string* err = nullptr,
                            std::size_t max_bytes = 0) {
        (void)path;
        (void)max_bytes;
        if (err)
            *err = "state persistence not supported by this backend";
        return false;
    }
    virtual bool load_state(const std::string& path, std::string* err = nullptr) {
        (void)path;
        if (err)
            *err = "state persistence not supported by this backend";
        return false;
    }

    // Non-owning llama_model* for the GGUF chat template, or nullptr when this
    // session is not the llama.cpp backend. Valid for the lifetime of the
    // session. The type is erased so this header does not include llama.h.
    // Callers do not free it.
    virtual const void* resident_llama_model() const {
        return nullptr;
    }

    virtual ~Session() = default;

  protected:
    Session();
    // Mark the resident KV as new content (see kv_epoch()).
    void touch_kv();

  private:
    uint64_t m_kv_epoch;
    bool m_pithos_backend = false;
    std::string m_pithos_reason = "ggml graph (Pithos not requested)";
};

} // namespace xllama
