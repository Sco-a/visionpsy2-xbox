// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Internal: the llama.cpp prefill and generation loops, written in exactly one
// place. Needs llama.h, so it stays out of the public include/ tree.
#pragma once

#include "llama.h"
#include "xllama/chat_prompt.h" // apply_stop_sequences
#include "xllama/inference_params.h"
#include "xllama/inference_progress.h" // prefill/decode progress + stall watchdog
#include "xllama/platform.h"           // log_output
#include "sampler_chain.h"             // FastSamplerState

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace xllama {

// Why this is shared rather than copied: run_inference (CLI, bench) and
// LlamaSession (chat UI, LAN API) ran two hand-maintained copies of the same
// prefill and generation loops, and the copies had already drifted.
//
//   * #193 — a prompt past the logical batch aborted the process, because
//     llama_decode ASSERTS on an oversized batch instead of returning an error.
//     The fix had to be written twice; inference.cpp still carried the comment
//     "same fix as LlamaSession::generate" as evidence.
//   * The stop-sequence token count diverged silently: run_inference counted the
//     token that triggered the stop, LlamaSession did not, so n_eval — and the
//     published decode_tok_s derived from it — differed by one between the two
//     paths for the same generation.
//
// The project had already drawn this conclusion for sampling (#125/#141,
// sampler_chain.h) and stop sequences (chat_prompt.h). This is the piece that
// was left out.

// Abort inside a prefill batch (#580). While prefill_chunked runs, llama.cpp's
// abort callback returns wd->aborted(): the caller's abort_flag (Stop, API
// disconnect) or a fired stall detector. ggml-cpu polls it between graph nodes,
// and llama_decode returns 2 between ubatches. Before, an abort waited for the
// end of an n_batch chunk (up to 2048 tokens, ~90 s for a 3B model on Series S),
// and a stuck llama_decode could not be ended at all. The ubatches already
// processed stay in the KV, as after any failed chunk, so the caller drops its
// resident record (Session's fail_prefill does). The D3D12 backend has no abort
// hook: offloaded layers stop at the next ubatch. Decode steps are not covered;
// one token is short, and decode_loop checks the flag before each one.
class ScopedPrefillAbort {
  public:
    ScopedPrefillAbort(llama_context* ctx, InferenceWatchdog* wd) : ctx_(wd ? ctx : nullptr) {
        if (ctx_)
            llama_set_abort_callback(
                ctx_, [](void* data) { return static_cast<InferenceWatchdog*>(data)->aborted(); },
                wd);
    }
    ~ScopedPrefillAbort() {
        if (ctx_) {
            // The scheduler can return with backend work queued. Keep its
            // callback and watchdog alive until that work has drained.
            llama_synchronize(ctx_);
            llama_set_abort_callback(ctx_, nullptr, nullptr);
        }
    }
    ScopedPrefillAbort(const ScopedPrefillAbort&) = delete;
    ScopedPrefillAbort& operator=(const ScopedPrefillAbort&) = delete;

  private:
    llama_context* ctx_;
};

// Feed |n_tokens| tokens through the context, chunked at the model's logical
// batch. Returns false if a chunk fails to decode; the caller owns what that
// means for its cache, since the two callers answer that differently.
//
// The chunking is NOT optional: llama_decode does not return an error for a
// batch larger than n_batch, it trips GGML_ASSERT(n_tokens_all <= n_batch) and
// aborts — in Release too. n_batch defaults to min(n_ctx, 2048) while a 4096-token
// coding session's trimmer ceiling is 3846, so a long paste used to kill the
// process. This is the LOGICAL batch only; the physical ubatch is pinned at 512
// on the D3D12 path (make_context_params / run_inference_llama, #172), which is
// what every published prefill rate was measured on.
// |done_base| is how many prompt tokens of this prefill were already decoded by
// an earlier call (hybrid checkpoint split, #601), so the watchdog's prompt progress
// stays absolute and monotonic across calls.
inline bool prefill_chunked(llama_context* ctx, const llama_token* tokens, int n_tokens,
                            InferenceWatchdog* wd = nullptr, int done_base = 0,
                            int* decode_rc = nullptr,
                            const std::function<void(int)>& on_progress = {}) {
    const int n_batch = std::max(1, static_cast<int>(llama_n_batch(ctx)));
    const ScopedPrefillAbort abort_scope(ctx, wd);
    for (int off = 0; off < n_tokens; off += n_batch) {
        if (wd && wd->aborted())
            return false;
        const int chunk = std::min(n_batch, n_tokens - off);
        llama_batch batch = llama_batch_get_one(const_cast<llama_token*>(tokens) + off, chunk);
        if (const int rc = llama_decode(ctx, batch)) {
            if (decode_rc)
                *decode_rc = rc;
            return false;
        }
        const int done = done_base + off + chunk;
        if (wd)
            wd->note_prefill_chunk(done);
        if (on_progress)
            on_progress(done);
    }
    return true;
}

struct DecodeLoopParams {
    llama_context* ctx = nullptr;
    llama_sampler* sampler = nullptr;
    const llama_vocab* vocab = nullptr;
    int n_predict = 0;
    const std::vector<std::string>* stop_sequences = nullptr;
    // Special tokens emitted as text (GenerateParams::preserved_tokens); null =
    // every special token is dropped from the output.
    const std::unordered_set<llama_token>* preserved_tokens = nullptr;
    // A tool template's grammar (ADR 0005, sampler_chain.h); null = none.
    llama_sampler* grammar = nullptr;
    // Greedy fast path: a backend GPU argmax (no grammar), or the sampler chain.
    bool greedy = false;
    int (*argmax_gpu)(const float*, int) = nullptr;
    // Non-greedy fast path: one scan of the logits row instead of the full
    // vocabulary token-data copy (sampler_chain.h). Null = the llama chain.
    FastSamplerState* fast_sampler = nullptr;
    // Finite reasoning cap (reasoning_effort): the block's delimiter token ids
    // (-1 = none), the cap in reasoning tokens, and whether the prompt already
    // opened the block. The loop forces reasoning_close when the cap is spent;
    // a grammar disables it (a forced special token could violate the grammar).
    llama_token reasoning_open = -1;
    llama_token reasoning_close = -1;
    int reasoning_budget = -2;
    bool reasoning_open_prefilled = false;
    const std::atomic<bool>* abort_flag = nullptr;
    // Streamed piece-by-piece to the caller (chat UI token stream, CLI echo).
    std::function<void(std::string_view)> on_token;
    // Called after a generated token is emitted, with the count so far
    // (streaming timings_per_token).
    std::function<void(int)> on_generated;
    // CLI only: mirror the stream to stdout as it decodes.
    bool echo_stdout = false;
    // Called after a token has been accepted into the cache. LlamaSession uses it
    // to keep m_kv_tokens in step with the KV cells, which is what the #170a
    // prefix diff and the #170b snapshot fingerprint both read.
    std::function<void(llama_token)> on_accepted;

    // Start of the decode phase, used to expose time-to-first-token.
    std::chrono::steady_clock::time_point decode_start{};

    // Bench only: keep decoding through end-of-generation so every run decodes
    // exactly n_predict tokens. Two backends whose arithmetic differs (CPU q8
    // activations vs d3d12 f32) reach EOG at different points, and a decode
    // tok/s over a handful of tokens is noise (D2b). Default off.
    bool ignore_eog = false;

    // Optional stall watchdog / decode-progress logger. Shared with prefill.
    InferenceWatchdog* watchdog = nullptr;
};

struct DecodeLoopResult {
    int n_generated = 0;
    double first_token_ms = 0.0;
    DecodeTermination termination = DecodeTermination::TokenLimit;
    int decode_rc = 0;
    // Host-side breakdown (ms) for the 3B host gap: sampling, llama_decode
    // (graph build + backend) and token emission.
    double sample_ms = 0.0;
    double decode_ms = 0.0;
    double emit_ms = 0.0;

    void fail_decode(int rc) {
        decode_rc = rc;
        switch (rc) {
        case 1:
            termination = DecodeTermination::NoKvSlot;
            break;
        case 2:
            termination = DecodeTermination::BackendAbort;
            break;
        case -1:
            termination = DecodeTermination::InvalidBatch;
            break;
        default:
            termination = DecodeTermination::BackendFailure;
            break;
        }
    }
};

// Both GGUF callers publish the same partial counts and failure. Only Session
// retains a context and must invalidate it before another request can use it.
inline void finish_decode(const DecodeLoopResult& loop, InferenceResult& res,
                          const InferenceWatchdog& wd) {
    res.termination = loop.termination;
    res.decode_rc = loop.decode_rc;
    res.n_eval = loop.n_generated;
    res.ended_with_stop = loop.termination == DecodeTermination::StopSequence;
    if (wd.stalled()) {
        res.termination = DecodeTermination::Stalled;
        res.stalled = true;
        res.error_msg = wd.stall_error();
    } else {
        switch (loop.termination) {
        case DecodeTermination::NoKvSlot:
            res.error_msg = "no KV slot for batch";
            break;
        case DecodeTermination::BackendAbort:
            res.error_msg = "backend aborted batch";
            break;
        case DecodeTermination::InvalidBatch:
            res.error_msg = "invalid input batch";
            break;
        case DecodeTermination::BackendFailure:
            res.error_msg = "backend failure";
            break;
        default:
            break;
        }
    }
    if (loop.decode_rc != 0)
        res.error_msg += " (llama_decode rc=" + std::to_string(loop.decode_rc) + ")";
    res.success = res.error_msg.empty();
}

inline void fail_prefill(InferenceResult& res, int rc, const InferenceWatchdog& wd) {
    DecodeLoopResult loop;
    if (rc) {
        loop.fail_decode(rc);
        finish_decode(loop, res, wd);
    } else if (wd.stalled()) {
        res.termination = DecodeTermination::Stalled;
        res.stalled = true;
        res.error_msg = wd.stall_error();
    } else if (wd.aborted()) {
        res.termination = DecodeTermination::Cancelled;
        res.error_msg = "aborted during prefill";
    } else {
        res.error_msg = "prompt decode failed";
    }
}

namespace detail {

// Emit a sampled token into the output stream. Returns true if a stop sequence
// ended generation (caller should still count the token).
inline bool emit_token(const DecodeLoopParams& p, llama_token token, std::string& output_text) {
    char buf[256] = {};
    const bool special = p.preserved_tokens && p.preserved_tokens->count(token) > 0;
    const int len = llama_token_to_piece(p.vocab, token, buf, sizeof(buf) - 1, 0, special);
    if (len > 0) {
        buf[len] = '\0';
        output_text += buf;
        if (p.on_token)
            p.on_token(std::string_view(buf, static_cast<size_t>(len)));
        if (p.echo_stdout) {
            std::fputs(buf, stdout);
            std::fflush(stdout);
        }
    }
    return p.stop_sequences && apply_stop_sequences(output_text, *p.stop_sequences);
}

// One token through the chain, checked against the grammar the way llama-server
// samples (common/sampling.cpp): the chain picks, the grammar checks only that
// token, and only a rejection pays a grammar pass over the whole vocabulary.
// llama_sampler_sample would accept into the chain on its own, so a resample
// would accept twice; here both samplers accept the final token once.
inline llama_token sample_with_grammar(const DecodeLoopParams& p) {
    const float* logits = llama_get_logits_ith(p.ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(p.vocab);
    std::vector<llama_token_data> cur(static_cast<size_t>(n_vocab));
    auto fill = [&] {
        for (llama_token i = 0; i < n_vocab; ++i)
            cur[static_cast<size_t>(i)] = llama_token_data{i, logits[i], 0.0f};
        return llama_token_data_array{cur.data(), cur.size(), -1, false};
    };
    llama_token_data_array all = fill();
    llama_sampler_apply(p.sampler, &all);
    llama_token id = all.data[all.selected].id;

    llama_token_data one_data{id, 1.0f, 0.0f};
    llama_token_data_array one{&one_data, 1, -1, false};
    llama_sampler_apply(p.grammar, &one);
    if (one.data[0].logit == -INFINITY) {
        all = fill();
        llama_sampler_apply(p.grammar, &all);
        llama_sampler_apply(p.sampler, &all);
        id = all.data[all.selected].id;
    }
    llama_sampler_accept(p.grammar, id);
    llama_sampler_accept(p.sampler, id);
    return id;
}

// Greedy GPU argmax; -1 or an out-of-range id falls back to the chain.
inline llama_token sample_greedy_gpu(const DecodeLoopParams& p) {
    const float* logits = llama_get_logits_ith(p.ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(p.vocab);
    const int id = p.argmax_gpu(logits, n_vocab);
    if (id < 0 || id >= n_vocab)
        return llama_sampler_sample(p.sampler, p.ctx, -1);
    return static_cast<llama_token>(id);
}

// Record an accepted token in session bookkeeping.
inline void accept_token(const DecodeLoopParams& p, llama_token token) {
    if (p.on_accepted)
        p.on_accepted(token);
}

// The one end-of-generation decision for decode_loop, so ignore_eog cannot
// drift between branches.
inline bool stops_at_eog(const DecodeLoopParams& p, llama_token token) {
    return llama_vocab_is_eog(p.vocab, token) && !p.ignore_eog;
}

// Decode one already-sampled token (classic path).
inline int decode_one(llama_context* ctx, llama_token token) {
    llama_batch next = llama_batch_get_one(&token, 1);
    return llama_decode(ctx, next);
}

inline double since_ms(const std::chrono::steady_clock::time_point& t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Classic single-token step. Returns false to stop the outer loop.
inline bool classic_step(const DecodeLoopParams& p, llama_token token, std::string& output_text,
                         DecodeLoopResult& out) {
    ++out.n_generated; // exposed to the caller before the KV write
    if (p.on_generated)
        p.on_generated(out.n_generated);
    const auto t_emit = std::chrono::steady_clock::now();
    const bool stopped = emit_token(p, token, output_text);
    out.emit_ms += since_ms(t_emit);
    const auto t_dec = std::chrono::steady_clock::now();
    if (const int rc = decode_one(p.ctx, token)) {
        out.decode_ms += since_ms(t_dec);
        out.fail_decode(rc);
        return false;
    }
    accept_token(p, token);
    out.decode_ms += since_ms(t_dec);
    if (stopped) {
        out.termination = DecodeTermination::StopSequence;
        log_output("[xllama] stop sequence after " + std::to_string(out.n_generated) + " tokens\n");
        return false;
    }
    return true;
}

} // namespace detail

// Generate up to |n_predict| tokens, appending decoded text to |output_text|.
//
// n_generated counts every token the model produced, INCLUDING the one that
// triggered a stop sequence. That token was sampled and rendered — the cost is
// real and t_eval contains it — so leaving it out understates decode_tok_s.
// run_inference already counted it and LlamaSession did not; this unifies on the
// counting version, which is why LlamaSession's figure moves by one token on a
// stop-sequence finish.
inline DecodeLoopResult decode_loop(const DecodeLoopParams& p, std::string& output_text) {
    DecodeLoopResult out;
    // reasoning_effort: once the cap is spent, force the closer instead of
    // sampling. A grammar owns the token stream, so the cap stays off there.
    const bool reasoning_cap = p.reasoning_budget > 0 && p.reasoning_open >= 0 &&
                               p.reasoning_close >= 0 && p.grammar == nullptr;
    bool in_reasoning = reasoning_cap && p.reasoning_open_prefilled;
    int reasoning_tokens = 0;

    auto interrupted = [&]() {
        if ((p.abort_flag && p.abort_flag->load()) || (p.watchdog && p.watchdog->aborted())) {
            out.termination = DecodeTermination::Cancelled;
            return true;
        }
        return false;
    };

    while (out.n_generated < p.n_predict && !interrupted()) {
        const bool force_close =
            reasoning_cap && in_reasoning && reasoning_tokens >= p.reasoning_budget;
        const auto t_samp = std::chrono::steady_clock::now();
        bool fast_used = false;
        llama_token token;
        if (force_close) {
            token = p.reasoning_close;
        } else if (p.grammar) {
            token = detail::sample_with_grammar(p);
        } else if (p.greedy && p.argmax_gpu) {
            token = detail::sample_greedy_gpu(p);
        } else if (p.fast_sampler && p.fast_sampler->active &&
                   llama_get_logits_ith(p.ctx, -1) != nullptr) {
            token = p.fast_sampler->sample(llama_get_logits_ith(p.ctx, -1),
                                           llama_vocab_n_tokens(p.vocab));
            fast_used = true;
        } else {
            token = llama_sampler_sample(p.sampler, p.ctx, -1);
        }
        out.sample_ms += detail::since_ms(t_samp);
        if (fast_used) {
            p.fast_sampler->accept(token);
            llama_sampler_accept(p.sampler, token); // the chain saw every token
        } else if (p.fast_sampler && p.fast_sampler->active && !p.greedy) {
            p.fast_sampler->accept(token);
        }
        if (force_close)
            llama_sampler_accept(p.sampler, token); // the chain saw every token
        if (detail::stops_at_eog(p, token)) {
            out.termination = DecodeTermination::EndOfGeneration;
            log_output("[xllama] EOG after " + std::to_string(out.n_generated) + " tokens\n");
            break;
        }

        // Commit the sampled token.
        {
            if (out.n_generated == 0 && out.first_token_ms == 0.0 &&
                p.decode_start != std::chrono::steady_clock::time_point{}) {
                out.first_token_ms = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now() - p.decode_start)
                                         .count();
            }
            if (!detail::classic_step(p, token, output_text, out))
                break;
        }
        if (p.watchdog)
            p.watchdog->on_decode_token(out.n_generated);
        if (reasoning_cap) {
            if (token == p.reasoning_open) {
                if (!in_reasoning) {
                    in_reasoning = true;
                    reasoning_tokens = 0;
                }
            } else if (token == p.reasoning_close) {
                in_reasoning = false;
            } else if (in_reasoning) {
                ++reasoning_tokens;
            }
        }
        if (out.n_generated >= p.n_predict)
            break;
    }
    return out;
}

} // namespace xllama
