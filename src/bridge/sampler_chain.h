// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Internal: the llama.cpp sampler chain, assembled in exactly one place.
// Needs llama.h, so it stays out of the public include/ tree.
#pragma once

#include "llama.h"
#include "xllama/grammar_spec.h"
#include "xllama/sampling.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace xllama {

// Add the sampling stages to |chain| in the order that defines behaviour.
// ORDER MATTERS and is why this is shared rather than copied: penalties must see
// raw logits, top_k narrows before top_p renormalises, and temp applies last
// before the distribution draw. run_inference (CLI, bench) and Session (GUI, LAN
// API) built two different orders before #125.
// |vocab| is the model's vocabulary: the penalties sampler needs its size to
// bound the backend-side penalty buffer (llama.cpp b10258 moved n_vocab into
// the sampler's own construction, upstream #26520).
// Add the sampling stages to |chain| in the order that defines behaviour.
// ORDER MATTERS and is why this is shared rather than copied: penalties must see
// raw logits, top_k narrows before top_p renormalises, and temp applies last
// before the distribution draw. run_inference (CLI, bench) and Session (GUI, LAN
// API) built two different orders before #125.
// |vocab| is the model's vocabulary: the penalties sampler needs its size to
// bound the backend-side penalty buffer (llama.cpp b10258 moved n_vocab into
// the sampler's own construction, upstream #26520).
inline void add_sampler_stages(llama_sampler* chain, const SamplingConfig& sc,
                               const llama_vocab* vocab) {
    if (sc.is_greedy()) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return;
    }
    if (sc.repetition_penalty > 0.0f) {
        llama_sampler_chain_add(chain,
                                llama_sampler_init_penalties(llama_vocab_n_tokens(vocab),
                                                             sampling_defaults::kPenaltyLastN,
                                                             sc.repetition_penalty, 0.0f, 0.0f));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(sc.top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(sc.top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(sc.temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(sc.seed));
}

// The grammar stage for a tool proposal (ADR 0005), built as common/sampling.cpp
// builds llama-server's: lazy with its trigger patterns and tokens, or full.
// Kept outside the chain: decode_loop checks one token against it and applies
// it to the whole vocabulary only on rejection. Returns nullptr when the
// grammar does not parse; the caller fails the generation, it never falls back.
inline llama_sampler* make_grammar_sampler(const llama_vocab* vocab, const GrammarSpec& spec) {
    if (spec.empty())
        return nullptr;
    if (!spec.lazy)
        return llama_sampler_init_grammar(vocab, spec.gbnf.c_str(), "root");
    std::vector<const char*> patterns;
    patterns.reserve(spec.trigger_patterns.size());
    for (const std::string& p : spec.trigger_patterns)
        patterns.push_back(p.c_str());
    std::vector<llama_token> tokens(spec.trigger_tokens.begin(), spec.trigger_tokens.end());
    return llama_sampler_init_grammar_lazy_patterns(vocab, spec.gbnf.c_str(), "root",
                                                    patterns.data(), patterns.size(), tokens.data(),
                                                    tokens.size());
}

// A full grammar's root starts at the template's generation prompt, which is
// already in the prompt, so it consumes those tokens first (common/sampling.cpp
// does the same). Returns false when the grammar rejects them.
inline bool prefill_grammar(llama_sampler* grammar, const llama_vocab* vocab,
                            const std::string& generation_prompt) {
    if (generation_prompt.empty())
        return true;
    const int32_t n =
        -llama_tokenize(vocab, generation_prompt.c_str(),
                        static_cast<int32_t>(generation_prompt.size()), nullptr, 0, false, true);
    std::vector<llama_token> tokens(static_cast<size_t>(n > 0 ? n : 0));
    if (n <= 0 || llama_tokenize(vocab, generation_prompt.c_str(),
                                 static_cast<int32_t>(generation_prompt.size()), tokens.data(), n,
                                 false, true) != n)
        return n == 0;
    try {
        for (size_t i = 0; i < tokens.size(); ++i) {
            char piece[256] = {};
            const int len =
                llama_token_to_piece(vocab, tokens[i], piece, sizeof(piece) - 1, 0, true);
            // Some tokenizers put a space before the first special token.
            if (i == 0 && len > 0 && std::isspace(static_cast<unsigned char>(piece[0])) &&
                !std::isspace(static_cast<unsigned char>(generation_prompt[0])))
                continue;
            llama_sampler_accept(grammar, tokens[i]);
        }
    } catch (const std::exception&) {
        return false;
    }
    return true;
}


// Fast non-greedy sampling straight off the logits row.
//
// llama_sampler_sample materializes the whole vocabulary as a
// llama_token_data array before the chain runs (~1.2 ms per token on the
// console at 152k vocab, mostly the 12-byte struct copy). The default chain
// (penalties -> top_k -> top_p -> temp -> dist) only needs the top-k values,
// so this scans the raw logits once with a k-entry heap. It mirrors the
// llama.cpp chain's stage order and math; the llama chain keeps receiving
// accepts so its own state (and any fallback) stays in step.
//
// Active only for a non-greedy chain with 1 <= top_k <= 256; anything else
// leaves the llama chain as the sampler.
struct FastSamplerState {
    bool active = false;
    SamplingConfig cfg;
    std::mt19937 rng;
    std::deque<llama_token> recent;
    std::unordered_map<llama_token, int> counts;
    std::vector<std::uint64_t> penalized_mask;

    void init(const SamplingConfig& sc) {
        cfg = sc;
        active = !sc.is_greedy() && sc.top_k > 0 && sc.top_k <= 256;
        recent.clear();
        counts.clear();
        uint32_t seed_cur = sc.seed;
        if (seed_cur == sampling_defaults::kSeed) {
            std::random_device rd;
            seed_cur = rd();
        }
        rng.seed(seed_cur);
    }

    void accept(llama_token token) {
        if (!active)
            return;
        ++counts[token];
        if (recent.size() >= static_cast<std::size_t>(sampling_defaults::kPenaltyLastN)) {
            const llama_token old = recent.front();
            recent.pop_front();
            const auto it = counts.find(old);
            if (it != counts.end() && --it->second == 0)
                counts.erase(it);
        }
        recent.push_back(token);
    }

    llama_token sample(const float* logits, int n_vocab) {
        struct Cand {
            float logit;
            llama_token id;
        };
        const int k = std::min(cfg.top_k, n_vocab);
        const bool use_pen = cfg.repetition_penalty > 0.0f &&
                             cfg.repetition_penalty != 1.0f && !counts.empty();
        if (use_pen) {
            const std::size_t words = (static_cast<std::size_t>(n_vocab) + 63) / 64;
            penalized_mask.assign(words, 0);
            for (const auto& kv : counts) {
                const std::size_t id = static_cast<std::size_t>(kv.first);
                if (id < static_cast<std::size_t>(n_vocab))
                    penalized_mask[id >> 6] |= 1ull << (id & 63);
            }
        }
        const auto val = [&](llama_token i) -> float {
            float v = logits[i];
            if (use_pen && ((penalized_mask[static_cast<std::size_t>(i) >> 6] >>
                             (static_cast<std::size_t>(i) & 63)) &
                            1ull)) {
                v = v <= 0.0f ? v * cfg.repetition_penalty : v / cfg.repetition_penalty;
            }
            return v;
        };
        std::vector<Cand> cand(static_cast<std::size_t>(k));
        for (int i = 0; i < k; ++i)
            cand[static_cast<std::size_t>(i)] = Cand{val(i), i};
        int min_i = 0;
        for (int i = 1; i < k; ++i)
            if (cand[static_cast<std::size_t>(i)].logit < cand[static_cast<std::size_t>(min_i)].logit)
                min_i = i;
        for (int i = k; i < n_vocab; ++i) {
            const float v = val(i);
            if (v > cand[static_cast<std::size_t>(min_i)].logit) {
                cand[static_cast<std::size_t>(min_i)] = Cand{v, i};
                min_i = 0;
                for (int j = 1; j < k; ++j)
                    if (cand[static_cast<std::size_t>(j)].logit <
                        cand[static_cast<std::size_t>(min_i)].logit)
                        min_i = j;
            }
        }
        std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
            return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
        });
        if (cfg.top_p < 1.0f && cand.size() > 1) {
            const float max_l = cand[0].logit;
            double sum = 0.0;
            for (const Cand& c : cand)
                sum += expf(c.logit - max_l);
            double cum = 0.0;
            std::size_t keep = cand.size();
            for (std::size_t i = 0; i < cand.size(); ++i) {
                cum += expf(cand[i].logit - max_l);
                if (cum / sum >= cfg.top_p) {
                    keep = i + 1;
                    break;
                }
            }
            cand.resize(keep);
        }
        const float temp = cfg.temperature > 0.0f ? cfg.temperature : 1.0f;
        for (Cand& c : cand)
            c.logit /= temp;
        const float max_l = cand[0].logit;
        double probs[256];
        double sum = 0.0;
        for (std::size_t i = 0; i < cand.size(); ++i) {
            probs[i] = expf(cand[i].logit - max_l);
            sum += probs[i];
        }
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        const double rnd = dist(rng);
        if (cand.size() == 1)
            return cand[0].id;
        const double tgt = sum * rnd;
        double run = 0.0;
        for (std::size_t i = 0; i < cand.size(); ++i) {
            run += probs[i];
            if (run >= tgt)
                return cand[i].id;
        }
        return cand.back().id;
    }
};

} // namespace xllama
