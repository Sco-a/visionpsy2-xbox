// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Phase 15 W2 — speculative decoding helpers (#210): draft-free prompt lookup
// and the greedy verification of a draft-model proposal.
// Pure functions only: no llama.h, no I/O. Host-testable without a GGUF.
// The decode-loop integration (verify batch, rollback) lives elsewhere.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xllama {

// Shipping pre-gate setting (phase15-spec-pregate): k=2. Not a starting point
// for sweeps — at k=4 prompt-lookup drops below the 1.4× gate on code.
inline constexpr int kSpecDraftKDefault = 2;

// Draft-model speculative decoding (opt-in): k draft tokens per round. The
// default is the knob's value when draft-k.txt is absent; the cap keeps the
// verify batch inside the logits-row reserve the context is opened with
// (llama_gpu.h gguf_gpu_outputs_max) and bounds the draft context's extra KV.
inline constexpr int kDraftSpecKDefault = 4;
inline constexpr int kDraftSpecKMax = 8;

// Lookup n-gram length. 2 matches short-repeat coding patterns without needing
// a long shared history before the first hit (n=12 would starve k=2 drafts).
inline constexpr int kSpecNgramDefault = 2;

// Draft up to |k_max| tokens by finding the last earlier occurrence of the
// trailing |n_gram| tokens of |history| and copying what followed that match.
//
// |history| is the full token sequence so far, with the latest accepted (or
// just-sampled) token as the final element. Empty draft means "decline" —
// the caller must fall back to plain single-token decode (the property that
// keeps open-chat regimes at 1.00× instead of paying for bad drafts).
//
// Rules (locked by tests/test_speculative.cpp):
//   * history shorter than n_gram, or n_gram/k_max < 1 → empty
//   * no earlier match → empty
//   * multiple matches → the last (most recent) earlier one wins
//   * match with no following tokens → empty
//   * draft length is min(k_max, tokens available after the match)
inline std::vector<int32_t> prompt_lookup_draft(const std::vector<int32_t>& history,
                                                int n_gram = kSpecNgramDefault,
                                                int k_max = kSpecDraftKDefault) {
    std::vector<int32_t> draft;
    if (n_gram < 1 || k_max < 1)
        return draft;
    const std::size_t n = history.size();
    const std::size_t ng = static_cast<std::size_t>(n_gram);
    if (n < ng)
        return draft;

    // Pattern = trailing n_gram tokens. Search earlier windows only: the last
    // valid start index is n - n_gram - 1 (anything at n - n_gram is ourselves).
    if (n == ng)
        return draft; // only one window in the whole history

    const int32_t* pat = history.data() + (n - ng);
    // i walks start indices of candidate windows; signed so i>=0 is natural.
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(n - ng) - 1; i >= 0; --i) {
        bool match = true;
        for (std::size_t k = 0; k < ng; ++k) {
            if (history[static_cast<std::size_t>(i) + k] != pat[k]) {
                match = false;
                break;
            }
        }
        if (!match)
            continue;

        const std::size_t follow = static_cast<std::size_t>(i) + ng;
        if (follow >= n)
            return draft; // match at the very end with nothing after it
        const std::size_t available = n - follow;
        const std::size_t take = std::min(static_cast<std::size_t>(k_max), available);
        draft.assign(history.begin() + static_cast<std::ptrdiff_t>(follow),
                     history.begin() + static_cast<std::ptrdiff_t>(follow + take));
        return draft;
    }
    return draft;
}

// One draft verified by the main model under greedy decoding.
struct DraftVerify {
    // Draft tokens the main model confirmed, in order from the front.
    int n_accepted = 0;
    // The main model's own token after the accepted prefix: what plain greedy
    // decoding would produce at the first divergence (or after a full accept).
    // -1 only when the caller supplied too few verification rows.
    int32_t next = -1;

    // KV cells of the verify batch to drop: everything past the accepted
    // prefix. The accepted cells already hold the committed tokens.
    int n_rejected(int n_draft) const {
        return std::max(0, n_draft - n_accepted);
    }
};

// Greedy verification of |draft| against the main model's argmax.
//
// |main_first| is the main argmax after the last committed token, so it
// predicts draft[0]. |main_after[i]| is the main argmax after the batch
// consumed draft[0..i], so it predicts draft[i+1] and must have at least
// draft.size() entries for a full verify.
//
// Accept the longest prefix where every draft token equals the main argmax.
// Under greedy the main argmax is exactly the token plain decoding would
// produce at that position, so the accepted prefix plus |next| is
// byte-identical to non-speculative output, and a rejected suffix is dropped
// without ever reaching the output.
//
// Rules (locked by tests/test_speculative.cpp):
//   * empty draft → nothing accepted, next = main_first
//   * main_first != draft[0] → nothing accepted, next = main_first
//   * a full accept → next = main_after[draft.size()-1]
inline DraftVerify verify_draft_greedy(const std::vector<int32_t>& draft, int32_t main_first,
                                       const std::vector<int32_t>& main_after) {
    DraftVerify v;
    if (draft.empty()) {
        v.next = main_first;
        return v;
    }
    if (main_first != draft[0]) {
        v.next = main_first;
        return v;
    }
    int n = 1;
    while (n < static_cast<int>(draft.size()) && n - 1 < static_cast<int>(main_after.size()) &&
           main_after[static_cast<std::size_t>(n - 1)] == draft[static_cast<std::size_t>(n)])
        ++n;
    v.n_accepted = n;
    if (n - 1 < static_cast<int>(main_after.size()))
        v.next = main_after[static_cast<std::size_t>(n - 1)];
    return v;
}

} // namespace xllama
