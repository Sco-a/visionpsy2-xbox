// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// The patches every build applies to the llama.cpp pin
// (scripts/apply-llama-patches.sh; reasons in patches/README.md), by file
// name without ".patch". /health reports them with the pin (#611), so a client
// can tell whether a given upstream fix is in the build it talks to.
// tests/test_llama_patches.cpp fails when this list and patches/ disagree.
#pragma once

#include <array>

namespace xllama {

inline constexpr std::array<const char*, 16> kLlamaPatches = {{
    "0001-uwp-appcontainer-guards",
    "0003-kv-cache-k-shift-unallocated-input",
    "0004-recurrent-state-fill-zero",
    "0005-required-tool-call-no-content-prefix",
    "0006-peg-escape-control-chars-in-tool-args",
    "0007-lfm2-undeclared-tool-calls-in-auto",
    "0008-mtmd-embed-dedup",
    "0009-clip-weights-buft",
    "0011-kv-cache-device-buft",
    "0012-penalties-sparse-apply",
    "0013-im2col-f32-out-for-f16-kernel",
    "0014-cpu-mul-mat-f32-act-f16-weight",
    "0015-h20-ubatch-timing",
    "0016-h20-sched-timing",
    "0017-clip-graph-cache-qwen3vl",
    "0018-qwen35-shortconv-keepalive",
}};

} // namespace xllama
