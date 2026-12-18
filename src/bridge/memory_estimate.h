// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Internal: llama.cpp's no_alloc memory dry run and the app/GPU admission
// around it, shared by the resident session and the one-shot inference path.
// Needs llama.h, so it stays out of the public include/ tree.
#pragma once

#include "llama.h"
#include "xllama/llama_raii.h"
#include "xllama/memory_admission.h"
#include "xllama/platform.h"

#include "../src/llama-ext.h" // llama_get_memory_breakdown

#include <algorithm>
#include <limits>
#include <optional>
#include <string>

namespace xllama {

// llama.cpp's dry run: the model and a context are created with no_alloc, and
// llama_get_memory_breakdown reports the bytes every buffer would take. Not
// common_get_device_memory_data (common/fit.h): it drops buffers whose device is
// the CPU but that are not host buffers (CPU_REPACK holds most Q4_0 weights on
// AVX2: 105 of ~700 MB counted for LFM2.5-1.2B) and it swaps the process-wide
// logger, which install_llama_log sets once. nullopt when the dry run fails;
// the real load then reports why.
inline std::optional<SessionMemory> estimate_session_memory(const std::string& path,
                                                            const llama_model_params& mparams,
                                                            const llama_context_params& cparams,
                                                            bool weights_resident = false) {
    llama_model_params dry = mparams;
    dry.no_alloc = true;
    dry.load_mode = LLAMA_LOAD_MODE_NONE;
    LlamaModelPtr model(llama_model_load_from_file(path.c_str(), dry));
    if (!model)
        return std::nullopt;
    LlamaContextPtr ctx(llama_init_from_model(model.get(), cparams));
    if (!ctx)
        return std::nullopt;
    SessionMemoryEstimate estimate(weights_resident);
    for (const auto& [buft, mb] : llama_get_memory_breakdown(ctx.get())) {
        const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const enum ggml_backend_dev_type type =
            dev ? ggml_backend_dev_type(dev) : GGML_BACKEND_DEVICE_TYPE_CPU;
        const bool on_device =
            !ggml_backend_buft_is_host(buft) &&
            (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU);
        // An integrated GPU allocation consumes both the app and device quotas.
        const bool on_host = !on_device || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        estimate.add_buffer(mb.model, mb.context, mb.compute, on_host, on_device);
    }
    return estimate.charges();
}

// Admit against the app's memory limit and, for layers on the GPU, its budget.
inline MemoryVerdict admit_memory(const std::optional<SessionMemory>& need, int n_ctx) {
    if (!need)
        return {};
    const GpuMemInfo gpu = gpu_mem_info();
    return admit_session_memory(*need, n_ctx, working_set_mb(), app_memory_limit_mb(),
                                gpu.available ? gpu.current_mb : 0,
                                gpu.available ? gpu.budget_mb : 0);
}

// Sum of two loads that are resident together (main + draft model), each
// charge saturating instead of wrapping so an overflow is refused, not
// mistaken for a small number.
inline SessionMemory add_session_memory(const SessionMemory& a, const SessionMemory& b) {
    constexpr std::size_t max = (std::numeric_limits<std::size_t>::max)();
    const auto add = [max](std::size_t x, std::size_t y) { return y > max - x ? max : x + y; };
    SessionMemory sum;
    sum.host_model_mb = add(a.host_model_mb, b.host_model_mb);
    sum.host_context_mb = add(a.host_context_mb, b.host_context_mb);
    sum.host_compute_mb = add(a.host_compute_mb, b.host_compute_mb);
    sum.device_mb = add(a.device_mb, b.device_mb);
    return sum;
}

} // namespace xllama
