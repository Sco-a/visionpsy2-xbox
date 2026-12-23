// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The one place that turns an n_gpu_layers request into llama.cpp params for
// the d3d12 backend (docs/gguf-gpu-decode.md, D2b). Used by run_inference_llama
// (CLI, headless bench) and the persistent LlamaSession (GUI, LAN API).
#pragma once

#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-arch.h"
#include "llama.h"
#include "xllama/ggml_d3d12.h"
#include "xllama/platform.h"
#include "xllama/speculative.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace xllama {

// llama/ggml log lines worth keeping in xllama.log on every GGUF load, CPU or
// d3d12: placement and buffer sizes, graph splits, how flash attention's auto
// setting resolved (#582), and every warning or error.
// Before this was installed for all loads, a CPU-only load's warnings went to
// llama's default stderr logger, which UWP never shows (found in a community
// fork, SamirCharleston/xllama). Runs on llama.cpp's threads through a C
// callback, so nothing may escape it.
inline void llama_bridge_log(ggml_log_level level, const char* text, void*) noexcept {
    if (!text)
        return;
    // GGML_SCHED_DEBUG is set by LocalState\d3d12-sched-debug.txt. Keep its
    // split headers and per-node lines (both D3D12 and CPU) so the log shows
    // exactly which ops still break a GPU split.
    const bool sched_debug = std::getenv("GGML_SCHED_DEBUG") != nullptr;
    const bool keep =
        level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR ||
        std::strstr(text, "buffer size") || std::strstr(text, "offload") ||
        std::strstr(text, "graph splits") || std::strstr(text, "splits =") ||
        std::strstr(text, "D3D12") || std::strstr(text, "h20-") ||
        std::strstr(text, "Flash Attention") || std::strstr(text, "slice encoded") ||
        std::strstr(text, "decoded (batch") || std::strstr(text, "MTMD_DEBUG") ||
        std::strstr(text, "Token 0 (") || std::strstr(text, "Stats: mean=") ||
        (sched_debug && (std::strstr(text, "## SPLIT") || std::strstr(text, "node #")));
    if (!keep)
        return;
    try {
        log_output(std::string("[llama] ") + text);
    } catch (...) {
    }
}

// llama_log_set writes process-global llama and ggml state without a lock, so
// it is set exactly once, before the first model load on any path (session,
// run_inference), and never swapped afterwards.
inline void install_llama_log() {
    static std::once_flag once;
    std::call_once(once, [] { llama_log_set(llama_bridge_log, nullptr); });
}

// Working set at a load stage, for every GGUF load: the CPU and d3d12 runs log
// the same stages, so a peak difference can be attributed (#309).
inline void log_gguf_ws(const char* stage) {
    log_output(std::string("[xllama] ws ") + stage + ": " + std::to_string(working_set_mb()) +
               " MB\n");
}

// token_embd's type and whether the model has its own output.weight, read from
// the GGUF header only (no tensor data). False when the header cannot be read.
inline bool gguf_embedding_info(const std::string& path, ggml_type* embd_type, bool* has_output) {
    gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g)
        return false;
    const int64_t embd = gguf_find_tensor(g, "token_embd.weight");
    const bool ok = embd >= 0;
    if (ok) {
        *embd_type = gguf_get_tensor_type(g, embd);
        *has_output = gguf_find_tensor(g, "output.weight") >= 0;
    }
    gguf_free(g);
    return ok;
}

// The model's trained context (`<arch>.context_length`), read from the GGUF
// header only. 0 when the header or the key cannot be read.
inline int gguf_context_length(const std::string& path) {
    gguf_init_params gp = {};
    gp.no_alloc = true;
    gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g)
        return 0;
    int n = 0;
    const int64_t arch = gguf_find_key(g, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING) {
        const std::string key = std::string(gguf_get_val_str(g, arch)) + ".context_length";
        const int64_t k = gguf_find_key(g, key.c_str());
        if (k >= 0) {
            uint64_t v = 0;
            switch (gguf_get_kv_type(g, k)) {
            case GGUF_TYPE_UINT32:
                v = gguf_get_val_u32(g, k);
                break;
            case GGUF_TYPE_UINT64:
                v = gguf_get_val_u64(g, k);
                break;
            case GGUF_TYPE_INT32:
                v = static_cast<uint64_t>(std::max<int32_t>(0, gguf_get_val_i32(g, k)));
                break;
            default:
                break;
            }
            n = static_cast<int>(std::min<uint64_t>(v, static_cast<uint64_t>(INT32_MAX)));
        }
    }
    gguf_free(g);
    return n;
}

// Sets mparams.devices / n_gpu_layers and returns the layers actually
// offloaded: 0 when none were asked for or the device is unavailable, in
// which case the model loads exactly as before (CPU, no GPU device listed).
inline int apply_gguf_gpu_layers(int requested, llama_model_params& mparams,
                                 const std::string& model_path, bool allow_q8_tied_embd = false) {
    // Read model architecture from GGUF header and store in Gpu struct for arch-aware features
    llm_arch model_arch = LLM_ARCH_UNKNOWN;
    {
        gguf_init_params gp = {};
        gp.no_alloc = true;
        gp.ctx = nullptr;
        gguf_context* g = gguf_init_from_file(model_path.c_str(), gp);
        if (g) {
            const int64_t arch_key = gguf_find_key(g, "general.architecture");
            if (arch_key >= 0 && gguf_get_kv_type(g, arch_key) == GGUF_TYPE_STRING) {
                const char* arch_str = gguf_get_val_str(g, arch_key);
                model_arch = llm_arch_from_string(arch_str);
            }
            gguf_free(g);
        }
    }
    // Store architecture in the global variable via setter
    xllama::set_model_arch(static_cast<model_arch_t>(model_arch));
    static ggml_backend_dev_t no_devices[] = {nullptr};
    mparams.n_gpu_layers = 0;
    mparams.devices = no_devices;
    if (requested <= 0)
        return 0;
    log_gguf_ws("before d3d12");
    if (!ggml_d3d12_register()) {
        log_output("[xllama] gguf gpu layers: d3d12 backend unavailable, using the CPU\n");
        return 0;
    }
    static ggml_backend_dev_t d3d12[] = {ggml_backend_dev_by_name("D3D12"), nullptr};
    if (!d3d12[0]) {
        log_output("[xllama] gguf gpu layers: no D3D12 device registered, using the CPU\n");
        return 0;
    }
    mparams.devices = d3d12;
    mparams.n_gpu_layers = requested;
    // D3D12_Host is also the device's host buft, so llama.cpp puts the CPU
    // backend's compute buffer there and splits share activations in place.
    // Keep it out of the CPU *weight* list: weights left on the CPU stay in the
    // CPU / repack bufts exactly as on a CPU-only load.
    mparams.no_host = true;
    // A tied token_embd also serves as the lm_head: llama.cpp would keep the
    // input copy on the CPU and duplicate it into D3D12_Weights (244 MiB on
    // Coder-3B). Placing it in D3D12_Weights, where GET_ROWS also runs, leaves
    // one copy: the duplicate finds the original in the same buffer context.
    // A vision model may also have a separate output.weight (SmolVLM Q8_0);
    // place the untied token_embd there too so GET_ROWS stays on the GPU.
    ggml_type embd_type = GGML_TYPE_COUNT;
    bool has_output = true;
    if (gguf_embedding_info(model_path, &embd_type, &has_output) &&
        (d3d12_place_tied_embedding(embd_type, has_output, allow_q8_tied_embd) ||
         (allow_q8_tied_embd && d3d12_get_rows_type_supported(embd_type)))) {
        static llama_model_tensor_buft_override embd_on_gpu[] = {{"^token_embd\\.weight$", nullptr},
                                                                 {nullptr, nullptr}};
        embd_on_gpu[0].buft = ggml_d3d12_weights_buft();
        mparams.tensor_buft_overrides = embd_on_gpu;
        log_output(std::string("[xllama] gguf gpu layers: ") + (has_output ? "vision" : "tied") +
                   " token_embd in D3D12_Weights\n");
    }
    if (allow_q8_tied_embd) {
        // The SmolVLM LLM is Q8_0/F16: every immutable weight belongs in the
        // DEFAULT heap, not the 0.4x-bandwidth D3D12_Host heap.
        static llama_model_tensor_buft_override vision_all[] = {{".*", nullptr},
                                                                {nullptr, nullptr}};
        vision_all[0].buft = ggml_d3d12_weights_buft();
        mparams.tensor_buft_overrides = vision_all;
        log_output("[xllama] gguf gpu layers: vision weights in D3D12_Weights\n");
    }
    log_gguf_ws("after d3d12 init");
    log_output("[xllama] gguf gpu layers: " + std::to_string(requested) + " on D3D12\n");
    return requested;
}

// Draft depth used by the app and the bench when prompt lookup is on. Eight
// drafts fit the n8 F32X verify tile, so a verify costs one weight read
// instead of one per draft. The library default (kSpecDraftKDefault) stays at
// 2 for the pure-function tests.
inline constexpr int kGgufSpecDraftK = 8;

// Most logits rows a context will request per ubatch, for n_outputs_max: one
// for prefill and decode, 1 + draft for a prompt-lookup verify batch
// (decode_loop.h), unlimited (0 = llama.cpp's default) for embeddings, which
// output every token. llama.cpp asserts in output_reserve when a batch asks
// for more, so this must cover every batch the context will see.
inline uint32_t gguf_gpu_outputs_max(bool embeddings, bool prompt_lookup) {
    if (embeddings)
        return 0;
    return 1u + (prompt_lookup ? static_cast<uint32_t>(kGgufSpecDraftK) : 0u);
}

// KV cache and attention stay on the CPU in ordinary memory unless the opt-in
// D3D12 FLASH_ATTN kernel is on (d3d12-flash-attn.txt). Flash Attention AUTO
// would otherwise resolve to disabled here:
// llama.cpp compares each layer's device (D3D12) with the FA node's (the CPU,
// beside the KV cache), and any mismatch turns FA off. The CPU supports FA and
// the CPU-only path resolves AUTO to enabled, so the GPU path asks for it
// explicitly and keeps the same attention (#310).
// n_outputs_max sizes only the logits/sampling ROW reserve (llama-context.cpp
// output_reserve), not the prefill graph's COLUMN count: sched_reserve reserves
// the graph for n_ubatch tokens. At 1, text pays one logits row (~0.6 MiB on
// Coder-3B) instead of n_batch rows (~1.2 GiB), and the matmuls still see all
// n_ubatch columns. On the GPU path the output buffer is a committed
// D3D12_Host allocation, so that saving is real working set (#309).
// The D3D12 backend exports an optional greedy argmax through the registry.
// Null when the backend lacks it; the caller falls back to the sampler chain.
inline int (*d3d12_gpu_argmax_proc())(const float*, int) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("D3D12");
    if (dev == nullptr)
        return nullptr;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr)
        return nullptr;
    return reinterpret_cast<int (*)(const float*, int)>(
        ggml_backend_reg_get_proc_address(reg, "xllama_argmax"));
}

inline void apply_gguf_gpu_context(int applied_layers, llama_context_params& cparams,
                                   uint32_t outputs_max) {
    if (applied_layers > 0) {
        // With the opt-in D3D12 FLASH_ATTN kernel the K/V cache must live in
        // D3D12_Host so the shader can bind it by SRV. Everything else keeps
        // KV on the CPU, as before.
        cparams.offload_kqv = d3d12_flash_attn_enabled();
        if (cparams.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO)
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (outputs_max > 0)
            cparams.n_outputs_max = outputs_max;
    }
}

// Persistent CPU threadpools for a context that alternates CPU and d3d12
// splits. Without one attached, ggml-cpu builds and joins a disposable pool on
// every graph_compute (ggml-cpu.c) — once per token on a CPU-only graph, but
// ~50-70 times per token once matmuls run on the GPU: lfm25-350m decoded at
// 26.7 tok/s with 6 threads and 66.9 with 1 (D2b smoke, CI 1.6.0.1130). The
// CPU-only path keeps llama's default so its baseline does not move. Must
// outlive every context it is attached to (declare it before the context).
class GgufCpuThreadpools {
  public:
    GgufCpuThreadpools() = default;
    GgufCpuThreadpools(const GgufCpuThreadpools&) = delete;
    GgufCpuThreadpools& operator=(const GgufCpuThreadpools&) = delete;
    ~GgufCpuThreadpools() {
        reset();
    }

    void attach(int applied_layers, llama_context* ctx, int n_threads, int n_threads_batch) {
        if (applied_layers <= 0 || !ctx || n_threads <= 0)
            return;
        if (!tp_) {
            ggml_threadpool_params p = ggml_threadpool_params_default(n_threads);
            tp_ = ggml_threadpool_new(&p);
            if (n_threads_batch > 0 && n_threads_batch != n_threads) {
                ggml_threadpool_params pb = ggml_threadpool_params_default(n_threads_batch);
                tp_batch_ = ggml_threadpool_new(&pb);
            }
        }
        if (tp_)
            llama_attach_threadpool(ctx, tp_, tp_batch_ ? tp_batch_ : tp_);
    }

    void reset() {
        if (tp_batch_)
            ggml_threadpool_free(tp_batch_);
        if (tp_)
            ggml_threadpool_free(tp_);
        tp_ = tp_batch_ = nullptr;
    }

  private:
    ggml_threadpool_t tp_ = nullptr;
    ggml_threadpool_t tp_batch_ = nullptr;
};

} // namespace xllama
