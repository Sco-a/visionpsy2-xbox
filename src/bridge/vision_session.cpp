// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// xllama::VisionBridge implementation. Built as safe stubs unless the build
// defines XLLAMA_USE_MTMD. mtmd's helper state (and its output embedding
// buffer) is not thread-safe, so every operation takes the same mutex.

#include "xllama/vision_bridge.h"

#include "xllama/platform.h"

#ifdef XLLAMA_USE_MTMD

    #include "llama.h"
    #include "llama_gpu.h"
    #include "mtmd-helper.h"
    #include "mtmd.h"
    #include "sampler_chain.h"
    #include "stb/stb_image.h"
    #include "xllama/ggml_d3d12.h"
    #include "xllama/llama_raii.h"
    #include "xllama/local_knob.h"
    #include "xllama/memory_admission.h"

    #include <algorithm>
    #include <atomic>
    #include <chrono>
    #include <climits>
    #include <cmath>
    #include <cstddef>
    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <mutex>
    #include <optional>
    #include <string>
    #include <string_view>
    #include <unordered_set>
    #include <utility>
    #include <vector>

namespace xllama {

// Defined in session.cpp (XLLAMA_USE_LLAMA). Declared here instead of a shared
// header so the vision TU does not become part of Session's public surface.
std::optional<SessionMemory> estimate_session_memory(const std::string& path,
                                                     const llama_model_params& mparams,
                                                     const llama_context_params& cparams,
                                                     bool weights_resident = false);
MemoryVerdict admit_memory(const std::optional<SessionMemory>& need, int n_ctx);

namespace {

// llama-context.cpp:252 forces n_outputs_max = n_batch for encoder models, so
// the logits reserve scales with the batch. Keep the batch small; the context
// itself is cheap in KV (SmolVLM: ~23 KB/token, LFM2.5-VL: ~12 KB/token) and
// the console budget leaves room for 8192. The model GGUF still caps it.
constexpr int kVisionCtxCap = 8192;
constexpr int kVisionBatchCap = 512;
// Game mode leaves six of the eight cores to the app; ggml livelocks at
// t7/t8 (platform.h), so six is the ceiling for the CPU encoder and the CPU
// fallback nodes. The process reports four through hardware_concurrency(), so
// set it explicitly instead of relying on llama.cpp's min(4, hw) default.
constexpr int kVisionCpuThreads = 6;
// More than any current model's layer count; llama.cpp clamps to n_layer.
constexpr int kVisionAllLayers = 1024;
// A tiny compressed PNG can expand to hundreds of MB of RGB in the decoder.
// LFM2 tiles at 512 px with at most 10 tiles, so 4096 px and 16 MP keep all
// usable detail and bound the RGB buffer to 48 MB before preprocessing.
constexpr std::size_t kVisionImageMaxBytes = 6u * 1024u * 1024u;
constexpr int kVisionImageMaxDim = 4096;
constexpr std::size_t kVisionImageMaxPixels = 16u * 1024u * 1024u;

bool is_png_or_jpeg(const std::vector<std::uint8_t>& bytes) {
    static const std::uint8_t kPng[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    if (bytes.size() >= sizeof(kPng) && std::memcmp(bytes.data(), kPng, sizeof(kPng)) == 0)
        return true;
    return bytes.size() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff;
}

void append_piece(std::string& out, const llama_vocab* vocab, llama_token token, bool special) {
    char small[128];
    int n = llama_token_to_piece(vocab, token, small, sizeof(small) - 1, 0, special);
    if (n > 0) {
        out.append(small, static_cast<size_t>(n));
        return;
    }
    if (n >= 0)
        return;
    std::vector<char> large(static_cast<size_t>(-n));
    n = llama_token_to_piece(vocab, token, large.data(), large.size(), 0, special);
    if (n > 0)
        out.append(large.data(), static_cast<size_t>(n));
}

// One log line must stay on one line: model pieces are arbitrary bytes.
std::string escape_log(std::string_view in, std::size_t max) {
    std::string out;
    out.reserve(std::min(in.size(), max) + 8);
    for (char c : in) {
        if (out.size() >= max) {
            out += "...";
            break;
        }
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '\\' || c == '"') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (u < 0x20 || u == 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", u);
            out += buf;
        } else {
            out += c;
        }
    }
    return out;
}

struct VisionState {
    // Reverse destruction order: sampler, mctx, ctx, pools, model. mctx and ctx
    // hold non-owning pointers into model and into the threadpools.
    GgufCpuThreadpools pools;
    LlamaModelPtr model;
    LlamaContextPtr ctx;
    mtmd::context_ptr mctx;
    LlamaSamplerPtr sampler;
    const llama_vocab* vocab = nullptr;
    int n_ctx = 0;
    std::string gguf_path;
    std::string mmproj_path;

    void reset() noexcept {
        sampler.reset();
        mctx.reset();
        ctx.reset();
        pools.reset();
        model.reset();
        vocab = nullptr;
        n_ctx = 0;
        gguf_path.clear();
        mmproj_path.clear();
    }
};

struct VisionRuntime {
    std::mutex mu;
    std::atomic<bool> ready{false};
    VisionState state;
};

VisionRuntime& runtime() {
    static VisionRuntime r;
    return r;
}

void init_backend_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        install_llama_log();
        mtmd_helper_log_set(llama_bridge_log, nullptr);
        mtmd_log_set(llama_bridge_log, nullptr);
        llama_backend_init();
    });
}

} // namespace

bool vision_available() {
    return runtime().ready.load(std::memory_order_acquire);
}

bool vision_load(const std::string& gguf_path, const std::string& mmproj_path, std::string* error) {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    auto fail = [&](const char* msg) {
        r.ready.store(false, std::memory_order_release);
        r.state.reset();
        if (error)
            *error = msg;
        return false;
    };
    if (gguf_path.empty() || mmproj_path.empty())
        return fail("vision_load needs both a GGUF and an mmproj path");
    if (r.state.model && r.state.ctx && r.state.mctx && r.state.gguf_path == gguf_path &&
        r.state.mmproj_path == mmproj_path) {
        r.ready.store(true, std::memory_order_release);
        return true;
    }
    r.ready.store(false, std::memory_order_release);
    r.state.reset();

    try {
        init_backend_once();
        llama_model_params mp = llama_model_default_params();
        // The LLM goes to D3D12 when registered; apply_gguf_gpu_layers leaves
        // mparams device-free (CPU) elsewhere, including the Linux host.
        // d3d12-vision-cpu.txt forces the vision LLM onto the CPU while the
        // mtmd encoder is CPU anyway; used to isolate backend failures.
        const bool vision_cpu = d3d12_flag_enabled(read_local_text("d3d12-vision-cpu.txt"));
        // The Q8_0 matmul PSOs only exist with f32x; without them a Q8_0 tied
        // embedding in D3D12_Weights would be unreadable by the CPU fallback.
        const bool allow_q8_tied = d3d12_flag_enabled(read_local_text("d3d12-f32x.txt"));
        const int applied = vision_cpu
                                ? 0
                                : apply_gguf_gpu_layers(kVisionAllLayers, mp, gguf_path,
                                                        /*allow_q8_tied_embd=*/allow_q8_tied);
        log_output(std::string("[xllama] vision: llm_gpu=") + (applied > 0 ? "1" : "0") + "\n");
        int n_ctx = gguf_context_length(gguf_path);
        const int model_ctx = n_ctx;
        if (n_ctx <= 0)
            n_ctx = kVisionCtxCap;
        n_ctx = std::min(n_ctx, kVisionCtxCap);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(n_ctx);
        cp.n_batch = static_cast<uint32_t>(std::min(kVisionBatchCap, n_ctx));
        cp.n_ubatch = cp.n_batch;
        cp.n_threads = kVisionCpuThreads;
        cp.n_threads_batch = kVisionCpuThreads;
        apply_gguf_gpu_context(applied, cp, /*outputs_max=*/1);
        log_output(
            std::string("[xllama] vision: ctx=") + std::to_string(n_ctx) +
            " model_ctx=" + std::to_string(model_ctx) + " batch=" + std::to_string(cp.n_batch) +
            " threads=" + std::to_string(cp.n_threads) +
            " threads_batch=" + std::to_string(cp.n_threads_batch) + " f32x=" +
            (d3d12_flag_enabled(read_local_text("d3d12-f32x.txt")) ? "1" : "0") + " flash_attn=" +
            (d3d12_flag_enabled(read_local_text("d3d12-flash-attn.txt")) ? "1" : "0") + "\n");

        // Admission runs before any real allocation (session.cpp:528-563).
        // A failed dry run fails closed: never load outside the console budget.
        const auto need = estimate_session_memory(gguf_path, mp, cp, /*weights_resident=*/false);
        if (!need)
            return fail("cannot size the vision model before load");
        const MemoryVerdict verdict = admit_memory(need, n_ctx);
        if (!verdict.ok)
            return fail(verdict.message.c_str());

        llama_model* raw_model = llama_model_load_from_file(gguf_path.c_str(), mp);
        if (!raw_model)
            return fail("failed to load vision GGUF");
        r.state.model.reset(raw_model);

        llama_context* raw_ctx = llama_init_from_model(r.state.model.get(), cp);
        if (!raw_ctx)
            return fail("failed to create vision context");
        r.state.ctx.reset(raw_ctx);
        r.state.pools.attach(applied, r.state.ctx.get(), static_cast<int>(cp.n_threads),
                             static_cast<int>(cp.n_threads_batch));
        r.state.n_ctx = n_ctx;
        r.state.vocab = llama_model_get_vocab(r.state.model.get());
        if (!r.state.vocab)
            return fail("vision GGUF has no vocabulary");

        mtmd_context_params vp = mtmd_context_params_default();
        // P6: opt-in encoder on the xllama D3D12 backend. The mtmd context
        // needs the device registered before mtmd_init; apply_gguf_gpu_layers
        // does that as a side effect, but the vision CPU knob skips it.
        bool encoder_gpu = d3d12_flag_enabled(read_local_text("d3d12-vision.txt"));
        // The backend's Q8_0/F16 matmul support is tied to d3d12-vision.txt, so
        // the vision LLM can stay on D3D12 while the clip encoder falls back to
        // the CPU for bring-up/comparison.
        if (encoder_gpu && d3d12_flag_enabled(read_local_text("d3d12-vision-encoder-cpu.txt"))) {
            encoder_gpu = false;
            log_output("[xllama] vision: encoder forced to CPU by knob\n");
        }
        if (encoder_gpu && !ggml_d3d12_register()) {
            encoder_gpu = false;
            log_output("[xllama] vision: encoder gpu=1 requested but D3D12 register failed\n");
        }
        vp.use_gpu = encoder_gpu;
        vp.device = nullptr;
        log_output(std::string("[xllama] vision: encoder_gpu=") + (encoder_gpu ? "1" : "0") + "\n");
        vp.print_timings = false;
        vp.warmup = false;
        vp.n_threads = kVisionCpuThreads;
        // The SigLIP encoder keeps the scores (48 MiB/layer) in D3D12_Host
        // unless clip.cpp emits ggml_flash_attn_ext.  The F32 K/V FA shader
        // fuses QK^T, softmax and P·V; opt in until the parity gate passes.
        vp.flash_attn_type = d3d12_flag_enabled(read_local_text("d3d12-vision-fa.txt"))
                                 ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                                 : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    #ifdef _WIN32
        // Parity debugging: clip.cpp dumps the final image embeddings
        // (shape/stats/first 16 values) when this env var is set. The knob
        // keeps it off in production; mtmd_log_set routes the lines to the
        // app log.
        if (d3d12_flag_enabled(read_local_text("d3d12-vision-embd-dump.txt")))
            _putenv_s("MTMD_DEBUG_EMBEDDINGS", "1");
    #endif
        mtmd_context* raw_mctx = mtmd_init_from_file(mmproj_path.c_str(), r.state.model.get(), vp);
        if (!raw_mctx)
            return fail("failed to load mmproj");
        r.state.mctx.reset(raw_mctx);
        if (!mtmd_support_vision(r.state.mctx.get()))
            return fail("mmproj does not support vision input");

        r.state.sampler.reset(llama_sampler_init_greedy());
        if (!r.state.sampler)
            return fail("failed to create vision sampler");
        r.state.gguf_path = gguf_path;
        r.state.mmproj_path = mmproj_path;
    } catch (const std::exception& e) {
        const std::string msg = std::string("vision load failed: ") + e.what();
        log_output("[xllama] vision: " + msg + "\n");
        return fail(msg.c_str());
    } catch (...) {
        return fail("vision load failed (unknown exception)");
    }
    r.ready.store(true, std::memory_order_release);
    return true;
}

bool vision_generate(const VisionRequest& request, VisionResult* result) {
    if (!result)
        return false;
    auto set_err = [&](const char* msg) {
        result->ok = false;
        result->text.clear();
        result->error = msg;
        return false;
    };
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    if (!r.ready.load(std::memory_order_acquire) || !r.state.ctx || !r.state.mctx ||
        !r.state.sampler)
        return set_err("vision model is not loaded");

    try {
        log_output("[xllama] vision: generate begin\n");
        const auto t_begin = std::chrono::steady_clock::now();
        const auto elapsed_ms = [](std::chrono::steady_clock::time_point a,
                                   std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        // Phase stats: take_stats resets the backend counters, so the prefill
        // line covers the encoder + LLM prefill and the decode line the loop.
        const auto log_phase = [&](const char* phase) {
            D3d12PhaseStats stats;
            if (!ggml_d3d12_take_stats(&stats) || stats.calls == 0)
                return;
            log_output(format_d3d12_phase(phase, stats));
            const std::string per = format_d3d12_dispatch_profile(phase, stats.dispatch);
            if (!per.empty())
                log_output(per);
            const std::string layer = format_d3d12_layer_profile(phase, stats.layer);
            if (!layer.empty())
                log_output(layer);
        };
        const char* marker = mtmd_get_marker(r.state.mctx.get());
        if (!marker || !*marker || request.prompt.find(marker) == std::string::npos)
            return set_err("prompt is missing the media marker");
        if (!is_png_or_jpeg(request.image))
            return set_err("image must be PNG or JPEG bytes");
        if (request.image.size() > kVisionImageMaxBytes)
            return set_err("image too large: 6 MiB byte limit");
        // Header-only parse: reject huge dimensions before stb allocates RGB.
        int nx = 0, ny = 0, nc = 0;
        if (!stbi_info_from_memory(request.image.data(), static_cast<int>(request.image.size()),
                                   &nx, &ny, &nc))
            return set_err("invalid image header");
        if (nx <= 0 || ny <= 0 || nx > kVisionImageMaxDim || ny > kVisionImageMaxDim ||
            static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) > kVisionImageMaxPixels)
            return set_err("image too large: max 4096x4096 and 16 MP");
        log_output(std::string("[xllama] vision: image=") + std::to_string(nx) + "x" +
                   std::to_string(ny) + " channels=" + std::to_string(nc) +
                   " bytes=" + std::to_string(request.image.size()) + "\n");

        // mtmd-helper.cpp:404 decodes with stb_image (3 channels) and calls
        // mtmd_bitmap_init(nx, ny, rgb) at line 406; it also sets a SHA-256 id.
        mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        log_output("[xllama] vision: decode image\n");
        auto decoded = mtmd_helper_bitmap_init_from_buf(r.state.mctx.get(), request.image.data(),
                                                        request.image.size(), false, opt);
        if (!decoded.bitmap)
            return set_err("failed to decode image bytes");
        mtmd::bitmap_ptr bitmap(decoded.bitmap);

        mtmd_input_text text{request.prompt.data(), request.prompt.size(), /*add_special=*/true,
                             /*parse_special=*/true};
        const mtmd_bitmap* bitmaps[1] = {bitmap.get()};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (!chunks.ptr)
            return set_err("failed to allocate input chunks");
        log_output("[xllama] vision: prompt=\"" + escape_log(request.prompt, 512) + "\"\n");
        log_output("[xllama] vision: tokenize\n");
        if (mtmd_tokenize(r.state.mctx.get(), chunks.ptr.get(), &text, bitmaps, 1) != 0)
            return set_err("mtmd_tokenize failed");
        // eval_chunks requests logits on the last TEXT chunk only. A trailing
        // image chunk would leave no logits for the first sampled token.
        const size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
        if (n_chunks == 0 || mtmd_input_chunk_get_type(mtmd_input_chunks_get(
                                 chunks.ptr.get(), n_chunks - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT)
            return set_err("prompt must end with text after the media marker");

        const llama_pos need = mtmd_helper_get_n_pos(chunks.ptr.get());
        if (need <= 0 || need >= r.state.n_ctx)
            return set_err("prompt + image exceeds the vision context budget");

        // One image turn per call: a fresh KV, not a persistent chat session.
        llama_memory_clear(llama_get_memory(r.state.ctx.get()), true);
        llama_pos n_past = 0;
        log_output("[xllama] vision: eval chunks\n");
        if (mtmd_helper_eval_chunks(r.state.mctx.get(), r.state.ctx.get(), chunks.ptr.get(), 0, 0,
                                    static_cast<int32_t>(llama_n_batch(r.state.ctx.get())),
                                    /*logits_last=*/true, &n_past) != 0)
            return set_err("failed to evaluate prompt + image");
        const auto t_prefill = std::chrono::steady_clock::now();
        {
            const double ms = elapsed_ms(t_begin, t_prefill);
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] vision: prefill tokens=%d ms=%.0f tok_s=%.2f\n",
                          static_cast<int>(n_past), ms,
                          ms > 0.0 ? static_cast<double>(n_past) * 1000.0 / ms : 0.0);
            log_output(msg);
        }
        log_phase("vision_prefill");

        const int budget =
            std::max(1, std::min(request.max_tokens, r.state.n_ctx - static_cast<int>(n_past)));
        std::string out;
        llama_batch batch = llama_batch_init(1, 0, 1);
        if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
            llama_batch_free(batch);
            return set_err("failed to allocate vision decode batch");
        }
        const bool trace = d3d12_flag_enabled(read_local_text("d3d12-vision-oplog.txt"));
        const int n_vocab = llama_vocab_n_tokens(r.state.vocab);
        // reasoning_effort: resolve the template's delimiters to single token
        // ids, exactly as Session::generate does. Anything else leaves the cap
        // off (the reply still splits on text).
        llama_token reasoning_open = -1;
        llama_token reasoning_close = -1;
        if (request.reasoning_budget > 0 && !request.reasoning_open_tag.empty() &&
            !request.reasoning_close_tag.empty()) {
            const auto one = [&](const std::string& text) -> llama_token {
                llama_token id = -1;
                if (llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                   &id, 1, false, true) != 1)
                    return -1;
                return id;
            };
            reasoning_open = one(request.reasoning_open_tag);
            reasoning_close = one(request.reasoning_close_tag);
            if (reasoning_open < 0 || reasoning_close < 0) {
                log_output(
                    "[xllama] vision: reasoning delimiters are not single tokens; cap off\n");
                reasoning_open = -1;
                reasoning_close = -1;
            }
        }
        // The tool template's grammar (ADR 0005), built as llama-server does:
        // lazy with its trigger, or full from the first token. The reasoning
        // cap stays off with a grammar: a forced closer could violate it.
        LlamaSamplerPtr grammar(make_grammar_sampler(r.state.vocab, request.grammar));
        if (!request.grammar.empty()) {
            if (!grammar)
                return set_err("tool grammar did not parse");
            if (!request.grammar.lazy &&
                !prefill_grammar(grammar.get(), r.state.vocab, request.grammar.generation_prompt))
                return set_err("tool grammar rejected the generation prompt");
        }
        const bool reasoning_cap =
            !grammar && request.reasoning_budget > 0 && reasoning_open >= 0 && reasoning_close >= 0;
        // Special tokens the template emits as text (the reasoning delimiters
        // and the tool markers) must reach the splitter/parser, not vanish.
        std::unordered_set<llama_token> preserved;
        for (const std::string& text : request.preserved_tokens) {
            llama_token id = 0;
            if (llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()), &id,
                               1, false, true) == 1)
                preserved.insert(id);
        }
        // One token through the chain, checked against the grammar on rejection
        // exactly as decode_loop's sample_with_grammar does.
        std::vector<llama_token_data> grammar_cur(static_cast<size_t>(n_vocab > 0 ? n_vocab : 0));
        const auto sample_grammar = [&]() -> llama_token {
            auto fill = [&] {
                const float* logits = llama_get_logits_ith(r.state.ctx.get(), -1);
                for (llama_token i = 0; i < n_vocab; ++i)
                    grammar_cur[static_cast<size_t>(i)] = llama_token_data{i, logits[i], 0.0f};
                return llama_token_data_array{grammar_cur.data(), grammar_cur.size(), -1, false};
            };
            llama_token_data_array all = fill();
            llama_sampler_apply(r.state.sampler.get(), &all);
            llama_token id = all.data[all.selected].id;
            llama_token_data one_data{id, 1.0f, 0.0f};
            llama_token_data_array one{&one_data, 1, -1, false};
            llama_sampler_apply(grammar.get(), &one);
            if (one.data[0].logit == -INFINITY) {
                all = fill();
                llama_sampler_apply(grammar.get(), &all);
                llama_sampler_apply(r.state.sampler.get(), &all);
                id = all.data[all.selected].id;
            }
            llama_sampler_accept(grammar.get(), id);
            llama_sampler_accept(r.state.sampler.get(), id);
            return id;
        };
        // The template's generation prompt ends at [/INST]: the model emits
        // its own opener, so the budget starts outside the block.
        bool in_reasoning = false;
        int reasoning_tokens = 0;
        log_output("[xllama] vision: sample\n");
        const int n_prompt = static_cast<int>(n_past);
        std::chrono::steady_clock::time_point t_first{};
        int n_out = 0;
        bool aborted = false;
        for (int i = 0; i < budget; ++i) {
            if (request.abort_flag && request.abort_flag->load()) {
                aborted = true;
                break;
            }
            const bool force_close =
                reasoning_cap && in_reasoning && reasoning_tokens >= request.reasoning_budget;
            llama_token tok;
            if (force_close) {
                tok = reasoning_close;
                llama_sampler_accept(r.state.sampler.get(), tok);
            } else if (grammar) {
                tok = sample_grammar();
            } else {
                tok = llama_sampler_sample(r.state.sampler.get(), r.state.ctx.get(), -1);
                llama_sampler_accept(r.state.sampler.get(), tok);
            }
            if (llama_vocab_is_eog(r.state.vocab, tok))
                break;
            std::string piece;
            append_piece(piece, r.state.vocab, tok, preserved.count(tok) > 0);
            out += piece;
            if (request.on_token)
                request.on_token(piece);
            if (reasoning_cap) {
                if (tok == reasoning_open) {
                    if (!in_reasoning) {
                        in_reasoning = true;
                        reasoning_tokens = 0;
                    }
                } else if (tok == reasoning_close) {
                    in_reasoning = false;
                } else if (in_reasoning) {
                    ++reasoning_tokens;
                }
            }
            if (n_out == 0) {
                t_first = std::chrono::steady_clock::now();
                const double ttft = elapsed_ms(t_begin, t_first);
                char msg[192];
                const float* logits = llama_get_logits_ith(r.state.ctx.get(), -1);
                if (logits && n_vocab > 0 && tok >= 0 && tok < n_vocab) {
                    int argmax = 0;
                    float best = logits[0];
                    for (int v = 1; v < n_vocab; ++v)
                        if (logits[v] > best) {
                            best = logits[v];
                            argmax = v;
                        }
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] vision: ttft_ms=%.0f first token=%d logit=%.3f "
                                  "argmax=%d argmax_logit=%.3f\n",
                                  ttft, tok, logits[tok], argmax, best);
                } else {
                    std::snprintf(msg, sizeof(msg),
                                  "[xllama] vision: ttft_ms=%.0f first token=%d (no logits)\n",
                                  ttft, tok);
                }
                log_output(msg);
            }
            ++n_out;
            if (trace) {
                char msg[192];
                const std::string shown = escape_log(piece, 40);
                std::snprintf(msg, sizeof(msg), "[xllama] vision: token[%d] id=%d piece=\"%s\"\n",
                              i, tok, shown.c_str());
                log_output(msg);
            }
            if (i + 1 == budget)
                break;
            // llama_batch_get_one leaves pos/logits null; this loop needs both.
            batch.n_tokens = 1;
            batch.token[0] = tok;
            batch.pos[0] = n_past++;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            log_output("[xllama] vision: decode token=" + std::to_string(tok) + "\n");
            const auto t_dec = std::chrono::steady_clock::now();
            if (llama_decode(r.state.ctx.get(), batch) != 0) {
                llama_batch_free(batch);
                return set_err("vision decode failed");
            }
            if (trace) {
                char msg[128];
                std::snprintf(msg, sizeof(msg), "[xllama] vision: decoded token=%d ms=%.1f\n", tok,
                              elapsed_ms(t_dec, std::chrono::steady_clock::now()));
                log_output(msg);
            }
        }
        llama_batch_free(batch);
        log_phase("vision_decode");
        {
            const auto t_end = std::chrono::steady_clock::now();
            const double ms = n_out > 1 ? elapsed_ms(t_first, t_end) : 0.0;
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] vision: decode tokens=%d ms=%.0f tok_s=%.2f%s\n", n_out, ms,
                          ms > 0.0 ? static_cast<double>(n_out - 1) * 1000.0 / ms : 0.0,
                          aborted ? " aborted=1" : "");
            log_output(msg);
        }
        {
            const std::string shown = escape_log(out, 240);
            log_output("[xllama] vision: text=\"" + shown + "\"\n");
        }
        result->text = std::move(out);
        result->error.clear();
        result->n_prompt = n_prompt;
        result->n_generated = n_out;
        result->hit_limit = n_out >= budget;
        result->ok = true;
        return true;
    } catch (const std::exception& e) {
        result->ok = false;
        result->text.clear();
        result->error = std::string("vision generation failed: ") + e.what();
        log_output("[xllama] vision: " + result->error + "\n");
        return false;
    } catch (...) {
        return set_err("vision generation failed (unknown exception)");
    }
}

const void* vision_llama_model() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.ready.load(std::memory_order_acquire) && r.state.model ? r.state.model.get() : nullptr;
}

int vision_context_size() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    return r.ready.load(std::memory_order_acquire) ? r.state.n_ctx : 0;
}

int vision_count_tokens(const std::string& text) {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    if (!r.ready.load(std::memory_order_acquire) || !r.state.vocab)
        return 0;
    const int32_t n = llama_tokenize(r.state.vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                     nullptr, 0, true, true);
    return n < 0 ? -n : n;
}

void vision_unload() {
    VisionRuntime& r = runtime();
    std::lock_guard<std::mutex> lock(r.mu);
    r.ready.store(false, std::memory_order_release);
    r.state.reset();
}

} // namespace xllama

#else // !XLLAMA_USE_MTMD

namespace xllama {

bool vision_available() {
    return false;
}

bool vision_load(const std::string&, const std::string&, std::string* error) {
    if (error)
        *error = "vision support is not compiled in (XLLAMA_USE_MTMD is undefined)";
    return false;
}

bool vision_generate(const VisionRequest&, VisionResult* result) {
    if (result) {
        result->ok = false;
        result->error = "vision support is not compiled in (XLLAMA_USE_MTMD is undefined)";
    }
    return false;
}

const void* vision_llama_model() {
    return nullptr;
}

int vision_context_size() {
    return 0;
}

int vision_count_tokens(const std::string&) {
    return 0;
}

void vision_unload() {}

} // namespace xllama

#endif
