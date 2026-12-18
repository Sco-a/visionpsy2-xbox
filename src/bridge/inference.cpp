// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/inference.h"
#include "xllama/chat_prompt.h"
#include "xllama/logit_dump.h"
#include "xllama/path_utils.h"
#include "xllama/platform.h"
#include "xllama/prompt_budget.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

// Backend availability — mirrors src/bridge/session.cpp. See the note there.
// llama.cpp is the only inference backend of this fork.
#if !defined(XLLAMA_USE_LLAMA)
    #define XLLAMA_USE_LLAMA 1
#endif

namespace xllama {
namespace detail {
#ifdef XLLAMA_USE_LLAMA
InferenceResult run_inference_llama(const InferenceParams& params);
#endif
} // namespace detail
} // namespace xllama

// ---------------------------------------------------------------------------
// ONNX Runtime GenAI path (UWP + DirectML GPU)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// llama.cpp path (Linux / CLI + UWP llamacpp/unified)
// ---------------------------------------------------------------------------
#ifdef XLLAMA_USE_LLAMA

    #include "llama.h"

    #include "decode_loop.h"
    #include "draft_spec.h" // opt-in draft-model speculative decoding
    #include "llama_gpu.h"
    #include "memory_estimate.h" // no_alloc dry run + admission
    #include "sampler_chain.h"   // shared sampler chain (#125); needs llama.h
    #include "xllama/llama_raii.h"
    #include "xllama/tensor_capture.h"

    #include <memory>
    #include <vector>

namespace xllama {
namespace detail {

namespace {

// #420: opt-in eval callback state. Active only during the prompt prefill so
// the records describe exactly the graph whose last-token logits are dumped.
struct TensorCaptureState {
    std::unique_ptr<TensorCaptureWriter> writer;
    bool active = false;
    std::vector<float> f32;
    std::vector<uint8_t> raw;
    // ADR 0010 part 1: the operand most recently written, so the Q, K and V
    // products of one layer share a single copy of their common input.
    const ggml_tensor* last_input = nullptr;
    int last_input_eval = -1;
    std::string last_input_file;
};

// Copies the whole of a contiguous f32/f16 tensor into st.f32.
bool tensor_capture_read_all(TensorCaptureState& st, const ggml_tensor* t, uint64_t values) {
    st.f32.resize(static_cast<size_t>(values));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, st.f32.data(), 0, static_cast<size_t>(values) * sizeof(float));
        return true;
    }
    st.raw.resize(static_cast<size_t>(values) * sizeof(ggml_fp16_t));
    ggml_backend_tensor_get(t, st.raw.data(), 0, st.raw.size());
    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(st.raw.data()), st.f32.data(),
                          static_cast<int64_t>(values));
    return true;
}

bool tensor_capture_is_weight_matmul(const ggml_tensor* t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
           tensor_capture_is_weight_name(tensor_capture_base_name(t->src[0]->name));
}

// Records one weight MUL_MAT with its activation operand, or a skip entry
// (which scripts/control-parity.py treats as a failed capture).
void tensor_capture_matmul(TensorCaptureState& st, const ggml_tensor* t, int eval) {
    TensorCaptureWriter& w = *st.writer;
    const ggml_tensor* in = t->src[1];
    const std::string weight = tensor_capture_base_name(t->src[0]->name);
    const std::string wtype = ggml_type_name(t->src[0]->type);
    const int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    const int64_t ine[4] = {in->ne[0], in->ne[1], in->ne[2], in->ne[3]};
    const auto usable = [](const ggml_tensor* x) {
        return (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) && ggml_is_contiguous(x);
    };
    if (!usable(t) || !usable(in)) {
        w.skip(weight, "MUL_MAT", wtype, ne, "matmul operand not a contiguous float tensor");
        return;
    }
    const uint64_t out_values = tensor_capture_total(ne);
    const uint64_t in_values = tensor_capture_total(ine);
    const bool reuse = st.last_input == in && st.last_input_eval == eval;
    if (out_values == 0 || in_values == 0 || !w.fits(out_values + (reuse ? 0 : in_values))) {
        w.skip(weight, "MUL_MAT", wtype, ne,
               out_values == 0 || in_values == 0 ? "empty" : "budget exhausted");
        return;
    }
    if (!reuse) {
        tensor_capture_read_all(st, in, in_values);
        if (!w.write_input(st.f32.data(), in_values, st.last_input_file))
            return;
        st.last_input = in;
        st.last_input_eval = eval;
    }
    tensor_capture_read_all(st, t, out_values);
    w.write_matmul(weight, wtype, ne, st.f32.data(), out_values, st.last_input_file, ine);
}

bool tensor_capture_eval(ggml_tensor* t, bool ask, void* user_data) {
    auto* st = static_cast<TensorCaptureState*>(user_data);
    if (!st || !st->active || !st->writer || st->writer->failed())
        return ask ? false : true;
    const TensorCaptureSpec& spec = st->writer->spec();
    const bool matched = tensor_capture_matches(spec, t->name);
    const bool matmul = st->writer->matmul_open() && tensor_capture_is_weight_matmul(t);
    const bool stop = st->writer->matmul_open() && spec.matmul_stop == t->name;
    if (!matched && !matmul && !stop)
        return ask ? false : true;
    if (ask)
        return true;
    if (matmul)
        tensor_capture_matmul(*st, t, st->writer->eval());
    st->writer->note_node(t->name);
    if (!matched)
        return true;

    const int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    const std::string op = ggml_op_desc(t);
    const std::string type = ggml_type_name(t->type);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        st->writer->skip(t->name, op, type, ne, "unsupported type");
        return true;
    }
    if (!ggml_is_contiguous(t)) {
        st->writer->skip(t->name, op, type, ne, "non-contiguous");
        return true;
    }
    const uint64_t total = tensor_capture_total(ne);
    const uint64_t values = tensor_capture_values(st->writer->spec(), ne);
    if (values == 0 || !st->writer->fits(values)) {
        st->writer->skip(t->name, op, type, ne, values == 0 ? "empty" : "budget exhausted");
        return true;
    }
    const size_t esize = ggml_type_size(t->type);
    const size_t offset = static_cast<size_t>(total - values) * esize;
    st->f32.resize(static_cast<size_t>(values));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, st->f32.data(), offset, static_cast<size_t>(values) * esize);
    } else {
        st->raw.resize(static_cast<size_t>(values) * esize);
        ggml_backend_tensor_get(t, st->raw.data(), offset, st->raw.size());
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(st->raw.data()), st->f32.data(),
                              static_cast<int64_t>(values));
    }
    st->writer->write(t->name, op, type, ne, st->f32.data(), values);
    return true;
}

// Prefill for a capture run: one llama_decode per physical ubatch, so each
// graph evaluation is delimited explicitly (graph node names are not unique;
// Qcur-N, for instance, names several nodes). The batches reproduce the split
// a single llama_decode performs internally: consecutive n_ubatch slices from
// position 0 of sequence 0, with an output only for the final prompt token.
bool prefill_capture_ubatches(llama_context* ctx, const llama_token* tokens, int n_tokens,
                              TensorCaptureWriter& writer, InferenceWatchdog* wd, int& decode_rc) {
    const int n_ubatch = std::max(1, static_cast<int>(llama_n_ubatch(ctx)));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    bool ok = true;
    for (int off = 0; ok && off < n_tokens; off += n_ubatch) {
        if (wd && wd->aborted()) {
            ok = false;
            break;
        }
        const int chunk = std::min(n_ubatch, n_tokens - off);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (off + i == n_tokens - 1) ? 1 : 0;
        }
        writer.begin_eval();
        decode_rc = llama_decode(ctx, batch);
        ok = decode_rc == 0;
        if (ok && wd)
            wd->note_prefill_chunk(off + chunk);
    }
    llama_batch_free(batch);
    return ok;
}

// Prefill for a per-position logit dump (ADR 0010 part 2): the same explicit
// ubatch split as a capture run, with an output requested at every kept
// position. Each kept row is appended to `out` straight after its ubatch.
bool prefill_dump_positions(llama_context* ctx, const llama_token* tokens, int n_tokens, int stride,
                            LogitPositionsWriter& out, InferenceWatchdog* wd, int& decode_rc) {
    const int n_ubatch = std::max(1, static_cast<int>(llama_n_ubatch(ctx)));
    llama_batch batch = llama_batch_init(n_ubatch, 0, 1);
    bool ok = true;
    for (int off = 0; ok && off < n_tokens; off += n_ubatch) {
        if (wd && wd->aborted()) {
            ok = false;
            break;
        }
        const int chunk = std::min(n_ubatch, n_tokens - off);
        batch.n_tokens = chunk;
        for (int i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[off + i];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = logit_dump_keeps(off + i, n_tokens, stride) ? 1 : 0;
        }
        decode_rc = llama_decode(ctx, batch);
        ok = decode_rc == 0;
        for (int i = 0; ok && i < chunk; ++i)
            if (batch.logits[i])
                ok = out.append(off + i, llama_get_logits_ith(ctx, i));
        if (ok && wd)
            wd->note_prefill_chunk(off + chunk);
    }
    llama_batch_free(batch);
    return ok;
}

} // namespace

InferenceResult run_inference_llama(const InferenceParams& params) {
    InferenceResult res;

    // Catalogue GGUF entries resolve to the model DIRECTORY; llama loads a file.
    std::string lora_base;
    if (!params.lora_path.empty())
        lora_base = std::filesystem::path(params.lora_path).filename().string();
    const std::string abs_model_path =
        first_gguf_in_dir(resolve_model_path(params.model_path), lora_base);
    if (abs_model_path.empty()) {
        res.error_msg = "no .gguf file in model dir: " + resolve_model_path(params.model_path);
        log_output("[xllama] " + res.error_msg + "\n");
        if (params.on_status)
            params.on_status("error: " + res.error_msg);
        return res;
    }

    llama_model_params mparams = llama_model_default_params();
    const int gpu_layers = apply_gguf_gpu_layers(params.n_gpu_layers, mparams, abs_model_path);
    res.gpu_layers = gpu_layers;

    if (params.on_status)
        params.on_status("loading model");

    install_llama_log();
    // Upstream t_load_ms is revised after the first evaluation and can include
    // prefill. Time the same boundary as the ORT path: model creation itself.
    const auto load_start = std::chrono::steady_clock::now();
    llama_model* raw_model = llama_model_load_from_file(abs_model_path.c_str(), mparams);
    res.t_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
            .count();
    log_gguf_ws("after model load");
    if (!raw_model) {
        res.error_msg = "failed to load model: " + abs_model_path;
        log_output("[xllama] " + res.error_msg + "\n");
        if (params.on_status)
            params.on_status("error: " + res.error_msg);
        return res;
    }
    LlamaModelPtr model(raw_model);
    log_output("[xllama] model loaded\n");
    if (gpu_layers > 0) {
        const GpuMemInfo gpu = gpu_mem_info();
        if (gpu.available) {
            res.gpu_mem_mb = gpu.current_mb;
            res.gpu_budget_mb = gpu.budget_mb;
            log_output("[xllama] gpu-mem post-load: current=" + std::to_string(gpu.current_mb) +
                       "MB budget=" + std::to_string(gpu.budget_mb) + "MB\n");
        }
    }

    LlamaAdapterLoraPtr adapter;
    if (!params.lora_path.empty()) {
        llama_adapter_lora* raw_ad = llama_adapter_lora_init(model.get(), params.lora_path.c_str());
        if (!raw_ad) {
            res.error_msg = "failed to load LoRA adapter: " + params.lora_path;
            log_output("[xllama] " + res.error_msg + "\n");
            if (params.on_status)
                params.on_status("error: " + res.error_msg);
            return res;
        }
        adapter.reset(raw_ad);
        log_output("[xllama] LoRA adapter loaded (runtime)\n");
    }

    if (params.on_status)
        params.on_status("decoding");

    const int n_threads = params.n_threads > 0 ? params.n_threads : detect_threads_llama();

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(params.n_ctx);
    cparams.n_threads = n_threads;
    // Prefill runs on n_threads_batch (default 4, independent of n_threads) —
    // see LlamaSession::generate and #168.
    cparams.n_threads_batch = n_threads;
    if (params.n_batch > 0)
        cparams.n_batch = static_cast<uint32_t>(params.n_batch);
    if (params.n_ubatch > 0) {
        cparams.n_ubatch = static_cast<uint32_t>(params.n_ubatch);
    } else if (gpu_layers > 0) {
        // Same visible column count as the Session path (#172): 512 physical
        // tokens per matmul. llama.cpp clamps it to n_batch when smaller.
        cparams.n_ubatch = 512;
    }
    uint32_t outputs_max =
        gguf_gpu_outputs_max(false, params.prompt_lookup || !params.draft_model_path.empty());
    if (params.dump_logits_stride > 0 && !params.dump_logits_path.empty()) {
        // A per-position dump asks for many logits rows per ubatch; the GPU
        // path's one-row reserve would make llama.cpp assert on the first one.
        const int rows = logit_dump_rows_per_ubatch(static_cast<int>(cparams.n_ubatch),
                                                    params.dump_logits_stride);
        outputs_max = std::max(outputs_max, static_cast<uint32_t>(rows));
    }
    apply_gguf_gpu_context(gpu_layers, cparams, outputs_max);
    // #420: intermediate tensor capture. Off unless both a directory and a
    // spec are given; a bad spec or directory fails the run instead of
    // silently producing an empty capture.
    TensorCaptureState capture;
    if (!params.tensor_capture_dir.empty() || !params.tensor_capture_spec.empty()) {
        TensorCaptureSpec spec;
        std::string err;
        if (params.tensor_capture_dir.empty() || params.tensor_capture_spec.empty())
            err = "tensor capture needs both a directory and a spec";
        else if (parse_tensor_capture_spec(params.tensor_capture_spec, spec, err)) {
            std::error_code ec;
            std::filesystem::create_directories(params.tensor_capture_dir, ec);
            if (ec || !std::filesystem::is_directory(params.tensor_capture_dir))
                err = "tensor capture directory unavailable: " + params.tensor_capture_dir;
        }
        if (!err.empty()) {
            res.error_msg = err;
            log_output("[xllama] " + err + "\n");
            return res;
        }
        capture.writer = std::make_unique<TensorCaptureWriter>(params.tensor_capture_dir, spec);
        cparams.cb_eval = tensor_capture_eval;
        cparams.cb_eval_user_data = &capture;
        log_output("[xllama] tensor capture: dir=" + params.tensor_capture_dir +
                   " spec=" + params.tensor_capture_spec + "\n");
    }
    if (params.n_batch > 0 || params.n_ubatch > 0)
        log_output("[xllama] prefill batch override: n_batch=" + std::to_string(cparams.n_batch) +
                   " n_ubatch=" + std::to_string(cparams.n_ubatch) + "\n");
    if (params.flash_attn == 0 || params.flash_attn == 1) {
        cparams.flash_attn_type =
            params.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        log_output(std::string("[xllama] flash attention: ") + (params.flash_attn ? "on" : "off") +
                   " (#582)\n");
    }
    const llama_flash_attn_type fa_requested = cparams.flash_attn_type;
    if (params.kv_q8) {
        // #171: q8_0 KV needs flash attention (quantized V throws without it);
        // mirror LlamaSession — force FA, fall back below if the arch refuses.
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        log_output("[xllama] KV cache: q8_0 + flash attention (#171)\n");
    }

    GgufCpuThreadpools cpu_pools; // outlives ctx below (llama_gpu.h)
    llama_context* raw_ctx = llama_init_from_model(model.get(), cparams);
    if (!raw_ctx && params.kv_q8) {
        log_output("[xllama] q8_0 KV context failed — falling back to default cache types\n");
        cparams.type_k = llama_context_default_params().type_k;
        cparams.type_v = llama_context_default_params().type_v;
        cparams.flash_attn_type = fa_requested;
        raw_ctx = llama_init_from_model(model.get(), cparams);
    }
    if (!raw_ctx) {
        res.error_msg = "failed to create context";
        log_output("[xllama] failed to create context\n");
        return res;
    }
    LlamaContextPtr ctx(raw_ctx);
    log_gguf_ws("after context");
    {
        char cb[160];
        snprintf(cb, sizeof(cb), "[xllama] prefill batch n_batch=%u n_ubatch=%u columns\n",
                 llama_n_batch(ctx.get()), llama_n_ubatch(ctx.get()));
        log_output(cb);
    }
    cpu_pools.attach(gpu_layers, ctx.get(), static_cast<int>(cparams.n_threads),
                     static_cast<int>(cparams.n_threads_batch));

    if (adapter) {
        llama_adapter_lora* arr[1] = {adapter.get()};
        float scales[1] = {params.lora_scale};
        if (llama_set_adapters_lora(ctx.get(), arr, 1, scales) != 0) {
            res.error_msg = "llama_set_adapters_lora failed";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }

    const llama_vocab* vocab = llama_model_get_vocab(model.get());

    // Opt-in draft model (draft-model.txt / --draft-model): a second, smaller
    // model with the same vocabulary drafts tokens this context verifies in
    // one batch. It runs on the CPU, so its whole charge is host memory; the
    // admission sees the main model already in the working set and refuses
    // the pair when it does not fit.
    LlamaModelPtr draft_model;
    LlamaContextPtr draft_ctx;
    int draft_k = 0;
    if (!params.draft_model_path.empty()) {
        std::string derr;
        const std::optional<DraftSpecPlan> dplan =
            plan_draft_spec(params.draft_model_path, static_cast<int>(cparams.n_ctx), n_threads,
                            params.draft_max, &derr);
        if (!dplan) {
            res.error_msg = derr;
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
        const std::optional<SessionMemory> dneed =
            estimate_session_memory(dplan->path, dplan->mparams, dplan->cparams);
        const MemoryVerdict dav = admit_memory(dneed, dplan->n_ctx);
        if (!dneed || !dav.ok) {
            res.error_msg = dneed ? dav.message
                                  : std::string(kMemoryRefusalPrefix) +
                                        "cannot size the draft model: " + dplan->id;
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
        if (!load_draft_spec(*dplan, vocab, &draft_model, &draft_ctx, &derr)) {
            res.error_msg = derr;
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
        draft_k = dplan->k;
    }

    // parse_special only for --chat: there the prompt is a rendered template
    // whose markers must map to the model's special ids (see session.cpp). A raw
    // -p prompt keeps them as text so user input can't smuggle special tokens.
    const bool parse_special = params.chat_template;
    int32_t n_tokens =
        llama_tokenize(vocab, params.prompt.c_str(), static_cast<int32_t>(params.prompt.size()),
                       nullptr, 0, true, parse_special);
    if (n_tokens == INT32_MIN) {
        res.error_msg = "tokenization overflow";
        log_output("[xllama] tokenization overflow\n");
        return res;
    }
    // Size query with a null buffer returns the NEGATED required token count
    // (llama.h: "Returns a negative number on failure - the number of tokens
    // that would have been returned"). Negative here is the expected answer,
    // not an error.
    n_tokens = -n_tokens;

    std::vector<llama_token> tokens(static_cast<size_t>(n_tokens));
    n_tokens =
        llama_tokenize(vocab, params.prompt.c_str(), static_cast<int32_t>(params.prompt.size()),
                       tokens.data(), n_tokens, true, parse_special);
    if (n_tokens < 0) {
        res.error_msg = "tokenization failed";
        log_output("[xllama] tokenization failed\n");
        return res;
    }
    tokens.resize(static_cast<size_t>(n_tokens));

    log_output(("[xllama] prompt tokens: " + std::to_string(tokens.size()) + "\n").c_str());
    const auto t_prompt0 = std::chrono::steady_clock::now();
    // Prefill chunking and the context guard live in decode_loop.h — see there
    // for why an oversized logical batch aborts rather than erroring.
    const int n_prompt_tokens = static_cast<int>(tokens.size());
    const int n_ctx_active = static_cast<int>(llama_n_ctx(ctx.get()));
    if (n_prompt_tokens + 1 > n_ctx_active) {
        res.error_msg = context_overflow_message(n_prompt_tokens, n_ctx_active);
        log_output(("[xllama] " + res.error_msg + "\n").c_str());
        return res;
    }
    InferenceWatchdog wd(params.progress(), params.abort_flag);
    // #421: bracket the backend counters by phase. Only a GPU-layer run
    // touches the D3D12 device; a CPU run reports nothing rather than zeros.
    D3d12PhaseStats d3d12_phase;
    if (gpu_layers > 0)
        ggml_d3d12_take_stats(nullptr);
    std::unique_ptr<LogitPositionsWriter> positions;
    if (params.dump_logits_stride > 0 && !params.dump_logits_path.empty()) {
        if (capture.writer) {
            res.error_msg = "a per-position logit dump cannot be combined with tensor capture";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
        positions = std::make_unique<LogitPositionsWriter>(params.dump_logits_path,
                                                           llama_vocab_n_tokens(vocab));
    }
    wd.enter_prefill(n_prompt_tokens);
    capture.active = static_cast<bool>(capture.writer);
    int prefill_rc = 0;
    bool prefill_ok = false;
    if (capture.writer)
        prefill_ok = prefill_capture_ubatches(ctx.get(), tokens.data(), n_prompt_tokens,
                                              *capture.writer, &wd, prefill_rc);
    else if (positions)
        prefill_ok = prefill_dump_positions(ctx.get(), tokens.data(), n_prompt_tokens,
                                            params.dump_logits_stride, *positions, &wd, prefill_rc);
    else
        prefill_ok =
            prefill_chunked(ctx.get(), tokens.data(), n_prompt_tokens, &wd, 0, &prefill_rc);
    capture.active = false;
    if (positions) {
        const bool written =
            prefill_ok && positions->finish(abs_model_path, params.prompt, "llama.cpp",
                                            params.dump_logits_stride, n_prompt_tokens);
        log_output("[xllama] logit positions: " + std::to_string(positions->positions()) +
                   " stride=" + std::to_string(params.dump_logits_stride) +
                   (written ? "" : " FAILED") + "\n");
        if (prefill_ok && !written) {
            res.error_msg = "per-position logit dump failed";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }
    if (capture.writer) {
        log_output("[xllama] tensor capture: records=" + std::to_string(capture.writer->records()) +
                   " skipped=" + std::to_string(capture.writer->skipped()) +
                   " bytes=" + std::to_string(capture.writer->bytes_written()) +
                   (capture.writer->failed() ? " FAILED" : "") + "\n");
        if (prefill_ok && (capture.writer->failed() || capture.writer->records() == 0)) {
            res.error_msg = capture.writer->failed() ? "tensor capture write failed"
                                                     : "tensor capture matched no tensor";
            log_output("[xllama] " + res.error_msg + "\n");
            return res;
        }
    }
    if (!prefill_ok) {
        fail_prefill(res, prefill_rc, wd);
        log_output(("[xllama] " + res.error_msg + "\n").c_str());
        return res;
    }
    // Draft model: mirror the prompt once, charged to the prompt phase (this
    // runs before prompt_ms is read). False = no drafts this run; the
    // generation itself is unaffected.
    bool draft_ready = false;
    if (draft_ctx) {
        const bool fits = static_cast<int>(tokens.size()) + draft_k <
                          static_cast<int>(llama_n_ctx(draft_ctx.get()));
        if (fits) {
            llama_memory_clear(llama_get_memory(draft_ctx.get()), true);
            draft_ready = prefill_chunked(draft_ctx.get(), tokens.data(),
                                          static_cast<int>(tokens.size()), nullptr);
        }
        if (!draft_ready)
            log_output("[xllama] draft spec: prime failed, drafts off this run\n");
    }
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prompt0)
            .count();
    wd.prefill_done(n_prompt_tokens, prompt_ms);
    if (gpu_layers > 0 && ggml_d3d12_take_stats(&d3d12_phase)) {
        log_output(format_d3d12_phase("prefill", d3d12_phase));
        const std::string per = format_d3d12_dispatch_profile("prefill", d3d12_phase.dispatch);
        if (!per.empty())
            log_output(per);
        if (!d3d12_phase.layer.empty())
            log_output(format_d3d12_layer_profile("prefill", d3d12_phase.layer));
    }

    // Logit-parity dump: capture the last prefill-token logits (one deterministic
    // forward pass, no autoregressive drift) before any sampling touches them.
    if (!params.dump_logits_path.empty()) {
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const float* logits = llama_get_logits_ith(ctx.get(), -1);
        if (logits) {
            // Detokenize argmax so the sidecar can catch tokenizer/vocab misalignment.
            int top1_id = 0;
            float top1_val = logits[0];
            for (int i = 1; i < n_vocab; ++i)
                if (logits[i] > top1_val) {
                    top1_val = logits[i];
                    top1_id = i;
                }
            char pbuf[256] = {};
            int plen = llama_token_to_piece(vocab, top1_id, pbuf, sizeof(pbuf) - 1, 0, false);
            std::string top1_piece = plen > 0 ? std::string(pbuf, static_cast<size_t>(plen)) : "";
            if (write_logit_dump(params.dump_logits_path, logits, n_vocab, abs_model_path,
                                 params.prompt, "llama.cpp", params.greedy, top1_piece))
                log_output("[xllama] logits dumped to " + params.dump_logits_path + "\n");
            else
                log_output("[xllama] WARN: logit dump failed: " + params.dump_logits_path + "\n");
        }
    }

    const llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    LlamaSamplerPtr sampler(llama_sampler_chain_init(sparams));
    // Shared with Session — see src/bridge/sampler_chain.h. Before #125 this
    // path built temp -> dist and nothing else: no top_k, no top_p, no
    // repetition penalty, so a CLI run could not reproduce a GUI generation
    // even given identical flags. Greedy (including temperature 0) is handled
    // inside the builder.
    add_sampler_stages(sampler.get(), params.sampling(), vocab);

    const auto t_gen0 = std::chrono::steady_clock::now();
    DecodeLoopParams dlp;
    dlp.ctx = ctx.get();
    dlp.sampler = sampler.get();
    dlp.vocab = vocab;
    dlp.n_predict = params.n_predict;
    dlp.stop_sequences = &params.stop_sequences;
    dlp.abort_flag = params.abort_flag;
    dlp.on_token = params.on_token;
    dlp.echo_stdout = params.echo_stdout;
    dlp.decode_start = t_gen0;
    dlp.prompt_lookup = params.prompt_lookup;
    if (params.prompt_lookup)
        dlp.spec_k = kGgufSpecDraftK; // one tiled-GEMM verify per weight read
    dlp.ignore_eog = params.ignore_eog;
    // Greedy is what makes draft verification exact; prompt lookup already uses
    // the chain directly. This only enables the draft gate (and the GPU argmax
    // fast path where the backend exports one).
    dlp.greedy = params.sampling().is_greedy();
    dlp.draft_ctx = draft_ready ? draft_ctx.get() : nullptr;
    dlp.draft_k = draft_k;
    // Prefill has finished. Lookup and the draft model can append directly to
    // the prompt buffer.
    dlp.token_history = (params.prompt_lookup || draft_ready) ? &tokens : nullptr;
    dlp.watchdog = &wd;
    wd.enter_decode(params.n_predict);
    const DecodeLoopResult dlr = decode_loop(dlp, res.output_text);
    if (gpu_layers > 0 && ggml_d3d12_take_stats(&d3d12_phase)) {
        log_output(format_d3d12_phase("decode", d3d12_phase));
        const std::string per = format_d3d12_dispatch_profile("decode", d3d12_phase.dispatch);
        if (!per.empty())
            log_output(per);
        if (!d3d12_phase.layer.empty())
            log_output(format_d3d12_layer_profile("decode", d3d12_phase.layer));
    }
    if (params.echo_stdout)
        std::fputc('\n', stdout);

    const double gen_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_gen0)
            .count();
    res.t_p_eval_ms = prompt_ms;
    res.t_eval_ms = gen_ms;
    res.t_first_token_ms = dlr.first_token_ms > 0.0 ? prompt_ms + dlr.first_token_ms : 0.0;
    res.n_p_eval = n_prompt_tokens;
    res.n_prompt = res.n_p_eval;
    res.max_length = resolve_max_length(params.n_ctx, static_cast<int>(n_prompt_tokens),
                                        params.n_predict, params.max_length_override);
    res.peak_ws_mb = peak_working_set_mb();
    finish_decode(dlr, res, wd);
    if (!res.success) {
        log_output("[xllama] " + res.error_msg + "\n");
        return res;
    }

    char log_buf[320];
    snprintf(log_buf, sizeof(log_buf),
             "[xllama] done: load=%.0fms prompt=%.1f tok/s decode=%.1f tok/s peak=%zuMB"
             " drafted=%d spec_accept=%d\n",
             res.t_load_ms,
             res.n_p_eval > 0 && res.t_p_eval_ms > 0
                 ? static_cast<double>(res.n_p_eval) / (res.t_p_eval_ms / 1000.0)
                 : 0.0,
             res.n_eval > 0 && res.t_eval_ms > 0
                 ? static_cast<double>(res.n_eval) / (res.t_eval_ms / 1000.0)
                 : 0.0,
             res.peak_ws_mb, res.n_drafted, res.n_spec_accepted);
    log_output(log_buf);
    {
        char hb[192];
        snprintf(hb, sizeof(hb),
                 "[xllama] host breakdown: sample=%.1fms decode=%.1fms emit=%.1fms "
                 "n=%d (%.1f ms/tok)\n",
                 dlr.sample_ms, dlr.decode_ms, dlr.emit_ms, dlr.n_generated,
                 dlr.n_generated > 0
                     ? (dlr.sample_ms + dlr.decode_ms + dlr.emit_ms) / dlr.n_generated
                     : 0.0);
        log_output(hb);
    }

    return res;
}
} // namespace detail

} // namespace xllama

#endif // XLLAMA_USE_LLAMA

// ---------------------------------------------------------------------------
// Public entry: dispatch to the compiled backend(s).
// ---------------------------------------------------------------------------
namespace xllama {

InferenceResult run_inference(const InferenceParams& params) {
    return detail::run_inference_llama(params);
}

} // namespace xllama
