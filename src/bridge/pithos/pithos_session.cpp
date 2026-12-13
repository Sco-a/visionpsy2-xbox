// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// P4: C++ adapter between xllama::Session and the P3 C forward.
// The GPU code is MIT Pithos.X (commit 39f9b6f); its notice is in pithos_model.h.
// The adapter owns no chat template, tokenizer or sampler: all three are
// borrowed from the resident LlamaSession through the narrow Session hooks.

#include "xllama/session.h"

#include "pithos_dx.h"
#include "pithos_forward.h"
#include "xllama/chat_prompt.h"
#include "xllama/platform.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace xllama {
namespace {

// Same layout as P2's PithosShaderInfo. Declared locally because P2's
// pithos_kernels.h defines a different PithosForwardPlan type than P3's header.
struct ShaderInfo {
    const char* name;
    const unsigned char* code;
    std::size_t bytes;
    std::uint16_t threads;
};
extern "C" const ShaderInfo* pithos_shader_info(int k);

// ---------------------------------------------------------------------------
// PithosGpuOps: execute a PithosForwardPlan through P1's device and P2's PSOs.
// ---------------------------------------------------------------------------
struct GpuState {
    PithosGpu* gpu = nullptr;
    std::vector<PithosGpuBuffer> weights;
    PithosGpuBuffer scratch, kv, cs, sw;
    std::size_t kv_half = 0;
    int D = 0, hd = 0, kvd = 0, n_attn = 0, n_ctx = 0;
    std::size_t o_x = 0, o_logits = 0;
    bool scratch_copy_source = false;
    bool submit_each = false;
    bool barrier_each = false;
    bool logged_first_forward = false;
    bool logged_first_forward_ops_done = false;
    bool logged_first_q8 = false;
    bool logged_dispatch_failure = false;
    bool broken = false;
};

PithosGpuBuffer scratch_view(const PithosGpuBuffer& base, std::size_t off) {
    PithosGpuBuffer v = base;
    // P1's dispatch adds va + offset; use va only and leave offset at 0 so a
    // sub-range of the persistent scratch binds the address P3 asked for.
    v.va += off;
    v.offset = 0;
    v.map = nullptr;
    return v;
}

void uav_barrier(PithosGpu* gpu, PithosGpuBuffer* scratch) {
    // Match the original Pithos: a global UAV barrier orders every UAV write;
    // buffers created in COMMON are UAV-promoted and need no transition.
    (void)scratch;
    (void)pithos_gpu_uav_barrier(gpu);
}

void set_info(char* info, int len, const char* text) {
    if (info && len > 0)
        std::snprintf(info, static_cast<std::size_t>(len), "%s", text);
}

int gpu_init(void* dev, const PithosModel* m, int n_ctx, int n_batch, char* info, int infolen) {
    auto* s = static_cast<GpuState*>(dev);
    if (!s || !s->gpu || !m)
        return 0;
    PithosForwardPlan layout;
    if (!pithos_forward_plan_init(&layout, m, n_ctx, n_batch)) {
        set_info(info, infolen, "cannot build the Pithos forward layout");
        return 0;
    }
    s->D = m->dim;
    s->hd = m->head_dim;
    s->kvd = m->n_kv_head * m->head_dim;
    s->n_attn = m->n_attn;
    s->n_ctx = n_ctx;
    s->o_x = layout.o_x;
    s->o_logits = layout.o_logits;
    s->kv_half = layout.kv_bytes / 2;
    {
        char msg[192];
        std::size_t total = 0;
        for (int i = 0; i < layout.nweights; ++i)
            total += static_cast<std::size_t>(layout.weights[i].rows) * layout.weights[i].row_bytes;
        std::snprintf(msg, sizeof(msg),
                      "[xllama] pithos: plan nweights=%d bytes=%zu sw=%zu scratch=%zu kv=%zu "
                      "conv=%zu\n",
                      layout.nweights, total, layout.sw_len, layout.scratch_bytes, layout.kv_bytes,
                      layout.conv_bytes);
        log_output(msg);
    }
    int ok = 1;
    for (int i = 0; i < layout.nweights && ok; ++i) {
        const PithosWeight& w = layout.weights[i];
        PithosGpuUpload u{};
        u.host = w.host;
        u.bytes = static_cast<std::size_t>(w.rows) * w.row_bytes;
        u.host_stride = w.row_bytes;
        u.gpu_stride = w.gpu_row;
        u.repack_q6k = w.kernel == PITHOS_MM_Q6_K;
        PithosGpuBuffer buf{};
        ok = pithos_gpu_upload(s->gpu, &u, &buf);
        if (ok) {
            s->weights.push_back(buf);
        } else {
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] pithos: weight upload failed i=%d kernel=%d rows=%d K=%d "
                          "row_bytes=%zu gpu_row=%zu bytes=%zu\n",
                          i, w.kernel, w.rows, w.K, w.row_bytes, w.gpu_row, u.bytes);
            log_output(msg);
        }
    }
    auto persistent = [&](const char* what, const void* host, std::size_t bytes,
                          PithosGpuBuffer& out) {
        PithosGpuUpload u{};
        u.host = host;
        u.bytes = bytes;
        if (pithos_gpu_upload(s->gpu, &u, &out))
            return true;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "[xllama] pithos: %s upload failed bytes=%zu\n", what,
                      bytes);
        log_output(msg);
        return false;
    };
    {
        char msg[160];
        std::snprintf(msg, sizeof(msg), "[xllama] pithos: weights uploaded=%zu ok=%d\n",
                      s->weights.size(), ok);
        log_output(msg);
    }
    // One zero buffer backs scratch, KV and conv. It must be as large as the
    // LARGEST of them: sizing it for scratch (9 MiB) and passing kv_bytes
    // (100 MiB at n_ctx=8192) made P1 read past the vector and the AV surfaced
    // as an "unknown exception" during create.
    const std::size_t zero_bytes =
        std::max({layout.scratch_bytes, layout.kv_bytes, layout.conv_bytes, std::size_t{256}});
    std::vector<unsigned char> zero(zero_bytes, 0);
    ok = ok && persistent("sw", layout.sw, layout.sw_len, s->sw) &&
         persistent("scratch", zero.data(), std::max<std::size_t>(layout.scratch_bytes, 256),
                    s->scratch) &&
         persistent("kv", zero.data(), std::max<std::size_t>(layout.kv_bytes, 256), s->kv) &&
         persistent("conv", zero.data(), std::max<std::size_t>(layout.conv_bytes, 256), s->cs);
    std::free(layout.sw);
    log_output(std::string("[xllama] pithos: state upload ok=") + (ok ? "1" : "0") + "\n");
    if (!ok) {
        set_info(info, infolen, "Pithos weight/state upload failed");
        return 0;
    }
    if (info && infolen > 0)
        std::snprintf(info, static_cast<std::size_t>(infolen),
                      "whole forward pass on the GPU (P3), %.1f MiB KV",
                      static_cast<double>(layout.kv_bytes) / (1024.0 * 1024.0));
    return 1;
}

int gpu_forward(void* dev, const PithosForwardPlan* plan, const float* x, const float* rope,
                const float* rope_swa, float* logits, float* x_last) {
    auto* s = static_cast<GpuState*>(dev);
    if (!s || !s->gpu || s->broken || !plan || plan->n < 1 || !x)
        return 0;
    PithosGpu* g = s->gpu;
    if (s->scratch_copy_source &&
        !pithos_gpu_barrier(g, &s->scratch, PITHOS_GPU_COPY_SOURCE, PITHOS_GPU_UAV))
        return 0;
    s->scratch_copy_source = false;
    const std::size_t n = static_cast<std::size_t>(plan->n);
    if (!s->logged_first_forward) {
        s->logged_first_forward = true;
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] pithos: first forward n=%zu nops=%d nweights=%zu\n", n, plan->nops,
                      s->weights.size());
        log_output(msg);
    }
    const std::size_t in_bytes = (n * static_cast<std::size_t>(s->D + s->hd)) * sizeof(float);
    PithosGpuBuffer in{};
    if (!pithos_gpu_alloc(g, PITHOS_GPU_UPLOAD, in_bytes, &in) || !in.map)
        return 0;
    std::memcpy(in.map, x, n * static_cast<std::size_t>(s->D) * sizeof(float));
    std::size_t rope_off = n * static_cast<std::size_t>(s->D) * sizeof(float);
    if (rope)
        std::memcpy(in.map + rope_off, rope, n * static_cast<std::size_t>(s->hd) * sizeof(float));
    if (rope_swa) {
        rope_off += n * static_cast<std::size_t>(s->hd) * sizeof(float);
        std::memcpy(in.map + rope_off, rope_swa,
                    n * static_cast<std::size_t>(s->hd) * sizeof(float));
    }
    for (int i = 0; i < plan->nops; ++i) {
        const PithosOp& op = plan->ops[i];
        PithosGpuDispatch d{};
        d.shader = op.kind == PITHOS_OP_MATMUL ? op.kernel : 4 + op.kernel;
        d.constants = op.arg;
        d.constant_count = 16;
        d.groups[0] = op.groups;
        d.groups[1] = op.tokens;
        d.groups[2] = 1;
        PithosGpuBuffer xview, oview;
        if (op.kind == PITHOS_OP_MATMUL) {
            if (op.w0 >= s->weights.size())
                return 0;
            xview = scratch_view(s->scratch, op.x_off);
            oview = scratch_view(s->scratch, op.out_off);
            d.srv[0] = &s->weights[op.w0];
            d.uav[1] = &xview;
            d.uav[0] = &oview;
        } else {
            d.srv[0] = &s->sw;
            d.srv[1] = &in;
            d.uav[0] = &s->scratch;
            d.uav[1] = &s->kv;
            d.uav[2] = &s->cs;
        }
        if (!pithos_gpu_dispatch(g, &d)) {
            if (!s->logged_dispatch_failure) {
                s->logged_dispatch_failure = true;
                char msg[224];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] pithos: dispatch failed i=%d kind=%u kernel=%u shader=%u "
                              "w0=%u x_off=%u out_off=%u\n",
                              i, op.kind, op.kernel, d.shader, op.w0, op.x_off, op.out_off);
                log_output(msg);
            }
            return 0;
        }
        // Pithos' tok_run barriers after every token kernel; only the matmul
        // dispatches rely on the explicit dependency points marked in the plan.
        if (op.kind == PITHOS_OP_TOKEN || op.barrier || s->barrier_each)
            uav_barrier(g, &s->scratch);
        if (s->submit_each && !pithos_gpu_submit(g)) {
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] pithos: submit-each failed i=%d kind=%u kernel=%u w0=%u "
                          "x_off=%u out_off=%u stage=%u\n",
                          i, op.kind, op.kernel, op.w0, op.x_off, op.out_off,
                          pithos_gpu_last_stage(g));
            log_output(msg);
            s->broken = true;
            return 0;
        }
    }
    if (!s->logged_first_forward_ops_done) {
        s->logged_first_forward_ops_done = true;
        log_output("[xllama] pithos: first forward ops recorded\n");
    }
    if (logits) {
        const std::size_t vocab_bytes = static_cast<std::size_t>(plan->vocab) * sizeof(float);
        const std::size_t q8_bytes = (static_cast<std::size_t>(plan->D) / 256) * PITHOS_F_Q8_BYTES;
        const std::size_t q8_off = vocab_bytes + (x_last ? s->D * sizeof(float) : 0);
        const std::size_t rb_bytes = q8_off + q8_bytes;
        PithosGpuBuffer rb{};
        if (!pithos_gpu_alloc(g, PITHOS_GPU_READBACK, rb_bytes, &rb) || !rb.map) {
            log_output("[xllama] pithos: readback alloc failed\n");
            return 0;
        }
        // The scratch lives in COMMON and is UAV-promoted on every write; a
        // COMMON buffer is likewise promoted to COPY_SOURCE for this copy.
        // The explicit UAV->COPY_SOURCE transition was the command that made
        // Close() return E_INVALIDARG (bisection: all 180 ops submitted fine).
        if (!pithos_gpu_uav_barrier(g)) {
            log_output("[xllama] pithos: readback barrier failed\n");
            return 0;
        }
        s->scratch_copy_source = false;
        if (!pithos_gpu_copy(g, &rb, 0, &s->scratch, plan->o_logits, vocab_bytes)) {
            char msg[160];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] pithos: readback copy failed o_logits=%zu scratch=%zu "
                          "vocab_bytes=%zu\n",
                          static_cast<std::size_t>(plan->o_logits), s->scratch.size, vocab_bytes);
            log_output(msg);
            return 0;
        }
        if (x_last &&
            !pithos_gpu_copy(g, &rb, vocab_bytes, &s->scratch,
                             s->o_x + (n - 1) * static_cast<std::size_t>(s->D) * sizeof(float),
                             s->D * sizeof(float)))
            return 0;
        if (!pithos_gpu_copy(g, &rb, q8_off, &s->scratch, plan->o_hq + (n - 1) * q8_bytes,
                             q8_bytes))
            return 0;
        if (!pithos_gpu_submit(g)) {
            char msg[96];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] pithos: readback submit failed err=0x%08x stage=%u msg=%s\n",
                          pithos_gpu_last_error(g), pithos_gpu_last_stage(g),
                          pithos_gpu_last_msg(g));
            log_output(msg);
            s->broken = true;
            return 0;
        }
        log_output("[xllama] pithos: readback ok\n");
        std::memcpy(logits, rb.map, vocab_bytes);
        if (x_last)
            std::memcpy(x_last, static_cast<unsigned char*>(rb.map) + vocab_bytes,
                        s->D * sizeof(float));
        if (!s->logged_first_q8) {
            s->logged_first_q8 = true;
            const unsigned char* q8 = static_cast<const unsigned char*>(rb.map) + q8_off;
            const signed char* qs = reinterpret_cast<const signed char*>(q8 + 4);
            float qd = 0.0f;
            std::memcpy(&qd, q8, sizeof(qd));
            char msg[256];
            std::snprintf(msg, sizeof(msg),
                          "[xllama] pithos: first q8 d=%.6f q=%d %d %d %d %d %d %d %d "
                          "deq=%.4f %.4f %.4f %.4f\n",
                          static_cast<double>(qd), qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6],
                          qs[7], static_cast<double>(qd * qs[0]), static_cast<double>(qd * qs[1]),
                          static_cast<double>(qd * qs[2]), static_cast<double>(qd * qs[3]));
            log_output(msg);
        }
    } else if (!pithos_gpu_submit(g)) {
        s->broken = true;
        return 0;
    }
    return 1;
}

void gpu_kv(void* dev, uint16_t* kc, uint16_t* vc, int r0, int r1, int to_gpu) {
    auto* s = static_cast<GpuState*>(dev);
    if (!s || !s->gpu || s->broken || r1 <= r0 || !s->n_attn)
        return;
    const std::size_t row = static_cast<std::size_t>(s->kvd) * sizeof(uint16_t);
    const std::size_t bytes = static_cast<std::size_t>(r1 - r0) * row;
    const std::size_t total = 2 * static_cast<std::size_t>(s->n_attn) * bytes;
    PithosGpuBuffer st{};
    if (!pithos_gpu_alloc(s->gpu, to_gpu ? PITHOS_GPU_UPLOAD : PITHOS_GPU_READBACK, total, &st))
        return;
    for (int a = 0; a < s->n_attn; ++a) {
        for (int h = 0; h < 2; ++h) {
            const std::size_t off = (static_cast<std::size_t>(a) * s->n_ctx + r0) * row;
            const std::size_t gpu_off = (h ? s->kv_half : 0) + off;
            const std::size_t so = (2 * static_cast<std::size_t>(a) + h) * bytes;
            unsigned char* host = reinterpret_cast<unsigned char*>(h ? vc : kc);
            if (to_gpu) {
                std::memcpy(static_cast<unsigned char*>(st.map) + so, host + off, bytes);
                (void)pithos_gpu_copy(s->gpu, &s->kv, gpu_off, &st, so, bytes);
            } else {
                (void)pithos_gpu_copy(s->gpu, &st, so, &s->kv, gpu_off, bytes);
            }
        }
    }
    if (!pithos_gpu_submit(s->gpu)) {
        s->broken = true;
        return;
    }
    if (!to_gpu) {
        for (int a = 0; a < s->n_attn; ++a) {
            for (int h = 0; h < 2; ++h) {
                const std::size_t off = (static_cast<std::size_t>(a) * s->n_ctx + r0) * row;
                const std::size_t so = (2 * static_cast<std::size_t>(a) + h) * bytes;
                std::memcpy(reinterpret_cast<unsigned char*>(h ? vc : kc) + off,
                            static_cast<unsigned char*>(st.map) + so, bytes);
            }
        }
    }
}

void gpu_conv(void* dev, float* conv, int to_gpu) {
    auto* s = static_cast<GpuState*>(dev);
    if (!s || !s->gpu || s->broken || !conv)
        return;
    // The size is fixed for the model; infer it from the buffer we uploaded at
    // init by keeping the byte count in the KV staging path (P3 passes the same
    // pointer every time, so a full-buffer transfer is safe).
    const std::size_t bytes = s->cs.size;
    PithosGpuBuffer st{};
    if (!pithos_gpu_alloc(s->gpu, to_gpu ? PITHOS_GPU_UPLOAD : PITHOS_GPU_READBACK, bytes, &st))
        return;
    if (to_gpu) {
        std::memcpy(st.map, conv, bytes);
        (void)pithos_gpu_copy(s->gpu, &s->cs, 0, &st, 0, bytes);
    } else {
        (void)pithos_gpu_copy(s->gpu, &st, 0, &s->cs, 0, bytes);
    }
    if (!pithos_gpu_submit(s->gpu)) {
        s->broken = true;
        return;
    }
    if (!to_gpu)
        std::memcpy(conv, st.map, bytes);
}

const PithosGpuOps kOps = {gpu_init, gpu_forward, gpu_kv, gpu_conv};

std::string lower(std::string s) {
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// ---------------------------------------------------------------------------
// The adapter
// ---------------------------------------------------------------------------
class ForwardAdapter final : public pithos::Forward {
  public:
    explicit ForwardAdapter(Session* base) : m_base(base) {}

    ~ForwardAdapter() override {
        destroy();
    }

    bool load(const std::string& gguf_path, int n_ctx, int n_batch, int n_ubatch,
              std::string* err) override {
        char info[256] = {};
        if (!pithos_model_load(&m_model, gguf_path.c_str(), info, sizeof(info))) {
            if (err)
                *err = std::string("pithos_model_load: ") + info;
            return false;
        }
        m_model_loaded = true;
        if (!pithos_model_validate(&m_model, info, sizeof(info))) {
            if (err)
                *err = std::string("Pithos model profile: ") + info;
            return false;
        }
        PithosGpuShader shaders[13] = {};
        for (int i = 0; i < 13; ++i) {
            const ShaderInfo* si = pithos_shader_info(i);
            if (!si || !si->code || !si->bytes) {
                if (err)
                    *err = "Pithos shader blob missing";
                return false;
            }
            shaders[i].bytecode = si->code;
            shaders[i].size = si->bytes;
        }
        // The Pithos D3D12 device enables its debug layer only when this env
        // var is present. The LocalState knob lets a console run capture the
        // Close()/submit reason without a debugger.
#ifdef _WIN32
        if (!read_local_text("pithos-dx-debug.txt").empty())
            _putenv_s("PITHOS_DX_DEBUG", "1");
#endif
        auto state = std::make_unique<GpuState>();
        state->submit_each = !read_local_text("pithos-submit-each.txt").empty();
        state->barrier_each = !read_local_text("pithos-barrier-each.txt").empty();
        PithosGpuConfig cfg{};
        cfg.adapter = -1;
        cfg.shaders = shaders;
        cfg.shader_count = 13;
        if (!pithos_gpu_init(&state->gpu, &cfg, info, sizeof(info))) {
            log_output(std::string("[xllama] pithos: D3D12 init failed: ") + info + "\n");
            if (err)
                *err = std::string("Pithos D3D12 init: ") + info;
            return false;
        }
        log_output(std::string("[xllama] pithos: D3D12 init ok: ") + info + "\n");
        // P3 caps a prefill chunk at PITHOS_PREFILL_CHUNK itself. Passing the
        // C4 logical batch (2048) sized the scratch for 2048 columns, 247 MiB
        // of GPU state for a forward that never runs more than 64: cap it so
        // the upload and the resident budget match what the plan executes.
        const int batch = std::max(1, std::min(PITHOS_PREFILL_CHUNK, std::max(n_batch, n_ubatch)));
        {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "[xllama] pithos: create begin n_ctx=%d batch=%d\n",
                          n_ctx, batch);
            log_output(msg);
        }
        try {
            m_ctx.reset(pithos_forward_create(&m_model, state.get(), &kOps, n_ctx, batch, info,
                                              sizeof(info)));
        } catch (const std::exception& e) {
            log_output(std::string("[xllama] pithos: create threw: ") + e.what() + "\n");
            m_ctx.reset();
        } catch (...) {
            log_output("[xllama] pithos: create threw an unknown exception\n");
            m_ctx.reset();
        }
        {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "[xllama] pithos: create done ctx=%p lost=%d info=%s\n",
                          static_cast<void*>(m_ctx.get()),
                          m_ctx ? pithos_forward_lost(m_ctx.get()) : -1, info);
            log_output(msg);
        }
        if (!m_ctx || pithos_forward_lost(m_ctx.get())) {
            if (err)
                *err = std::string("Pithos forward init: ") + info;
            m_ctx.reset();
            pithos_gpu_shutdown(state->gpu);
            return false;
        }
        m_gpu = std::move(state);
        m_n_ctx = pithos_forward_n_ctx(m_ctx.get());
        m_vocab = m_model.n_vocab;
        m_info = info;
        return true;
    }

    bool m_logged_first_token = false;

    InferenceResult generate(const GenerateParams& gp) override {
        InferenceResult res;
        if (!m_ctx || !m_base)
            return res;
        const bool full = gp.reset_kv || !gp.reuse_kv;
        if (full) {
            pithos_forward_reset(m_ctx.get());
            m_tokens.clear();
        }
        std::vector<int32_t> tokens;
        if (!m_base->pithos_tokenize(gp.prompt, full, &tokens) || tokens.empty()) {
            res.error_msg = "Pithos tokenization failed";
            return res;
        }
        {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "[xllama] pithos: generate tokens=%zu full=%d\n",
                          tokens.size(), full ? 1 : 0);
            log_output(msg);
        }
        const int pos = pithos_forward_pos(m_ctx.get());
        if (pos + static_cast<int>(tokens.size()) > m_n_ctx) {
            res.retry_full_prompt = true;
            res.error_msg = "context full: kv=" + std::to_string(pos) +
                            " + delta=" + std::to_string(tokens.size()) +
                            " exceeds n_ctx=" + std::to_string(m_n_ctx);
            return res;
        }
        const auto t0 = std::chrono::steady_clock::now();
        log_output("[xllama] pithos: prefill begin\n");
        float* logits = pithos_forward(m_ctx.get(), tokens.data(), static_cast<int>(tokens.size()));
        log_output(std::string("[xllama] pithos: prefill ") + (logits ? "ok" : "failed") + "\n");
        if (!logits) {
            pithos_forward_reset(m_ctx.get());
            m_tokens.clear();
            res.error_msg = "Pithos prefill failed";
            return res;
        }
        res.t_p_eval_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        res.n_p_eval = static_cast<int>(tokens.size());
        res.n_prompt = static_cast<int>(tokens.size());
        m_tokens.insert(m_tokens.end(), tokens.begin(), tokens.end());
        if (!read_local_text("pithos-debug-dump.txt").empty())
            log_debug_dump(logits);

        const int after = pithos_forward_pos(m_ctx.get());
        const int budget = std::max(0, std::min(gp.n_predict, m_n_ctx - after));
        const auto t_decode0 = std::chrono::steady_clock::now();
        std::string out;
        int produced = 0;
        res.termination = DecodeTermination::TokenLimit;
        bool failed = false;
        for (int i = 0; i < budget; ++i) {
            if (gp.abort_flag && gp.abort_flag->load()) {
                res.termination = DecodeTermination::Cancelled;
                break;
            }
            const int tok = m_base->pithos_sample(gp, logits, m_vocab);
            if (!m_logged_first_token) {
                m_logged_first_token = true;
                int best = 0;
                for (int t = 1; t < m_vocab; ++t)
                    if (logits[t] > logits[best])
                        best = t;
                char msg[128];
                std::snprintf(msg, sizeof(msg),
                              "[xllama] pithos: first token=%d argmax=%d logit=%.3f\n", tok, best,
                              static_cast<double>(logits[best]));
                log_output(msg);
            }
            if (tok < 0 || tok >= m_vocab) {
                res.error_msg = "Pithos sampling failed";
                failed = true;
                break;
            }
            std::string piece;
            if (!m_base->pithos_detokenize(tok, &piece)) {
                res.error_msg = "Pithos detokenization failed";
                failed = true;
                break;
            }
            out += piece;
            if (gp.on_token)
                gp.on_token(std::string_view(piece.data(), piece.size()));
            ++produced;
            m_tokens.push_back(tok);
            if (!gp.stop_sequences.empty() && apply_stop_sequences(out, gp.stop_sequences)) {
                res.ended_with_stop = true;
                res.termination = DecodeTermination::StopSequence;
                break;
            }
            if (tok == m_model.eos) {
                res.termination = DecodeTermination::EndOfGeneration;
                break;
            }
            logits = pithos_forward(m_ctx.get(), &tok, 1);
            if (!logits) {
                pithos_forward_reset(m_ctx.get());
                m_tokens.clear();
                res.error_msg = "Pithos decode failed";
                res.termination = DecodeTermination::BackendFailure;
                failed = true;
                break;
            }
        }
        res.t_eval_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode0)
                .count();
        if (produced > 0 && res.t_eval_ms > 0)
            res.t_first_token_ms = res.t_p_eval_ms + res.t_eval_ms / produced;
        res.n_eval = produced;
        res.output_text = std::move(out);
        res.success = !failed && res.error_msg.empty();
        if (!res.success)
            pithos_forward_reset(m_ctx.get());
        return res;
    }

    int count_tokens(const std::string& prompt) override {
        std::vector<int32_t> out;
        if (!m_base || !m_base->pithos_tokenize(prompt, true, &out))
            return 0;
        return static_cast<int>(out.size());
    }

    bool save_state(const std::string& path, std::size_t max_bytes, std::string* err) override {
        if (!m_ctx || m_tokens.empty()) {
            if (err)
                *err = "no resident KV to save";
            return false;
        }
        PithosStateSnapshot snap{};
        pithos_forward_snapshot(m_ctx.get(), &snap);
        const std::size_t n = m_tokens.size();
        const std::size_t kv_bytes =
            2 * static_cast<std::size_t>(m_model.n_attn) * n *
            static_cast<std::size_t>(m_model.n_kv_head * m_model.head_dim) * sizeof(uint16_t);
        if (max_bytes > 0 && kv_bytes + snap.bytes > max_bytes) {
            if (err)
                *err = "Pithos KV state is over the snapshot cap";
            return false;
        }
        const std::string tmp = path + ".tmp";
        FILE* fp = std::fopen(tmp.c_str(), "wb");
        if (!fp) {
            if (err)
                *err = "cannot open " + tmp;
            return false;
        }
        const std::string fp_id = m_base ? m_base->pithos_state_fingerprint() : std::string();
        bool ok = std::fprintf(fp, "xllama-kv\t%zu\t%zu\t%s\n", kv_bytes, n, fp_id.c_str()) > 0;
        ok = ok && std::fwrite(m_tokens.data(), sizeof(int32_t), n, fp) == n;
        // pithos_forward_kv_write consumes n rows from its own KV buffers.
        ok = ok && pithos_forward_kv_write(m_ctx.get(), static_cast<int>(n), fp) != 0;
        if (ok && snap.bytes > 0 && snap.conv) {
            ok = std::fprintf(fp, "xllama-ckpt\t%zu\t%zu\n", n, snap.bytes) > 0 &&
                 std::fwrite(snap.conv, 1, snap.bytes, fp) == snap.bytes;
        }
        pithos_forward_snapshot_free(&snap);
        ok = std::fclose(fp) == 0 && ok;
        std::error_code ec;
        if (!ok) {
            std::filesystem::remove(tmp, ec);
            if (err)
                *err = "Pithos KV state write failed";
            return false;
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            if (err)
                *err = "rename failed: " + ec.message();
            return false;
        }
        // Same C6 sidecar as the ggml path, written through the base hook.
        if (m_base)
            (void)m_base->pithos_write_snapshot_manifest(path, kv_bytes, n);
        return true;
    }

    bool load_state(const std::string& path, std::string* err) override {
        if (!m_ctx || !m_base)
            return false;
        if (!m_base->pithos_check_snapshot(path)) {
            if (err)
                *err = "C6 sidecar reports an unusable KV snapshot";
            return false;
        }
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            if (err)
                *err = "no state file at " + path;
            return false;
        }
        char hdr[512] = {};
        if (!std::fgets(hdr, sizeof(hdr), fp)) {
            std::fclose(fp);
            if (err)
                *err = "empty state file";
            return false;
        }
        std::string line(hdr);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            line.pop_back();
        const std::string magic = "xllama-kv\t";
        bool ok = line.rfind(magic, 0) == 0;
        std::size_t kv_bytes = 0, n = 0;
        std::string fp_id;
        if (ok) {
            const std::size_t t1 = line.find('\t', magic.size());
            const std::size_t t2 =
                t1 == std::string::npos ? std::string::npos : line.find('\t', t1 + 1);
            ok = t1 != std::string::npos && t2 != std::string::npos;
            if (ok) {
                try {
                    kv_bytes = std::stoull(line.substr(magic.size(), t1 - magic.size()));
                    n = std::stoull(line.substr(t1 + 1, t2 - t1 - 1));
                } catch (const std::exception&) {
                    ok = false;
                }
                fp_id = line.substr(t2 + 1);
            }
        }
        ok = ok && n > 0 && n <= static_cast<std::size_t>(m_n_ctx) &&
             fp_id == m_base->pithos_state_fingerprint();
        if (!ok) {
            std::fclose(fp);
            if (err)
                *err = "state file belongs to a different model or context";
            return false;
        }
        std::vector<int32_t> tokens(n);
        ok = std::fread(tokens.data(), sizeof(int32_t), n, fp) == n;
        pithos_forward_reset(m_ctx.get());
        if (ok)
            ok = pithos_forward_kv_read(m_ctx.get(), static_cast<int>(n), static_cast<int>(n),
                                        fp) != 0;
        if (ok) {
            char line2[96] = {};
            unsigned long long cn = 0, bytes = 0;
            char tag[16] = {};
            if (std::fgets(line2, sizeof(line2), fp) != nullptr &&
                std::sscanf(line2, "%15[^\t]\t%llu\t%llu", tag, &cn, &bytes) == 3 &&
                std::string(tag) == "xllama-ckpt" && cn == n && bytes > 0 && bytes <= kv_bytes) {
                std::vector<unsigned char> blob(static_cast<std::size_t>(bytes));
                if (std::fread(blob.data(), 1, blob.size(), fp) == blob.size()) {
                    PithosStateSnapshot snap{};
                    snap.pos = static_cast<int>(cn);
                    snap.conv = reinterpret_cast<float*>(blob.data());
                    snap.bytes = blob.size();
                    pithos_forward_restore(m_ctx.get(), &snap);
                }
            }
        }
        std::fclose(fp);
        if (!ok) {
            pithos_forward_reset(m_ctx.get());
            if (err && err->empty())
                *err = "Pithos KV state restore failed";
            return false;
        }
        m_tokens = std::move(tokens);
        return true;
    }

  private:
    // Temporary diagnostics for the first Pithos bring-up: hidden is the CPU
    // RMSNorm of the residual read back from the GPU, so a non-zero hidden with
    // zero logits isolates the fault to the final matvec (Q6_K) or its weight.
    void log_debug_dump(const float* logits) {
        const float* hid = pithos_forward_hidden(m_ctx.get());
        const int D = m_model.dim;
        double hn = 0.0;
        float hmax = 0.0f;
        int harg = -1;
        if (hid) {
            for (int i = 0; i < D; ++i) {
                const float v = hid[i];
                hn += static_cast<double>(v) * v;
                if (std::fabs(v) > hmax) {
                    hmax = std::fabs(v);
                    harg = i;
                }
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "[xllama] pithos: dbg hidden=%s l2=%.4f max=%.4f arg=%d out_type=%d "
                      "rows=%d K=%d rb=%zu fn0=%.4f\n",
                      hid ? "ok" : "null", std::sqrt(hn), static_cast<double>(hmax), harg,
                      static_cast<int>(m_model.output.type), m_model.output.rows,
                      m_model.output.cols, m_model.output.row_bytes,
                      static_cast<double>(m_model.final_norm[0]));
        log_output(msg);
        if (!hid)
            return;
        std::snprintf(msg, sizeof(msg),
                      "[xllama] pithos: dbg hidden0=%.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
                      static_cast<double>(hid[0]), static_cast<double>(hid[1]),
                      static_cast<double>(hid[2]), static_cast<double>(hid[3]),
                      static_cast<double>(hid[4]), static_cast<double>(hid[5]),
                      static_cast<double>(hid[6]), static_cast<double>(hid[7]));
        log_output(msg);
        std::string gpu = "[xllama] pithos: dbg gpu";
        char val[32];
        for (int r = 0; r < 4 && r < m_vocab; ++r) {
            std::snprintf(val, sizeof(val), " %.4f", static_cast<double>(logits[r]));
            gpu += val;
        }
        int best = 0;
        for (int t = 1; t < m_vocab; ++t)
            if (logits[t] > logits[best])
                best = t;
        std::snprintf(val, sizeof(val), " max=%.4f arg=%d", static_cast<double>(logits[best]),
                      best);
        gpu += val;
        log_output(gpu + "\n");
        std::vector<float> row(static_cast<std::size_t>(D));
        std::string ref = "[xllama] pithos: dbg ref";
        for (int r : {0, 1, 2, 3, 100}) {
            if (r >= m_vocab)
                continue;
            pithos_dequant_row(&m_model.output, r, row.data());
            double dot = 0.0, rn = 0.0;
            for (int i = 0; i < D; ++i) {
                dot += static_cast<double>(row[i]) * hid[i];
                rn += static_cast<double>(row[i]) * row[i];
            }
            std::snprintf(val, sizeof(val), " %d:%.4f/%.3f", r, dot, std::sqrt(rn));
            ref += val;
        }
        log_output(ref + "\n");
    }

    void destroy() {
        m_ctx.reset();
        if (m_gpu)
            pithos_gpu_shutdown(m_gpu->gpu);
        m_gpu.reset();
        if (m_model_loaded) {
            pithos_model_free(&m_model);
            m_model_loaded = false;
        }
    }

    Session* m_base = nullptr;
    PithosModel m_model{};
    bool m_model_loaded = false;
    std::unique_ptr<GpuState> m_gpu;
    std::unique_ptr<PithosForwardCtx, void (*)(PithosForwardCtx*)> m_ctx{nullptr,
                                                                         pithos_forward_free};
    std::vector<int32_t> m_tokens;
    int m_n_ctx = 0;
    int m_vocab = 0;
    std::string m_info;
};

} // namespace

namespace pithos {

#if defined(XLLAMA_USE_PITHOS)
std::unique_ptr<Forward> make_forward(Session* base) {
    return std::make_unique<ForwardAdapter>(base);
}
#endif

} // namespace pithos

} // namespace xllama
