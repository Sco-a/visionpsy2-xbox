/* pithos_forward.c - LFM2.5 GPU forward, adapted from Pithos.X commit 39f9b6f
 * (src/model.c + src/gpu_d3d12.c), MIT license, Copyright (c) 2026 benmaster82.
 * Full notice in pithos_model.h.
 *
 * The layer order, scratch layout and KV/conv state match the Pithos dense
 * decode path. P1 executes the plan in one command list; P2 supplies the 4
 * matmul and 9 token kernels named in pithos_forward.h. A UAV barrier must be
 * inserted after every op (Pithos tok_run already does this).
 */
#include "pithos_forward.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PITHOS_F_MV_TOKENS 12

typedef struct PithosForwardCtx {
    const PithosModel* m;
    void* dev;
    PithosGpuOps ops;
    PithosForwardPlan plan;
    int n_ctx, n_batch, pos, lost;
    float *x, *rope, *inv_freq, *raw, *hidden, *logits;
    uint16_t *kc, *vc;
    float* conv;
    int kv_gpu_n, kv_cpu_n, conv_gpu_ok, conv_cpu_ok;
    const float* ext;
    int n_ext;
} PithosForwardCtx;

static size_t align256(size_t n) {
    return (n + 255) & ~(size_t)255;
}
static size_t align64f(size_t n) {
    return (n + 63) & ~(size_t)63;
}

static uint32_t fbits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* ------------------------------------------------------------------ plan */

/* offs[l][0] attn_norm, [1] ffn_norm, [2] q_norm / conv_w, [3] k_norm;
 * offs[16][0] is the final norm. */
static void sw_layout(const PithosModel* m, size_t* len, unsigned offs[17][4], float** arr) {
    size_t n = 0;
    for (int l = 0; l < m->n_layer && l < 16; l++) {
        const PithosLayer* L = &m->layers[l];
        offs[l][0] = (unsigned)(n * 4);
        n += align64f((size_t)m->dim);
        if (arr && L->attn_norm)
            memcpy(*arr + n - align64f((size_t)m->dim), L->attn_norm, (size_t)m->dim * 4);
        offs[l][1] = (unsigned)(n * 4);
        n += align64f((size_t)m->dim);
        if (arr && L->ffn_norm)
            memcpy(*arr + n - align64f((size_t)m->dim), L->ffn_norm, (size_t)m->dim * 4);
        if (L->is_attn) {
            offs[l][2] = (unsigned)(n * 4);
            n += align64f((size_t)m->head_dim);
            if (arr && L->q_norm)
                memcpy(*arr + n - align64f((size_t)m->head_dim), L->q_norm,
                       (size_t)m->head_dim * 4);
            offs[l][3] = (unsigned)(n * 4);
            n += align64f((size_t)m->head_dim);
            if (arr && L->k_norm)
                memcpy(*arr + n - align64f((size_t)m->head_dim), L->k_norm,
                       (size_t)m->head_dim * 4);
        } else {
            offs[l][2] = (unsigned)(n * 4);
            n += align64f((size_t)m->dim * (size_t)m->l_cache);
            if (arr && L->conv_w)
                memcpy(*arr + n - align64f((size_t)m->dim * (size_t)m->l_cache), L->conv_w,
                       (size_t)m->dim * (size_t)m->l_cache * 4);
            offs[l][3] = 0xffffffffu;
        }
    }
    offs[16][0] = (unsigned)(n * 4);
    n += align64f((size_t)m->dim);
    if (arr && m->final_norm)
        memcpy(*arr + n - align64f((size_t)m->dim), m->final_norm, (size_t)m->dim * 4);
    *len = n * 4;
}

static int add_weight(PithosForwardPlan* p, const PithosMat* mat) {
    if (p->nweights >= PITHOS_MAX_WEIGHTS || !mat->data)
        return -1;
    PithosWeight* w = &p->weights[p->nweights];
    w->host = mat->data;
    w->rows = mat->rows;
    w->K = mat->cols;
    w->row_bytes = mat->row_bytes;
    // gpu_row is the FULL row stride, not the 212-byte block: K/256 blocks per
    // row. P1 repacks 210 -> 212 per block and its upload check compares
    // hstride/210 with gstride/212.
    w->gpu_row = mat->type == PITHOS_GT_Q6_K
                     ? (mat->row_bytes / PITHOS_F_Q6K_HOST_BYTES) * PITHOS_F_Q6K_GPU_BYTES
                     : mat->row_bytes;
    w->kernel = mat->type == PITHOS_GT_Q6_K ? PITHOS_MM_Q6_K : PITHOS_MM_Q4_K;
    return p->nweights++;
}

static int find_weight(const PithosForwardPlan* p, const PithosMat* mat) {
    for (int i = 0; i < p->nweights; i++)
        if (p->weights[i].host == mat->data)
            return i;
    return -1;
}

static void push_op(PithosForwardPlan* p, int kind, int kernel, const uint32_t* arg, int narg,
                    int groups, int tokens, int w0, size_t xoff, size_t ooff) {
    if (p->nops >= PITHOS_MAX_OPS)
        return;
    PithosOp* o = &p->ops[p->nops++];
    memset(o, 0, sizeof(*o));
    o->kind = (uint16_t)kind;
    o->kernel = (uint16_t)kernel;
    memcpy(o->arg, arg, (size_t)narg * 4);
    o->groups = (uint16_t)groups;
    o->tokens = (uint16_t)tokens;
    o->w0 = w0 < 0 ? 0xffff : (uint16_t)w0;
    o->w1 = 0xffff;
    o->x_off = (uint32_t)xoff;
    o->out_off = (uint32_t)ooff;
}

/* The Pithos original barriers only where a later dispatch reads a buffer the
 * previous one wrote; dispatch boundaries already order execution on the One S.
 * One barrier after the qkv/in_proj block, one before the FFN, one before the
 * SwiGLU and one before the next residual is what dx_dense_forward records. */
static void emit_barrier(PithosForwardPlan* p) {
    if (p->nops > 0)
        p->ops[p->nops - 1].barrier = 1;
}

/* out[t*orow + r] = xq[t] . weight[r]. */
static void emit_mm(PithosForwardPlan* p, const PithosMat* mat, size_t xoff, size_t ooff, int nb,
                    int n, int orow) {
    int wi = find_weight(p, mat);
    if (wi < 0)
        return;
    uint32_t a[6] = {(uint32_t)mat->rows,
                     (uint32_t)nb,
                     (uint32_t)n,
                     (uint32_t)p->weights[wi].gpu_row,
                     (uint32_t)(nb * PITHOS_F_Q8_BYTES),
                     (uint32_t)orow};
    int mv = n < PITHOS_F_MV_TOKENS;
    int groups = mv ? (mat->rows + 7) / 8 : (mat->rows + 63) / 64;
    int toks = mv ? n : (n + 63) / 64;
    push_op(p, PITHOS_OP_MATMUL, p->weights[wi].kernel + (mv ? 2 : 0), a, 6, groups, toks, wi, xoff,
            ooff);
}

static void emit_tok(PithosForwardPlan* p, int kernel, const uint32_t c[16], int groups,
                     int tokens) {
    push_op(p, PITHOS_OP_TOKEN, kernel, c, 16, groups, tokens, -1, 0, 0);
}

static void emit_resid(PithosForwardPlan* p, unsigned mode, unsigned post, unsigned norm, int n) {
    uint32_t c[16] = {
        (uint32_t)p->D, (uint32_t)p->o_x, (uint32_t)p->o_out, (uint32_t)p->o_hq, mode, post,
        norm,           fbits(p->m_eps)};
    emit_tok(p, PITHOS_TK_RESID, c, 1, n);
}

int pithos_forward_plan_init(PithosForwardPlan* plan, const PithosModel* m, int n_ctx,
                             int n_batch) {
    if (!plan || !m || !pithos_model_validate(m, NULL, 0) || n_ctx < 1 || n_batch < 1)
        return 0;
    memset(plan, 0, sizeof(*plan));
    plan->n_ctx = n_ctx;
    plan->B = n_batch > 65535 ? 65535 : n_batch;
    plan->D = m->dim;
    plan->hd = m->head_dim;
    plan->nh = m->n_head;
    plan->nkv = m->n_kv_head;
    plan->kvd = m->n_kv_head * m->head_dim;
    plan->F = m->ff;
    plan->vocab = m->n_vocab;
    plan->lc = m->l_cache;
    plan->m_eps = m->eps;

    unsigned offs[17][4];
    size_t len = 0;
    sw_layout(m, &len, offs, NULL);
    plan->sw = (float*)malloc(len);
    if (!plan->sw)
        return 0;
    float* p = plan->sw;
    sw_layout(m, &len, offs, &p);
    plan->sw_len = len;

    size_t top = 0, B = (size_t)plan->B;
    size_t big = 3 * (size_t)plan->D;
    if ((size_t)plan->D + 2 * (size_t)plan->kvd > big)
        big = (size_t)plan->D + 2 * (size_t)plan->kvd;
    plan->o_x = top;
    top = align256(top + B * (size_t)plan->D * 4);
    plan->o_out = top;
    top = align256(top + B * (size_t)plan->D * 4);
    plan->o_tmp = top;
    top = align256(top + B * (size_t)plan->D * 4);
    plan->o_hq = top;
    top = align256(top + B * (size_t)(plan->D / PITHOS_F_QK_K) * PITHOS_F_Q8_BYTES);
    plan->o_big = top;
    top = align256(top + B * big * 4);
    plan->o_gate = top;
    top = align256(top + B * (size_t)plan->nh * 4);
    plan->o_fg = top;
    top = align256(top + B * (size_t)plan->F * 4);
    plan->o_fu = top;
    top = align256(top + B * (size_t)plan->F * 4);
    plan->o_fq = top;
    top = align256(top + B * (size_t)(plan->F / PITHOS_F_QK_K) * PITHOS_F_Q8_BYTES);
    plan->o_sc = top;
    top = align256(top + (size_t)plan->nh * (size_t)n_ctx * 4);
    plan->o_logits = top;
    top = align256(top + (size_t)plan->vocab * 4);
    plan->scratch_bytes = top;
    plan->kv_bytes = pithos_kv_bytes(m, n_ctx);
    plan->conv_bytes = pithos_conv_bytes(m);

    for (int l = 0; l < m->n_layer; l++) {
        const PithosLayer* L = &m->layers[l];
        if (L->is_attn) {
            if (add_weight(plan, &L->wq) < 0 || add_weight(plan, &L->wk) < 0 ||
                add_weight(plan, &L->wv) < 0 || add_weight(plan, &L->wo) < 0)
                goto fail;
        } else {
            if (add_weight(plan, &L->in_proj) < 0 || add_weight(plan, &L->out_proj) < 0)
                goto fail;
        }
        if (add_weight(plan, &L->w_gate) < 0 || add_weight(plan, &L->w_up) < 0 ||
            add_weight(plan, &L->w_down) < 0)
            goto fail;
    }
    if (add_weight(plan, &m->output) < 0)
        goto fail;
    return 1;
fail:
    free(plan->sw);
    memset(plan, 0, sizeof(*plan));
    return 0;
}

/* Emit the complete graph for n tokens at positions pos0..pos0+n-1. This is a
 * verbatim adaptation of Pithos dx_dense_forward's dispatch order. */
int pithos_forward_plan_build(PithosForwardPlan* plan, const PithosModel* m, int n, int pos0,
                              int logits) {
    if (!plan || !m || n < 1 || n > plan->B || pos0 < 0 || pos0 + n > plan->n_ctx)
        return 0;
    unsigned offs[17][4];
    size_t len;
    sw_layout(m, &len, offs, NULL);
    plan->nops = 0;
    plan->n = n;
    plan->pos0 = pos0;
    const int D = plan->D, hd = plan->hd, nh = plan->nh, nkv = plan->nkv;
    const int kvd = plan->kvd, lc = plan->lc, nb = D / PITHOS_F_QK_K;
    const int qkvw = D + 2 * kvd;
    const size_t kv_half = plan->kv_bytes / 2;
    const uint32_t scale = fbits(1.f / sqrtf((float)hd));

    emit_resid(plan, 0, PITHOS_F_NONE_OFF, offs[0][0], n);
    for (int l = 0; l < m->n_layer; l++) {
        const PithosLayer* L = &m->layers[l];
        uint32_t c[16] = {0};
        if (L->is_attn) {
            emit_mm(plan, &L->wq, plan->o_hq, plan->o_big, nb, n, qkvw);
            emit_mm(plan, &L->wk, plan->o_hq, plan->o_big + 4 * (size_t)D, nb, n, qkvw);
            emit_mm(plan, &L->wv, plan->o_hq, plan->o_big + 4 * (size_t)(D + kvd), nb, n, qkvw);
            emit_barrier(plan);
            const size_t kbase = (size_t)L->attn_idx * (size_t)plan->n_ctx * (size_t)kvd * 2;
            const size_t krow = kbase + (size_t)pos0 * (size_t)kvd * 2;
            c[0] = (uint32_t)hd;
            c[1] = (uint32_t)plan->o_big;
            c[2] = (uint32_t)D;
            c[3] = (uint32_t)kvd;
            c[4] = offs[l][2];
            c[5] = offs[l][3];
            c[6] = (uint32_t)(4 * (size_t)n * D);
            c[7] = fbits(m->eps);
            c[8] = (uint32_t)krow;
            c[9] = (uint32_t)(kv_half + krow);
            c[10] = (uint32_t)nh;
            emit_tok(plan, PITHOS_TK_PREP, c, (int)(nh + nkv), n);
            memset(c, 0, sizeof(c));
            c[0] = (uint32_t)hd;
            c[1] = (uint32_t)plan->o_big;
            c[2] = PITHOS_F_NONE_OFF;
            c[3] = (uint32_t)plan->o_tmp;
            c[4] = (uint32_t)kbase;
            c[5] = (uint32_t)(kv_half + kbase);
            c[6] = (uint32_t)kvd;
            c[12] = scale;
            if (n == 1) {
                c[7] = (uint32_t)plan->o_sc;
                c[8] = 0;
                c[9] = (uint32_t)(pos0 + 1);
                c[10] = (uint32_t)(nh / nkv);
                c[11] = (uint32_t)plan->n_ctx;
                emit_tok(plan, PITHOS_TK_ATTN, c, nh, 1);
            } else {
                c[7] = 0;
                c[8] = (uint32_t)pos0;
                c[9] = 0;
                c[10] = (uint32_t)(nh / nkv);
                c[11] = (uint32_t)nh;
                c[13] = (uint32_t)D;
                emit_tok(plan, PITHOS_TK_ATTN_CHUNK, c, nh, n);
            }
            memset(c, 0, sizeof(c));
            c[0] = (uint32_t)plan->o_tmp;
            c[1] = (uint32_t)plan->o_hq;
            c[2] = (uint32_t)(D * 4);
            c[3] = (uint32_t)(nb * PITHOS_F_Q8_BYTES);
            emit_tok(plan, PITHOS_TK_QUANT, c, nb, n);
            emit_mm(plan, &L->wo, plan->o_hq, plan->o_out, nb, n, D);
        } else {
            emit_mm(plan, &L->in_proj, plan->o_hq, plan->o_big, nb, n, 3 * D);
            emit_barrier(plan);
            const size_t state = (size_t)L->conv_idx * (size_t)(lc - 1) * (size_t)D * 4;
            c[0] = (uint32_t)D;
            c[1] = (uint32_t)plan->o_big;
            c[2] = (uint32_t)plan->o_hq;
            c[3] = (uint32_t)lc;
            c[4] = offs[l][2];
            c[5] = (uint32_t)state;
            if (n == 1) {
                emit_tok(plan, PITHOS_TK_CONV, c, nb, 1);
            } else {
                emit_tok(plan, PITHOS_TK_CONV_CHUNK, c, nb, n);
                uint32_t cs[16] = {(uint32_t)D, (uint32_t)plan->o_big, (uint32_t)n, (uint32_t)lc,
                                   0,           (uint32_t)state};
                emit_tok(plan, PITHOS_TK_CONV_STATE, cs, nb, 1);
            }
            emit_mm(plan, &L->out_proj, plan->o_hq, plan->o_out, nb, n, D);
        }
        const unsigned next_norm = l + 1 < m->n_layer ? offs[l + 1][0] : offs[16][0];
        // After the operator block the residual is normalized by THIS layer's
        // ffn_norm (the FFN input); only the post-FFN residual uses the next
        // layer's attn_norm (or the final norm).
        emit_barrier(plan);
        emit_resid(plan, 1, PITHOS_F_NONE_OFF, offs[l][1], n);
        const int F = plan->F;
        emit_mm(plan, &L->w_gate, plan->o_hq, plan->o_fg, nb, n, F);
        emit_mm(plan, &L->w_up, plan->o_hq, plan->o_fu, nb, n, F);
        emit_barrier(plan);
        memset(c, 0, sizeof(c));
        c[0] = (uint32_t)plan->o_fg;
        c[1] = (uint32_t)plan->o_fu;
        c[2] = (uint32_t)plan->o_fq;
        c[3] = (uint32_t)F;
        emit_tok(plan, PITHOS_TK_SILU, c, F / PITHOS_F_QK_K, n);
        emit_mm(plan, &L->w_down, plan->o_fq, plan->o_out, F / PITHOS_F_QK_K, n, D);
        emit_barrier(plan);
        // The final norm is only needed to produce logits; a prefill chunk that
        // is not the last one leaves o_x/o_hq for the next chunk to overwrite.
        if (l + 1 < m->n_layer || logits)
            emit_resid(plan, 1, PITHOS_F_NONE_OFF, next_norm, n);
    }
    if (logits)
        emit_mm(plan, &m->output, plan->o_hq + (size_t)(n - 1) * nb * PITHOS_F_Q8_BYTES,
                plan->o_logits, nb, 1, m->n_vocab);
    return plan->nops < PITHOS_MAX_OPS;
}

/* ------------------------------------------------------------------ context */

static void rmsnorm(float* o, const float* x, const float* w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++)
        ss += (double)x[i] * x[i];
    float s = (float)(1.0 / sqrt(ss / n + eps));
    for (int i = 0; i < n; i++)
        o[i] = x[i] * s * w[i];
}

static void token_row(PithosForwardCtx* c, int id, float* dst) {
    if (id < 0 && -id - 1 < c->n_ext) {
        memcpy(dst, c->ext + (size_t)(-id - 1) * c->m->dim, (size_t)c->m->dim * sizeof(float));
        return;
    }
    if (id < 0 || id >= c->m->n_vocab)
        id = 0;
    pithos_dequant_row(&c->m->embed, id, dst);
}

static void rope_tables(PithosForwardCtx* c, int pos, float* dst) {
    const int half = c->m->head_dim / 2;
    for (int i = 0; i < half; i++) {
        double a = (double)pos * c->inv_freq[i];
        dst[i] = (float)cos(a);
        dst[half + i] = (float)sin(a);
    }
}

static void sync_kv_to_gpu(PithosForwardCtx* c, int rows) {
    if (!c->dev || rows <= c->kv_gpu_n)
        return;
    c->ops.kv(c->dev, c->kc, c->vc, c->kv_gpu_n, rows, 1);
    c->kv_gpu_n = rows;
}

static void sync_conv_to_gpu(PithosForwardCtx* c) {
    if (!c->dev || c->conv_gpu_ok)
        return;
    c->ops.conv(c->dev, c->conv, 1);
    c->conv_gpu_ok = 1;
}

static void sync_kv_to_cpu(PithosForwardCtx* c, int rows) {
    if (!c->dev || rows <= c->kv_cpu_n)
        return;
    c->ops.kv(c->dev, c->kc, c->vc, c->kv_cpu_n, rows, 0);
    c->kv_cpu_n = rows;
}

static void sync_conv_to_cpu(PithosForwardCtx* c) {
    if (!c->dev || c->conv_cpu_ok)
        return;
    c->ops.conv(c->dev, c->conv, 0);
    c->conv_cpu_ok = 1;
}

void pithos_forward_set_embeds(PithosForwardCtx* c, const float* rows, int n) {
    if (!c)
        return;
    c->ext = rows;
    c->n_ext = rows ? n : 0;
}

PithosForwardCtx* pithos_forward_create(const PithosModel* m, void* dev, const PithosGpuOps* ops,
                                        int n_ctx, int n_batch, char* info, int infolen) {
    if (info && infolen)
        info[0] = 0;
    if (!m || !pithos_model_validate(m, NULL, 0) || n_ctx < 1 || n_batch < 1)
        return NULL;
    PithosForwardCtx* c = (PithosForwardCtx*)calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    c->m = m;
    c->dev = dev;
    if (ops)
        c->ops = *ops;
    c->n_ctx = n_ctx;
    c->n_batch = n_batch > PITHOS_PREFILL_CHUNK ? n_batch : PITHOS_PREFILL_CHUNK;
    if (!pithos_forward_plan_init(&c->plan, m, n_ctx, c->n_batch)) {
        free(c);
        return NULL;
    }
    const int D = m->dim, hd = m->head_dim, B = c->n_batch;
    c->x = (float*)malloc(sizeof(float) * (size_t)B * D);
    c->rope = (float*)malloc(sizeof(float) * (size_t)B * hd);
    c->raw = (float*)malloc(sizeof(float) * D);
    c->hidden = (float*)malloc(sizeof(float) * D);
    c->logits = (float*)malloc(sizeof(float) * m->n_vocab);
    c->kc = (uint16_t*)malloc(pithos_kv_bytes(m, n_ctx) / 2);
    c->vc = (uint16_t*)malloc(pithos_kv_bytes(m, n_ctx) / 2);
    c->conv = (float*)malloc(pithos_conv_bytes(m));
    c->inv_freq = (float*)malloc(sizeof(float) * (hd / 2));
    if (!c->x || !c->rope || !c->raw || !c->hidden || !c->logits || !c->kc || !c->vc || !c->conv ||
        !c->inv_freq) {
        pithos_forward_free(c);
        return NULL;
    }
    for (int i = 0; i < hd / 2; i++)
        c->inv_freq[i] = (float)pow((double)m->rope_base, -2.0 * i / hd);
    if (dev && ops && ops->init) {
        if (!ops->init(dev, m, n_ctx, c->n_batch, info ? info : NULL, info ? infolen : 0)) {
            c->lost = 1;
        }
    }
    return c;
}

void pithos_forward_free(PithosForwardCtx* c) {
    if (!c)
        return;
    free(c->plan.sw);
    free(c->x);
    free(c->rope);
    free(c->raw);
    free(c->hidden);
    free(c->logits);
    free(c->kc);
    free(c->vc);
    free(c->conv);
    free(c->inv_freq);
    free(c);
}

int pithos_forward_pos(const PithosForwardCtx* c) {
    return c ? c->pos : 0;
}
int pithos_forward_n_ctx(const PithosForwardCtx* c) {
    return c ? c->n_ctx : 0;
}
int pithos_forward_lost(const PithosForwardCtx* c) {
    return c ? c->lost : 1;
}
const float* pithos_forward_hidden(const PithosForwardCtx* c) {
    return c ? c->hidden : NULL;
}

void pithos_forward_reset(PithosForwardCtx* c) {
    if (!c)
        return;
    c->pos = 0;
    c->kv_gpu_n = c->kv_cpu_n = 0;
    c->conv_gpu_ok = c->conv_cpu_ok = 0;
    c->lost = 0;
}

static int forward_chunk(PithosForwardCtx* c, const int* tokens, int n, int want_logits) {
    const int D = c->m->dim, hd = c->m->head_dim;
    if (!c->dev || !c->ops.forward || c->lost || n < 1 || n > c->n_batch || c->pos + n > c->n_ctx)
        return 0;
    sync_kv_to_gpu(c, c->pos);
    sync_conv_to_gpu(c);
    for (int t = 0; t < n; t++) {
        token_row(c, tokens[t], c->x + (size_t)t * D);
        rope_tables(c, c->pos + t, c->rope + (size_t)t * hd);
    }
    if (!pithos_forward_plan_build(&c->plan, c->m, n, c->pos, want_logits))
        return 0;
    if (!c->ops.forward(c->dev, &c->plan, c->x, c->rope, NULL, want_logits ? c->logits : NULL,
                        want_logits ? c->raw : NULL))
        return 0;
    c->pos += n;
    c->kv_gpu_n = c->pos;
    c->kv_cpu_n = 0;
    c->conv_gpu_ok = 1;
    c->conv_cpu_ok = 0;
    if (want_logits)
        rmsnorm(c->hidden, c->raw, c->m->final_norm, D, c->m->eps);
    return 1;
}

float* pithos_forward(PithosForwardCtx* c, const int* tokens, int n) {
    if (!c || c->lost || !tokens || n < 1 || c->pos + n > c->n_ctx)
        return NULL;
    int off = 0;
    while (off < n) {
        int take = n - off < PITHOS_PREFILL_CHUNK ? n - off : PITHOS_PREFILL_CHUNK;
        if (take > c->n_batch)
            take = c->n_batch;
        if (!forward_chunk(c, tokens + off, take, off + take == n)) {
            c->lost = 1;
            pithos_forward_reset(c);
            return NULL;
        }
        off += take;
    }
    return c->logits;
}

int pithos_forward_all(PithosForwardCtx* c, const int* tokens, int n, float* out) {
    if (!c || !tokens || !out || n < 1 || c->pos + n > c->n_ctx)
        return 0;
    const int V = c->m->n_vocab;
    for (int i = 0; i < n; i++) {
        if (!forward_chunk(c, tokens + i, 1, 1)) {
            c->lost = 1;
            pithos_forward_reset(c);
            return 0;
        }
        memcpy(out + (size_t)i * V, c->logits, (size_t)V * sizeof(float));
    }
    return 1;
}

/* ------------------------------------------------------------ state / KV I/O */

size_t pithos_forward_conv_bytes(const PithosForwardCtx* c) {
    return c ? c->plan.conv_bytes : 0;
}
size_t pithos_forward_kv_bytes(const PithosForwardCtx* c, int n) {
    return c ? pithos_kv_bytes(c->m, n) : 0;
}

void pithos_forward_snapshot(const PithosForwardCtx* c, PithosStateSnapshot* s) {
    if (!c || !s)
        return;
    sync_conv_to_cpu((PithosForwardCtx*)c);
    s->pos = c->pos;
    s->bytes = c->plan.conv_bytes;
    s->conv = (float*)malloc(s->bytes);
    if (s->conv)
        memcpy(s->conv, c->conv, s->bytes);
}
void pithos_forward_restore(PithosForwardCtx* c, const PithosStateSnapshot* s) {
    if (!c || !s || !s->conv || s->bytes != c->plan.conv_bytes || s->pos < 0 || s->pos > c->n_ctx)
        return;
    c->pos = s->pos;
    memcpy(c->conv, s->conv, s->bytes);
    c->conv_gpu_ok = 0;
    c->kv_gpu_n = c->kv_cpu_n = 0;
}
void pithos_forward_snapshot_free(PithosStateSnapshot* s) {
    if (!s)
        return;
    free(s->conv);
    s->conv = NULL;
    s->bytes = 0;
}

int pithos_forward_kv_write(const PithosForwardCtx* c, int n, FILE* f) {
    if (!c || !f || n < 0 || n > c->pos)
        return 0;
    sync_kv_to_cpu((PithosForwardCtx*)c, c->pos);
    const size_t row = (size_t)c->m->n_kv_head * c->m->head_dim;
    int ok = 1;
    for (int a = 0; a < c->m->n_attn && ok; a++) {
        size_t off = (size_t)a * c->n_ctx * row;
        ok = fwrite(c->kc + off, 2, n * row, f) == n * row;
        if (ok)
            ok = fwrite(c->vc + off, 2, n * row, f) == n * row;
    }
    return ok;
}

int pithos_forward_kv_read(PithosForwardCtx* c, int n, int n_file, FILE* f) {
    if (!c || !f || n < 0 || n > c->n_ctx || n_file < n)
        return 0;
    const size_t row = (size_t)c->m->n_kv_head * c->m->head_dim;
    int ok = 1;
    for (int a = 0; a < c->m->n_attn && ok; a++) {
        size_t off = (size_t)a * c->n_ctx * row;
        ok = fread(c->kc + off, 2, n * row, f) == n * row;
        if (ok)
            ok = fread(c->vc + off, 2, n * row, f) == n * row;
    }
    if (!ok)
        return 0;
    c->kv_gpu_n = 0;
    sync_kv_to_gpu(c, n);
    return 1;
}

/* ------------------------------------------------------------- xllama bridge */

int pithos_generate(PithosForwardCtx* c, const PithosBridgeHooks* hooks, const char* prompt,
                    const void* sample_params, int max_tokens, int eos, int* out, int cap) {
    if (!c || !hooks || !hooks->tokenize || !hooks->sample || !prompt || !out || max_tokens < 1)
        return 0;
    char text[16384];
    if (hooks->apply_template) {
        if (!hooks->apply_template(hooks->user, prompt, text, (int)sizeof(text)))
            return 0;
    } else {
        snprintf(text, sizeof(text), "%s", prompt);
    }
    int tokens[8192];
    int nt = hooks->tokenize(hooks->user, text, tokens, (int)(sizeof(tokens) / sizeof(tokens[0])));
    if (nt < 1 || !pithos_forward(c, tokens, nt))
        return 0;
    int produced = 0;
    for (int i = 0; i < max_tokens && produced < cap; i++) {
        int tok = hooks->sample(hooks->user, c->logits, c->m->n_vocab, sample_params);
        if (tok < 0 || tok >= c->m->n_vocab)
            return produced;
        out[produced++] = tok;
        if (tok == eos)
            break;
        if (!pithos_forward(c, &tok, 1))
            break;
    }
    return produced;
}
