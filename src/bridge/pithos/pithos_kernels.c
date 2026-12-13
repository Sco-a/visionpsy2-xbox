/* pithos_kernels.c - C side of the Pithos 39f9b6f D3D12 kernel port.
 *
 * Pure C, host-testable. P1/P3 create the D3D12 device, root signature, PSOs, buffers and command
 * list; this file supplies the DXBC bytes, the exact root constants, group counts and scratch
 * offsets of the Pithos forward pass, plus the quantization/repack math used to stage data.
 */
#include "pithos_kernels.h"
#include "pithos_kernels_dx.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define P_SH(name, thr) {#name, g_##name, sizeof(g_##name), (thr)}

static const PithosShaderInfo shaders[PITHOS_SH_COUNT] = {
    P_SH(mm_q4_K, 256),    P_SH(mm_q6_K, 256),   P_SH(mv_q4_K, 256),    P_SH(mv_q6_K, 256),
    P_SH(resid_norm, 256), P_SH(quant, 256),     P_SH(silu_quant, 256), P_SH(shortconv, 256),
    P_SH(attn_prep, 64),   P_SH(attention, 256), P_SH(conv_chunk, 256), P_SH(conv_state, 256),
    P_SH(attn_chunk, 256),
};

const PithosShaderInfo* pithos_shader_info(PithosShader k) {
    if ((int)k < 0 || (int)k >= PITHOS_SH_COUNT)
        return NULL;
    return &shaders[k];
}

/* ------------------------------------------------------------------ plan container */

void pithos_plan_init(PithosPlan* p) {
    if (p) {
        p->items = NULL;
        p->count = 0;
        p->capacity = 0;
    }
}

void pithos_plan_free(PithosPlan* p) {
    if (!p)
        return;
    free(p->items);
    pithos_plan_init(p);
}

PithosDispatch* pithos_plan_push(PithosPlan* p, int* ok) {
    if (!p || !ok)
        return NULL;
    *ok = 1;
    if (p->count == p->capacity) {
        int cap = p->capacity ? p->capacity * 2 : 32;
        PithosDispatch* v = (PithosDispatch*)realloc(p->items, (size_t)cap * sizeof(*v));
        if (!v) {
            *ok = 0;
            return NULL;
        }
        p->items = v;
        p->capacity = cap;
    }
    PithosDispatch* d = &p->items[p->count++];
    memset(d, 0, sizeof(*d));
    return d;
}

static int emit(PithosPlan* p, PithosShader sh, const uint32_t* c, size_t cn, uint32_t g0,
                uint32_t g1, PithosBindings b) {
    int ok = 0;
    PithosDispatch* d = pithos_plan_push(p, &ok);
    if (!ok)
        return 0;
    d->shader = sh;
    if (c)
        memcpy(d->c, c, cn * sizeof(uint32_t));
    d->groups[0] = g0;
    d->groups[1] = g1;
    d->groups[2] = 1;
    d->b = b;
    return 1;
}

/* ------------------------------------------------------------------ matmul */

int pithos_plan_matmul(PithosPlan* p, const PithosMatmul* jobs, int n) {
    if (!p || !jobs || n < 1 || n > (int)PITHOS_MAX_JOBS)
        return 0;
    for (int i = 0; i < n; i++) {
        const PithosMatmul* j = &jobs[i];
        if (j->kernel > 1 || j->rows == 0 || j->nb == 0)
            return 0;
        const int mv = j->mv == 1 ? 1 : j->mv == 2 ? 0 : (int)(j->nt < PITHOS_MV_TOKENS);
        const uint32_t c[6] = {j->rows, j->nb, j->nt, j->wrow, j->nb * PITHOS_Q8_BYTES, j->orow};
        PithosBindings b;
        memset(&b, 0, sizeof(b));
        b.t0 = j->w_va;
        b.u1 = j->x_va;
        b.u0 = j->o_va;
        if (!emit(p, (PithosShader)((uint32_t)(mv ? 2 : 0) + j->kernel), c, 6,
                  mv ? (j->rows + 7) / 8 : (j->rows + 63) / 64, mv ? j->nt : (j->nt + 63) / 64, b))
            return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ token kernels */

void pithos_plan_resid(PithosPlan* p, uint32_t D, uint32_t o_x, uint32_t o_out, uint32_t o_hq,
                       uint32_t mode, uint32_t post, uint32_t norm, uint32_t eps_bits, uint32_t n,
                       PithosBindings b) {
    const uint32_t c[8] = {D, o_x, o_out, o_hq, mode, post, norm, eps_bits};
    (void)emit(p, PITHOS_SH_RESID_NORM, c, 8, 1, n, b);
}

void pithos_plan_quant(PithosPlan* p, uint32_t in, uint32_t q, uint32_t row_bytes, uint32_t qrow,
                       uint32_t nb, uint32_t n, PithosBindings b) {
    const uint32_t c[4] = {in, q, row_bytes, qrow};
    (void)emit(p, PITHOS_SH_QUANT, c, 4, nb, n, b);
}

void pithos_plan_silu_quant(PithosPlan* p, uint32_t gate, uint32_t up, uint32_t q, uint32_t F,
                            uint32_t n, PithosBindings b) {
    const uint32_t c[4] = {gate, up, q, F};
    (void)emit(p, PITHOS_SH_SILU_QUANT, c, 4, F / PITHOS_QK_K, n, b);
}

void pithos_plan_shortconv(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t q, uint32_t lc,
                           uint32_t wo, uint32_t state, uint32_t nb, PithosBindings b) {
    const uint32_t c[6] = {D, bcx, q, lc, wo, state};
    (void)emit(p, PITHOS_SH_SHORTCONV, c, 6, nb, 1, b);
}

void pithos_plan_conv_chunk(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t q, uint32_t lc,
                            uint32_t wo, uint32_t state, uint32_t nb, uint32_t n,
                            PithosBindings b) {
    const uint32_t c[6] = {D, bcx, q, lc, wo, state};
    (void)emit(p, PITHOS_SH_CONV_CHUNK, c, 6, nb, n, b);
}

void pithos_plan_conv_state(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t n, uint32_t lc,
                            uint32_t state, uint32_t nb, PithosBindings b) {
    const uint32_t c[6] = {D, bcx, n, lc, 0, state};
    (void)emit(p, PITHOS_SH_CONV_STATE, c, 6, nb, 1, b);
}

void pithos_plan_attn_prep(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t D, uint32_t kvd,
                           uint32_t q_norm, uint32_t k_norm, uint32_t rope, uint32_t eps_bits,
                           uint32_t krow, uint32_t kv_half, uint32_t nh, uint32_t nkv, uint32_t n,
                           PithosBindings b) {
    const uint32_t c[11] = {hd, qkv, D, kvd, q_norm, k_norm, rope, eps_bits, krow, kv_half + krow,
                            nh};
    (void)emit(p, PITHOS_SH_ATTN_PREP, c, 11, nh + nkv, n, b);
}

void pithos_plan_attention(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t gate, uint32_t out,
                           uint32_t kbase, uint32_t kv_half, uint32_t kvd, uint32_t scores,
                           uint32_t j0, uint32_t npos, uint32_t nh, uint32_t nkv, uint32_t n_ctx,
                           uint32_t scale_bits, PithosBindings b) {
    const uint32_t c[13] = {hd,     qkv, gate, out,      kbase, kv_half + kbase, kvd,
                            scores, j0,  npos, nh / nkv, n_ctx, scale_bits};
    (void)emit(p, PITHOS_SH_ATTENTION, c, 13, nh, 1, b);
}

void pithos_plan_attn_chunk(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t gate, uint32_t out,
                            uint32_t kbase, uint32_t kv_half, uint32_t kvd, uint32_t bidir_end,
                            uint32_t pos0, uint32_t swa_window, uint32_t nh, uint32_t nkv,
                            uint32_t n_ctx, uint32_t scale_bits, uint32_t D, uint32_t n,
                            PithosBindings b) {
    const uint32_t c[14] = {hd,        qkv,  gate,       out,      kbase, kv_half + kbase, kvd,
                            bidir_end, pos0, swa_window, nh / nkv, nh,    scale_bits,      D};
    (void)n_ctx;
    (void)emit(p, PITHOS_SH_ATTN_CHUNK, c, 14, nh, n, b);
}

/* ------------------------------------------------------------------ whole forward */

/* one tok_mm: out = W * the Q8_K rows at scratch offset xo, written at scratch offset oo */
static int tok_mm(PithosPlan* p, const PithosForwardDesc* d, const PithosMatmul* w, uint32_t xo,
                  uint32_t oo, uint32_t n, uint32_t orow) {
    PithosMatmul j = *w;
    j.nt = n;
    j.orow = orow;
    j.x_va = d->sva + xo;
    j.o_va = d->sva + oo;
    j.mv = d->bidir ? 1 : 0; /* 0 = Pithos rule (n < 12), 1 = forced mv */
    return pithos_plan_matmul(p, &j, 1);
}

int pithos_plan_forward(PithosPlan* p, const PithosForwardDesc* d, const PithosForwardLayer* layers,
                        int n_layer) {
    if (!p || !d || !layers || n_layer < 1 || d->n < 1 || d->nkv == 0 || (d->nh % d->nkv) != 0 ||
        d->nb == 0)
        return 0;

    PithosBindings b = d->tok;
    b.u0 = d->sva;
    const uint32_t qkvw = d->D + 2 * d->kvd;
    const uint32_t hq_row = d->nb * PITHOS_Q8_BYTES;

    /* x = embedding, RMSNorm with layer 0's attention norm -> Q8_K at o_hq */
    pithos_plan_resid(p, d->D, d->o_x, d->o_out, d->o_hq, 0, PITHOS_NONE, layers[0].attn_norm,
                      d->eps_bits, d->n, b);

    for (int l = 0; l < n_layer; l++) {
        const PithosForwardLayer* X = &layers[l];
        if (X->is_attn) {
            if (!tok_mm(p, d, &X->wq, d->o_hq, d->o_big, d->n, qkvw) ||
                !tok_mm(p, d, &X->wk, d->o_hq, d->o_big + 4 * d->D, d->n, qkvw) ||
                !tok_mm(p, d, &X->wv, d->o_hq, d->o_big + 4 * (d->D + d->kvd), d->n, qkvw))
                return 0;
            if (X->has_gate && !tok_mm(p, d, &X->gate, d->o_hq, d->o_gate, d->n, d->nh))
                return 0;

            const uint32_t kbase = X->attn_idx * d->n_ctx * d->kvd * 2;
            const uint32_t krow = kbase + d->pos0 * d->kvd * 2;
            const uint32_t rope =
                (X->is_swa && d->rope_swa_off != PITHOS_NONE) ? d->rope_swa_off : d->rope_off;
            pithos_plan_attn_prep(p, d->hd, d->o_big, d->D, d->kvd, X->q_norm, X->k_norm, rope,
                                  d->eps_bits, krow, d->kv_half, d->nh, d->nkv, d->n, b);

            const uint32_t gate = X->has_gate ? d->o_gate : PITHOS_NONE;
            const uint32_t scale = pithos_fbits(1.0f / sqrtf((float)d->hd));
            if (d->n == 1) {
                const uint32_t npos = d->pos0 + 1;
                const uint32_t j0 = (X->is_swa && npos > d->swa_window) ? npos - d->swa_window : 0;
                pithos_plan_attention(p, d->hd, d->o_big, gate, d->o_tmp, kbase, d->kv_half, d->kvd,
                                      d->o_sc, j0, npos, d->nh, d->nkv, d->n_ctx, scale, b);
            } else {
                const uint32_t bidir_end = d->bidir ? d->pos0 + d->n : 0;
                pithos_plan_attn_chunk(p, d->hd, d->o_big, gate, d->o_tmp, kbase, d->kv_half,
                                       d->kvd, bidir_end, d->pos0, X->is_swa ? d->swa_window : 0,
                                       d->nh, d->nkv, d->n_ctx, scale, d->D, d->n, b);
            }
            pithos_plan_quant(p, d->o_tmp, d->o_hq, d->D * 4, hq_row, d->nb, d->n, b);
            if (!tok_mm(p, d, &X->wo, d->o_hq, d->o_out, d->n, d->D))
                return 0;
        } else {
            if (!tok_mm(p, d, &X->in_proj, d->o_hq, d->o_big, d->n, 3 * d->D))
                return 0;
            const uint32_t state = X->conv_idx * (X->lc - 1) * d->D * 4;
            if (d->n == 1) {
                pithos_plan_shortconv(p, d->D, d->o_big, d->o_hq, X->lc, X->conv_w, state, d->nb,
                                      b);
            } else {
                pithos_plan_conv_chunk(p, d->D, d->o_big, d->o_hq, X->lc, X->conv_w, state, d->nb,
                                       d->n, b);
                pithos_plan_conv_state(p, d->D, d->o_big, d->n, X->lc, state, d->nb, b);
            }
            if (!tok_mm(p, d, &X->out_proj, d->o_hq, d->o_out, d->n, d->D))
                return 0;
        }

        /* barrier here (after the mixer) */
        pithos_plan_resid(p, d->D, d->o_x, d->o_out, d->o_hq, 1, X->post_op, X->ffn_norm,
                          d->eps_bits, d->n, b);
        const uint32_t F = X->w_gate.rows;
        if (!tok_mm(p, d, &X->w_gate, d->o_hq, d->o_fg, d->n, F) ||
            !tok_mm(p, d, &X->w_up, d->o_hq, d->o_fu, d->n, F))
            return 0;
        /* barrier here */
        pithos_plan_silu_quant(p, d->o_fg, d->o_fu, d->o_fq, F, d->n, b);
        if (!tok_mm(p, d, &X->w_down, d->o_fq, d->o_out, d->n, d->D))
            return 0;
        /* barrier here */
        const uint32_t norm = (l + 1 < n_layer) ? layers[l + 1].attn_norm : d->final_norm;
        pithos_plan_resid(p, d->D, d->o_x, d->o_out, d->o_hq, 1, X->post_ffn, norm, d->eps_bits,
                          d->n, b);
    }

    if (d->output.w_va) {
        PithosMatmul out = d->output;
        out.nt = 1;
        out.x_va = d->sva + (uint64_t)(d->n - 1) * hq_row;
        out.o_va = d->sva + d->o_logits;
        out.mv = d->bidir ? 1 : 0;
        if (!pithos_plan_matmul(p, &out, 1))
            return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ host-side math */

uint32_t pithos_fbits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

float pithos_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        u = sign | ((mant * 0x33800000u) >> 10); /* subnormal */
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* GGUF block_q6_K: ql[128] (0..127), qh[64] (128..191), scales[16] (192..207), d[2] (208..209). */
void pithos_repack_q6k(const void* src, void* dst, size_t blocks) {
    const unsigned char* s = (const unsigned char*)src;
    unsigned char* d = (unsigned char*)dst;
    for (size_t i = 0; i < blocks; i++, s += PITHOS_Q6K_FILE_BYTES, d += PITHOS_Q6K_GPU_BYTES) {
        memcpy(d + PITHOS_Q6_D, s + 208, 2);
        d[2] = d[3] = 0;
        memcpy(d + PITHOS_Q6_QL, s, 128);
        memcpy(d + PITHOS_Q6_QH, s + 128, 64);
        memcpy(d + PITHOS_Q6_SC, s + 192, 16);
    }
}

void pithos_quant_q8k_block(const float* x, void* dst) {
    unsigned char* out = (unsigned char*)dst;
    float amax = 0.f;
    for (int j = 0; j < (int)PITHOS_QK_K; j++) {
        const float a = fabsf(x[j]);
        if (a > amax)
            amax = a;
    }
    if (!(amax > 0.f)) {
        memset(out, 0, PITHOS_Q8_BYTES);
        return;
    }
    const float iscale = 127.f / amax;
    const float d = 1.f / iscale;
    int8_t* qs = (int8_t*)(out + PITHOS_Q8_QS);
    int sums[16] = {0};
    for (int j = 0; j < (int)PITHOS_QK_K; j++) {
        int v = (int)lrintf(x[j] * iscale);
        if (v > 127)
            v = 127;
        if (v < -127)
            v = -127;
        qs[j] = (int8_t)v;
        sums[j >> 4] += v;
    }
    int16_t* bsums = (int16_t*)(out + PITHOS_Q8_QS + PITHOS_QK_K);
    for (int j = 0; j < 16; j++)
        bsums[j] = (int16_t)sums[j];
    memcpy(out + PITHOS_Q8_D, &d, sizeof(d));
}

void pithos_quant_q8k_row(const float* x, int K, void* dst) {
    for (int i = 0; i < K / (int)PITHOS_QK_K; i++)
        pithos_quant_q8k_block(x + (size_t)i * PITHOS_QK_K,
                               (unsigned char*)dst + (size_t)i * PITHOS_Q8_BYTES);
}

void pithos_dequant_q6k_block(const unsigned char* gpu, float* out) {
    uint16_t hd;
    memcpy(&hd, gpu + PITHOS_Q6_D, sizeof(hd));
    const float d = pithos_f16_to_f32(hd);
    for (uint32_t h = 0; h < 2; h++) {
        const unsigned char* ql = gpu + PITHOS_Q6_QL + h * 64;
        const unsigned char* qh = gpu + PITHOS_Q6_QH + h * 32;
        const int8_t* sc = (const int8_t*)(gpu + PITHOS_Q6_SC + h * 8);
        for (uint32_t l = 0; l < 32; l++) {
            const uint32_t is = l >> 4;
            const int q1 = (int)((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 15) | ((qh[l] >> 2 & 3) << 4)) - 32;
            const int q3 = (int)((ql[l] >> 4) | ((qh[l] >> 4 & 3) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4) | ((qh[l] >> 6 & 3) << 4)) - 32;
            float* o = out + h * 128 + l;
            o[0] = d * sc[is + 0] * q1;
            o[32] = d * sc[is + 2] * q2;
            o[64] = d * sc[is + 4] * q3;
            o[96] = d * sc[is + 6] * q4;
        }
    }
}
