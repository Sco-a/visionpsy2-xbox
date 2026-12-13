/* pithos_forward.h - complete GPU forward plan and context for LFM2.5-1.2B.
 *
 * Adapted from Pithos.X (src/model.c and src/gpu_d3d12.c), commit 39f9b6f, MIT
 * license. Copyright (c) 2026 benmaster82. Full notice in pithos_model.h.
 *
 * P3 owns the layer order, scratch layout, KV/conv state and the op stream.
 * P1 owns the D3D12 device/queue/arena/PSOs and records one command list per
 * pithos_gpu_ops.forward call. P2 owns the kernels named in PithosTokenKernel.
 * No CONCAT/CPY is used on the hot path: K/V are written by the prep kernel and
 * the short-conv taps live in a persistent state buffer.
 */
#ifndef PITHOS_FORWARD_H
#define PITHOS_FORWARD_H

#include "pithos_model.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PITHOS_PREFILL_CHUNK 64
#define PITHOS_MAX_OPS 256
#define PITHOS_MAX_WEIGHTS 128
#define PITHOS_F_Q8_BYTES 292       /* sizeof(block_q8_K) */
#define PITHOS_F_Q6K_GPU_BYTES 212  /* Q6_K repacked to aligned words */
#define PITHOS_F_Q6K_HOST_BYTES 210 /* GGUF block_q6_K: ql[128] qh[64] sc[16] d[2] */
#define PITHOS_F_NONE_OFF 0xffffffffu

/* Matmul kernels of P2 (kernels_dx.hlsl in Pithos). index mirrors Pithos K_*. */
typedef enum {
    PITHOS_MM_Q4_K = 0,
    PITHOS_MM_Q6_K = 1,
    PITHOS_MM_Q4_K_MV = 2,
    PITHOS_MM_Q6_K_MV = 3,
    PITHOS_MM_COUNT = 4
} PithosMatmulKernel;

/* Elementwise/attention kernels of P2 (kernels_dx_token.hlsl in Pithos).
 * P1 must bind PSOs in this exact order. */
typedef enum {
    PITHOS_TK_RESID = 0,      /* RMSNorm + residual add + Q8_K quant */
    PITHOS_TK_QUANT = 1,      /* F32 -> Q8_K rows */
    PITHOS_TK_SILU = 2,       /* silu(gate)*up -> Q8_K */
    PITHOS_TK_CONV = 3,       /* single-token depthwise causal shortconv + state */
    PITHOS_TK_PREP = 4,       /* q/k per-head RMSNorm + RoPE + f16 KV write */
    PITHOS_TK_ATTN = 5,       /* single-token causal GQA attention */
    PITHOS_TK_CONV_CHUNK = 6, /* chunk shortconv, reads state, no state write */
    PITHOS_TK_CONV_STATE = 7, /* commit the last tap of each channel to state */
    PITHOS_TK_ATTN_CHUNK = 8, /* chunk causal GQA attention */
    PITHOS_TK_COUNT = 9
} PithosTokenKernel;

typedef enum {
    PITHOS_OP_MATMUL = 0, /* P2 matmul, arg[0..5], w0, x_off, out_off */
    PITHOS_OP_TOKEN = 1   /* P2 token kernel, arg[0..15], kernel, groups, tokens */
} PithosOpKind;

typedef struct {
    uint16_t kind;           /* PithosOpKind */
    uint16_t kernel;         /* PithosMatmulKernel or PithosTokenKernel */
    uint32_t arg[16];        /* root constants, laid out exactly as in Pithos */
    uint16_t groups, tokens; /* Dispatch(groups, tokens, 1) */
    uint16_t w0, w1;         /* indices into PithosForwardPlan.weights, 0xffff = none */
    uint32_t x_off, out_off; /* byte offsets in the scratch buffer */
    uint8_t barrier;         /* 1: UAV barrier after this dispatch (Pithos points) */
} PithosOp;

typedef struct {
    const uint8_t* host; /* Mat.data in the GGUF mapping */
    int kernel;          /* PITHOS_MM_Q4_K / Q6_K */
    int rows, K;
    size_t row_bytes; /* CPU packed row (144 / 210) */
    size_t gpu_row;   /* GPU row (144 / 212) */
} PithosWeight;

/* Everything P1 needs for one command list. Built by pithos_forward_plan_init() once
 * and pithos_forward_plan_build() per n (1 on decode, <=64 on prefill). */
typedef struct {
    PithosOp ops[PITHOS_MAX_OPS];
    int nops;
    PithosWeight weights[PITHOS_MAX_WEIGHTS];
    int nweights;
    float* sw; /* F32 norms + conv taps, uploaded at init */
    size_t sw_len;
    size_t o_x, o_out, o_tmp, o_hq, o_big, o_gate, o_fg, o_fu, o_fq, o_sc, o_logits;
    size_t scratch_bytes, kv_bytes, conv_bytes;
    int n, pos0, B, n_ctx;
    int D, hd, nh, nkv, kvd, F, vocab, lc;
    float m_eps;
} PithosForwardPlan;

/* P1 supplies this vtable; P4 wires it from pithos_d3d12.*. The device stays
 * owned by the caller. forward() records and submits exactly one command list
 * and returns 1 on success; x_last may be NULL. */
typedef struct {
    int (*init)(void* dev, const PithosModel* m, int n_ctx, int n_batch, char* info, int infolen);
    int (*forward)(void* dev, const PithosForwardPlan* plan, const float* x, const float* rope,
                   const float* rope_swa, float* logits, float* x_last);
    void (*kv)(void* dev, uint16_t* kc, uint16_t* vc, int r0, int r1, int to_gpu);
    void (*conv)(void* dev, float* conv, int to_gpu);
} PithosGpuOps;

typedef struct PithosForwardCtx PithosForwardCtx;

/* Host-side embedding rows: id >= 0 -> GGUF row; id < 0 -> external row -id-1. */
void pithos_forward_set_embeds(PithosForwardCtx* c, const float* rows, int n);

PithosForwardCtx* pithos_forward_create(const PithosModel* m, void* dev, const PithosGpuOps* ops,
                                        int n_ctx, int n_batch, char* info, int infolen);
void pithos_forward_free(PithosForwardCtx* c);
int pithos_forward_pos(const PithosForwardCtx* c);
int pithos_forward_n_ctx(const PithosForwardCtx* c);
int pithos_forward_lost(const PithosForwardCtx* c);
void pithos_forward_reset(PithosForwardCtx* c);

/* Feed n tokens (chunks of 64 on prefill, one command list per token on decode).
 * Returns logits for the last token owned by c, or NULL when the context is full
 * or the GPU was lost. */
float* pithos_forward(PithosForwardCtx* c, const int* tokens, int n);
int pithos_forward_all(PithosForwardCtx* c, const int* tokens, int n, float* out);
const float* pithos_forward_hidden(const PithosForwardCtx* c);

typedef struct {
    int pos;
    float* conv;
    size_t bytes;
} PithosStateSnapshot;
void pithos_forward_snapshot(const PithosForwardCtx* c, PithosStateSnapshot* s);
void pithos_forward_restore(PithosForwardCtx* c, const PithosStateSnapshot* s);
void pithos_forward_snapshot_free(PithosStateSnapshot* s);
size_t pithos_forward_conv_bytes(const PithosForwardCtx* c);
size_t pithos_forward_kv_bytes(const PithosForwardCtx* c, int n);
int pithos_forward_kv_write(const PithosForwardCtx* c, int n, FILE* f);
int pithos_forward_kv_read(PithosForwardCtx* c, int n, int n_file, FILE* f);

/* Plan helpers (also used by host tests without a GPU). `logits` also emits the
 * final norm and the vocabulary matmul of the last token; prefill chunks that
 * do not need logits skip both, as the Pithos original does. */
int pithos_forward_plan_init(PithosForwardPlan* plan, const PithosModel* m, int n_ctx, int n_batch);
int pithos_forward_plan_build(PithosForwardPlan* plan, const PithosModel* m, int n, int pos0,
                              int logits);

/* xllama bridge: P4 supplies these callbacks from session.cpp; P3 never parses a
 * chat template, speaks HTTP or touches vision. Returns the number of produced
 * tokens, or 0 on failure. out[] includes the sampled continuation, not the prompt. */
typedef struct {
    int (*apply_template)(void* user, const char* prompt, char* out, int cap);
    int (*tokenize)(void* user, const char* text, int* out, int cap);
    int (*detokenize)(void* user, int token, char* out, int cap);
    int (*sample)(void* user, const float* logits, int n_vocab, const void* params);
    void* user;
} PithosBridgeHooks;
int pithos_generate(PithosForwardCtx* c, const PithosBridgeHooks* hooks, const char* prompt,
                    const void* sample_params, int max_tokens, int eos, int* out, int cap);

#ifdef __cplusplus
}
#endif

#endif /* PITHOS_FORWARD_H */
