/* pithos_kernels.h - C contract for the Pithos 39f9b6f D3D12 compute kernels.
 *
 * Pure C (no Windows headers, no COM) so it compiles on the Linux host for tests. P1/P3 own the
 * device, resources and command list; this module owns only the shader bytecode, the layouts, the
 * quantization/repack math and the dispatch records. See
 * Plano/Agentes/OneS-GPU/60-PITHOS-PORT/p2-contract.md for the full binding and pass-order table.
 *
 * Upstream: Pithos (MIT, Copyright (c) 2026 benmaster82), src/kernels_dx*.hlsl, src/gpu_d3d12.c,
 * src/quant.c at commit 39f9b6fab021ec610844d1ae4b3cb30721d4af1c.
 */
#ifndef XLLAMA_PITHOS_KERNELS_H
#define XLLAMA_PITHOS_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ layout constants */
#define PITHOS_QK_K 256u
#define PITHOS_Q8_BYTES 292u /* sizeof(block_q8_K): d, qs[256], bsums[16] */
#define PITHOS_Q8_D 0u
#define PITHOS_Q8_QS 4u
#define PITHOS_Q4K_BYTES 144u
#define PITHOS_Q6K_FILE_BYTES 210u /* GGUF block_q6_K: ql[128] qh[64] sc[16] d[2] */
#define PITHOS_Q6K_GPU_BYTES 212u  /* Pithos repack: d[2] pad[2] ql[128] qh[64] sc[16] */
#define PITHOS_Q6_D 0u
#define PITHOS_Q6_QL 4u
#define PITHOS_Q6_QH 132u
#define PITHOS_Q6_SC 196u
#define PITHOS_MV_TOKENS 12u /* nt < 12 (or bidir) selects the 8x32 decode kernel */
#define PITHOS_NONE 0xffffffffu
#define PITHOS_MAX_JOBS 16u
#define PITHOS_CB_WORDS 16u /* b0: 16 root 32-bit constants */

/* root signature: b0 constants, t0/t1 SRV, u0/u1/u2 UAV (one signature for all 13 kernels) */
enum {
    PITHOS_ROOT_CONST = 0,
    PITHOS_ROOT_T0 = 1,
    PITHOS_ROOT_T1 = 2,
    PITHOS_ROOT_U0 = 3,
    PITHOS_ROOT_U1 = 4,
    PITHOS_ROOT_U2 = 5,
    PITHOS_ROOT_COUNT = 6
};

/* Index order matches gpu_d3d12.c: code[] then tcode[]. */
typedef enum {
    PITHOS_SH_MM_Q4_K = 0,
    PITHOS_SH_MM_Q6_K,
    PITHOS_SH_MV_Q4_K,
    PITHOS_SH_MV_Q6_K,
    PITHOS_SH_RESID_NORM,
    PITHOS_SH_QUANT,
    PITHOS_SH_SILU_QUANT,
    PITHOS_SH_SHORTCONV,
    PITHOS_SH_ATTN_PREP,
    PITHOS_SH_ATTENTION,
    PITHOS_SH_CONV_CHUNK,
    PITHOS_SH_CONV_STATE,
    PITHOS_SH_ATTN_CHUNK,
    PITHOS_SH_COUNT
} PithosShader;

typedef struct {
    const char* name;
    const unsigned char* code;
    size_t bytes;
    uint16_t threads; /* numthreads(X,1,1): 256 for most, 64 for attn_prep */
} PithosShaderInfo;

const PithosShaderInfo* pithos_shader_info(PithosShader k);

/* ------------------------------------------------------------------ dispatch records */
/* GPU virtual addresses. 0 means "not bound"; the caller sets the registers on the root signature
 * in the order PITHOS_ROOT_*. A record does not own any resource. */
typedef struct {
    uint64_t t0, t1, u0, u1, u2;
} PithosBindings;

typedef struct {
    PithosShader shader;
    uint32_t c[PITHOS_CB_WORDS]; /* b0, unused words are zero */
    uint32_t groups[3];          /* Dispatch(groups[0], groups[1], groups[2]) */
    PithosBindings b;
} PithosDispatch;

typedef struct {
    PithosDispatch* items;
    int count, capacity;
} PithosPlan;

void pithos_plan_init(PithosPlan* p);
void pithos_plan_free(PithosPlan* p);
PithosDispatch* pithos_plan_push(PithosPlan* p, int* ok);

/* ------------------------------------------------------------------ matmul (kernels_dx.hlsl) */
typedef struct {
    uint64_t w_va, x_va, o_va; /* W rows, Q8_K X rows, f32 output rows */
    uint32_t rows, nb, nt, wrow, orow;
    uint8_t kernel; /* 0 = Q4_K, 1 = Q6_K (repacked 212 B) */
    uint8_t mv;     /* 0 = auto (Pithos rule), 1 = force mv, 2 = force mm */
} PithosMatmul;

/* b0 = {rows, nb, nt, wrow, nb*292, orow}; mv groups = ((rows+7)/8, nt, 1), mm =
 * ((rows+63)/64, (nt+63)/64, 1).  t0 = W, u1 = X, u0 = O. */
int pithos_plan_matmul(PithosPlan* p, const PithosMatmul* jobs, int n);

/* ------------------------------------------------------------------ token kernels */
/* All token kernels bind t0 = small weights, t1 = per-token input, u0 = scratch, u1 = KV, u2 =
 * conv state, and are followed by a UAV barrier in the caller's command list. */
void pithos_plan_resid(PithosPlan* p, uint32_t D, uint32_t o_x, uint32_t o_out, uint32_t o_hq,
                       uint32_t mode, uint32_t post, uint32_t norm, uint32_t eps_bits, uint32_t n,
                       PithosBindings b);
void pithos_plan_quant(PithosPlan* p, uint32_t in, uint32_t q, uint32_t row_bytes, uint32_t qrow,
                       uint32_t nb, uint32_t n, PithosBindings b);
void pithos_plan_silu_quant(PithosPlan* p, uint32_t gate, uint32_t up, uint32_t q, uint32_t F,
                            uint32_t n, PithosBindings b);
void pithos_plan_shortconv(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t q, uint32_t lc,
                           uint32_t wo, uint32_t state, uint32_t nb, PithosBindings b);
void pithos_plan_conv_chunk(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t q, uint32_t lc,
                            uint32_t wo, uint32_t state, uint32_t nb, uint32_t n, PithosBindings b);
void pithos_plan_conv_state(PithosPlan* p, uint32_t D, uint32_t bcx, uint32_t n, uint32_t lc,
                            uint32_t state, uint32_t nb, PithosBindings b);
void pithos_plan_attn_prep(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t D, uint32_t kvd,
                           uint32_t q_norm, uint32_t k_norm, uint32_t rope, uint32_t eps_bits,
                           uint32_t krow, uint32_t kv_half, uint32_t nh, uint32_t nkv, uint32_t n,
                           PithosBindings b);
void pithos_plan_attention(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t gate, uint32_t out,
                           uint32_t kbase, uint32_t kv_half, uint32_t kvd, uint32_t scores,
                           uint32_t j0, uint32_t npos, uint32_t nh, uint32_t nkv, uint32_t n_ctx,
                           uint32_t scale_bits, PithosBindings b);
void pithos_plan_attn_chunk(PithosPlan* p, uint32_t hd, uint32_t qkv, uint32_t gate, uint32_t out,
                            uint32_t kbase, uint32_t kv_half, uint32_t kvd, uint32_t bidir_end,
                            uint32_t pos0, uint32_t swa_window, uint32_t nh, uint32_t nkv,
                            uint32_t n_ctx, uint32_t scale_bits, uint32_t D, uint32_t n,
                            PithosBindings b);

/* ------------------------------------------------------------------ whole-forward plan */
typedef struct {
    uint32_t D, hd, kvd, nh, nkv, n_ctx;
    uint32_t pos0, n, nb;
    uint32_t eps_bits, scale_bits, swa_window, rope_off, rope_swa_off, final_norm;
    uint32_t o_x, o_out, o_tmp, o_hq, o_big, o_gate, o_fg, o_fu, o_fq, o_sc, o_logits;
    uint32_t kv_half;    /* bytes of the key half of the KV buffer */
    int bidir;           /* bidirectional stack: force mv matmuls, attention sees the chunk */
    uint64_t sva;        /* scratch GPU VA; all offsets above are relative to it */
    PithosBindings tok;  /* t0/t1/u1/u2 from dx_dense_forward; u0 is replaced by sva */
    PithosMatmul output; /* w_va/orow set, x_va/o_va filled by the builder */
} PithosForwardDesc;

typedef struct {
    int is_attn, has_gate, is_swa;
    uint32_t attn_idx, conv_idx, lc;
    uint32_t attn_norm, ffn_norm, post_op, post_ffn, q_norm, k_norm, conv_w; /* SW byte offsets */
    PithosMatmul wq, wk, wv, wo, gate, in_proj, out_proj, w_gate, w_up, w_down;
} PithosForwardLayer;

/* Reproduces dx_dense_forward's pass order exactly (including the UAV barriers, which the
 * caller must emit after each token dispatch and after each group of matmuls, as in Pithos). */
int pithos_plan_forward(PithosPlan* p, const PithosForwardDesc* d, const PithosForwardLayer* layers,
                        int n_layer);

/* ------------------------------------------------------------------ host-side math (tests) */
uint32_t pithos_fbits(float f);
float pithos_f16_to_f32(uint16_t h);

/* 210 -> 212 bytes per block: d[2] + 2 pad + ql[128] + qh[64] + sc[16]. */
void pithos_repack_q6k(const void* src, void* dst, size_t blocks);

/* Pithos quantize_q8_K / GPU quant_block: per 256 values, d = amax/127, qs = round(x/d) clamped
 * to [-127,127], bsums = 16 sums of 16 qs. No bsums are written by the GPU kernel. */
void pithos_quant_q8k_block(const float* x, void* dst);
void pithos_quant_q8k_row(const float* x, int K, void* dst);

/* Reference dequant of one repacked Q6_K block (256 floats), for parity tests. */
void pithos_dequant_q6k_block(const unsigned char* gpu_block, float* out);

#ifdef __cplusplus
}
#endif
#endif /* XLLAMA_PITHOS_KERNELS_H */
