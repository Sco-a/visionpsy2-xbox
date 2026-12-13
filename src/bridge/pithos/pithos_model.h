/* pithos_model.h - LFM2.5-1.2B Q4_K_M model description.
 *
 * Adapted from Pithos.X (src/model.h, src/gguf.h), commit 39f9b6f, MIT license.
 *
 * Copyright (c) 2026 benmaster82
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * This file describes the dense LFM2 hybrid used by LFM2.5-1.2B-Instruct-Q4_K_M
 * (16 blocks: 6 GQA attention, 10 short-conv). No MoE / DeltaNet / Inkling paths
 * are carried over. The GGUF mapping is zero-copy; pithos_model_free unmaps it.
 * No weights are embedded in this source or in the repository.
 */
#ifndef PITHOS_MODEL_H
#define PITHOS_MODEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Verified from LFM2.5-1.2B-Instruct-Q4_K_M.gguf (arch "lfm2"). */
enum {
    PITHOS_LFM25_N_LAYER = 16,
    PITHOS_LFM25_DIM = 2048,
    PITHOS_LFM25_N_HEAD = 32,
    PITHOS_LFM25_N_KV_HEAD = 8,
    PITHOS_LFM25_HEAD_DIM = 64,
    PITHOS_LFM25_FF = 8192,
    PITHOS_LFM25_VOCAB = 65536,
    PITHOS_LFM25_LCACHE = 3,
    PITHOS_LFM25_N_ATTN = 6, /* head_count_kv[l] == 8: layers 2,5,8,10,12,14 */
    PITHOS_LFM25_N_CONV = 10,
    PITHOS_F_QK_K = 256
};

/* ggml tensor types used by this profile (same numbers as ggml). */
enum { PITHOS_GT_F32 = 0, PITHOS_GT_F16 = 1, PITHOS_GT_Q4_K = 12, PITHOS_GT_Q6_K = 14 };

/* A matrix in the GGUF mapping. row_bytes is the packed size of one row. */
typedef struct {
    uint32_t type;
    const uint8_t* data;
    int rows, cols; /* rows = output dim, cols = input dim */
    size_t row_bytes;
} PithosMat;

typedef struct {
    int is_attn, attn_idx, conv_idx;
    const float *attn_norm, *ffn_norm; /* [dim] */
    const float *q_norm, *k_norm;      /* attention only, [head_dim] */
    const float* conv_w;               /* shortconv only, [dim][l_cache] */
    PithosMat wq, wk, wv, wo;          /* attention: [dim][qd] [dim][kvd] x2 [dim][qd] */
    PithosMat in_proj, out_proj;       /* shortconv: [dim][3*dim], [dim][dim] */
    PithosMat w_gate, w_up, w_down;    /* dense FFN: [ff][dim], [ff][dim], [dim][ff] */
} PithosLayer;

typedef struct {
    char arch[16];
    int n_layer, dim, n_head, n_kv_head, head_dim, ff, n_vocab, l_cache;
    int n_attn, n_conv;
    int add_bos, bos, eos;
    float eps, rope_base;
    PithosMat embed, output; /* output aliases embed when untied (no output.weight) */
    const float* final_norm; /* token_embd_norm.weight / output_norm.weight */
    PithosLayer layers[PITHOS_LFM25_N_LAYER];
    /* private: GGUF mapping */
    void* map_data;
    uint64_t map_size;
    void *h_file, *h_map;
    int fd;
} PithosModel;

/* Load and validate a dense LFM2/LFM2.5 GGUF. Returns 1 on success, 0 with err set. */
int pithos_model_load(PithosModel* m, const char* path, char* err, int errlen);
void pithos_model_free(PithosModel* m);
/* Check the LFM2.5-1.2B profile without a file (used by host tests / P4 admission). */
int pithos_model_validate(const PithosModel* m, char* err, int errlen);
/* Packed bytes of a matrix, and one decoded row (embedding readback on the host). */
size_t pithos_mat_bytes(const PithosMat* mat);
void pithos_dequant_row(const PithosMat* mat, int row, float* dst);
/* Bytes per KV token: n_attn * n_ctx * n_kv_head * head_dim * 2 (K) * 2 (K+V f16). */
size_t pithos_kv_bytes(const PithosModel* m, int n_ctx);
/* Short-conv recurrent state: n_conv * (l_cache - 1) * dim floats. */
size_t pithos_conv_bytes(const PithosModel* m);

#ifdef __cplusplus
}
#endif

#endif /* PITHOS_MODEL_H */
