/* Standalone host check for the Pithos kernel port. No console, no D3D12, no test framework.
 *
 *   cc -std=c99 -Wall -Wextra -O2 -lm -Isrc/bridge/pithos \
 *      src/bridge/pithos/pithos_kernels.c src/bridge/pithos/pithos_kernels_selftest.c \
 *      -o /tmp/opencode/pithos-selftest && /tmp/opencode/pithos-selftest
 *
 * The reference functions below are transcribed from Pithos 39f9b6f src/quant.c
 * (quantize_q8_K_scalar and the GGML_Q6_K branch of dequant_row).
 */
#include "pithos_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            fails++;                                                     \
        }                                                                \
    } while (0)

typedef struct {
    uint8_t ql[128], qh[64], sc[16];
    uint16_t d;
} FileQ6; /* 210 B, packed */
typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
} FileQ8; /* 292 B */

static uint32_t rng_state = 0x12345678u;
static uint32_t rnd(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

static float h2f_ref(uint16_t h) {
    const float s = (h & 0x8000u) ? -1.f : 1.f;
    const unsigned e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0)
        return s * ldexpf((float)m, -24);
    if (e == 31)
        return s * (m ? NAN : INFINITY);
    return s * ldexpf(1.f + (float)m / 1024.f, (int)e - 15);
}

/* Pithos quant.c: quantize_q8_K_scalar */
static void q8_ref(const float* x, FileQ8* y) {
    float amax = 0.f;
    for (int j = 0; j < 256; j++) {
        const float a = fabsf(x[j]);
        if (a > amax)
            amax = a;
    }
    if (amax == 0.f) {
        memset(y, 0, sizeof(*y));
        return;
    }
    const float iscale = 127.f / amax;
    for (int j = 0; j < 256; j++) {
        int v = (int)lrintf(x[j] * iscale);
        y->qs[j] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    for (int j = 0; j < 16; j++) {
        int s = 0;
        for (int l = 0; l < 16; l++)
            s += y->qs[j * 16 + l];
        y->bsums[j] = (int16_t)s;
    }
    y->d = 1.f / iscale;
}

/* Pithos quant.c: dequant_row, GGML_Q6_K branch */
static void q6_ref(const FileQ6* b, float* y) {
    const float d = h2f_ref(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t* sc = (const int8_t*)b->sc;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            const int is = l / 16;
            const int q1 = (int)((int8_t)((ql[l + 0] & 0xF) | ((qh[l] >> 0 & 3) << 4))) - 32;
            const int q2 = (int)((int8_t)((ql[l + 32] & 0xF) | ((qh[l] >> 2 & 3) << 4))) - 32;
            const int q3 = (int)((int8_t)((ql[l + 0] >> 4) | ((qh[l] >> 4 & 3) << 4))) - 32;
            const int q4 = (int)((int8_t)((ql[l + 32] >> 4) | ((qh[l] >> 6 & 3) << 4))) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static void test_layout(void) {
    CHECK(PITHOS_QK_K == 256 && PITHOS_Q8_BYTES == 292 && PITHOS_Q4K_BYTES == 144);
    CHECK(PITHOS_Q6K_FILE_BYTES == 210 && PITHOS_Q6K_GPU_BYTES == 212);
    CHECK(sizeof(FileQ6) == 210 && sizeof(FileQ8) == 292);
    CHECK(PITHOS_Q6_D == 0 && PITHOS_Q6_QL == 4 && PITHOS_Q6_QH == 132 && PITHOS_Q6_SC == 196);
}

static void test_shaders(void) {
    CHECK(PITHOS_SH_COUNT == 13);
    const uint32_t threads[13] = {256, 256, 256, 256, 256, 256, 256, 256, 64, 256, 256, 256, 256};
    for (int k = 0; k < PITHOS_SH_COUNT; k++) {
        const PithosShaderInfo* s = pithos_shader_info((PithosShader)k);
        CHECK(s != NULL);
        if (!s)
            continue;
        CHECK(s->bytes > 100);
        CHECK(s->threads == threads[k]);
        CHECK(s->code && memcmp(s->code, "DXBC", 4) == 0);
        CHECK(strcmp(s->name,
                     (const char*[]){"mm_q4_K", "mm_q6_K", "mv_q4_K", "mv_q6_K", "resid_norm",
                                     "quant", "silu_quant", "shortconv", "attn_prep", "attention",
                                     "conv_chunk", "conv_state", "attn_chunk"}[k]) == 0);
    }
    CHECK(pithos_shader_info((PithosShader)PITHOS_SH_COUNT) == NULL);
}

static void test_q6_repack(void) {
    for (int iter = 0; iter < 64; iter++) {
        FileQ6 src;
        for (size_t i = 0; i < sizeof(src); i++)
            ((uint8_t*)&src)[i] = (uint8_t)rnd();
        src.d = (uint16_t)(0x3800u | (rnd() & 0x7ffu)); /* finite normal half */
        unsigned char gpu[PITHOS_Q6K_GPU_BYTES];
        float got[256], want[256];
        pithos_repack_q6k(&src, gpu, 1);
        pithos_dequant_q6k_block(gpu, got);
        q6_ref(&src, want);
        for (int i = 0; i < 256; i++) {
            const float tol = 1e-5f * (1.f + fabsf(want[i]));
            CHECK(fabsf(got[i] - want[i]) <= tol);
        }
        CHECK(memcmp(gpu + 2, "\0\0", 2) == 0);
        CHECK(memcmp(gpu + PITHOS_Q6_QL, src.ql, 128) == 0);
        CHECK(memcmp(gpu + PITHOS_Q6_QH, src.qh, 64) == 0);
        CHECK(memcmp(gpu + PITHOS_Q6_SC, src.sc, 16) == 0);
        CHECK(memcmp(gpu, &src.d, 2) == 0);
    }
}

static void test_q8_quant(void) {
    for (int iter = 0; iter < 64; iter++) {
        float x[256];
        for (int i = 0; i < 256; i++)
            x[i] = (float)((int)(rnd() % 20001) - 10000) * 0.001f;
        if (iter == 0)
            memset(x, 0, sizeof(x)); /* the amax == 0 branch */
        if (iter == 1)
            x[7] = 1.f; /* a single nonzero amax */
        FileQ8 want;
        unsigned char got[PITHOS_Q8_BYTES];
        q8_ref(x, &want);
        pithos_quant_q8k_block(x, got);
        CHECK(memcmp(&want, got, sizeof(want)) == 0);
        /* the GPU quant_block writes d + qs only; its bsums are scratch, not used by the matmuls */
        CHECK(memcmp(got + PITHOS_Q8_D, &want.d, 4) == 0);
        CHECK(memcmp(got + PITHOS_Q8_QS, want.qs, 256) == 0);
    }
    float row[512];
    unsigned char out[2 * PITHOS_Q8_BYTES];
    for (int i = 0; i < 512; i++)
        row[i] = (float)((int)(rnd() % 1000) - 500) * 0.01f;
    pithos_quant_q8k_row(row, 512, out);
    FileQ8 a, b;
    q8_ref(row, &a);
    q8_ref(row + 256, &b);
    CHECK(memcmp(out, &a, sizeof(a)) == 0);
    CHECK(memcmp(out + PITHOS_Q8_BYTES, &b, sizeof(b)) == 0);
}

static void test_plan(void) {
    PithosPlan p;
    pithos_plan_init(&p);
    PithosMatmul j;
    memset(&j, 0, sizeof(j));
    j.w_va = 1;
    j.x_va = 2;
    j.o_va = 3;
    j.rows = 1024;
    j.nb = 1;
    j.wrow = 144;
    j.orow = 1024;
    j.kernel = 0;
    j.nt = 1;
    CHECK(pithos_plan_matmul(&p, &j, 1));
    CHECK(p.count == 1 && p.items[0].shader == PITHOS_SH_MV_Q4_K);
    CHECK(p.items[0].groups[0] == 128 && p.items[0].groups[1] == 1);
    CHECK(p.items[0].c[0] == 1024 && p.items[0].c[4] == 292);
    j.nt = 64;
    CHECK(pithos_plan_matmul(&p, &j, 1));
    CHECK(p.count == 2 && p.items[1].shader == PITHOS_SH_MM_Q4_K);
    CHECK(p.items[1].groups[0] == 16 && p.items[1].groups[1] == 1);
    j.kernel = 1;
    j.mv = 1;
    j.nt = 1;
    CHECK(pithos_plan_matmul(&p, &j, 1));
    CHECK(p.items[2].shader == PITHOS_SH_MV_Q6_K);
    pithos_plan_free(&p);
    CHECK(p.count == 0 && p.capacity == 0 && p.items == NULL);
}

static PithosMatmul mat(uint32_t rows, uint8_t kernel) {
    PithosMatmul m;
    memset(&m, 0, sizeof(m));
    m.rows = rows;
    m.nb = 1;
    m.wrow = kernel ? 212 : 144;
    m.kernel = kernel;
    return m;
}

static void test_forward_plan(void) {
    PithosPlan p;
    pithos_plan_init(&p);
    PithosForwardDesc d;
    memset(&d, 0, sizeof(d));
    d.D = 256;
    d.hd = 64;
    d.kvd = 64;
    d.nh = 4;
    d.nkv = 2;
    d.n_ctx = 128;
    d.pos0 = 3;
    d.n = 1;
    d.nb = 1;
    d.eps_bits = pithos_fbits(1e-5f);
    d.scale_bits = pithos_fbits(0.125f);
    d.rope_off = 4 * d.n * d.D;
    d.rope_swa_off = PITHOS_NONE;
    d.final_norm = 128;
    d.o_hq = 256;
    d.o_big = 512;
    d.o_gate = 1024;
    d.o_tmp = 2048;
    d.o_out = 4096;
    d.o_fg = 8192;
    d.o_fu = 16384;
    d.o_fq = 32768;
    d.o_sc = 65536;
    d.o_logits = 131072;
    d.kv_half = 128 * 128 * 64 * 2;
    d.sva = 0x100000000ull;
    d.output = mat(32000, 1);
    d.output.w_va = 0x500000000ull;

    PithosForwardLayer layers[2];
    memset(layers, 0, sizeof(layers));
    layers[0].is_attn = 1;
    layers[0].attn_idx = 0;
    layers[0].attn_norm = 0;
    layers[0].ffn_norm = 256;
    layers[0].post_op = PITHOS_NONE;
    layers[0].post_ffn = PITHOS_NONE;
    layers[0].q_norm = 512;
    layers[0].k_norm = 576;
    layers[0].wq = mat(256, 1);
    layers[0].wk = mat(256, 1);
    layers[0].wv = mat(256, 1);
    layers[0].wo = mat(256, 1);
    layers[0].w_gate = mat(512, 1);
    layers[0].w_up = mat(512, 1);
    layers[0].w_down = mat(256, 1);
    layers[1].is_attn = 0;
    layers[1].conv_idx = 0;
    layers[1].lc = 4;
    layers[1].attn_norm = 640;
    layers[1].ffn_norm = 896;
    layers[1].conv_w = 1152;
    layers[1].post_op = PITHOS_NONE;
    layers[1].post_ffn = PITHOS_NONE;
    layers[1].in_proj = mat(768, 0);
    layers[1].out_proj = mat(256, 0);
    layers[1].w_gate = mat(512, 0);
    layers[1].w_up = mat(512, 0);
    layers[1].w_down = mat(256, 0);

    CHECK(pithos_plan_forward(&p, &d, layers, 2));
    /* resid, 3 qkv mv, prep, attn, quant, wo, resid, gate, up, silu, down, resid,
     * in_proj, shortconv, out_proj, resid, gate, up, silu, down, resid, output mv */
    CHECK(p.count == 24);
    if (p.count == 24) {
        CHECK(p.items[0].shader == PITHOS_SH_RESID_NORM && p.items[0].c[1] == 0 &&
              p.items[0].c[3] == 256);
        CHECK(p.items[1].shader == PITHOS_SH_MV_Q6_K && p.items[1].b.u0 == d.sva + d.o_big);
        CHECK(p.items[4].shader == PITHOS_SH_ATTN_PREP && p.items[4].groups[0] == 6);
        CHECK(p.items[5].shader == PITHOS_SH_ATTENTION && p.items[5].c[9] == d.pos0 + 1);
        CHECK(p.items[6].shader == PITHOS_SH_QUANT && p.items[6].c[0] == d.o_tmp);
        CHECK(p.items[p.count - 1].shader == PITHOS_SH_MV_Q6_K &&
              p.items[p.count - 1].b.u0 == d.sva + d.o_logits);
    }
    pithos_plan_free(&p);
}

int main(void) {
    test_layout();
    test_shaders();
    test_q6_repack();
    test_q8_quant();
    test_plan();
    test_forward_plan();
    if (fails) {
        fprintf(stderr, "%d failure(s)\n", fails);
        return 1;
    }
    puts("pithos kernels selftest: ok");
    return 0;
}
