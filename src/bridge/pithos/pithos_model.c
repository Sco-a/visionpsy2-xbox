/* pithos_model.c - zero-copy GGUF (v2/v3) reader and LFM2.5-1.2B model load.
 *
 * Adapted from Pithos.X (src/gguf.c, src/model.c, src/quant.c), commit 39f9b6f,
 * MIT license. Copyright (c) 2026 benmaster82. See pithos_model.h for the full
 * MIT notice. No weights are copied into this repository.
 */
#include "pithos_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

/* ------------------------------------------------------------------ mapping */

static int pm_map(PithosModel* m, const char* path) {
    memset(m, 0, sizeof(*m));
#if defined(_WIN32)
    wchar_t wpath[1024];
    int n = MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 1024);
    if (!n)
        return 0;
    #ifdef PITHOS_UWP
    CREATEFILE2_EXTENDED_PARAMETERS ep;
    memset(&ep, 0, sizeof(ep));
    ep.dwSize = sizeof(ep);
    ep.dwFileAttributes = FILE_ATTRIBUTE_NORMAL;
    ep.dwFileFlags = FILE_FLAG_RANDOM_ACCESS;
    HANDLE hf = CreateFile2(wpath, GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, &ep);
    #else
    HANDLE hf = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    #endif
    if (hf == INVALID_HANDLE_VALUE)
        return 0;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz)) {
        CloseHandle(hf);
        return 0;
    }
    #ifdef PITHOS_UWP
    HANDLE hm = CreateFileMappingFromApp(hf, NULL, PAGE_READONLY, 0, NULL);
    void* p = hm ? MapViewOfFileFromApp(hm, FILE_MAP_READ, 0, 0) : NULL;
    #else
    HANDLE hm = CreateFileMappingW(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    void* p = hm ? MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0) : NULL;
    #endif
    if (!p) {
        if (hm)
            CloseHandle(hm);
        CloseHandle(hf);
        return 0;
    }
    m->map_data = p;
    m->map_size = (uint64_t)sz.QuadPart;
    m->h_file = hf;
    m->h_map = hm;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        close(fd);
        return 0;
    }
    m->map_data = p;
    m->map_size = (uint64_t)st.st_size;
    m->fd = fd;
#endif
    return 1;
}

static void pm_unmap(PithosModel* m) {
#if defined(_WIN32)
    if (m->map_data)
        UnmapViewOfFile((LPCVOID)m->map_data);
    if (m->h_map)
        CloseHandle((HANDLE)m->h_map);
    if (m->h_file)
        CloseHandle((HANDLE)m->h_file);
#else
    if (m->map_data)
        munmap((void*)m->map_data, (size_t)m->map_size);
    if (m->fd > 0)
        close(m->fd);
#endif
    m->map_data = NULL;
    m->map_size = 0;
    m->h_file = m->h_map = NULL;
    m->fd = 0;
}

/* ------------------------------------------------------------------ GGUF */

enum {
    PM_T_U8 = 0,
    PM_T_I8,
    PM_T_U16,
    PM_T_I16,
    PM_T_U32,
    PM_T_I32,
    PM_T_F32,
    PM_T_BOOL,
    PM_T_STR,
    PM_T_ARR,
    PM_T_U64,
    PM_T_I64,
    PM_T_F64
};

typedef struct {
    const uint8_t *p, *end;
    const uint8_t* base;
    int ok;
} PmRd;

static uint64_t rd_u64(PmRd* r) {
    uint64_t v = 0;
    if (r->p + 8 > r->end) {
        r->ok = 0;
        return 0;
    }
    memcpy(&v, r->p, 8);
    r->p += 8;
    return v;
}
static uint32_t rd_u32(PmRd* r) {
    uint32_t v = 0;
    if (r->p + 4 > r->end) {
        r->ok = 0;
        return 0;
    }
    memcpy(&v, r->p, 4);
    r->p += 4;
    return v;
}
static const char* rd_str(PmRd* r, uint64_t* len) {
    uint64_t n = rd_u64(r);
    *len = n;
    if (!r->ok || n > (uint64_t)(r->end - r->p)) {
        r->ok = 0;
        return NULL;
    }
    const char* s = (const char*)r->p;
    r->p += n;
    return s;
}
static uint64_t scalar_size(uint32_t t) {
    switch (t) {
    case PM_T_U8:
    case PM_T_I8:
    case PM_T_BOOL:
        return 1;
    case PM_T_U16:
    case PM_T_I16:
        return 2;
    case PM_T_U32:
    case PM_T_I32:
    case PM_T_F32:
        return 4;
    case PM_T_U64:
    case PM_T_I64:
    case PM_T_F64:
        return 8;
    default:
        return 0;
    }
}
static int64_t scalar_int(const uint8_t* p, uint32_t t) {
    switch (t) {
    case PM_T_U8:
    case PM_T_I8:
    case PM_T_BOOL:
        return *(const int8_t*)p;
    case PM_T_U16:
        return *(const uint16_t*)p;
    case PM_T_I16:
        return *(const int16_t*)p;
    case PM_T_U32:
        return *(const uint32_t*)p;
    case PM_T_I32:
        return *(const int32_t*)p;
    case PM_T_U64:
        return *(const int64_t*)p;
    case PM_T_I64:
        return *(const int64_t*)p;
    case PM_T_F32: {
        float f;
        memcpy(&f, p, 4);
        return (int64_t)f;
    }
    default:
        return 0;
    }
}
static double scalar_float(const uint8_t* p, uint32_t t) {
    float f;
    if (t == PM_T_F32) {
        memcpy(&f, p, 4);
        return f;
    }
    return (double)scalar_int(p, t);
}
static void pm_skip(PmRd* r, uint32_t t) {
    if (t == PM_T_STR) {
        uint64_t n;
        rd_str(r, &n);
        return;
    }
    if (t == PM_T_ARR) {
        uint32_t at = rd_u32(r);
        uint64_t n = rd_u64(r);
        if (at == PM_T_STR || at == PM_T_ARR) {
            for (uint64_t i = 0; i < n && r->ok; i++)
                pm_skip(r, at);
        } else {
            uint64_t sz = scalar_size(at);
            if (!sz || n > (uint64_t)(r->end - r->p) / sz || !r->ok) {
                r->ok = 0;
                return;
            }
            r->p += (size_t)(n * sz);
        }
        return;
    }
    uint64_t sz = scalar_size(t);
    if (!sz || r->p + sz > r->end) {
        r->ok = 0;
        return;
    }
    r->p += (size_t)sz;
}

typedef struct {
    PmRd r;
    uint64_t n_tensors;
    const uint8_t* data_start;
} PmGguf;

typedef struct {
    char name[96];
    uint32_t type;
    int64_t ne[4];
    uint64_t offset;
    const uint8_t* data;
} PmTensor;

typedef struct {
    uint64_t count;
    uint32_t elem_type;
    const uint8_t* elems;
} PmArray;

static int pm_open(PmGguf* g, const PithosModel* m, char* err, int errlen) {
    const uint8_t* base = m->map_data;
    if (m->map_size < 24 || memcmp(base, "GGUF", 4)) {
        snprintf(err, (size_t)errlen, "not a GGUF file");
        return 0;
    }
    uint32_t version;
    memcpy(&version, base + 4, 4);
    if (version < 2 || version > 3) {
        snprintf(err, (size_t)errlen, "unsupported GGUF version %u", version);
        return 0;
    }
    memcpy(&g->n_tensors, base + 8, 8);
    uint64_t n_kv;
    memcpy(&n_kv, base + 16, 8);
    g->r.base = base;
    g->r.p = base + 24;
    g->r.end = base + m->map_size;
    g->r.ok = 1;
    if (g->n_tensors > 100000 || n_kv > 100000) {
        snprintf(err, (size_t)errlen, "implausible GGUF counts");
        return 0;
    }
    for (uint64_t i = 0; i < n_kv && g->r.ok; i++) {
        uint64_t n;
        if (!rd_str(&g->r, &n))
            break;
        pm_skip(&g->r, rd_u32(&g->r));
    }
    if (!g->r.ok) {
        snprintf(err, (size_t)errlen, "truncated GGUF metadata");
        return 0;
    }
    /* The tensor info table follows the metadata immediately; only the tensor
     * data section is aligned (by general.alignment, default 32). */
    g->data_start = NULL;
    return 1;
}

static int pm_tensor(PmGguf* g, const char* name, PmTensor* out) {
    PmRd r = g->r; /* sequential scan; GGUF tensor order is by name in this profile */
    for (uint64_t i = 0; i < g->n_tensors && r.ok; i++) {
        uint64_t n;
        const char* nm = rd_str(&r, &n);
        if (!nm)
            break;
        uint32_t nd = rd_u32(&r);
        if (nd > 4) {
            r.ok = 0;
            break;
        }
        int64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t v = rd_u64(&r);
            ne[d] = (int64_t)v;
        }
        uint32_t type = rd_u32(&r);
        uint64_t off = rd_u64(&r);
        if (n == strlen(name) && !memcmp(nm, name, (size_t)n)) {
            memset(out, 0, sizeof(*out));
            snprintf(out->name, sizeof(out->name), "%s", nm);
            out->type = type;
            memcpy(out->ne, ne, sizeof(ne));
            out->offset = off;
            return 1;
        }
    }
    return 0;
}

/* Metadata lookup is a fresh scan each time (34 keys, 148 tensors: negligible). */
typedef struct {
    const char* key;
    uint32_t type;
    const uint8_t* val;
    uint64_t n;
    PmArray arr;
} PmKV;

static int pm_kv(PmGguf* g, const PithosModel* m, const char* key, PmKV* out) {
    PmRd r;
    const uint8_t* base = (const uint8_t*)m->map_data;
    r.base = base;
    r.p = base + 24;
    r.end = base + m->map_size;
    r.ok = 1;
    uint64_t n_kv;
    memcpy(&n_kv, base + 16, 8);
    for (uint64_t i = 0; i < n_kv && r.ok; i++) {
        uint64_t n;
        const char* k = rd_str(&r, &n);
        if (!k)
            break;
        uint32_t t = rd_u32(&r);
        if (n == strlen(key) && !memcmp(k, key, (size_t)n)) {
            memset(out, 0, sizeof(*out));
            out->key = k;
            out->type = t;
            if (t == PM_T_ARR) {
                out->arr.elem_type = rd_u32(&r);
                out->arr.count = rd_u64(&r);
                out->arr.elems = r.p;
            } else {
                out->val = r.p;
                out->n = scalar_size(t);
            }
            return 1;
        }
        pm_skip(&r, t);
    }
    return 0;
}

static int64_t pm_int(PmGguf* g, const PithosModel* m, const char* key, int64_t def) {
    PmKV kv;
    if (!pm_kv(g, m, key, &kv) || !kv.n)
        return def;
    return scalar_int(kv.val, kv.type);
}
static float pm_float(PmGguf* g, const PithosModel* m, const char* key, float def) {
    PmKV kv;
    if (!pm_kv(g, m, key, &kv) || !kv.n)
        return def;
    return (float)scalar_float(kv.val, kv.type);
}
static const char* pm_str(PmGguf* g, const PithosModel* m, const char* key, uint64_t* len) {
    PmKV kv;
    if (!pm_kv(g, m, key, &kv) || kv.type != PM_T_STR || !kv.val)
        return NULL;
    memcpy(len, kv.val, 8);
    if (*len > m->map_size)
        return NULL;
    return (const char*)kv.val + 8;
}

static int pm_block_bytes(uint32_t t) {
    switch (t) {
    case PITHOS_GT_F32:
        return 4;
    case PITHOS_GT_F16:
        return 2;
    case PITHOS_GT_Q4_K:
        return 144;
    case PITHOS_GT_Q6_K:
        return 210;
    default:
        return 0;
    }
}

static size_t pm_row_bytes(uint32_t t, int cols) {
    int bs = (t == PITHOS_GT_F32 || t == PITHOS_GT_F16) ? 1 : PITHOS_F_QK_K;
    if (t != PITHOS_GT_F32 && t != PITHOS_GT_F16 && cols % bs)
        return 0;
    return (size_t)(cols / bs) * (size_t)pm_block_bytes(t);
}

/* Resolve a tensor into a matrix; every row must be fully inside the mapping. */
static int pm_mat(PmGguf* g, const PithosModel* m, const char* name, PithosMat* out, int required,
                  char* err, int errlen) {
    memset(out, 0, sizeof(*out));
    PmTensor t;
    if (!pm_tensor(g, name, &t)) {
        if (required)
            snprintf(err, (size_t)errlen, "missing tensor %s", name);
        return 0;
    }
    if (t.ne[2] != 1 || t.ne[3] != 1 || t.ne[0] <= 0 || t.ne[1] <= 0) {
        snprintf(err, (size_t)errlen, "tensor %s: unsupported shape", name);
        return 0;
    }
    size_t rb = pm_row_bytes(t.type, (int)t.ne[0]);
    if (!rb) {
        snprintf(err, (size_t)errlen, "tensor %s: unsupported type %u", name, t.type);
        return 0;
    }
    uint64_t bytes = rb * (uint64_t)t.ne[1];
    uint64_t start = (uint64_t)(g->data_start - (const uint8_t*)m->map_data) + t.offset;
    if (start > m->map_size || bytes > m->map_size - start) {
        snprintf(err, (size_t)errlen, "tensor %s: outside file", name);
        return 0;
    }
    out->type = t.type;
    out->data = g->data_start + t.offset;
    out->cols = (int)t.ne[0];
    out->rows = (int)t.ne[1];
    out->row_bytes = rb;
    return 1;
}

static const float* pm_f32(PmGguf* g, const PithosModel* m, const char* name, int n, char* err,
                           int errlen) {
    PmTensor t;
    if (!pm_tensor(g, name, &t)) {
        snprintf(err, (size_t)errlen, "missing tensor %s", name);
        return NULL;
    }
    if (t.type != PITHOS_GT_F32 || t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] != n) {
        snprintf(err, (size_t)errlen, "tensor %s: expected F32[%d]", name, n);
        return NULL;
    }
    uint64_t start = (uint64_t)(g->data_start - (const uint8_t*)m->map_data) + t.offset;
    if (start > m->map_size || (uint64_t)n * 4 > m->map_size - start) {
        snprintf(err, (size_t)errlen, "tensor %s: outside file", name);
        return NULL;
    }
    return (const float*)(g->data_start + t.offset);
}

int pithos_model_load(PithosModel* m, const char* path, char* err, int errlen) {
    if (err && errlen)
        err[0] = 0;
    if (!pm_map(m, path)) {
        if (err && errlen)
            snprintf(err, (size_t)errlen, "cannot map %s", path);
        return 0;
    }
    PmGguf g;
    if (!pm_open(&g, m, err, errlen))
        goto fail;
    /* Walk the tensor table with a local cursor so pm_tensor() can still scan
     * it from the beginning; only the data section is aligned. */
    PmRd table = g.r;
    for (uint64_t i = 0; i < g.n_tensors && table.ok; i++) {
        uint64_t n;
        if (!rd_str(&table, &n))
            break;
        uint32_t nd = rd_u32(&table);
        if (nd > 4) {
            table.ok = 0;
            break;
        }
        for (uint32_t d = 0; d < nd; d++)
            rd_u64(&table);
        rd_u32(&table); /* type */
        rd_u64(&table); /* offset */
    }
    if (!table.ok) {
        snprintf(err, (size_t)errlen, "truncated GGUF tensor table");
        goto fail;
    }
    uint64_t aligned = (((uint64_t)(table.p - (const uint8_t*)m->map_data) + 31) & ~(uint64_t)31);
    if (aligned > m->map_size) {
        snprintf(err, (size_t)errlen, "truncated GGUF data section");
        goto fail;
    }
    g.data_start = (uint8_t*)m->map_data + aligned;

    uint64_t alen = 0;
    const char* arch = pm_str(&g, m, "general.architecture", &alen);
    if (!arch || alen < 1 || alen > sizeof(m->arch) - 1 ||
        ((alen != 4 || memcmp(arch, "lfm2", 4)) && (alen != 6 || memcmp(arch, "lfm2.5", 6)))) {
        snprintf(err, (size_t)errlen, "unsupported architecture (need lfm2)");
        goto fail;
    }
    memcpy(m->arch, arch, (size_t)alen);
    m->arch[alen] = 0;
    m->n_layer = (int)pm_int(&g, m, "lfm2.block_count", 0);
    m->dim = (int)pm_int(&g, m, "lfm2.embedding_length", 0);
    m->ff = (int)pm_int(&g, m, "lfm2.feed_forward_length", 0);
    m->n_head = (int)pm_int(&g, m, "lfm2.attention.head_count", 0);
    m->l_cache = (int)pm_int(&g, m, "lfm2.shortconv.l_cache", 3);
    m->n_vocab = (int)pm_int(&g, m, "lfm2.vocab_size", 0);
    m->eps = pm_float(&g, m, "lfm2.attention.layer_norm_rms_epsilon", 1e-5f);
    m->rope_base = pm_float(&g, m, "lfm2.rope.freq_base", 1e6f);
    m->add_bos = (int)pm_int(&g, m, "tokenizer.ggml.add_bos_token", 1);
    m->bos = (int)pm_int(&g, m, "tokenizer.ggml.bos_token_id", 1);
    m->eos = (int)pm_int(&g, m, "tokenizer.ggml.eos_token_id", 7);
    m->head_dim = m->n_head ? m->dim / m->n_head : 0;
    if (m->dim % m->n_head || m->head_dim != PITHOS_LFM25_HEAD_DIM) {
        snprintf(err, (size_t)errlen, "head_dim %d is not %d", m->head_dim, PITHOS_LFM25_HEAD_DIM);
        goto fail;
    }
    PmKV kvh;
    if (!pm_kv(&g, m, "lfm2.attention.head_count_kv", &kvh) || kvh.arr.elem_type == PM_T_ARR) {
        snprintf(err, (size_t)errlen, "head_count_kv must be an integer array");
        goto fail;
    }
    if (kvh.arr.count != (uint64_t)m->n_layer) {
        snprintf(err, (size_t)errlen, "head_count_kv has %llu entries, expected %d",
                 (unsigned long long)kvh.arr.count, m->n_layer);
        goto fail;
    }
    size_t esz = scalar_size(kvh.arr.elem_type);
    if (!esz || kvh.arr.count >
                    (uint64_t)((const uint8_t*)m->map_data + m->map_size - kvh.arr.elems) / esz) {
        snprintf(err, (size_t)errlen, "bad head_count_kv array");
        goto fail;
    }
    if (!pm_mat(&g, m, "token_embd.weight", &m->embed, 1, err, errlen))
        goto fail;
    m->n_vocab = m->embed.rows;
    if (!m->output.data) {
        PmTensor ot;
        if (pm_tensor(&g, "output.weight", &ot)) {
            if (!pm_mat(&g, m, "output.weight", &m->output, 1, err, errlen))
                goto fail;
        } else {
            m->output = m->embed; /* tied embeddings */
        }
    }
    m->final_norm = pm_f32(&g, m, "token_embd_norm.weight", m->dim, err, errlen);
    if (!m->final_norm)
        m->final_norm = pm_f32(&g, m, "output_norm.weight", m->dim, err, errlen);
    if (!m->final_norm)
        goto fail;

    char nm[96];
#define KEY(f) (snprintf(nm, sizeof(nm), f, l), nm)
    for (int l = 0; l < m->n_layer && l < PITHOS_LFM25_N_LAYER; l++) {
        PithosLayer* L = &m->layers[l];
        int64_t nkv = scalar_int(kvh.arr.elems + (size_t)l * esz, kvh.arr.elem_type);
        L->is_attn = nkv > 0;
        if (L->is_attn) {
            L->attn_idx = m->n_attn++;
            m->n_kv_head = (int)nkv;
        } else {
            L->conv_idx = m->n_conv++;
        }
        L->attn_norm = pm_f32(&g, m, KEY("blk.%d.attn_norm.weight"), m->dim, err, errlen);
        L->ffn_norm = pm_f32(&g, m, KEY("blk.%d.ffn_norm.weight"), m->dim, err, errlen);
        if (!L->attn_norm || !L->ffn_norm)
            goto fail;
        if (L->is_attn) {
            if (!pm_mat(&g, m, KEY("blk.%d.attn_q.weight"), &L->wq, 1, err, errlen) ||
                !pm_mat(&g, m, KEY("blk.%d.attn_k.weight"), &L->wk, 1, err, errlen) ||
                !pm_mat(&g, m, KEY("blk.%d.attn_v.weight"), &L->wv, 1, err, errlen) ||
                !pm_mat(&g, m, KEY("blk.%d.attn_output.weight"), &L->wo, 1, err, errlen))
                goto fail;
            L->q_norm = pm_f32(&g, m, KEY("blk.%d.attn_q_norm.weight"), m->head_dim, err, errlen);
            L->k_norm = pm_f32(&g, m, KEY("blk.%d.attn_k_norm.weight"), m->head_dim, err, errlen);
            if (!L->q_norm || !L->k_norm)
                goto fail;
        } else {
            if (!pm_mat(&g, m, KEY("blk.%d.shortconv.in_proj.weight"), &L->in_proj, 1, err,
                        errlen) ||
                !pm_mat(&g, m, KEY("blk.%d.shortconv.out_proj.weight"), &L->out_proj, 1, err,
                        errlen))
                goto fail;
            L->conv_w = pm_f32(&g, m, KEY("blk.%d.shortconv.conv.weight"), m->dim * m->l_cache, err,
                               errlen);
            if (!L->conv_w)
                goto fail;
        }
        if (!pm_mat(&g, m, KEY("blk.%d.ffn_gate.weight"), &L->w_gate, 1, err, errlen) ||
            !pm_mat(&g, m, KEY("blk.%d.ffn_up.weight"), &L->w_up, 1, err, errlen) ||
            !pm_mat(&g, m, KEY("blk.%d.ffn_down.weight"), &L->w_down, 1, err, errlen))
            goto fail;
    }
#undef KEY
    if (!pithos_model_validate(m, err, errlen))
        goto fail;
    return 1;
fail:
    if (err && errlen && !err[0])
        snprintf(err, (size_t)errlen, "invalid LFM2.5 GGUF");
    pm_unmap(m);
    memset(m, 0, sizeof(*m));
    return 0;
}

void pithos_model_free(PithosModel* m) {
    if (!m || !m->map_data)
        return;
    pm_unmap(m);
    memset(m, 0, sizeof(*m));
}

int pithos_model_validate(const PithosModel* m, char* err, int errlen) {
    if (!m) {
        if (err)
            snprintf(err, (size_t)errlen, "null model");
        return 0;
    }
    if (m->n_layer != PITHOS_LFM25_N_LAYER || m->dim != PITHOS_LFM25_DIM ||
        m->n_head != PITHOS_LFM25_N_HEAD || m->n_kv_head != PITHOS_LFM25_N_KV_HEAD ||
        m->head_dim != PITHOS_LFM25_HEAD_DIM || m->ff != PITHOS_LFM25_FF ||
        m->n_vocab != PITHOS_LFM25_VOCAB || m->l_cache != PITHOS_LFM25_LCACHE ||
        m->n_attn != PITHOS_LFM25_N_ATTN || m->n_conv != PITHOS_LFM25_N_CONV || !m->embed.data ||
        !m->output.data || !m->final_norm || m->embed.rows != m->n_vocab ||
        m->embed.cols != m->dim) {
        if (err)
            snprintf(err, (size_t)errlen,
                     "model is not LFM2.5-1.2B (layers=%d dim=%d heads=%d/%d hd=%d ff=%d vocab=%d "
                     "lc=%d attn=%d conv=%d)",
                     m->n_layer, m->dim, m->n_head, m->n_kv_head, m->head_dim, m->ff, m->n_vocab,
                     m->l_cache, m->n_attn, m->n_conv);
        return 0;
    }
    for (int l = 0; l < m->n_layer; l++) {
        const PithosLayer* L = &m->layers[l];
        if (!L->attn_norm || !L->ffn_norm || !L->w_gate.data || !L->w_up.data || !L->w_down.data ||
            L->w_gate.rows != m->ff || L->w_up.rows != m->ff || L->w_down.rows != m->dim) {
            if (err)
                snprintf(err, (size_t)errlen, "layer %d: bad FFN shapes", l);
            return 0;
        }
        if (L->is_attn) {
            if (L->wq.rows != m->dim || L->wq.cols != m->dim ||
                L->wk.rows != m->n_kv_head * m->head_dim || L->wk.cols != m->dim ||
                L->wv.rows != m->n_kv_head * m->head_dim || L->wv.cols != m->dim ||
                L->wo.rows != m->dim || L->wo.cols != m->dim || !L->q_norm || !L->k_norm) {
                if (err)
                    snprintf(err, (size_t)errlen, "layer %d: bad attention shapes", l);
                return 0;
            }
        } else {
            if (L->in_proj.rows != 3 * m->dim || L->in_proj.cols != m->dim ||
                L->out_proj.rows != m->dim || L->out_proj.cols != m->dim || !L->conv_w) {
                if (err)
                    snprintf(err, (size_t)errlen, "layer %d: bad shortconv shapes", l);
                return 0;
            }
        }
    }
    return 1;
}

size_t pithos_mat_bytes(const PithosMat* mat) {
    return mat ? mat->row_bytes * (size_t)mat->rows : 0;
}

size_t pithos_kv_bytes(const PithosModel* m, int n_ctx) {
    if (!m || n_ctx <= 0)
        return 0;
    return (size_t)m->n_attn * (size_t)n_ctx * (size_t)m->n_kv_head * (size_t)m->head_dim * 4;
}

size_t pithos_conv_bytes(const PithosModel* m) {
    if (!m)
        return 0;
    return (size_t)m->n_conv * (size_t)(m->l_cache - 1) * (size_t)m->dim * sizeof(float);
}

/* ------------------------------------------------------------ embedding rows */

static float pm_f16(uint16_t h) {
    uint32_t w = (uint32_t)h << 16;
    uint32_t sign = w & 0x80000000u;
    uint32_t two_w = w + w;
    uint32_t eb = (two_w >> 4) + (0xE0u << 23);
    uint32_t db = (two_w >> 17) | (126u << 23);
    float e, d;
    uint32_t ebits, dbits, out;
    memcpy(&e, &eb, 4);
    memcpy(&d, &db, 4);
    e *= 0x1p-112f;
    d -= 0.5f;
    memcpy(&ebits, &e, 4);
    memcpy(&dbits, &d, 4);
    out = sign | (two_w < (1u << 27) ? dbits : ebits);
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static void pm_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* mm) {
    if (j < 4) {
        *d = q[j] & 63;
        *mm = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *mm = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void pithos_dequant_row(const PithosMat* mat, int row, float* dst) {
    const int K = mat->cols;
    const uint8_t* src = mat->data + (size_t)row * mat->row_bytes;
    if (mat->type == PITHOS_GT_F32) {
        memcpy(dst, src, (size_t)K * 4);
        return;
    }
    if (mat->type == PITHOS_GT_F16) {
        const uint16_t* s = (const uint16_t*)src;
        for (int i = 0; i < K; i++)
            dst[i] = pm_f16(s[i]);
        return;
    }
    if (mat->type == PITHOS_GT_Q4_K) {
        for (int i = 0; i < K / PITHOS_F_QK_K; i++) {
            const uint8_t* b = src + (size_t)i * 144;
            uint16_t dh, dmh;
            memcpy(&dh, b, 2);
            memcpy(&dmh, b + 2, 2);
            float d = (float)pm_f16(dh), dmin = (float)pm_f16(dmh);
            const uint8_t* q = b + 16;
            int is = 0;
            for (int j = 0; j < PITHOS_F_QK_K; j += 64) {
                uint8_t sc, mn;
                pm_scale_min(is + 0, b + 4, &sc, &mn);
                float d1 = d * sc, m1 = dmin * mn;
                pm_scale_min(is + 1, b + 4, &sc, &mn);
                float d2 = d * sc, m2 = dmin * mn;
                for (int l = 0; l < 32; l++)
                    *dst++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++)
                    *dst++ = d2 * (q[l] >> 4) - m2;
                q += 32;
                is += 2;
            }
        }
        return;
    }
    if (mat->type == PITHOS_GT_Q6_K) {
        for (int i = 0; i < K / PITHOS_F_QK_K; i++) {
            const uint8_t* b = src + (size_t)i * 210;
            const uint8_t *ql = b, *qh = b + 128;
            const int8_t* sc = (const int8_t*)(b + 192);
            uint16_t dh;
            memcpy(&dh, b + 208, 2);
            float d = (float)pm_f16(dh);
            for (int j = 0; j < PITHOS_F_QK_K; j += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0xF) | ((int)((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | ((int)((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | ((int)((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | ((int)((qh[l] >> 6) & 3) << 4)) - 32;
                    dst[l + 0] = d * sc[is + 0] * q1;
                    dst[l + 32] = d * sc[is + 2] * q2;
                    dst[l + 64] = d * sc[is + 4] * q3;
                    dst[l + 96] = d * sc[is + 6] * q4;
                }
                dst += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    memset(dst, 0, (size_t)K * sizeof(float));
}
