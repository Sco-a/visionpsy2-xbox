/* pithos_d3d12.c - Direct3D 12 compute infrastructure for the xllama port.
 *
 * Adapted from Pithos.X src/gpu_d3d12.c and src/gpu_dx.h (MIT).
 * Copyright (c) 2026 benmaster82. SPDX-License-Identifier: MIT.
 * Upstream commit 39f9b6fab021ec610844d1ae4b3cb30721d4af1c.
 * The full MIT text is in the repository NOTICE, section "Pithos.X".
 *
 * Kept from upstream: dynamic system-DLL loading (AppContainer-safe), device,
 * direct queue, allocator, command list, fence + event, local IIDs (no dxguid),
 * root signature, PSO creation, 64 MiB staging arena with row-aligned chunked
 * weight uploads (including the Q6_K 210 -> 212 repack), one command list plus
 * one fence signal per token, and the 2 ms fence spin before the event wait.
 *
 * Removed from upstream: Pithos model/quant headers, its shader blob array and
 * the model-specific dense forward pass. The caller supplies DXIL blobs and
 * buffer views through pithos_dx.h, so this file has no Pithos type dependency.
 */
#include "pithos_dx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PITHOS_GPU_MAX_SHADERS 32
#define PITHOS_GPU_STAGE_BYTES ((size_t)64 << 20)
#define PITHOS_GPU_Q6K_HOST 210
#define PITHOS_GPU_Q6K_GPU 212

static void set_info(char* info, int infolen, const char* msg) {
    if (!info || infolen <= 0)
        return;
    snprintf(info, (size_t)infolen, "%s", msg);
}

#if !defined(_WIN32)

/* Keep every entry callable from host builds and tests; nothing runs. */
int pithos_gpu_init(PithosGpu** out, const PithosGpuConfig* cfg, char* info, int infolen) {
    (void)cfg;
    if (out)
        *out = NULL;
    set_info(info, infolen, "Direct3D 12 needs Windows");
    return 0;
}

void pithos_gpu_shutdown(PithosGpu* gpu) {
    (void)gpu;
}

int pithos_gpu_upload(PithosGpu* gpu, const PithosGpuUpload* u, PithosGpuBuffer* out) {
    (void)gpu;
    (void)u;
    if (out)
        memset(out, 0, sizeof(*out));
    return 0;
}

int pithos_gpu_alloc(PithosGpu* gpu, PithosGpuHeap heap, size_t bytes, PithosGpuBuffer* out) {
    (void)gpu;
    (void)heap;
    (void)bytes;
    if (out)
        memset(out, 0, sizeof(*out));
    return 0;
}

void pithos_gpu_arena_reset(PithosGpu* gpu, PithosGpuHeap heap) {
    (void)gpu;
    (void)heap;
}

int pithos_gpu_copy(PithosGpu* gpu, const PithosGpuBuffer* dst, size_t dst_offset,
                    const PithosGpuBuffer* src, size_t src_offset, size_t bytes) {
    (void)gpu;
    (void)dst;
    (void)dst_offset;
    (void)src;
    (void)src_offset;
    (void)bytes;
    return 0;
}

int pithos_gpu_barrier(PithosGpu* gpu, const PithosGpuBuffer* buf, PithosGpuState before,
                       PithosGpuState after) {
    (void)gpu;
    (void)buf;
    (void)before;
    (void)after;
    return 0;
}

int pithos_gpu_dispatch(PithosGpu* gpu, const PithosGpuDispatch* op) {
    (void)gpu;
    (void)op;
    return 0;
}

int pithos_gpu_uav_barrier(PithosGpu* gpu) {
    (void)gpu;
    return 0;
}

int pithos_gpu_submit(PithosGpu* gpu) {
    (void)gpu;
    return 0;
}

uint32_t pithos_gpu_last_error(PithosGpu* gpu) {
    (void)gpu;
    return 0;
}

uint32_t pithos_gpu_last_stage(PithosGpu* gpu) {
    (void)gpu;
    return 0;
}

const char* pithos_gpu_last_msg(PithosGpu* gpu) {
    (void)gpu;
    return "";
}

int pithos_gpu_read(PithosGpu* gpu, const PithosGpuBuffer* src, size_t src_offset, void* dst,
                    size_t bytes) {
    (void)gpu;
    (void)src;
    (void)src_offset;
    (void)dst;
    (void)bytes;
    return 0;
}

void* pithos_gpu_command_list(PithosGpu* gpu) {
    (void)gpu;
    return NULL;
}

void* pithos_gpu_root_signature(PithosGpu* gpu) {
    (void)gpu;
    return NULL;
}

void* pithos_gpu_pso(PithosGpu* gpu, int index) {
    (void)gpu;
    (void)index;
    return NULL;
}

#else

    #define COBJMACROS
    #include <windows.h>
    #undef GetMessage /* windows.h maps it to GetMessageA/W; ID3D12InfoQueue has GetMessage */
    #include <d3d12.h>
    #include <d3d12sdklayers.h>
    #include <dxgi.h>

/* Local copies of the interface ids: no dxguid library needed. */
static const GUID DX_IID_Device = {
    0x189819f1, 0x1db6, 0x4b57, {0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7}};
static const GUID DX_IID_CommandQueue = {
    0x0ec870a6, 0x5d7e, 0x4c22, {0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed}};
static const GUID DX_IID_CommandAllocator = {
    0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}};
static const GUID DX_IID_GraphicsCommandList = {
    0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}};
static const GUID DX_IID_Fence = {
    0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}};
static const GUID DX_IID_Resource = {
    0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}};
static const GUID DX_IID_RootSignature = {
    0xc54a6b66, 0x72df, 0x4ee8, {0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14}};
static const GUID DX_IID_PipelineState = {
    0x765a30f3, 0xf624, 0x4c6f, {0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45}};
static const GUID DX_IID_Factory1 = {
    0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};

enum { ROOT_CONST, ROOT_T0, ROOT_T1, ROOT_U0, ROOT_U1, ROOT_U2 };

typedef HRESULT(WINAPI* CreateDevice_t)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT(WINAPI* CreateFactory_t)(REFIID, void**);

typedef struct {
    ID3D12Resource* res;
    size_t cap;
    size_t used;
    unsigned char* map;
} PithosGpuArena;

struct PithosGpu {
    HMODULE lib;
    ID3D12Device* dev;
    ID3D12CommandQueue* queue;
    ID3D12CommandAllocator* alloc;
    ID3D12GraphicsCommandList* cl;
    ID3D12Fence* fence;
    HANDLE event;
    UINT64 fence_val;
    ID3D12RootSignature* rs;
    ID3D12PipelineState* pso[PITHOS_GPU_MAX_SHADERS];
    int nshaders;
    size_t stage_limit;
    PithosGpuArena stage; /* internal staging for uploads */
    PithosGpuArena up;    /* per-submit scratch heaps */
    PithosGpuArena def;
    PithosGpuArena rb;
    ID3D12Resource** owned; /* persistent upload buffers */
    int nowned;
    int owned_cap;
    int broken;
    uint32_t last_error;
    uint32_t last_stage;
    char last_msg[512];
};

/* An app container has no LoadLibrary, but kernelbase exports LoadLibraryExW. */
static HMODULE load_system_dll(const wchar_t* name) {
    typedef HMODULE(WINAPI * LoadEx_t)(LPCWSTR, HANDLE, DWORD);
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    LoadEx_t load = kb ? (LoadEx_t)(void*)GetProcAddress(kb, "LoadLibraryExW") : NULL;
    return load ? load(name, NULL, 0x800 /* LOAD_LIBRARY_SEARCH_SYSTEM32 */) : NULL;
}

static double now_sec(void) {
    LARGE_INTEGER c, f;
    if (!QueryPerformanceFrequency(&f) || f.QuadPart == 0)
        return 0.0;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static void debug_messages(PithosGpu* g) {
    static const GUID iid_info = {
        0x0742a90b, 0xc387, 0x483f, {0xb9, 0x46, 0x30, 0xa7, 0xe4, 0xe6, 0x14, 0x58}};
    ID3D12InfoQueue* q = NULL;
    if (FAILED(ID3D12Device_QueryInterface(g->dev, &iid_info, (void**)&q)))
        return;
    const UINT64 n = q->lpVtbl->GetNumStoredMessages(q);
    const int print = getenv("PITHOS_DX_DEBUG") != NULL;
    for (UINT64 i = 0; i < n && i < 20; i++) {
        SIZE_T len = 0;
        q->lpVtbl->GetMessage(q, i, NULL, &len);
        D3D12_MESSAGE* msg = (D3D12_MESSAGE*)malloc(len);
        if (msg && SUCCEEDED(q->lpVtbl->GetMessage(q, i, msg, &len))) {
            if (print)
                fprintf(stderr, "  d3d12 debug: %.*s\n", (int)msg->DescriptionByteLength,
                        msg->pDescription);
            // Keep the most recent message so the adapter can put it in
            // xllama.log (stderr is not captured in the UWP package).
            if (i + 1 == n) {
                const int copy = (int)msg->DescriptionByteLength < (int)sizeof(g->last_msg) - 1
                                     ? (int)msg->DescriptionByteLength
                                     : (int)sizeof(g->last_msg) - 1;
                memcpy(g->last_msg, msg->pDescription, (size_t)copy);
                g->last_msg[copy] = 0;
                for (int k = 0; k < copy; ++k)
                    if (g->last_msg[k] == '\r' || g->last_msg[k] == '\n')
                        g->last_msg[k] = ' ';
            }
        }
        free(msg);
    }
    q->lpVtbl->ClearStoredMessages(q);
    ID3D12InfoQueue_Release(q);
}

static ID3D12Resource* make_buffer(PithosGpu* g, D3D12_HEAP_TYPE heap, size_t size,
                                   D3D12_RESOURCE_STATES state, int uav) {
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = NULL;
    if (FAILED(ID3D12Device_CreateCommittedResource(g->dev, &hp, D3D12_HEAP_FLAG_NONE, &rd, state,
                                                    NULL, &DX_IID_Resource, (void**)&r)))
        return NULL;
    return r;
}

static void arena_free(PithosGpuArena* a) {
    if (a->res)
        ID3D12Resource_Release(a->res);
    memset(a, 0, sizeof(*a));
}

/* Grow a scratch arena. Growth with live views is refused: recorded GPU
 * addresses would point at the released resource. submit() resets the arenas. */
static int arena_reserve(PithosGpu* g, PithosGpuArena* a, D3D12_HEAP_TYPE heap, size_t need,
                         size_t limit) {
    if (a->res && a->cap >= need && a->cap - a->used >= need)
        return 1;
    if (a->used)
        return 0;
    size_t cap = a->cap ? a->cap : (size_t)1 << 20;
    while (cap < need) {
        if (cap > SIZE_MAX / 2)
            return 0;
        cap *= 2;
    }
    if (limit && cap > limit)
        cap = limit;
    if (cap < need)
        return 0;
    cap = (cap + 0xFFFFF) & ~(size_t)0xFFFFF;
    D3D12_RESOURCE_STATES st = heap == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ
                               : heap == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST
                                                                  : D3D12_RESOURCE_STATE_COMMON;
    ID3D12Resource* r = make_buffer(g, heap, cap, st, heap == D3D12_HEAP_TYPE_DEFAULT);
    if (!r)
        return 0;
    arena_free(a);
    a->res = r;
    a->cap = cap;
    if (heap != D3D12_HEAP_TYPE_DEFAULT) {
        D3D12_RANGE none = {0, 0};
        void* p = NULL;
        if (FAILED(ID3D12Resource_Map(r, 0, heap == D3D12_HEAP_TYPE_READBACK ? NULL : &none, &p))) {
            arena_free(a);
            return 0;
        }
        a->map = (unsigned char*)p;
    }
    return 1;
}

static void view_from_arena(const PithosGpuArena* a, size_t offset, size_t bytes,
                            PithosGpuBuffer* out) {
    memset(out, 0, sizeof(*out));
    out->opaque = a->res;
    out->va = ID3D12Resource_GetGPUVirtualAddress(a->res) + offset;
    out->size = bytes;
    out->offset = offset;
    out->map = a->map ? a->map + offset : NULL;
}

static int own_resource(PithosGpu* g, ID3D12Resource* r) {
    if (g->nowned == g->owned_cap) {
        int cap = g->owned_cap ? g->owned_cap * 2 : 16;
        ID3D12Resource** v = (ID3D12Resource**)realloc(g->owned, sizeof(*v) * (size_t)cap);
        if (!v)
            return 0;
        g->owned = v;
        g->owned_cap = cap;
    }
    g->owned[g->nowned++] = r;
    return 1;
}

/* Close, execute, fence at the end, then reopen the single command list. */
static int submit(PithosGpu* g) {
    g->last_stage = 1;
    HRESULT hr = ID3D12GraphicsCommandList_Close(g->cl);
    debug_messages(g);
    if (FAILED(hr)) {
        g->last_error = (uint32_t)hr;
        g->broken = 1;
        return 0;
    }
    ID3D12CommandList* lists[1] = {(ID3D12CommandList*)g->cl};
    ID3D12CommandQueue_ExecuteCommandLists(g->queue, 1, lists);
    const UINT64 v = ++g->fence_val;
    g->last_stage = 2;
    const HRESULT shr = ID3D12CommandQueue_Signal(g->queue, g->fence, v);
    if (FAILED(shr)) {
        g->last_error = (uint32_t)shr;
        g->broken = 1;
        return 0;
    }
    /* ~100 short lists per token: poll for 2 ms, cheaper than waking the event. */
    const double t0 = now_sec();
    while (ID3D12Fence_GetCompletedValue(g->fence) < v && now_sec() - t0 < 2e-3)
        YieldProcessor();
    if (ID3D12Fence_GetCompletedValue(g->fence) < v) {
        g->last_stage = 3;
        if (FAILED(ID3D12Fence_SetEventOnCompletion(g->fence, v, g->event))) {
            g->last_error = 0xE0000001u;
            g->broken = 1;
            return 0;
        }
        WaitForSingleObjectEx(g->event, INFINITE, FALSE);
    }
    if (ID3D12Fence_GetCompletedValue(g->fence) == UINT64_MAX) {
        g->last_stage = 4;
        const HRESULT rr = ID3D12Device_GetDeviceRemovedReason(g->dev);
        g->last_error = 0xD0000000u | ((uint32_t)rr & 0x0FFFFFFFu);
        debug_messages(g);
        fprintf(stderr, "Direct3D 12: device removed (0x%08lx)\n", (unsigned long)rr);
        g->broken = 1;
        return 0;
    }
    g->last_stage = 5;
    if (FAILED(ID3D12CommandAllocator_Reset(g->alloc)) ||
        FAILED(ID3D12GraphicsCommandList_Reset(g->cl, g->alloc, NULL))) {
        g->last_error = 0xE0000002u;
        g->broken = 1;
        return 0;
    }
    g->stage.used = g->up.used = g->def.used = g->rb.used = 0;
    return 1;
}

static int create_pipeline(PithosGpu* g, HMODULE lib, const PithosGpuShader* shaders, int n) {
    PFN_D3D12_SERIALIZE_ROOT_SIGNATURE serialize =
        (PFN_D3D12_SERIALIZE_ROOT_SIGNATURE)(void*)GetProcAddress(lib,
                                                                  "D3D12SerializeRootSignature");
    if (!serialize)
        return 0;
    D3D12_ROOT_PARAMETER rp[6];
    memset(rp, 0, sizeof(rp));
    rp[ROOT_CONST].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rp[ROOT_CONST].Constants.Num32BitValues = 16;
    for (int i = 0; i < 2; i++) {
        rp[ROOT_T0 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        rp[ROOT_T0 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    for (int i = 0; i < 3; i++) {
        rp[ROOT_U0 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        rp[ROOT_U0 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    D3D12_ROOT_SIGNATURE_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.NumParameters = 6;
    rd.pParameters = rp;
    ID3DBlob *blob = NULL, *msg = NULL;
    if (FAILED(serialize(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &msg))) {
        if (msg)
            ID3D10Blob_Release(msg);
        return 0;
    }
    HRESULT hr = ID3D12Device_CreateRootSignature(g->dev, 0, ID3D10Blob_GetBufferPointer(blob),
                                                  ID3D10Blob_GetBufferSize(blob),
                                                  &DX_IID_RootSignature, (void**)&g->rs);
    ID3D10Blob_Release(blob);
    if (FAILED(hr))
        return 0;
    for (int k = 0; k < n; k++) {
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd;
        memset(&pd, 0, sizeof(pd));
        pd.pRootSignature = g->rs;
        pd.CS.pShaderBytecode = shaders[k].bytecode;
        pd.CS.BytecodeLength = shaders[k].size;
        if (FAILED(ID3D12Device_CreateComputePipelineState(g->dev, &pd, &DX_IID_PipelineState,
                                                           (void**)&g->pso[k])))
            return 0;
    }
    g->nshaders = n;
    return 1;
}

static IDXGIFactory1* dxgi_factory(void) {
    HMODULE dxgi = load_system_dll(L"dxgi.dll");
    CreateFactory_t create =
        dxgi ? (CreateFactory_t)(void*)GetProcAddress(dxgi, "CreateDXGIFactory1") : NULL;
    IDXGIFactory1* f = NULL;
    if (!create || FAILED(create(&DX_IID_Factory1, (void**)&f)))
        return NULL;
    return f;
}

/* Adapter `want`, or the one with the most dedicated memory (discrete GPU on
 * a laptop rather than the integrated one). */
static IDXGIAdapter1* pick_adapter(int want, char* name, int namelen) {
    IDXGIFactory1* f = dxgi_factory();
    if (!f)
        return NULL;
    IDXGIAdapter1 *best = NULL, *a = NULL;
    SIZE_T best_mem = 0;
    for (UINT i = 0; IDXGIFactory1_EnumAdapters1(f, i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(IDXGIAdapter1_GetDesc1(a, &desc)) &&
            (want >= 0 ? (int)i == want
                       : !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                             (!best || desc.DedicatedVideoMemory > best_mem))) {
            if (best)
                IDXGIAdapter1_Release(best);
            best = a;
            best_mem = desc.DedicatedVideoMemory;
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, namelen, NULL, NULL);
        } else {
            IDXGIAdapter1_Release(a);
        }
    }
    IDXGIFactory1_Release(f);
    return best;
}

/* Host file layout -> GPU layout of rows [r0, r1) of one matrix. */
static void pack_rows(const unsigned char* host, size_t hstride, size_t gstride, int repack,
                      size_t r0, size_t n, unsigned char* dst) {
    const unsigned char* src = host + r0 * hstride;
    if (!repack) {
        for (size_t r = 0; r < n; r++, src += hstride, dst += gstride) {
            memcpy(dst, src, hstride);
            if (gstride > hstride)
                memset(dst + hstride, 0, gstride - hstride);
        }
        return;
    }
    const size_t blocks = hstride / PITHOS_GPU_Q6K_HOST;
    for (size_t i = 0; i < n * blocks; i++, src += PITHOS_GPU_Q6K_HOST, dst += PITHOS_GPU_Q6K_GPU) {
        // GGUF block_q6_K keeps d LAST: ql[128] qh[64] sc[16] d[2]. The device
        // layout the kernels read is d[2] pad[2] ql qh sc, so both the scale and
        // the three arrays move. (pithos_repack_q6k in pithos_kernels.c is the
        // tested reference; keep this byte-identical to it.)
        memcpy(dst, src + 208, 2);        /* f16 d */
        dst[2] = dst[3] = 0;              /* pad the scale word to 4 bytes */
        memcpy(dst + 4, src, 128);        /* ql */
        memcpy(dst + 132, src + 128, 64); /* qh */
        memcpy(dst + 196, src + 192, 16); /* scales */
    }
}

int pithos_gpu_init(PithosGpu** out, const PithosGpuConfig* cfg, char* info, int infolen) {
    if (!out)
        return 0;
    *out = NULL;
    set_info(info, infolen, "Direct3D 12 not initialized");
    PithosGpuConfig defaults;
    if (!cfg) {
        memset(&defaults, 0, sizeof(defaults));
        defaults.adapter = -1;
        cfg = &defaults;
    }
    if (cfg->shader_count < 0 || cfg->shader_count > PITHOS_GPU_MAX_SHADERS ||
        (cfg->shader_count && (!cfg->shaders || !cfg->shaders[0].bytecode)))
        return 0;
    for (int i = 0; i < cfg->shader_count; i++)
        if (!cfg->shaders[i].bytecode || !cfg->shaders[i].size)
            return 0;

    HMODULE lib = load_system_dll(L"d3d12.dll");
    CreateDevice_t create =
        lib ? (CreateDevice_t)(void*)GetProcAddress(lib, "D3D12CreateDevice") : NULL;
    if (!create) {
        set_info(info, infolen, "d3d12.dll not available");
        return 0;
    }
    if (getenv("PITHOS_DX_DEBUG")) {
        typedef HRESULT(WINAPI * GetDebug_t)(REFIID, void**);
        static const GUID iid_debug = {
            0x344488b7, 0x6846, 0x474b, {0xb9, 0x89, 0xf0, 0x27, 0x44, 0x82, 0x45, 0xe0}};
        GetDebug_t get = (GetDebug_t)(void*)GetProcAddress(lib, "D3D12GetDebugInterface");
        ID3D12Debug* dbg = NULL;
        if (get && SUCCEEDED(get(&iid_debug, (void**)&dbg))) {
            ID3D12Debug_EnableDebugLayer(dbg);
            ID3D12Debug_Release(dbg);
        }
    }

    PithosGpu* g = (PithosGpu*)calloc(1, sizeof(*g));
    if (!g)
        return 0;
    g->lib = lib;
    g->stage_limit = cfg->staging_bytes ? cfg->staging_bytes : PITHOS_GPU_STAGE_BYTES;
    char name[128] = "default adapter";
    IDXGIAdapter1* adapter = pick_adapter(cfg->adapter, name, sizeof(name));
    if (cfg->adapter >= 0 && !adapter) {
        if (info && infolen > 0)
            snprintf(info, (size_t)infolen, "no Direct3D 12 adapter %d", cfg->adapter);
        free(g);
        return 0;
    }
    HRESULT hr =
        create((IUnknown*)adapter, D3D_FEATURE_LEVEL_11_0, &DX_IID_Device, (void**)&g->dev);
    if (adapter)
        IDXGIAdapter1_Release(adapter);
    if (FAILED(hr)) {
        if (info && infolen > 0)
            snprintf(info, (size_t)infolen, "no Direct3D 12 device (0x%08lx)%s", (unsigned long)hr,
                     hr == (HRESULT)0x887a0004 ? ": on Xbox, set the app type to Game" : "");
        free(g);
        return 0;
    }
    D3D12_COMMAND_QUEUE_DESC qd;
    memset(&qd, 0, sizeof(qd));
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    g->event = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (FAILED(ID3D12Device_CreateCommandQueue(g->dev, &qd, &DX_IID_CommandQueue,
                                               (void**)&g->queue)) ||
        FAILED(ID3D12Device_CreateCommandAllocator(g->dev, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                   &DX_IID_CommandAllocator, (void**)&g->alloc)) ||
        FAILED(ID3D12Device_CreateCommandList(g->dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g->alloc,
                                              NULL, &DX_IID_GraphicsCommandList, (void**)&g->cl)) ||
        FAILED(ID3D12Device_CreateFence(g->dev, 0, D3D12_FENCE_FLAG_NONE, &DX_IID_Fence,
                                        (void**)&g->fence)) ||
        !g->event || !create_pipeline(g, lib, cfg->shaders, cfg->shader_count)) {
        set_info(info, infolen, "Direct3D 12 setup failed");
        pithos_gpu_shutdown(g);
        return 0;
    }
    if (info && infolen > 0)
        snprintf(info, (size_t)infolen, "%s | %d shader(s)", name, cfg->shader_count);
    *out = g;
    return 1;
}

void pithos_gpu_shutdown(PithosGpu* g) {
    if (!g)
        return;
    for (int i = 0; i < g->nowned; i++)
        ID3D12Resource_Release(g->owned[i]);
    free(g->owned);
    arena_free(&g->stage);
    arena_free(&g->up);
    arena_free(&g->def);
    arena_free(&g->rb);
    for (int i = 0; i < PITHOS_GPU_MAX_SHADERS; i++)
        if (g->pso[i])
            ID3D12PipelineState_Release(g->pso[i]);
    if (g->rs)
        ID3D12RootSignature_Release(g->rs);
    if (g->fence)
        ID3D12Fence_Release(g->fence);
    if (g->cl)
        ID3D12GraphicsCommandList_Release(g->cl);
    if (g->alloc)
        ID3D12CommandAllocator_Release(g->alloc);
    if (g->queue)
        ID3D12CommandQueue_Release(g->queue);
    if (g->dev)
        ID3D12Device_Release(g->dev);
    if (g->event)
        CloseHandle(g->event);
    free(g);
}

int pithos_gpu_upload(PithosGpu* g, const PithosGpuUpload* u, PithosGpuBuffer* out) {
    if (!g || g->broken || !u || !u->host || !u->bytes || !out)
        return 0;
    memset(out, 0, sizeof(*out));
    size_t hstride = u->host_stride ? u->host_stride : u->bytes;
    size_t gstride = u->gpu_stride ? u->gpu_stride : hstride;
    if (!hstride || !gstride || hstride > u->bytes || u->bytes % hstride)
        return 0;
    size_t rows = u->bytes / hstride;
    if (u->repack_q6k && (hstride % PITHOS_GPU_Q6K_HOST || gstride % PITHOS_GPU_Q6K_GPU ||
                          hstride / PITHOS_GPU_Q6K_HOST != gstride / PITHOS_GPU_Q6K_GPU))
        return 0;
    if (rows > SIZE_MAX / gstride)
        return 0;
    size_t total = rows * gstride;
    size_t limit = g->stage_limit > gstride ? g->stage_limit : gstride;
    if (!arena_reserve(g, &g->stage, D3D12_HEAP_TYPE_UPLOAD, gstride, limit))
        return 0;
    ID3D12Resource* res =
        make_buffer(g, D3D12_HEAP_TYPE_DEFAULT, total, D3D12_RESOURCE_STATE_COMMON, 0);
    if (!res)
        return 0;
    if (!own_resource(g, res)) {
        ID3D12Resource_Release(res);
        return 0;
    }
    const unsigned char* host = (const unsigned char*)u->host;
    size_t used = 0;
    for (size_t r0 = 0; r0 < rows;) {
        size_t n = (g->stage.cap - used) / gstride;
        if (n > rows - r0)
            n = rows - r0;
        if (!n) {
            if (!submit(g))
                return 0;
            used = 0;
            continue;
        }
        pack_rows(host, hstride, gstride, u->repack_q6k, r0, n, g->stage.map + used);
        ID3D12GraphicsCommandList_CopyBufferRegion(g->cl, res, r0 * gstride, g->stage.res, used,
                                                   n * gstride);
        used = (used + n * gstride + 255) & ~(size_t)255;
        if (used + gstride > g->stage.cap && r0 + n < rows) {
            if (!submit(g))
                return 0;
            used = 0;
        }
        r0 += n;
    }
    if (used && !submit(g))
        return 0;
    g->stage.used = 0;
    out->opaque = res;
    out->va = ID3D12Resource_GetGPUVirtualAddress(res);
    out->size = total;
    return 1;
}

int pithos_gpu_alloc(PithosGpu* g, PithosGpuHeap heap, size_t bytes, PithosGpuBuffer* out) {
    if (!g || g->broken || !out || !bytes)
        return 0;
    memset(out, 0, sizeof(*out));
    PithosGpuArena* a = heap == PITHOS_GPU_UPLOAD    ? &g->up
                        : heap == PITHOS_GPU_DEFAULT ? &g->def
                                                     : &g->rb;
    if (heap < PITHOS_GPU_UPLOAD || heap > PITHOS_GPU_READBACK)
        return 0;
    // PithosGpuHeap is 0/1/2; D3D12_HEAP_TYPE is 1/2/3. Casting the enum
    // directly made UPLOAD==0 an invalid heap and every per-forward staging
    // allocation fail (the first Pithos forward died here).
    const D3D12_HEAP_TYPE type = heap == PITHOS_GPU_UPLOAD     ? D3D12_HEAP_TYPE_UPLOAD
                                 : heap == PITHOS_GPU_READBACK ? D3D12_HEAP_TYPE_READBACK
                                                               : D3D12_HEAP_TYPE_DEFAULT;
    if (!arena_reserve(g, a, type, bytes, 0))
        return 0;
    size_t offset = (a->used + 255) & ~(size_t)255;
    if (offset > a->cap || bytes > a->cap - offset)
        return 0;
    a->used = offset + bytes;
    view_from_arena(a, offset, bytes, out);
    return 1;
}

void pithos_gpu_arena_reset(PithosGpu* g, PithosGpuHeap heap) {
    if (!g)
        return;
    if (heap == PITHOS_GPU_UPLOAD)
        g->up.used = 0;
    else if (heap == PITHOS_GPU_DEFAULT)
        g->def.used = 0;
    else if (heap == PITHOS_GPU_READBACK)
        g->rb.used = 0;
}

int pithos_gpu_copy(PithosGpu* g, const PithosGpuBuffer* dst, size_t dst_offset,
                    const PithosGpuBuffer* src, size_t src_offset, size_t bytes) {
    if (!g || g->broken || !dst || !src || !dst->opaque || !src->opaque || !bytes)
        return 0;
    if (dst_offset > dst->size || bytes > dst->size - dst_offset || src_offset > src->size ||
        bytes > src->size - src_offset)
        return 0;
    ID3D12GraphicsCommandList_CopyBufferRegion(
        g->cl, (ID3D12Resource*)dst->opaque, dst->offset + dst_offset, (ID3D12Resource*)src->opaque,
        src->offset + src_offset, bytes);
    return 1;
}

static D3D12_RESOURCE_STATES state_of(PithosGpuState s) {
    switch (s) {
    case PITHOS_GPU_COPY_DEST:
        return D3D12_RESOURCE_STATE_COPY_DEST;
    case PITHOS_GPU_COPY_SOURCE:
        return D3D12_RESOURCE_STATE_COPY_SOURCE;
    case PITHOS_GPU_UAV:
        return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    case PITHOS_GPU_GENERIC_READ:
        return D3D12_RESOURCE_STATE_GENERIC_READ;
    default:
        return D3D12_RESOURCE_STATE_COMMON;
    }
}

int pithos_gpu_barrier(PithosGpu* g, const PithosGpuBuffer* buf, PithosGpuState before,
                       PithosGpuState after) {
    if (!g || g->broken || !buf || !buf->opaque)
        return 0;
    if (before == after)
        return 1;
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = (ID3D12Resource*)buf->opaque;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = state_of(before);
    b.Transition.StateAfter = state_of(after);
    ID3D12GraphicsCommandList_ResourceBarrier(g->cl, 1, &b);
    return 1;
}

int pithos_gpu_uav_barrier(PithosGpu* g) {
    if (!g || g->broken)
        return 0;
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = NULL;
    ID3D12GraphicsCommandList_ResourceBarrier(g->cl, 1, &b);
    return 1;
}

int pithos_gpu_dispatch(PithosGpu* g, const PithosGpuDispatch* op) {
    if (!g || g->broken || !op || op->shader < 0 || op->shader >= g->nshaders ||
        !g->pso[op->shader] || op->constant_count < 0 || op->constant_count > 16)
        return 0;
    ID3D12GraphicsCommandList* cl = g->cl;
    ID3D12GraphicsCommandList_SetComputeRootSignature(cl, g->rs);
    ID3D12GraphicsCommandList_SetPipelineState(cl, g->pso[op->shader]);
    if (op->constant_count)
        ID3D12GraphicsCommandList_SetComputeRoot32BitConstants(
            cl, ROOT_CONST, (UINT)op->constant_count, op->constants, 0);
    for (int i = 0; i < 2; i++)
        if (op->srv[i] && op->srv[i]->opaque)
            ID3D12GraphicsCommandList_SetComputeRootShaderResourceView(
                cl, ROOT_T0 + i, op->srv[i]->va + op->srv[i]->offset);
    for (int i = 0; i < 3; i++)
        if (op->uav[i] && op->uav[i]->opaque)
            ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(
                cl, ROOT_U0 + i, op->uav[i]->va + op->uav[i]->offset);
    ID3D12GraphicsCommandList_Dispatch(cl, op->groups[0] ? op->groups[0] : 1,
                                       op->groups[1] ? op->groups[1] : 1,
                                       op->groups[2] ? op->groups[2] : 1);
    return 1;
}

int pithos_gpu_submit(PithosGpu* g) {
    return g && !g->broken ? submit(g) : 0;
}

int pithos_gpu_read(PithosGpu* g, const PithosGpuBuffer* src, size_t src_offset, void* dst,
                    size_t bytes) {
    if (!g || g->broken || !src || !src->opaque || !dst || !bytes || src_offset > src->size ||
        bytes > src->size - src_offset)
        return 0;
    if ((ID3D12Resource*)src->opaque == g->rb.res) {
        memcpy(dst, g->rb.map + src->offset + src_offset, bytes);
        return 1;
    }
    if (!arena_reserve(g, &g->rb, D3D12_HEAP_TYPE_READBACK, bytes, 0))
        return 0;
    PithosGpuBuffer rb;
    view_from_arena(&g->rb, 0, bytes, &rb);
    if (!pithos_gpu_copy(g, &rb, 0, src, src_offset, bytes) || !pithos_gpu_submit(g))
        return 0;
    memcpy(dst, g->rb.map, bytes);
    return 1;
}

void* pithos_gpu_command_list(PithosGpu* g) {
    return g ? g->cl : NULL;
}

void* pithos_gpu_root_signature(PithosGpu* g) {
    return g ? g->rs : NULL;
}

void* pithos_gpu_pso(PithosGpu* g, int index) {
    if (!g || index < 0 || index >= g->nshaders)
        return NULL;
    return g->pso[index];
}

uint32_t pithos_gpu_last_error(PithosGpu* g) {
    return g ? g->last_error : 0;
}

uint32_t pithos_gpu_last_stage(PithosGpu* g) {
    return g ? g->last_stage : 0;
}

const char* pithos_gpu_last_msg(PithosGpu* g) {
    return g ? g->last_msg : "";
}

#endif /* _WIN32 */
