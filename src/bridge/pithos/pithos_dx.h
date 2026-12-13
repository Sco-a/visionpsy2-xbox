/* pithos_dx.h - small, WinRT-free D3D12 compute interface.
 *
 * Adapted from Pithos.X src/gpu_dx.h and src/gpu_d3d12.c.
 * Copyright (c) 2026 benmaster82. SPDX-License-Identifier: MIT.
 * Upstream commit 39f9b6fab021ec610844d1ae4b3cb30721d4af1c.
 * The full MIT text is in the repository NOTICE, section "Pithos.X".
 *
 * No Pithos model types, shaders or weights are exposed here: callers pass raw
 * DXIL blobs and buffer views. The shared root signature is Pithos's compute
 * layout: b0 = 16 x uint32 constants, t0/t1 = SRV, u0/u1/u2 = UAV. PSO index i
 * is built from cfg->shaders[i]; shaders must use that layout.
 *
 * Windows/UWP only at runtime. Every function has a no-op stub on other
 * platforms, so callers can be compiled and tested on Linux.
 */
#ifndef XLLAMA_PITHOS_DX_H
#define XLLAMA_PITHOS_DX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PithosGpu PithosGpu;

/* A buffer view: `opaque` is the backing ID3D12Resource*, private to the
 * implementation. Use the accessors, never the pointer, from callers. */
typedef struct {
    void* opaque;
    uint64_t va;
    size_t size;
    size_t offset;
    unsigned char* map; /* non-NULL for UPLOAD / READBACK views */
} PithosGpuBuffer;

typedef struct {
    const void* bytecode; /* DXIL bytes, owned by the caller for init's duration */
    size_t size;
} PithosGpuShader;

typedef struct {
    int adapter;                    /* -1: adapter with the most dedicated memory */
    const PithosGpuShader* shaders; /* one PSO per entry, may be NULL when shader_count = 0 */
    int shader_count;               /* capped at 32 */
    size_t staging_bytes;           /* 0: 64 MiB staging arena */
} PithosGpuConfig;

typedef enum { PITHOS_GPU_UPLOAD = 0, PITHOS_GPU_DEFAULT, PITHOS_GPU_READBACK } PithosGpuHeap;

typedef enum {
    PITHOS_GPU_COMMON = 0,
    PITHOS_GPU_COPY_DEST,
    PITHOS_GPU_COPY_SOURCE,
    PITHOS_GPU_UAV,
    PITHOS_GPU_GENERIC_READ
} PithosGpuState;

/* One weight matrix upload. `bytes` is a whole number of host_stride rows;
 * gpu_stride is the row pitch in device memory. With repack_q6k, host rows use
 * Pithos's 210-byte Q6_K block and device rows its 212-byte aligned block. */
typedef struct {
    const void* host;
    size_t bytes;
    size_t host_stride; /* 0: one row */
    size_t gpu_stride;  /* 0: same as host_stride */
    int repack_q6k;
} PithosGpuUpload;

/* One recorded compute dispatch. srv[0..1] / uav[0..2] may be NULL. */
typedef struct {
    int shader;
    const uint32_t* constants; /* <= 16 values, written at ROOT_CONST */
    int constant_count;
    const PithosGpuBuffer* srv[2];
    const PithosGpuBuffer* uav[3];
    uint32_t groups[3];
} PithosGpuDispatch;

/* All functions return 1 on success, 0 on failure, except the void ones.
 * `info` receives a one-line description, or why D3D12 is unavailable.
 * upload/read submit the current list: call them outside token recording. */

/* Device, direct queue, allocator, command list, fence/event, root signature
 * and the PSO array. On failure *out stays NULL. */
int pithos_gpu_init(PithosGpu** out, const PithosGpuConfig* cfg, char* info, int infolen);
void pithos_gpu_shutdown(PithosGpu* gpu);

/* Persistent DEFAULT buffer (weights / KV): host bytes go up in staging
 * chunks, in whole rows, with one command list + fence per chunk. */
int pithos_gpu_upload(PithosGpu* gpu, const PithosGpuUpload* u, PithosGpuBuffer* out);

/* Bump allocation from the per-submit scratch arena of the given heap. The
 * arenas (and the staging arena) are reset after every submit. */
int pithos_gpu_alloc(PithosGpu* gpu, PithosGpuHeap heap, size_t bytes, PithosGpuBuffer* out);
void pithos_gpu_arena_reset(PithosGpu* gpu, PithosGpuHeap heap);

/* Recording into the open command list: copy, UAV/resource barrier, dispatch. */
int pithos_gpu_copy(PithosGpu* gpu, const PithosGpuBuffer* dst, size_t dst_offset,
                    const PithosGpuBuffer* src, size_t src_offset, size_t bytes);
int pithos_gpu_barrier(PithosGpu* gpu, const PithosGpuBuffer* buf, PithosGpuState before,
                       PithosGpuState after);

/* Global UAV barrier (pResource NULL): orders every UAV write before the next
 * dispatch, exactly like the original Pithos gpu_d3d12.c. Buffers created in
 * COMMON are UAV-promoted; no transition is needed for them. */
int pithos_gpu_uav_barrier(PithosGpu* gpu);
int pithos_gpu_dispatch(PithosGpu* gpu, const PithosGpuDispatch* op);

/* One command list per token: close, execute, signal + wait on the fence,
 * then reset the allocator and command list for the next token. */
int pithos_gpu_submit(PithosGpu* gpu);

/* Last submit failure: 0 = none, HRESULT, or 0xD0000000|reason on device removed. */
uint32_t pithos_gpu_last_error(PithosGpu* gpu);
uint32_t pithos_gpu_last_stage(PithosGpu* gpu);
/* Last D3D12 debug-layer message (empty when the layer is off). */
const char* pithos_gpu_last_msg(PithosGpu* gpu);

/* Convenience readback: copy src -> readback arena, submit, memcpy to dst. */
int pithos_gpu_read(PithosGpu* gpu, const PithosGpuBuffer* src, size_t src_offset, void* dst,
                    size_t bytes);

/* Escape hatch for kernels that need raw D3D12 recording: these return
 * ID3D12GraphicsCommandList*, ID3D12RootSignature* and ID3D12PipelineState*. */
void* pithos_gpu_command_list(PithosGpu* gpu);
void* pithos_gpu_root_signature(PithosGpu* gpu);
void* pithos_gpu_pso(PithosGpu* gpu, int index);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* XLLAMA_PITHOS_DX_H */
