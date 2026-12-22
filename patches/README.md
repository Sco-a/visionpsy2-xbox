# patches/

Patches against the pinned `llama.cpp` submodule. Every build that compiles
llama.cpp applies all of `patches/0*-*.patch`: the Linux CMake build (CLI and
host tests) and both UWP variants that compile ggml (`uwp/ggml-uwp.vcxproj`):
the shipping `unified` variant (`XLLAMA_USE_ORT=1` + `XLLAMA_USE_LLAMA=1`) and
the bench-only `llamacpp` variant. So host tests run the source the console
ships. `scripts/apply-llama-patches.sh` applies them in order and is idempotent
per patch; CMake configure runs it with `--check` and stops if one is missing.

The numbered series contains AppContainer guards, xllama-specific fixes and
backports. Each backport identifies its upstream source for the next pin review.

## Active patches

| File                                               | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0001-uwp-appcontainer-guards.patch`               | Guard Win32 desktop-only APIs across **5 files** via **`WINAPI_FAMILY_PARTITION(DESKTOP)` only** (VS + uwp-crossbuild both set `WINAPI_FAMILY=APP` for UWP). Top-level `#if` lines in `common.cpp` and `llama-mmap.cpp` test `LLAMA_WIN32_APP_PARTITION`, defined only under `_WIN32 && WINAPI_FAMILY`: the partition macro does not exist off Windows, and GCC rejects it in a portable `#if`. Stubs registry CPU-name (`ggml-cpu.cpp`), `SetThreadAffinityMask` / power throttling (`ggml-cpu.c`), packaged `LoadPackagedLibrary` (`ggml-backend-dl.cpp`), desktop mmap/mlock/prefetch (`llama-mmap.cpp`, including `PrefetchVirtualMemory` / `WIN32_MEMORY_RANGE_ENTRY`), and `GetActiveProcessorCount` in `common/common.cpp` (falls back to `hardware_concurrency`; `llama-common-uwp.vcxproj`, ADR 0004). No dual `XLLAMA_UWP` workaround — the family partition is the contract. Always run `./scripts/apply-llama-patches.sh` before a Linux UWP build; gate the PE with uwp-crossbuild’s `pe-import-audit` (on PATH after install; use uwp-crossbuild ≥ 0.5.1 — the launch floor). |
| `0003-kv-cache-k-shift-unallocated-input.patch`    | Backport of the `llm_graph_input_k_shift::set_input` hunk of upstream [`3e4dfa8f39f9`](https://github.com/ggml-org/llama.cpp/commit/3e4dfa8f39f9) (#29778). A model with no RoPE layer (Granite-4.0-H: `rope.scaling.finetuned=false`) builds a K-shift graph that never reads `k_shift`, so the input has no buffer and the #169 context shift aborts on `GGML_ASSERT(buffer)`. Drop at the [#522](https://github.com/gianlucamazza/xllama/issues/522) pin bump.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `0004-recurrent-state-fill-zero.patch`             | Backport of the `llm_graph_context::build_rs` hunk of upstream [#31913](https://github.com/ggml-org/llama.cpp/pull/31913) (merged 2026-11-18). The reset of a cleared recurrent state multiplied it by 0, so a NaN anywhere in the state stayed NaN for the rest of the session; `ggml_fill_inplace` writes 0. Affects every recurrent and hybrid model (LFM2, Granite-4.0-H). Drop at the [#522](https://github.com/gianlucamazza/xllama/issues/522) pin bump.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `0005-required-tool-call-no-content-prefix.patch`  | xllama fix, not upstream yet ([#563](https://github.com/gianlucamazza/xllama/issues/563)). With `tool_choice` `required` (and xllama's named choice, which maps to it), the LFM2 parser and the template autoparser built the grammar as free content up to the call marker, then the calls, so a model could spend its whole budget on text and never call (lfm25-1.2b-instruct on Series S, 2 of 4 named requests). REQUIRED now admits only reasoning, then calls, as `common/parsers/gemma4.cpp` already does. Drop when a pin bump contains an equivalent change.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `0006-peg-escape-control-chars-in-tool-args.patch` | Backport of upstream [#31937](https://github.com/ggml-org/llama.cpp/pull/31937) (merged 2026-11-10), the `common/chat-peg-parser.cpp` hunk. A pythonic tool call with a raw control character inside a string argument (a newline in `code='a\nb'`) became invalid JSON and failed to parse; `normalize_quotes_to_json` now escapes characters below 0x20 inside quoted strings. LFM2/LFM2.5 tool calls go through it ([#610](https://github.com/gianlucamazza/xllama/issues/610)). Drop at the [#522](https://github.com/gianlucamazza/xllama/issues/522) pin bump.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `0007-lfm2-undeclared-tool-calls-in-auto.patch`    | Backport of upstream [#32164](https://github.com/ggml-org/llama.cpp/pull/32164) (merged 2026-11-14), adapted ([#610](https://github.com/gianlucamazza/xllama/issues/610)). The LFM2 tool-call grammar admits calls to undeclared tools, listed last so a declared tool still wins; before, such a call was forced onto a declared tool or failed to parse. xllama allows it in `auto` mode only: `required` and the named choice (which maps to `required` with one schema) keep a grammar of declared names, so those requests still return a call to a tool they offered. The `python_style_tool_calls` hunk is re-applied by hand (the pin names its rules by tool name, upstream by index). Drop at the #522 pin bump, after checking upstream's `required` behaviour. Measured on device: [`bench/results/2026-11-27-lfm2-tool-parser-backports/`](../bench/results/2026-11-27-lfm2-tool-parser-backports/).                                                                                                                                                                           |
| `0008-mtmd-embed-dedup.patch`                      | xllama: `mtmd_encode_impl` caches the normalized f32 pixels and the embedding of the last 8 idefics3 image slices and reuses the embedding on an exact pixel match. SmolVLM's overview and its single 1x1 tile are identical, so the encoder runs once instead of twice (~101 s to ~51 s on the console CPU encoder). LFM2 image batches are cached the same way, with the key being the concatenation of every tile's pixels. Gate: IDEFICS3 (one batch entry, no lead_pad/viewsep/newline/anyres) or LFM2; the byte compare makes a hash collision harmless. Drop when upstream adds an equivalent cache.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `0013-im2col-f32-out-for-f16-kernel.patch`         | xllama-only. `ggml_conv_2d` emits F32 im2col output for F16 kernels (the Qwen-VL patch embed) instead of F16, so the following F32X GEMM accepts the activation on the D3D12 backend; F32 kernels keep the F16 output (SmolVLM path unchanged). Without it the im2col+GEMM patch embed falls back to CPU islands in the tower graph.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `0014-cpu-mul-mat-f32-act-f16-weight.patch`        | xllama-only. CPU backend `supports_op` accepts `MUL_MAT` with an F32 activation as src0 and an F16 kernel as src1 (the `ggml_conv_2d` decomposition under 0013). The compute kernel already handles the combination; without it no backend supports the patch-embed GEMM and `ggml_backend_sched_split_graph` aborts on its pass-4 assert, killing the app at the first tower encode.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `0015-h20-ubatch-timing.patch`                     | xllama-only, H20 instrumentation. `llama_context::process_ubatch` (`src/llama-context.cpp`) times `build_graph` and `set_inputs` with `ggml_time_us()` only when env `XLLAMA_H20_TIMING` is set (by `init_gpu` from `d3d12-h20-timing.txt`), and emits one `h20-ubatch reused=... build_ms=... set_inputs_ms=... nodes=... tokens=...` line per ubatch, only on a rebuild or a prefill (`n_tokens > 1`). Separates LM graph build/reuse from compute in the H20 profile (design `h20-outside-instrumentation.md` sections 3.2/5.4); with the knob off no clock is read and nothing is logged.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `0017-clip-graph-cache-qwen3vl.patch`              | xllama-only, H76. `clip_encode` (`tools/mtmd/clip.cpp`) keeps a one-slot cache of the last built QWEN3VL graph (builder + sched allocation) in `clip_ctx` and reuses it when the shape signature matches: proj_type is QWEN3VL, not audio, image batch with `out_embd`, and flash_attn_type + patch_size + batch count + the first two entries' `nx`/`ny` are equal. Inputs (`inp_raw`, `positions`) are re-uploaded on every call and the output is read back after compute, so a hit skips only build + split + alloc; a miss drops the cached builder before rebuilding (every build overwrites `buf_compute_meta`), and a failed compute invalidates the cache. Gated by env `XLLAMA_CLIP_GRAPH_CACHE`, set by `init_gpu` from `d3d12-clip-graph-cache.txt`; default off. Other projectors keep the rebuild-every-encode path until their builder's branch inputs are audited. Design: `Plano/Agentes/TTFT/heavy/h76-graph-builds.md`.                                                                                                                                                  |
| `0016-h20-sched-timing.patch`                      | xllama-only, H20 instrumentation. In `ggml/src/ggml-backend.cpp`, `ggml_backend_sched_alloc_graph` times `split_graph` separately from `alloc_splits` and emits one `h20-sched split_ms=... alloc_ms=... changed=... splits=... nodes=...` line per allocation; `changed` is the `backend_ids_changed` computed inside `alloc_splits`, exposed as `last_backend_ids_changed` on the sched rather than recomputed in the caller. `ggml_backend_sched_compute_splits` accumulates the pre-split sync block, the boundary-copy loop and the compute segment, and emits one `h20-compute splits=... sync_ms=... copy_ms=... compute_ms=...` line only when multi-split or on the first compute after a changed allocation. Both lines are gated by env `XLLAMA_H20_TIMING`, set by `init_gpu` from `d3d12-h20-timing.txt`; with the knob off no clock is read and nothing is logged. Design `h20-outside-instrumentation.md` sections 3.3/5.5.                                                                                                                                                  |
| `0018-qwen35-shortconv-keepalive.patch`            | xllama-only. Marks `qkv_mixed` and the gathered conv-state temporary as `ggml_set_output` in the qwen35/qwen35moe layer builders (with a new `pin_state_out` out-param on `build_conv_state`) so the ggml allocator cannot free or recycle that storage for the SSM_CONV output Y (read/write hazard); enables the D3D12 fused shortconv path. Replaces an earlier zero-element CPY keep-alive variant that did not engage on console.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |     |

Rebased against `d81235049` on 2026-10-12; the `common.cpp` guard was added on 2026-10-14. Patch 0002 was retired because
upstream `ggml/src/ggml-cpu/ops.h` now uses fixed cache-line sizes and no longer
references `std::hardware_destructive_interference_size`; there is no matching
code left to patch. The CPU backend remains statically linked on UWP.

## Applying

```bash
git submodule update --init --recursive
./scripts/apply-llama-patches.sh           # idempotent; CI runs it for every build
./scripts/apply-llama-patches.sh --check   # what CMake configure runs
```

## Rebasing after a submodule bump

For the [#522 pin review](https://github.com/gianlucamazza/xllama/issues/522), inspect each cited upstream change on a clean candidate checkout before applying the local series. The script checks `git apply --reverse --check` first and counts a reverse-applicable patch as already present, including when upstream supplies the hunk. Changed surrounding code can also prevent either direction from applying. Compare the implementation and run the relevant regression before dropping a backport. Rebase any remaining xllama-specific behavior, including required AppContainer guards, into tracked patches: each patch is a plain `git diff`, so edit the candidate checkout and regenerate it with `git -C llama.cpp diff -- <files> > patches/<name>.patch`.

Run `scripts/check-uwp-sources.sh` on the patched candidate before building both
UWP variants. It compares the llama, ggml/CPU and chat source directories with
the two MSBuild projects, including wildcard matches. Review new backend
directories and changes to the chat link closure separately. The upstream common
sources omitted from UWP are listed in `scripts/check-uwp-sources.py`.

## 0009-clip-weights-buft

xllama-only. `clip_model_loader` asks the layer backend, through the registry's
`get_proc_address`, for a device-local heap for the mmproj weights. The D3D12
backend returns `D3D12_Weights` (DEFAULT heap, no CPU snooping) so the encoder
weights live where the encoder reads them; otherwise the allocation stays on
`D3D12_Host`. Purpose: the vision encoder streams 556 MiB of weights per image
and the CPU-snooped host heap is ~0.4x for GPU reads.

## 0011-kv-cache-device-buft

xllama-only. `llama_kv_cache` asks the layer backend, through the registry's
`get_proc_address("xllama_kv_buft")`, for a device-local KV heap. The D3D12
backend returns `D3D12_KV` (DEFAULT + ALLOW_UNORDERED_ACCESS) when
`d3d12-kv-device.txt` is on; otherwise the proc returns null and the cache
stays on `D3D12_Host`. Purpose: the decode attention rereads K/V every token
and the CPU-snooped host heap is ~0.4x for GPU reads.

## 0013-im2col-f32-out-for-f16-kernel

xllama-only. `ggml_conv_2d` now emits F32 im2col output when the kernel tensor
is F16 (previously only BF16 got F32; everything else got F16). The Qwen-VL
vision patch embed has F16 weights, and the following GEMM on the D3D12
backend (F32X) requires an F32 activation, so the whole patch embed used to
fall back to CPU. F32 kernels are unchanged (still F16 output), so towers with
F32 patch weights (SmolVLM) keep their current path. The CPU fallback computes
the same convolution (F16 weights x F32 activations dequantize as before); the
convolution result type is unchanged.

## 0014-cpu-mul-mat-f32-act-f16-weight

xllama-only. `ggml_conv_2d` passes the activation as `src[0]` and the kernel as
`src[1]`; with 0013 the activation is F32 and the kernel is F16. The CPU
backend's `MUL_MAT` support rule (activation must be F32, or match the weight's
`vec_dot_type`) rejects that pairing even though the compute kernel handles it,
so with the D3D12 backend also refusing (its F32X gate expects the standard
src order) the scheduler finds no backend for the patch-embed GEMM and aborts
in `ggml_backend_sched_split_graph` (pass-4 assert) on the first tower encode.
Accepting `(src0 F32, src1 F16)` restores the CPU fallback island; bringing the
GEMM itself to the GPU needs the swapped-order F32X path in the D3D12 backend.

## 0015-h20-ubatch-timing

xllama-only, H20 profile instrumentation (design:
`Plano/Agentes/TTFT/heavy/h20-outside-instrumentation.md` sections 3.2/5.4).
The knob `d3d12-h20-timing.txt` makes `init_gpu` set env `XLLAMA_H20_TIMING=1`
before the first graph; `process_ubatch` reads it once
(`static const bool h20_on`) and, only when set, times `build_graph` and
`set_inputs` with `ggml_time_us()`, emitting one
`h20-ubatch reused=... build_ms=... set_inputs_ms=... nodes=... tokens=...`
line per ubatch where `!reused || n_tokens > 1` (rebuild or prefill; 1-token
decode reuse stays silent). The `h20-` substring in the bridge log allowlist
(`src/bridge/llama_gpu.h`) lets the `LLAMA_LOG_INFO` line reach `xllama.log`.
Purpose: separate LM graph build/reuse from compute in the H20 profile, so a
rep answers "did the LM rebuild?" without the commented-out upstream timers.
`build_ms` covers only `model.build_graph`, not `ggml_backend_sched_alloc_graph`
(split+alloc); the reuse branch reports `reused=1` with `build_ms=0`. With the
knob off no clock is read and nothing is logged: zero timing cost.

## 0016-h20-sched-timing

xllama-only, H20 profile instrumentation (design:
`Plano/Agentes/TTFT/heavy/h20-outside-instrumentation.md` sections 3.3/5.5).
The H20 profile left `lm_outside_ms` (median about 162 ms) with no owner after
`build_ms` came back at about 1.4 ms, so split and allocation inside the
scheduler were still invisible. `ggml_backend_sched_alloc_graph` now times
`ggml_backend_sched_split_graph` (`split_ms`) separately from
`ggml_backend_sched_alloc_splits` (`alloc_ms`, which covers the `gallocr`
reserve/alloc work, including any per-buffer resource creation) and emits one
`h20-sched split_ms=... alloc_ms=... changed=... splits=... nodes=...` line
per allocation, also on the `alloc_splits` failure path. `changed` is not
recomputed in the caller: `alloc_splits` stores its own `backend_ids_changed`
result in the new sched field `last_backend_ids_changed`, the single
computation of that predicate. `ggml_backend_sched_compute_splits`
accumulates three segments per compute in microseconds: `sync_ms` for the
pre-split sync block, `copy_ms` for the whole boundary-copy loop (including
the waits inside that loop), and `compute_ms` for the compute block (the
normal path is the single `ggml_backend_graph_compute_async` call; the
`callback_eval` path's chunked computes and syncs are included). It emits one
`h20-compute splits=... sync_ms=... copy_ms=... compute_ms=...` line at the
end, only when `sched->n_splits > 1` or on the first compute after a changed
allocation: `compute_splits` consumes `last_backend_ids_changed` (clears it,
only under the knob) so a reused decode compute does not re-log on a stale
flag, while a multi-split graph still logs per compute by design. A compute
failure returns before the line. Both timers read the env once through a
`static const bool` helper (`XLLAMA_H20_TIMING`, set by `init_gpu` from
`d3d12-h20-timing.txt` before the first graph) and guard every clock read
with a ternary/`if`, so the knob off reads no clock and logs nothing; the
`h20-` substring in the bridge log allowlist (`src/bridge/llama_gpu.h`) lets
the `GGML_LOG_INFO` lines reach `xllama.log`. Reading care: on the synchronous
D3D12 backend `compute_ms` includes the fence wait, so it approximates the
graph wall time and must not be summed with the `d3d12-phase` wall.

## 0017-clip-graph-cache-qwen3vl

xllama-only, H76 (design: `Plano/Agentes/TTFT/heavy/h76-graph-builds.md`
R4). `clip_encode` rebuilt the vision-tower graph and re-allocated it on
every encode (`ggml_backend_sched_reset` + `build` +
`ggml_backend_sched_alloc_graph`); for the measured QWEN3VL tower that
bucket (`tower_outside_ms` minus split+alloc) was about 13 ms per request
with the split between build and the input uploads unmeasured. The patch
keeps the last built graph in a one-slot cache on `clip_ctx` (the builder
owns the `ggml_context` over `buf_compute_meta`, so a miss must destroy
the cached builder before the next build overwrites that buffer) and
reuses it, sched allocation included, when the signature matches. The
signature is proj_type (gated to `PROJECTOR_TYPE_QWEN3VL`, the audited
builder), `flash_attn_type`, `patch_size`, the batch entry count, and
`nx`/`ny` of the first two entries (temporal merge reads only the first
two frames); audio inputs, gen-audio paths (`out_embd == nullptr` or a
gen process) and empty batches are never eligible. Every call still
uploads `inp_raw` and the per-call inputs (`positions` for QWEN3VL) and
reads the output back after compute, so a hit changes only where the
graph came from, not the data path; a failed compute clears the cache so
a poisoned sched state is never reused. Gated by env
`XLLAMA_CLIP_GRAPH_CACHE`, set by `init_gpu` from
`d3d12-clip-graph-cache.txt` before the first graph; with the knob off
the path is the pre-patch rebuild. Under the env, one
`h20-clip-cache hit=... nodes=... nx=... ny=... batch=...` line per
encode reaches the log through the bridge allowlist substring `h20-`.
Extending the gate to other projectors requires auditing each builder
for branch inputs beyond shape (params-dependent builders such as the
gen-audio ones stay out).
