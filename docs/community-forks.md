# Community forks

Historical record of public forks of the upstream
[xllama](https://github.com/gianlucamazza/xllama) project reviewed for this
repository; its issue and PR links point at upstream. This repository is
[`Sco-a/visionpsy2-xbox`](https://github.com/Sco-a/visionpsy2-xbox)
(VisionPsy2-490M, package `Pithos.Xbox`).

This page is a dated record of what was taken from public forks and why the
rest was not. It is not a roadmap or a support list. The initial review was on
2026-10-14; the last addendum is 2026-11-26 (llama.cpp `d812350` unless noted).
Every fork keeps the MIT licence.

| Fork                                                        | Taken                                                                                                                                   | Not taken                                                |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| [SamirCharleston](#samircharleston-vision-spike)            | llama.cpp warnings on every load (credited in the commit)                                                                               | batch cap, repack opt-out, mmap revival, vision code     |
| [bjoern2088](#bjoern2088-xbox-one-x)                        | hybrid-cache prefix snapshots (rebuilt in-tree, 2026-11-23)                                                                             | Xbox One X port                                          |
| [http-hadi](#http-hadi-d3d12f)                              | evidence for [#273], [#274], [#275] and the [#313] design                                                                               | the vendored D3D12F backend                              |
| miguelenes                                                  | already in `main` (#261, `4100bc2`)                                                                                                     | —                                                        |
| nyzxor, hjotha, mr-wfj                                      | —                                                                                                                                       | no commits ahead                                         |
| [maxmorrison74](#maxmorrison74-xllama-on-steroids)          | optional debug dashboard idea (rebuilt in-tree)                                                                                         | rebrand, background, soundtrack, footer credit           |
| [Chorss](#chorss-contributor-updates)                       | opt-in F32 bias ADD on D3D12 ([#504](https://github.com/gianlucamazza/xllama/pull/504)); GGUF thread knob (rebuilt in-tree, 2026-11-23) | —                                                        |
| [vetax-by](#vetax-by-demand-loaded-moe-experts)             | a data point for [#273] and the SSD assessment                                                                                          | the expert-loading runtime and its llama.cpp patches     |
| [EgbertJiang](#egbertjiang-xbox-one-s)                      | Gemma 4 chat template (rebuilt in-tree, credited)                                                                                       | Xbox One S port, `/chat` page, second model root         |
| [christopherbearman](#christopherbearman-d3d12-mmv-and-lcm) | D3D12 MMV for IQ3_XXS, IQ4_XS, Q5_K and the LCM scheduler (rebuilt in-tree, 2026-11-23), browser chat UI not taken                      | browser chat UI                                          |
| [xdrury-du](#xdrury-du-xbox-one-x)                          | —                                                                                                                                       | Xbox One X port, Ministral 3 3B profile, One X GPU probe |

## SamirCharleston: vision-spike

Branch `vision-spike`, 18 commits on a July base.

**Taken: llama.cpp warnings on CPU-only loads** ([#345]). `main` installed a llama
log callback only on the d3d12 path, after GPU init, so a CPU load's warnings
went to llama's default stderr logger, which UWP never shows. `install_llama_log`
(`src/bridge/llama_gpu.h`) now sets one non-throwing callback once, before the
first load on every path. It is set exactly once because `llama_log_set` writes
process-global llama and ggml state without a lock.

**Not taken: `n_batch`/`n_ubatch` capped at `min(n_ctx, 512)` when unset.**
The pin already defaults `n_ubatch` to 512, and the cap would reduce embedding
inputs from 2048 to 512 and silently disable `--ubatch` above 512 ([#172]).
**Not taken: `use_extra_bufts = false`**, which would turn off the CPU repack
buffers that gave the measured GGUF prefill and load gains (#155).

## EgbertJiang: Xbox One S

Branch `codex/xbox-one-s-compat` at `1e72e2d` (2026-11-08), based on
`a13d237` and its llama.cpp pin `b29c606`. The commit backports upstream's
d3d12 ggml backend to the older pin and changes it for a console without AVX2
and Shader Model 6.4 (scalar signed-byte products, `cs_5_1` DXBC compiled with
fxc, a `-CpuTarget AVX|Baseline` build option, and 256-byte-padded D3D12
buffers). This repository keeps the upstream D3D12 path; the Gemma 4 chat
template idea was taken and rebuilt in-tree. Not taken: the Xbox One S port,
the `/chat` page and a second model root.

## bjoern2088: Xbox One X

Branch `xbox-one-x` at `6a4b20c` (2026-10-12). **Taken:** hybrid-cache prefix
snapshots for API prefill reuse, rebuilt in-tree in `prefix_snapshot.h`
(2026-11-23). **Not taken:** the Xbox One X port.

## http-hadi: D3D12F

Branch `d3d12f` at `4f0e1b1`. Reviewed as an experiment for the D3D12 kernel
plan ([#273], [#274], [#275], [#313]). **Not taken:** the vendored D3D12F
backend; the evidence informed the D3D12 kernel work.

## maxmorrison74: xllama-on-steroids

Branches `codex/process-compute-admission-macos-build` and
`codex/xllama-on-steroids-branding` (2026-10-20). **Taken:** the optional
debug-dashboard idea (rebuilt in-tree, `debug_dashboard.h`). **Not taken:**
rebrand, background, soundtrack and footer credit.

## Chorss: contributor updates

The fork at `fe16c71` (2026-11-21) included opt-in F32 projection bias ADD on
D3D12, merged upstream as `31af4f0`. The GGUF `gguf_n_threads.txt` knob was
rebuilt in-tree (2026-11-23). The fork also shipped a browser chat UI
(`cursor/decision-models-spike-8b6e`); it is a presentation layer, not taken.

## vetax-by: demand-loaded MoE experts

Branch `codex/ua50-ssd-moe` at `bfbd0f8` (2026-11-14/15), based on `4db5152`.
An SSD MoE integration plan tracks the work at `61bf63a`; console reports cover
a bounded CPU completion. **Taken:** a data point for [#273] and the SSD
assessment. **Not taken:** the expert-loading runtime and its llama.cpp
patches; it is not part of the product path.

## christopherbearman: D3D12 MMV and LCM

Pinned diff `bbf0104` (25 commits ahead of upstream `20418229`). **Taken:**
D3D12 MMV for IQ3_XXS, IQ4_XS and Q5_K, and the opt-in LCM scheduler (both
rebuilt in-tree, 2026-11-23). **Not taken:** the browser chat UI.

## xdrury-du: Xbox One X

Branches `codex/xbox-one-cpu-baseline`, `codex/ministral3-one-x`,
`codex/ministral-one-x-experiments` and `codex/one-x-gpu-probe` at `3176b0e`
(2026-11-20). **Taken:** nothing. **Not taken:** the Xbox One X port, the
Ministral 3 3B profile and the GPU probe notes.

[#172]: https://github.com/gianlucamazza/xllama/issues/172
[#273]: https://github.com/gianlucamazza/xllama/issues/273
[#274]: https://github.com/gianlucamazza/xllama/issues/274
[#275]: https://github.com/gianlucamazza/xllama/issues/275
[#313]: https://github.com/gianlucamazza/xllama/issues/313
[#345]: https://github.com/gianlucamazza/xllama/pull/345
