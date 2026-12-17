# Xbox One S performance receipts — Ministral 3B Reasoning 2512 Q4_K_M

This is historical context, not the current product measurement: these
receipts are for Ministral 3B Reasoning 2512 with the Pithos fork bring-up.
The default model is now VisionPsy2-490M (Q4_K_M main LM plus a Q8_0 vision
projector), and its current numbers live in `docs/benchmarks.md`. No number
here is a VisionPsy2-490M result.

Operator-declared measurements taken on the project Xbox One S (Developer
Mode, "Game" designation) during the Pithos fork bring-up, via the LAN API
on the installed `Pithos.Xbox` package. These are session receipts, not
generated `bench/results/` rows; the generated summary in
`docs/benchmarks.md` remains the upstream Series S/X history.

| Measurement                                    | Value               | Method                                         |
| ---------------------------------------------- | ------------------- | ---------------------------------------------- |
| Decode, greedy (temp 0), 256 tok               | 10.5–10.8 tok/s     | `POST /v1/chat/completions`, usage tokens      |
| Decode, temp 0.15 / top-p 0.95, 256 tok        | 10.5–10.7 tok/s     | same, after sparse-penalties patch (0012)      |
| Sampler time, temp 0.15                        | 5.4 → 1.0 ms/token  | `host breakdown` log before/after patch 0012   |
| Prefill, 2102-token prompt (TTFT)              | 71–79 tok/s (~78)   | streamed, first-token time; ubatch 256 default |
| Prefill, 2102-token prompt, ubatch 64 (before) | 71.4 tok/s          | same method                                    |
| GPU streaming read (gpubw, 1024 MB buffer)     | 38.63 GB/s          | `scripts/bench-gpubw.sh`                       |
| D3D12 selftest                                 | GATE=PASS, 68 cases | `bench-d3d12-selftest.sh --device one-s`       |

Reference points for future iterations on this hardware:

- Decode reads ~2042 MiB of weights per token, so the streaming ceiling is
  ~18–19 tok/s at 38.6 GB/s; the engine sustains ~28 GB/s effective.
- Prefill at 78 tok/s is ~0.47 TFLOPS against a ~1.3–1.4 TFLOPS FP32 peak.
- Rejected by measurement (reverted): GEMM K_TILE 16 (+18% selftest ms),
  GEMM header hoist (+26–42%), direct-L1 activation reads (4.2–4.5× worse),
  async submission ring (neutral; 1 submission per graph call already).

## PerfGPU2 campaign stack (2026-12-11, same-session receipts)

Headless bench (`bench-xbox-gguf.sh`, `--gpu-layers 99`, ubatch 256),
medians of 5 recorded runs; every kept step proven bit-identical
(selftest GATE=PASS + greedy byte-identical vs the Q1 baseline):

| Measurement                                       | Baseline (Q1)          | Stack (final) | Delta  |
| ------------------------------------------------- | ---------------------- | ------------- | ------ |
| Decode, standard-512 prompt, ctx 2048             | 11.28 tok/s (CV 0.17%) | 12.08 tok/s   | +7.1%  |
| Decode, 2131-token prompt, ctx 4096, KV-device on | 11.32 tok/s (KV off)   | 12.75 tok/s   | +12.6% |
| Prefill, 2131-token prompt, ctx 4096              | 78.41 tok/s (CV 0.09%) | 92.14 tok/s   | +17.5% |

Kept, in landing order: xq scratch pre-grow to high-water (prefill
+8.8%), device-KV supports gates (knob-gated; +3.45% long-context
decode at −4.3% prefill, ships OFF), flash-attn dead-qrow guard
(decode +7.8% stacked), PV output remap (prefill +7.9% stacked),
decode-only vectorized-V GQA variant (decode-long).

Rejected by measurement in this campaign (all reverted, receipts in
`bench/results/r7-*.csv`): f32x loop diet (+0.09%), `/O2` without
`/Gfp` for MMV (flat at the selftest gate), Q6_K repack incl.
token_embd (+0.18% / −0.08%), RAW-only barriers (+0.45% stacked),
ubatch 512 (loses the whole stack), double-buffered GEMM both tiles
(64-row exceeds the cs_5_1 LDS limit; 48-row −14% prefill), 128-row
GEMM tile (−25% prefill), GQA-shared prefill kernel (−13%), MMV
one-block prefetch (−5…−18% on Q4_K shapes).

Ceiling analysis carried forward: the MMV kernel alone sustains
~39 GB/s packed in the selftest (≈ streaming peak), while wall-clock
decode moves ~23.5 GB/s of weights — the remaining gap is dispatch
tails/count (~140 dispatches/token) and non-MMV work, not the kernel.
Prefill at 92 tok/s is ~0.57 TFLOPS against ~1.35 TFLOPS FP32 peak.

## PerfGPU3 round (2026-12-12): every remaining lever measured

Twelve research/implementation fronts; every arm below was integrated
behind a knob, built in CI and measured on the console (ABAB same
install where applicable), then reverted on a negative result:

| Arm                          | Axis    | Result vs stack                          |
| ---------------------------- | ------- | ---------------------------------------- |
| Register-pipelined GEMM      | prefill | −9.0% (83.96 vs 92.28)                   |
| Gate+up+SwiGLU fusion (GEMM) | prefill | −2.8%                                    |
| Gate+up+SwiGLU fusion (MMV)  | decode  | −10.4%                                   |
| Persistent grid-stride MMV   | decode  | +0.5% (null)                             |
| RoPE-epilogue (mega stage 1) | decode  | −3.3%                                    |
| Dedicated lm_head kernel     | decode  | −0.4% (null)                             |
| xf4-swizzled LDS GEMM        | prefill | −41.2%                                   |
| FA PV float4 (vec4)          | prefill | −4.3%                                    |
| 128-thread GEMM variant      | prefill | −21.9%                                   |
| GEMM group swizzle           | prefill | −0.3% (null; −27% on FFN selftest shape) |

Kept from this round: prefill selftest cases + FA case in the
selftest (verifier PREFILL set behind `--require-prefill`); the
PerfGPU2 stack above is unchanged. No bit-exact lever found in this
round moves prefill materially toward 140 tok/s; the shipping GEMM
kernel remains the fastest measured variant on this
compiler/hardware pair.

DXC experiment (same round): the One S driver accepts DXIL cs_6_0
blobs (PSO creation succeeds despite `D3D12_FEATURE_SHADER_MODEL`
reporting 5.1), but DXC `-O3` codegen ties FXC on both the GEMM
(prefill 92.04 vs 92.18 tok/s) and the MMV kernels (decode null,
selftest packed within noise). Compiler swap reverted; the final
installed package is the PerfGPU2 stack above (prefill spot-check
92.2 tok/s, chat verified).

Wave-intrinsic round: a DXC SM6.0 warp-tile GEMM (WaveReadLaneAt
operands, zero groupshared/barriers) was rejected at PSO creation
by the device driver (`gemm-wave PSO unavailable, shipping kernel
kept` in the console log) despite SM6.4 documentation — the DXIL
avenue is closed on this device/driver combination.

Tolerance round (owner relaxed bit-exactness; proof = selftest
rel_err tolerance + coherent text): tree reduction in the FastMath
branch (prefill 92.27, null), FXC `/O3` (91.97, null, GATE=PASS),
split-K GEMM and K-outer loop interchange (both refuted on paper by
traffic/occupancy arithmetic before implementation: accumulator
traffic 113–1,812 MB vs 12.6 MB of X rereads, GPU L2 = 512 KB).
With both proof regimes exhausted, 92 tok/s prefill / 12.1 tok/s
decode is the measured ceiling of the explored design space on this
compiler/hardware pair; every structural variant of the GEMM, MMV,
attention, dispatch and memory paths measured slower or null
against the shipping kernels.
