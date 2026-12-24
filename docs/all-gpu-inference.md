# All-GPU inference (vision, LLM and Pithos text)

Status: the SmolVLM-256M vision pipeline (encoder and LLM) runs on the D3D12
backend, and the LFM2.5-1.2B text path (Pithos) runs on its GPU backend. The CPU
keeps only the I/O and sampling around the model: image decode/resize,
tokenization, the sampler and logits readback, the HTTP API and the session
orchestration. **All model compute is on the GPU.**

These receipts are from the bench models (SmolVLM-256M vision, LFM2.5-1.2B text),
not from the shipping default. The product model is VisionPsy2-490M (Q4_K_M main
LM plus a Q8_0 vision projector); its current numbers live in
[benchmarks.md](./benchmarks.md), and this page claims none for it.

This page is the authoritative home for that split and for the measured
numbers. The LAN contract is [api-endpoint.md](./api-endpoint.md); the GGUF
decode design is [gguf-gpu-decode.md](./gguf-gpu-decode.md); console gates are
in [console-validation-runbook.md](./console-validation-runbook.md).

## 1. Pipeline

```text
image file / data URI
  -> CPU: stb_image decode, resize, normalize, tokenize   (mtmd)
  -> GPU: clip encoder                                     (D3D12)
       IM2COL -> patch embed (F16) -> 12 x (NORM, QKV Q8_0,
       attention F32, SOFT_MAX, wo, FFN) -> post_ln ->
       pixel shuffle (CPY 3D) -> projector
  -> GPU: LLM                                              (D3D12)
       Q4_K/Q6_K GEMM/MMV, FA (32/8 GQA), KV, RoPE,
       RMSNorm, SwiGLU
  -> CPU: sampler (llama_sampler_sample), logits readback
  -> text
```

The text path is the same idea with a different front end: the Pithos backend
runs the LFM2.5-1.2B forwards on the GPU; the CPU samples and serves the API.
The two paths share the D3D12 device but not the model graph.

## 2. Controls

| Knob                             | Meaning                                                                                                                                                                 |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `d3d12-vision.txt=1`             | registers the D3D12 backend for the vision session and enables the encoder/LLM GPU path                                                                                 |
| `d3d12-flash-attn.txt=1`         | D3D12 flash attention for the LLM (32/8 GQA, F16 mask); required for the all-GPU LLM path                                                                               |
| `d3d12-fa-d128.txt=0`            | opt-out: the d=128 FA (Ministral 3B) stays on the CPU; default on                                                                                                       |
| `d3d12-rope-yarn.txt=0`          | opt-out: YaRN RoPE stays on the CPU; default on (the cache applies the ramp and mscale)                                                                                 |
| `d3d12-f32x.txt=1`               | raw-F32 activation GEMM/MMV for Q4_0/Q8_0/F16; on the One S it also enables the Q4_K F32X default                                                                       |
| `d3d12-q4k-f32x.txt=1`           | force Q4_K on F32X (`0` forces q8_K); default: on for SM <= 5.1 (One S), off for Series S/X                                                                             |
| `d3d12-gemm-pipe.txt=0`          | opt-out on SM 5.1 for the software-pipelined 64x64 Q4_K/Q6_K GEMM; other SMs opt-in; a missing blob falls back to the shipping GEMM                                     |
| `d3d12-gemm-vec.txt`             | `2` (default) selects the row-major `float2` LDS Q8_0/Q4_K/Q6_K 64-column GEMM; `4` selects the opt-in `float4` variant; `0` keeps the shipping GEMM                    |
| `d3d12-repack-q6k.txt=0`         | opt-out: upload Q6_K blocks padded 210->212 B and use direct aligned dword loads in the 64-column vec2 GEMM; default on (token_embd is not repacked)                    |
| `d3d12-fa-tower-v2.txt=1`        | opt-in tower flash-attention v2 (QT=48, `float4` LDS rows); falls back to tower48/tower when its blob is absent                                                         |
| `d3d12-fa-tower-v3.txt=1`        | opt-in tower flash-attention v3 (one thread per query row for softmax, four barriers per KV step); takes precedence over v2 when both are set                           |
| `d3d12-gemm-tile4x8.txt=1`       | opt-in 64x128 4x8 Q8_0 GEMM variant for `ncols % 128 == 0`; falls back to the vec2/fast GEMM otherwise                                                                  |
| `d3d12-gemm-q8super.txt=1`       | opt-in Q8_0 64x128 supertile GEMM; needs the generated blob and the strict shape gate                                                                                   |
| `d3d12-shortconv-fused.txt=0`    | fused SSM shortconv for qwen35/qwen35moe (patch 0018 keep-alives pin the reads); default on for those arches with exact `0` opt-out; other architectures opt-in via `1` |
| `d3d12-shortconv-v2.txt=0`       | opt-out: token-window shortconv v2 (`TOKENS_PER_THREAD=4`, aligned with the fused chain); default on                                                                    |
| `d3d12-shortconv-silu.txt=0`     | opt-out: fold `conv_output_silu` into shortconv v2 (requires v2); default on                                                                                            |
| `d3d12-gdn-split.txt=1`          | opt-in: GDN prefill v3, two workgroups per head over split value columns                                                                                                |
| `d3d12-gdn-v4.txt`               | GDN prefill selection: `2` (default) splits v4 over value-column halves (T > 1, 2*Hv*B <= 64); `1` non-split v4; `0` v2; absent split PSO or conditions fall back to v2 |
| `d3d12-upscale-v2.txt=0`         | opt-out: LDS-tiled coalesced bilinear upscale v2 (pos_embd 48x48->32x32); default on                                                                                    |
| `d3d12-fa-tower64.txt=1`         | opt-in: tower flash-attention QT=32 x KVSTEP=64, K/V packed F16 in LDS, K prefetch                                                                                      |
| `d3d12-gemm-f32x-v2.txt=1`       | opt-in: Q4_K/Q6_K F32X v2 with transposed `float4` LDS (`2` `ds_read_b128` per k)                                                                                       |
| `d3d12-gemm-epilogue.txt=0`      | opt-out: fuse Q8_0 bias/residual/GELU into the GEMM epilogue; default on                                                                                                |
| `d3d12-ln-affine.txt=0`          | opt-out: fuse vision LayerNorm `NORM -> MUL(w) -> ADD(b)` into one dispatch; default on                                                                                 |
| `d3d12-elem-vec4.txt=1`          | opt-in: vec4 Load4/Store4 elementwise kernels (GELU, ADD, MUL, SiLU, SWIGLU, SCALE)                                                                                     |
| `d3d12-gemm-q8-v2.txt=1`         | opt-in: Q8_0 `float4`-LDS v2 GEMM variant                                                                                                                               |
| `d3d12-elementwise.txt=1`        | F32 elementwise kernels (norm, GELU, bcast MUL/ADD, bias)                                                                                                               |
| `d3d12-kv-ops.txt=1`             | KV writes, CPY/CONT 3D and CONCAT                                                                                                                                       |
| `d3d12-softmax.txt=1`            | F32 softmax                                                                                                                                                             |
| `d3d12-vision-max-ops.txt=6`     | ops per submission; the default. `1` is the bring-up value                                                                                                              |
| `d3d12-vision-oplog.txt=1`       | one `vision batch` line per submission and per-match GEMM epilogue log (debug)                                                                                          |
| `d3d12-sched-debug.txt=1`        | `GGML_SCHED_DEBUG=2`: prints splits and nodes. It inflates the vision prefill (log I/O); use only to inspect the graph                                                  |
| `d3d12-vision-cpu.txt=1`         | opt-out: the vision LLM stays on the CPU (`llm_gpu=0`)                                                                                                                  |
| `d3d12-vision-encoder-cpu.txt=1` | opt-out: the clip encoder stays on the CPU (`encoder_gpu=0`)                                                                                                            |
| `pithos-backend.flag`            | the LFM2.5-1.2B text path uses the Pithos GPU backend                                                                                                                   |

Without `d3d12-vision.txt` no vision backend is registered. The SM 5.1 GEMM
default is independent of that flag and applies to the GGML D3D12 text path;
the Pithos backend is unchanged.

## 3. Measured: SmolVLM-256M, 512x512, encoder and LLM on the GPU

Build `1.11.2.116`, head `3428429`, red-square image, prompt
"What color is the square? Answer with one word.":

```text
[xllama] d3d12: vision=1 f32x=1 ... flash_attn=1 fa_ready=1
[xllama] d3d12: kv_ops=1 kv_ready=1 copy3d=1 attn32=1 im2col=1
[xllama] vision: llm_gpu=1
[xllama] vision: encoder_gpu=1
[llama] reserve_compute_meta: graph splits = 1, nodes = 420
[llama] image slice encoded in 1271 ms
[llama] image decoded (batch 1/1) in 600 ms
[llama] image slice encoded in 15 ms
[llama] image decoded (batch 1/1) in 865 ms
[xllama] vision: prefill tokens=163 ms=3684 tok_s=44.24
[xllama] vision: ttft_ms=3687 first token=3950 logit=11.876
[xllama] vision: text=" Red square."
```

- Encoder: **1271 ms** for the first 512x512 slice; the second, identical slice
  is a 15 ms dedup hit (`patches/0008-mtmd-embed-dedup.patch`).
- LLM image prefill: **600 + 865 ms** for the two chunks.
- Total vision prefill: **3684 ms**; first token **3950** (" Red.").
- `graph splits = 1`, `attn32=1 im2col=1 copy3d=1`.

One S build `1.11.2.160` (2026-12-01, 64x64 red square, same prompt):
encoder **888 ms** cold / **18 ms** dedup, prefill 154 tokens in 1.441 s
(**106,8 tok/s**), decode **46 tok/s** (20 tokens), `graph splits = 1`, no
`attn_f32`/LayerNorm/`E_INVALIDARG` failures. The cold encoder is the
remaining fixed cost; the dedup hit is 18 ms.

The same request with the LLM on the CPU (`d3d12-vision-cpu.txt=1`) measured
~10.9-11.1 s of prefill. The difference is the CPU LLM prefill, not the encoder:
with `d3d12-sched-debug.txt=1` the same all-GPU run also measured ~11 s because
the per-node scheduler log is written for 420 nodes. Do not use `sched-debug`
for timing.

`max-ops` 1, 6 and 23 measured 11.143, 10.996 and 11.038 ms of prefill in the
debug build; the difference is in the noise. The encoder is kernel/memory
bound, not submission bound.

## 4. Measured: Pithos text (LFM2.5-1.2B)

The text path is already all-GPU through the Pithos backend. The reference
receipt:

```text
[xllama] pithos_backend=on
[xllama] pithos: first token=36309 argmax=36309 logit=23.998
text: "Hello! How can I assist you today?"
```

- short context: **44.8 tok/s**; long decode (1372 tokens): **40.5 tok/s**;
  prefill: **139 tok/s**.
- The greedy shortcut is bit-identical; the opt-out is
  `pithos-greedy-slow.txt`.

The vision LLM uses the GGML/D3D12 path, not Pithos; its decode measured
~10 tok/s in the same build. That is a decode-path difference, not a GPU/CPU
difference. The Pithos backend is the faster decode path for the text model.

## 5. What is still CPU (and why)

| Stage                         | Where | Why it stays there for now                        |
| ----------------------------- | ----- | ------------------------------------------------- |
| image decode/resize/normalize | CPU   | stb_image + mtmd preprocessing                    |
| tokenizer                     | CPU   | llama.cpp tokenizer                               |
| sampler + logits readback     | CPU   | `llama_sampler_sample` consumes the output logits |
| HTTP/API, session, admission  | CPU   | the LAN server and the one-resident-session model |

The model compute (encoder, attention, GEMMs, FFN, softmax, KV, FA, projector)
is on the GPU. The measured prefill costs are the encoder (1271 ms) and the LLM
prefill/decode.

## 6. Known limits

- Encoder 1271 ms: the Q8_0 GEMMs (`ncols=1024`), the F32 attention with the
  48 MiB `kq`, the 12288x1024 softmax and the CONT/IM2COL traffic dominate.
- LLM prefill 600 + 865 ms and decode ~10 tok/s on the GGML D3D12 path. The
  Pithos text path (40-45 tok/s decode) is the reference for what the LLM can
  do on this GPU.
- LFM2.5-VL-1.6B (1080p, 2311 tokens, `d_head=72`, UPSCALE/PAD/IM2COL shapes)
  is not covered by this result. The F32 attention gate requires
  `K % 32 == 0`; `d_head=72` does not satisfy it.
- The isolation knobs `d3d12-vision-norm-cpu.txt` and
  `d3d12-vision-attn-cpu.txt` exist for bring-up only; they are not part of the
  shipping path.

## 7. Validation

Console, with the vision knobs above and `d3d12-flash-attn.txt=1`:

```bash
source ~/.config/xllama/xbox-env
./scripts/deploy.sh start-app
./scripts/deploy.sh get-log | grep -E \
  'vision: (encoder_gpu|llm_gpu)|flash_attn=|graph splits = 1|image slice encoded|image decoded \(batch|vision: prefill|vision: text='
```

Acceptance: `encoder_gpu=1`, `llm_gpu=1`, `flash_attn=1`, `graph splits = 1`,
first `image slice encoded in` under 700 ms for the encoder goal, and the same
answer as the CPU encoder (" Red."). The text/Pithos receipt is
`first token=36309`/`logit=23.998` and ~44.8 tok/s in short context.

Rollback: write `d3d12-vision-encoder-cpu.txt=1` and/or
`d3d12-vision-cpu.txt=1`, or remove `d3d12-vision.txt` and restart. The
text/Pithos path does not depend on the vision knobs.

The LAN discovery reports this state: `GET /health` has `vision: true` when
mtmd is compiled and `images` is the separate diffusion capability; `/v1/models`
marks `smolvlm-256m` and `lfm25-vl-1.6b` with `capabilities.vision: true`
([api-endpoint.md](./api-endpoint.md)).
