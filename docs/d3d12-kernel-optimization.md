# D3D12 kernel optimization (VisionPsy2-490M on Xbox One S)

This page records the kernel-only optimization campaign for the shipping
VisionPsy2-490M image path at 512x512 on Xbox One S (Shader Model 5.1, 12 GCN
CUs at 914 MHz, 1.404 TFLOPS FP32 peak). It is the home for the campaign
methodology, the measured kernel and end-to-end results, and the rejected
variants. The product model's general benchmark numbers stay in
[benchmarks.md](./benchmarks.md); the vision pipeline split is in
[all-gpu-inference.md](./all-gpu-inference.md).

## 1. Rules of the campaign

The goal is lower TTFT without changing what the model computes or how much of
the image it sees.

- **Kernel work only.** Keep 512x512 input, the full token grid, the model
  weights and the quantization. Do not reduce resolution, merge 4x4 patches,
  prune, add early exit, or move work back to the CPU. Structural changes are
  owner decisions, not optimization results.
- **Rewrite the kernel, not the knob.** A useful change is real HLSL work:
  LDS layout, vectorized loads, thread ownership, coalesced global access,
  tile geometry, or a new attention schedule. Knob-only tuning is not a kernel
  result.
- **Opt-in until console-proven.** Every new kernel ships behind a knob
  (`d3d12-gemm-vec.txt`, `d3d12-fa-tower-v2.txt`) and falls back to the
  shipping PSO when its blob is missing or fails to compile. Promotion to
  default-on requires the selftest and the console A/B below.
- **Measure the current build first.** Use `d3d12-dispatch-timing.txt=1` on the
  console and read the per-op `d3d12-dispatch` buckets. Do not plan from a
  stale profile: the epilogue and LayerNorm fusions moved work between buckets.
- **Parity gate before speed.** Run the filtered D3D12 selftest on the exact
  production shapes (`type:n:k:ncols` tokens), require `ok=1` and a relative
  error within the kernel's tolerance, then compare the image benchmark's
  first token and logit anchor. A faster kernel that changes the token is not
  a result.
- **Console A/B protocol.** Xbox One S, warmup request discarded, at least 5
  timed requests, median of client `first_content_ms` and server `ttft_ms`,
  same image and prompt. Report both the client median and the server
  `vision: ttft_ms`; they differ by HTTP/session overhead.
- **Report the physical floor.** Count the FLOPs and compare with the console's
  FP32 peak. At 512x512 the measured workload is about 383 GFLOP; at 1.404
  TFLOPS the absolute 100% MFU floor is about 273 ms, before dequantization,
  softmax, GDN barriers and memory traffic. A 300 ms TTFT is not reachable by
  kernel-only work on this GPU; report the measured floor honestly instead of
  claiming the target.

## 2. Measured results (artifact 1.12.1.198)

Baseline is the same build with both new knobs absent (the shipping
`gemm_q8_0_fast` / H78 pipe / tower48 kernels). The A/B was run back-to-back on
the same console session with `d3d12-gemm-vec.txt=2` and
`d3d12-fa-tower-v2.txt=1`.

| Metric                             |      Baseline |  vec2 + FA v2 |             Delta |
| ---------------------------------- | ------------: | ------------: | ----------------: |
| Client TTFT median (5 reps)        |      941.7 ms |      788.1 ms | -153.6 ms (1.19x) |
| Server `vision: ttft_ms`           |    906-907 ms |    756-759 ms |           -150 ms |
| GPU prefill sum (`d3d12-dispatch`) |      852.4 ms |      698.2 ms |         -154.2 ms |
| First token / logit                | 5823 / 15.241 | 5823 / 15.240 |        same token |

GPU bucket breakdown (one timed request, `d3d12-dispatch-timing.txt=1`):

| Bucket                                          |   Before |    After |     Delta |
| ----------------------------------------------- | -------: | -------: | --------: |
| Q8_0 GEMM (48 tower + 2 merger, epilogue fused) | 339.3 ms | 225.6 ms | -113.7 ms |
| Q4_K GEMM (106 LM ops)                          | 170.3 ms | 156.0 ms |  -14.3 ms |
| Q6_K GEMM (16 LM ops)                           |  57.0 ms |  56.6 ms |   -0.4 ms |
| Flash attention (12 tower + 6 LM ops)           | 128.1 ms |  99.6 ms |  -28.5 ms |
| GDN prefill (10 ops)                            |  56.7 ms |  56.6 ms |   -0.1 ms |
| Elementwise + casts + RoPE + norms              |  ~100 ms |   ~95 ms |     -5 ms |

Kernel selftest on the production shapes (median GPU ms, `ok=1`, `rel_err=0`
for the GEMMs):

| Shape               | Baseline |  vec2 | Speedup |
| ------------------- | -------: | ----: | ------: |
| Q8_0 768x768 @1024  |    2.085 | 1.537 |   1.36x |
| Q8_0 2304x768 @1024 |    6.040 | 4.501 |   1.34x |
| Q8_0 768x3072 @1024 |    7.354 | 5.789 |   1.27x |
| Q8_0 3072x768 @1024 |    8.101 | 5.968 |   1.36x |
| Q4_K 6144x1024 @304 |    5.168 | 4.648 |   1.11x |
| Q4_K 4096x1024 @304 |    3.535 | 3.159 |   1.12x |
| Q6_K 6144x1024 @304 |    6.022 | 6.254 |   0.96x |
| Tower FA 64x12x1024 |   10.125 | 7.776 |   1.30x |

The Q8_0 GEMM reaches about 0.81 TFLOPS in the selftest (58% of the 1.404
TFLOPS peak); its vec2 inner loop has an 80% issue ceiling (20 instructions
per k for 16 FMA), so the remaining gap is fill, barriers and the fused
epilogue. The Q6_K vec2 kernel is at parity with the pipe kernel in production
and slightly slower in the isolated selftest; it is kept behind the same knob
for now and is a target for the next rewrite.

## 3. What changed in the kernels

### 3.1 Row-major vectorized LDS GEMM (`ggml_d3d12_gemm_*_vec.hlsl`)

The shipping 64x64 GEMMs store the two 64x32 LDS tiles as scalar floats with
stride 33. The inner loop reads 4 W + 4 X scalars per k for 16 FMA, so 8 of 24
instructions are LDS and the issue ceiling is 16/24 = 67%.

The vec kernel keeps the same tile, fill, software pipeline and K summation
order, and changes two things:

1. **Vector loads along k.** The LDS tiles are stored row-major as `float2`
   with stride 34 (`float4` with stride 36 is the `=4` variant). The inner
   loop reads 4 W + 4 X `float2` per 2 k for 32 FMA: 20 instructions per k
   instead of 24, an 80% issue ceiling. LDS is 17,408 B per workgroup, so 3
   workgroups still fit in the 64 KiB CU LDS. The `float2` bank map is
   conflict-free: W rows `tx + 16*ar` hit 16 distinct bank pairs and X rows
   `ty + 16*ac` broadcast four distinct addresses per wavefront.
2. **Swapped thread ownership for coalesced global access.** Rows are
   `tx + 16*sr` and columns are `ty + 16*sc` (was rows `ty*4 + sr`, columns
   `tx + 16*sc`). Lanes 0..15 of a wavefront now share one column and write 16
   consecutive rows, so the Y store, residual load and bias load are 64-byte
   coalesced segments instead of 16 scattered cache lines. The old mapping
   made the fused epilogue and every GEMM output store memory-inefficient.

The dequant/store helpers use explicit `float2`/`float4` constructors and the
inner loop uses named vector variables instead of local arrays. The first
vec2 build used `float2 xc[4]` and `float f[8]`; fxc kept an indexable temp
and the Q6_K variant was 25% slower than the pipe kernel. Removing the local
arrays and swapping the ownership map took Q8_0 from 1.23x to 1.36x and Q4_K
from 1.04x to 1.11x.

### 3.2 Tower flash-attention v2 (`ggml_d3d12_flash_attn_f16_tower_v2.hlsl`)

Same contract, root constants, dispatch `(ceil(N/48), n_head, 1)`, 256
threads, QT=48, KVSTEP=32 and six barriers per KV step as tower48. The LDS
tiles are stored row-major along the head dimension as `float4` with a
68-float stride:

- QK keeps the 3x2 register tile (rows `3*rp+j`, slots `{sp, sp+16}`) and
  sweeps d in 16 `float4` steps: 3 Q + 2 K vector loads feed 24 FMA (29
  instructions per 4 d instead of 22 scalar loads for 24 FMA). The
  `{sp, sp+16}` slot map keeps the 16 lane addresses on distinct bank quads
  under the 17-`float4` stride.
- K/V fill stores one `float4` per 4 dims (same global `Load2` pattern, no
  transpose into `[d][kv]`).
- PV owns 3 rows x 4 contiguous dims (`4*dg + 0..3`) and reads one V `float4`
  plus three p scalars per KV slot: 4 loads for 12 FMA instead of 7 loads for
  12 FMA. Output stores are `float4`.
- LDS budget is 30,208 B (< 32 KiB), same as tower48. Selftest relative error
  is 1.49e-6, identical to tower48.

### 3.3 Knobs

| Knob                      | Meaning                                                                 |
| ------------------------- | ----------------------------------------------------------------------- |
| `d3d12-gemm-vec.txt=2`    | opt-in row-major `float2` LDS GEMMs for Q8_0/Q4_K/Q6_K 64-column tiles  |
| `d3d12-gemm-vec.txt=4`    | opt-in `float4` LDS variant (slower than `=2` on console; kept for A/B) |
| `d3d12-fa-tower-v2.txt=1` | opt-in tower flash-attention v2 (QT=48, `float4` LDS rows)              |

Absent or `0` keeps the shipping kernels. A missing DXIL header leaves the
corresponding ready flag false and the dispatch falls back to the shipping
PSO.

## 4. Rejected or left opt-in

- **`d3d12-gemm-vec.txt=4`**: slower than `=2` on every shape (Q8_0 768x768
  @1024 1.820 vs 1.537 ms; Q4_K 6144x1024 @304 5.786 vs 4.648 ms; Q6_K
  6.854 vs 6.254 ms). The `float4` inner loop has fewer instructions but fxc's
  register schedule and the 36-float stride do not pay off on this GPU.
- **`d3d12-repack-q6k.txt=1`**: no TTFT change with vec2 (787.9 vs 788.1 ms
  median); the Q6_K fill funnels are not the dominant cost in production.
- **`d3d12-gemm-f32x-v2.txt=1`**: transposed `float4` LDS with a heavier fill;
  console A/B rejected (+104 ms TTFT).
- **`d3d12-fa-tower64.txt=1`**: QT=32 x KVSTEP=64 packed F16 LDS; rejected
  (+5 ms TTFT).
- **`d3d12-gdn-split.txt=1`**: GDN v3 split columns; rejected (+2 ms TTFT).
- **`d3d12-elem-vec4.txt=1`**: vec4 elementwise kernels; rejected (+4 ms TTFT).

## 5. Next kernel targets

- **Q4_K/Q6_K epilogue fusion.** Extend the Q8_0 bias/residual epilogue to the
  LM GEMMs (the `add` bucket is still ~9 ms) and keep the coalesced output
  path.
- **Elementwise and cast kernels.** Vectorize the F32->F16 K/V cast (`cpy`
  bucket ~11 ms), fuse SCALE into RMSNorm (~5 ms), and precompute the vision
  RoPE cos/sin table (~8 ms).
- **GDN prefill.** The 10-op bucket is ~57 ms; attack the solve barriers,
  double-buffering and gate fusions.
- **Tower FA.** Occupancy is 2 workgroups/CU at 30 KiB LDS; reducing LDS or
  removing the F32->F16 cast (24 `cpy` ops) are the next levers.
- **Q8_0 GEMM.** The vec2 inner loop is near its issue ceiling; a working
  `float4` schedule or a lower-fill variant is needed to go past ~0.81 TFLOPS.

## 6. Reproduce

```bash
# filtered selftest on the production shapes (artifact 1.12.1.198)
.handoff/xbox-knob.sh d3d12-gemm-vec.txt 2
.handoff/xbox-knob.sh d3d12-fa-tower-v2.txt 1
.handoff/xbox-knob.sh d3d12-selftest-cases.txt \
  'q8_0:768:768:1024 q8_0:2304:768:1024 q8_0:768:3072:1024 q8_0:3072:768:1024 \
   q4_k:6144:1024:304 q4_k:2048:1024:304 q4_k:1024:2048:304 q4_k:4096:1024:304 q4_k:512:1024:304 \
   q6_k:6144:1024:304 q6_k:2048:1024:304 q6_k:1024:2048:304 q6_k:4096:1024:304 q6_k:512:1024:304 \
   flash_attn_tower gemm_epilogue'
.handoff/xbox-knob.sh d3d12be.flag 1
./scripts/deploy.sh stop-app && ./scripts/deploy.sh start-app

# image A/B (warmup discarded, 5 reps, median)
python3 .handoff/xbox_image_bench.py --host "$XBOX_IP" --port 11434 \
  --payload .handoff/xbox-red-background-en.json --warmup 1 --repeats 5 \
  --out /tmp/xbox-result.json
```
