# bench/

Benchmark suite for this repository. Results are stored as CSV files in
`results/`. The product is measured on Xbox One S Developer Mode; the harnesses
also run on other declared Xbox hardware and on the Linux host.

This fork ships llama.cpp only (GGUF), so the `backend` column is `cpu` or
`d3d12`; the ONNX Runtime / DirectML backend was removed with its lane.

## Probe list

Headless tok/s is the model bench (`bench.flag` / `xllama-cli`). The platform
probes are:

| Probe                  | Flag / CLI                   | What it measures                                                        |
| ---------------------- | ---------------------------- | ----------------------------------------------------------------------- |
| tok/s                  | `bench.flag`                 | Model prefill and decode throughput                                     |
| membw                  | `membw.flag` / `--membw`     | CPU STREAM DRAM ceiling                                                 |
| diskbw                 | `diskbw.flag` / `--diskbw`   | NVMe sequential and random read                                         |
| ramceil                | `ramceil.flag` / `--ramceil` | Heap commit ceiling                                                     |
| gpubw                  | `gpubw.flag` / `--gpubw`     | D3D12 STREAM over VRAM                                                  |
| gpugemv                | `gpugemv.flag` / `--gpugemv` | Q4_K GEMV density                                                       |
| gpustep                | `gpustep.flag` / `--gpustep` | GGUF GPU decode step probe                                              |
| d3d12 backend selftest | `d3d12be.flag`               | D3D12 kernels (matmul, norm, GDN, vision, attention) vs the CPU backend |

Headers, kill gates and schemas: [architecture.md § Probe suite](../docs/architecture.md#probe-suite-bandwidth-heap-disk-gpu).

## Single source of truth

- `results/*.csv` and `results/*.jsonl` are the immutable measured evidence.
  A selector `source` may be a top-level file or a dated subdirectory.
- `benchmark-summary.json` declares which atomic run represents each comparison
  row; it contains metadata and selectors, never copied metric values. Its
  `rows`, `quality`, `standard` and `kv_reuse_sources` sections are empty until
  the product model earns the matching runs (**measured is not shipped**).
- `docs/benchmarks.md` and `docs/benchmarks-charts.html` contain generated
  blocks. Refresh them with `python3 scripts/generate-benchmark-summary.py`.
- CI runs the same command with `--check`; a result or selection-policy change
  cannot merge while either published surface is stale.

Never combine the best prefill, decode, or RAM values from different CSV rows.
Add a row to `benchmark-summary.json` when a newly measured configuration should
appear in the consolidated comparison.

When a PR changes the decode loop, prefill or a sampler chain
(`src/bridge/decode_loop*.h`, `src/bridge/inference.cpp`,
`src/bridge/session.cpp`, `src/bridge/sampler_chain.h`), re-measure the
headline model on the release package before that release ships, and record the
run under `bench/results/`. A host run or an earlier package's numbers do not
cover the change.

The CSV validator (`scripts/validate-benchmark.py`) rejects duplicate headers,
short or long rows, non-finite metrics (including NaN and infinity), negative
metrics, and invalid integer settings. Historical schemas, single-field comment
lines and empty optional cells remain supported. Passing this structural check
does not verify provenance or reproduce a measurement.

## Methodology

- **Prompts**: fixed prompts in `bench/prompts/` (same across all runs for
  comparability).
- **Runs**: warmup run 1 (cold start) is discarded; runs 2..N are each recorded
  **individually** with a `run_index` column, not pre-averaged in the driver.
  `bench-xbox-gguf.sh --runs` defaults to 4 → 3 recorded measurement runs.
  `scripts/generate-benchmark-summary.py` derives the median and the decode
  min–max spread from the recorded runs. A selector that resolves to only one
  row is reported as-is and marked _single run_ in the generated table.
- **Metrics**:
  - `prompt_tok_s`: tokens/second during prompt processing
  - `decode_tok_s`: tokens/second during generation (excluding prompt)
  - `peak_ws_mb`: peak working set / RSS in MiB
  - `load_ms`: elapsed model-open call in milliseconds
  - `gpu_mem_mb` / `gpu_budget_mb`: per-process GPU memory CurrentUsage/Budget
    after model load (`QueryVideoMemoryInfo`, LOCAL segment); 0 on CPU-only runs
    and Linux builds
  - `n_prompt_tok`: prefill token count actually measured. Without it a row
    cannot be compared with one taken at another prompt length.
  - `n_gen_tok`: tokens actually generated. **Not** the requested `n_predict`:
    generation is capped by the context window (`prompt + new <= n_ctx`) and can
    stop early on EOG.
  - `run_index`: which recorded repetition of a configuration this row is.
    `0` = a single-run measurement; a non-zero value marks one of several
    repeats the summary aggregates into a median + spread.
- **CSV schema**: `model,quant,backend,n_ctx,n_threads,prompt_tok_s,decode_tok_s,peak_ws_mb,load_ms,gpu_mem_mb,gpu_budget_mb,n_prompt_tok,n_gen_tok,max_length,host,date,run_index,prefill_ms,ttft_ms`

  `backend` is `cpu` or `d3d12` (`d3d12` = GGUF layers on the d3d12 backend,
  host tag `-gN`). `-noeog` in `host` means the run decoded exactly `n_predict`
  tokens (`--ignore-eog`). `-fa0` / `-fa1` mean flash attention was forced off
  or on (`--flash-attn`). A row without either tag ran llama.cpp's auto.

  `prefill_ms` is prompt-processing duration. `ttft_ms` is measured from prefill
  start until the first generated token is ready; zero means that no token was
  produced. The fields are appended after `run_index` to preserve positional
  compatibility with older bench scripts.

  `max_length` is `min(n_ctx, n_prompt_tok + n_predict)`, the value actually
  requested of the engine. A row without it cannot be interpreted, and `n_ctx`
  does not substitute for it.

  A hung or timed-out run is recorded explicitly. `bench-xbox-gguf.sh` does not
  skip a timeout and exit 0 with fewer rows than requested: the harness writes a
  row whose `host` carries `-timeout`, `-stall`, or `-hung`, then exits
  non-zero. `scripts/generate-benchmark-summary.py` ignores those hosts so a
  hang cannot enter a median. The in-app watchdog (default 180 s of no prefill
  or decode progress; 0 disables) logs the phase and position and writes
  `inference-stall.txt`. Cadence and timeout are portable: CLI flags, env vars
  (`XLLAMA_DECODE_PROGRESS_EVERY`, `XLLAMA_DECODE_PROGRESS_MS`,
  `XLLAMA_INFER_STALL_TIMEOUT_S`, `XLLAMA_BENCH_TIMEOUT_S`), and optional
  `bench_stall_timeout.txt` / `bench_decode_progress_every.txt` /
  `bench_decode_progress_ms.txt`. See `include/xllama/inference_progress.h`.

  A headline throughput claim also requires the exact model file size and
  quantization, fixed context/prompt/sampling settings, one discarded warm-up,
  and at least three recorded runs after a stable thermal state. Report the
  median and min–max spread, never the best row. Generate and validate the
  sidecar with `scripts/write-benchmark-sidecar.py`; validate raw CSVs with
  `scripts/validate-benchmark.py`.

## App settings (console validation)

Xbox settings are managed in-app (Settings dialog); see [`docs/recommended-config.md`](../docs/recommended-config.md).

## Running benchmarks

### Xbox AI Benchmark (XAB)

Use the XAB wrapper to run the Developer Mode profile across one or more
provisioned models. It composes the existing console harness and keeps one raw
CSV per model; it does not publish a headline without a valid sidecar. The
default profile is `one-s-devmode` (`xbox-one-s`); `series-s-devmode` and
`series-x-devmode` are also accepted.

```bash
source ~/.config/xllama/xbox-env
./scripts/run-xab.sh --models visionpsy2-490m --include text --out bench/results/<date>
```

Use `--dry-run` to inspect the exact commands without contacting the console.
The output manifest records the profile, prompt and requested repetitions.

### Hardware identity for new text benchmarks

The text harness requires `--hardware xbox-one-s`, `--hardware xbox-series-s`
or `--hardware xbox-series-x` (or `XLLAMA_BENCH_HARDWARE`). This is an explicit
operator declaration, not hardware detection. New text rows carry
`xbox-one-s-declared`, `xbox-series-s-declared` or `xbox-series-x-declared`,
followed by the existing configuration tags. The
package reads `bench_hardware.txt`; absent or invalid values produce
`xbox-unknown`. The harness rejects a missing/mismatched echo. It removes the
declaration on normal exit; after a killed harness, remove the knob before a
manual run. This knob is disposable invocation state. New labels alone do not
establish console validation or admit results as a device's evidence.

### Xbox (automated)

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-gguf.sh visionpsy2-490m --hardware xbox-one-s --runs 3 --out bench/results/<date>.csv
```

`--threads N` writes `bench_threads.txt` and tags the CSV row with `-tN`; `--ctx N`
and `--n-predict N` override the engine defaults (2048 / 512) via
`bench_ctx.txt` / `bench_npredict.txt`; 0 keeps the default. `--prompt FILE`
and `--out FILE` select the prompt and the results CSV. `--timeout S` (or
`XLLAMA_BENCH_TIMEOUT_S`, default 300) is the harness wait for
`bench-result.csv.done`. `--stall-timeout S`, `--decode-progress-every N`, and
`--decode-progress-ms MS` upload the in-app watchdog / progress knobs.

### Xbox — prompt-length sweep

`scripts/bench-prompt-sweep.sh` drives `bench-xbox-gguf.sh` across a set of
synthetic prompt lengths, one CSV row per point:

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-prompt-sweep.sh --tokens "150 300 550 800 1100 1600" --runs 4 \
  --out bench/results/<date>-sweep.csv
```

### Xbox — multi-turn TTFT (KV-cache reuse)

Measures the KV-reuse win: turn-2 prefill **with reuse** (append only the new
turn) vs the **cold** baseline (full re-prefill of the 2-turn context), on one
persistent session. `scripts/bench-xbox-kv.sh` drives this end-to-end (upload,
restart, poll, fetch):

```bash
source ~/.config/xllama/xbox-env
./scripts/bench-xbox-kv.sh visionpsy2-490m \
  --hardware xbox-one-s --prompt bench/prompts/standard-512.txt \
  --runs 2 --out bench/results/<date>-kv.csv
```

The driver requires `--hardware xbox-one-s|xbox-series-s|xbox-series-x` (or
`XLLAMA_BENCH_HARDWARE`). It uploads `bench_hardware.txt` and
`bench_gpu_layers.txt`; `--gpu-layers N` requests GGUF offload (default `0`,
CPU). Schema:
`model,prefill1_ms,n_p1,prefill2_reuse_ms,n_p2_reuse,prefill2_cold_ms,n_p2_cold,speedup,decode_tok_s,n_ctx,host,date`.
`speedup = prefill2_cold_ms / prefill2_reuse_ms` is the headline number.

Note `bench-xbox-gguf.sh` deletes `bench_turns.txt` before every run, so a stale
one cannot hijack a single-turn bench into multi-turn mode.

### Xbox — paired A/B benchmarks

For a change that one LocalState knob switches on or off,
`scripts/bench-paired-knob.sh` runs matched pairs of `bench-xbox-gguf.sh`
invocations: arm A without the knob, arm B with it, AB for odd pairs and BA for
even ones, one dropped warmup per arm. After each arm it checks the lines the
app log gained during that arm against `--expect-a/-b` and `--forbid-a/-b`
regexes, so an arm that ran the wrong code path stops the benchmark. Failed arms
go to `ledger.jsonl` and are never replaced.

```bash
./scripts/bench-paired-knob.sh --model visionpsy2-490m --prompt bench/prompts/long-1k.txt \
  --pairs 20 --knob <knob-file> --value <n> --out-dir bench/results/<run>/<cell> \
  --expect-a '...' --expect-b '...' \
  --hardware xbox-one-s --gpu-layers 99 --ignore-eog --n-predict 128
python3 scripts/paired-bench-summary.py bench/results/<run>/<cell> --gates prefill,decode,ttft,peak
```

The summary gives each gate's median paired ratio (or memory delta) with a
paired percentile bootstrap 95 % interval and the preregistered margins. A gate
whose interval crosses its margin is inconclusive. For a verdict, the ledger
must identify all complete pairs in alternating order, with the expected number
of measured CSV rows per arm, the paired-run model, hardware tag and fixed run
settings. An estimate with no preregistered margin uses
`paired-bench-summary.py --report <gates>`: the same medians and intervals,
without a verdict. Freeze the manifest before the first cell runs.

### Linux host — standard benchmarks (informational)

`scripts/eval-host-standard.py` scores a GGUF on HellaSwag, WinoGrande,
ARC-Challenge, ARC-Easy and MMLU with llama.cpp's `llama-perplexity`
(loglikelihood of each choice, no generation). It measures the weights and the
quant, so the same GGUF is comparable across runs; it says nothing about console
speed, and the LAN API cannot run it (`logprobs` is null).

```bash
./scripts/apply-llama-patches.sh   # configure refuses an unpatched pin
cmake --preset linux-release && cmake --build build/linux-release -j"$(nproc)"
./scripts/eval-host-standard.py --fetch          # into ~/.cache/xllama/eval-datasets
./scripts/eval-host-standard.py --model ~/models/<model>.gguf \
  --hardware <host-label> --out bench/results/<date>-std-host.jsonl
```

Datasets, revisions, SHA256 and licences are pinned in
`eval/standard-datasets.json`; a file that does not match is refused, and no
dataset is committed. `scripts/hellaswag_token_mean.py` applies the same
HellaSwag rule with transformers to the items of an lm-evaluation-harness
`--log_samples` run, or to a file in llama-perplexity's own layout (`--klosax`).

### Host and console — standard generative subsets (informational)

`scripts/eval-standard-generative.py` sends 100 IFEval prompts and 100 GSM8K
problems to any OpenAI-compatible `/v1/chat/completions` endpoint, either host
`llama-server` or the console LAN API. It runs at temperature 0 and seed 42, and
scores every reply in code. The subsets are frozen as key lists in
`eval/standard-generative.json`.

```bash
./scripts/eval-standard-generative.py --fetch
# host reference
llama-server -m <model>.gguf --port 8080 --jinja &
./scripts/eval-standard-generative.py --base-url http://127.0.0.1:8080 --model <id> \
  --hardware <host-label> --endpoint-label "llama-server <pin>" \
  --out bench/results/<date>-std-gen.jsonl
# console (LAN API on, console free)
source ~/.config/xllama/xbox-env
./scripts/eval-standard-generative.py --base-url "http://${XBOX_IP}:11434" --model visionpsy2-490m \
  --hardware xbox-one-s --endpoint-label "xllama <version>" \
  --out bench/results/<date>-std-gen.jsonl
```

For the same model and subset, host and console should agree within the stderr
(about 5 points at 100 items). A larger gap is a shipped-path finding: chat
template, stop sequences, `max_tokens` or thinking split. A run with `--limit`
writes summary rows marked `"partial": true`; it is a smoke test, not a result.

#### Publishing standard results

A benchmark directory under `results/` holds the JSONL files of both lanes.
`benchmark-summary.json` names them under `standard` (with each model's label,
GGUF filename and SHA256), and `generate-benchmark-summary.py` renders the
informational section of `docs/benchmarks.md` from them. The generator fails on
a missing or duplicate task, a GGUF hash that differs from the policy, and a
`--limit` (partial) or short generative run. The `standard` section is empty
until the product model has the runs.

### Xbox — deterministic capability suite

`scripts/eval-xbox-models.sh` sends the fixed tasks in `bench/eval/phase7-h9.json`
through the app's OpenAI-compatible LAN endpoint. It pins temperature 0 / seed 42
and records output, usage, latency and the machine-checkable verdict for every
task:

```bash
source ~/.config/xllama/xbox-env
./scripts/validate-api.sh chat    # the suite needs the LAN API; bench mode never binds it
./scripts/eval-xbox-models.sh --models visionpsy2-490m --out bench/results/<date>-capability.jsonl
```

The script truncates `--out` before writing, so always write a new dated file.
The suite covers Italian, arithmetic, JSON extraction, grounded QA, constrained
summarisation, translation, multi-turn memory and abstention. It is a compact
capability probe, not a general-purpose model benchmark; preserve the task
corpus unchanged when comparing new candidates. **Scoring is regex over the
response text**, so a semantically wrong answer that contains the required
tokens can pass — review replies, do not trust the score alone. No capability
results are committed for the product model yet; publish them by naming the file
in `benchmark-summary.json` `quality` once measured.

### Linux (manual)

```bash
cmake --preset linux-release
cmake --build build/linux-release -j

./build/linux-release/bin/xllama-cli \
    -m models/<model>.gguf \
    -p "$(cat bench/prompts/standard-512.txt)" \
    -n 128
```

Timing is printed by the bridge's `write_bench_csv()` in `src/bridge/bench.cpp`.

## Prompts

| File                       | Tokens (approx) | Purpose                                                       |
| -------------------------- | --------------- | ------------------------------------------------------------- |
| `prompts/standard-512.txt` | ~272            | General-purpose decode benchmark — the name is historical     |
| `prompts/short-32.txt`     | ~32             | Prompt-processing throughput                                  |
| `prompts/long-1k.txt`      | ~1000           | Long-prompt prefill; carries a literal ChatML wrapper (below) |

`standard-512.txt` measures **~272 tokens**, not 512 — the filename predates any
measurement of it. Confirmed by the `n_prompt_tok` column now written by
`write_bench_csv`.

`long-1k.txt` embeds `<|im_start|>`/`<|im_end|>` markup. The bench path re-applies
the model's chat template (`uwp/inference-bridge.cpp`), so feeding it verbatim
double-templates the prompt. `scripts/bench-prompt-sweep.sh` and
`scripts/validate-console.sh` both strip the wrapper and use only the prose.

## Results files

`results/` holds the immutable measured evidence. The rule for what lives here:
a row exists where the _provenance_ needs explaining (an A/B whose two halves
are only comparable under a stated condition, a measurement whose units are easy
to misread, a negative result). Everything else is reachable through
`benchmark-summary.json`, which declares which run backs which published row.
The legacy-model benchmark CSVs that used to fill this directory were purged with
their models; the product-model receipts (`vpsy2-*`) are the current evidence.
`vpsy2-selftest-s11.csv` is the D3D12 kernel selftest receipt; replay it with
`python3 scripts/verify-d3d12-selftest.py bench/results/vpsy2-selftest-s11.csv --device one-s --allow-rope`
(its `host` column keeps the older `xbox-series-s` label). Other
`vpsy2-selftest-*` files are dated intermediate runs and are not current
claims.
