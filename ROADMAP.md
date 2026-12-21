# VisionPsy2 on Xbox Roadmap

## Current product state

The current Developer Mode package is **1.12.1.x** (manifest version; release
notes for 1.12 are still pending). Its package uses the
`Pithos.Xbox` identity. It targets the Xbox One S; upstream Series S/X
results are historical context in the
[positioning guide](docs/positioning.md#series-x).
See the [last release notes](docs/releases/v1.11.0.md) (1.12 notes pending),
[installation guide](docs/install-release.md), and [changelog](CHANGELOG.md)
for released and unreleased changes.

This project targets local inference for games and AI assistants. The app provides
a gamepad UI and an opt-in LAN integration surface. The
[model matrix](docs/model-matrix.md) tracks catalogue status, and the
[benchmark summary](docs/benchmarks.md) holds measured performance.

## Current follow-up priorities

This fork ships one product: VisionPsy2-490M in the `Pithos.Xbox` package on
Xbox One S, llama.cpp on D3D12 only. The ONNX Runtime/DirectML lane, the
training pillar and the image/diffusion surface are gone; the priorities below
are this repository's, not the upstream project's.

1. **Performance toward the console targets.** The measured One S state is in
   [docs/benchmarks.md](docs/benchmarks.md) and the raw receipts in
   [`bench/results/`](bench/results/). The incremental D3D12 kernel arms are
   measured out (nine arms archived with receipts; only the F32X default-on
   fix and GPU KV ops gained). Remaining levers are model-level (weight
   reduction, catalogue changes) and must clear the same gate: host smoke,
   console A/B with a median and byte-identical greedy output, archive with a
   receipt on failure.
2. **Release notes for 1.12.** The Developer Mode line is 1.12.1.x but has no
   curated release notes yet. Write them from the [changelog](CHANGELOG.md)
   before the next sideload wave; see
   [docs/install-release.md](docs/install-release.md).
3. **Catalogue hygiene.** Keep [`models.tsv`](models.tsv) in sync with
   `uwp/models/manifest.json` (`tools/gen-models-tsv.py`), every row pinned by
   SHA-256, and the [model matrix](docs/model-matrix.md) status current. Each
   candidate stays behind host smoke and console qualification.
4. **Release readiness.** Use the [release readiness plan](docs/release-readiness.md)
   for the Store SKU, licence review and App vs Game decision. Developer Mode
   is the supported installation path. See the [research package](paper/README.md)
   and [benchmark protocol](bench/README.md).

The upstream-numbered programs below (performance phases, GPU acceleration,
SSD MoE) are historical research context from the xllama line this fork descends
from; their issue links live in the upstream tracker.

## Hardware-aware performance engineering

[Program #694](https://github.com/gianlucamazza/xllama/issues/694) coordinates the [performance report and host measurements](docs/research/gpu-acceleration-report.md), [hardware matrix](docs/research/gpu-acceleration-baseline.md), [technology decisions](docs/phase15-re-opt.md), and [benchmark methodology](bench/README.md). The numbered phases below organize evidence; each owner retains its approval and numerical gates. The report holds the program's [benchmark coverage](docs/research/gpu-acceleration-report.md#benchmark-coverage).

| Phase                     | Prerequisite / owner                                                                                                                                 | Deliverable and acceptance                                                                                                                                                                                                                                                                                 |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0. Discovery and baseline | Fixed source, model, package, OS, designation and device receipt. #395, #421, #422, #686.                                                            | Trace the timed intervals end to end. Reproduce archived baselines and classify evidence by host, operator/device, replay and hypothesis. Preserve null, refused and failed runs.                                                                                                                          |
| 1. Runtime efficiency     | Attributable phase trace, CPU reference and fail-closed measurements. #421, #703, #714.                                                              | Separate model open and prefill. Account for timed and untimed GPU work. Evaluate one dispatch/barrier/residency change per paired campaign with numerical, cleanup and reset checks.                                                                                                                      |
| 2. Memory and storage     | Session admission and current per-process budgets. #479 → #480 → #481; proposed research #536.                                                       | Test simultaneous requests, model swap, context growth, cancellation, allocation refusal and a subsequent successful session. Keep Reader/cache bounded; require native resident/streamed logits before target-device acceptance. Use A2/B512 fixed-trace controls, then separate CPU and GPU device runs. |
| 3. Modern inference       | Exact pin/patch review, tokenizer and architecture support, sufficient admitted memory. #522–#526, #589, #590.                                       | Rank changes per workload. Compare source/reference logits, generation, draft acceptance, quality and resource cost. Include open chat and repetitive code in decoding decisions. Reject an optimization on a failed declared cell.                                                                        |
| 4. Adaptive execution     | Measured profiles, deterministic defaults, manual precedence and a bounded search. [#704](https://github.com/gianlucamazza/xllama/issues/704), #422. | Compare threads, ubatch, layers and supported KV types on representative and hold-out prompts. Version results by device/driver/designation, package, model and budget. Exercise expired/unsupported profile and memory-pressure fallback.                                                                 |
| 5. Distributed research   | [#687](https://github.com/gianlucamazza/xllama/issues/687) and #688–#691.                                                                            | Compare independent replicas first. Then assess link costs, partition capacity, numerical equivalence and node loss on an opt-in testbed. Report single-request latency, throughput at concurrency and largest admitted model separately.                                                                  |
| 6. Consolidation          | Candidate tests, exact Linux/Windows build status, independent review and target-device receipts. #395, #421, #422.                                  | Archive matched A/A noise and A/B effect, publish missing counters, restore defaults, and qualify each SKU. Keep fork credit and local patch exit conditions. Maintainer review governs any merge, release or promotion.                                                                                   |

## Xbox GPU acceleration program

Complete attributable profiling in
[#421](https://github.com/gianlucamazza/xllama/issues/421) and the matched
device matrix in [#422](https://github.com/gianlucamazza/xllama/issues/422).
Both still have Series X evidence gates. Review upstream or fork candidates
under [#589](https://github.com/gianlucamazza/xllama/issues/589) and
[#590](https://github.com/gianlucamazza/xllama/issues/590) against the
[GPU baseline](docs/research/gpu-acceleration-baseline.md) and
[GGUF GPU decode gates](docs/gguf-gpu-decode.md) before proposing promotion.

## Optional SSD MoE contribution

The [MoE engineering program](docs/superpowers/plans/2026-11-24-moe-engineering-program.md)
owns sequence and gates. M0 is the approved execution slice. M2 remains the
contributor-led track in [#479](https://github.com/gianlucamazza/xllama/issues/479)
through [#481](https://github.com/gianlucamazza/xllama/issues/481). The
[readiness report](docs/research/moe-upstream-readiness.md) holds the
revision-specific evidence and prerequisites. The portable Reader, cache and lease
candidate for #479 merged in
[#668](https://github.com/gianlucamazza/xllama/pull/668). The next
contribution gate is native CPU integration and numerical parity in
[#480](https://github.com/gianlucamazza/xllama/issues/480). Upstream Xbox CPU
and GPU acceptance remain separate stages in #481. Catalogue admission keeps
its own gate in [#273](https://github.com/gianlucamazza/xllama/issues/273).
The out-of-core plan in [#536](https://github.com/gianlucamazza/xllama/issues/536)
is proposed research.

## Definition of done

Runtime changes require host tests, the relevant Windows CI builds, and
on-console validation for hardware-specific behavior. Store measured evidence
under `bench/results/` and update the owning document listed in the
[documentation index](docs/README.md). Merge through the
[main branch ruleset](docs/adr/0002-main-branch-governance.md).

The [historical roadmap](https://github.com/gianlucamazza/xllama/blob/0432640904fcace3d7649455f29dded87a814153/ROADMAP.md)
preserves earlier phase checklists and decisions.
