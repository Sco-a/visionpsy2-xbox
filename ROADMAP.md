# VisionPsy2 on Xbox Roadmap

## Current product state

The current Developer Mode package is **1.12.1.x** (manifest version; release
notes for 1.12 are still pending). Its package uses the
`Pithos.Xbox` identity. It targets the Xbox One S; upstream Series S/X
results are historical context in the
[positioning guide](docs/positioning.md#historical-upstream-hardware).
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

1. **Performance toward the console targets.** Published benchmark rows live in
   [docs/benchmarks.md](docs/benchmarks.md) (empty until the product model has a
   selected console row) and the raw receipts in
   [`bench/results/`](bench/results/). The D3D12 kernels default to the
   validated row-major GEMM, aligned Q6_K repack, split GDN v4 and default-on
   vision fusions. Remaining levers are model-level (weight reduction,
   catalogue changes) and must clear the same gate: host smoke, console A/B
   with a median and byte-identical greedy output, archive with a receipt on
   failure.
2. **Release notes for 1.12.** The Developer Mode line is 1.12.1.x but has no
   curated release notes yet. Write them from the [changelog](CHANGELOG.md)
   before the next release; see
   [docs/install-release.md](docs/install-release.md).
3. **Catalogue hygiene.** Keep [`models.tsv`](models.tsv) in sync with
   `uwp/models/manifest.json` (`tools/gen-models-tsv.py`), every row pinned by
   SHA-256, and the [model matrix](docs/model-matrix.md) status current. Each
   candidate stays behind host smoke and console qualification.
4. **Release readiness.** Use the [release readiness plan](docs/release-readiness.md)
   for the Store SKU, licence review and App vs Game decision. Developer Mode
   is the supported installation path. See the [benchmark protocol](bench/README.md).

The upstream-numbered performance / GPU-acceleration / SSD-MoE programs from the
xllama line this fork descends from are historical research context; their issue
links live in the upstream tracker and their dated reports are preserved in git
history. They are not this repository's roadmap.

## Definition of done

Runtime changes require host tests, the relevant Windows CI builds, and
on-console validation for hardware-specific behavior. Store measured evidence
under `bench/results/` and update the owning document listed in the
[documentation index](docs/README.md). Merge through the
[main branch ruleset](docs/adr/0002-main-branch-governance.md).

The [historical roadmap](https://github.com/gianlucamazza/xllama/blob/0432640904fcace3d7649455f29dded87a814153/ROADMAP.md)
preserves earlier phase checklists and decisions.
