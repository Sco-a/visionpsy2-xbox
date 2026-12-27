# Model Selection Checklist

> **SSOT for the model catalogue and backend selection.** The catalogue data
> lives in [`models.tsv`](../models.tsv), the shipped catalogue;
> `uwp/models/manifest.json` is the bundled fallback the build deploys; this
> file is the narrative source of truth for limits, licensing, and "add your
> own model". Performance numbers live in [`benchmarks.md`](benchmarks.md).

This fork ships **llama.cpp only** (GGUF). The ONNX Runtime GenAI (CPU/DirectML)
lane, the diffusion lane, runtime LoRA and the training lane were removed; the
catalogue holds a single product model. Models are made by their authors and
used under their own licences; Pithos.Xbox does not sell models or apps. Design
limits for what the catalogue may contain are in
[CONTRIBUTING.md](../CONTRIBUTING.md#model-catalogue-design-limits).

Operational criteria for choosing or evaluating a model for the Pithos.Xbox UWP
build (Xbox One S Developer Mode).

## The product model

| Catalogue id      | Kind   | Size              | Role | Notes                                                                                                                                                                                                             |
| ----------------- | ------ | ----------------- | ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `visionpsy2-490m` | `gguf` | ~0.24 GB + mmproj | chat | VisionPsy2-490M Q4_K_M + Q8_0 vision projector, Apache-2.0 ([qvac/VisionPsy2-490M-GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF)). The first validated row of `models.tsv`, so the first-launch default. |

Status and history live in [model-matrix.md](./model-matrix.md).

## Hard limits (must pass)

The limits derive from the UWP sandbox on Xbox in Developer Mode. This document
records only observed behavior at the application boundary; see
`uwp-constraints.md` §7 (GPU pool) and §9 (disk budget) for the measurement rules. Do
not treat any claim about the internal Xbox OS partition layout as authoritative
unless backed by a Microsoft source.

| Constraint     | Limit                                                         | Source                  |
| -------------- | ------------------------------------------------------------- | ----------------------- |
| Format         | GGUF (llama.cpp)                                              | `architecture.md`       |
| On-disk size   | Fits the shared 30 GiB `LocalState` volume; free space varies | `uwp-constraints.md §9` |
| Resident model | One session fits the console budget; two models do not        | `architecture.md`       |

## Selection sequence

1. Identify a candidate GGUF (Hugging Face, a community quantizer). Confirm it
   is a `.gguf` file whose architecture is on the vendored `llama.cpp` pin.

2. Check the on-disk size against the free space in the shared 30 GiB
   `LocalState` volume (`uwp-constraints.md §9`).

3. Provision it on the console — either add a catalogue entry (see "Add your own
   model" below) and let the app download it, or upload directly:

   ```bash
   source ~/.config/xllama/xbox-env
   PFN=$(./scripts/deploy.sh pfn)
   ./scripts/deploy.sh upload-dir models/<name>/ "$PFN" "models\\<name>"
   ```

   If the upload fails for space (`0x80070070` ERROR_DISK_FULL), the model
   exceeds the available Developer Mode partition space.

4. Launch and check the log:

   ```bash
   ./scripts/deploy.sh get-log
   ```

   If model creation fails, use `deploy.sh diagnose-startup` and the current
   troubleshooting guidance in [device-portal.md](./device-portal.md).

## Add your own model (manifest override, no reinstall)

Downloaded catalogue files may declare a lowercase `sha256` value alongside
`filename`, `remote`, and `approx_bytes`. The app verifies that digest against
the staged file before replacing an existing model and before writing the
`.complete` marker. Missing hashes remain supported only for legacy/custom
Developer Mode provisioning. The signed-catalogue build (`XLLAMA_STORE_SKU`)
rejects a catalogue without a valid signature envelope and any download entry
without a SHA-256 pin; the Developer Mode release build accepts an unsigned
catalogue (a signature, if present, is still verified).

The Settings ComboBox is populated from the model catalogue. A
`LocalState\manifest.json` uploaded via Device Portal is **merged per entry**
into the bundled catalogue (`uwp/model-downloader.cpp`, `LoadModelManifest`): a
same-name entry replaces the bundled one, new names are appended, and bundled
entries you don't mention stay available — so a minimal override file with just
your model is enough, and it keeps working when the bundled catalogue grows:

1. Write a manifest with just your entry (or copy `uwp/models/manifest.json`):

   ```json
   {
     "models": [
       {
         "name": "my-model-dir",
         "display": "My Model (GGUF)",
         "kind": "gguf",
         "n_ctx": 2048,
         "hf_base_url": "https://huggingface.co/<repo>/resolve/main",
         "files": [{ "filename": "model.gguf", "approx_bytes": 123456789 }]
       }
     ]
   }
   ```

   With `hf_base_url` set, the app downloads `<hf_base_url>/<remote or filename>`
   for each file on selection. Without it, the entry expects the directory at
   `LocalState\models\<name>` (Device Portal upload) or USB
   `E:\xllama\models\<name>`. Optional fields: `n_ctx` (session context size,
   `0`/omit = shipping default 2048); `role` (`""` or `"coding"`/`"embedding"`;
   `"coding"` selects a denser prompt-token estimate; no system prompt is
   injected); per-file
   `remote` (the flat asset name in the release when `filename` carries a
   subpath). Per-file `role` marks a pin as `weight` / `data` (counts for
   installed-model verification) or `licence` / `notice` / `sidecar` (fetched on
   their own). When `role` is omitted, the documented filename default in
   `model_file_plan.h` applies: a basename stem of license / licence / notice /
   readme / copying / authors / copyright is a sidecar; everything else is a
   weight. Adding or changing a licence or notice row must not invalidate
   already-verified weights.

2. Upload the override and (if needed) the model files:

   ```bash
   source ~/.config/xllama/xbox-env
   PFN=$(./scripts/deploy.sh pfn)
   ./scripts/deploy.sh upload-file my-manifest.json "$PFN" ""   # rename to manifest.json first
   ./scripts/deploy.sh upload-dir ./my-model-dir/ "$PFN" "models\\my-model-dir"
   ```

3. Restart the app: the ComboBox now shows the new entry.

Constraints: the GGUF must load on the vendored `llama.cpp` pin and fit the
Developer Mode disk budget. The product budget holds one resident model, so a
second catalogue entry is a product decision, not just a measurement.

### Best practices before shipping a new GGUF

1. Host **Release** smoke (`xllama-cli --chat --greedy`) — coherent output, peak RSS.
2. Console headless bench (`scripts/bench-xbox-gguf.sh --hardware xbox-one-s`,
   set `--ctx` if non-default) → `bench/results/`.
3. Only then: an entry in `uwp/models/manifest.json` and an inventory line in
   [model-matrix.md](./model-matrix.md); regenerate `models.tsv` with
   `tools/gen-models-tsv.py` after editing the manifest.
4. Numbers go only through `bench/benchmark-summary.json` →
   `scripts/generate-benchmark-summary.py` (**measured is not shipped**).
5. Prefer small Q3/Q4 GGUFs on the console; reject 7B+ interactive for bandwidth
   reasons.

## Licensing

The product model is Apache-2.0. Verify the upstream licence permits
redistribution before mirroring any weight onto a release; when it does not, the
catalogue entry downloads straight from the original Hugging Face repo
(`hf_base_url`) rather than re-hosting the weights. A redistributed GGUF must
carry its licence text next to the model on-device (a `licence`-role file pin),
and any notice the upstream licence requires.
