# Model matrix — product inventory

**SSOT for what has been tested, shipped or rejected for this repository's
product model.** Performance _numbers_ for comparison rows remain generated in
[benchmarks.md](./benchmarks.md) from `bench/results/` +
`bench/benchmark-summary.json`. This page owns **status, roles, catalogue
ids, templates, and licenses** — not runtime contracts.

| Concern                                                        | Home                                                         |
| -------------------------------------------------------------- | ------------------------------------------------------------ |
| Structure (`n_ctx`, `role`, ChatFormat, out-of-scope surfaces) | [architecture.md](./architecture.md)                         |
| How to add / select models                                     | [model-selection.md](./model-selection.md)                   |
| Catalogue data                                                 | [`../uwp/models/manifest.json`](../uwp/models/manifest.json) |
| Tok/s tables                                                   | [benchmarks.md](./benchmarks.md) only                        |

Last updated: **2026-12-22**.

The legacy-model lanes this fork carried before the VisionPsy2 pivot — the
LFM2 / LFM2.5 family, Ministral, SmolLM2, Qwen2.5-Coder, Qwen3 / Qwen3.5,
Gemma, Llama, Phi, the SD-Turbo diffusion lane, the runtime-LoRA and training
lanes, and the embedding catalogue — were removed. The downloadable catalogue
is now the single product model below. The removal is recorded in
[CHANGELOG](../CHANGELOG.md); the historical measurements that used to live
here were purged with their models.

## Product model (this repository)

| Catalogue id      | Status     | n_ctx | Role | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ----------------- | ---------- | ----- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `visionpsy2-490m` | `shipping` | 4096  | chat | VisionPsy2-490M Q4_K_M + Q8_0 mmproj (Apache-2.0, [qvac/VisionPsy2-490M-GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF)). First validated row of `models.tsv`, so it is the first-launch default. Qwen3.5 hybrid chat template: reasoning off by default and recommended off (upstream marks reasoning untested and it can break the answer), per-request control via `reasoning_effort` / `enable_thinking` / `think`. Kernel selftest receipt: `bench/results/vpsy2-selftest-s11.csv` (replay with `--device one-s --allow-rope`; its host column keeps the older xbox-series-s label). |

`visionpsy2-490m` is a Qwen3.5-pruned vision-language model: the Q4_K_M main
model answers chat and the Q8_0 vision projector (`mmproj`) handles images. It
is the only product model in the catalogue (its projector is a second
`models.tsv` row), the default chat model, and the only model the console
provisions.

## How to read the columns

| Column              | Meaning                                                                        |
| ------------------- | ------------------------------------------------------------------------------ |
| **Catalogue**       | Id in `uwp/models/manifest.json` (`—` = not shipped)                           |
| **Status**          | `shipping` / `catalogue` / `host-smoke` / `rejected`                           |
| **Console metrics** | Xbox One S Developer Mode (this project); Series S/X rows are upstream history |
| **Template**        | `chat_format_for` selection                                                    |
| **Role**            | Catalogue `role` (`coding` → denser token estimate)                            |
| **n_ctx**           | Session context (0/omit → `kDefaultNCtx` 2048)                                 |

Host figures are **not comparable** to console tok/s (different CPU, build type,
and thermal). They only prove _load + generate + template_.

---

## Adding a model

A new catalogue row follows the ladder in
[architecture.md](./architecture.md): host smoke, then a console bench, then a
manifest entry (**measured is not shipped**). No catalogue id lands without a
console PASS on the target console against the shipping peer. The product
budget holds one resident model, so a second catalogue entry is a product
decision, not just a measurement.

---

## See also

- Generated tok/s table → [benchmarks.md](./benchmarks.md)
- Catalogue data → [`../uwp/models/manifest.json`](../uwp/models/manifest.json)
- Selection / add-your-own → [model-selection.md](./model-selection.md)
- Runtime structure → [architecture.md](./architecture.md)
