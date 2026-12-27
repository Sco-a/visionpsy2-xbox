# Recommended configurations (Xbox One S)

Settings for Pithos.Xbox on the Xbox One S: VisionPsy2-490M is the default
model and inference is llama.cpp on the D3D12 ggml backend. The former
upstream ORT / DirectML lane is not built or shipped here.

## Runtime pins (do not drift)

| Package / dependency       | Version                   | Source                                     |
| -------------------------- | ------------------------- | ------------------------------------------ |
| Microsoft.Windows.CppWinRT | `2.0.240405.15`           | `uwp/packages.config`                      |
| Microsoft.VCLibs framework | `Microsoft.VCLibs.140.00` | `uwp/AppxManifest.xml` `PackageDependency` |
| ORT / DirectML / GenAI     | not shipped               | removed from this fork                     |

## UWP build variants

`build-uwp.ps1 -Backend llamacpp|unified` accepts both names. Both link the
same single llama.cpp backend; `unified` is the shipping lane and CI produces
the `xllama-appx` artifact. The Linux host build is llama.cpp only as well
(`XLLAMA_USE_LLAMA`).

On Linux, `XLLAMA_NATIVE_OPT=ON` opts into host-tuned `-march=native` builds;
the default is portable AVX2. On UWP, `build-uwp.ps1 -StoreSku` selects
`XLLAMA_STORE_SKU` and `AppxManifest.store.xml` (compile/dispatch path only).

## Product model

| Catalogue id             | Files                                                 | Backend                            | Context        | GPU layers             |
| ------------------------ | ----------------------------------------------------- | ---------------------------------- | -------------- | ---------------------- |
| `visionpsy2-490m`        | Q4_K_M main model (~0.24 GB) + Q8_0 mmproj (~0.11 GB) | llama.cpp (`d3d12` when available) | 4096 (`n_ctx`) | 99 (catalogue default) |
| `visionpsy2-490m.mmproj` | vision projector                                      | attached to `visionpsy2-490m`      | —              | —                      |

The catalogue has one model entry (plus its projector row); see
[model-selection.md](model-selection.md) and [model-matrix.md](model-matrix.md).

### Console knobs and overrides

| Knob in `LocalState`                                  | Effect                                                                                                                      |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `gguf_gpu_layers.txt`                                 | Overrides the catalogue `gpu_layers`; `0` forces CPU, absent uses catalogue default                                         |
| `gguf_n_threads.txt`                                  | Interactive thread count for GUI and LAN API; absent/`0`/invalid keeps auto (capped at 6 on UWP); values above 512 rejected |
| `bench_threads.txt`                                   | Headless bench thread count and CSV host label                                                                              |
| `hybrid-prefix-snapshots.txt`                         | `0` opts out of hybrid prefix snapshots (on by default)                                                                     |
| `kv_q8.txt`                                           | `1` enables q8_0 KV cache with forced Flash Attention; default off                                                          |
| `d3d12-*.txt`, `api-key.txt`, `startup-progress.flag` | See the knob table in [api-endpoint.md](api-endpoint.md)                                                                    |

The legacy `routing` and `gpu_model` settings are not used by this build;
unknown keys in `settings.json` are ignored and the schema is owned by
`include/xllama/app_settings.h`.

## App settings (`LocalState\settings.json`)

Defaults live in code (`DefaultChatModelId` = first validated `models.tsv`
row). Schema 3 stores sampling and context fields:

| Key                                    | Default           | Notes                                                                                                                                                      |
| -------------------------------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`                                | `visionpsy2-490m` | First validated row of `models.tsv`                                                                                                                        |
| `system_prompt`                        | `""`              | Empty by default; no built-in persona or system prompt is injected                                                                                         |
| `kv_reuse`                             | `true`            | Persistent llama.cpp context across turns                                                                                                                  |
| `debug_dashboard`                      | `false`           | Optional debug panel; also `debug-dashboard.flag`                                                                                                          |
| `sampling.*`                           | unset             | Only user-chosen overrides are saved; unset follows the model, then global defaults (`temperature` 0.8, `top_p` 0.9, `top_k` 40, `repetition_penalty` 1.1) |
| `n_predict`                            | `512`             | Maximum new tokens (16–2048 in the dialog)                                                                                                                 |
| `context.n_ctx`                        | `0` (auto)        | Choices `2048`, `4096`, `8192`, `16384`; capped by the model's trained context                                                                             |
| `context.n_batch` / `context.n_ubatch` | `0` (auto)        | Choices `64`, `128`, `256`, `512`; effective limits depend on Flash Attention                                                                              |

## Bench protocol

Follow [bench/README.md](../bench/README.md). On console, pass an explicit
hardware declaration (`--hardware xbox-one-s` or `XLLAMA_BENCH_HARDWARE`);
the label is an operator statement, not hardware detection. Record repeats
individually (`run_index`) and let `scripts/generate-benchmark-summary.py`
derive medians and spreads. Publish numbers only through
`bench/benchmark-summary.json` and [benchmarks.md](benchmarks.md). Do not use
the removed DirectML profiling tooling.

## Validation checklist

1. Deploy the default **`xllama-appx`** CI artifact (unified, llama.cpp only;
   version is `Major.Minor.Build` from `uwp/AppxManifest.xml` with the
   **Revision** auto-stamped from the CI run number; see `CHANGELOG.md`).
   A package identity change (for example upstream xllama identities vs
   `Pithos.Xbox`) installs as a new app; LocalState does not carry over. Launch
   the new app once before provisioning, because LocalState does not exist
   until first launch.
2. Provision models after an install that wipes LocalState:
   `./scripts/provision-models.sh --all-test` seeds `visionpsy2-490m`.
3. Remove `bench.flag` from LocalState if `install-latest-build.sh --bench`
   left it behind.
4. Confirm **Game** designation in Dev Home (tile → View details → App type).
5. Run the automated gates:

   ```bash
   source ~/.config/xllama/xbox-env
   ./scripts/validate-console.sh all
   ```

   Gate contracts and the current list live in
   [console-validation-runbook.md](console-validation-runbook.md).
