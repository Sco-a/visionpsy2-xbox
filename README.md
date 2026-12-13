# Pithos.Xbox

Pithos.Xbox is a fork that pairs the
[Pithos](https://github.com/benmaster82/Pithos) frontend (MIT, in `uwp/web/`)
with the D3D12 backend from [xllama](https://github.com/gianlucamazza/xllama)
(MIT), adapted to run **Ministral 3 3B Reasoning 2512 (Q4_K_M)** on an
**Xbox One S** in Developer Mode. It is deliberately not a general inference
engine: one model, one backend (llama.cpp on D3D12), no model files inside the
package.

[![build-uwp](https://github.com/Sco-a/xllama/actions/workflows/build-uwp.yml/badge.svg)](https://github.com/Sco-a/xllama/actions/workflows/build-uwp.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<!-- XLLAMA_DOI_START -->

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22118437.svg)](https://doi.org/10.5281/zenodo.22118437)
<!-- XLLAMA_DOI_END -->

Inference runs entirely on the console. The package is about 5 MB and ships no
model: on first launch it downloads the default model (~2.15 GB) into
LocalState, and after that it works offline.

## Before you sideload

- **Developer Mode only**, activated with your own Partner Center account
  under Microsoft's Developer Mode terms. Switch back to Retail Mode to play
  retail games and apps.
- The package is signed with a test certificate. Sideload only builds from
  a successful `build-uwp` workflow run: this fork does not publish app
  packages to GitHub Releases, so there is no release `SHA256SUMS` to
  verify against. Check the artifact you downloaded before installing.
- **The LAN API is off by default and has no authentication.** Enable it only
  on a network you trust. See [docs/api-endpoint.md](docs/api-endpoint.md).
- Models come from third parties under their own licences and are downloaded
  separately at runtime.

Full notes: [docs/before-you-sideload.md](docs/before-you-sideload.md).

## Install

1. Put the console in Developer Mode and enable Device Portal with a username
   and password ([Microsoft's steps](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/devkit-activation)).
2. From the latest successful [`build-uwp`](https://github.com/Sco-a/xllama/actions/workflows/build-uwp.yml)
   workflow run on `main`, download the `xllama-appx` artifact (MSIX and
   test certificate). No GitHub Release publishes these packages.
3. In Device Portal under My games & apps, sideload the MSIX with the VCLibs
   package as its dependency.
4. Launch Pithos. The first launch downloads the default model (about
   2.15 GB); that first launch needs an internet connection and free space in
   the application storage.

The command-line path is `./scripts/deploy.sh <package.msix>`. The full guide
is [docs/install-release.md](docs/install-release.md).

## What it does

- **Chat** in the browser at `http://<console>:11434/` (the Pithos web
  frontend) and on the TV (the native Pithos TV view).
- **Vision**: the Ministral projector downloads with the model; send images
  with chat messages.
- **LAN API**: OpenAI-compatible chat, embeddings and model pull on the local
  network, plus Pithos discovery at `/props`. Tool schemas are accepted as
  proposals — the console does not execute tools.
- **Linux CLI** (`xllama-cli`) for host-side tests and benchmarks.

```sh
curl http://<console>:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ministral-3-3b-reasoning-2512-q4km",
       "messages":[{"role":"user","content":"Explain quorum in one sentence."}],
       "max_tokens":256}'
```

## Models

There is exactly one catalogue: [`models.tsv`](models.tsv) at the repository
root. Each row pins exact bytes and SHA-256; the app downloads from it at
runtime and verifies every file. The first `validated` row is the default
(Ministral 3 3B Reasoning 2512 Q4_K_M, about 2.15 GB, plus its 0.45 GB vision
projector). Nothing model-sized is ever bundled in the MSIX — a CI gate fails
the build if a `.gguf` or `.onnx` entry appears in the package.

See [docs/model-selection.md](docs/model-selection.md) for the catalogue
rules and [docs/model-matrix.md](docs/model-matrix.md) for measured status.

## Performance (Xbox One S, measured)

On an Xbox One S with the default model, greedy decoding measures about
12.1 tok/s and prefill about 92 tok/s on a 2131-token prompt (TTFT about
23 s), headless-bench medians on the current package. The D3D12 backend
selftest passes its gate (77 cases, `--device one-s`). Session notes:
[docs/research/evidence/one-s-ministral-performance.md](docs/research/evidence/one-s-ministral-performance.md).
Upstream Series S/X figures remain in [docs/benchmarks.md](docs/benchmarks.md)
as historical reference.

## How it works

- One resident session owns the loaded model for the UI and the LAN API.
- Inference is llama.cpp on the D3D12 backend only. Upstream fixes and
  AppContainer workarounds live in `patches/` (0001–0012) and are applied by
  `scripts/apply-llama-patches.sh`; the submodule is never edited in place.
- Platform limits (no mmap/dlopen, memory budgets) are documented in
  [docs/uwp-constraints.md](docs/uwp-constraints.md).

## Build

Linux (host tests and CLI):

```bash
git submodule update --init --recursive
./scripts/apply-llama-patches.sh
sudo apt-get install -y cmake build-essential libcurl4-openssl-dev
cmake --preset linux-test
cmake --build build/linux-test -j"$(nproc)"
ctest --test-dir build/linux-test --output-on-failure
```

UWP package: use the `build-uwp` GitHub Actions workflow (Windows/MSVC), or
`scripts/build-uwp.ps1` on a Windows host with the UWP workload. Deploy with
`scripts/deploy.sh`.

## Documentation

- [docs/README.md](docs/README.md) — the documentation index (single home
  for each topic)
- [docs/install-release.md](docs/install-release.md) — install and update
- [docs/using-the-app.md](docs/using-the-app.md) — using the app
- [docs/api-endpoint.md](docs/api-endpoint.md) — LAN API protocol
- [docs/uwp-constraints.md](docs/uwp-constraints.md) — platform limits

## Contributing and security

Issues and pull requests belong to this fork's repository. Never commit
credentials, certificates or `.env` files. Console credentials live only in
`~/.config/xllama/xbox-env`. See [SECURITY.md](SECURITY.md) for reporting.

## Acknowledgements and licence

- [Pithos](https://github.com/benmaster82/Pithos) (MIT) — frontend and
  visual design, imported in `uwp/web/`.
- [xllama](https://github.com/gianlucamazza/xllama) (MIT) — the D3D12 backend
  this fork started from, by Gianluca Mazza.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — inference core.

Pithos.Xbox is an independent project and is not affiliated with or endorsed
by Microsoft. Xbox is a trademark of the Microsoft group of companies. Other
product names are trademarks of their respective owners and are used only to
describe compatibility.
