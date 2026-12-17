# Pithos.Xbox

Pithos.Xbox runs **VisionPsy2-490M**, a compact vision-language model, on an
**Xbox One S** in Developer Mode. It pairs the
[Pithos](https://github.com/benmaster82/Pithos) frontend (MIT, in `uwp/web/`)
with the D3D12 backend from [xllama](https://github.com/gianlucamazza/xllama)
(MIT). This repository is the home of the VisionPsy2 product; the
Ministral-focused build of the same codebase lives in its own repository.
It is deliberately not a general inference engine: one backend (llama.cpp on
D3D12), no model files inside the package.

[![build-uwp](https://github.com/Sco-a/visionpsy2-xbox/actions/workflows/build-uwp.yml/badge.svg)](https://github.com/Sco-a/visionpsy2-xbox/actions/workflows/build-uwp.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Inference runs entirely on the console. The package is about 5 MB and ships no
model: on first launch it downloads the default model (VisionPsy2-490M Q4_K_M,
~0.24 GB, plus its 0.11 GB vision projector) into LocalState, and after
that it works offline.

## Before you sideload

- **Developer Mode only**, activated with your own Partner Center account
  under Microsoft's Developer Mode terms. Switch back to Retail Mode to play
  retail games and apps.
- The package is signed with a test certificate. Sideload only builds from
  a successful `build-uwp` workflow run: this repository does not publish app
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
2. From the latest successful [`build-uwp`](https://github.com/Sco-a/visionpsy2-xbox/actions/workflows/build-uwp.yml)
   workflow run on `main`, download the `xllama-appx` artifact (MSIX and
   test certificate). No GitHub Release publishes these packages.
3. In Device Portal under My games & apps, sideload the MSIX with the VCLibs
   package as its dependency.
4. Launch Pithos. The first launch downloads the default model (about
   0.35 GB); that first launch needs an internet connection and free space in
   the application storage.

The command-line path is `./scripts/deploy.sh <package.msix>`. The full guide
is [docs/install-release.md](docs/install-release.md).

## What it does

- **Vision chat** in the browser at `http://<console>:11434/` (the Pithos web
  frontend) and on the TV (the native Pithos TV view): send images together
  with text.
- **LAN API**: OpenAI-compatible chat, embeddings and model pull on the local
  network, plus Pithos discovery at `/props`. Tool schemas are accepted as
  proposals: the console does not execute tools.
- **Linux CLI** (`xllama-cli`) for host-side tests and benchmarks.

```sh
curl http://<console>:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"visionpsy2-490m",
       "messages":[{"role":"user","content":"Explain quorum in one sentence."}],
       "max_tokens":256}'
```

## Models

There is exactly one catalogue: [`models.tsv`](models.tsv) at the repository
root. Each row pins exact bytes and SHA-256; the app downloads from it at
runtime and verifies every file. The first `validated` row is the default
model, **VisionPsy2-490M** (Q4_K_M main model, ~0.24 GB, plus its
0.11 GB Q8_0 vision projector, from
[qvac/VisionPsy2-490M-GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF),
Apache-2.0). The catalogue also carries other GGUF models (larger and smaller) used for
testing and benchmarking. Nothing model-sized is ever bundled in the MSIX: a CI gate fails
the build if a `.gguf` or `.onnx` entry appears in the package.

See [docs/model-selection.md](docs/model-selection.md) for the catalogue
rules and [docs/model-matrix.md](docs/model-matrix.md) for measured status.

## Performance (measured)

Current measurements live in [docs/benchmarks.md](docs/benchmarks.md), and
the D3D12 kernel selftest suite is green on the current package (receipt:
`bench/results/vpsy2-selftest-s11.csv`). On a deployed package the suite runs
headless from `d3d12be.flag` and writes `LocalState\d3d12be-result.csv`. Do not quote
a number that is not in a receipt: a Linux tok/s figure is not a console
result.

## How it works

- One resident session owns the loaded model for the UI and the LAN API.
- Inference is llama.cpp on the D3D12 backend only. Upstream fixes and
  AppContainer workarounds live in `patches/` and are applied by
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

Issues and pull requests belong to this repository. Never commit
credentials, certificates or `.env` files. Console credentials live only in
`~/.config/xllama/xbox-env`. See [SECURITY.md](SECURITY.md) for reporting.

## Citation

If you use this project, cite it. GitHub also shows **Cite this repository**
from [CITATION.cff](CITATION.cff).

```bibtex
@software{sco_pithos_visionpsy_2026,
  author = {Sco},
  title  = {{Pithos.VisionPsy}: VisionPsy2-490M inference on Xbox One S},
  year   = {2026},
  url    = {https://github.com/Sco-a/visionpsy2-xbox},
  note   = {Independent project built on xllama (Gianluca Mazza) and the Pithos frontend (benmaster82)}
}
```

## Acknowledgements and licence

Upstream research package that describes this codebase's origin (not a release
DOI of this repository):

<!-- XLLAMA_DOI_START -->
<!-- DOI badge will be added after the first Zenodo deposit. -->
<!-- XLLAMA_DOI_END -->

- [VisionPsy2-490M](https://huggingface.co/qvac/VisionPsy2-490M-GGUF)
  (Apache-2.0) — the model this product runs.
- [Pithos](https://github.com/benmaster82/Pithos) (MIT) — frontend and
  visual design, imported in `uwp/web/`.
- [xllama](https://github.com/gianlucamazza/xllama) (MIT) — the D3D12 backend
  this fork started from, by Gianluca Mazza.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — inference core.

Pithos.Xbox is an independent project and is not affiliated with or endorsed
by Microsoft. Xbox is a trademark of the Microsoft group of companies. Other
product names are trademarks of their respective owners and are used only to
describe compatibility.
