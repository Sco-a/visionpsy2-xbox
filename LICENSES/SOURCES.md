# Licence text sources

Exact upstream copies for runtimes redistributed in the MSIX (`licenses/`).
Do not paraphrase these files. `SOURCES.md` itself is not a licence.

The catalogue no longer re-hosts model weights on a GitHub release: the only
catalogued model (visionpsy2-490m) is downloaded from its Hugging Face repo,
whose own licence (Apache-2.0) travels with the weights. The model licence
sidecars that the old `models-v1` lane required were removed together with
the models that used them.

## llama.cpp — MIT

Statically linked into the shipping unified UWP binary (and the llama.cpp
bench lane). Not a catalogue asset. The MSIX copy is
`licenses/llama.cpp-LICENSE`.

- **Local file:** `LICENSES/llama.cpp-LICENSE`
- **Upstream file:** `LICENSE` at the `llama.cpp` submodule pin
- **Licence:** MIT, Copyright (c) 2023-2026 The ggml authors
