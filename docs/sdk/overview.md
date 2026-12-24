# xllama core library

The xllama core is a C++ library for running large language models on Xbox Series S/X consoles, Linux, and Windows. The project measures on Series S; the Series X runs come from an independent tester. It provides a unified C++ interface for inference and embeddings through llama.cpp.

> **Historical note:** an ONNX Runtime / DirectML lane existed upstream but was removed from this fork. The shipping build is llama.cpp only; see `docs/architecture.md` and `docs/uwp-constraints.md`.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    xllama core                       │
│                                                      │
│  SessionHub ── Session ── Backend (llama.cpp)        │
│       │              │                               │
│       │          RoutingPolicy helpers               │
│       │              │                               │
│       │          KvStore / PromptFit                │
│       │                                              │
│  ┌────┴────┐                                        │
│  │Inference│                                        │
│  │  Params │                                        │
│  └────┬────┘                                        │
│       │                                             │
│  InferenceResult                                    │
└─────────────────────────────────────────────────────┘
```

Public headers define contracts and inline helpers. Session, inference and
embedding implementations are compiled into `xllama` (a static archive), which
links the llama.cpp backend:

- **llama.cpp** — GGUF (Linux, and UWP D3D12/CPU)

## Quick Start

```cpp
#include <cstdio>

#include "xllama/session.h"
#include "xllama/session_hub.h"

int main() {
    xllama::SessionHub hub;

    xllama::SessionParams sp;
    sp.model_path = "models/visionpsy2-490m";
    sp.n_ctx = 2048;
    sp.n_threads = 0;

    std::string err;
    std::lock_guard<std::mutex> lock(hub.mtx);
    auto* session = hub.ensure_locked("visionpsy2-490m", sp, &err);
    if (!session) return 1;

    xllama::GenerateParams gp;
    gp.prompt = "What is the capital of France?";
    gp.n_predict = 64;
    gp.reuse_kv = true;

    auto result = session->generate(gp);
    if (result.success) {
        std::printf("%s\n", result.output_text.c_str());
    }
}
```

## Build Configuration

Linux CMake consumers link the `xllama` target. Its usage requirements include C++17 and the public llama/ggml headers used by the backend integration types. The upstream chat library, backend implementation headers and generated shaders are private to the build.

### CMake Options

| Option                | Default | Description                                                                 |
| --------------------- | ------- | --------------------------------------------------------------------------- |
| `XLLAMA_BUILD_PROBES` | `ON`    | Build benchmarking probes (membw, diskbw, gpubw, gpugemv, gpustep, ramceil) |

### Build Presets

```bash
cmake --preset linux-release
cmake --build build/linux-release -j$(nproc)

cmake --preset linux-test
cmake --build build/linux-test -j$(nproc)
ctest --test-dir build/linux-test --output-on-failure
```

### Probe Builds (Optional)

When `XLLAMA_BUILD_PROBES=OFF`, the CLI still builds but probe commands are unavailable.

```bash
cmake --preset linux-release -DXLLAMA_BUILD_PROBES=OFF
cmake --build build/linux-release -j$(nproc)
```

## Testing

```bash
cmake --preset linux-test
cmake --build build/linux-test -j$(nproc)
ctest --test-dir build/linux-test --output-on-failure
```

Key test files:

- `tests/test_routing_policy.cpp` — prompt-budget helpers, token estimation, role checks
- `tests/test_sampling.cpp` — sampling config agreement between surfaces
- `tests/test_session.cpp` — session lifecycle and catalogue resolution

## Model Support

### Supported Backend

This fork builds llama.cpp only, shipping on D3D12 in the UWP app and on the
CPU for Linux host builds.

| Backend   | Format | Platforms                      |
| --------- | ------ | ------------------------------ |
| llama.cpp | GGUF   | Linux, Windows/UWP (D3D12/CPU) |

### Supported Models

`models.tsv` catalogues a single product model:

| Model           | Format | Notes                                                |
| --------------- | ------ | ---------------------------------------------------- |
| visionpsy2-490m | GGUF   | VisionPsy2 490M Q4_K_M + Q8_0 mmproj, D3D12, default |

## License

SPDX-License-Identifier: MIT

## Contributing

See [AGENTS.md](../../AGENTS.md) for coding conventions and build instructions.
