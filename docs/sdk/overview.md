# xllama core library

The xllama core is a C++ library for running large language models on Xbox Series S/X consoles, Linux, and Windows. The project measures on Series S; the Series X runs come from an independent tester. It provides a unified C++ interface for inference and preference capture across backends.

> **Historical note:** an ONNX Runtime / DirectML lane existed upstream but was removed from this fork. The shipping build is llama.cpp on D3D12 only; see `docs/architecture.md` and `docs/uwp-constraints.md`.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    xllama core                       │
│                                                      │
│  SessionHub ── Session ── Backend (llama.cpp)        │
│       │              │                               │
│       │          RoutingPolicy                      │
│       │              │                               │
│       │          KvStore / PromptFit                │
│       │                                              │
│  ┌────┴────┬────────────────┐                       │
│  │Inference│   Pref.        │                       │
│  │  Params │   Capture      │                       │
│  └────┬────┴────────────────┘                       │
│       │                                             │
│  InferenceResult                                    │
└─────────────────────────────────────────────────────┘
```

Public headers define contracts and inline helpers. Session, inference and
embedding implementations are compiled into `xllama` (a static archive), which
links the configured backends:

- **ORT GenAI** — ONNX Runtime + Generative AI extension (Windows/UWP, DirectML/CPU)
- **llama.cpp** — GGUF/CPU (Linux, and UWP CPU fallback)

## Quick Start

```cpp
#include <cstdio>

#include "xllama/session.h"
#include "xllama/session_hub.h"

int main() {
    xllama::SessionHub hub;

    xllama::SessionParams sp;
    sp.model_path = "models/lfm25-350m";
    sp.n_ctx = 2048;
    sp.n_threads = 0;

    std::string err;
    std::lock_guard<std::mutex> lock(hub.mtx);
    auto* session = hub.ensure_locked("lfm25-350m", sp, &err);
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

- `tests/test_routing_policy.cpp` — routing policy, token estimation, KV reuse gates
- `tests/test_sampling.cpp` — sampling config agreement between surfaces
- `tests/test_speculative.cpp` — prompt-lookup speculative decoding

## Model Support

### Supported Backends

> **Historical note:** this fork removed the ONNX Runtime / DirectML lane, so `ORT GenAI` is listed as upstream design reference only and is **not shipped**; the shipping build is llama.cpp on D3D12 only (`docs/uwp-constraints.md`). The platform column reflects upstream, not this fork's shipped package.

| Backend   | Format | Platforms                    |
| --------- | ------ | ---------------------------- |
| ORT GenAI | ONNX   | Windows/UWP (CPU + DirectML) |
| llama.cpp | GGUF   | Linux, Windows/UWP (CPU)     |

### Supported Models

| Tier     | Model                    | Format | Notes                |
| -------- | ------------------------ | ------ | -------------------- |
| Floor    | lfm25-350m               | GGUF   | Minimum viable model |
| Default  | smollm2-360m-cpu-int4    | GGUF   | Shipping default     |
| Quality  | qwen35-0.8b              | GGUF   | Best quality         |
| Coding   | coding-specific          | GGUF   | Code-specialized     |
| ORT-only | smollm2-360m-dml-fp16-v2 | ONNX   | GPU routing (DML)    |

## License

SPDX-License-Identifier: MIT

## Contributing

See [AGENTS.md](../../AGENTS.md) for coding conventions and build instructions.
