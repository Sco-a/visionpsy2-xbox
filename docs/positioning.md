# Positioning

What Pithos.Xbox is for and what it does not claim. Structure lives in
[architecture.md](architecture.md); numbers in [benchmarks.md](benchmarks.md);
release status in [release-readiness.md](release-readiness.md); LAN protocol in
[api-endpoint.md](api-endpoint.md). Reuse of the inference core in a game is
[reuse-in-a-game.md](reuse-in-a-game.md).

## Thesis

This project is a local inference stack for the Xbox One S in Developer Mode.
It runs **VisionPsy2-490M**, a compact vision-language model, over a shared
C++17 core with the Pithos frontend. The product has three parts described in
[architecture.md](architecture.md): the C++ core library, the LAN server, and
the Developer Mode app.

The direction is local inference for game prototypes (character dialogue,
assistants) and on-console assistants, in Developer Mode.

Two roles:

1. **Local inference on the console.** Chat, vision and LAN API generation run
   on the console through llama.cpp on D3D12. Image generation and the training
   flows are not part of this fork; those lanes were removed.
2. **MIT-licensed inference code** a studio could reuse in its own published
   game. The repository is MIT-licensed, so a studio could reuse its inference
   code in its own game. That path is not built or tested: Pithos.Xbox runs on
   the console as a Developer Mode app.

The gamepad chat UI is a shell for exercising the stack without a game
runtime. It is not the product thesis.

## What exists today

- Single-backend inference: GGUF models through llama.cpp on D3D12. One
  resident session (`SessionHub`; one model in RAM at a time).
- Opt-in OpenAI-compatible and native Ollama **LAN endpoint** (`/api/chat`,
  `/api/generate`, `/api/ps`, `/api/catalog`, per-request reasoning control),
  off by default, with optional authentication through
  `LocalState\api-key.txt`. It is a local integration surface, not a public
  inbound service.
- Headless benches and probes (tok/s, memory, disk, GPU).
- Vision chat on the console (Pithos web frontend and Pithos TV view); image
  generation is not part of this fork and the experimental training lanes were
  removed.

## Historical upstream hardware

Upstream xllama originally targeted Xbox Series S and Series X and published
measurements for those consoles. Those measurements and field reports are
upstream history, not current product claims. This fork targets the Xbox One S;
platform limits and measurement receipts in this repository describe the One S
Developer Mode setup. See [benchmarks.md](benchmarks.md) and
[uwp-constraints.md](uwp-constraints.md).

## Honest limits

- **Developer Mode only.** Sideloaded onto a console in Developer Mode. No
  Microsoft Store package is published.
- **Not Microsoft-affiliated.** Independent project. Microsoft-published
  runtimes (UWP, Direct3D 12, VCLibs) are used as any third party would; the
  project is not affiliated with or endorsed by Microsoft.
- **Not a Microsoft game-runtime integration.** Nobody has built the core with
  Microsoft's GDK or run it inside a published game. There is no packaged
  library and no engine integration. No ID@Xbox.
- **LAN is a local integration surface, not a public service.** Off by default,
  foreground-only, single-slot, unauthenticated unless
  `LocalState\api-key.txt` is set. See [api-endpoint.md](api-endpoint.md).
- **Numbers need receipts.** Published tok/s come from `bench/results/` via
  [benchmarks.md](benchmarks.md). Host timings are not console results. The
  generated summary reports no shipping benchmark rows until the product model
  has the matching console runs.

## Direction

Prove local inference on the console as a usable local inference device. The
next integration surface is the LAN endpoint, not a richer chat app. Reuse of
the MIT-licensed inference core in a published game is a path a studio could
take; it is not built or tested here.
