# Design decisions

Why Pithos.Xbox is built the way it is. Accepted, dated decisions live in
[adr/](adr/). Structure lives in [architecture.md](architecture.md).

## Why the Xbox One S with llama.cpp and D3D12?

The target is a console in Developer Mode with unified memory and a strict
per-process memory budget ([uwp-constraints.md](uwp-constraints.md) §7). The
shipping product runs one GGUF model (VisionPsy2-490M) through a fork of
llama.cpp whose weight matmuls run on a custom ggml `d3d12` backend. Activations
are quantized to q8 on the CPU as the CPU backend does, and GPU weight products
are checked against an exact reference. Operators can override GPU layers with
`LocalState\gguf_gpu_layers.txt`; `0` forces the CPU. Logit-parity policy:
[ADR 0010](adr/0010-logit-parity-reference-spread.md).

The upstream xllama ONNX Runtime / DirectML lane and the image diffusion lane
were removed; this fork ships llama.cpp on D3D12 only.

## Why a single resident session?

Two models do not fit the console memory budget
([uwp-constraints.md](uwp-constraints.md) §7). One process-wide resident
session makes that an invariant rather than a per-surface convention. GUI and
API resolve the same load through [ADR 0007](adr/0007-session-spec.md) and
share a compute permit ([ADR 0008](adr/0008-process-compute-admission.md)).

## Why token-budget, not chars-per-token?

A chars-per-token estimate is not a safe stand-in for a token count: being
wrong truncates the reply or drops history that would have fit. The estimate
only bounds work (UI rendering and the KV-reuse overflow guess); what the model
sees is decided once by `fit_prompt` in tokens, on the resident tokenizer.

## Why consolidate duplicated loops?

Every copy of the decode and sampling logic eventually disagreed. This fork has
one decode loop (`src/bridge/decode_loop.h`) and one sampler chain
(`src/bridge/sampler_chain.h`) shared by CLI, bench, GUI and LAN API.

## What about multiple consoles?

Proposed ADRs 0012–0015 are historical research proposals for coordinator
placement, upstream RPC, transport security and SSD-backed experts. They are
not implemented and not on the product roadmap.
