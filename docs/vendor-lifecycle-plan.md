# Vendor runtime lifecycle (historical)

> **Historical (upstream xllama):** this fork removed the ORT/DirectML lane,
> the patched vendor DLLs and the diffusion toolchain. Kept as a short record
> of the upstream design; not built, shipped or indexed as a current path.

The upstream unified package once carried patched ONNX Runtime / GenAI DirectML
DLLs with pinned hashes and tracked removal conditions (waiting for upstream
fixes to reach NuGet). Those DLLs, the vendor overlay directories and their
rebuild workflows are not part of this fork. Current builds link llama.cpp
statically and ship no vendor-patched runtime DLLs. See
[docs/architecture.md](architecture.md) and
[docs/uwp-constraints.md](uwp-constraints.md) for the shipping constraints.
Historical details remain in git history and the upstream xllama repository.
