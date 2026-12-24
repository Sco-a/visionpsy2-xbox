# Routing Policy Helpers

The per-turn execution-provider routing policy was removed with the DML lane.
This fork ships llama.cpp on D3D12 only. `xllama/routing_policy.h` now owns the
prompt-budget constants, context-size resolution, catalogue role checks and the
chars-per-token estimate shared by the UI prompt plan and the KV-reuse overflow
guess.

## Prompt budget and context size

```cpp
inline constexpr double kEstimatedCharsPerToken = 5.0;
inline constexpr double kEstimatedCharsPerTokenCoding = 3.5;
inline constexpr int kMaxPromptTokens = 1800;
inline constexpr int kReservedGenerationTokens = 250;
inline constexpr int kMinSessionNCtx = 512;
inline constexpr int kMaxUnadmittedNCtx = 8192;

inline constexpr int resolve_n_ctx(int requested);
inline constexpr int session_n_ctx(int requested);
inline constexpr int bound_gguf_n_ctx(int requested, int n_ctx_train);
inline constexpr int bound_unadmitted_n_ctx(int requested);
inline constexpr int catalogue_n_ctx(int requested, bool gguf);
inline constexpr int max_prompt_tokens_for_n_ctx(int n_ctx);
```

`resolve_n_ctx` maps a catalogue or CLI request (`0` = shipping default,
below `kMinSessionNCtx` clamped up). `session_n_ctx` leaves an explicit SDK/test
value intact. `bound_gguf_n_ctx` caps the request at the model's trained
context; `bound_unadmitted_n_ctx` caps sessions that no memory admission
checked. `catalogue_n_ctx` applies the catalogue rules before the model file is
read; after load, `Session::context_length()` is authoritative.

## Catalogue roles and token estimate

```cpp
inline bool role_is_coding(std::string_view role);
inline bool role_is_embedding(std::string_view role);
inline double chars_per_token_for_role(std::string_view role);

inline constexpr int estimate_tokens_from_chars(std::size_t chars,
                                                double chars_per_token);
inline constexpr int estimate_tokens_from_chars(std::size_t chars);
```

`chars_per_token_for_role` returns `kEstimatedCharsPerTokenCoding` for the
`coding` role and `kEstimatedCharsPerToken` otherwise. `estimate_tokens_from_chars`
sizes a prompt when no tokenizer is resident yet; it never decides what the
model receives — `fit_prompt` counts tokens exactly.

## GGUF GPU layer knob

```cpp
inline constexpr int kGgufGpuLayersKnobAbsent = -1;
inline constexpr int resolve_gguf_gpu_layers(int catalogue_layers, int knob);
```

An operator knob (`LocalState\gguf_gpu_layers.txt`) overrides the catalogue
default, including `0` to force the CPU.
