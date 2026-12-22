# Using Pithos.Xbox on Xbox One S

Gamepad UI for the on-console **Pithos shell**. The product is the local
inference stack (games and assistants), not this chat surface — see
[positioning.md](./positioning.md). For installation see
[install-release.md](./install-release.md); for recommended models and settings see
[recommended-config.md](./recommended-config.md).

## First launch — model download

The MSIX ships no model (~5 MB). On first launch the app downloads the default
chat model (**VisionPsy2-490M Q4_K_M**, ~0.24 GB plus a ~0.11 GB vision
projector) from the runtime
catalogue (`models.tsv`) with a progress bar, writes it to
`LocalState\models\`, and opens
the chat.

The console needs internet access for this step. After that, the app only
goes online to download a model you don't have yet. The optional LAN API, off
by default, accepts connections only from your local network and has no authentication. If the download
fails, provisioning via Device Portal or USB
(`E:\xllama\models\<name>`) is described in
[model-selection.md](./model-selection.md).

Models are made by their authors and used under their own licences. Most download
directly from the author's or a community quantizer's Hugging Face repository; a
few converted builds download from this repository's `models-v1` release, and
their upstream licences apply (see each model's source card). xllama doesn't
sell models or apps.

## Chat

Type with the on-screen keyboard (or a USB keyboard) and send. The toolbar:

- **History** — saved conversations: reopen, delete, or start a
  **New conversation**. History persists in `LocalState`.
- **Settings** — see below.

Generation shows live tok/s; **Cancel** stops a running reply.

The header shows the **chat model** (the one the pad uses) on the left. When
the LAN API is on, a panel on the right shows what the endpoint is doing:

- `● LAN API  http://<console IP>:<port>/v1` — the base URL to give a client
  (green listening, amber starting, red bind error);
- the request being served (`▶ chat · phi4-mini · 12.4s`) or `idle`;
- requests served, `busy` rejections, and the last request's time and tokens;
- the last failed request in red for 10 minutes.

LAN requests may load another model than the chat model; the panel shows the
model each request used. If you press **Run** while a LAN request holds the
model, the status line says **Waiting for LAN API request to finish...** (or
**Waiting for the model to be free...** for a load or snapshot save) and your
turn starts when it is done.

Gamepad: **B** cancels a running reply and otherwise does nothing — it does
**not** leave the app. Use the **Xbox (Guide)** button to quit. **View** clears
the output, **Y** jumps to the prompt box, and inside a dialog **B** closes it.

A cancelled or failed turn keeps any visible answer in history as `[incomplete]`.

## The catalogue

The catalogue holds a single product model: **VisionPsy2-490M Q4_K_M**
(~0.24 GB plus its vision projector), a chat model that opens a
**4096-token** context. This is what a first launch gives you. The former
coding and thinking tiers were removed with the legacy model lanes; the
catalogue stays extensible — a `LocalState\manifest.json` override or USB
provisioning adds entries, and each entry's catalogue fields (`n_ctx`,
`role`) carry its context and behaviour
(see [model-selection.md](./model-selection.md)).

## When the context fills up

Every model has a fixed context, and a long conversation eventually exceeds it.
What happens then is deliberate, and only one half of it is visible:

- **Old turns stop being sent.** The oldest turns are dropped from what the model
  sees so the newest ones and your reply still fit. **They stay on your screen** —
  the conversation is not edited — so the model can appear to forget something you
  can still read. Starting a new conversation is the way to clear it.
- **The reply keeps its room.** The prompt is budgeted so that the answer you
  asked for still fits alongside it, rather than being cut short in silence once
  the context is nearly full.
- **A single message longer than the whole context is refused**, not truncated:
  `prompt too long: N tokens exceed n_ctx=M — shorten the message or start a new
chat`. For the product model that ceiling is 4096 tokens, roughly 13 KB of dense
  source.

## Settings (`[S]`)

- **Model** — ComboBox populated from the model catalogue
  (`models.tsv` at the repository root; see
  [model-selection.md](./model-selection.md)). Selecting an entry with a
  download URL fetches it on the spot; entries without one expect USB or
  Device Portal provisioning.
- **Sampling** — Temperature, Top-p, Top-k, Repetition penalty, Max new tokens.
  Each of the first four shows the value a reply uses and where it comes from:
  _default_, _model's value_ (the selected model's catalogue entry), or _your
  value_ once you move the slider. Only your values are saved. A value you did
  not set follows the model, so picking another model in the same dialog
  updates it. **Use the model's sampling values** clears your values. The LAN
  API applies the same values to a request that does not set them
  ([api-endpoint.md](./api-endpoint.md#discovery-health-and-v1models)).
  Settings saved before 1.11 keep a value you had changed; a value still at the
  old default now follows the model.
- **KV-cache reuse** (default on) — reuses the conversation's KV cache across
  turns (large turn-2 prefill win on CPU paths; measured figures in
  [benchmarks.md](./benchmarks.md)). Leave it on unless debugging.
- **Debug dashboard** (default off) — shows a panel above the prompt with the
  resident model, LAN activity (requests, connected clients), and inference
  timings. Every figure is a live reading; if a source is missing the row says
  `unavailable`. The chat UI is unchanged while this is off. Operators can also
  drop `debug-dashboard.flag` into `LocalState` (same persistence idea as
  `api.flag`). Original idea by
  [@maxmorrison74](https://github.com/maxmorrison74).
- **EP routing (per conversation)** — retained upstream setting, inert
  in this fork. There is no DirectML text asset (`gpu_model`) in the
  catalogue and none is downloaded, so every routing mode resolves
  to the CPU GGUF model (llama.cpp on D3D12). The upstream DML
  routing measurements in [benchmarks.md](./benchmarks.md) do not
  apply to this build.
- **LAN API** — enables or stops the OpenAI-compatible and native Ollama
  endpoint (`/api/chat`, `/api/generate`, `/api/ps`) immediately,
  without restarting the app. The port must be 1025–49151 except 11443. The
  status line reports the active listener, with the full base URL, or the bind
  error; the main screen's LAN API panel (above) shows live activity. Besides chat, the
  endpoint can pull trusted catalogue models and return embedding vectors.
  The endpoint **shares the one loaded model
  with the chat UI**: a LAN request while you are generating on the pad gets
  a "busy" reply, and a LAN request naming a different model swaps the loaded
  model under your conversation (the next pad turn transparently re-reads the
  full context). An Ollama client's `keep_alive` never expires or unloads a
  model you are using in the app
  ([model residency](api-endpoint.md#model-residency-keep_alive-apips)). It is unauthenticated: enable it only on a
  trusted LAN; see [api-endpoint.md](api-endpoint.md). Open WebUI: see
  [api-endpoint.md § Open WebUI](api-endpoint.md#open-webui). Embedding models are API-only
  and do not appear in the chat picker. If another GUI/API download is writing,
  provisioning reports a busy error; retry after that download completes.
- **Report inappropriate generated content** — opens a GitHub Issues form
  (Store policy 11.16). Present on both SKUs.

**Note for GGUF models** (`kind: "gguf"` in the catalogue): **KV-cache reuse
works** (persistent `llama_context`; measured ratios in
[benchmarks.md](benchmarks.md)). Only **EP routing** is greyed out: GGUF models
are not routed per conversation.

- **VisionPsy2-490M** runs its matmuls on the GPU by default (catalogue
  `gpu_layers`); the model list says "GGUF · D3D12" for it.
- **Other GGUF models** run on the CPU.
- **Operator override:** `gguf_gpu_layers.txt` in LocalState overrides this
  (`0` forces the CPU). There is
  no Settings option for it. Hybrid prefix snapshots (API prefill reuse,
  including a turn that changes only the last few tokens of the previous
  prompt) are on by default; `hybrid-prefix-snapshots.txt` = `0` opts out.
- **Thread count:** `gguf_n_threads.txt` in LocalState sets llama.cpp threads
  for interactive GGUF chat (GUI and LAN API). Absent, `0`, an invalid
  value, or one above 512 keeps auto-detect (capped at 6 on UWP); a valid
  value is not capped at 6. This does not change
  GPU-layer placement. Headless bench still uses `bench_threads.txt`.

Settings persist to `LocalState\settings.json` and take effect on the next
inference call. A value in that file that is invalid or out of the dialog's
range falls back to its default and is noted in `xllama.log`. Exception: changing the **model** loads it eagerly as soon as
it is Ready (the session pre-loads in the background), so the first send after
a model switch pays only prompt reading + generation.

## Image generation

Not available in this build: the fork ships no diffusion backend and no
image model in `models.tsv`, and there is no Image dialog or
`/v1/images/generations` endpoint — the diffusion lane was removed with
the legacy model lanes.
