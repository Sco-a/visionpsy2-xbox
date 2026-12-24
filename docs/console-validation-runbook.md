# Console validation runbook

Current on-device release gates for Xbox Series S Developer Mode. Supported on Series S and Series X. The project measures on Series S; the Series X runs come from an independent tester. Historical experiment
procedures and measured results live in `CHANGELOG.md` and `bench/results/`.

## Prerequisites

- Install the latest `xllama-appx` unified artifact.
- Set Device Portal credentials in `~/.config/xllama/xbox-env`.
- Confirm the package is designated **Game** in Dev Home.
- Provision models after any uninstall, because uninstall removes `LocalState`.

```bash
source ~/.config/xllama/xbox-env
./scripts/provision-models.sh --all-test
```

**After installing a NEW package identity** (first install, or an identity
rename like the 1.5.0.0 VenereLabs → GianlucaMazza migration): launch the app
once (`./scripts/deploy.sh start-app`) before provisioning. The `LocalState`
folder does not exist until first launch, and every WDP file upload fails with
`"File move failed" / "The system cannot find the path specified"` until it
does (hit during the 2026-07-25 migration).

For a controlled trial, set `XLLAMA_EXPECTED_PFN` to the installed package full
name verified against the selected CI run and commit. Console/API suites reject
a different installed package before writing test files; the benchmark runner
also checks it before every run. Keep the expected value fixed until the next
intentional deployment.

## Run-scoped log evidence

The console harnesses share `scripts/console-run-log.sh`. Each attempt
invalidates the preceding run's snapshot, including attempts that fail to stop
the app. Stops use the checked, package-encoding helper in `deploy.sh`. Before
launch they snapshot `xllama.log` after stopping the app. The harnesses **never
delete this log**: a delayed unlink can race the new process (#347). Only a
successful download or HTTP 404 establishes the baseline. Verdicts read only
new bytes beginning at one complete, exact `App::App()` entry for UI gates.
An old partial line may precede that append boundary; historical bytes never
complete a new marker or enter the extracted output.

A missing or ambiguous new launch, failed download, or truncated/replaced
baseline fails closed. WDP file sizes, timestamps and successful DELETEs are
not atomic file-generation identities and cannot prove recreation after launch.
Even a legitimate recreation with a nonempty baseline is therefore rejected;
there is no fallback to the whole log or to a historical startup marker.
`validate-api.sh` currently checks HTTP responses, not `xllama.log`, and does
not need this helper.

Because the log is kept, it grows across harness runs. Truncate it only while
the app is stopped, using the existing `deploy.sh` operations:

```bash
source ~/.config/xllama/xbox-env
./scripts/deploy.sh stop-app
./scripts/deploy.sh delete-file "$(./scripts/deploy.sh pfn)" xllama.log
```

Device Portal can report a successful DELETE without removing the file (#347).
Confirm with `./scripts/deploy.sh get-log` or `list-localstate` while the app
is still stopped. If the file is still there, replace it by uploading an empty
file with `deploy.sh upload-file`.

### Temporary fixture cleanup

`console-temp-chats.sh` journals unique injected chat IDs **before** upload.
The gate epilogue and the common EXIT handler both attempt cleanup, including
on early return and caught HUP/INT/TERM. The TAESD VAE restore uses that same
handler rather than replacing it. Cleanup stops the app, validates the index,
removes only journaled IDs, checks file absence after DELETE and checks index
contents after POST. HTTP/transport errors and malformed JSON are never treated
as an empty index. Initial fixture injection uses the same checked index read.

**Exclusive console access is required throughout validation and cleanup.** Do
not run another harness or manually launch/edit chats at the same time. A second
index read detects an intervening write, but WDP has no atomic compare-and-swap:
that check cannot exclude a writer racing the final upload. Timestamps and
repeated identical reads are not substitutes for exclusive access.

If cleanup cannot be verified, the gate exits nonzero and retains its journal
and recovery files. Once connectivity is restored, retry without running a gate:

```bash
source ~/.config/xllama/xbox-env
XLLAMA_CHAT_JOURNAL=/path/printed/by/the/failure/chat-cleanup.pending ./scripts/validate-console.sh cleanup
```

Recovery must use the original private journal from that run on the same console
and package. The journal is trusted local recovery input; do not substitute an
unrelated or edited list of chat IDs.

Physical deletion cannot be guaranteed while WDP is unavailable or holds a file
open; failure is explicit, not a false success. SIGKILL/power loss cannot run
shell traps. Recovery requires the retained journal; no unrelated chat is deleted.
The journal owns injected fixtures only, not arbitrary conversations created by
other users or unrelated clients.

Host-only regression tests (no console or credentials):

```bash
python3 -m unittest tests/test_console_run_log.py tests/test_console_temp_chats.py \
  tests/test_console_settings_restore.py
```

## Official automated suite

```bash
./scripts/validate-console.sh all
```

The suite drives the live UI through autopilot and fails unless all current
hardware gates pass:

- **settings** — the `set_sampling` / `set_kv_reuse` / `set_system_prompt`
  autopilot ops are dispatched and every resulting value is asserted against the
  persisted `settings.json`. The baseline is seeded with the opposite of each
  target, so an op that silently does nothing fails rather than inheriting a
  value that already matched (needs `visionpsy2-490m` in LocalState; seed it
  with `./scripts/provision-models.sh visionpsy2-490m`). Its test values do not
  outlive the run: see [The console is left as found](#the-console-is-left-as-found);
- **GGUF chat** — the default model (visionpsy2-490m) loads through llama.cpp
  and generates, **and the conversation is read back from `chats/index.json`
  with a non-empty title**. That second half was added after the gate passed for
  months over a real defect: `NewChat()` assigns the id, so the branch that also
  derived the title could never run, and every saved conversation had
  `"title":""` (14 of 14 on the console). The turn generated correctly and the
  log said so — what was wrong was the record on disk, which no gate had ever
  looked at;
- **longchat** (#169) — a chat whose history exceeds the trimmer ceiling is
  injected, then run with KV reuse. Trimmed rounds must stay in the reuse regime
  (prefill = the delta, not the ~1800 tokens of the whole history), and when the
  resident KV overflows `n_ctx` the session must front-drop-evict and carry on.
  Three log assertions, and two of them are negative: a `context shift — evicted`
  line must appear, and neither `retrying with full prefill` nor `context full`
  may. A continuation that silently falls back to a full re-prefill still answers
  correctly, which is why the gate reads the log rather than the reply;
- **kvsnap** (#170b) — leave a conversation, come back, and the history must not
  be re-read: the snapshot written on the way out is restored on the way back and
  the #170a prefix diff turns it into a delta. Beyond the two log lines
  (`KV state saved`, `KV snapshot restored`) the gate compares **prompt-token
  counts**: the returning turn must prefill under a quarter of the cold turn. A
  snapshot that is written, restored and then ignored passes both log checks and
  fails this one. Seed replies are one-token greedy replies to keep the saved
  prefix append-only. This measures the supported optimization, not hybrid tail
  rewind: completed/re-rendered replies can diverge inside the saved tail, where
  a hybrid model must safely full-prefill. `validate-kv-fallback.py` forces that
  divergence and compares its output and token count with a cold session. The
  injected history is deliberately kept **under** the trimmer budget, so a trim
  cannot muddy the signal with #169's shift;
- **genroom** (#193) — a full context must still leave room for the whole reply.
  The trimmer ceiling used to reserve a flat 250 tokens while the UI default
  `n_predict` is 512, and the generation loop clamps `n_predict` to what the
  context has left, so a prompt on the old ceiling got a reply cut at ~248 tokens
  in silence. The gate asserts the **arithmetic** — `prefill + n_predict <=
n_ctx` — rather than the answer's length, which keeps the verdict independent
  of whether a small model feels talkative. Two preconditions guard against a
  vacuous pass: the `prompt budget:` line must be present (or the exact fit never
  ran) and something must actually have been dropped (or the payload never filled
  the context);
- **API** — separate LAN gate (`scripts/validate-api.sh`):
  `spike|health|auth|backend|discovery|chat|stream|admission|disconnect|budget|tools|framing|embed|pull|compat|all`
  (chat, context budget, client-side tool proposals per
  [ADR 0004](adr/0004-tool-proposals.md), embeddings, pull). `admission` waits
  for the first SSE data chunk of a long streamed reply, then requires 503 on
  a concurrent chat. `disconnect` measures cancellation of a closed stream and
  `compat` checks the native Ollama routes; `all` runs neither. Not wired into
  `validate-console.sh all` today — run it from another host on the LAN.

### The console is left as found

The gates seed `settings.json` (`settings`) and their `set_model`,
`set_sampling` and other `set_*` autopilot ops save test values, and every
gate ends with `quit`. So for any gate or `all`, `validate-console.sh` first
records whether xllama is running, then stops it and saves the user's
`settings.json`, or notes that there was none. On exit (pass, fail or
interrupt) it stops the app and puts that file back, or deletes the gates'
copy, then relaunches the app if it was running before, so a LAN API client
gets the server back. Gates inside `all` still see each other's settings, as
before; only the end state changes. A backup it cannot read stops the run
before any gate. A restore that fails fails the run and keeps the copy in the
retained recovery directory and says how to put it back. `cleanup` does
not touch settings and does not relaunch.

### When a gate fails, look at the screen

Verdicts come from grepping `xllama.log`, which cannot describe a failure that
never reached the log — the app dying at launch behind a system dialog being the
case that cost the most time (`dml-metacommands-runbook.md`). So every run keeps
the last two Device Portal screenshots, and a failing gate writes them out:

```text
  Screenshots of the failing run: /tmp/xllama-gate-shots/longchat-*.png
```

`-1.png` is the later frame. What they are worth depends on how the gate failed,
and the first console run of this feature corrected the original claim:

- **autopilot `error:`** — `ApRun` writes its marker _without_ exiting, so the
  app is still on screen showing the broken state. This is what the frames are
  for, and they deliver it.
- **timeout** — the app is alive and most likely stuck. Same.
- **marker `ok`, log grep rejects** — every gate script ends with `quit`, and
  that path does exit. Keeping two frames was meant to cover this; measured, it
  often does not. Polling is every 10 s and a gate can finish in ~20 s, so both
  frames can land after the app is gone — observed, both showing Dev Home. **A
  Dev Home frame is not a UI fault**; for this class the log is the evidence.

Frames are taken at every poll. That is a list, not a sampling rate, because
sampling less often everywhere would only make the collision rarer while
halving the evidence for the gates that time nothing.

`XLLAMA_GATE_SHOTS=0` disables capture entirely; `XLLAMA_GATE_SHOTS_DIR` chooses
where the frames land.

Run an individual gate while debugging:

```bash
./scripts/validate-console.sh settings
./scripts/validate-console.sh gguf
./scripts/validate-console.sh longchat
./scripts/validate-console.sh kvsnap
./scripts/validate-console.sh genroom
./scripts/validate-api.sh all          # spike + health + auth + backend + discovery + chat + stream + admission + embed + budget + tools + framing + pull + compat
./scripts/validate-api.sh disconnect   # closed stream releases the session (not in all)
./scripts/validate-api.sh compat       # native Ollama routes, num_ctx, keep_alive (not in all)
```

### Ollama residency with the console app

`validate-api.sh compat` checks leases on a session the API loads. The console
app's side needs the pad, on the same build
([Model residency](api-endpoint.md#model-residency-keep_alive-apips)):

1. With the GUI's selected model resident after a GUI turn, `GET /api/ps`
   shows it with `owner` `console` and no `expires_at`. A native request for
   that model with `keep_alive: "10s"` is answered, and `/api/ps` still shows
   no `expires_at`; after 15 s the model is still listed.
2. An empty `/api/generate` for that model with `keep_alive: 0` is HTTP 409
   `{"error":"model is in use by the console app"}`, and `/api/ps` still lists
   it.
3. From a LAN host, load another model (`/api/generate`
   `{"model":"<other>"}`), then the GUI's selected model again with
   `{"model":"<gui-model>","keep_alive":"60s"}`: `/api/ps` shows `owner` `api`
   and `expires_at`. Within the minute, send a GUI turn without changing the
   selection. `/api/ps` then shows `owner` `console` and no `expires_at`, the
   turn did not reload the model (`xllama.log` has no new load), and after the
   minute the model is still resident.

Set
`XLLAMA_EXPECTED_PFN` to refuse a different installed package before any
upload.

## Reduced-SKU smoke (not in `all`)

Research-stripped package: no LAN, no USB, no headless flags. Autopilot remains.
Procedure and restore: `docs/release-readiness.md` §10.

```bash
./scripts/validate-console.sh store
```

Asserts (1) first-run catalogue download of `visionpsy2-490m` or an
already-provisioned line after `install-latest-build.sh --store`, (2) GGUF chat
saved with a title, (3) `set_api` is rejected with `LAN API not available in
Store SKU`.

## Benchmark evidence

Use `scripts/bench-xbox-gguf.sh` and the fixed prompts described in
[`bench/README.md`](../bench/README.md). A comparison row must come from one
atomic CSV record; never combine the best prefill, decode and RAM values from
different runs.

**Preflight — verify the on-device config is pristine.** `--threads` swaps
`models\<name>\genai_config.json` on the device and restores it on exit, but a
crashed or pre-restore-era sweep can leave the swap in place (observed twice: a
t8 residue, and a t4 residue found 2026-07-25). The shipped
`visionpsy2-490m` asset sets `intra_op_num_threads` to 6; any other value, or a
missing key, is drift. Before any measurement session:

```bash
./scripts/deploy.sh fetch-file "$(./scripts/deploy.sh pfn)" genai_config.json \
    /tmp/cfg.json 'models\visionpsy2-490m'
grep -q '"intra_op_num_threads": 6' /tmp/cfg.json || echo "DRIFT: restore the pristine config first"
```

The UI process keeps one GPU engine busy while the app is idle (observed on
1.7.0.1533, #444). Stop the app before an idle check of the console; the
harness starts it again in headless bench mode.

After adding or changing committed evidence:

```bash
python3 scripts/generate-benchmark-summary.py
python3 scripts/generate-benchmark-summary.py --check
```

Record raw CSV/JSONL output under `bench/results/`, update the appropriate
research verdict or changelog entry, and let the generated summary own the
comparison table.

## Troubleshooting

- `./scripts/deploy.sh diagnose-startup` — process state, log and crash dumps.
- `./scripts/deploy.sh get-log` — current `xllama.log`.
- Remove a stale `bench.flag` before UI/autopilot runs. It is uploaded only when
  `install-latest-build.sh --bench` is used.
- Reinstall with a higher package revision for an in-place update; a same-version
  package with different contents is rejected.
- **LAN API unreachable although the log says `api: listening on 0.0.0.0:11434`**
  (#603). TCP connections to 11434 time out, packets dropped rather than
  refused, while Device Portal on 11443 answers. Cause: installing in place a
  package version that is already installed. Reproduced on Series S
  (OS 26100.9662) with 1.9.0.1976 and 1.9.0.1977: one such install was enough,
  whether the app was stopped first or not. Restarting the app does not help.
  Installing a newer revision in place does, and `/health` answers on the
  first launch. The likely mechanism is that re-registering the same version
  does not re-create the inbound rule the OS derives from
  `privateNetworkClientServer`. `deploy.sh` therefore skips a version that is
  already installed (it reads Name and Version from the package's manifest)
  unless given `--force-reinstall`, which reproduces the fault. To recover,
  install any newer revision.
- Detailed Device Portal behavior: [device-portal.md](device-portal.md).

## Release acceptance

A hardware-sensitive change is complete only when the relevant automated gate
passes on the target console and the package version, raw evidence and outcome
are recorded. Do not revive closed historical experiments unless new evidence
changes a documented constraint.

For a release package, also record:

- The D3D12 backend selftest, with the receipt kept outside the default path:
  `./scripts/bench-d3d12-selftest.sh --out <release record>/receipts/d3d12-selftest.csv`.
  The driver replays the receipt through `scripts/verify-d3d12-selftest.py`,
  which requires every case of the default profile exactly once (#673); replay
  a stored receipt with `python3 scripts/verify-d3d12-selftest.py RECEIPT.csv`.
  Profiles and options live in `scripts/verify-d3d12-selftest.py`; the probe
  list is in [bench/README.md](../bench/README.md).
- The package's build provenance: `gh attestation verify` on the exact MSIX, as
  in [install-release.md](install-release.md#4-verify-sha-256).

## Controlled model-writer and KV fallback probes

Run these against the expected CI MSVC package, with the console credentials
loaded and `XLLAMA_EXPECTED_PFN` set to its full package identity. Use a private
output directory: the harness backs up settings, conversations and KV metadata
and restores every tracked original byte before restarting the normal app.

```bash
python scripts/validate-model-writer.py --out /private/writer-proof \
  --model-backup /private/VisionPsy2-490M-q4_k_m-imat.gguf
python scripts/validate-kv-fallback.py --out /private/kv-proof
```

The writer probe verifies independently pinned weight backups before deleting
console weights to force real remote transfers. Both GUI/API ownership directions
must reject the competing writer without changing its files, preserve adapters,
verify downloaded hashes and recover after completion. The reverse trial releases
the GUI selection when streamed API download progress arrives; a transfer that
finishes before admission is inconclusive, not a concurrency PASS. API/API requests
may serialize and both succeed; that result alone does not prove overlap.

The KV probe forces a divergent saved assistant reply and requires the hybrid
fallback's complete prompt count and greedy output to match a fresh cold session.
It also sends native and OpenAI embedding requests while the GUI is generating
and requires their respective 503 error envelopes. A missing overlap fails the
probe; do not reinterpret a sequential 200 response as a busy-path validation.
