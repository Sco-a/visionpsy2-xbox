# UWP Constraints

> **SSOT for UWP/AppContainer constraints** on Xbox One S in Developer Mode
> (numbered §1–§13, with §5b–§5f kept as historical notes on the removed
> DirectML lane). Other docs link to a `§n` here instead of restating these
> limits.

Platform limitations relevant to running local inference in a UWP app on Xbox
in Developer Mode, and how this fork addresses each one. The shipping build is
llama.cpp on the D3D12 ggml backend for GGUF models.

## 1. No POSIX `mmap`

**Problem**: `mmap()` is unavailable in the UWP AppContainer.

**Status**: the `patches/0001` guards disable desktop `_WIN32` mmap, so GGUF
weights are read into the heap. An AppContainer mapping through
`CreateFileMappingFromApp`/`MapViewOfFileFromApp` was measured on 2026-07-14
and gave no benefit, so it is not carried as a patch. Model memory therefore
counts against the process working set; see §7 and `memory_admission.h`.

## 2. Sandboxed Filesystem

**Problem**: UWP apps can read and write their own `LocalFolder`
(`ApplicationData::Current().LocalFolder`) and explicitly granted locations.
Arbitrary path access (for example `C:\Users\...`) is denied.

**Workaround**: the package carries no model weights. It carries the catalogue
manifest at `Package.InstalledPath\models\manifest.json`; models download at
runtime into `LocalState\models\<name>\`. `resolve_model_path` in
`src/bridge/path_utils.cpp` checks `LocalState` first, then an optional
read-only bundled model under `InstalledPath\models`, then the Developer Mode
USB cache (`usb_model_root.txt`, dev SKU only). Device Portal is used for
one-off file transfers during development.

## 3. No `dlopen` / Dynamic Backend Loading

**Problem**: UWP does not allow loading unsigned DLLs at runtime.

**Workaround**: this fork links llama.cpp statically and has no runtime-loaded
inference DLL. The shipping **`unified`** build is llama.cpp only; the
upstream ONNX Runtime GenAI / DirectML NuGet lane was removed from this fork.
Native runtime dependencies (the VC++ CRT) come from the VCLibs framework
dependency and app-local deployment declared in the package. See
[docs/architecture.md](architecture.md).

## 4. No JIT Compilation

**Problem**: UWP blocks `VirtualAlloc` with `PAGE_EXECUTE_*`, preventing
JIT-compiled kernels.

**Impact**: minimal. GGML kernels and the D3D12 compute shaders are
pre-compiled (C/C++ and AOT DXIL). Experimental ggml-jit is not used.

## 5. GPU Access and the App/Game Designation

The process GPU budget is read at runtime with
`IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL)`. An upstream Series S Game
measurement recorded a **3801 MB** budget; treat that as historical context,
not a One S constant. The app also reads its memory ceiling from
`MemoryManager.AppMemoryUsageLimit`: 1024 MB for an App designation and
5120 MB for a Game designation on the tested console.

Dev Home can flip a sideloaded package between **App** and **Game** (tile →
View details → App type). **Game** grants Game OS resources (full GPU access,
more RAM). Check the designation after any package install or upgrade: an
identity or certificate change can reset it to App. The startup log reports
`[resources] ... exclusive_cpus=... logical_cpus=... app_memory_limit_mb=...`.

Measured 2026-11-18 in the UI process, more than 20 seconds after launch (the
headless bench starts and ends inside the launch window, before the system caps
an App's CPU): an App-designated process ran slower than a Game-designated one
for both prefill and decode, with matching outputs. Default CPU chat after the
launch window does not stay near Game speed. Treat Game as the measured path
for performance claims; re-check the designation after every install.

### §5b — Historical note: prompt-length sweep (removed DirectML lane)

The upstream DirectML investigation compared prompt lengths and found no single
clean prompt-length threshold. That lane is removed from this fork and the
routing threshold it motivated no longer exists. The current path selects GPU
layers per model load from the catalogue `gpu_layers` and the
`gguf_gpu_layers.txt` override.

### §5c — Historical note: `max_length` anomaly (removed DirectML lane)

The upstream DirectML work found that its prefill slowdown tracked
`max_length`, not prompt length, and that a controlled experiment on identical
prompts reproduced the band. No such routing or `max_length` budget exists in
this fork; the llama.cpp path bounds generation with `n_predict` and the
session context ceiling.

### §5d — Historical note: DirectML TTFT and KV reuse

DirectML could not reuse a KV cache, so an upstream comparison found the CPU
faster from the second turn onward. This fork removed DirectML; the llama.cpp
GGUF path supports KV reuse (`reuse_kv` / `reset_kv`, snapshot pool and prefix
snapshots), and GPU layer placement is part of the session load rather than a
per-conversation choice.

### §5e — Historical note: DirectML per-process warm-up

The upstream DirectML path paid first-use kernel compilation at load time and
had a load-time warm-up. That lane and its `dml_warmup` session field were
removed from this fork. The app pre-loads a ready session in the background
(`PreloadSessionAsync`) so the first send pays prefill and decode only.

### §5f — CPU threading

The console has 8 Zen 2 cores; a Developer Mode app has about six usable
cores. llama.cpp's explicit thread count is capped at **6** on UWP
(`detect_threads_llama`); 7–8 threads livelock or collapse the ggml spin-wait
thread pool. `n_threads_batch` follows `n_threads` so prefill uses the same
count. `LocalState\gguf_n_threads.txt` overrides the interactive thread count
(absent or `0` keeps auto-detect; no value above 512; a valid value is not
capped at 6), while headless bench uses `bench_threads.txt`.

## 6. Limited Thread Count

**Problem**: Developer Mode apps share CPU resources. The console has 8 Zen 2
cores; typically 6–7 are available.

**Workaround**: `detect_threads()` in `src/bridge/platform.cpp` reads
`hardware_concurrency()` at runtime. The llama.cpp path uses
`detect_threads_llama()` (capped at 6) and applies `n_threads` overrides as
above. `InferenceParams` / `SessionParams` carry explicit thread
counts for the CLI and benches.

## 7. GPU Memory Pool — Detail

**Measured budget**: the process budget comes from
`QueryVideoMemoryInfo(LOCAL).Budget`. An upstream Series S in-app measurement
with the package designated Game recorded **3801 MB** (2026-07-07); the app
reads the current value at runtime rather than hard-coding it.

**Binding limit is the inference working set, not just weights.** A model can
load and still fail on inference when its weights leave too little GPU budget
for the compute/working set. In this fork `memory_admission.h` estimates GGUF
weights, KV and compute buffers against the app memory limit and GPU budget
before loading; the session refuses a load that does not fit and logs the
estimate beside the `ws after model load / after context` lines. The product
keeps one resident session (§ architecture) so two models do not compete for
the same budget.

**The app's own D3D12 device inside the XAML process**: the compositor shares the
GPU; an in-process D3D12 device creates and runs next to it. Headless probes
use a CoreWindow without a XAML compositor (`HeadlessView::Run`). The
upstream DirectML `887A0036` device-creation conflict belonged to that removed
lane and does not apply to the current backend.

**Source note**: `QueryVideoMemoryInfo(LOCAL)` is per-process and available in
the AppContainer. Treat claims about internal Xbox OS partition layout as
third-party documentation unless backed by a Microsoft source.

## 8. AppContainer Filesystem Walk (`weakly_canonical`)

**Problem**: MSVC's `std::filesystem::weakly_canonical` walks path segments
from the root. On the Xbox AppContainer, an intermediate segment such as the
user-profile directory can be inaccessible, producing `ACCESS_DENIED` and an
exception. The `\\?\` long-path prefix bypasses `MAX_PATH` but not the access
check.

**Current impact**: GGUF loading reads model files directly and does not call
`weakly_canonical` on external data. The historical ONNX `.onnx.data` path and
its patched runtime DLLs were removed with the ORT lane. Keep this constraint
in mind for any future path-canonicalisation code in the app sandbox.

## 9. Disk Budget (Developer Mode Partition)

> **Corrected (2026-11-15)**: disk is a binding constraint for models on the
> tested console. `LocalState` is on `Q:`, measured in total at **30 GiB**
> (`[storage] LocalState volume=Q: capacity_mb=30719`) on a console whose Dev
> Home storage allocation was 90 GB. The Dev Home allocation does not size the
> volume models are written to. Every sideloaded app shares `Q:`, so another
> app's data reduces what Pithos.Xbox can download. Device Portal reports
> `DevelopmentFiles` on `D:`.

**Effect on model selection**: a failed download previously left a `.part`
file holding space for the next attempt. The downloader now checks free space
before the first request, reports both numbers, and removes the partial file
after a write error. The catalogue's product model (Q4_K_M plus mmproj) is
about 0.35 GB total.

**Failure mode**: deploy or download fails with `0x80070070`
(ERROR_DISK_FULL) when free space is below the staging requirement. A model
that does not fit the available `LocalState` space cannot be provisioned.

**Source**: repeated `deploy.sh` runs against
`https://<XBOX_IP>:11443/api/devices/file/usage`, and the 2026-11-15
download-space investigation. The size of this volume is not documented by
Microsoft; treat any claim about the internal partition layout as informed
unless backed by a Microsoft source. `broadFileSystemAccess` is documented as
unsupported on Xbox.

For models not distributed through the catalogue, see the USB/Device Portal
provisioning paths in [model-selection.md](model-selection.md),
[device-portal.md](device-portal.md) and `src/bridge/path_utils.cpp`.

## 10. Win32 APIs Available in WINAPI_PARTITION_APP (Xbox Developer Mode)

Reference for APIs that do **not** require a desktop-only guard on Xbox UWP:

| API                                                           | Header   | Notes                          |
| ------------------------------------------------------------- | -------- | ------------------------------ |
| `CreateThread`, `WaitForSingleObject`, `CloseHandle`, `Sleep` | kernel32 | PARTITION_APP since 10.0.14393 |
| `FreeLibrary`                                                 | kernel32 | PARTITION_APP                  |
| `GlobalMemoryStatusEx`                                        | kernel32 | PARTITION_APP since 10.0.15063 |
| `GetModuleFileNameW`                                          | kernel32 | PARTITION_APP                  |
| `SetThreadPriority`, `GetCurrentThread`                       | kernel32 | PARTITION_APP                  |
| SRWLOCK, CONDITION_VARIABLE, Interlocked\*                    | kernel32 | PARTITION_APP                  |
| `QueryPerformanceCounter/Frequency`                           | kernel32 | PARTITION_APP                  |
| `_aligned_malloc` / `_aligned_free`                           | CRT      | Available                      |

APIs that are **desktop-only** and require `#if WINAPI_PARTITION_DESKTOP`
guards: `RegOpenKeyEx`, `RegQueryValueExA`, `SetThreadAffinityMask`,
`SetThreadInformation(ThreadPowerThrottling)`, `<winevt.h>` includes.

### §10b — The Desktop contract is absent, whatever the manifest says

`AppxManifest.xml` declares `Windows.Xbox` and `Windows.Desktop`. That
declaration says which families may install the package; it does not mean the
Desktop API contracts exist at runtime.

Measured on console in Developer Mode by the `[caprec]` probe in `App.cpp`:

```text
[caprec] AppRecordingManager present=0 GraphicsCaptureSession present=1
```

- **`Windows.Media.AppRecording`** — Desktop Extension SDK. Not present on the
  console; the projection compiles but the type cannot be activated.
- **`Windows.Graphics.Capture`** — Universal contract, present. Activation
  viability is not implied by presence.

**Rule**: `ApiInformation::IsTypePresent` is the only reliable statement about
a contract at runtime. A projection, an `SDKReference` in the vcxproj, or a
`TargetDeviceFamily` in the manifest are compile-time or install-time facts and
do not imply the type can be activated.

### §10b.1 — GraphicsCapture presence probe

A structured runtime presence probe lives in `include/xllama/capture_probe.h`
/ `src/bridge/capture_probe.cpp` and is called from `App::OnLaunched` after
`log_app_recording_probe()` and `log_microphone_probe()`. It writes a
`[gcprobe]` line with named fields:

```text
[gcprobe] session_present=1 item_present=1 viable=0
          encoder=0 presence_error=0 duration_us=1234
```

The probe checks `ApiInformation::IsTypePresent` for `GraphicsCaptureSession`
and `GraphicsCaptureItem` and writes a structured summary. It never activates a
session or requests consent, so it cannot alter inference or kill the process.
`capture_metadata` is pure C++ with no WinRT headers and is host-testable.

Presence is necessary but not sufficient; no activation or capture viability is
claimed. No in-process video encoder exists (GraphicsCapture produces CPU
memory frames; encoding to H.264 would need a separate encoder).

### §10b.2 — Native frame-pool capture probe

The opt-in `native-capture.flag` in `LocalState` starts a bounded five-second
capture of the app's XAML visual via
`Direct3D11CaptureFramePool::CreateFreeThreaded` in `uwp/native_capture.cpp`.
It does not block the UI thread and writes `native-capture-result.json` with
frame count, timestamp span, measured fps and elapsed time. This is a
measurement seam; it does not copy surfaces to CPU memory or encode H.264.
The normal screenshot path remains the only published capture path.

For a walkthrough, use standard video tools on a Device Portal screenshot or
capture; any published clip must not support a throughput claim.

### §10c — A second `ContentDialog` kills the process, silently

XAML allows one `ContentDialog` per `XamlRoot`. A second throws, and every
dialog is opened from a `winrt::fire_and_forget` coroutine whose
`unhandled_exception()` terminates the process. The result is a silent exit
with no `xllama.log` line and no `autopilot-done.txt`, indistinguishable from a
hung run from the host side.

The guard is an `std::atomic<bool>` owned by `MainPageController`
(`m_pane_open`), set from the dialog's `Opened` / `Closed` events by
`ApTrackDialog` and checked before opening a pane. A collision now fails with a
readable `error:` in the marker instead of killing the process.

**Rule**: in a `fire_and_forget` that touches XAML, an uncaught throw is a
process kill. Anything that can throw there needs a guard before it or a
`try`/`catch` inside it.

### §10d — Audio capture works under the AppContainer

Measured with the `mic.flag` probe (`run_mic_probe` in
`uwp/inference-bridge.cpp`, driven by `scripts/probe-mic.sh`) on Developer Mode
package 1.5.4.897 with `<DeviceCapability Name="microphone"/>` in
`AppxManifest.xml`:

```text
[mic] AudioGraph present=1 MediaCapture present=1
graph_status       = Success          (48000 Hz, 2 ch)
input_node_status  = DeviceNotAvailable
samples            = 0
```

- The `microphone` capability is accepted at install.
- `AudioGraph::CreateAsync` succeeds under AppContainer with
  `AudioRenderCategory::Speech` and reports 48 kHz stereo.
- `AccessDenied` did not fire. `DeviceNotAvailable` meant no capture device was
  attached to the console at the time; it is a statement about the room, not
  about the sandbox.

**Result 2026-09-30: PASS.** With a headset connected, the same probe (CI
package 1.6.0.1072) returned `graph_status = Success`,
`input_node_status = Success`, 287040 samples in 3 s at 48 kHz stereo, RMS
0.0191 (bar 1e-3) and peak 0.297. An AppContainer app in Developer Mode can
capture audio.

The probe carries both status names because a boolean result would have
confused "the platform refused" with "no device was available"; the harness
prints `NOT A VERDICT` for `DeviceNotAvailable`.

### §10e — B is the shell's exit, not an app key

On Xbox the gamepad **B** button is routed as a back request through
`SystemNavigationManager::GetForCurrentView().BackRequested`. If no handler sets
`Handled(true)`, the shell suspends the app to Home.

`MainPage.cpp` marks every `BackRequested` handled and branches inside: cancel
if running, otherwise no-op. Leaving the app stays on the Xbox (Guide) button.
The cancel decision is policy over two booleans in
`include/xllama/cancel_policy.h`, tested on the host
(`tests/test_cancel_policy.cpp`). The `Handled(true)` wiring has no automated
test: the regression was the shell suspending the app, which nothing in-process
can raise. Do not add an autopilot `back` op that only calls `OnCancelClick`
directly; verify the physical press in the release runbook.

`ContentDialog` consumes B first, closing the open dialog before the event
reaches `BackRequested`. An App-designated build may revisit this policy.

## 11. GPU Verification

PIX for Xbox is GDK tooling not available for Developer Mode UWP. GPU state is
verified with:

- **`QueryVideoMemoryInfo(LOCAL)`** (`gpu_mem_info()` in
  `src/bridge/platform.cpp`): per-process `CurrentUsage` and `Budget`, logged
  before/after load and available as bench CSV columns `gpu_mem_mb` and
  `gpu_budget_mb`.
- **platform probes**: `gpubw.flag`, `gpugemv.flag`, `gpustep.flag` and
  `d3d12be.flag` exercise the D3D12 path and serialize CSV results.
- **`LocalState\d3d12be-result.csv`** (with `.done` marker) for the D3D12
  self-test output, and `xllama.log` for backend dispatch diagnostics.

D3D12 debug layer is not viable in Developer Mode UWP. Headless probes run in
a CoreWindow without the XAML compositor; in-process probes run next to it.

## 12. DirectML int4 Decode (removed lane)

Historical record: the upstream ONNX Runtime GenAI DirectML lane ran int4
decode through a non-fused `DML_DEQUANTIZE` + `DML_GEMM` path, which
materialised fp16 weights and was slower than CPU int4 decode; a fused low-bit
GPU GEMM was not available in DirectML 1.15.x. This fork removed the ORT /
DirectML lane entirely and ships llama.cpp on D3D12 only. No DirectML
configuration is part of the current product.

## 13. Training and Adapters

The training pillar was removed from this product; the app has no training
engine, and runtime LoRA adapter loading was removed with it. The catalogue
schema no longer carries adapter fields. Historical platform notes stay in git
history and in the upstream xllama repository.
