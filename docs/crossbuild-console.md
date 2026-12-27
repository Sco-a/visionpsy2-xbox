# Building and deploying Pithos.Xbox onto the console

Two source paths: a **Windows host** with the UWP workload (shipping and
measurement path), and a **Linux crossbuild** using uwp-crossbuild + openappx
(no Windows VM). Companion notes: [uwp-constraints.md](uwp-constraints.md),
[windows-dev-vm.md](windows-dev-vm.md).

## Windows host (MSVC)

This is the shipping and measurement path. It needs a Windows host with the
UWP workload (SDK 22621). Setup: [windows-dev-vm.md](windows-dev-vm.md).

```powershell
git submodule update --init --recursive
bash scripts/apply-llama-patches.sh
.\scripts\build-uwp.ps1 -Configuration Release -Platform x64 -Backend unified
```

Sideload the resulting MSIX with `scripts/deploy.sh` (command-line path in
[install-release.md](install-release.md#install-from-the-command-line)).

## Cross-building from Linux

End-to-end path using **uwp-crossbuild** + **openappx** (no Windows VM). The
CI MSVC package remains the product and measurement path.

### One-page launch decision

| Goal                         | Path                                                    | Status                                                                                                                        |
| ---------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Ship / measure product tok/s | CI MSVC `build-uwp` → `xllama-appx` → deploy            | Shipping path; see [install-release.md](install-release.md)                                                                   |
| Compile + package from Linux | `scripts/crossbuild-uwp.sh` with uwp-crossbuild ≥ 0.5.4 | Launches (observed 2026-08-08: window activated, GGUF model loaded); first-boot provisioning and long uptime are not measured |

## Prerequisites

- `uwp-crossbuild` ≥ **0.5.4** installed or a checkout with `scripts/` on
  `PATH`. 0.5.4 compiles against one SDK version with that SDK's own UCRT,
  honours per-source `ClCompile` metadata (`ggml_d3d12.cpp`'s include path),
  and the 0.5.1 ntdll reroutes remain the launch condition. Earlier versions
  stop in `llama.cpp/common/common.cpp` (`_putenv_s`) or in
  `ggml_d3d12.cpp`.
- `openappx` ≥ 0.6.3 (`pipx install 'openappx>=0.6.3'`).
- xwin splat at the SDK the projects target (10.0.22621), then
  `fetch-sdk.sh`, `fetch-vclibs.sh` and `gen-msvcprt-app-static.sh`: see the
  uwp-crossbuild README.

  ```bash
  xwin --accept-license --arch x86_64 --sdk-version 10.0.22621 \
    --cache-dir ~/.cache/uwp-crossbuild/xwin-download \
    splat --output ~/.cache/uwp-crossbuild/xwin
  ```

- Device credentials: `~/.config/xllama/xbox-env` and/or
  `~/.config/uwp-crossbuild/device-env`.
- Signing: PFX whose subject equals `Identity/@Publisher` in
  `uwp/AppxManifest.xml` (`CN=xllama-dev` for the dev identity).

## Build from Linux (uwp-crossbuild)

```bash
# From the repository root, with uwp-crossbuild on PATH (or UWP_CROSSBUILD_ROOT
# pointing at its checkout):
scripts/crossbuild-uwp.sh --out /tmp/xllama-layout --backend unified

# Fail closed on AppContainer-forbidden imports before pack/deploy
uwp-pe-import-audit /tmp/xllama-layout/xllama.exe
```

`scripts/crossbuild-uwp.sh` is the entry point; do not call `build-project`
directly. It applies the llama.cpp patches, pins C++/WinRT to
`packages.config`, writes `uwp/generated/ggml-version.h` and
`build-info.cpp` (the two actions `uwp/generated-sources.targets` runs under
MSBuild, which uwp-crossbuild lists and does not evaluate), sets
`UWP_STORE_CRT=1` when possible, and runs `build-project`. The linked libs are
llama.cpp only; this fork ships no ORT/DirectML DLLs or patched vendor runtime
DLLs. `build-project` and `uwp-pe-import-audit` come from the uwp-crossbuild
tooling tree, not from this repository.

For the `/MD` Store-CRT layout:

```bash
export UWP_STORE_CRT=1   # requires fetch-vclibs.sh + msvcprt_app_static
# AppxManifest declares PackageDependency Microsoft.VCLibs.140.00.
```

Never mix an MT `libcpmt` archive into a `/MD` build, and never package Wine
desktop CRT DLLs as a product path.

## Pack, sign, deploy

```bash
# Bump Version if an equal-or-higher package is already installed
# (edit layout AppxManifest Identity/@Version)

openappx pack --root /tmp/xllama-layout --out /tmp/xllama.msix
openappx sign --package /tmp/xllama.msix --pfx ~/.config/uwp-crossbuild/dev.pfx
# or mint: openappx sign --make-test-cert 'CN=xllama-dev' --cert-out /tmp/xllama-dev-cert

source ~/.config/xllama/xbox-env
openappx deploy --device "https://${XBOX_IP}:${XBOX_PORT}" \
  --user "$XBOX_USER" --password "$XBOX_PASS" --insecure \
  --install-cert /tmp/xllama-dev-cert.cer   # once per cert
openappx deploy --device "https://${XBOX_IP}:${XBOX_PORT}" \
  --user "$XBOX_USER" --password "$XBOX_PASS" --insecure \
  --package /tmp/xllama.msix
```

> `openappx` takes credentials as flags, which are visible in `ps`; run it
> in a trusted shell. The signed package itself needs no password.

## Known toolchain constraints

| Issue                                   | Symptom                              | Fix / status                                                                                 |
| --------------------------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------- |
| VCLibs not declared                     | install OK, launch `0x80070002`      | `PackageDependency Microsoft.VCLibs.140.00` in `AppxManifest.xml`                            |
| Store `/MD` + desktop CRT               | launch fail (desktop `VCRUNTIME140`) | `UWP_STORE_CRT=1` + `fetch-vclibs` `*_app` libs                                              |
| Store `/MD` + raw `libcpmt`             | LLD `FAILIFMISMATCH` RuntimeLibrary  | never mix an MT archive into `/MD`                                                           |
| Forbidden imports (registry / affinity) | `0x8027025b` after install           | apply llama.cpp patches + uwp-crossbuild `pe-import-audit`                                   |
| Product launch                          | —                                    | CI MSVC for shipping/measurement; crossbuild launch observed 2026-08-08 (≥ 0.5.1, GGUF path) |

### Pre-deploy import audit (uwp-crossbuild)

```bash
# After crossbuild-uwp.sh produces a layout (tool from uwp-crossbuild ≥ 0.5.0):
uwp-pe-import-audit /tmp/xllama-layout/xllama.exe
# Fail closed on RegOpenKey* / SetThreadAffinityMask / desktop CRT DLLs.
```
