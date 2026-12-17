# Install a release build on Xbox One S

Install a CI MSVC package on an Xbox in Developer Mode. This fork
targets the Xbox One S.
This fork does not publish app packages to GitHub Releases. Download the
`xllama-appx` artifact from the latest successful `build-uwp` workflow run
on `main` (Actions tab). Research tags (`research-v*`) carry the paper
package, not an app MSIX.

Two install paths: Device Portal in a browser (no repo checkout, no
credentials file), or the command-line `deploy.sh` path below.

For building from source see
[crossbuild-console.md](./crossbuild-console.md); for Developer Mode
activation and Device Portal basics see
[device-portal.md](./device-portal.md).

## Install from a workflow artifact in the browser

These Device Portal steps follow Microsoft's documentation and have not yet
been walked end to end on a console. If something does not match, please
[open an issue](https://github.com/Sco-a/visionpsy2-xbox/issues).

This path uses the console's Device Portal in a browser and the
`xllama-appx` artifact from a successful `build-uwp` workflow run.
It does not need a clone of this repository or
`~/.config/xllama/xbox-env`.

The artifact contains these files:

| Asset                             | What it is                                                                                                                                               |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `xllama_*_x64.msix`               | The app package (about 5 MB, no model inside). The last part of the version number is the CI run stamp and changes with each run.                        |
| `xllama-test.cer`                 | The test signing certificate. The command-line path installs it before the MSIX; whether the browser install needs it has not been checked on a console. |
| `Microsoft.VCLibs.x64.14.00.appx` | Visual C++ runtime. **Required** — the MSIX declares `PackageDependency` `Microsoft.VCLibs.140.00`. Ships in the same artifact.                          |

Read the real MSIX name off the artifact you downloaded.

### 1. Enable Developer Mode

Xbox Developer Mode is a Microsoft program. You activate it with **your own**
Partner Center app developer account. xllama does not provide one.

Follow Microsoft's
[Xbox Developer Mode activation](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/devkit-activation):
install Microsoft's Developer Mode activation app from the Microsoft Store (see the linked page), note the activation
code, enter it in Partner Center, then switch the console to Developer Mode.

### 2. Open Device Portal in a browser

In Developer Mode, open Dev Home → **Home** → **Remote Access Settings**,
check **Enable Xbox Device Portal**, and under **Authentication** choose
**Set username and password**. Steps: [device-portal.md](./device-portal.md)
and Microsoft's
[Device Portal for Xbox](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/device-portal-xbox).

Open the URL Dev Home lists under **Remote Access** (it has the form
`https://<console-ip>:11443`). Accept the console's self-signed TLS
certificate on first visit, then sign in with those Device Portal credentials.
The IP is on the Dev Home screen, or under **Settings → Network → Advanced
settings**.

### 3. Download the workflow artifact

On the [build-uwp workflow page](https://github.com/Sco-a/visionpsy2-xbox/actions/workflows/build-uwp.yml),
open the latest successful run on `main` and download its `xllama-appx`
artifact (Actions UI), or with the GitHub CLI:

```bash
gh run download --repo Sco-a/visionpsy2-xbox --name xllama-appx --dir ./xllama-build
```

Inside the download, the MSIX sits under
`AppPackages\<package>\..._Test\`; take the `.msix`, the sibling
`xllama-test.cer`, and the VCLibs `.appx` from the artifact when present.

### 4. Verify the package

This is the one step that uses a terminal. Workflow artifacts carry no
published `SHA256SUMS` in this fork; record the digest of what you
downloaded so a later copy can be compared:

```bash
sha256sum xllama_*_x64.msix   # shasum -a 256 on macOS
```

For the `xllama-appx` artifact of a `main` run, the workflow also records a
build attestation. Verify the MSIX against the run's commit
(`--source-digest` is the run's `headSha`):

```bash
gh attestation verify "$msix" --repo Sco-a/visionpsy2-xbox \
  --signer-workflow Sco-a/visionpsy2-xbox/.github/workflows/build-uwp.yml \
  --source-ref refs/heads/main --source-digest "$source_sha"
```

Set `msix` to the local package path and `source_sha` to that full commit
before running the command. This verifies the build identity and package
digest. A missing attestation (dev-branch builds have none) leaves build
provenance unverified. The attestation only covers the unified MSIX and
only the exact bytes that main run uploaded: a package rebuilt or
re-signed elsewhere does not verify. Each push to `main` has its own build
and attestation run, so another push cannot supersede it.

### 5. Install via Device Portal

Microsoft's
[Device Portal for Xbox](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/device-portal-xbox)
says only that **Home** lists installed packages under **My games & apps**;
it does not document the install dialog. The
[Windows Device Portal overview](https://learn.microsoft.com/en-us/windows/uwp/debug-test-perf/device-portal#install-sideload-an-app)
documents the desktop sideload dialog (app package, certificate file,
optional and framework packages). The Xbox dialog has not been checked
against it on a console.

On **Home**, use the control under **My games & apps** that adds a package,
then select:

1. **App**: the `xllama_*_x64.msix` you verified.
2. **Framework dependency**: `Microsoft.VCLibs.x64.14.00.appx`, when the
   dialog asks for dependency or framework packages.
3. **Certificate**: `xllama-test.cer`, if the dialog has a certificate
   field. The command-line path installs this certificate before the app
   (`./scripts/deploy.sh install-cert xllama-test.cer`). Whether the browser
   install needs it has not been checked; if the install is refused as
   untrusted, use [Install from the command line](#install-from-the-command-line).

Then start the install.

### 6. Launch

Launch xllama from Dev Home. What happens on first launch is in [First launch](#first-launch).

A higher version with the same identity installs over the old one and
**preserves** LocalState. This repository builds the identity `Pithos.Xbox`
(the VisionPsy2 product); the Ministral-focused build of the same codebase
uses `Pithos.Xllama`, and the xllama releases it grew from used
`GianlucaMazza.xllama`. Each identity is a different app for Windows, so
moving between them starts with an empty LocalState (models must be
downloaded or provisioned again). Device Portal refuses a same-version
install with different contents. After install,
check **App type** in Dev Home (tile → View details): the measured figures
assume the **Game** designation (`uwp-constraints.md §5`).

## Install from the command line

### Prerequisites

- Xbox in **Developer Mode** with the Device Portal enabled (note IP + credentials).
- A credentials file, e.g. `~/.config/xllama/xbox-env`:

  ```bash
  export XBOX_IP=192.168.1.x
  export XBOX_USER=...
  export XBOX_PASS=...
  ```

- Internet access on the console (first launch downloads the default model).

### 1. Download the workflow artifact

From the latest successful `build-uwp` run on `main` (see "Use a specific CI
MSVC package" below for pinning a run):

- `xllama_X.Y.Z.REV_x64.msix` — the app (about 5 MB, no model inside). The
  fourth component `REV` is the CI run stamp and differs per run; local
  builds keep `.0`. Read the real name off the artifact you downloaded.
- `xllama-test.cer` — the signing test certificate
- `Microsoft.VCLibs.x64.14.00.appx` — runtime dependency, in the same artifact

#### Use a specific CI MSVC package

Main CI packages can include changes not yet attached to a release tag. Inspect
the selected run's exact `headSha` and successful status before downloading:

```bash
# Example: verified 2026-09-28 run; choose the run for your target commit.
XLLAMA_RUN_ID=36422945110
gh run view "$XLLAMA_RUN_ID" --repo Sco-a/visionpsy2-xbox --json headSha,conclusion
gh run download "$XLLAMA_RUN_ID" --repo Sco-a/visionpsy2-xbox \
  --name xllama-appx --dir "/tmp/xllama-ci-${XLLAMA_RUN_ID}"
# Locate the one MSIX under AppPackages, then use deploy.sh as in §2.
```

The unified `xllama-appx` artifact is the shipping/measurement path; see
[crossbuild-console.md](crossbuild-console.md). A higher revision with the same
identity updates in place and preserves LocalState. Verify `deploy.sh pfn` and
the running process package after install; WDP can briefly retain an older
registration alongside the updated package.

`install-latest-build.sh` performs a **fresh install**: it uninstalls registered
versions first and wipes their LocalState. Use it with backups/re-provisioning
when a fresh installation is intended. For profile-preserving updates, download
the chosen artifact and pass its MSIX directly to `deploy.sh`.

### 2. Install the certificate, dependency, and app

```bash
source ~/.config/xllama/xbox-env

# Trust cert (deploy.sh also auto-installs a .cer found next to the .msix)
./scripts/deploy.sh install-cert xllama-test.cer

# VCLibs dependency: install once via the Device Portal UI
#   https://<XBOX_IP>:11443 → My games & apps → Install → Microsoft.VCLibs.x64.14.00.appx
# (or add it as a dependency in the same WDP install dialog as the MSIX)

# App — derive the name from what you downloaded rather than typing a
# revision. The fourth component is a CI run stamp, so hard-coding one here
# would be wrong for every release but the one it was written for.
MSIX=$(ls -1 xllama_*_x64.msix | head -1)
./scripts/deploy.sh "$MSIX"
```

Notes:

- **Upgrades within the same identity**: a higher version installs over the
  old one and **preserves** LocalState (models, settings, history). WDP
  refuses a same-version install with different contents.
- **Any 1.5.x → 1.5.y is a normal in-place update**: same identity, LocalState
  (models, settings, history, KV snapshots) is preserved.
- ⚠️ **Upgrading from ≤1.4.x to 1.5.x is NOT an in-place update.** 1.5.0.0
  changed the package identity (`VenereLabs.xllama` → `GianlucaMazza.xllama`):
  it installs as a **new app**, and the old app's LocalState — downloaded
  models, chat history, settings, training output — does **not** carry over.
  Migration steps:
  1. Install 1.5.0.0 (this section) — the old app can stay during the switch.
  2. **Launch the new app once** (`./scripts/deploy.sh start-app`) — its
     LocalState does not exist until first launch, and model provisioning
     fails without it (`"File move failed"`).
  3. Re-provision models: in-app download, or
     `./scripts/provision-models.sh --all-test` from a host.
  4. When the new app works, uninstall the old `VenereLabs.xllama` package
     (Dev Home, or WDP `DELETE /api/app/packagemanager/package`).
- After (re)installs, check the **App type** in Dev Home (tile → View details):
  the measured performance figures assume the **Game** designation
  (`uwp-constraints.md §5`).

## First launch

Launch Pithos from Dev Home (or `./scripts/deploy.sh start-app`). The app
downloads the default chat model with a progress bar, then opens the chat.
On all builds that default is
**VisionPsy2-490M Q4_K_M** (~0.24 GB, plus a ~0.11 GB vision projector). See
[using-the-app.md](./using-the-app.md) from here.

For image generation: not available in this build (no diffusion backend);
the product accepts image input through the vision projector, it does not
generate images. The Image dialog says so and downloads nothing.

## Troubleshooting

Known issues:

- **No MSIX on the release you opened.** `research-v*` tags are research
  packages. Select an app tag (`v*`) on the [releases page](https://github.com/Sco-a/visionpsy2-xbox/releases).
- **Browser warns about the Device Portal certificate.** Expected. The
  console presents a self-signed TLS certificate; accept it on first visit
  ([device-portal.md](./device-portal.md)).
- **MSIX install is refused or the package is not trusted.** The console
  may need to trust `xllama-test.cer` first. The command-line path does
  this with `./scripts/deploy.sh install-cert xllama-test.cer`
  ([device-portal.md](./device-portal.md)).
- **Install or first-launch model download fails with `0x80070070` (disk
  full).** On Series S the Developer Mode partition had about 2.2–2.5 GB
  free after activation — remove unused models from LocalState, or raise
  the Developer Mode allocation (up to 90 GB, `uwp-constraints.md §9`).
- **Same-version install rejected.** Device Portal refuses a same-version
  package with different contents. Use a higher revision for an in-place
  update ([console-validation-runbook.md](./console-validation-runbook.md)).
- **Device Portal times out.** Device Portal can't reach a console while a
  game is running. Go back to Dev Home and try again
  ([device-portal.md](./device-portal.md), lifecycle gotchas).
- **Provisioning fails with `"File move failed"`.** LocalState does not
  exist until the app has launched once after a clean install
  ([device-portal.md](./device-portal.md)).
- **Coming from 1.4.x or earlier.** 1.5.0.0 changed the package identity
  (`VenereLabs.xllama` → `GianlucaMazza.xllama`). It installs as a new app;
  the old LocalState does not carry over. See the command-line notes above.
- **Measured tok/s look low.** Check **App type** in Dev Home (tile → View
  details). The published figures assume the **Game** designation
  (`uwp-constraints.md §5`).
  - With the **App** designation the speed is normal only for the first few
    seconds after launch. On a Series X the system then caps the app's CPU,
    and text generation drops to about 40 % of the Game speed. With
    `lfm25-350m` the drop starts about ten seconds after launch (about
    61 tok/s) and settles at about 38 tok/s after 20 seconds, against about
    100 tok/s with Game
    ([#457](https://github.com/gianlucamazza/xllama/issues/457)). A quick
    test right after launch therefore does not show the problem.
  - A lower thread count does not help in that state; it is slower at every
    step down from six (#457).
  - From package 1.7.0.1587, the `[resources]` line in `xllama.log` shows
    which allotment the app got: `app_memory_limit_mb=1024` is App, `5120`
    is Game. The v1.7.0.0 release (package 1.7.0.1495) does not log it.
  - The designation can reset to **App** after an install, so check
    **App type** again after each one:
    - An uninstall and reinstall can reset it. A build with a lower version
      cannot install over the current one and needs that uninstall. The
      uninstall deletes LocalState: downloaded models (`models\`),
      `settings.json` and saved conversations (`chats\`). Copy what you want
      to keep first (`./scripts/deploy.sh fetch-file`).
    - An in-place upgrade to a higher version signed with another test
      certificate (two CI packages, 1.7.0.1614 to 1.7.0.1626, on a Series X)
      kept LocalState but reset the designation to **App**.
- **Startup / logs (command-line host).** `./scripts/deploy.sh diagnose-startup`
  prints the process state, the app log, and any crash dumps.
  `./scripts/deploy.sh get-log` reads `xllama.log`; individual files:
  `./scripts/deploy.sh fetch-file "$(./scripts/deploy.sh pfn)" <name> <local-out>`.
