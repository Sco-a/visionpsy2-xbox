# Release readiness

Status of the packaging, catalogue and Store-SKU path for Pithos.Xbox. Product
intent is in [positioning.md](positioning.md); installation steps are in
[install-release.md](install-release.md); platform limits are in
[uwp-constraints.md](uwp-constraints.md); the catalogue is defined by
`models.tsv` and `uwp/models/manifest.json`.

## Current state

The supported package is **`Pithos.Xbox`** (manifest version `1.12.1.0`,
revision stamped by CI) for the Xbox One S in Developer Mode. Packages are
published only as `build-uwp` workflow artifacts; there is no GitHub Release or
Microsoft Store publication for this repository. The package is test-signed
with `CN=xllama-dev`.

There are two build lanes:

| Lane                           | Identity                                                | Distribution                                                          | Surfaces                                                                                                         |
| ------------------------------ | ------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Developer Mode (dev SKU)       | `Pithos.Xbox`                                           | `xllama-appx` workflow artifact on `main`                             | Full app: chat, vision, optional LAN API, headless flags, USB model path, microphone capability                  |
| Store SKU (`XLLAMA_STORE_SKU`) | `GianlucaMazza.xllama` (frozen upstream Store identity) | Compile-only PR artifact; signed package only via `workflow_dispatch` | `internetClient` only; LAN API, headless flags, USB model path and microphone declaration compiled out or absent |

The Store SKU is not published. Its manifest is kept frozen to the upstream
identity and the signed-catalogue path is fail-closed: the Store build refuses
a missing or invalid signature envelope and rejects any download entry without
a SHA-256 pin. The dev SKU accepts the unsigned `models.tsv` catalogue; a
catalogue signature, when present, is still verified.

## Catalogue and licences

The downloadable catalogue holds one product model, with a second row for its
vision projector:

| Catalogue id             | Model                                 | Licence    | Source                                                                        |
| ------------------------ | ------------------------------------- | ---------- | ----------------------------------------------------------------------------- |
| `visionpsy2-490m`        | VisionPsy2-490M Q4_K_M main model     | Apache-2.0 | [qvac/VisionPsy2-490M-GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF) |
| `visionpsy2-490m.mmproj` | VisionPsy2-490M Q8_0 vision projector | Apache-2.0 | same HF repository                                                            |

Both rows are pinned by SHA-256 in `models.tsv` and downloaded at runtime. No
model file is bundled in the MSIX; a CI gate fails the build if one appears.
The legacy model lanes and their catalogue rows were removed.

## Platform and resource gate

- The shipping performance path requires the **Game** designation in Dev Home
  (`uwp-constraints.md` §5). Check the designation after every install or
  upgrade; a package reinstall can reset it to App.
- App memory limits and GPU budgets are read at runtime; do not quote Game
  figures as App figures.
- There is one resident model session shared by the GUI and LAN API.

## First-run and reporting surfaces

- First-run disclosure (`LocalState\disclaimer.accepted`) states that inference
  is local, output can be inaccurate or inappropriate, model downloads are the
  only outbound traffic the user starts, and the project is not affiliated with
  Microsoft.
- Settings includes **Report inappropriate generated content**, which opens
  the repository issue form (<https://github.com/Sco-a/visionpsy2-xbox/issues/new>).
- Privacy source of record: [privacy.md](privacy.md).
- Support and security reports use GitHub Issues and private vulnerability
  reporting; see [SECURITY.md](../SECURITY.md).

## Age and generative-AI notes

Pithos.Xbox can generate open-ended text from text and images. It is not
directed at children and carries no content filter or sign-in gate. An age
questionnaire, if required by a distribution channel, should treat it as a
generative-AI product (not "Everyone"), with device-local data and no accounts.

Interactive elements:

| Topic                           | Answer                                                            |
| ------------------------------- | ----------------------------------------------------------------- |
| Users interact with the product | Yes: gamepad chat and Settings                                    |
| Users interact with each other  | No: local only, no accounts or Xbox network                       |
| Users share location            | No location API                                                   |
| Digital goods / IAP             | No                                                                |
| Personal info collected         | No, beyond device-local storage; see [privacy.md](privacy.md)     |
| Unrestricted internet           | Partial: `internetClient` for model downloads and the report link |
| User-generated content online   | No: output stays on the device                                    |
| Live generative AI              | Yes: local vision-language model responds to prompts              |

App assets (UI, icons, screenshots) contain no violence, sexual content,
profanity, substances or gambling. Generated output is unconstrained; do not
claim a content filter that the app does not ship.

## Packaging checklist

- [x] Package identity `Pithos.Xbox`; CI stamps the revision from the workflow
      run number.
- [x] No model file in the MSIX; CI gates against bundled model files.
- [x] `build-uwp` workflow builds the shipping `xllama-appx` artifact on
      `windows-2022`; `main` runs are attested.
- [x] Store SKU compiles on PRs (`store-compile`); the signed
      `xllama-appx-store` artifact is produced only by dispatch with
      `store_sku=true` and the signing secret.
- [x] Store SKU catalogue signature and SHA-256 pins fail closed.
- [x] Privacy source of record and in-app report link point to this repository.
- [x] Store screenshots exist under [`screenshots/store/`](screenshots/store/);
      they contain no personal data, but predate the VisionPsy2-490M UI and
      still show retired models and lanes. Recapture them from the current
      package before Store publication.
- [ ] Store publication, a Partner Center reservation and a final age
      questionnaire are not done; Store SKU remains a compile/dispatch path.

## Store SKU build and smoke

From Linux:

```bash
gh workflow run build-uwp.yml -f store_sku=true --ref "$(git branch --show-current)"
gh run watch
gh run download <run-id> -n xllama-appx-store
```

Local Windows build:

```powershell
.\scripts\build-uwp.ps1 -Configuration Release -Platform x64 -Backend unified -StoreSku
```

The Store job requires `XLLAMA_CATALOGUE_PRIVATE_KEY` as a repository secret;
without it the job fails closed. The manifest swaps to
`uwp/AppxManifest.store.xml` (`internetClient` only) and compiles with
`XLLAMA_STORE_SKU`.

Store smoke on a developer console (not part of `validate-console.sh all`):

```bash
source ~/.config/xllama/xbox-env
./scripts/install-latest-build.sh main --store
./scripts/validate-console.sh store
./scripts/install-latest-build.sh main --provision   # restore Dev SKU
```

`--bench` is rejected in the Store SKU. Do not leave the Store SKU installed
on a console used for Developer Mode validation.
