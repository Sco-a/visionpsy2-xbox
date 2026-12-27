# Privacy policy

**Last updated:** 2026-12-27

**Applies to:** the `Pithos.Xbox` UWP application (VisionPsy2-490M), installed
on an Xbox One S in Developer Mode. The Store SKU is not published.

**Maintained by:** the VisionPsy2 contributors
([`Sco-a/visionpsy2-xbox`](https://github.com/Sco-a/visionpsy2-xbox)).

This document is written for end users. It is not legal advice.

## Summary

Pithos.Xbox is a local chat and vision application. Inference runs on the
console. There is no account system, no analytics and no crash-reporting
service built into the app.

## What stays on the device

Unless you choose otherwise, the following remain in the app sandbox
(`LocalState` and related AppContainer storage):

- Downloaded model weights and vision projector files
- Chat history, saved conversations and settings
- App logs (`xllama.log`) written for debugging
- Optional LocalState knobs and conversation KV snapshots

The VisionPsy2 contributors do not receive these files automatically.

## What leaves the device

Outbound network use is limited to:

1. **Model catalogue downloads you start** (or that first launch starts for
   the default chat model). The catalogue entry points to
   [`qvac/VisionPsy2-490M-GGUF`](https://huggingface.co/qvac/VisionPsy2-490M-GGUF)
   on Hugging Face; catalogue metadata is in `models.tsv` and
   `uwp/models/manifest.json`.
2. **The optional LAN HTTP API** speaks only on your local network when you
   enable it in Settings. It is off by default. Without
   `LocalState\api-key.txt`, the endpoint is unauthenticated; with that file
   present, API routes require `Authorization: Bearer <key>`. Enable it only on
   a network you trust.

Catalogue downloads are staged in `LocalState` and verified with the SHA-256
pins in `models.tsv` before promotion. A local model is not permission to
execute tools, shell commands, arbitrary filesystem operations or arbitrary
network requests; tool schemas are returned as text proposals only.

The app does not upload chats, prompts or attached images to the maintainers
or to a cloud inference backend.

## Third parties

When models download from Hugging Face, that service processes the download
request under its own privacy policy (IP address, user agent and similar
request data). The VisionPsy2 project does not control that processing.

Runtime components such as llama.cpp run locally and do not contact the
network through Pithos.Xbox.

## Children

Pithos.Xbox can generate open-ended text from text and images. It is not
directed at children. Parents should not treat the app as a supervised
children's product.

## Your choices

- Do not download models you do not want stored on the console.
- Clear app data or uninstall the app to remove `LocalState`, including chat
  history and models.
- Do not enable the LAN API on untrusted networks; set
  `LocalState\api-key.txt` when you need authentication.
- Report inappropriate generated content through the repository issue
  templates.

## Changes

Material changes to this policy will be reflected in this file and in the app
version notes (`CHANGELOG.md`). The "Last updated" date will change.

## Contact

- GitHub Issues:
  [Sco-a/visionpsy2-xbox/issues](https://github.com/Sco-a/visionpsy2-xbox/issues)
- Security reports: use GitHub private vulnerability reporting at
  <https://github.com/Sco-a/visionpsy2-xbox/security/advisories/new>
