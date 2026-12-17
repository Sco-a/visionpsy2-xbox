# Security Policy

## Supported versions

The VisionPsy2 Xbox app moves fast and only the latest release receives security fixes.

| Version        | Supported |
| -------------- | --------- |
| latest release | ✅        |
| older tags     | ❌        |

## Reporting a vulnerability

Use GitHub's **private vulnerability reporting**:
<https://github.com/Sco-a/visionpsy2-xbox/security/advisories/new>

Please do not open public issues for suspected vulnerabilities.

Include: affected version/commit, build target (UWP/x64 or Linux), reproduction
steps or PoC, and expected vs actual behaviour.

## Scope

In scope:

- The LAN HTTP endpoint (`SessionHub` surface): request parsing, auth-less
  exposure defaults, path traversal via persisted state files
- MSIX packaging / AppContainer sandbox escapes reachable from app content
- Model-loading paths (GGUF / ONNX) parsing untrusted model files

Out of scope:

- Anything requiring **retail-console** modification or hardware attacks
  (the project ships Developer Mode only)
- Attacks that require an already-compromised dev machine
- Reports about bundled upstream code where the fix belongs upstream
  (`llama.cpp`, ONNX Runtime) — still welcome, but may be routed there

## Notes for reporters

The LAN endpoint is opt-in and default OFF, binds to the local network only,
and requires the app in the foreground (UWP PLM). It carries no authentication
by default; setting `LocalState\api-key.txt` requires `Authorization: Bearer`
on the API routes. It is a single-operator research tool, not a multi-user
service, and it sends no CORS origin grant, so ordinary cross-origin browser pages
cannot read its responses. (A DNS-rebinding page would count as same-origin;
the API is opt-in and meant for a trusted LAN.)
Reports demonstrating impact beyond "anyone on the LAN can call a documented
endpoint" are especially valuable.

## Response targets

- Acknowledgement: within ~7 days
- Triage verdict: within ~30 days
- Fix or mitigation: best effort alongside regular releases
