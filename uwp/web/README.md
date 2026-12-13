# Web frontend (Pithos)

`index.html` is the chat frontend of the Pithos project
(https://github.com/benmaster82/Pithos), MIT licensed, copyright (c) 2026
benmaster82. It is imported here so this fork presents the same frontend.

It is embedded into the UWP server at build time by `tools/embed-web.py`
(generating `uwp/webui_html.h`) and served by the LAN API at `/`; the health
JSON moved to `/health`.

Edits to the page should stay minimal and be marked with a comment, so the
upstream file can be re-imported later.
