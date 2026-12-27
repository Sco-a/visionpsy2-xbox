#!/usr/bin/env python3
"""Generate models.tsv from the app catalogues (repo + an optional console snapshot).

Kept as a maintenance helper: `models.tsv` is the runtime download catalogue,
and this script re-derives it from the JSON catalogues so the two never drift.
Exact byte counts come from a HEAD request to the file URL (the sha256 is
already pinned in the catalogue).

Usage: tools/gen-models-tsv.py [console-manifest.json]
"""
import argparse
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = str(ROOT / 'uwp' / 'models' / 'manifest.json')

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--check', action='store_true',
                    help='verify models.tsv matches uwp/models/manifest.json (offline)')
parser.add_argument('console_manifest', nargs='?', default=None,
                    help='optional console manifest to merge')
args = parser.parse_args()
CONSOLE = args.console_manifest


def manifest_to_rows(path):
    # Offline mirror of the generation logic, without HEAD requests: use
    # approx_bytes from the manifest instead of re-fetching the file size.
    m = json.load(open(path))
    rows = []
    seen = set()
    for e in (m['models'] if isinstance(m, dict) else m):
        if e.get('kind') != 'gguf' or e['name'] in seen:
            continue
        ggufs = [f for f in e.get('files', []) if f.get('filename', '').endswith('.gguf')]
        if not ggufs or not e.get('hf_base_url'):
            continue
        seen.add(e['name'])
        base = e['name'].lower()
        for idx, f in enumerate(ggufs):
            if idx == 0:
                fid = base
            elif f.get('role') == 'mmproj':
                fid = base + '.mmproj'
            else:
                fid = f'{base}.part{idx + 1}'
            url = e['hf_base_url'].rstrip('/') + '/' + f.get('remote', f['filename'])
            size = int(f.get('approx_bytes') or 0)
            declared = e.get('status')
            status = (declared if declared in ('validated', 'experimental')
                      else 'validated')
            desc = (e.get('display') or e['name']).replace('\t', ' ')
            if idx > 0 and f.get('role') == 'mmproj':
                desc = f'{e["name"]} vision projector (mmproj)'
            elif idx > 0:
                desc += ' (split part)'
            rows.append((fid, f['filename'].rsplit('/', 1)[-1], size, f['sha256'],
                         status, url, desc))
    return rows


def check() -> int:
    manifest_rows = manifest_to_rows(REPO)
    tsv_path = ROOT / 'models.tsv'
    if not tsv_path.exists():
        print(f'missing {tsv_path}')
        return 1
    tsv_rows = []
    for line in tsv_path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        cols = line.split('\t')
        # id file bytes sha256 status ram_gb url description
        tsv_rows.append((cols[0], cols[1], int(cols[2]), cols[3], cols[4], cols[6],
                        cols[7] if len(cols) > 7 else ''))
    errors = []
    if len(manifest_rows) != len(tsv_rows):
        errors.append(f'row count differs: manifest={len(manifest_rows)} tsv={len(tsv_rows)}')
    for mr, tr in zip(manifest_rows, tsv_rows):
        if mr[0] != tr[0]:
            errors.append(f'id differs: manifest={mr[0]} tsv={tr[0]}')
        if mr[1] != tr[1]:
            errors.append(f'file differs for {mr[0]}: manifest={mr[1]} tsv={tr[1]}')
        if mr[2] and mr[2] != tr[2]:
            errors.append(f'bytes differs for {mr[0]}: manifest={mr[2]} tsv={tr[2]}')
        if mr[3].lower() != tr[3].lower():
            errors.append(f'sha256 differs for {mr[0]}')
        if mr[4] != tr[4]:
            errors.append(f'status differs for {mr[0]}: manifest={mr[4]} tsv={tr[4]}')
        if mr[5] != tr[5]:
            errors.append(f'url differs for {mr[0]}')
    if errors:
        for e in errors:
            print(e)
        return 1
    print(f'models.tsv matches {REPO} ({len(tsv_rows)} rows)')
    return 0


if args.check:
    sys.exit(check())

entries = []
seen = set()

for path in filter(None, [REPO, CONSOLE]):
    m = json.load(open(path))
    for e in (m['models'] if isinstance(m, dict) else m):
        if e.get('kind') != 'gguf' or e['name'] in seen:
            continue
        ggufs = [f for f in e.get('files', []) if f.get('filename', '').endswith('.gguf')]
        if not ggufs or not e.get('hf_base_url'):
            continue
        seen.add(e['name'])
        entries.append((e, ggufs, path))

print(f'{len(entries)} GGUF model entries', file=sys.stderr)


def head_size(url):
    out = subprocess.run(['curl', '-sIL', '--max-time', '60', url], capture_output=True,
                         text=True).stdout
    sizes = [int(l.split(':', 1)[1]) for l in out.splitlines()
             if l.lower().startswith('content-length')]
    return sizes[-1] if sizes else 0


rows = []
for e, ggufs, source in entries:
    base = e['name'].lower()
    for idx, f in enumerate(ggufs):
        if idx == 0:
            fid = base
        elif f.get('role') == 'mmproj':
            fid = base + '.mmproj'
        else:
            fid = f'{base}.part{idx + 1}'
        url = e['hf_base_url'].rstrip('/') + '/' + f.get('remote', f['filename'])
        size = head_size(url)
        if not size:
            print(f'skip {fid}: no content-length', file=sys.stderr)
            continue
        gb = max(1, (size + (1 << 30) - 1) >> 30) + 1
        declared = e.get('status')
        status = (declared if declared in ('validated', 'experimental')
                  else ('validated' if source == CONSOLE else 'experimental'))
        desc = (e.get('display') or e['name']).replace('\t', ' ')
        if idx > 0 and f.get('role') == 'mmproj':
            desc = f'{e["name"]} vision projector (mmproj)'
        elif idx > 0:
            desc += ' (split part)'
        rows.append((fid, f['filename'].rsplit('/', 1)[-1], size, f['sha256'], status, gb,
                     url, desc))

hdr = """# Models the app downloads at runtime. None of them is ever packaged in the
# MSIX: the Xbox build has a fixed app-storage budget and swaps models instead.
#
# One model per line, fields separated by TABs:
#   id  file  bytes  sha256  status  ram_gb  url  description
# - id: name passed to --download-model=ID (lower case, digits, '.', '-').
# - file: name it gets in the models directory (no folders).
# - bytes: exact file size; a download that does not match is never put in place.
# - sha256: exact file hash, checked after the transfer.
# - status: validated (checked against a reference) or experimental (loads and
#   runs, downloaded only when named). The first validated line is the default.
# - ram_gb: RAM needed for comfortable use.
# - url: HTTPS, revision-pinned when possible.
# - description: free text.
# - ID.mmproj is the projector of model ID and comes along with it.
#
# Regenerate with tools/gen-models-tsv.py after editing the catalogue.
"""
# Regenerating must never silently drop a row: models.tsv also carries entries
# that only existed in a console snapshot (or were added by hand). If the JSON
# catalogues do not reproduce an id, stop and let the operator decide.
try:
    existing = [l.split('\t')[0] for l in (ROOT / 'models.tsv').read_text().splitlines()
                if l.strip() and not l.startswith('#')]
except FileNotFoundError:
    existing = []
produced = [r[0] for r in rows]
missing = [i for i in existing if i not in produced]
if missing:
    print(f'refusing: regeneration would drop {missing}; add them to '
          f'uwp/models/manifest.json or delete them from models.tsv first', file=sys.stderr)
    sys.exit(2)
extra = [i for i in produced if i not in existing]
if extra:
    print(f'new rows: {extra}', file=sys.stderr)

with open(ROOT / 'models.tsv', 'w') as fh:
    fh.write(hdr)
    for r in rows:
        fh.write('\t'.join(str(x) for x in r) + '\n')
print(f'wrote models.tsv with {len(rows)} rows', file=sys.stderr)
