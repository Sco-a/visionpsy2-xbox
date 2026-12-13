#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Parity harness for the Pithos forward port (P3) against ggml/CPU, plus a
# recorded Pithos golden. It never runs a model: it compares dumps produced by
# `xllama-cli --dump-logits` / the Pithos binary. Missing data is never a pass.
#
# Run directory contract (all paths relative to RUN_DIR):
#   logits.bin                last-token logits, raw float32 little endian
#   logits.bin.json           {prompt, backend, vocab_size, top1_id, top1_piece, ...}
#   logits.positions.bin      teacher-forced rows, raw float32, row = vocab_size
#   logits.positions.json     {positions:[...], vocab_size, target_ids:[...], ...}
#   text.json                 {"temp": 0, "text": "...", "prompt": "..."}
#   vision.bin                vision embeddings/logits, raw float32
#   state.json                {kv:{layer:{n_kv,digest,dtype}}, positions:[...],
#                              snapshot:{taken_kv_digest, restored_kv_digest},
#                              context_shift:{shift,before,after}}
#
# Usage:
#   pithos-parity.py --reference DIR --candidate DIR [--golden DIR]
#                    [--rule text|vision|state|all] [--report FILE]
#   pithos-parity.py --record-golden DIR --golden-out DIR
#
# Exit 0 = PASS, 1 = regression/parity FAIL, 2 = usage/IO/schema error.

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from logit_comparison import compare_logits as _compare_logits  # noqa: E402

GOLDEN_ARTIFACTS = (
    "logits.bin",
    "logits.bin.json",
    "logits.positions.bin",
    "logits.positions.json",
    "text.json",
    "vision.bin",
    "state.json",
)
RULES = {
    "text": ("logits.bin", "logits.positions.bin", "text.json"),
    "vision": ("vision.bin", "logits.bin"),
    "state": ("state.json",),
    "all": ("logits.bin", "logits.positions.bin", "text.json", "vision.bin", "state.json"),
}
MATCH_KEYS = ("prompt", "tokenizer_sha256", "vocab_sha256", "model")


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


class SchemaError(Exception):
    """Malformed or incomplete evidence: fail closed, never a pass."""


def _json(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as e:
        raise SchemaError(f"cannot read JSON {path}: {e}") from e
    if not isinstance(data, dict):
        raise SchemaError(f"JSON object required: {path}")
    return data


def _f32(path):
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise SchemaError(f"cannot read {path}: {e}") from e
    if not raw or len(raw) % 4:
        raise SchemaError(f"nonempty float32 array required: {path}")
    values = np.frombuffer(raw, dtype="<f4")
    if not np.all(np.isfinite(values)):
        raise SchemaError(f"non-finite values: {path}")
    return values


def _sidecar(run, name):
    path = run / (name + ".json")
    return _json(path) if path.exists() else {}


def _meta_match(a, b):
    for key in MATCH_KEYS:
        if key in a and key in b and a[key] != b[key]:
            return key
    if "vocab_size" in a and "vocab_size" in b and a["vocab_size"] != b["vocab_size"]:
        return "vocab_size"
    return None


def _text(run):
    path = run / "text.json"
    if not path.exists():
        raise SchemaError(f"text.json required (temp=0 must be verifiable): {path}")
    data = _json(path)
    if data.get("temp") != 0 or not isinstance(data.get("text"), str):
        raise SchemaError(f"text.json needs temp=0 and a string text: {path}")
    return data


def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def compare_last_logits(ref_run, cand_run, max_abs, rel_l2_max, top_k, top_k_min):
    a = _f32(ref_run / "logits.bin")
    b = _f32(cand_run / "logits.bin")
    sa, sb = _sidecar(ref_run, "logits.bin"), _sidecar(cand_run, "logits.bin")
    mismatch = _meta_match(sa, sb)
    if mismatch:
        return [Check("logits/metadata", False, f"{mismatch} differs")], {}
    if a.size != b.size:
        return [Check("logits/shape", False, f"{a.size} vs {b.size}")], {}
    m = _compare_logits(a, b, top_k)
    rel_l2 = math.sqrt(m.nmse) if math.isfinite(m.nmse) else math.inf
    pa, pb = sa.get("top1_piece"), sb.get("top1_piece")
    details = {
        "max_abs_diff": m.max_abs_diff,
        "rel_l2": rel_l2,
        "top1_match": m.top1_match,
        f"top{top_k}_overlap": m.top_k_overlap,
    }
    return [
        Check("logits/max_abs", m.max_abs_diff <= max_abs, f"{m.max_abs_diff:.6g} <= {max_abs}"),
        Check("logits/rel_l2", rel_l2 <= rel_l2_max, f"{rel_l2:.6g} <= {rel_l2_max}"),
        Check("logits/top1", m.top1_match, f"ref={int(np.argmax(a))} cand={int(np.argmax(b))}"),
        Check("logits/top1_piece", pa is None or pb is None or pa == pb, f"{pa!r} vs {pb!r}"),
        Check("logits/topk", m.top_k_overlap >= top_k_min, f"{m.top_k_overlap:.2f} >= {top_k_min}"),
    ], details


def _softmax_nll(row, target, vocab):
    wide = row.astype(np.float64)
    shifted = wide - float(np.max(wide))
    logsum = math.log(float(np.sum(np.exp(shifted)))) if np.all(np.isfinite(shifted)) else math.inf
    if not 0 <= target < vocab or not math.isfinite(logsum):
        raise SchemaError(f"invalid NLL target {target} for vocab {vocab}")
    return logsum - float(wide[target])


def compare_positions(ref_run, cand_run, nll_delta_max, top1_min, no_nll):
    a = _f32(ref_run / "logits.positions.bin")
    b = _f32(cand_run / "logits.positions.bin")
    sa = _json(ref_run / "logits.positions.json")
    sb = _json(cand_run / "logits.positions.json")
    mismatch = _meta_match(sa, sb)
    if mismatch:
        return [Check("positions/metadata", False, f"{mismatch} differs")], {}
    if a.size != b.size or sa.get("positions") != sb.get("positions"):
        return [Check("positions/shape", False, "rows or position ids differ")], {}
    vocab = sa.get("vocab_size") or sb.get("vocab_size")
    if type(vocab) is not int or vocab <= 0 or a.size % vocab:
        raise SchemaError("positions sidecar needs a consistent vocab_size")
    rows = a.size // vocab
    if rows == 0:
        raise SchemaError("positions dump is empty")
    top1 = sum(int(np.argmax(a[i * vocab:(i + 1) * vocab]))
               == int(np.argmax(b[i * vocab:(i + 1) * vocab])) for i in range(rows)) / rows
    details = {"positions": sa["positions"], "rows": rows, "top1_agreement": top1}
    checks = [Check("positions/top1", top1 >= top1_min, f"{top1:.3f} >= {top1_min}")]
    if no_nll:
        details["nll"] = "skipped (--no-nll)"
        return checks, details
    targets = sa.get("target_ids", sb.get("target_ids"))
    if not isinstance(targets, list) or len(targets) != rows:
        raise SchemaError("positions sidecar needs target_ids (one per row), or use --no-nll")
    err_a = [_softmax_nll(a[i * vocab:(i + 1) * vocab], int(t), vocab) for i, t in enumerate(targets)]
    err_b = [_softmax_nll(b[i * vocab:(i + 1) * vocab], int(t), vocab) for i, t in enumerate(targets)]
    delta = max(abs(x - y) for x, y in zip(err_a, err_b))
    details["nll_delta"] = delta
    details["nll_ref"] = sum(err_a) / rows
    details["nll_cand"] = sum(err_b) / rows
    checks.append(Check("positions/nll_delta", delta <= nll_delta_max,
                        f"{delta:.6g} <= {nll_delta_max} nats/token"))
    return checks, details


def compare_text(ref_run, cand_run):
    a, b = _text(ref_run), _text(cand_run)
    mismatch = _meta_match(a, b)
    if mismatch:
        return [Check("text/metadata", False, f"{mismatch} differs")], {}
    offset = _first_diff(a["text"], b["text"])
    details = {"first_diff_offset": offset, "lengths": [len(a["text"]), len(b["text"])]}
    return [Check("text/temp0_exact", offset == -1, f"first diff offset={offset}")], details


def compare_vision(ref_run, cand_run, rel_l2_max):
    a, b = _f32(ref_run / "vision.bin"), _f32(cand_run / "vision.bin")
    if a.size != b.size:
        return [Check("vision/shape", False, f"{a.size} vs {b.size}")], {}
    wide = a.astype(np.float64)
    diff = wide - b.astype(np.float64)
    energy = float(np.dot(wide, wide))
    rel_l2 = math.inf if energy == 0 else math.sqrt(float(np.dot(diff, diff)) / energy)
    details = {"rel_l2": rel_l2, "values": a.size}
    return [Check("vision/rel_l2", rel_l2 <= rel_l2_max, f"{rel_l2:.6g} <= {rel_l2_max}")], details


def _state(run):
    data = _json(run / "state.json")
    kv = data.get("kv")
    if not isinstance(kv, dict) or not kv:
        raise SchemaError("state.json needs a nonempty kv object")
    for layer, entry in kv.items():
        if not isinstance(entry, dict) or type(entry.get("n_kv")) is not int \
                or not isinstance(entry.get("digest"), str) or not isinstance(entry.get("dtype"), str):
            raise SchemaError(f"state.json kv[{layer}] needs n_kv, digest, dtype")
    if not isinstance(data.get("positions"), list):
        raise SchemaError("state.json needs positions")
    return data


def compare_state(ref_run, cand_run):
    a, b = _state(ref_run), _state(cand_run)
    checks = []
    details = {"layers": sorted(a["kv"])}
    if set(a["kv"]) != set(b["kv"]):
        return [Check("state/layers", False, f"{sorted(a['kv'])} vs {sorted(b['kv'])}")], details
    kv_ok = True
    for layer in a["kv"]:
        x, y = a["kv"][layer], b["kv"][layer]
        if (x["n_kv"], x["digest"], x["dtype"]) != (y["n_kv"], y["digest"], y["dtype"]):
            kv_ok = False
            details.setdefault("kv_mismatch", []).append(layer)
    checks.append(Check("state/kv", kv_ok, f"layers={len(a['kv'])} mismatches={details.get('kv_mismatch', [])}"))

    checks.append(Check("state/positions", a["positions"] == b["positions"], "exact position map"))
    shift_a, shift_b = a.get("context_shift"), b.get("context_shift")
    if shift_a is not None or shift_b is not None:
        for name, s in (("ref", shift_a), ("cand", shift_b)):
            if not isinstance(s, dict) or type(s.get("shift")) is not int or s["shift"] < 0 \
                    or not isinstance(s.get("before"), list) or not isinstance(s.get("after"), list):
                raise SchemaError(f"state.json {name} context_shift needs shift, before, after")
        expected = [p - shift_a["shift"] for p in shift_a["before"] if p >= shift_a["shift"]]
        ok = (shift_a["shift"] == shift_b["shift"] and shift_a["before"] == shift_b["before"]
              and shift_a["after"] == expected and shift_b["after"] == expected)
        details["rebased"] = expected
        checks.append(Check("state/context_shift", ok, f"shift={shift_a['shift']} rebased={len(expected)}"))

    snap_a, snap_b = a.get("snapshot"), b.get("snapshot")
    if snap_a is None or snap_b is None:
        checks.append(Check("state/snapshot", False, "both arms must record a snapshot"))
    else:
        taken = [s.get("taken_kv_digest") for s in (snap_a, snap_b)]
        ok = (all(isinstance(x, str) for x in taken) and taken[0] == taken[1]
              and snap_a.get("restored_kv_digest") == taken[0]
              and snap_b.get("restored_kv_digest") == taken[1])
        details["snapshot_digest"] = taken[0]
        checks.append(Check("state/snapshot", ok, "taken == restored, same digest in both arms"))
    return checks, details


def required_missing(run, rule):
    missing = []
    for item in RULES[rule]:
        if not (run / item).exists():
            missing.append(item)
    return missing


def compare(reference, candidate, rule="all", max_abs=0.5, rel_l2_max=math.sqrt(1e-3),
            top_k=10, top_k_min=0.8, nll_delta_max=0.01, top1_min=0.99, no_nll=False,
            golden=None):
    """Compare two run directories; return (checks, metrics) with no process exit."""
    checks, metrics = [], {}
    arms = [("reference", reference), ("candidate", candidate)]
    if golden is not None:
        arms.append(("golden", golden))
    for name, run in arms:
        missing = required_missing(run, rule)
        if missing:
            raise SchemaError(f"{name} run is missing required artifacts: {', '.join(missing)}")
    pairs = [("ggml", reference, candidate)]
    if golden is not None:
        pairs.append(("golden", golden, candidate))
    for label, ref, cand in pairs:
        if rule in ("all", "text"):
            c, m = compare_last_logits(ref, cand, max_abs, rel_l2_max, top_k, top_k_min)
            checks += [Check(f"{label}/" + x.name, x.ok, x.detail) for x in c]
            metrics[label + "_logits"] = m
            c, m = compare_positions(ref, cand, nll_delta_max, top1_min, no_nll)
            checks += [Check(f"{label}/" + x.name, x.ok, x.detail) for x in c]
            metrics[label + "_positions"] = m
            c, m = compare_text(ref, cand)
            checks += [Check(f"{label}/" + x.name, x.ok, x.detail) for x in c]
            metrics[label + "_text"] = m
        if rule in ("all", "vision"):
            c, m = compare_vision(ref, cand, rel_l2_max)
            checks += [Check(f"{label}/" + x.name, x.ok, x.detail) for x in c]
            metrics[label + "_vision"] = m
        if rule in ("all", "state"):
            c, m = compare_state(ref, cand)
            checks += [Check(f"{label}/" + x.name, x.ok, x.detail) for x in c]
            metrics[label + "_state"] = m
    return checks, metrics


def record_golden(run, out):
    """Copy a run into an immutable, hash-manifested golden directory."""
    if not run.is_dir():
        raise SchemaError(f"run directory not found: {run}")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": str(run), "artifacts": {}}
    for name in GOLDEN_ARTIFACTS:
        src = run / name
        if not src.is_file():
            continue
        shutil.copy2(src, out / name)
        manifest["artifacts"][name] = hashlib.sha256(src.read_bytes()).hexdigest()
    if not manifest["artifacts"]:
        raise SchemaError(f"no recognizable artifacts in {run}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_golden(golden):
    manifest = _json(golden / "manifest.json")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise SchemaError(f"invalid golden manifest: {golden}")
    for name, expected in artifacts.items():
        path = golden / name
        if not path.is_file():
            raise SchemaError(f"golden artifact missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise SchemaError(f"golden artifact changed: {path}")
    return golden


def main():
    ap = argparse.ArgumentParser(description="Compare a Pithos forward run with ggml/CPU or a golden.")
    ap.add_argument("--reference", type=Path, help="ggml/CPU run directory")
    ap.add_argument("--candidate", type=Path, help="Pithos forward run directory")
    ap.add_argument("--golden", type=Path, help="hash-verified recorded Pithos golden directory")
    ap.add_argument("--record-golden", type=Path, help="run directory to freeze as a golden")
    ap.add_argument("--golden-out", type=Path, help="destination for --record-golden")
    ap.add_argument("--rule", choices=RULES, default="all")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--max-abs", type=float, default=0.5)
    ap.add_argument("--rel-l2-max", type=float, default=math.sqrt(1e-3))
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--top-k-min", type=float, default=0.8)
    ap.add_argument("--nll-delta-max", type=float, default=0.01)
    ap.add_argument("--top1-min", type=float, default=0.99)
    ap.add_argument("--no-nll", action="store_true", help="explicitly skip the NLL gate")
    args = ap.parse_args()

    if args.record_golden:
        if not args.golden_out:
            ap.error("--record-golden requires --golden-out")
        try:
            manifest = record_golden(args.record_golden, args.golden_out)
        except SchemaError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        print(f"golden recorded: {args.golden_out} ({len(manifest['artifacts'])} artifacts)")
        return 0
    if not args.reference or not args.candidate:
        ap.error("--reference and --candidate are required")
    if any(not math.isfinite(x) or x < 0 for x in
           (args.max_abs, args.rel_l2_max, args.nll_delta_max)) or args.top_k <= 0 \
            or not 0 <= args.top_k_min <= 1 or not 0 <= args.top1_min <= 1:
        ap.error("thresholds must be finite, nonnegative and in range")
    try:
        golden = verify_golden(args.golden) if args.golden else None
        checks, metrics = compare(
            args.reference, args.candidate, args.rule, args.max_abs, args.rel_l2_max,
            args.top_k, args.top_k_min, args.nll_delta_max, args.top1_min, args.no_nll, golden,
        )
    except SchemaError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    for check in checks:
        print(f"{'ok  ' if check.ok else 'FAIL'} {check.name}: {check.detail}")
    passed = all(c.ok for c in checks)
    verdict = "PASS" if passed else "FAIL"
    print(verdict)
    if args.report:
        args.report.write_text(json.dumps({
            "verdict": verdict, "rule": args.rule, "checks": [c.__dict__ for c in checks],
            "metrics": metrics,
        }, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
