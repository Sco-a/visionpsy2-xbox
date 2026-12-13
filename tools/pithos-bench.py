#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
#
# Cold decode/prefill bench for the Pithos port. Three reps, a fresh UUID4
# prefix per run (no prefix-cache reuse), tok/s + peak memory + GPU submits.
# It compares against the published Pithos.X numbers and the current ggml path:
#   Pithos.X (Xbox One S, LFM3-1.7B Q4_K_M): 29.5 decode / 146 prefill tok/s
#   xllama ggml (Series S, LFM2.5-1.2B):      20.4 decode / 106.9 prefill tok/s
#
# This tool deliberately does NOT launch a console or a model. It summaries
# measured evidence from --input (CLI/console runner output). Without a build
# there is nothing to measure, so a live run is refused.
#
# Measurement JSON:
#   {"hardware": "xbox-series-s", "model": "...", "prefix": "<uuid4>",
#    "cold": true, "prompt": "...<prefix>...",
#    "decode": [{"tokens": 64, "seconds": 2.1, "peak_mib": 1234,
#                "submits": 4096}, ... x3],
#    "prefill": [{"tokens": 1374, "seconds": 10.0, "peak_mib": 1300,
#                 "submits": 100}, ... x3]}
#
# Exit 0 = parity (>=29.5 / >=146), 1 = below parity, 2 = usage/schema error,
# 3 = regression (below the current ggml baseline).

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import uuid

PITHOS = {"decode": 29.5, "prefill": 146.0}
GGML = {"decode": 20.4, "prefill": 106.9}
HARDWARE = ("xbox-series-s", "xbox-series-x", "xbox-one-s", "linux-host")


class SchemaError(Exception):
    """Reject measured evidence that cannot back a hardware number."""


def make_plan(prefix=None, reps=3):
    """Cold, UUID-prefixed measurement plan; the prefix is unique per run."""
    if reps <= 0:
        raise SchemaError("reps must be positive")
    return {
        "prefix": prefix or str(uuid.uuid4()),
        "cold": True,
        "reps": reps,
        "modes": ["decode", "prefill"],
        "targets": dict(PITHOS),
        "baselines": dict(GGML),
    }


def _uuid4(prefix):
    if not isinstance(prefix, str):
        return False
    try:
        parsed = uuid.UUID(prefix)
    except (ValueError, AttributeError):
        return False
    return parsed.version == 4 and str(parsed) == prefix.lower()


def _number(value, name, positive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SchemaError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise SchemaError(f"{name} must be positive")
    if value < 0:
        raise SchemaError(f"{name} must be nonnegative")
    return float(value)


def parse_measurement(doc, hardware, reps=3, require_uuid=True):
    """Validate one measured run and derive per-rep tok/s."""
    if not isinstance(doc, dict):
        raise SchemaError("measurement must be a JSON object")
    declared = doc.get("hardware") or hardware
    if declared not in HARDWARE:
        raise SchemaError(f"hardware must be one of {', '.join(HARDWARE)}")
    if doc.get("hardware") and hardware and doc["hardware"] != hardware:
        raise SchemaError(f"hardware mismatch: {doc['hardware']} vs {hardware}")
    if doc.get("cold") is not True:
        raise SchemaError("cold must be true (no prefix reuse)")
    prefix = doc.get("prefix")
    if require_uuid and not _uuid4(prefix):
        raise SchemaError("prefix must be a canonical UUID4")
    prompt = doc.get("prompt")
    if not isinstance(prompt, str) or prefix not in prompt:
        raise SchemaError("prompt must contain the UUID prefix")
    out = {"hardware": declared, "model": doc.get("model", "unknown"),
           "prefix": prefix, "cold": True, "reps": reps}
    for mode in ("decode", "prefill"):
        rows = doc.get(mode)
        if not isinstance(rows, list) or len(rows) != reps:
            raise SchemaError(f"{mode} needs exactly {reps} reps")
        measured = []
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise SchemaError(f"{mode}[{i}] must be an object")
            tokens = _number(row.get("tokens"), f"{mode}[{i}].tokens")
            seconds = _number(row.get("seconds"), f"{mode}[{i}].seconds")
            peak = _number(row.get("peak_mib"), f"{mode}[{i}].peak_mib", positive=False)
            submits = _number(row.get("submits"), f"{mode}[{i}].submits", positive=False)
            if int(tokens) != tokens:
                raise SchemaError(f"{mode}[{i}].tokens must be an integer")
            measured.append({"tokens": int(tokens), "seconds": seconds,
                             "tok_s": tokens / seconds, "peak_mib": peak, "submits": submits})
        out[mode] = measured
    return out


def summarize(run, min_decode, min_prefill, baseline_decode, baseline_prefill):
    """Aggregate three reps and decide parity / below-parity / regression."""
    result = {k: run[k] for k in ("hardware", "model", "prefix", "cold", "reps")}
    for mode in ("decode", "prefill"):
        rows = run[mode]
        tok_s = [r["tok_s"] for r in rows]
        result[mode] = {
            "tok_s": [round(x, 3) for x in tok_s],
            "median": statistics.median(tok_s),
            "mean": statistics.fmean(tok_s),
            "min": min(tok_s),
            "max": max(tok_s),
            "peak_mib": statistics.median(r["peak_mib"] for r in rows),
            "submits": statistics.median(r["submits"] for r in rows),
        }
    d, p = result["decode"]["median"], result["prefill"]["median"]
    result["comparison"] = {
        "pithos": {"decode": d / PITHOS["decode"], "prefill": p / PITHOS["prefill"]},
        "ggml": {"decode": d / GGML["decode"], "prefill": p / GGML["prefill"]},
        "targets": {"decode": min_decode, "prefill": min_prefill},
        "baselines": {"decode": baseline_decode, "prefill": baseline_prefill},
    }
    if d >= min_decode and p >= min_prefill:
        result["verdict"] = "parity"
        result["exit"] = 0
    elif d >= baseline_decode and p >= baseline_prefill:
        result["verdict"] = "below-parity"
        result["exit"] = 1
    else:
        result["verdict"] = "regression"
        result["exit"] = 3
    return result


def main():
    ap = argparse.ArgumentParser(description="Cold Pithos decode/prefill bench against published baselines.")
    ap.add_argument("--hardware", default=os.environ.get("XLLAMA_BENCH_HARDWARE", ""),
                    help="explicit hardware declaration (or XLLAMA_BENCH_HARDWARE)")
    ap.add_argument("--input", type=Path, help="measured JSON from the CLI/console runner")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without measuring")
    ap.add_argument("--template", action="store_true", help="print an empty measurement template")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prefix", help="fixed UUID4 prefix (default: fresh per run)")
    ap.add_argument("--no-uuid-check", action="store_true")
    ap.add_argument("--out", type=Path, help="write the summary JSON here")
    ap.add_argument("--min-decode", type=float, default=PITHOS["decode"])
    ap.add_argument("--min-prefill", type=float, default=PITHOS["prefill"])
    ap.add_argument("--baseline-decode", type=float, default=GGML["decode"])
    ap.add_argument("--baseline-prefill", type=float, default=GGML["prefill"])
    args = ap.parse_args()

    if args.reps <= 0:
        ap.error("--reps must be positive")
    if args.prefix and not _uuid4(args.prefix) and not args.no_uuid_check:
        ap.error("--prefix must be a canonical UUID4")
    try:
        plan = make_plan(args.prefix, args.reps)
    except SchemaError as e:
        ap.error(str(e))

    if args.template:
        print(json.dumps({**plan, "hardware": args.hardware or HARDWARE[0], "model": "model.gguf",
                          "prompt": f"Explain cold prefill. Prefix {plan['prefix']}",
                          "decode": [], "prefill": []}, indent=2))
        return 0
    if args.hardware not in HARDWARE:
        ap.error("hardware must be declared: " + ", ".join(HARDWARE))
    if args.dry_run:
        print(f"hardware: {args.hardware} (operator-declared)")
        print(json.dumps(plan, indent=2))
        print("No model or console was launched. Supply --input with measured reps.")
        return 0
    if not args.input:
        print("ERROR: no live runner is configured; use --input (or --dry-run/--template).",
              file=sys.stderr)
        return 2
    try:
        doc = json.loads(args.input.read_text())
        run = parse_measurement(doc, args.hardware, args.reps, not args.no_uuid_check)
        summary = summarize(run, args.min_decode, args.min_prefill,
                            args.baseline_decode, args.baseline_prefill)
    except (OSError, UnicodeError, json.JSONDecodeError, SchemaError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"hardware: {summary['hardware']} (operator-declared)")
    for mode in ("decode", "prefill"):
        s = summary[mode]
        print(f"{mode}: median={s['median']:.1f} tok/s  reps={s['tok_s']}  "
              f"peak={s['peak_mib']:.0f} MiB  submits={s['submits']:.0f}")
        print(f"  vs Pithos {summary['comparison']['pithos'][mode]:.2f}x  "
              f"vs ggml {summary['comparison']['ggml'][mode]:.2f}x")
    print(f"verdict: {summary['verdict']}")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary["exit"]


if __name__ == "__main__":
    sys.exit(main())
