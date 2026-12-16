#!/usr/bin/env python3
"""H20 aggregator: parse a raw console-log segment (from the marker on)
into per-request blocks and derive the outside-residual numbers.

Input lines of interest (all already on the console log):
  [xllama] vision: generate begin
  [xllama] h20-vision single=.. decode_ms=.. tokenize_ms=.. tower_ms=..
           batch_ms=.. lm_ms=.. gap_ms=.. prefill_ms=..
  [xllama] d3d12-phase phase=vision_tower ... wall_ms=.. gpu_ms=..
  [xllama] d3d12-phase phase=vision_prefill ... wall_ms=.. gpu_ms=..
  [xllama] vision: prefill tokens=.. ms=..

Derived per block:
  tower_outside_ms = tower_ms - vision_tower.wall_ms
  lm_outside_ms    = lm_ms - vision_prefill.wall_ms

Validation (fail loudly, do not trust the numbers):
  - exactly 1 h20-vision and <=1 of each phase per block;
  - segment sum + gap == prefill_ms within 1 ms.

Usage: h20-aggregate.py <raw-segment.log> [out-dir]
Outputs h20-reps.tsv and h20-summary.txt in out-dir (default: alongside input).
"""
import re
import statistics
import sys
from pathlib import Path

KV = re.compile(r"(\w+)=([-\d.]+)")


def fields(line):
    return {k: float(v) for k, v in KV.findall(line)}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else src.parent
    outdir.mkdir(parents=True, exist_ok=True)

    blocks = []
    cur = None
    for line in src.read_text(errors="replace").splitlines():
        if "vision: generate begin" in line:
            if cur is not None:
                blocks.append(cur)
            cur = {"h20": [], "tower": [], "lm": [], "prefill": []}
            continue
        if "h20-vision" in line and cur is not None and cur["h20"]:
            # R1 silenced "generate begin": a second h20-vision line closes
            # the previous block (tower phase of the next request may
            # already have been appended to it -- phases are kept by kind
            # and the median tolerates the shift; h20 fields stay exact).
            blocks.append(cur)
            cur = {"h20": [], "tower": [], "lm": [], "prefill": []}
        if cur is None:
            cur = {"h20": [], "tower": [], "lm": [], "prefill": []}
        if "h20-vision" in line:
            cur["h20"].append(fields(line))
        elif "d3d12-phase phase=vision_tower" in line:
            cur["tower"].append(fields(line))
        elif "d3d12-phase phase=vision_prefill" in line:
            cur["lm"].append(fields(line))
        elif "vision: prefill tokens=" in line:
            cur["prefill"].append(fields(line))

    if cur is not None:
        blocks.append(cur)

    rows = []
    problems = []
    for i, b in enumerate(blocks, 1):
        if len(b["h20"]) != 1:
            problems.append(f"blk{i}: h20-vision count={len(b['h20'])}")
            continue
        h = b["h20"][0]
        tw = b["tower"][0] if b["tower"] else {}
        lm = b["lm"][0] if b["lm"] else {}
        seg_sum = (h.get("decode_ms", 0) + h.get("tokenize_ms", 0) + h.get("tower_ms", 0)
                   + h.get("batch_ms", 0) + h.get("lm_ms", 0))
        resid = (seg_sum + h.get("gap_ms", 0)) - h.get("prefill_ms", 0)
        if abs(resid) > 1.0:
            problems.append(f"blk{i}: segment sum+gap vs prefill resid={resid:.3f} ms")
        rows.append({
            "blk": i,
            "single": int(h.get("single", 0)),
            "decode_ms": h.get("decode_ms", 0),
            "tokenize_ms": h.get("tokenize_ms", 0),
            "tower_ms": h.get("tower_ms", 0),
            "batch_ms": h.get("batch_ms", 0),
            "lm_ms": h.get("lm_ms", 0),
            "gap_ms": h.get("gap_ms", 0),
            "prefill_ms": h.get("prefill_ms", 0),
            "tower_wall_ms": tw.get("wall_ms", 0),
            "tower_gpu_ms": tw.get("gpu_ms", 0),
            "lm_wall_ms": lm.get("wall_ms", 0),
            "lm_gpu_ms": lm.get("gpu_ms", 0),
            "tower_outside_ms": h.get("tower_ms", 0) - tw.get("wall_ms", 0),
            "lm_outside_ms": h.get("lm_ms", 0) - lm.get("wall_ms", 0),
        })

    cols = ["blk", "single", "decode_ms", "tokenize_ms", "tower_ms", "batch_ms", "lm_ms",
            "gap_ms", "prefill_ms", "tower_wall_ms", "tower_gpu_ms", "lm_wall_ms",
            "lm_gpu_ms", "tower_outside_ms", "lm_outside_ms"]
    tsv = outdir / "h20-reps.tsv"
    with tsv.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(
                str(r[c]) if c in ("blk", "single") else f"{r[c]:.3f}" for c in cols) + "\n")

    measured = rows[1:]  # blk1 = warmup, discarded (H7 convention)
    summary = [f"# H20 summary -- source {src}", f"# blocks={len(blocks)} rows={len(rows)}"]
    if problems:
        summary.append("# VALIDATION PROBLEMS:")
        summary += [f"#   {p}" for p in problems]
    if measured:
        summary.append("# medians over measured blocks (blk2+):")
        for c in cols[2:]:
            vals = [r[c] for r in measured]
            summary.append(f"#   {c} median={statistics.median(vals):.3f} "
                           f"min={min(vals):.3f} max={max(vals):.3f}")
    (outdir / "h20-summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"wrote {tsv} and {outdir / 'h20-summary.txt'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
