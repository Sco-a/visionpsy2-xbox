#!/usr/bin/env bash
# bench-draft-spec.sh - host A/B for draft-model speculative decoding.
#
# Usage:
#   ./scripts/bench-draft-spec.sh --model PATH.gguf [--draft MODEL|PATH.gguf]
#       [--draft-k K] [--n-predict N] [--runs N] [--threads T] [--prompt FILE]
#       [--cli BIN] [--out FILE]
#
# The same binary runs both arms: ON only adds --draft-model/--draft-k, which
# is exactly the console A/B (one package, the knob files added or removed).
#
# Gates:
#   * correctness: every ON run's greedy text sha256 must equal the OFF
#     reference. A mismatch is a FAIL, never a speed number.
#   * kill criterion: median decode tok/s ON >= 1.05x OFF and acceptance
#     (n_spec_accepted / n_drafted) >= 30%.
# Host timing is not a product claim (throttled laptop); the console ABAB on
# the same package decides ship. See docs/benchmarks.md policy.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL=""
DRAFT=""
DRAFT_K=4
N_PREDICT=256
THREADS=6
RUNS=3
CLI=""
BUILD_DIR="build/linux-release"
OUT="bench/results/draft-spec-host.csv"
PROMPT_FILE=""

while [[ $# -gt 0 ]]; do
	case "$1" in
	--model)
		MODEL="$2"
		shift 2
		;;
	--draft)
		DRAFT="$2"
		shift 2
		;;
	--draft-k)
		DRAFT_K="$2"
		shift 2
		;;
	--n-predict)
		N_PREDICT="$2"
		shift 2
		;;
	--runs)
		RUNS="$2"
		shift 2
		;;
	--threads)
		THREADS="$2"
		shift 2
		;;
	--cli)
		CLI="$2"
		shift 2
		;;
	--build)
		BUILD_DIR="$2"
		shift 2
		;;
	--out)
		OUT="$2"
		shift 2
		;;
	--prompt)
		PROMPT_FILE="$2"
		shift 2
		;;
	-h | --help)
		sed -n '2,18p' "$0"
		exit 0
		;;
	*)
		echo "unknown argument: $1" >&2
		exit 2
		;;
	esac
done

if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
	echo "need --model PATH.gguf" >&2
	exit 2
fi
# The draft defaults to the main model: acceptance then measures the model
# against itself, isolating the plumbing (KV sync, rollback, counters) from
# draft quality.
[[ -n "$DRAFT" ]] || DRAFT="$MODEL"

if [[ -z "$CLI" ]]; then
	if [[ -x "$BUILD_DIR/bin/xllama-cli" ]]; then
		CLI="$BUILD_DIR/bin/xllama-cli"
	elif [[ -x "build/linux-test/bin/xllama-cli" ]]; then
		CLI="build/linux-test/bin/xllama-cli"
	else
		echo "xllama-cli not found; build linux-release or linux-test first" >&2
		exit 2
	fi
fi

P="${PROMPT_FILE:-bench/prompts/spec-code-edit.txt}"
[[ -f "$P" ]] || P="bench/prompts/spec-chat-open.txt"
[[ -f "$P" ]] || {
	echo "missing a spec prompt fixture under bench/prompts/" >&2
	exit 2
}

mkdir -p "$(dirname "$OUT")"
HOST="$(hostname -s 2>/dev/null || echo host)"
DATE="$(date -u +%Y-%m-%d)"
echo "arm,model,draft,draft_k,run_index,n_eval,t_eval_ms,decode_tok_s,n_drafted,n_spec_accepted,text_sha256,success,host,date" >"$OUT"

run_one() {
	local on="$1" run_index="$2"
	local args=(-m "$MODEL" -p "$(cat "$P")" -n "$N_PREDICT" -t "$THREADS" --greedy)
	if [[ "$on" == "1" ]]; then
		args+=(--draft-model "$DRAFT" --draft-k "$DRAFT_K")
	fi
	local out_txt err_txt
	out_txt="$(mktemp)"
	err_txt="$(mktemp)"
	set +e
	"$CLI" "${args[@]}" >"$out_txt" 2>"$err_txt"
	local rc=$?
	set -e
	local stats
	stats="$(grep -E '^SPEC_STATS ' "$err_txt" | tail -1 || true)"
	local success=0 n_eval=0 t_eval=0 decode=0 drafted=0 accepted=0
	if [[ -n "$stats" ]]; then
		success="$(echo "$stats" | grep -oP 'success=\K[0-9]+' || echo 0)"
		n_eval="$(echo "$stats" | grep -oP 'n_eval=\K[0-9]+' || echo 0)"
		t_eval="$(echo "$stats" | grep -oP 't_eval_ms=\K[0-9.]+' || echo 0)"
		decode="$(echo "$stats" | grep -oP 'decode_tok_s=\K[0-9.]+' || echo 0)"
		drafted="$(echo "$stats" | grep -oP 'n_drafted=\K[0-9]+' || echo 0)"
		accepted="$(echo "$stats" | grep -oP 'n_spec_accepted=\K[0-9]+' || echo 0)"
	fi
	if [[ $rc -ne 0 ]]; then
		success=0
	fi
	local sha
	sha="$(sha256sum "$out_txt" | awk '{print $1}')"
	echo "draft$on,$(basename "$MODEL"),$(basename "$DRAFT"),$DRAFT_K,$run_index,$n_eval,$t_eval,$decode,$drafted,$accepted,$sha,$success,$HOST,$DATE" >>"$OUT"
	echo "$out_txt|$sha|$success"
	rm -f "$err_txt"
}

echo "== draft-spec host A/B model=$(basename "$MODEL") draft=$(basename "$DRAFT") k=$DRAFT_K n_predict=$N_PREDICT runs=$RUNS =="

fail=0
ref_sha=""
for on in 0 1; do
	for ((r = 1; r <= RUNS; r++)); do
		echo "   draft=$on run=$r ..."
		result="$(run_one "$on" "$r")"
		tmp="${result%%|*}"
		rest="${result#*|}"
		sha="${rest%%|*}"
		ok="${rest##*|}"
		rm -f "$tmp"
		if [[ "$ok" != "1" ]]; then
			echo "   FAIL: run did not succeed (draft=$on)" >&2
			fail=1
		fi
		if [[ "$on" == "0" ]]; then
			if [[ -z "$ref_sha" ]]; then
				ref_sha="$sha"
			elif [[ "$sha" != "$ref_sha" ]]; then
				echo "   FAIL: OFF is not deterministic ($ref_sha vs $sha)" >&2
				fail=1
			fi
		elif [[ "$sha" != "$ref_sha" ]]; then
			echo "   FAIL: greedy text differs with the draft on" >&2
			echo "         off=$ref_sha on=$sha" >&2
			fail=1
		fi
	done
done

set +e
python3 - "$OUT" <<'PY'
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
off = [r for r in rows if r["arm"] == "draft0"]
on = [r for r in rows if r["arm"] == "draft1"]


def median_decode(arm):
    vals = [float(r["decode_tok_s"]) for r in arm if float(r["decode_tok_s"] or 0) > 0]
    return statistics.median(vals) if vals else 0.0


off_tps = median_decode(off)
on_tps = median_decode(on)
drafted = sum(int(r["n_drafted"]) for r in on)
accepted = sum(int(r["n_spec_accepted"]) for r in on)
acc = accepted / drafted if drafted else 0.0
ratio = on_tps / off_tps if off_tps else 0.0
print(f"OFF median decode_tok_s={off_tps:.2f}")
print(f"ON  median decode_tok_s={on_tps:.2f}  ratio={ratio:.3f}x")
print(f"acceptance={accepted}/{drafted} = {acc:.1%}")
ok = ratio >= 1.05 and acc >= 0.30
print("KILL CRITERION:", "PASS" if ok else "FAIL (keep the knob OFF, archive the arm)")
sys.exit(0 if ok else 1)
PY
summary=$?
set -e

echo
echo "wrote $OUT"
column -t -s, "$OUT" 2>/dev/null || cat "$OUT"
if [[ $fail -ne 0 ]]; then
	echo "draft-spec host A/B: FAIL (correctness)" >&2
	exit 1
fi
exit "$summary"
