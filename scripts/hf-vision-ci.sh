#!/usr/bin/env bash
# hf-vision-ci.sh -- Linux build+test harness for the P6 vision branch, meant to
# run inside a Hugging Face Job (flavor cpu-upgrade), never on the dev machine.
#
# What it does, in order:
#   1. installs git/cmake/g++/make/python3 with apt (skipped when the tools are
#      already on PATH, e.g. a prebuilt image, or with SKIP_APT=1);
#   2. clones Sco-a/visionpsy2-xbox --recursive, checks out BRANCH and prints the
#      superproject and llama.cpp SHAs so a run is reproducible;
#   3. runs scripts/apply-llama-patches.sh (CMake refuses to configure without it);
#   4. configures and builds the linux-test CMake preset (Debug + tests);
#   5. runs ctest --output-on-failure, streaming the log and capturing counts;
#   6. prints a summary (build ok/fail, tests ran/passed/failed, wall times for
#      configure, build and test) and exits non-zero if any stage failed.
#
# Tests that need a real GGUF are opt-in in the test sources: without the model
# env var they return early and report SKIP, so no model download is required
# here. The summary counts how many such opt-in cases exist.
#
# Knobs (all optional, read from the environment):
#   REPO_URL      default https://github.com/Sco-a/visionpsy2-xbox.git
#   BRANCH        default feat/ones-gpu-vision-cols2
#   WORKDIR       default /work/xllama
#   BUILD_PRESET  default linux-test (CMakePresets.json)
#   CI_JOBS       default $(nproc)
#   CTEST_TIMEOUT per-test timeout in seconds, default 900
#   CTEST_EXCLUDE ctest -E regex, default empty (run everything)
#   SKIP_APT      1 = do not touch apt (image already has the toolchain)
#
# Outside HF Jobs the same script works on any Linux box with network access:
#   container: bash scripts/hf-vision-ci.sh
#
# Companion doc: Plano/Agentes/OneS-GPU/70-VISION-GPU/20-RELATORIOS/r8-hf-ci.md
# (exact `hf jobs run` invocation, job id, log summary, cost and open gaps).
#
# Exit codes: 0 = build and tests green; 1 = configure/build failed;
#             2 = tests failed; 3 = clone/patch/setup failed.
set -uo pipefail

REPO_URL="${REPO_URL:-https://github.com/Sco-a/visionpsy2-xbox.git}"
BRANCH="${BRANCH:-feat/ones-gpu-vision-cols2}"
WORKDIR="${WORKDIR:-/work/xllama}"
BUILD_PRESET="${BUILD_PRESET:-linux-test}"
CI_JOBS="${CI_JOBS:-$(nproc 2>/dev/null || echo 4)}"
CTEST_TIMEOUT="${CTEST_TIMEOUT:-900}"
CTEST_EXCLUDE="${CTEST_EXCLUDE:-}"

LOGDIR="$(mktemp -d /tmp/hf-vision-ci.XXXXXX)"
START_ALL=$SECONDS

phase() { printf '\n===== %s =====\n' "$*"; }
note() { printf '[ci] %s\n' "$*"; }
die() {
	local rc="$1"
	shift
	printf '\n[ci][FAIL] %s\n' "$*" >&2
	exit "$rc"
}

# shellcheck disable=SC2329 # invoked by the EXIT trap
summary() {
	local rc=$?
	printf '\n===== summary =====\n'
	printf 'result            : %s (exit %s)\n' "$([[ $rc -eq 0 ]] && echo PASS || echo FAIL)" "$rc"
	printf 'repo / branch     : %s @ %s\n' "${REPO_SHA:-?}" "${BRANCH}"
	printf 'llama.cpp         : %s\n' "${LLAMA_SHA:-?}"
	printf 'configure         : rc=%s, %ss\n' "${CONFIG_RC:-skipped}" "${CONFIG_SECS:-?}"
	printf 'build (%s): rc=%s, %ss, -j%s\n' "$BUILD_PRESET" "${BUILD_RC:-skipped}" "${BUILD_SECS:-?}" "$CI_JOBS"
	printf 'ctest             : rc=%s, %ss\n' "${TEST_RC:-skipped}" "${TEST_SECS:-?}"
	printf 'model-gated cases : %s opt-in TEST_CASEs (need a GGUF; skipped here)\n' "${GATED_COUNT:-n/a}"
	if [[ -n "${DOCTEST_LINE:-}" ]]; then
		printf 'doctest line      : %s\n' "$DOCTEST_LINE"
	else
		printf 'doctest line      : n/a\n'
	fi
	if [[ -n "${CTEST_SUMMARY:-}" ]]; then
		printf 'ctest line        : %s\n' "$CTEST_SUMMARY"
	else
		printf 'ctest line        : n/a\n'
	fi
	if [[ -n "${FAILED_TESTS:-}" ]]; then
		printf 'failed ctest      : %s\n' "$FAILED_TESTS"
	fi
	printf 'total wall time   : %ss\n' "$((SECONDS - START_ALL))"
	printf 'logs              : %s\n' "$LOGDIR"
	printf '===================\n'
}
trap summary EXIT

phase "preflight"
note "date: $(date -u +%FT%TZ)"
note "uname: $(uname -a)"
note "cpus: $CI_JOBS, mem: $(awk '/MemTotal/ {printf "%.1f GiB", $2/1048576}' /proc/meminfo 2>/dev/null || echo '?')"
note "disk: $(df -h /work /tmp 2>/dev/null | awk 'NR>1 {print $6" "$2" free "$4}' | tr '\n' ' ')"
id -u >/dev/null 2>&1 && note "uid: $(id -u)"

phase "dependencies"
if [[ "${SKIP_APT:-0}" == "1" ]]; then
	note "SKIP_APT=1, trusting the image toolchain"
else
	missing=()
	for tool in git cmake g++ make python3; do
		command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
	done
	if ((${#missing[@]})); then
		note "apt-get install for: ${missing[*]}"
		export DEBIAN_FRONTEND=noninteractive
		apt-get update -qq || die 3 "apt-get update failed"
		apt-get install -y -qq --no-install-recommends \
			git ca-certificates cmake build-essential python3 >>"$LOGDIR/apt.log" 2>&1 \
			|| die 3 "apt-get install failed (see $LOGDIR/apt.log)"
	else
		note "toolchain already present, no apt needed"
	fi
fi
note "cmake: $(cmake --version 2>/dev/null | head -1)"
note "g++:   $(g++ --version 2>/dev/null | head -1)"
note "git:   $(git --version 2>/dev/null)"

phase "clone $BRANCH"
mkdir -p "$(dirname "$WORKDIR")"
rm -rf "$WORKDIR"
# Shallow clone first (fast, ~1 min); GitHub serves the exact submodule SHA.
# Fall back to full history in case the pin is unreachable for a shallow fetch.
if ! git clone --depth 1 --branch "$BRANCH" --recurse-submodules --shallow-submodules \
	"$REPO_URL" "$WORKDIR" >"$LOGDIR/clone.log" 2>&1; then
	note "shallow clone failed, retrying with full history"
	rm -rf "$WORKDIR"
	git clone --branch "$BRANCH" --recurse-submodules "$REPO_URL" "$WORKDIR" \
		>>"$LOGDIR/clone.log" 2>&1 || die 3 "git clone failed (see $LOGDIR/clone.log)"
fi
cd "$WORKDIR" || die 3 "cannot cd into $WORKDIR"
REPO_SHA="$(git rev-parse --short HEAD) ($(git log -1 --format=%s | cut -c1-60))"
LLAMA_SHA="$(git -C llama.cpp rev-parse --short HEAD 2>/dev/null || echo missing)"
note "xllama @ $REPO_SHA"
note "llama.cpp @ $LLAMA_SHA"
[[ -f llama.cpp/CMakeLists.txt ]] || die 3 "llama.cpp submodule is empty"

phase "apply llama.cpp patches"
bash scripts/apply-llama-patches.sh || die 3 "scripts/apply-llama-patches.sh failed"

phase "configure ($BUILD_PRESET)"
CONFIG_START=$SECONDS
cmake --preset "$BUILD_PRESET" 2>&1 | tee "$LOGDIR/configure.log"
CONFIG_RC=${PIPESTATUS[0]}
CONFIG_SECS=$((SECONDS - CONFIG_START))
((CONFIG_RC == 0)) || die 1 "cmake --preset $BUILD_PRESET failed"

phase "build ($BUILD_PRESET, -j$CI_JOBS)"
BUILD_START=$SECONDS
cmake --build --preset "$BUILD_PRESET" -j "$CI_JOBS" 2>&1 | tee "$LOGDIR/build.log"
BUILD_RC=${PIPESTATUS[0]}
BUILD_SECS=$((SECONDS - BUILD_START))
((BUILD_RC == 0)) || die 1 "build failed (errors in $LOGDIR/build.log)"

# Opt-in cases that need a real GGUF (XLLAMA_TEST_MODEL and friends); they skip
# themselves here, so their assertions are not part of this run.
GATED_COUNT="$(grep -rh 'TEST_CASE(".*opt-in' tests/*.cpp 2>/dev/null | wc -l | tr -d ' ')"

phase "ctest"
TEST_START=$SECONDS
ctest_args=(--test-dir "build/$BUILD_PRESET" --output-on-failure --timeout "$CTEST_TIMEOUT")
if [[ -n "$CTEST_EXCLUDE" ]]; then
	note "excluding tests matching: $CTEST_EXCLUDE"
	ctest_args+=(-E "$CTEST_EXCLUDE")
fi
note "ctest ${ctest_args[*]}"
ctest "${ctest_args[@]}" 2>&1 | tee "$LOGDIR/ctest.log"
TEST_RC=${PIPESTATUS[0]}
TEST_SECS=$((SECONDS - TEST_START))
CTEST_SUMMARY="$(grep -E 'tests passed|tests failed out of' "$LOGDIR/ctest.log" | tail -1 | sed 's/^[[:space:]]*//')"
DOCTEST_LINE="$(grep -E '^\[doctest\] test cases:' "$LOGDIR/ctest.log" | tail -1)"
FAILED_TESTS="$(sed -n '/The following tests FAILED:/,/Errors while running CTest/p' "$LOGDIR/ctest.log" \
	| grep -E '^[[:space:]]+[0-9]+ - ' | sed 's/.* - //; s/ (Failed)$//' | tr '\n' ' ' | sed 's/ $//')"

((TEST_RC == 0)) || die 2 "ctest reported failures (see $LOGDIR/ctest.log)"
exit 0
