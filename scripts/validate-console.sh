#!/usr/bin/env bash
# validate-console.sh — drive the xllama autopilot to validate the live XAML UI
# on Xbox with deterministic PASS/FAIL verdicts, no human at the pad.
#
# Usage:
#   source ~/.config/xllama/xbox-env
#   ./scripts/validate-console.sh <settings|gguf|longchat|kvsnap|genroom|store|all>
#   XLLAMA_CHAT_JOURNAL=/path/to/chat-cleanup.pending ./scripts/validate-console.sh cleanup
#
# cleanup retries verified removal of chats listed in XLLAMA_CHAT_JOURNAL
# (the retained chat-cleanup.pending from a failed gate). It does not run a gate.
#
# Requires: an installed xllama build with the autopilot (>= 1.1.3.0; the
# settings ops need >= 1.4.0.606) and visionpsy2-490m already in LocalState.
# Plus XBOX_IP/USER/PASS env. Seed with scripts/provision-models.sh.
#
# The wait_idle op polls every 250 ms and requires three consecutive idle
# reads. max_sampled_private_ws_mb is the max of PrivateWorkingSet sampled
# every 5 seconds, matched by package family from the installed PFN (override
# XLLAMA_PACKAGE_FAMILY). It is not a peak.
#
# Contract per subcommand: upload chats/autopilot.json + autopilot.flag,
# restart the app, poll LocalState\autopilot-done.txt, fetch xllama.log, and
# grep the log for the verdict. Exit 0 = PASS, non-zero = FAIL. The autopilot
# ends every script with a `quit` action so the app exits itself.
#
# The console is left as found (#645). Gates seed settings.json and their
# set_model / set_sampling / set_* ops persist test values, so before the first
# gate the script saves the user's settings.json (or notes there was none) and
# the EXIT handler puts it back after a verified stop, on success, failure and
# interrupt alike. When the app was running before the first gate, the handler
# relaunches it, so the LAN API comes back. `cleanup` does neither.

set -euo pipefail

: "${XBOX_IP:?XBOX_IP not set — run: source ~/.config/xllama/xbox-env}"
: "${XBOX_USER:?XBOX_USER not set}"
: "${XBOX_PASS:?XBOX_PASS not set}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEPLOY="${SCRIPT_DIR}/deploy.sh"
BASE_URL="https://${XBOX_IP}:11443"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/wdp-curl-auth.sh"
wdp_setup_curl_auth

CSRF_TOKEN=$(curl "${CURL_AUTH[@]}" "${BASE_URL}/" -o /dev/null -D - 2>/dev/null |
	sed -n 's/.*[Cc][Ss][Rr][Ff]-[Tt]oken=\([^;[:space:]]*\).*/\1/p' |
	tr -d '\r' | head -n1)
wdp_set_csrf_header "$CSRF_TOKEN"
[[ -z "$CSRF_TOKEN" ]] && echo "Warning: no CSRF token — POST/DELETE may fail" >&2

PFN=$("${DEPLOY}" pfn 2>/dev/null)
[[ -z "$PFN" ]] && {
	echo "Error: xllama not found — deploy it first" >&2
	exit 1
}

# The long-context payloads must stay under the context trimmer's budget in
# ESTIMATED tokens — BuildPrompt runs first and drops any turn over budget.
# Both constants come from the same header so the payloads track a retune.
TRIM_BUDGET=$(sed -n 's/.*kMaxPromptTokens = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
EST_CHARS_PER_TOK=$(sed -n 's/.*kEstimatedCharsPerToken = \([0-9.]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
if ! [[ "$TRIM_BUDGET" =~ ^[0-9]+$ ]] || [[ -z "$EST_CHARS_PER_TOK" ]]; then
	echo "Error: could not read kMaxPromptTokens / kEstimatedCharsPerToken from" \
		"include/xllama/routing_policy.h" >&2
	exit 1
fi
# kMaxPromptTokens is the estimate ceiling the app actually trims by, and it does
# not depend on n_predict (the reply's room is enforced later and exactly, by
# fit_prompt). trim_ceiling stays as the one place a gate asks for that number, so
# a future retune cannot leave a payload sized against a constant the app no
# longer uses — the #133 failure mode.
DEFAULT_N_CTX=$(sed -n 's/.*kDefaultNCtx = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/inference_params.h" | head -n1)
RESERVED_GEN=$(sed -n 's/.*kReservedGenerationTokens = \([0-9]\+\);.*/\1/p' \
	"${REPO_ROOT}/include/xllama/routing_policy.h" | head -n1)
if ! [[ "$DEFAULT_N_CTX" =~ ^[0-9]+$ ]] || ! [[ "$RESERVED_GEN" =~ ^[0-9]+$ ]]; then
	echo "Error: could not read kDefaultNCtx / kReservedGenerationTokens" >&2
	exit 1
fi
# trim_ceiling <n_predict> — the estimated-token budget a gate's payload must fit
# under on the shipping context, for the n_predict that gate sets.
# trim_ceiling <n_ctx> — the estimated-token ceiling a gate's payload must fit
# under. n_predict is deliberately NOT an input: the reply's room is enforced
# later and exactly, by fit_prompt.
trim_ceiling() {
	local n_ctx="$1" budget
	if ((n_ctx == DEFAULT_N_CTX)); then
		echo "$TRIM_BUDGET"
		return
	fi
	budget=$((n_ctx - RESERVED_GEN))
	((budget < 256)) && budget=256
	echo "$budget"
}

# A trial must never silently measure a different installed package.
if [[ -n "${XLLAMA_EXPECTED_PFN:-}" && "$PFN" != "$XLLAMA_EXPECTED_PFN" ]]; then
	echo "Error: installed package $PFN differs from expected $XLLAMA_EXPECTED_PFN" >&2
	exit 1
fi

TMPDIR_LOCAL=$(mktemp -d)
# set by backup_user_settings before the first gate; read by restore_user_settings
SETTINGS_BACKUP="${TMPDIR_LOCAL}/settings.user.json"
SETTINGS_USER_ABSENT=0
SETTINGS_RESTORE_PENDING=0
APP_WAS_RUNNING=0 # recorded before the first gate; console_exit relaunches when 1
TAESD_SAMPLER_PID="" # background PrivateWorkingSet sampler; killed on every exit
# shellcheck source=scripts/console-run-log.sh
source "${SCRIPT_DIR}/console-run-log.sh"
# shellcheck disable=SC1090,SC1091
source "${SCRIPT_DIR}/wdp-file-upload.sh"
# shellcheck source=scripts/console-temp-chats.sh
source "${SCRIPT_DIR}/console-temp-chats.sh"

console_exit() {
	local rc="$1" preserve=0 vae_failed=0 settings_failed=0
	trap - EXIT
	if [[ -n "${TAESD_SAMPLER_PID:-}" ]]; then
		kill "$TAESD_SAMPLER_PID" 2>/dev/null || true
		wait "$TAESD_SAMPLER_PID" 2>/dev/null || true
		TAESD_SAMPLER_PID=""
	fi
	if ! cleanup_temp_chats; then
		rc=1
		preserve=1
	fi
	if ((${SETTINGS_RESTORE_PENDING:-0})); then
		echo "  restoring the user's settings.json ..." >&2
		restore_user_settings || {
			rc=1
			preserve=1
			settings_failed=1
		}
	fi
	if ((preserve)); then
		printf '1\n' >"${TMPDIR_LOCAL}/.xllama-console-recovery" || true
		echo "  FAIL: cleanup incomplete; recovery files retained in ${TMPDIR_LOCAL}" >&2
		echo "  Retry: XLLAMA_CHAT_JOURNAL=${CHAT_JOURNAL} $0 cleanup" >&2
		if ((settings_failed)); then
			if ((SETTINGS_USER_ABSENT)); then
				echo "  settings.json restore still pending; the user had none: delete LocalState\\settings.json" >&2
			else
				echo "  settings.json restore still pending; re-upload ${SETTINGS_BACKUP} as LocalState\\settings.json" >&2
			fi
		fi
	fi
	# Leave the app as found: relaunch it when it was running before the first
	# gate. Drop any autopilot.flag first, so a gate interrupted between the flag
	# upload and its launch is not replayed by this one.
	if ((${APP_WAS_RUNNING:-0})); then
		echo "  relaunching xllama (it was running before the gates) ..." >&2
		delete_file "autopilot.flag"
		start_app
	fi
	if ((!preserve)); then
		release_original_recovery_dir
		rm -rf "$TMPDIR_LOCAL"
	fi
	# console tests extract this function without sourcing wdp-curl-auth.sh
	if declare -F wdp_curl_auth_cleanup >/dev/null 2>&1; then
		wdp_curl_auth_cleanup
	fi
	exit "$rc"
}
trap 'console_exit "$?"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

# --- WDP helpers (same idioms as bench-xbox-ort.sh) ------------------------

_curl_post_file() {
	local local_path="$1" path_param="$2" filename="${3:-}"
	wdp_upload_file_request \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}" \
		"$local_path" "$filename"
}

# upload_file <local> [remote_subdir] [remote_name]
upload_file() {
	local local_path="$1" remote_dir="${2:-}" remote_name="${3:-}"
	if [[ -n "$remote_dir" ]]; then
		"${DEPLOY}" mkdir-localstate "$PFN" "$remote_dir" >/dev/null
	fi
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	_curl_post_file "$local_path" "$path_param" "$remote_name"
}

# fetch_file <remote_name> <dest> [remote_subdir]
fetch_file() {
	local remote_name="$1" dest="$2" remote_dir="${3:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -o "$dest" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		2>/dev/null || true
}

delete_file() {
	local remote_name="$1" remote_dir="${2:-}"
	local path_param="%5CLocalState"
	[[ -n "$remote_dir" ]] && path_param="%5CLocalState%5C${remote_dir//\\/%5C}"
	curl "${CURL_AUTH[@]}" -X DELETE \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=${path_param}&filename=${remote_name}" \
		>/dev/null 2>&1 || true
}

stop_app() {
	# deploy.sh encodes the package parameter and rejects real portal errors.
	"${DEPLOY}" stop-app "$PFN" >&2 || return 1
	sleep 2
}

start_app() {
	local pfamily aumid
	# shellcheck disable=SC2001
	pfamily=$(echo "$PFN" | sed 's/_[0-9][0-9.]*_[^_]*__/_/')
	aumid=$(printf '%s!xllama' "$pfamily" | base64 | tr -d '\n')
	curl "${CURL_AUTH[@]}" -X POST -d "" \
		"${BASE_URL}/api/taskmanager/app?appid=${aumid}" >/dev/null 2>&1 || true
}

restart_app() {
	stop_app || return 1
	start_app
}

# True when <name> is absent from LocalState (HTTP 404).
file_absent() {
	local remote_name="$1" code
	code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&packagefullname=${PFN}&path=%5CLocalState&filename=${remote_name}" 2>/dev/null || echo "000")
	[[ "$code" == "404" ]]
}

# --- console state the run must leave as found (#645) -----------------------

# app_running — 0 when the installed package has a live process, 1 when it has
# none, 2 when the process list could not be read.
app_running() {
	curl "${CURL_AUTH[@]}" "${BASE_URL}/api/resourcemanager/processes" 2>/dev/null |
		PFN="$PFN" python3 -c '
import json, os, sys
try:
    procs = json.load(sys.stdin).get("Processes", [])
except Exception:
    sys.exit(2)
pfn = os.environ["PFN"]
sys.exit(0 if any(p.get("PackageFullName") == pfn for p in procs) else 1)
'
}

# record_app_state — run once before the first gate. An unreadable process list
# is reported and counts as "not running": relaunching an app the user had
# closed would be the worse surprise.
record_app_state() {
	local rc=0
	app_running || rc=$?
	case "$rc" in
	0) APP_WAS_RUNNING=1 ;;
	1) APP_WAS_RUNNING=0 ;;
	*)
		APP_WAS_RUNNING=0
		echo "  WARN: could not read the process list; xllama will not be relaunched" >&2
		;;
	esac
}

# backup_user_settings — keep the user's settings.json (or the fact that there
# was none) before any gate seeds its own. Stops the app first so the copy is
# the state on disk, not one a live app is about to rewrite. Fails closed:
# without a usable copy no gate may overwrite the file.
backup_user_settings() {
	stop_app || return 1
	: >"$SETTINGS_BACKUP"
	if file_absent "settings.json"; then
		SETTINGS_USER_ABSENT=1
	else
		SETTINGS_USER_ABSENT=0
		fetch_file "settings.json" "$SETTINGS_BACKUP"
		# fetch_file ignores HTTP errors, so a portal error body would land here.
		# The app always writes at least one of these keys.
		if ! python3 - "$SETTINGS_BACKUP" <<'PY'; then
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
keys = ("schema", "sampling", "model", "system_prompt")
sys.exit(0 if isinstance(s, dict) and any(k in s for k in keys) else 1)
PY
			echo "  FAIL: could not back up settings.json; no gate runs" >&2
			return 1
		fi
	fi
	SETTINGS_RESTORE_PENDING=1
}

# restore_user_settings — put back what backup_user_settings saw. Restores only
# after a verified stop (a live app can rewrite settings.json) and stays pending
# on any failure, so console_exit retries and keeps the copy.
restore_user_settings() {
	((SETTINGS_RESTORE_PENDING)) || return 0
	if ! stop_app; then
		echo "  WARN: stop_app failed; settings.json not restored" >&2
		return 1
	fi
	if ((SETTINGS_USER_ABSENT)); then
		delete_file "settings.json"
		if ! file_absent "settings.json"; then
			echo "  WARN: the gate's settings.json is still on the console" >&2
			return 1
		fi
	elif ! upload_file "$SETTINGS_BACKUP" "" "settings.json"; then
		echo "  WARN: settings.json not restored; the user's copy is ${SETTINGS_BACKUP}" >&2
		return 1
	fi
	SETTINGS_RESTORE_PENDING=0
	echo "  restored the user's settings.json" >&2
}

# --- failure screenshots ---------------------------------------------------
#
# Every verdict in this script comes from grepping xllama.log, and once that was
# not enough: the app died at launch with no log, no crash dump and no WER
# report, and only a Device Portal screenshot showed why — a "Sign in to start
# this app (0x8004090a)" dialog (docs/dml-metacommands-runbook.md). The
# capability was already there; the gate simply did not use it.
#
# The poll loop keeps the last two frames; they are written out only when a gate
# fails. What that is worth depends on the failure class, and the first console
# run of this feature corrected the original claim:
#   * autopilot "error:" — ApRun writes the marker WITHOUT exiting
#     (MainPage.cpp), so the app is still on screen showing the broken state.
#     This is the case the frames were built for and they deliver it.
#   * timeout — the app is alive, most likely stuck. Same.
#   * marker "ok" but the log grep rejects — every gate script ends with `quit`,
#     and that path DOES exit. Two frames were supposed to cover this by keeping
#     an earlier one; measured, they often do not. Polling is every 10 s and a
#     gate can finish in ~20 s, so both frames can land after the app is gone —
#     observed, both showing Dev Home. Do not read a Dev Home frame as a UI
#     fault; for this class the log is the evidence and the frames are a bonus.
#
# Which gates take frames DURING the run, and why it is a list rather than a
# rate. A gate that asserts a device-side duration while a screenshot is GPU
# work on the same SoC belongs here: mid-run capture would collide with the
# measurement. No current gate asserts a device-side duration, so the list is
# empty and every gate polls for frames.
#
# XLLAMA_GATE_SHOTS=0 disables capture entirely.
SHOTS_DIR="${XLLAMA_GATE_SHOTS_DIR:-${TMPDIR:-/tmp}/xllama-gate-shots}"
GATES_NO_MIDRUN_SHOTS=""
RING_MIDRUN=1

grab_screenshot() {
	local dest="$1"
	curl "${CURL_AUTH[@]}" -o "$dest" --fail "${BASE_URL}/ext/screenshot" >/dev/null 2>&1 || return 1
}

_ring_grab() {
	[[ -f "${TMPDIR_LOCAL}/ring-1.png" ]] &&
		mv -f "${TMPDIR_LOCAL}/ring-1.png" "${TMPDIR_LOCAL}/ring-0.png"
	grab_screenshot "${TMPDIR_LOCAL}/ring-1.png" || rm -f "${TMPDIR_LOCAL}/ring-1.png"
	return 0
}

# Called from the poll loop; keeps ring-0.png (older) and ring-1.png (newer).
ring_tick() {
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	((RING_MIDRUN == 1)) || return 0
	_ring_grab
}

ring_reset() { rm -f "${TMPDIR_LOCAL}/ring-0.png" "${TMPDIR_LOCAL}/ring-1.png"; }

# The frame for the moment a run ends. Taken for every gate, including the ones
# that skip mid-run frames — by then there is nothing left to perturb.
ring_tick_now() {
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	_ring_grab
}

# Persist whatever the ring holds. Called only on a failing gate.
save_fail_shots() {
	local gate="$1" saved=0 i f
	[[ "${XLLAMA_GATE_SHOTS:-1}" == "0" ]] && return 0
	for i in 0 1; do
		[[ -f "${TMPDIR_LOCAL}/ring-${i}.png" ]] || continue
		mkdir -p "$SHOTS_DIR"
		cp "${TMPDIR_LOCAL}/ring-${i}.png" "${SHOTS_DIR}/${gate}-${i}.png"
		saved=$((saved + 1))
	done
	if ((saved > 1)); then
		echo "  Screenshots of the failing run: ${SHOTS_DIR}/${gate}-*.png" \
			"(${gate}-1.png is the later frame)" >&2
	elif ((saved == 1)); then
		# Naming the missing frame would send the reader looking for a file that
		# is not there. Say which one survived instead.
		f=$([[ -f "${SHOTS_DIR}/${gate}-1.png" ]] && echo "1" || echo "0")
		echo "  One screenshot of the failing run: ${SHOTS_DIR}/${gate}-${f}.png" >&2
	else
		# Not a cadence problem: every run ends with a forced grab, so zero frames
		# means GET /ext/screenshot itself failed — console unreachable, or WDP
		# refusing. Say that, rather than blaming the sampling interval.
		echo "  No screenshot captured for ${gate}: GET /ext/screenshot failed" >&2
	fi
	# ...and the log, which for several gates is the ONLY useful evidence. A
	# kvsnap failure looks like a normal chat on screen: the defect is in the
	# prompt-token counts, not in anything visible. Under `all` the app restarts
	# per gate and truncates xllama.log, so by the time the suite ends the
	# failing gate's log is gone — which is exactly what blocked #216 from being
	# diagnosed on its first occurrence. fetch_log already sliced this run's
	# portion; keep it next to the frames.
	if [[ -f "${TMPDIR_LOCAL}/xllama.log" ]]; then
		mkdir -p "$SHOTS_DIR"
		cp "${TMPDIR_LOCAL}/xllama.log" "${SHOTS_DIR}/${gate}.log"
		echo "  App log of the failing run: ${SHOTS_DIR}/${gate}.log" >&2
	fi
}

# Poll autopilot-done.txt; echoes its content, returns non-zero on timeout.
wait_autopilot_done() {
	local timeout_s="${1:-900}" out="${TMPDIR_LOCAL}/done.txt"
	# Wall-clock deadline rather than a tick count: a poll iteration now also
	# grabs a screenshot, so "10 per iteration" would understate real elapsed
	# time and silently stretch the declared timeout.
	local start=$SECONDS deadline=$((SECONDS + timeout_s))
	echo "  Waiting for autopilot-done.txt (timeout ${timeout_s}s)..." >&2
	while ((SECONDS < deadline)); do
		: >"$out"
		fetch_file "autopilot-done.txt" "$out"
		# A real marker is "ok" or "error: ..."; a 404 body contains neither.
		if grep -qE '^(ok|error:)' "$out" 2>/dev/null; then
			echo "  Done after $((SECONDS - start))s." >&2
			# One last frame: on the "error:" path the app is still on screen
			# showing exactly what broke, and that is the frame worth having.
			ring_tick_now
			cat "$out"
			return 0
		fi
		sleep 10
		ring_tick
	done
	echo "  Timeout waiting for autopilot-done.txt" >&2
	ring_tick_now
	return 1
}

# Upload autopilot.json (from stdin) + a fresh autopilot.flag, clear stale
# markers, restart, and wait. Echoes the done-marker content.
run_autopilot() {
	local timeout_s="${1:-900}"
	reset_run_log
	cat >"${TMPDIR_LOCAL}/autopilot.json"
	printf 'go' >"${TMPDIR_LOCAL}/autopilot.flag"
	# Frames belong to one run: a gate that fails must not be handed the previous
	# gate's screenshot, which would look like evidence and be a different app state.
	ring_reset
	# Stop the app BEFORE deleting: WDP cannot unlink a file the app still holds
	# open, and delete_file swallows the failure — a previous run's lines then
	# survive into this run's log and falsify the verdict (observed: a "prompt
	# too long" from the prior gate invocation counted against the next one).
	stop_app || return 1
	delete_file "autopilot-done.txt"
	# Never unlink the log: a delayed DELETE can race the next launch.
	snapshot_run_log || return 1
	# Accept the first-run disclaimer on the app's behalf, byte-for-byte what
	# pressing "I understand" writes (MainPage.cpp ShowDisclaimerIfNeeded).
	#
	# Without it the modal is up for the WHOLE run, every run: ShowAsync() only
	# completes when someone presses the button, and there is no human at the pad
	# by design. Found by the first failure screenshot this feature produced —
	# the gate log said nothing about it, and every gate had been passing with an
	# unacknowledged dialog and the on-screen keyboard covering the UI.
	#
	# Seeding it does not weaken a gate: no gate asserts anything about the
	# disclaimer, so it was never coverage, only noise on top of the surface the
	# gates do assert. The dialog itself stays uncovered by automation, which is
	# worth knowing because it is a Store compliance item
	# (docs/release-readiness.md).
	printf '1\n' >"${TMPDIR_LOCAL}/disclaimer.accepted"
	upload_file "${TMPDIR_LOCAL}/disclaimer.accepted"
	upload_file "${TMPDIR_LOCAL}/autopilot.json"
	upload_file "${TMPDIR_LOCAL}/autopilot.flag"
	start_app
	wait_autopilot_done "$timeout_s"
}

# --- Shared provisioning helpers --------------------------------------------

# Checks the .gguf named in the bundled manifest is present in LocalState.
model_provisioned_gguf() {
	local model="$1" file
	file=$(
		python3 - "${REPO_ROOT}/uwp/models/manifest.json" "$model" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
for e in m.get("models", []):
    if e.get("name") == sys.argv[2]:
        for f in e.get("files", []):
            if f.get("filename", "").lower().endswith(".gguf"):
                print(f["filename"])
                break
        break
PY
	)
	[[ -n "$file" ]] || return 1
	local code
	code=$(curl "${CURL_AUTH[@]}" -o /dev/null -w "%{http_code}" \
		"${BASE_URL}/api/filesystem/apps/file?knownfolderid=LocalAppData&filename=${file// /%20}&packagefullname=${PFN}&path=%5CLocalState%5Cmodels%5C${model//\\/%5C}" 2>/dev/null || echo "000")
	[[ "$code" == "200" ]]
}

# --- GGUF chat -------------------------------------------------------------

validate_gguf() {
	echo "=== GGUF chat (unified) ==="
	local marker
	marker=$(
		run_autopilot 900 <<'JSON'
{"total_timeout_s": 300, "actions": [
  {"op": "set_model", "name": "visionpsy2-490m"},
  {"op": "new_chat"},
  {"op": "send", "text": "Say hello in one short sentence.", "timeout_s": 180},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	# The interactive llama.cpp session logs a distinct marker on load.
	if grep -aq 'GGUF model loaded via llama.cpp' "$log"; then
		echo "  ok: visionpsy2-490m loaded via llama.cpp (persistent session)"
	else
		echo "  FAIL: no llama.cpp GGUF session load in the log"
		verdict=1
	fi
	# The conversation this gate just created must be saved WITH A TITLE. It
	# was not, for every conversation the app ever wrote: NewChat() assigns the
	# id, so the `id.empty()` branch that also derived the title never ran, and
	# History listed everything as "(2 msgs) • today 13:20". Nothing caught it
	# because no gate looked past the log — the turn generated fine, it was the
	# saved record that was wrong. Reads the index the app wrote, not the log.
	fetch_file "index.json" "${TMPDIR_LOCAL}/gguf-index.json" "chats"
	python3 - "${TMPDIR_LOCAL}/gguf-index.json" <<'PY' || verdict=1
import json, sys
try:
    idx = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit(f"  FAIL: cannot read the chat index the app wrote: {e}")
if not isinstance(idx, list) or not idx:
    sys.exit("  FAIL: the chat index is empty — the conversation was not saved")
newest = max(idx, key=lambda e: e.get("last_modified", 0))
title = (newest.get("title") or "").strip()
if not title:
    sys.exit("  FAIL: the saved conversation has no title — History will show "
             "only a message count and a timestamp")
print(f"  ok: the conversation was saved with a title ({title!r:.60})")
PY
	[[ $verdict -eq 0 ]] && echo "GGUF chat: PASS" || echo "GGUF chat: FAIL"
	return $verdict
}

# --- #169 long-chat context shift ------------------------------------------

validate_longchat() {
	echo "=== #169 long-chat context shift ==="
	# Inject a chat whose history exceeds kMaxPromptTokens (in ESTIMATED
	# tokens; each single turn stays under budget or it would be dropped
	# whole, #133), then run turns with KV reuse on the GGUF model. The #169
	# contract: trimmed rounds stay in the reuse regime (prefill = delta, not
	# ~1800 tokens), and when the resident KV overflows n_ctx the session
	# front-drop-evicts and continues — no continuation may fall back to a
	# full re-prefill and no "context full" error may surface.
	local cid
	cid=$(register_temp_chat "ap-169-longchat") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" <<'PY'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
budget, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Please keep track of item %02d: the quick brown fox jumps over the lazy "
        "dog while the committee reviews the quarterly figures and the harbour "
        "master files a detailed report about tide tables, cargo manifests and "
        "the maintenance schedule of every crane on pier seven. ")
turns, ts = [], 1
for i in range(12):
    turns.append({"role": "user", "content": (base % i) * 3, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Noted item {i:02d}; tracking it.",
                  "ts": ts + 1, "partial": False})
    ts += 2
nchars = sum(len(m["content"]) for m in turns)
est = int(nchars / est_cpt)
if est <= budget:
    sys.exit(f"  history estimate {est} tok <= trimmer budget {budget} — no trim, no test")
conv = {"id": cid, "title": "#169 long-chat shift", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected: {len(turns)} messages, est ~{est} tok (budget {budget})")
PY
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"

	# Long user turns guarantee KV growth even when generation stops early at
	# EOG (~85 real tokens of delta per send): the ~1800-token seed plus a few
	# of these must overflow n_ctx 2048 and fire the shift.
	local longq="Please compare the tide tables, the cargo manifests and the crane maintenance schedule across the items you are tracking, and explain in detail which of them would be affected if pier seven were closed for repairs during the spring inspection window, considering both the quarterly figures the committee reviewed and the harbour master's detailed report about scheduling conflicts."
	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "visionpsy2-490m", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": 256, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Summarize item 03 in one sentence.", "timeout_s": 240},
  {"op": "send", "text": "${longq}", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 05 this time.", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 09 this time.", "timeout_s": 240},
  {"op": "send", "text": "${longq} Focus on item 11 this time.", "timeout_s": 240},
  {"op": "send", "text": "Which item mentioned pier seven?", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'context shift — evicted' "$log"; then
		echo "  ok: context shift fired ($(grep -ac 'context shift — evicted' "$log")x)"
	else
		echo "  FAIL: no context-shift line in the log"
		verdict=1
	fi
	if grep -aq 'retrying with full prefill' "$log"; then
		echo "  FAIL: a continuation fell back to a full prefill"
		verdict=1
	else
		echo "  ok: no continuation fell back to a full prefill"
	fi
	if grep -aq 'context full' "$log"; then
		echo "  FAIL: context-full error in the log"
		verdict=1
	else
		echo "  ok: no context-full error"
	fi
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#169 long-chat: PASS" || echo "#169 long-chat: FAIL"
	return $verdict
}

# --- #170b KV snapshots across a conversation switch -----------------------

validate_kvsnap() {
	echo "=== #170b KV snapshot across a conversation switch ==="
	# Leave a conversation, come back, and the history must NOT be re-read:
	# the snapshot written on the way out is restored on the way back, and the
	# #170a prefix diff turns it into a delta prefill. The measurable claim is
	# the prompt-token count of the returning turn against the cold one.
	# One-token greedy replies keep the saved prefix append-only. A completed
	# reply may be re-tokenized after trimming whitespace, requiring a rewind
	# that LFM's hybrid state cannot perform; that fallback has a separate cold
	# reference regression (test_session.cpp and validate-kv-fallback.py).
	local cid
	cid=$(register_temp_chat "ap-170b-switch") || return 1
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" <<'PY'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
budget, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Item %02d: the harbour master logged tide tables, cargo manifests and the "
        "crane maintenance schedule for pier seven. ")
turns, ts = [], 1
for i in range(8):
    turns.append({"role": "user", "content": (base % i) * 2, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Logged item {i:02d}.",
                  "ts": ts + 1, "partial": False})
    ts += 2
nchars = sum(len(m["content"]) for m in turns)
est = int(nchars / est_cpt)
# Must stay UNDER the trimmer budget: a trimmed round would muddy the signal
# with #169's shift, and this gate is about the snapshot alone.
if est >= budget:
    sys.exit(f"  history estimate {est} tok >= trimmer budget {budget} — would trim")
conv = {"id": cid, "title": "#170b switch", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected: {len(turns)} messages, est ~{est} tok (budget {budget})")
PY
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"

	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "visionpsy2-490m", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": 1, "temperature": 0.0},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Summarize item 02 in one sentence.", "timeout_s": 240},
  {"op": "new_chat"},
  {"op": "send", "text": "Say hello.", "timeout_s": 180},
  {"op": "set_sampling", "n_predict": 24, "temperature": 0.0},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Now summarize item 05 in one sentence.", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'KV state saved' "$log"; then
		echo "  ok: snapshot written on the way out"
	else
		echo "  FAIL: no snapshot was written"
		verdict=1
	fi
	if grep -aq 'KV snapshot restored' "$log"; then
		echo "  ok: snapshot restored on the way back"
	else
		echo "  FAIL: snapshot not restored"
		verdict=1
	fi
	# #216: restore can succeed while the prefix diff still full-prefills
	# (wrong snapshot contents after a save race, or hybrid rewind refuse).
	# Surface those lines so a FAIL is self-explaining next to the token count.
	if grep -aq 'KV prefix reuse none' "$log"; then
		echo "  note: prefix reuse found no common tokens after restore"
	fi
	if grep -aq 'KV rewind unsupported' "$log"; then
		echo "  note: hybrid cache refused tail rewind after restore"
	fi
	if grep -aq 'KV prefix reuse — kept' "$log"; then
		echo "  ok: prefix reuse kept tokens after restore"
	fi
	# The point of the feature: the returning turn prefills a delta, not the
	# history it prefilled cold.
	python3 - "$log" <<'PY' || verdict=1
import re, sys
toks = [int(m) for m in re.findall(r"session generate: .*?\((\d+) tok\)",
                                   open(sys.argv[1], errors="ignore").read())]
if len(toks) < 3:
    sys.exit(f"  FAIL: expected 3 prefills in the log, saw {len(toks)}: {toks}")
cold, ret = toks[0], toks[2]
print(f"  cold prefill {cold} tok -> returning prefill {ret} tok")
if ret >= cold / 4:
    sys.exit(f"  FAIL: returning turn re-read the history ({ret} vs {cold} tok)")
print(f"  ok: returning turn pays a delta ({ret} tok, {100.0 * ret / cold:.0f}% of cold)")
PY
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#170b KV snapshot: PASS" || echo "#170b KV snapshot: FAIL"
	return $verdict
}

# --- PR #193 A: a prompt past n_batch on a coding session -------------------

# Emit ~$1 chars of plausible C++ on stdout (deterministic, no randomness).
_fake_source() {
	python3 - "$1" <<'PYGEN'
import sys
target = int(sys.argv[1])
out, i = [], 0
while sum(len(l) + 1 for l in out) < target:
    out += [f"static int handler_{i:03d}(const Buffer& in, Buffer* out) {{",
            f"    if (!out || in.size() < {i} + 4) return -1;  // guard {i}",
            f"    const uint32_t tag = load_le32(in.data() + {i});",
            f"    out->append(tag ^ 0x{i:04x}u, in.size() - {i});",
            "    return 0;", "}"]
    i += 1
sys.stdout.write("\n".join(out)[:target])
PYGEN
}

# --- PR #193 C: the prompt must not eat the reply's room --------------------

validate_genroom() {
	echo "=== #193 a full context still leaves room for the whole reply ==="
	# The regression this pins: the trimmer ceiling reserved a flat 250 tokens
	# while the UI default n_predict is 512, and the generation loop clamps
	# n_predict to what the context has left — so a prompt sitting on the old
	# 1800-token ceiling got a reply cut at ~248 tokens, silently. Asserting the
	# ARITHMETIC (prefill + n_predict <= n_ctx) instead of the answer's length
	# keeps the verdict independent of whether this small model feels talkative.
	local cid
	cid=$(register_temp_chat "ap-193-genroom") || return 1
	local n_predict=512
	fetch_chat_index "${TMPDIR_LOCAL}/existing-index.json" || return 1
	python3 - "$TMPDIR_LOCAL" "$cid" "$(trim_ceiling "$DEFAULT_N_CTX")" "$EST_CHARS_PER_TOK" "$n_predict" <<'PYROOM'
import json, sys
tmp, cid = sys.argv[1], sys.argv[2]
ceiling, est_cpt = int(sys.argv[3]), float(sys.argv[4])
base = ("Item %02d: the harbour master logged tide tables, cargo manifests and the "
        "crane maintenance schedule for pier seven, then filed the quarterly "
        "figures the committee had asked for. ")
turns, ts = [], 1
for i in range(20):
    turns.append({"role": "user", "content": (base % i) * 3, "ts": ts, "partial": False})
    turns.append({"role": "assistant", "content": f"Logged item {i:02d}.",
                  "ts": ts + 1, "partial": False})
    ts += 2
est = int(sum(len(m["content"]) for m in turns) / est_cpt)
if est <= ceiling:
    sys.exit(f"  FAIL: history estimate {est} tok <= ceiling {ceiling} — the trimmer "
             "would not engage, so this gate would prove nothing")
conv = {"id": cid, "title": "#193 generation room", "messages": turns}
open(f"{tmp}/{cid}.json", "w").write(json.dumps(conv, ensure_ascii=False))
entry = {"id": cid, "title": conv["title"], "last_modified": ts, "n_messages": len(turns)}
try:
    idx = json.load(open(f"{tmp}/existing-index.json"))
    if not isinstance(idx, list):
        idx = []
except Exception:
    idx = []
idx = [e for e in idx if e.get("id") != cid]
idx.insert(0, entry)
open(f"{tmp}/index.json", "w").write(json.dumps(idx, ensure_ascii=False))
print(f"  injected {len(turns)} messages, est ~{est} tok (ceiling {ceiling} at n_predict {sys.argv[5]})")
PYROOM
	upload_file "${TMPDIR_LOCAL}/${cid}.json" "chats"
	upload_file "${TMPDIR_LOCAL}/index.json" "chats"
	local marker
	marker=$(
		run_autopilot 900 <<JSON
{"total_timeout_s": 800, "actions": [
  {"op": "set_model", "name": "visionpsy2-490m", "timeout_s": 300},
  {"op": "set_kv_reuse", "enabled": true},
  {"op": "set_sampling", "n_predict": ${n_predict}, "temperature": 0.7},
  {"op": "load_chat", "id": "${cid}"},
  {"op": "send", "text": "Write a detailed handover note about pier seven for the next shift.", "timeout_s": 400},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	# The exact budget must have run at all — this line is the whole enforcement
	# point (xllama::fit_prompt in the turn worker), so its absence means the turn
	# went out unbudgeted no matter what the numbers below say.
	if grep -aq 'prompt budget:' "$log"; then
		echo "  ok: $(grep -a 'prompt budget:' "$log" | head -1 | sed 's/.*prompt budget: //')"
	else
		echo "  FAIL: no 'prompt budget:' line — the exact fit never ran"
		verdict=1
	fi
	# And the ceiling has to have bound somewhere, or the payload was too small to
	# prove anything: either the estimate dropped turns or the exact pass did.
	if grep -aqE 'context trimmed \(estimate\): dropped|prompt budget: .* dropped [1-9]' "$log"; then
		echo "  ok: history was trimmed (the budget was binding, as intended)"
	else
		echo "  FAIL: nothing was dropped — the injected history did not fill the context"
		verdict=1
	fi
	python3 - "$log" "$DEFAULT_N_CTX" "$n_predict" <<'PYROOM' || verdict=1
import re, sys
log, n_ctx, n_predict = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
text = open(log, errors="ignore").read()
toks = [int(m) for m in re.findall(r"session generate: .*?\((\d+) tok\)", text)]
gen = [int(m) for m in re.findall(r"session generate: n=(\d+)", text)]
if not toks:
    sys.exit("  FAIL: no llama prefill line in the log")
first = toks[0]
print(f"  first prefill {first} tok, generated {gen[:3]}")
room = n_ctx - first
if room < n_predict:
    sys.exit(f"  FAIL: the prompt left {room} tokens for a {n_predict}-token reply "
             f"({first} + {n_predict} > n_ctx {n_ctx}) — the reply would be cut silently")
print(f"  ok: {room} tokens left for the reply, >= the requested {n_predict}")
PYROOM
	remove_chat "${cid}"
	[[ $verdict -eq 0 ]] && echo "#193 generation room: PASS" || echo "#193 generation room: FAIL"
	return $verdict
}

# --- settings ops (sampling / KV-reuse / system_prompt) ---------------------

# The Settings dialog is unreachable in Dev Mode (no text input, #117), so the
# only way to prove the preference writers work end-to-end is to drive them
# through the autopilot and read back the persisted settings.json.
validate_settings() {
	echo "=== settings ops (sampling / kv_reuse / system_prompt) ==="
	if ! model_provisioned_gguf "visionpsy2-490m"; then
		echo "  FAIL: visionpsy2-490m is not in LocalState\\models\\"
		echo "  Seed it first:  ./scripts/provision-models.sh visionpsy2-490m"
		echo "settings ops: FAIL"
		return 1
	fi
	# Seed a baseline that differs from every target value below, so each op has
	# to do real work — a no-op would leave the baseline behind and fail.
	cat >"${TMPDIR_LOCAL}/settings.json" <<'JSON'
{
  "system_prompt": "You are a helpful AI assistant.",
  "model": "visionpsy2-490m",
  "kv_reuse": true,
  "sampling": {"temperature": 0.8, "top_p": 0.9, "top_k": 40, "repetition_penalty": 1.1, "n_predict": 256}
}
JSON
	upload_file "${TMPDIR_LOCAL}/settings.json"

	local marker
	marker=$(
		run_autopilot 300 <<'JSON'
{"total_timeout_s": 120, "actions": [
  {"op": "set_sampling", "temperature": 0.55, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.25, "n_predict": 128},
  {"op": "set_kv_reuse", "enabled": false},
  {"op": "set_system_prompt", "text": "You are a terse assistant."},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	local log verdict=0
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	local op
	for op in set_sampling set_kv_reuse set_system_prompt; do
		if grep -aq "\[autopilot\] action .* ${op} end" "$log"; then
			echo "  ok: ${op} dispatched"
		else
			echo "  FAIL: no '${op} end' line in the log"
			verdict=1
		fi
	done

	# Read back the persisted state — the ops call SaveSettings(), so every
	# target value must be on disk after the app has quit.
	fetch_file "settings.json" "${TMPDIR_LOCAL}/settings-after.json"
	if ! python3 - "${TMPDIR_LOCAL}/settings-after.json" <<'PY'; then
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception as e:
    print(f"  FAIL: settings.json unreadable after the run: {e}")
    sys.exit(1)
smp = s.get("sampling", {})
# kind: "exact" for bool/int (identity-strict for bools), "near" for floats
# (settings.json is written with %.2f, so compare with a tolerance).
want = [
    ("kv_reuse", s.get("kv_reuse"), False, "exact"),
    ("temperature", smp.get("temperature"), 0.55, "near"),
    ("top_p", smp.get("top_p"), 0.8, "near"),
    ("top_k", smp.get("top_k"), 20, "exact"),
    ("repetition_penalty", smp.get("repetition_penalty"), 1.25, "near"),
    ("n_predict", smp.get("n_predict"), 128, "exact"),
    # Seeded "You are a helpful AI assistant." above, so a no-op op fails.
    ("system_prompt", s.get("system_prompt"), "You are a terse assistant.", "exact"),
]
rc = 0
for name, got, exp, kind in want:
    if kind == "exact":
        ok = type(got) is type(exp) and got == exp
    else:
        ok = isinstance(got, (int, float)) and not isinstance(got, bool) \
            and abs(got - exp) < 1e-4
    print(f"  {'ok' if ok else 'FAIL'}: {name} = {got!r} (want {exp!r})")
    if not ok:
        rc = 1
sys.exit(rc)
PY
		verdict=1
	fi

	[[ $verdict -eq 0 ]] && echo "settings ops: PASS" || echo "settings ops: FAIL"
	return $verdict
}

# --- Store SKU smoke (not part of `all`) -----------------------------------
#
# Chat + in-app catalogue download on the retail SKU. Headless flags are
# compiled out, so this is autopilot-only. Same package identity as Dev: install
# with `install-latest-build.sh --store` (uninstalls first, wipes LocalState).
# Restore with `install-latest-build.sh main --provision`.
# SSOT: docs/release-readiness.md.

validate_store() {
	echo "=== Store SKU smoke (chat + catalogue download) ==="
	local marker log verdict=0

	echo "  -- first-run catalogue download + GGUF chat (visionpsy2-490m)"
	marker=$(
		run_autopilot 900 <<'JSON'
{"total_timeout_s": 850, "actions": [
  {"op": "new_chat"},
  {"op": "send", "text": "Say hello in one short sentence.", "timeout_s": 240},
  {"op": "quit"}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	log=$(fetch_log) || return 1
	[[ "$marker" == "ok" ]] || {
		echo "  FAIL: autopilot did not finish ok"
		verdict=1
	}
	if grep -aq 'EnsureModel: downloading' "$log"; then
		if grep -aq 'EnsureModel: download complete' "$log"; then
			echo "  ok: catalogue download of the default chat model completed"
		else
			echo "  FAIL: download started but did not complete"
			verdict=1
		fi
	elif grep -aq "EnsureModel: 'visionpsy2-490m' already provisioned" "$log"; then
		echo "  ok: visionpsy2-490m already on device (install start-app finished the download)"
	else
		echo "  FAIL: no catalogue download and no already-provisioned line"
		verdict=1
	fi
	if grep -aq 'GGUF model loaded via llama.cpp' "$log"; then
		echo "  ok: visionpsy2-490m loaded via llama.cpp"
	else
		echo "  FAIL: no llama.cpp GGUF session load in the log"
		verdict=1
	fi
	fetch_file "index.json" "${TMPDIR_LOCAL}/store-index.json" "chats"
	python3 - "${TMPDIR_LOCAL}/store-index.json" <<'PY' || verdict=1
import json, sys
try:
    idx = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as e:
    sys.exit(f"  FAIL: cannot read the chat index the app wrote: {e}")
if not isinstance(idx, list) or not idx:
    sys.exit("  FAIL: the chat index is empty — the conversation was not saved")
newest = max(idx, key=lambda e: e.get("last_modified", 0))
title = (newest.get("title") or "").strip()
if not title:
    sys.exit("  FAIL: the saved conversation has no title")
print(f"  ok: the conversation was saved with a title ({title!r:.60})")
PY

	echo "  -- SKU fingerprint: set_api must be rejected"
	marker=$(
		run_autopilot 180 <<'JSON'
{"total_timeout_s": 120, "actions": [
  {"op": "set_api", "enabled": true, "port": 11434}
]}
JSON
	) || true
	echo "  autopilot: ${marker}"
	if [[ "$marker" == *"LAN API not available in Store SKU"* ]]; then
		echo "  ok: set_api rejected (Store SKU)"
	else
		echo "  FAIL: expected Store SKU to reject set_api (got: ${marker})"
		echo "  If this is the Dev SKU, install with: ./scripts/install-latest-build.sh --store"
		verdict=1
	fi

	[[ $verdict -eq 0 ]] && echo "Store SKU smoke: PASS" || echo "Store SKU smoke: FAIL"
	return $verdict
}

# --- dispatch --------------------------------------------------------------

# One place where a gate's exit status decides whether its screenshots are kept.
run_gate() {
	local name="$1" fn="$2" rc=0
	RING_MIDRUN=1
	[[ "$GATES_NO_MIDRUN_SHOTS" == *" ${name} "* ]] && RING_MIDRUN=0
	# Drop this gate's frames from a PREVIOUS invocation before running it. A
	# gate that now passes would otherwise leave yesterday's failure sitting in
	# SHOTS_DIR, and the next person to look would read it as evidence of the
	# run they just did.
	rm -f "${SHOTS_DIR}/${name}-"*.png
	# And drop the in-flight ring, which run_autopilot also does — but a gate can
	# fail its preflight and never get there. That happened on the first console
	# run of this feature: a gate bailed on a missing model, and the frames it
	# published were the previous gate's, showing Dev Home after that gate's own
	# `quit`. Evidence attributed to the wrong run is worse than no evidence.
	ring_reset
	"$fn" || rc=$?
	((rc != 0)) && save_fail_shots "$name"
	cleanup_temp_chats || rc=1
	return $rc
}

usage() {
	echo "Usage: $0 <settings|gguf|longchat|kvsnap|genroom|store|all|cleanup>" >&2
	echo "  cleanup — retry verified removal of chats listed in XLLAMA_CHAT_JOURNAL" >&2
	echo "            (the retained chat-cleanup.pending from a failed gate)" >&2
}

CMD="${1:-}"
# Before any gate touches the console (#645). The app state is read before
# backup_user_settings stops the app. cleanup and usage touch neither.
case "$CMD" in
settings | gguf | longchat | kvsnap | genroom | store | all)
	record_app_state
	backup_user_settings || exit 1
	;;
esac
case "$CMD" in
cleanup) cleanup_temp_chats ;;
settings) run_gate settings validate_settings ;;
gguf) run_gate gguf validate_gguf ;;
longchat) run_gate longchat validate_longchat ;;
kvsnap) run_gate kvsnap validate_kvsnap ;;
genroom) run_gate genroom validate_genroom ;;
store)
	# Two-line arm on purpose: check-coherence.py treats `name) run_gate` on
	# one line as a hardware gate in `all`. Store smoke is a separate SKU.
	run_gate store validate_store
	;;
all)
	rc=0
	if ! model_provisioned_gguf "visionpsy2-490m"; then
		echo "  WARN: visionpsy2-490m missing — launch the app once for catalogue download"
	fi
	run_gate settings validate_settings || rc=1
	run_gate gguf validate_gguf || rc=1
	run_gate longchat validate_longchat || rc=1
	run_gate kvsnap validate_kvsnap || rc=1
	run_gate genroom validate_genroom || rc=1
	echo
	echo "=== summary ==="
	[[ $rc -eq 0 ]] && echo "ALL PASS" || echo "SOME FAILED (exit ${rc})"
	exit $rc
	;;
*)
	usage
	exit 1
	;;
esac
