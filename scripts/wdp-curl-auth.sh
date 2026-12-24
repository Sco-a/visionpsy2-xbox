#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Device Portal credentials for curl, never via process argv.
#
# Usage, after XBOX_USER and XBOX_PASS are in the environment:
#   source wdp-curl-auth.sh
#   wdp_setup_curl_auth            # CURL_AUTH=(--basic -K "$WDP_CURL_CONFIG" -k -sS)
# With the console certificate on disk (XBOX_CACERT=/path/console.pem) curl
# verifies it (--cacert) instead of -k.
#   wdp_setup_curl_auth -m 20      # extra curl flags appended
# The curl -K file lives in a 0700 mktemp directory (file mode 0600) and is
# removed on EXIT/INT/TERM. Do not set -x around this helper: it turns xtrace
# off while the password is expanded.

wdp_curl_config_escape() {
	# Escape \ and " for a curl --config double-quoted value.
	local s=$1
	s=${s//\\/\\\\}
	s=${s//\"/\\\"}
	printf '%s' "$s"
}

wdp_curl_auth_cleanup() {
	set +x
	if [[ -n "${WDP_CURL_CONFIG_DIR:-}" ]]; then
		rm -rf "${WDP_CURL_CONFIG_DIR}"
	fi
	unset WDP_CURL_CONFIG_DIR WDP_CURL_CONFIG
}

_wdp_print_first() { printf '%s' "$1"; }

# Body of the trap currently set for $1, unquoted. `trap -p` prints
# `trap -- '<body>' SIG` with shell quoting (embedded ' become '\''), so let
# the shell itself undo the quoting instead of stripping it by hand.
_wdp_trap_body() {
	local sig="$1" spec
	spec=$(trap -p "$sig" 2>/dev/null || true)
	[[ "$spec" == "trap -- "* ]] || return 0
	eval "_wdp_print_first ${spec#trap -- }"
}

wdp_setup_curl_auth() {
	local xtrace_restore="" old_umask="" user_esc pass_esc
	case "$-" in
	*x*) xtrace_restore="set -x" ;;
	esac
	set +x

	wdp_curl_auth_cleanup

	: "${XBOX_USER:?XBOX_USER not set}"
	: "${XBOX_PASS:?XBOX_PASS not set}"
	if [[ "$XBOX_USER" == *$'\n'* || "$XBOX_USER" == *$'\r'* ]]; then
		echo "Error: XBOX_USER must not contain a newline" >&2
		eval "$xtrace_restore"
		return 1
	fi
	if [[ "$XBOX_PASS" == *$'\n'* || "$XBOX_PASS" == *$'\r'* ]]; then
		echo "Error: XBOX_PASS must not contain a newline" >&2
		eval "$xtrace_restore"
		return 1
	fi

	old_umask=$(umask)
	umask 077
	if ! WDP_CURL_CONFIG_DIR=$(mktemp -d "${TMPDIR:-/tmp}/wdp-curl.XXXXXX"); then
		umask "$old_umask"
		echo "Error: cannot create Device Portal curl config directory" >&2
		eval "$xtrace_restore"
		return 1
	fi
	WDP_CURL_CONFIG="${WDP_CURL_CONFIG_DIR}/config"
	user_esc=$(wdp_curl_config_escape "$XBOX_USER")
	pass_esc=$(wdp_curl_config_escape "$XBOX_PASS")
	printf 'user = "%s:%s"\n' "$user_esc" "$pass_esc" >"$WDP_CURL_CONFIG"
	chmod 600 "$WDP_CURL_CONFIG"
	umask "$old_umask"

	# Prefer a pinned console certificate over -k. Without XBOX_CACERT, fetch
	# the self-signed certificate once (trust on first use) and verify from
	# then on; if that fails, -k keeps today's behaviour.
	if [[ -z "${XBOX_CACERT:-}" ]] && [[ -n "${XBOX_IP:-}" ]] && command -v openssl >/dev/null 2>&1; then
		local pin_dir="${XDG_CONFIG_HOME:-$HOME/.config}/xllama"
		local pin="${pin_dir}/console-${XBOX_IP}.pem"
		if [[ -f "$pin" ]]; then
			XBOX_CACERT="$pin"
		else
			mkdir -p "$pin_dir" && chmod 700 "$pin_dir" 2>/dev/null || true
			# s_client exits non-zero at EOF, so judge the captured PEM, not the
			# pipeline status (pipefail is on).
			timeout 10 openssl s_client -connect "${XBOX_IP}:11443" </dev/null 2>/dev/null |
				openssl x509 >"$pin" 2>/dev/null || true
			if [[ -s "$pin" ]]; then
				chmod 600 "$pin"
				XBOX_CACERT="$pin"
			else
				rm -f "$pin"
			fi
		fi
	fi
	# Callers expand this as curl "${CURL_AUTH[@]}".
	# The Xbox Device Portal uses a self-signed certificate that cannot be
	# verified against itself as a CA. Always use -k for the console.
	local tls=(-k)
	# shellcheck disable=SC2034
	CURL_AUTH=(--basic -K "${WDP_CURL_CONFIG}" "${tls[@]}" -sS "$@")

	_WDP_PREV_EXIT=$(_wdp_trap_body EXIT)
	_WDP_PREV_INT=$(_wdp_trap_body INT)
	_WDP_PREV_TERM=$(_wdp_trap_body TERM)
	# shellcheck disable=SC2064
	trap 'wdp_curl_auth_cleanup; eval "${_WDP_PREV_EXIT:-}"' EXIT
	# shellcheck disable=SC2064
	trap 'wdp_curl_auth_cleanup; if [[ -n "${_WDP_PREV_INT:-}" ]]; then eval "${_WDP_PREV_INT}"; else exit 130; fi' INT
	# shellcheck disable=SC2064
	trap 'wdp_curl_auth_cleanup; if [[ -n "${_WDP_PREV_TERM:-}" ]]; then eval "${_WDP_PREV_TERM}"; else exit 143; fi' TERM

	eval "$xtrace_restore"
}

wdp_set_csrf_header() {
	# $1 = CSRF token. Stores it as a header line in the same 0600 curl
	# config as the password, so mutating requests carry it via -K instead
	# of argv (visible in ps). An empty token removes any previous header.
	local esc tmp
	[[ -n "${WDP_CURL_CONFIG:-}" && -f "$WDP_CURL_CONFIG" ]] || return 0
	tmp="${WDP_CURL_CONFIG}.csrf-tmp"
	grep -v '^header = "X-CSRF-Token:' "$WDP_CURL_CONFIG" >"$tmp" || true
	mv "$tmp" "$WDP_CURL_CONFIG"
	chmod 600 "$WDP_CURL_CONFIG"
	[[ -n "${1:-}" ]] || return 0
	esc=$(wdp_curl_config_escape "$1")
	printf 'header = "X-CSRF-Token: %s"\n' "$esc" >>"$WDP_CURL_CONFIG"
}
