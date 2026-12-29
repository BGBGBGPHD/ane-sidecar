#!/usr/bin/env sh
# Register the current workspace directory with the shared ane-sidecar UDS daemon if running.
# Zero-Python implementation; always exits 0 so agent hooks are never blocked or disrupted.
set -eu

WS="${PWD:-}"
if [ -z "${WS}" ] || [ ! -d "${WS}" ]; then
    exit 0
fi

BIN=""
if command -v ane-sidecar >/dev/null 2>&1; then
    BIN="$(command -v ane-sidecar)"
elif [ -x "${HOME}/.local/bin/ane-sidecar" ]; then
    BIN="${HOME}/.local/bin/ane-sidecar"
fi

if [ -n "${BIN}" ]; then
    "${BIN}" register-workspace "${WS}" --quiet >/dev/null 2>&1 || true
fi

exit 0
