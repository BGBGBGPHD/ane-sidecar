#!/usr/bin/env sh
# Register the current workspace directory with the shared ane-sidecar UDS daemon if running.
# Always exits 0 so agent hooks are never blocked or disrupted.
set -eu

SOCK="${ANE_SIDECAR_DAEMON_SOCK:-${HOME}/.ane-sidecar/daemon.sock}"
if [ ! -S "${SOCK}" ]; then
    exit 0
fi

WS="${PWD:-}"
if [ -z "${WS}" ] || [ ! -d "${WS}" ]; then
    exit 0
fi

if command -v python3 >/dev/null 2>&1; then
    python3 - "${SOCK}" "${WS}" <<'PY' >/dev/null 2>&1 || true
import json, socket, sys

sock_path, workspace = sys.argv[1], sys.argv[2]
payload = json.dumps({
    "jsonrpc": "2.0",
    "id": "hook_reg",
    "method": "ane/register_workspace",
    "params": {"path": workspace, "watch": True, "set_default": False},
}) + "\n"
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.settimeout(1.5)
    s.connect(sock_path)
    s.sendall(payload.encode("utf-8"))
    s.recv(4096)
PY
fi

exit 0
