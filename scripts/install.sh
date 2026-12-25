#!/usr/bin/env bash
set -euo pipefail

# ANE-Sidecar installer for Apple Silicon macOS.
# Builds the native Rust binary, installs it on PATH, optionally converts
# starter CoreML ANE models via uv, and optionally installs a launchd daemon.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SKIP_MODELS=0
WITH_INT8=0
INSTALL_DAEMON=0
PREFIX=""

PLIST_LABEL="com.ane-sidecar.daemon"
PLIST_TEMPLATE="${REPO_ROOT}/scripts/${PLIST_LABEL}.plist"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_DEST="${LAUNCH_AGENTS_DIR}/${PLIST_LABEL}.plist"
LOG_DIR="${HOME}/Library/Logs"
LOG_FILE="${LOG_DIR}/ane-sidecar.log"

log() {
    printf '[ane-sidecar] %s\n' "$*"
}

warn() {
    printf '[ane-sidecar] WARNING: %s\n' "$*" >&2
}

die() {
    printf '[ane-sidecar] ERROR: %s\n' "$*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: scripts/install.sh [OPTIONS]

Options:
  --skip-models     Skip converter venv setup and CoreML model conversion
  --with-int8       Also convert INT8 quantized bge-small-en-v1.5-int8
  --install-daemon  Install and load ~/Library/LaunchAgents/com.ane-sidecar.daemon.plist
  --prefix <dir>    Install binary to <dir>/bin/ane-sidecar
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-models)
            SKIP_MODELS=1
            shift
            ;;
        --with-int8)
            WITH_INT8=1
            shift
            ;;
        --install-daemon)
            INSTALL_DAEMON=1
            shift
            ;;
        --prefix)
            [[ $# -ge 2 && -n "${2}" ]] || die "--prefix requires a directory argument"
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            PREFIX="${1#*=}"
            [[ -n "${PREFIX}" ]] || die "--prefix requires a non-empty directory argument"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "Unknown option: $1 (use --help for usage)"
            ;;
    esac
done

# 1. Platform verification (macOS + Apple Silicon arm64)
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Darwin" ]]; then
    die "ane-sidecar requires macOS (detected: ${OS_NAME})."
fi
if [[ "${ARCH_NAME}" != "arm64" ]]; then
    die "ane-sidecar requires Apple Silicon (arm64) (detected: ${ARCH_NAME})."
fi
log "Verified platform: macOS (${ARCH_NAME})"

# 2. Ensure cargo / rustup bin directory is on PATH
export PATH="${HOME}/.cargo/bin:${PATH}"
if ! command -v cargo >/dev/null 2>&1; then
    die "Rust toolchain (cargo) not found. Install it via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
fi
log "Using cargo: $(command -v cargo) ($(cargo --version))"

# 3. Build release binary
log "Building release binary (cargo build --release --bin ane-sidecar)..."
(
    cd "${REPO_ROOT}"
    cargo build --release --bin ane-sidecar
)
BUILT_BIN="${REPO_ROOT}/target/release/ane-sidecar"
[[ -x "${BUILT_BIN}" ]] || die "Expected built binary at ${BUILT_BIN}, but it was not found."

# 4. Determine install directory & install atomically
if [[ -n "${PREFIX}" ]]; then
    INSTALL_DIR="${PREFIX%/}/bin"
    mkdir -p "${INSTALL_DIR}"
elif [[ -d "/usr/local/bin" && -w "/usr/local/bin" ]]; then
    INSTALL_DIR="/usr/local/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
    mkdir -p "${INSTALL_DIR}"
fi

INSTALL_PATH="${INSTALL_DIR}/ane-sidecar"
TMP_BIN="${INSTALL_DIR}/.ane-sidecar.tmp.$$"
install -m 755 "${BUILT_BIN}" "${TMP_BIN}"
mv -f "${TMP_BIN}" "${INSTALL_PATH}"
log "Installed binary to ${INSTALL_PATH}"

NEED_PATH_HINT=0
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) NEED_PATH_HINT=1 ;;
esac

if [[ "${NEED_PATH_HINT}" -eq 1 ]]; then
    warn "${INSTALL_DIR} is not currently in your PATH."
    warn "Add it to your shell profile (e.g. ~/.zshrc):"
    printf '    export PATH="%s:$PATH"\n' "${INSTALL_DIR}" >&2
fi

# 5. Optional model conversion via uv
if [[ "${SKIP_MODELS}" -eq 0 ]]; then
    export PATH="${PATH}:${HOME}/.local/bin"
    if command -v uv >/dev/null 2>&1; then
        VENV_DIR="${REPO_ROOT}/converter/.venv"
        VENV_PY="${VENV_DIR}/bin/python"
        if [[ ! -x "${VENV_PY}" ]]; then
            log "Creating converter virtual environment at ${VENV_DIR}..."
            uv venv "${VENV_DIR}" --python 3.12 || uv venv "${VENV_DIR}"
        fi
        log "Installing converter dependencies..."
        uv pip install --python "${VENV_PY}" -e "${REPO_ROOT}/converter"

        log "Converting starter model: bge-small-en-v1.5..."
        "${VENV_PY}" "${REPO_ROOT}/converter/convert.py" --model bge-small-en-v1.5

        log "Converting starter model: ms-marco-minilm-l6..."
        "${VENV_PY}" "${REPO_ROOT}/converter/convert.py" --model ms-marco-minilm-l6

        if [[ "${WITH_INT8}" -eq 1 ]]; then
            log "Converting INT8 quantized model: bge-small-en-v1.5-int8..."
            "${VENV_PY}" "${REPO_ROOT}/converter/convert.py" \
                --model bge-small-en-v1.5 \
                --quantize int8 \
                --out-name bge-small-en-v1.5-int8
        fi
    else
        warn "uv not found; skipping automatic CoreML model conversion."
        warn "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
        warn "Then re-run or convert manually:"
        printf '    uv venv "%s/converter/.venv" --python 3.12\n' "${REPO_ROOT}" >&2
        printf '    uv pip install --python "%s/converter/.venv/bin/python" -e "%s/converter"\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
        printf '    "%s/converter/.venv/bin/python" "%s/converter/convert.py" --model bge-small-en-v1.5\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
        printf '    "%s/converter/.venv/bin/python" "%s/converter/convert.py" --model ms-marco-minilm-l6\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
        if [[ "${WITH_INT8}" -eq 1 ]]; then
            printf '    "%s/converter/.venv/bin/python" "%s/converter/convert.py" --model bge-small-en-v1.5 --quantize int8 --out-name bge-small-en-v1.5-int8\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
        fi
    fi
else
    log "Skipping model conversion (--skip-models)."
fi

# 6. Optional LaunchAgent daemon installation
if [[ "${INSTALL_DAEMON}" -eq 1 ]]; then
    [[ -f "${PLIST_TEMPLATE}" ]] || die "LaunchAgent template not found at ${PLIST_TEMPLATE}"
    mkdir -p "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"

    PLIST_CONTENT="$(<"${PLIST_TEMPLATE}")"
    PLIST_CONTENT="${PLIST_CONTENT//__BIN_PATH__/${INSTALL_PATH}}"
    PLIST_CONTENT="${PLIST_CONTENT//__HOME__/${HOME}}"
    printf '%s\n' "${PLIST_CONTENT}" > "${PLIST_DEST}"

    if command -v plutil >/dev/null 2>&1; then
        plutil -lint "${PLIST_DEST}" >/dev/null
    fi

    if launchctl list "${PLIST_LABEL}" >/dev/null 2>&1; then
        log "Unloading existing LaunchAgent ${PLIST_LABEL}..."
        launchctl unload "${PLIST_DEST}" >/dev/null 2>&1 || true
    fi

    log "Loading LaunchAgent ${PLIST_DEST}..."
    launchctl load -w "${PLIST_DEST}"
    log "Daemon installed. Logs: ${LOG_FILE}"
fi

# 7. Next steps
cat <<EOF

Installation complete!
  Binary: ${INSTALL_PATH}

Next steps:
  1. Verify ANE placement (0 GPU ops):
     ane-sidecar audit

  2. Watch live ANE / GPU telemetry:
     ane-sidecar top

  3. Open the local dashboard:
     http://127.0.0.1:8765/dashboard
EOF

if [[ "${INSTALL_DAEMON}" -eq 0 ]]; then
    cat <<'EOF'
     (Start the server with: ane-sidecar serve)
EOF
fi

cat <<'EOF'

  4. Register with Claude Code (MCP):
     claude mcp add ane-sidecar -- ane-sidecar mcp --workspace .
EOF
