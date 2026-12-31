#!/usr/bin/env sh
set -eu

# ANE-Sidecar standalone installer for Apple Silicon macOS.
# Works both via `curl -fsSL ... | sh` (no git clone, no Rust, no Python required)
# and when run directly from a local source checkout.

REPO_SLUG="BGBGBGPHD/ane-sidecar"
VERSION="${ANE_SIDECAR_VERSION:-}"
FROM_SOURCE=0
SKIP_MODELS=0
WITH_ZH=0
WITH_INT8=0
INSTALL_DAEMON=0
PREFIX=""

PLIST_LABEL="com.ane-sidecar.daemon"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_DEST="${LAUNCH_AGENTS_DIR}/${PLIST_LABEL}.plist"
LOG_DIR="${HOME}/Library/Logs"
LOG_FILE="${LOG_DIR}/ane-sidecar.log"

TMP_DIR=""
cleanup() {
    if [ -n "${TMP_DIR}" ] && [ -d "${TMP_DIR}" ]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT INT TERM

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
Usage: install.sh [OPTIONS]

Install ane-sidecar on Apple Silicon macOS (no Xcode required).
Works standalone via `curl -fsSL .../scripts/install.sh | sh` or inside a local repo.

Options:
  --version <tag>   Install a specific GitHub Release tag (e.g. v0.1.0; default: latest)
  --from-source     Build from the local repository checkout using cargo
  --zh              Pull Chinese 4D models (bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d)
  --with-int8       Also pull compact W8A16 INT8 model (bge-small-en-v1.5-int8)
  --skip-models     Skip downloading starter CoreML ANE models
  --install-daemon  Install and load ~/Library/LaunchAgents/com.ane-sidecar.daemon.plist
  --prefix <dir>    Install binary to <dir>/bin/ane-sidecar
  -h, --help        Show this help message
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] && [ -n "$2" ] || die "--version requires a release tag argument"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#*=}"
            [ -n "${VERSION}" ] || die "--version requires a non-empty release tag"
            shift
            ;;
        --from-source)
            FROM_SOURCE=1
            shift
            ;;
        --zh)
            WITH_ZH=1
            shift
            ;;
        --with-int8)
            WITH_INT8=1
            shift
            ;;
        --skip-models)
            SKIP_MODELS=1
            shift
            ;;
        --install-daemon)
            INSTALL_DAEMON=1
            shift
            ;;
        --prefix)
            [ $# -ge 2 ] && [ -n "$2" ] || die "--prefix requires a directory argument"
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            PREFIX="${1#*=}"
            [ -n "${PREFIX}" ] || die "--prefix requires a non-empty directory argument"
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
if [ "${OS_NAME}" != "Darwin" ]; then
    die "ane-sidecar requires macOS (detected: ${OS_NAME})."
fi
if [ "${ARCH_NAME}" != "arm64" ]; then
    die "ane-sidecar requires Apple Silicon (arm64) (detected: ${ARCH_NAME})."
fi
log "Verified platform: macOS (${ARCH_NAME})"

# 2. Detect optional local source checkout (safe when piped via curl | sh)
REPO_ROOT=""
case "$0" in
    *install.sh)
        if [ -f "$0" ]; then
            SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
            CANDIDATE="$(cd "${SCRIPT_DIR}/.." && pwd)"
            if [ -f "${CANDIDATE}/Cargo.toml" ] && [ -f "${CANDIDATE}/crates/ane-cli/Cargo.toml" ]; then
                REPO_ROOT="${CANDIDATE}"
            fi
        fi
        ;;
esac

# 3. Determine install directory
if [ -n "${PREFIX}" ]; then
    INSTALL_DIR="${PREFIX%/}/bin"
    mkdir -p "${INSTALL_DIR}"
elif [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ]; then
    INSTALL_DIR="/usr/local/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
    mkdir -p "${INSTALL_DIR}"
fi
INSTALL_PATH="${INSTALL_DIR}/ane-sidecar"

install_binary_atomic() {
    src_bin="$1"
    tmp_bin="${INSTALL_DIR}/.ane-sidecar.tmp.$$"
    install -m 755 "${src_bin}" "${tmp_bin}"
    mv -f "${tmp_bin}" "${INSTALL_PATH}"
    log "Installed binary to ${INSTALL_PATH}"
}

download_prebuilt_binary() {
    if ! command -v curl >/dev/null 2>&1; then
        warn "curl not found; cannot download prebuilt release binary."
        return 1
    fi

    if [ -n "${VERSION}" ]; then
        TAG="${VERSION}"
    else
        RELEASES_URL="https://api.github.com/repos/${REPO_SLUG}/releases?per_page=20"
        RELEASES_JSON="$(curl -fsSL "${RELEASES_URL}" 2>/dev/null || true)"
        if [ -n "${RELEASES_JSON}" ]; then
            if command -v python3 >/dev/null 2>&1; then
                TAG="$(printf '%s' "${RELEASES_JSON}" | python3 -c '
import json, re, sys
try:
    rels = json.load(sys.stdin)
except Exception:
    rels = []
for r in rels:
    if r.get("draft") or r.get("prerelease"):
        continue
    t = str(r.get("tag_name") or "")
    if re.match(r"^v[0-9]+\.[0-9]+\.[0-9]+", t):
        print(t)
        break
' 2>/dev/null || true)"
            else
                TAG="$(printf '%s' "${RELEASES_JSON}" | tr ',' '\n' | sed -n 's/.*"tag_name":[[:space:]]*"\(v[0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*[^"]*\)".*/\1/p' | head -n 1 || true)"
            fi
        fi
        if [ -z "${TAG}" ]; then
            API_URL="https://api.github.com/repos/${REPO_SLUG}/releases/latest"
            TAG="$(curl -fsSL "${API_URL}" 2>/dev/null | sed -n 's/.*"tag_name":[[:space:]]*"\(v[0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*[^"]*\)".*/\1/p' | head -n 1 || true)"
        fi
        if [ -z "${TAG}" ]; then
            warn "No published semver GitHub Release (vX.Y.Z) found for ${REPO_SLUG}."
            return 1
        fi
    fi

    PKG_NAME="ane-sidecar-${TAG}-aarch64-apple-darwin"
    BASE_URL="https://github.com/${REPO_SLUG}/releases/download/${TAG}"
    TAR_URL="${BASE_URL}/${PKG_NAME}.tar.gz"
    SUMS_URL="${BASE_URL}/SHA256SUMS.txt"

    TMP_DIR="$(mktemp -d)"
    TAR_PATH="${TMP_DIR}/${PKG_NAME}.tar.gz"
    SUMS_PATH="${TMP_DIR}/SHA256SUMS.txt"

    log "Downloading prebuilt binary ${PKG_NAME}..."
    if ! curl -fsSL --retry 2 -o "${TAR_PATH}" "${TAR_URL}"; then
        warn "Failed to download ${TAR_URL}."
        return 1
    fi

    if curl -fsSL --retry 1 -o "${SUMS_PATH}" "${SUMS_URL}" 2>/dev/null; then
        EXPECTED_SHA="$(awk -v f="${PKG_NAME}.tar.gz" '$2 == f || $2 == "*"f || $2 == "./"f { print $1; exit }' "${SUMS_PATH}")"
        if [ -n "${EXPECTED_SHA}" ]; then
            ACTUAL_SHA="$(shasum -a 256 "${TAR_PATH}" | awk '{ print $1 }')"
            if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
                die "SHA-256 mismatch for ${PKG_NAME}.tar.gz (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})"
            fi
            log "Verified SHA-256 checksum for ${PKG_NAME}.tar.gz"
        fi
    else
        warn "SHA256SUMS.txt unavailable for ${TAG}; continuing without checksum check."
    fi

    EXTRACT_DIR="${TMP_DIR}/extract"
    mkdir -p "${EXTRACT_DIR}"
    tar -xzf "${TAR_PATH}" -C "${EXTRACT_DIR}"

    BIN_CANDIDATE="${EXTRACT_DIR}/${PKG_NAME}/ane-sidecar"
    if [ ! -x "${BIN_CANDIDATE}" ]; then
        warn "Expected executable not found in archive: ${BIN_CANDIDATE}"
        return 1
    fi

    install_binary_atomic "${BIN_CANDIDATE}"
    return 0
}

build_from_source() {
    [ -n "${REPO_ROOT}" ] || die "Cannot build from source: run inside a local ane-sidecar checkout, or omit --from-source."
    export PATH="${HOME}/.cargo/bin:${PATH}"
    if ! command -v cargo >/dev/null 2>&1; then
        die "Rust toolchain (cargo) not found. Install it via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
    fi
    log "Building release binary from ${REPO_ROOT}..."
    (
        cd "${REPO_ROOT}"
        cargo build --release --bin ane-sidecar
    )
    BUILT_BIN="${REPO_ROOT}/target/release/ane-sidecar"
    [ -x "${BUILT_BIN}" ] || die "Expected built binary at ${BUILT_BIN}, but it was not found."
    install_binary_atomic "${BUILT_BIN}"
}

# 4. Install binary (prebuilt first, local cargo build fallback)
if [ "${FROM_SOURCE}" -eq 1 ]; then
    build_from_source
elif download_prebuilt_binary; then
    :
elif [ -n "${REPO_ROOT}" ]; then
    log "Falling back to local source build..."
    build_from_source
else
    die "Could not download a prebuilt binary from https://github.com/${REPO_SLUG}/releases. Clone the repo and re-run with --from-source."
fi

NEED_PATH_HINT=0
case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) NEED_PATH_HINT=1 ;;
esac

if [ "${NEED_PATH_HINT}" -eq 1 ]; then
    warn "${INSTALL_DIR} is not currently in your PATH."
    warn "Add it to your shell profile (e.g. ~/.zshrc):"
    printf '    export PATH="%s:$PATH"\n' "${INSTALL_DIR}" >&2
fi

# 5. Zero-Python pre-converted 4D model download (with clear offline fallback)
if [ "${WITH_ZH}" -eq 1 ]; then
    EMBED_MODEL="bge-small-zh-v1.5-ane4d"
    RERANK_MODEL="bge-reranker-base-ane4d"
else
    EMBED_MODEL="bge-small-en-v1.5-ane4d"
    RERANK_MODEL="ms-marco-minilm-l6-ane4d"
fi

if [ "${SKIP_MODELS}" -eq 0 ]; then
    PULL_FAILED=0
    log "Pulling starter ANE embedding model: ${EMBED_MODEL}..."
    if ! "${INSTALL_PATH}" pull "${EMBED_MODEL}"; then
        PULL_FAILED=1
        warn "Could not download ${EMBED_MODEL} right now."
    fi

    log "Pulling starter ANE reranker model: ${RERANK_MODEL}..."
    if ! "${INSTALL_PATH}" pull "${RERANK_MODEL}"; then
        warn "Could not download optional reranker ${RERANK_MODEL} right now."
    fi

    if [ "${WITH_INT8}" -eq 1 ]; then
        log "Pulling compact W8A16 INT8 model: bge-small-en-v1.5-int8..."
        if ! "${INSTALL_PATH}" pull bge-small-en-v1.5-int8; then
            warn "Could not download bge-small-en-v1.5-int8 right now."
        fi
    fi

    if [ "${PULL_FAILED}" -eq 1 ]; then
        warn "Model bundles can be pulled later with: ane-sidecar up"
        if [ -n "${REPO_ROOT}" ]; then
            warn "Or convert offline inside this checkout using uv + converter/convert.py:"
            printf '    uv venv "%s/converter/.venv" --python 3.12\n' "${REPO_ROOT}" >&2
            printf '    uv pip install --python "%s/converter/.venv/bin/python" -e "%s/converter"\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
            printf '    "%s/converter/.venv/bin/python" "%s/converter/convert.py" --model bge-small-en-v1.5\n' "${REPO_ROOT}" "${REPO_ROOT}" >&2
        fi
    fi
else
    log "Skipping model download (--skip-models)."
fi

# 6. Optional LaunchAgent daemon installation (inline template — works via curl | sh)
if [ "${INSTALL_DAEMON}" -eq 1 ]; then
    mkdir -p "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"
    cat <<EOF > "${PLIST_DEST}"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>${PLIST_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
        <string>${INSTALL_PATH}</string>
        <string>serve</string>
        <string>--host</string>
        <string>127.0.0.1</string>
        <string>--port</string>
        <string>8765</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key>
        <string>${HOME}</string>
        <key>PATH</key>
        <string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    </dict>
    <key>WorkingDirectory</key>
    <string>${HOME}</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>5</integer>
    <key>ProcessType</key>
    <string>Background</string>
    <key>LowPriorityIO</key>
    <true/>
    <key>StandardOutPath</key>
    <string>${LOG_FILE}</string>
    <key>StandardErrorPath</key>
    <string>${LOG_FILE}</string>
</dict>
</plist>
EOF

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

# 7. Crisp next steps
UP_CMD="ane-sidecar up --open"
if [ "${WITH_ZH}" -eq 1 ]; then
    UP_CMD="ane-sidecar up --zh --open"
fi

cat <<EOF

Installation complete!
  Binary: ${INSTALL_PATH}

Next steps:
  1. cd into a project directory, then start indexing, OpenAI API & Dashboard:
     cd /path/to/your/project && ${UP_CMD}

  2. Connect your IDE / coding agents (Antigravity, WorkBuddy, Codex, VS Code, Claude Code, Cursor):
     ane-sidecar install-mcp --client all --workspace .

  3. Watch live ANE / GPU watts:
     ane-sidecar top
EOF
