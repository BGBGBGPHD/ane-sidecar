# Security Policy

## Security Model

ANE-Sidecar is designed as a **local-first** AI sidecar for Apple Silicon:

### 1. Localhost-Only Default Bind

- `ane-sidecar serve` binds to `127.0.0.1:8765` by default (`--host 127.0.0.1 --port 8765`).
- The HTTP API intentionally does **not** ship built-in authentication and enables permissive CORS headers (`CorsLayer::permissive()`) to support local developer tools and browser extensions on localhost.
- **Do not** expose `--host 0.0.0.0` directly to an untrusted network. If you need remote access, place `ane-sidecar` behind an authenticated TLS reverse proxy or SSH tunnel.

### 2. Zero Telemetry Phone-Home

- The `ane-sidecar` runtime binary contains **no** analytics, **no** crash reporting, **no** automatic update checks, and **no** background outbound telemetry calls.
- All indexing, embeddings, reranking, SQLite/FTS5 storage (`.ane-sidecar/index.db`), dashboard rendering (`/` and `/dashboard`), and MCP communication (stdio or `/mcp`) remain strictly on your machine.
- Outbound network access occurs **only** when you explicitly request a model download:
  - Running `ane-sidecar pull <model>` (supports optional `--sha256` verification against a pinned digest, `--url`, and `--repo`; uses HTTPS without Python).
  - Running the offline Python converters (`converter/convert.py`, `converter/convert_qwen3.py`, `converter/bisect.py`, or `converter/publish_hf.py`). Use `--local-files-only` when supported if you prefer fully offline conversion from a pre-populated cache.

### 3. Apple APIs & Optional Telemetry Notice

- **100% Public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`) for all inference & auditing; optional zero-sudo `libIOReport.dylib` for GPU Watt energy telemetry (graceful fallback if unavailable; `libIOReport` is a macOS system library, not a formal App Store public API).**
- Model compilation (`MLModel::compileModelAtURL_completionHandler`), multi-function bucket dispatch (`MLModelConfiguration::setFunctionName`), stateful KV-cache execution (`MLState`, macOS 15+), and `MLComputePlan` auditing use only public `CoreML.framework` APIs via `objc2-core-ml` and `Foundation`.
- Optional hardware monitoring in `crates/ane-coreml` does **not** require `sudo` or root privileges:
  - GPU utilization and memory statistics are read by running macOS's standard `ioreg -r -c IOAccelerator -d 1` utility (`telemetry.rs`).
  - Optional GPU power sampling dynamically loads `/usr/lib/libIOReport.dylib` via `dlopen` (`power.rs`) to read read-only `"Energy Model"` (`"GPU Energy"`) counters without root privileges. Because `libIOReport.dylib` is a macOS system library without a formal App Store public SDK contract, it is strictly optional and degrades gracefully to `None` if unavailable or restricted on a given macOS version.
- No private Neural Engine frameworks (such as `AppleNeuralEngine.framework`), kernel extensions, or entitlement bypasses are used.

## Supported Versions

Only the latest release tag and the `main` branch receive security fixes:

| Version | Supported |
| :--- | :---: |
| Latest release tag / `main` | Yes |
| Older snapshots | No |

## Reporting a Vulnerability

Please **do not** disclose security vulnerabilities in public GitHub issues or pull requests.

Report vulnerabilities privately using **GitHub Security Advisories**:

- Open a draft advisory at: <https://github.com/BGBGBGPHD/ane-sidecar/security/advisories/new>

Please include:

1. Affected version or commit SHA.
2. Mac chip, macOS version, and CLI command or HTTP endpoint involved.
3. Minimal steps to reproduce or proof of concept.
4. Potential impact (e.g., unintended local file read via MCP/indexer, HTTP DoS, path traversal, privilege escalation).

### Response Expectations

- Maintainers aim to acknowledge valid reports within **72 hours**.
- Confirmed vulnerabilities will be patched, verified, and published with credit to the reporter (unless anonymity is requested) once a fix is available.
