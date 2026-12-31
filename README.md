<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar: Apple Neural Engine retrieval layer for coding agents" width="100%" />
</p>

<p align="center">
  <b>English</b> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/BGBGBGPHD/ane-sidecar/releases/tag/v0.2.0"><img alt="Release" src="https://img.shields.io/badge/release-v0.2.0-0f172a" /></a>
  <a href="https://github.com/BGBGBGPHD/ane-sidecar/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/BGBGBGPHD/ane-sidecar/actions/workflows/ci.yml/badge.svg" /></a>
  <img alt="Works with" src="https://img.shields.io/badge/works%20with-Antigravity%20%C2%B7%20WorkBuddy%20%C2%B7%20Codex%20%C2%B7%20VS%20Code%20%C2%B7%20Claude%20Code%20%C2%B7%20Cursor-7c3aed" />
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon%20(arm64)-0f172a?logo=apple&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-10b981" />
  <img alt="CoreML" src="https://img.shields.io/badge/CoreML-Public%20APIs-38bdf8" />
  <img alt="Xcode" src="https://img.shields.io/badge/Xcode-Not%20Required-6366f1" />
  <img alt="GPU Ops" src="https://img.shields.io/badge/MLComputePlan-0%20GPU%20Ops-059669" />
</p>

`ane-sidecar` is a local retrieval, reranking, and cross-agent memory layer for coding agents on Apple Silicon. A single Rust daemon runs an 11-tool MCP server (with token-budget `ane_pack_context`, shared semantic memory, and a `0600` Unix socket shared across IDE windows) alongside OpenAI-compatible HTTP endpoints (`/v1/embeddings`, `/v1/rerank`, `/v1/search`) on the Apple Neural Engine, leaving the Metal GPU free for local LLMs, rendering, or games.

- No Xcode and no Python at runtime; installs as one binary and runs offline after pulling verified model bundles.
- `MLComputePlan` reports `0` GPU ops across shipped models: up to `99.56%` ANE ops on the default English 4D stack (`bge-small-en-v1.5-ane4d`) and up to `99.78%` on the Chinese/multilingual 4D builds (`bge-reranker-base-ane4d`, `paraphrase-multilingual-minilm-ane4d`).
- Optional sudo-free `libIOReport.dylib` sampling measures `0.12` to `0.41 W` of GPU power during ANE inference (versus `2.4` to `5.2 W` on Metal GPU); disable via `ANE_SIDECAR_DISABLE_IOREPORT=1` or `--no-default-features`.

<p align="center">
  <img src="assets/dashboard-preview.png" alt="ANE-Sidecar live dark-mode dashboard showing MLComputePlan ANE coverage, GPU power, and search telemetry" width="100%" />
</p>

> `bge-small-en-v1.5*` supports English only. For Chinese retrieval, pass `--zh` (`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`), or use `qwen3-embedding-0.6b-int8` for the highest accuracy.

## Quickstart

Runs on Apple Silicon macOS without Rust, Python, or Xcode.

### 1. Install

```bash
# Homebrew Tap (prebuilt arm64 binary)
brew tap BGBGBGPHD/ane-sidecar && brew install ane-sidecar

# Or standalone installer (English 4D ANE starter models, ~115 MB total)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# Or Chinese 4D retrieval stack (bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

The installer selects the newest non-prerelease `vX.Y.Z` GitHub Release (pin a version with `--version v0.2.0` or `ANE_SIDECAR_VERSION=v0.2.0`).

### 2. Start inside a project folder

Change into the repository you want to index before running `up`:

```bash
cd /path/to/your/project

# Pulls starter 4D models if missing, indexes this folder, serves API & opens Dashboard
ane-sidecar up --open

# Chinese 4D retrieval stack
ane-sidecar up --zh --open

# Compact W8A16 INT8 mode (for 8 GB Macs)
ane-sidecar up --int8 --open
```

If you run `ane-sidecar up` with no path from `$HOME` or `/`, auto-indexing is skipped for safety so it never walks your entire home directory.

### 3. Connect a client

| Use case | Command or snippet |
| :--- | :--- |
| Antigravity, WorkBuddy, Codex, VS Code, Claude Code, Cursor, or Trae (MCP) | `ane-sidecar install-mcp --client all --workspace .` |
| Agent skill (`SKILL.md`) for Antigravity, WorkBuddy, or Codex | `ane-sidecar install-skill --client all` |
| Antigravity native plugin (MCP + Skill + Rules + `SessionStart` hook) | `ane-sidecar install-plugin --workspace .` |
| VS Code lightweight extension (zero dependencies) | `code --extensionDevelopmentPath=editors/vscode` ([guide](editors/vscode/README.md)) |
| OpenAI Python SDK | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| CLI search, monitor, and audit | `ane-sidecar search "MLComputePlan" --path .`, `ane-sidecar top`, `ane-sidecar audit` |

`ane-sidecar pull` and `ane-sidecar up` download pre-converted `.tar.gz` bundles and `SHA256SUMS.txt` from the `models-v1` GitHub Release. Override the mirror with `ANE_SIDECAR_MODEL_BASE_URL`, pull from Hugging Face with `--repo <hf-org/repo>`, or pass `--url <tarball> --sha256 <hex>`.

## IDE and agent integration

### Shared daemon and thin MCP proxy

By default, `ane-sidecar mcp` runs as a thin stdio proxy over an owner-only (`0600`) Unix domain socket at `~/.ane-sidecar/daemon.sock` (override with `--daemon-sock <path>` or `ANE_SIDECAR_DAEMON_SOCK`). When no daemon is listening, the proxy spawns one in the background under a cross-process lock (`daemon.lock`) with automatic port fallback, writes owner-only metadata to `daemon.json`, and reconnects automatically if the daemon restarts. Multiple IDE windows and agent sessions share a single loaded CoreML model, cached `IndexStore` and `MemoryStore` instances, micro-batcher, and per-workspace file watchers registered via `ane/register_workspace` (exposed on the Unix socket only). Use `ane-sidecar daemon status`, `stop`, or `restart` to manage the background process, `ane-sidecar register-workspace <dir>` from hooks (zero Python), or `--standalone` (`ANE_SIDECAR_MCP_STANDALONE=1`) for an isolated in-process MCP stdio server.

### Using ane-sidecar in an agent harness

Connecting the MCP server gives an agent access to the tools; prompt rules and session hooks determine how much work moves off the LLM loop and onto the local ANE. In practice, this gives a harness six concrete advantages:

- `ane_pack_context` cuts exploratory tool turns and raises context density by replacing repeated `grep` and full-file read loops with one token-budgeted call that merges adjacent spans, hydrates exact lines from disk, and attaches relevant project memories.
- `ane_rerank` and `POST /v1/rerank` filter noisy candidate sets from docs, issues, logs, or web fetches in milliseconds on the ANE before spending LLM input tokens.
- `ane_remember` and `ane_recall` share `~/.ane-sidecar/memories.db` locally across Antigravity, WorkBuddy, Codex, and VS Code, loading lessons by semantic relevance on demand instead of growing static prompt files on every turn.
- `ane_find_similar` locates structurally similar code with different variable names that regex misses, helping agents reuse existing helpers and spot parallel branches that need the same fix.
- Multiple IDE windows and concurrent subagents share one model and file watcher over `~/.ane-sidecar/daemon.sock`, while ANE execution (`0` GPU ops, `0.12` to `0.41 W` GPU power) leaves the Metal GPU available for local LLMs.
- `ane_search_images` narrows down local screenshots or mockups with lazily loaded CLIP before passing images to a vision model.

Keep `rg` for exact symbol names, config keys, and exhaustive literal references. `ane-sidecar` covers the semantic retrieval, context packing, reranking, similarity lookup, and cross-agent memory layers alongside it.

| Harness phase | Recommended call | Effect |
| :--- | :--- | :--- |
| Task kickoff or unfamiliar area | `ane_pack_context(query, max_tokens=4000, include_memories=true)` | Replaces multi-turn `grep` loops and full-file reads with merged, disk-hydrated code spans plus relevant shared memories capped to `max_tokens`. |
| Scoped search or diff review | `ane_search(query, path_glob=..., lang=..., git_modified_only=true)` | Limits hybrid vector, BM25, and ANE rerank results to matching paths, languages, or uncommitted git files. Keep `rg` for exact symbol names. |
| Before adding helpers or fixing a bug pattern | `ane_find_similar(file, start_line, end_line, exclude_same_file=true)` | Surfaces existing utilities to reuse and parallel code paths that may need the same change. |
| Filtering noisy external candidates | `ane_rerank(query, documents, top_n=5)` or `POST /v1/rerank` | Scores web, doc, or issue snippets on the ANE so a custom harness only injects the top passages into the LLM prompt. |
| Closing a non-trivial task | `ane_remember(content, scope="project", tags=[...], source=...)` | Stores pitfalls, decisions, and repo conventions for future sessions across Antigravity, WorkBuddy, Codex, and VS Code. Prune stale notes with `ane_forget` so `ane_recall` stays accurate. |
| Visual or UI references | `ane_search_images(query, dir)` | Finds local mockups or screenshots with lazily loaded CLIP instead of sending every image file to a vision model. |

For Claude Code, Codex, Cursor, Windsurf, or custom harnesses, drop a short instruction block like this into `AGENTS.md`, `CLAUDE.md`, or the system prompt (matching [`plugins/ane-sidecar/rules/AGENTS.md`](plugins/ane-sidecar/rules/AGENTS.md)):

```markdown
When `ane-sidecar` MCP tools are available:
- For conceptual, architectural, or cross-file questions, call `ane_pack_context` (with a token budget) or `ane_search` (with `path_glob`, `lang`, or `git_modified_only`) before running broad `grep` loops or reading full files.
- Keep using `rg` when you already know an exact symbol name.
- Call `ane_recall` before non-trivial tasks to pull shared lessons saved by other agents, and call `ane_remember` to save durable decisions, pitfalls, or conventions worth reusing.
- Call `ane_find_similar` before adding new helpers to check whether similar logic already exists.
```

`ane-sidecar install-skill --client all` and `ane-sidecar install-plugin` install equivalent guidance automatically. Custom agent runtimes can spawn `ane-sidecar mcp` over stdio to share `~/.ane-sidecar/daemon.sock`, speak newline-delimited JSON-RPC directly to `~/.ane-sidecar/daemon.sock` (sending `ane/register_workspace` on session start, as in `plugins/ane-sidecar/scripts/session_register.sh` and `editors/vscode/src/udsClient.js`), or call `POST /v1/search`, `POST /v1/rerank`, and `POST /v1/embeddings` over localhost HTTP.

### MCP tools (11 tools)

| Tool | Purpose and main parameters |
| :--- | :--- |
| `ane_search` | Hybrid vector, FTS5 BM25, and ANE rerank search (`query`, `path`, `top_k`, `use_rerank`, `path_glob`, `lang`, `git_modified_only`). |
| `ane_pack_context` | Retrieves matching spans, merges adjacent ranges, hydrates lines from disk, and packs snippets plus optional shared memories within `max_tokens` (default `4000`, range `256` to `32000`; `include_memories` reserves up to 15% of the budget). Supports `path_glob`, `lang`, `git_modified_only`, and `use_rerank`. |
| `ane_remember` | Saves a persistent semantic memory (`content`, `scope` defaulting to `project` or `global`, `tags`, `source`) shared across agents. |
| `ane_recall` | Searches shared memories with hybrid vector, BM25, recency boost, and optional ANE reranking (`query`, `scope`, `tags`, `top_k`, `use_rerank`). |
| `ane_forget` | Deletes memories by `id`, `scope`, `tag`, or `older_than_days`. Unfiltered deletion requires `confirm_all: true`. |
| `ane_find_similar` | Finds semantically similar code chunks from a reference slice (`file`, `start_line`, `end_line`, `path`, `top_k`, `exclude_same_file`, `path_glob`, `lang`). |
| `ane_search_images` | Text-to-image semantic search over `dir` (`query`, `dir`, `top_k`, `model` defaulting to `clip-vit-base-patch32`). Loads CLIP lazily on first call. |
| `ane_index_path` | Incrementally indexes a local directory on the ANE (`path`). |
| `ane_rerank` | Scores candidate passages with the ANE cross-encoder (`query`, `documents`, `top_n`). |
| `ane_status` | Reports loaded models, `MLComputePlan` ANE coverage, live GPU utilization, watched workspaces, index counts, memory counts, and actual `dashboard_url`. |
| `ane_audit` | Returns cached or fresh `MLComputePlan` JSON for loaded embedder and reranker models. |

### Cross-agent shared semantic memory

`ane_remember`, `ane_recall`, and `ane_forget` write to a single local SQLite WAL database at `~/.ane-sidecar/memories.db` (override with `ANE_SIDECAR_MEMORY_DB`) with FTS5 full-text search and `f16` embeddings. Antigravity, WorkBuddy, Codex, and VS Code can read and update the same `project` or `global` notes locally. Exact duplicate writes merge tags instead of creating duplicate rows, high-similarity writes surface a `near_duplicate` hint (`>= 0.94`), and switching embedding models re-embeds stored memories in place.

### Client setup

```bash
# Configure MCP for detected clients (antigravity/agy, workbuddy/wb, codex, vscode/vs-code, claude-code, cursor, trae, all)
ane-sidecar install-mcp --client all --workspace . --dry-run
ane-sidecar install-mcp --client all --workspace .

# Install the shared SKILL.md into Antigravity, WorkBuddy, and Codex
ane-sidecar install-skill --client all

# Install the Antigravity native plugin (plugin.json, mcp_config.json, hooks.json, rules/AGENTS.md, skills/ane-sidecar/SKILL.md)
ane-sidecar install-plugin --workspace .
```

`install-mcp` writes `~/.gemini/config/mcp_config.json` for Antigravity, `~/.workbuddy-ai/mcp.json` for WorkBuddy, merges `[mcp_servers.ane-sidecar]` into `~/.codex/config.toml` for Codex, and merges `"servers"` with `"type": "stdio"` into `.vscode/mcp.json` for VS Code. Reference templates are in [`examples/`](examples/).

The checked-in Antigravity plugin lives in [`plugins/ane-sidecar/`](plugins/ane-sidecar/) and uses `ane-sidecar register-workspace` in its `SessionStart` hook (zero Python). The zero-dependency VS Code extension lives in [`editors/vscode/`](editors/vscode/README.md) and supports multi-root workspaces, live status bar telemetry, dynamic dashboard URL discovery, and commands for Semantic Search, Pack Context to Clipboard, Find Similar Code, and Shared Memory.

## Apple M4 benchmarks

![ANE-Sidecar Apple M4 Real Hardware Benchmark](assets/benchmark-m4.svg)

Measured on an Apple M4 (16 GB, macOS 27.2 `26B123`). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all full tables, methodology, head-to-head runs, Ollama concurrency caveats, ranking parity tracks, and raw JSON links.

| Workload | Result | GPU power | ANE op coverage |
| :--- | :--- | :---: | :---: |
| `bge-small-en-v1.5-ane4d` (default EN, `b=8, s=128`) | `1,281.6 ± 23.8 emb/s` (`0.770 ms/item` P50) | `0.12 W` | `99.56%` (`0` GPU) |
| `ms-marco-minilm-l6-ane4d` (default EN rerank, `b=8, s=128`) | `2,464.6 pairs/s` (`3.180 ms` batch P50) | `0.24 W` | `99.12%` (`0` GPU) |
| `bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d` (ZH stack) | `b8_s64` `~5,028 emb/s`; Track B `nDCG@10 = 0.5018` | `0.24-0.36 W` | `98.18%` / `99.78%` (`0` GPU) |
| HTTP `POST /v1/embeddings` (`bge-small-en-v1.5-int8`, `c=16`) | `2,249.7 req/s` (`6.92 ms` P50) | `0.27 W` | `96.43%` (`0` GPU) |
| 100K-chunk hybrid search (`cblas_sgemv` + FTS5) | `6.25 ms` P50 (vector-only `2.99 ms`) | - | - |
| 50K real-code `IVF-Flat + mmap` v2 (`nprobe=24`) | `0.30 ms` P50 / `0.48 ms` P99 (`Recall@10 = 0.9990`) | - | - |
| Concurrent Metal GPU matmul slowdown (`b=1` ANE vs GPU) | `-7.0%` vs `-17.3%` (`3.49×` higher bg throughput) | - | - |

## Prior art

Static shapes, 4D channels-first `Conv2d` (`ml-ane-transformers`), and CPU embedding lookups are established CoreML techniques, and projects such as `ANERun`, `eeANE`, `embed-ane`, and `ANEMLL` already run individual models on the Apple Neural Engine. `ane-sidecar` focuses on packaging those pieces into a single zero-Python, zero-Xcode Rust daemon built for coding agents: 4D ANE embedding and reranking, SQLite FTS5 plus Accelerate/`IVF-Flat` v2 hybrid search, a shared `0600` UDS MCP daemon with `ane_pack_context` and cross-agent semantic memory, live `MLComputePlan` auditing, and optional `libIOReport` GPU watt telemetry. See the full feature matrix in [`docs/ARCHITECTURE.md#3-side-by-side-comparison`](docs/ARCHITECTURE.md#3-side-by-side-comparison).

## HTTP endpoints (`http://127.0.0.1:8765`)

| Route | Purpose |
| :--- | :--- |
| `GET /` · `GET /dashboard` | Embedded dark-mode monitor and search page (no external dependencies) |
| `POST /v1/embeddings` | OpenAI-compatible embeddings (`input` string or array, Matryoshka `dimensions`, `float` or `base64`) |
| `POST /v1/rerank` | Cohere/Jina-compatible ANE cross-encoder reranking |
| `POST /v1/search` | Hybrid `f16` vector, FTS5 BM25, RRF, and ANE rerank search |
| `POST /mcp` | Opt-in Streamable HTTP JSON-RPC 2.0 MCP endpoint (off by default; enable with `--enable-http-mcp --auth-token <token>`) |
| `GET /v1/ane/audit` | Live `MLComputePlan` JSON audit report |
| `GET /v1/stats` · `GET /health` | Requests, tokens, latency, GPU utilization, and live `IOReport` GPU power |

### Security defaults

The server binds to `127.0.0.1:8765` with localhost CORS and `Host` checks enabled. The shared MCP daemon socket (`~/.ane-sidecar/daemon.sock`) uses owner-only `0600` permissions, and `ane/register_workspace` is accepted only on that Unix socket (HTTP `POST /mcp` rejects it with `-32601`). Pass `--allow-root <dir>` to restrict `/v1/search` and MCP filesystem tools (`ane_search`, `ane_pack_context`, `ane_find_similar`, `ane_search_images`, `ane_index_path`) to approved directories. Stdio MCP (`ane-sidecar mcp`) is always enabled; HTTP `POST /mcp` stays off unless started with `--enable-http-mcp --auth-token <token>`. `ane-sidecar pull` verifies `SHA256SUMS.txt` automatically, and custom `--url` downloads without `--sha256 <hex>` require `--allow-unverified`.

<details>
<summary>Build from source, offline conversion, and Homebrew</summary>

```bash
# Build from a local clone (CommandLineTools is enough; no Xcode needed)
./scripts/install.sh --from-source --with-int8

# Or install as a background LaunchAgent daemon
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --install-daemon

# Manual offline conversion via uv (Python is NOT required at runtime)
cargo build --release
uv venv converter/.venv --python 3.12
uv pip install --python converter/.venv/bin/python -e converter
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5-int8
converter/.venv/bin/python converter/convert.py --model ms-marco-minilm-l6
converter/.venv/bin/python converter/convert.py --model paraphrase-multilingual-minilm --local-files-only
```

Homebrew formula: [`packaging/homebrew/ane-sidecar.rb`](packaging/homebrew/ane-sidecar.rb) (includes a `service do` block for `brew services start ane-sidecar`).

</details>

## Documentation

- [Project website](https://bgbgbgphd.github.io/ane-sidecar/)
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): full Apple M4 benchmark tables, contention tests, scaling, and ranking parity
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): crate graph, Mermaid dataflow, locking invariants, handle pool, and prior art comparison
- [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md): M4 ANE issues and fixes
- [`docs/MODELS.md`](docs/MODELS.md): model presets, FP16 vs W8A16 guide, custom HF conversion
- [`plugins/ane-sidecar/`](plugins/ane-sidecar/): Antigravity native plugin bundle (MCP config, `SessionStart` hook, rules, skill)
- [`editors/vscode/README.md`](editors/vscode/README.md): zero-dependency VS Code extension guide
- [`examples/`](examples/): OpenAI Python SDK, LangChain, LlamaIndex, MCP configs (`vscode_mcp.json`, `codex_mcp.toml`, `antigravity_workbuddy_mcp.json`, `cursor_mcp.json`, `claude_code_mcp.json`), `curl_demo.sh`
- [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md)

## License

MIT. See [`LICENSE`](LICENSE).
