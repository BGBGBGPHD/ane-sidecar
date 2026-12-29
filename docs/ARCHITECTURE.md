# Architecture

`ane-sidecar` splits cleanly into two decoupled worlds:

1. **Offline Python Converter (`converter/`)** — runs once per model on a developer machine using `PyTorch`, `transformers`, and `coremltools` to produce a verified multi-function (or `--compat macos14` per-bucket) `.mlpackage`, `tokenizer.json`, `model_manifest.json`, and `ref_check.json`. End users pulling pre-converted bundles via `ane-sidecar pull` or `ane-sidecar up` do **not** need Python at all.
2. **Native Rust Runtime (`crates/`)** — a single compiled binary (`ane-sidecar`) with **zero Python dependency** that compiles `.mlpackage` artifacts on first load via `CoreML.framework`, dispatches inference onto the Apple Neural Engine (ANE), manages the SQLite + FTS5 + `IVF-Flat + mmap` v2 hybrid index, runs adaptive TEI-style continuous micro-batching, and serves OpenAI-compatible HTTP, a built-in telemetry dashboard, and MCP interfaces.

> **Apple APIs & Telemetry Notice:** Inference and auditing use 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`). Optional zero-sudo `libIOReport.dylib` provides GPU Watt energy telemetry (graceful fallback if unavailable; disable with `--no-default-features`). GPU utilization % and memory counters come from macOS's `ioreg -r -c IOAccelerator -d 1` command.

---

## 1. Workspace Crate Graph

The Cargo workspace contains five focused crates plus the offline converter package:

```mermaid
flowchart TD
    CLI["ane-cli (binary: ane-sidecar)"]
    SRV["ane-server (axum HTTP + batcher + Dashboard + MCP)"]
    IDX["ane-index (chunker + SQLite/FTS5 + IVF-Flat v2 + watcher)"]
    ENG["ane-engine (manifest + hub pull + tokenizer + embed/rerank/vision)"]
    CML["ane-coreml (objc2-core-ml + MLState + pipeline + qos + audit + telemetry)"]
    CONV["converter/ (offline Python: convert.py, convert_qwen3.py, convert_qwen3_stateful.py, convert_clip.py, ane_4d_pass.py, bisect.py, publish_hf.py)"]

    CLI --> SRV
    CLI --> IDX
    CLI --> ENG
    CLI --> CML
    SRV --> IDX
    SRV --> ENG
    SRV --> CML
    IDX --> ENG
    ENG --> CML
    CONV -. "produces .mlpackage + manifest + tokenizer + ref_check.json" .-> ENG
```

| Component | Key Modules | Responsibility |
| :--- | :--- | :--- |
| **`ane-coreml`** | `lib.rs`, `tensor.rs`, `chip.rs`, `stateful.rs`, `pipeline.rs`, `qos.rs`, `audit.rs`, `telemetry.rs`, `power.rs` | `CoreMLModel` handle pool with per-slot `MLMultiArray` + `MLDictionaryFeatureProvider` reuse, runtime `.mlpackage` → `.mlmodelc` compilation cache, `ChipProfile` (`M1–M5` auto-tuning), `CoreMLState` (`MLState`, macOS 15+) & N-D tensor builders, `CoreMLPipeline` multi-stage execution, RAII `ScopedThreadQos` (Darwin QoS save/restore + thermal state), `MLComputePlan` auditor serialized with `AUDIT_LOCK` and surgical E5RT `analytics.mil` self-healing, `ioreg` GPU utilization, and optional zero-sudo `libIOReport.dylib` GPU power sampler. |
| **`ane-engine`** | `manifest.rs`, `hub.rs`, `embedding.rs`, `stateful_embedder.rs`, `reranker.rs`, `vision.rs` | `ModelManifest` validation (multi-function, legacy, `--compat macos14` `bucket_files`, stateful, and CLIP multimodal), zero-Python `pull_model` defaulting to GitHub Releases `models-v1` (overridable via `ANE_SIDECAR_MODEL_BASE_URL`, `--repo`, or `--url`) with `SHA256SUMS.txt` verification, HuggingFace `tokenizers` integration (strips baked-in conversion-time padding/truncation on load, uses parallel `encode_batch_fast` with reusable flat scratch buffers), bucket padding, `plan_batch_chunks` static batch packing, `AneEmbedder`, `StatefulAneEmbedder` (chunked `MLState` causal prefill), `AneReranker`, and `AneClipEngine` (`vision.rs`, pure-Rust BMP + macOS `/usr/bin/sips` preprocessing for `clip-vit-base-patch32`). |
| **`ane-index`** | `chunker.rs`, `store.rs`, `ivf.rs`, `memory.rs`, `packer.rs`, `watcher.rs` | `.gitignore`-aware file collection (`ignore` crate), language-aware chunking (`MAX_FILE_BYTES = 1 MiB`, `balanced_820`: `600 / 820` chars), `blake3` incremental change detection, streaming bounded SQLite transactions (`64` files or `512` chunks), WAL-mode SQLite + FTS5 BM25 (`build_fts_queries` stopword filter + `AND`-first / `OR`-backfill) + `f16` vector storage, flat row-major `f32` `VectorCache` scored with Apple Accelerate `cblas_sgemv` and incremental tombstone/delta updates (`DELTA_COMPACT_THRESHOLD = 2_000`), `MmapIvfIndex` v2 (`ANEIVF01` FP16 + `db_generation` header + atomic rename + background rebuild), filtered search (`path_glob`, `lang`, `git_modified_only`), `find_similar_by_vector`, cross-agent `MemoryStore` (`~/.ane-sidecar/memories.db` with dedup, tag merge, recency boost, and model-switch re-embedding), token-budget `pack_context`, RRF fusion (`RRF_K = 60.0`), rerank windowing (`RERANK_MAX_CHARS = 380`) + confidence-gated RRF fusion + unified `[0, 1]` `score` normalization, and 400 ms debounced filesystem watcher (`notify`). |
| **`ane-server`** | `lib.rs`, `batcher.rs`, `openai.rs`, `mcp.rs`, `dashboard.html` | Shared `AppState` (lock-free `ServerStats`, `RwLock<Vec<PathBuf>>` dynamic `allowed_roots`, `watched_workspaces` multi-workspace watcher registry, lazy-loaded `AneClipEngine`, `RwLock`-cached `ComputePlanReport`s, 1 s background stale-while-revalidate GPU telemetry refresh), adaptive `EmbedBatcher` continuous micro-batcher (`burst_active`: `0 ms` idle, `1.5 ms` coalescing while busy, `max_batch_size = 8`, `--interactive` GPU/power/thermal rate-limiter with `ScopedThreadQos`), `axum` HTTP server (`/`, `/dashboard`, `/health`, `/v1/models`, `/v1/catalog`, `/v1/embeddings` including 8K stateful `MLState` with `Mutex` + `max_batch=8` + `256 KB`/input cap + `MAX_STATEFUL_HTTP_QUEUED=4` → `HTTP 429`, `/v1/rerank`, `/v1/search`, `/v1/ane/audit`, `/v1/stats`, opt-in `/mcp`), owner-only (`0o600`) Unix domain socket MCP daemon + thin stdio proxy (`~/.ane-sidecar/daemon.sock`, UDS-only `ane/register_workspace` with isolated per-session default workspaces), and MCP JSON-RPC 2.0 server exposing 11 tools (`ane_search`, `ane_pack_context`, `ane_remember`, `ane_recall`, `ane_forget`, `ane_find_similar`, `ane_search_images`, `ane_index_path`, `ane_rerank`, `ane_status`, `ane_audit`). |
| **`ane-cli`** | `main.rs` | `clap` CLI exposing `up` (one-command quickstart), `serve` (with shared `0o600` UDS daemon socket), `mcp` (thin stdio proxy by default, `--standalone` opt-out), `index`, `search`, `embed`, `rerank`, `audit`, `bench` (`--suite h2h`), `pull`, `doctor`, `top`, `install-mcp` (`claude-code` / `cursor` / `codex` / `trae` / `antigravity` / `workbuddy` / `vscode` / `all`), `install-skill` (`antigravity` / `workbuddy` / `codex` / `all`), `install-plugin` (Antigravity native bundle from `plugins/ane-sidecar/`), `embed-image`, `search-images`, `models list`, and `models catalog`. All logs go exclusively to `stderr` so `stdout` stays clean for MCP JSON-RPC and `--json`. |
| **`plugins/ane-sidecar/` & `editors/vscode/`** | `plugin.json`, `mcp_config.json`, `hooks.json`, `rules/AGENTS.md`, `skills/ane-sidecar/SKILL.md`, `src/udsClient.js`, `src/extension.js` | Native Antigravity plugin bundle (with `SessionStart` workspace-registration hook) and zero-dependency VS Code extension (status bar telemetry, semantic search, context packer, find-similar, and shared memory commands talking directly to `~/.ane-sidecar/daemon.sock`). |
| **`converter/`** | `convert.py`, `convert_qwen3.py`, `convert_qwen3_stateful.py`, `convert_clip.py`, `ane_4d_pass.py`, `bench_4d_vs_3d.py`, `bisect.py`, `publish_hf.py`, `models.yaml` | Offline `uv`/`coremltools` exporter producing multi-function FP16/W8A16 INT8 or `--compat macos14` standalone per-bucket `.mlpackage` bundles with precomputed 4D `mask_bias`, optional 4D channels-first `Conv2d` layout rewriting (BERT/MiniLM/XLM-RoBERTa), stateful compact-mask 4-stage `MLState` Qwen3-0.6B-8K export, CLIP-ViT-B/32 dual-encoder export, 2-stage pipeline splitting, deterministic release tarballs (`SHA256SUMS.txt` + `registry.json`), per-bucket `MLComputePlan` records, and FP32 parity checks (`ref_check.json`). |

---

## 2. End-to-End Request & Indexing Dataflow

```mermaid
flowchart LR
    subgraph Ingress["Client Ingress"]
        HTTP["HTTP OpenAI API (axum: /v1/embeddings, /v1/rerank, /v1/search, /v1/ane/audit, /v1/stats, /v1/catalog, /health)"]
        PROXY["MCP Clients (stdio proxy, Antigravity plugin, VS Code ext) -> 0600 UDS daemon.sock"]
        MCP["MCP Server (11 tools, JSON-RPC 2.0 UDS/stdio; opt-in POST /mcp)"]
        DASH["Embedded Dashboard (/ and /dashboard)"]
        FS["Local Workspace + Multi-Workspace 400ms Watchers (notify + ignore)"]
    end

    subgraph Engine["ane-engine & ane-server: Batching & Tokenization"]
        BATCH["EmbedBatcher (burst_active: 0ms idle / 1.5ms window, max 8)"]
        TOK["HuggingFace Tokenizer (encode_batch_fast, baked-in pad/trunc stripped)"]
        BUCK["Bucket Grouper (32 / 64 / 128 / 256 / 512 / 1024)"]
        PLAN["Static Batch Planner (plan_batch_chunks: 1 / 4 / 8 / 16)"]
    end

    subgraph Runtime["ane-coreml: Hardware Execution"]
        POOL["CoreMLModel Handle Pool (per-slot MLMultiArray reuse, try-lock round-robin)"]
        ANE["Apple Neural Engine (CPUAndNeuralEngine; 0 GPU ops)"]
        AUDIT["MLComputePlan Auditor (AUDIT_LOCK) & 1s Background Telemetry"]
    end

    subgraph Index["ane-index: Hybrid Retrieval & Memory Store"]
        SQL["SQLite WAL (chunks, files, meta + index_generation, f16 BLOB embeddings)"]
        MEM["MemoryStore (~/.ane-sidecar/memories.db: WAL + FTS5 + f16 vectors)"]
        VCACHE["Flat f32 VectorCache (cblas_sgemv + delta/tombstone <= 100K)"]
        IVF["MmapIvfIndex v2 (ANEIVF01 FP16 + db_generation > 100K)"]
        FTS["SQLite FTS5 BM25 (stopword + AND-first/OR-backfill, LIMIT-before-JOIN)"]
        RRF["RRF (k=60 + rerank -> [0, 1]) & pack_context (disk hydrate + 15% memory)"]
    end

    HTTP --> BATCH --> TOK
    PROXY --> MCP
    MCP --> TOK
    MCP --> RRF
    MCP --> MEM
    DASH --> AUDIT
    FS -->|"balanced_820 chunk + blake3 diff"| TOK

    TOK --> BUCK --> PLAN --> POOL --> ANE
    ANE -->|"embeddings (f32 -> f16 BLOB)"| SQL
    ANE -->|"rerank logits (windowed 380 chars)"| MCP
    ANE -->|"vectors / logits"| HTTP

    SQL --> VCACHE --> RRF
    SQL --> IVF --> RRF
    SQL --> FTS --> RRF
    RRF -->|"optional cross-encoder rerank"| PLAN
```

### Hybrid Retrieval Pipeline Details (`IndexStore::search`)

1. **Query Embedding:** `AneEmbedder::embed_query` prepends `manifest.query_prefix` (if configured, e.g., BGE or Qwen3 instruction prefix) and computes a unit-L2-normalized query vector on ANE.
2. **Vector Scan (Top 30):**
   - For corpora up to `DEFAULT_IVF_THRESHOLD = 100_000` chunks (overridable via `ANE_SIDECAR_IVF_THRESHOLD`), `IndexStore` uses the contiguous row-major `f32` `VectorCache` scored with Apple Accelerate `cblas_sgemv` (AMX/NEON) plus any uncompacted delta entries (skipping tombstoned `deleted` IDs), selecting `VECTOR_TOP_K = 30` with zero `O(N)` allocations.
   - Above `100_000` chunks, queries use `MmapIvfIndex` v2 (`DEFAULT_IVF_NPROBE = 32`, overridable via `ANE_SIDECAR_IVF_NPROBE`), falling back to a bounded `4,096`-row streaming exact scan only if no `.ivf` file exists yet. Stale `.ivf` snapshots (where header `db_generation != index_generation`) are still served immediately while skipping deleted rows on metadata hydration, and trigger a single background rebuild thread (`ivf_rebuilding: Arc<AtomicBool>`).
3. **Keyword BM25 (Top 30, outside vector/IVF locks):** `vector_cache` and `ivf_index` guards are released before running FTS5. `build_fts_queries` filters English/code stopwords and 1-char non-CJK tokens, ranks the top `MAX_FTS_TERMS = 8` identifiers, and executes an `AND` query on the top `MAX_FTS_AND_TERMS = 3` terms first, backfilling with `OR` only if fewer than `BM25_TOP_K = 30` rows matched. SQLite applies `LIMIT` inside a subquery before joining `chunks`. Cosine scores for BM25 hits outside the top-30 vector pool are backfilled from cache or SQLite.
4. **RRF Fusion (Top 20):** Merges both ranked lists with Reciprocal Rank Fusion (`RRF_K = 60.0`), producing a candidate pool of `max(RRF_CANDIDATE_POOL, top_k)` (`RRF_CANDIDATE_POOL = 20`, capped at `MAX_RERANK_CANDIDATES = 32` when reranking).
5. **Cross-Encoder Reranking (Optional):** When `use_rerank` is true and a reranker is loaded, each candidate snippet is windowed to `RERANK_MAX_CHARS = 380` (with `RERANK_HEADER_MAX_CHARS = 80` header budget), scored in parallel batches on ANE, and combined via confidence-gated RRF fusion (`RERANK_BASE_WEIGHT = 0.35`, gated on `max_logit` and `logit_spread`) so noisy negative logits do not degrade code search. Final `score` is always normalized to `[0, 1]` while preserving raw `rrf_score` and `rerank_score`.

### Shared UDS MCP Daemon, Cross-Agent Memory & IDE Integrations

- **Shared Unix Domain Socket Daemon (`crates/ane-server/src/mcp.rs`):** `ane-sidecar serve` binds an owner-only (`0o600`) socket at `~/.ane-sidecar/daemon.sock` (override via `--daemon-sock` or `ANE_SIDECAR_DAEMON_SOCK`) and writes sibling `0o600` `daemon.json` metadata (`pid`, `http_addr`, `dashboard_url`, active models). By default, `ane-sidecar mcp` runs `run_mcp_uds_proxy` (serialized cold-start spawning via `daemon.lock` `flock`, automatic reconnect + workspace re-registration on daemon restart) so multiple IDE windows and agents share one loaded CoreML model, cached `Arc<IndexStore>` / `Arc<MemoryStore>` instances (keeping `VectorCache` warm across watchers, HTTP `/v1/search`, and MCP tools), batcher, and dynamic `watched_workspaces` registry. `ane_search` and `ane_pack_context` expose `indexing_in_progress` and `indexed_chunks` (with a retry notice when a cold workspace is still indexing), and `ane_pack_context` embeds the query once for both code search and memory recall. Manage the daemon with `ane-sidecar daemon status|stop|restart`, or run `ane-sidecar register-workspace <dir>` directly from hooks with zero Python. Pass `--standalone` or `ANE_SIDECAR_MCP_STANDALONE=1` for an isolated in-process MCP server.
- **Cross-Agent `MemoryStore` (`crates/ane-index/src/memory.rs`):** Stores persistent `project` and `global` semantic memories in `~/.ane-sidecar/memories.db` (override via `ANE_SIDECAR_MEMORY_DB`) using SQLite WAL + FTS5 + `f16` vectors. Exact-content writes deduplicate and merge tags, recall applies hybrid vector + BM25 + recency boost + optional ANE reranking, `forget` refuses unfiltered wipes without `confirm_all: true`, and switching embedding models or dimensions automatically re-embeds stored rows in place.
- **Token-Budget Context Packer (`crates/ane-index/src/packer.rs`):** `ane_pack_context` runs filtered hybrid retrieval (`path_glob` zero-dep glob matching, `lang` aliases, `git_modified_only`), merges adjacent or overlapping line spans, hydrates exact lines from disk, reserves up to 15% of `max_tokens` (`256..=32000`, default `4000`) for relevant shared memories, and packs strictly within budget.
- **Code Similarity & Lazy Multimodal Search:** `IndexStore::find_similar_by_vector` backs `ane_find_similar` using a snippet slice's ANE embedding. `AppState` holds a lazily initialized `AneClipEngine` slot so `ane_search_images` loads `clip-vit-base-patch32` on first call with zero idle memory overhead.
- **Antigravity Native Plugin (`plugins/ane-sidecar/`):** Packages `plugin.json`, `mcp_config.json`, root `hooks.json` (`SessionStart` running `scripts/session_register.sh` to register the active workspace on `daemon.sock`), `rules/AGENTS.md`, and `skills/ane-sidecar/SKILL.md`, installed via `ane-sidecar install-plugin`.
- **Zero-Dependency VS Code Extension (`editors/vscode/`):** Connects directly to `~/.ane-sidecar/daemon.sock` using Node's built-in `net.createConnection` JSON-RPC client (`src/udsClient.js`) to drive live status bar telemetry and commands for Semantic Search, Pack Context to Clipboard, Find Similar Code, Recall/Remember Shared Memory, Open Web Dashboard, Show Audit, and Start Shared Daemon.

---

## 3. Side-by-Side Comparison

Comparison against notable Apple Silicon / local embedding and inference projects, focusing on architecture and verified feature scope:

| Project | Runtime Stack | Xcode Required? | CoreML / ANE Audit? | Reranker? | Hybrid Search + MCP? | Continuous Batching? | Long Context | Multimodal | Live Power Telemetry |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ane-sidecar`** *(this project)* | Pure Rust (`objc2-core-ml`, single binary) | **No** *(runtime `MLModel` compile)* | **Yes** (`MLComputePlan` CLI + `/v1/ane/audit` + Dashboard) | **Yes** (cross-encoder on ANE) | **Yes** (SQLite FTS5 + `f16` Accelerate / `IVF-Flat + mmap` v2 + RRF + MCP stdio / opt-in HTTP `/mcp`) | **Yes** (`EmbedBatcher` with `burst_active`; verified `2,249.7 req/s` at `c=16`, `concurrency_m4.json`) | `1024`-tok INT8 (`Qwen3-0.6B-INT8`, `99.65%` ANE) & 4-stage `MLState` 8K FP16 (`qwen3-embedding-0.6b-8k-fp16`, `cos=0.9994-0.9997`, short-text router `84.4×–85.5×` faster `<=106` tok, `0` GPU; 32K unshipped due to M4 sink collapse) | **Yes** (`CLIP-ViT-B/32` via `convert_clip.py` + `vision.rs` + `embed-image`/`search-images`; M4 vision `315/315` `100%` ANE `11.75 ms`, text `314/330` `95.15%` ANE `2.96 ms`, `0` GPU) | **Yes** (optional zero-sudo `libIOReport.dylib` + `ioreg`) |
| **`ANERun`** (`junmo-kim/ANERun`) | Swift single binary (CoreML) | No (runtime CoreML compile) | Self-test / manifest verification | Decision models (GLiDE / Elephant); not dedicated cross-encoder RAG server | No (CLI, HTTP API, playground) | Not documented | Model-dependent fixed CoreML buckets | Model-dependent | Not documented |
| **`eeANE`** | Python package (CoreML) | No (Python + `coremltools`) | Not built-in daemon audit | Yes (embeddings + reranking) | No (library / server focus) | Not documented | Fixed CoreML sequence lengths | Not primary focus | No |
| **`embeddinggemma-ane`** (`Anemll/anemll-embeddings`, `erjigit17/embeddinggemma-300m-ane-coreml`) | CoreML packages + Python/Swift scripts | No (runtime compile) | `MLComputePlan` reported on model cards | No (embedding models) | No | No | Fixed sequence lengths (e.g., `128`) | Yes on `embeddinggemma-2-ane` (text/image/audio) | No |
| **`embed-ane`** (`Maolon/embed-ane`) | macOS menu bar app + CLI daemon (CoreML) | No | Not documented as built-in HTTP/CLI audit | No (embedding focus) | No (OpenAI `/v1/embeddings` endpoint) | Not documented | Model-dependent | **Yes** (e.g., WeMM-Embedding-2B text/image/video) | No |
| **`ANEMLL`** (`Anemll/Anemll`, `anemll-profile`) | Python + Swift/CoreML (LLM focus) | Xcode typical for iOS/Swift app builds | **Yes** (`anemll-profile` cost-model profiler) | No (LLM generation focus) | No | No | Stateful KV-cache / chunked LLM prefill | No (LLM focus) | Not primary focus |
| **`MLX`** (`ml-explore/mlx`) | C++ / Metal GPU + Python/Swift | No | N/A (Metal GPU, not ANE) | Via Python scripts (`mlx-lm` / custom) | No (framework, not search server) | Custom / framework-level | Yes (GPU KV-cache) | Yes (via `mlx-vlm`) | No (external `powermetrics`) |
| **`Ollama / llama.cpp`** | C++ / Metal GPU (GGUF) | No | N/A (Metal GPU / CPU, not ANE) | Partial / model-dependent (`/v1/embeddings` primary) | No (external RAG stack needed) | Server slot batching (llama.cpp) | Yes (long GPU KV-cache) | Yes (vision GGUFs) | No |
| **`FastEmbed`** (`qdrant/fastembed`) | Python (ONNX Runtime, CPU/CoreML EP) | No | No (`MLComputePlan` not exposed) | Yes (cross-encoder ONNX models) | No (library; pairs with Qdrant) | Batch API (static per call) | Model-dependent ONNX | Yes (CLIP/sparse/image) | No |

**Takeaway:** Individual CoreML/ANE techniques used here (static shapes, 4D channels-first, CPU embedding lookup) are well-established prior art (see [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md)). `ane-sidecar` differentiates on **integration and operational ergonomics**: a single zero-Python, zero-Xcode Rust binary combining embedding, cross-encoder reranking, SQLite FTS5 + Accelerate/`IVF-Flat` v2 hybrid search, MCP, live dashboard, `MLComputePlan` auditing, `libIOReport` energy telemetry, adaptive continuous micro-batching, `CLIP-ViT-B/32` multimodal inference, and 8K `MLState` chunked long-context execution. *(Note: `converter/bisect.py` and `CoreMLPipeline` are in-tree; 4-stage `CoreMLPipeline` is verified in `qwen3-embedding-0.6b-8k-fp16`, while standalone 2-stage BERT/MiniLM bisection remains optional/experimental.)*

---

## 4. Zero-Xcode Runtime Compilation Cache

`ane-sidecar` does **not** require Xcode or `xcrun coremlcompiler`. On first load of any `.mlpackage` or `.mlmodel`, `ane_coreml::ensure_compiled_model` compiles directly via Apple's public `CoreML.framework` API:

```text
~/.ane-sidecar/models/bge-small-en-v1.5-ane4d/model.mlpackage
        │
        ▼  blake3(canonical_source_path)[..16]
~/.ane-sidecar/cache/model-<16-hex-chars>.mlmodelc
```

Design properties in `crates/ane-coreml/src/lib.rs`:

- **Public Async-to-Sync Bridge:** Calls `MLModel::compileModelAtURL_completionHandler` inside an `autoreleasepool` using a `block2::RcBlock` that delivers the result through a bounded-wait `mpsc::channel` (300 s timeout).
- **Deterministic Cache Keys:** Cache directory defaults to `~/.ane-sidecar/cache` (overridable via `ANE_SIDECAR_CACHE_DIR`). The key hashes the canonical source path with `blake3` (first 16 hex chars) plus the file stem so multiple models sharing the filename `model.mlpackage` never collide.
- **Mtime-Based Invalidation:** `latest_mtime` walks the source `.mlpackage` directory tree and the cached `.mlmodelc` directory. Compilation is skipped whenever `dst_mtime >= src_mtime`.
- **Atomic Replacement:** Compiled output is staged in `.<name>.tmp-<pid>` in the cache directory (renaming or falling back to recursive copy across filesystems), then swapped into place with `replace_dir_atomic`. Interrupted builds never corrupt cached artifacts.
- **Single-Compile Multi-Function Reuse & Sonoma Fallback:** On macOS 15+, `load_batch_models` compiles the `.mlpackage` **once**, then opens lightweight `MLModel` instances bound to each `(batch_size, seq_len)` function name via `MLModelConfiguration::setFunctionName`. On macOS 14 (`--compat macos14`), standalone per-bucket packages listed in `manifest.bucket_files` are loaded without multi-function APIs.

---

## 5. Chunking, Static Batch Planner, Continuous Micro-Batching & Pipelines

### Chunking (`crates/ane-index/src/chunker.rs`)
- Respects `.gitignore` rules via the `ignore` crate and skips files larger than `MAX_FILE_BYTES` (`1 MiB`) or containing binary bytes.
- Tuned via the 3-tier A/B in `bench/results/chunker_ab_m4.json`, default `balanced_820` targets `CHUNK_SOFT_MIN_CHARS = 600` to `CHUNK_MAX_CHARS = 820` characters (`CHUNK_FALLBACK_MIN_CHARS = 300`), with `CHUNK_OVERLAP_RATIO = 0.15` line overlap capped at `CHUNK_OVERLAP_MAX_CHARS = 150`. Override at runtime with `ANE_SIDECAR_CHUNK_MAX_CHARS` and `ANE_SIDECAR_CHUNK_SOFT_MIN_CHARS`.
- About `80.8%` of real code chunks fit inside `s=256` (vs `15.7%` at the older `900/1400` defaults), cutting full-repo indexing from `25.57 s` to `15.32 s` (`1.67×` faster) while raising Track C `nDCG@10` from `0.8718` to `0.8818`.
- During `index_workspace`, chunks are accumulated into `MEGA_BATCH_SIZE = 128` batches for `AneEmbedder::embed_batch`, and SQLite transactions commit every `INDEX_COMMIT_MAX_FILES = 64` files or `INDEX_COMMIT_MAX_CHUNKS = 512` chunks (releasing in-memory buffers between commits and resuming cleanly via `blake3` hashes).

### Static Batch Packing (`crates/ane-engine/src/manifest.rs`)
`embed_batch` groups tokenized inputs by padded sequence bucket (`32`, `64`, `128`, `256`, `512`, `1024`) so short snippets never pay quadratic `O(S²)` attention cost for a single long chunk. Within each bucket, `plan_batch_chunks` greedily selects the largest available static batch function satisfying utilization thresholds:

| Batch Size `b` | Threshold to Select `b` | Example (`avail = [1, 8, 16]`) |
| :---: | :--- | :--- |
| `b >= 16` | `remaining >= (b * 3) / 4` (≥ 75% full) | `12` items → `1 × b16`; `11` items → `1 × b8 + 3 × b1` |
| `4 <= b < 16` | `remaining > b / 2` (> 50% full) | `5` items → `1 × b8`; `4` items → `4 × b1` |
| `b == 2` | `remaining >= 2` | `2` items → `1 × b2` |
| `b == 1` | always | fallback for tail items |

Every output vector is mapped back to its original `orig_idx` so caller ordering is always preserved.

### Adaptive TEI-Style Continuous Micro-Batcher (`crates/ane-server/src/batcher.rs`)
`EmbedBatcher` coalesces concurrent single-string and multi-string `POST /v1/embeddings` requests into static ANE batches:
- **Queue capacity:** `DEFAULT_QUEUE_CAPACITY = 1024`.
- **Max coalesced batch:** `DEFAULT_MAX_BATCH_SIZE = 8` (matches compiled `b=8` ANE functions).
- **Adaptive `burst_active` window:** Acquires backpressure permits before coalescing, skips disconnected (`oneshot::Sender::is_closed()`) callers at every stage, dispatches immediately (`0 ms` wait) when idle, and keeps `DEFAULT_WAIT_WINDOW = 1.5 ms` (`ANE_SIDECAR_BATCH_WAIT_MS` override) while `in_flight > 0` or a multi-item batch ran within `BURST_QUIET_RESET = 50 ms`. Dispatches immediately when a full batch arrives.
- **Circuit-broken fault isolation:** Failed batches probe both halves before recursing; if both halves fail, the circuit trips immediately (at most 3 executor calls for any batch size `N`), with `MAX_BISECT_DEPTH = 4` and `MAX_TOTAL_EXEC_CALLS_PER_BATCH = 9` capping worst-case retries.
- **`--interactive` GPU/thermal rate-limiter (`ANE_SIDECAR_INTERACTIVE`, `ANE_SIDECAR_QOS`):** Applies `QOS_CLASS_UTILITY` per batch via RAII `ScopedThreadQos`, waits for prior in-flight work via `tokio::sync::Notify` (zero polling), and caps background throughput to `batch=1` with `5 ms` pacing (~`166 emb/s`) when GPU utilization `>= 45%`, GPU power `>= 3.0 W`, or `thermal >= Fair`.

### Stateful Long-Context & Multi-Stage Pipelines (`ane-coreml` / `ane-engine`)
- **`CoreMLState` (`stateful.rs`), `StatefulAneEmbedder` (`stateful_embedder.rs`), & `converter/convert_qwen3_stateful.py`:** Uses public macOS 15+ `MLState` KV-cache buffers with compact attention masks (`valid_key_mask` + `intra_causal_mask`, cutting mask memory from `64 MiB` → `576 KB`, `113.8×`) to stream causal embeddings in fixed chunks (`DEFAULT_STATEFUL_CHUNK_SIZE = 512`). The 4-stage FP16 `qwen3-embedding-0.6b-8k-fp16` build is verified on M4 (`2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU ops, `79.94%` ops / `86.91%` cost) and served on `POST /v1/embeddings` (`Mutex`, `max_batch=8`, `256 KB`/input cap, `MAX_STATEFUL_HTTP_QUEUED=4` → `HTTP 429`). At 32K (`M/B=8` KV blocks), `stage_0` hits an Apple M4 `CPU_AND_NE` attention-sink collapse in both FP16 and INT8, so no 32K artifact is shipped.
- **`CoreMLPipeline` (`pipeline.rs`) & `converter/bisect.py`:** Runs sequential `.mlpackage` stages (`stage_0.mlpackage` → `stage_1.mlpackage` → ...), handing each stage's output `MLMultiArray` directly to the next stage without host `Vec<f32>` round-trips. Verified on 4-stage `qwen3-embedding-0.6b-8k-fp16`; standalone 2-stage BERT/MiniLM bisection remains optional/experimental.

---

## 6. Concurrency & Locking Invariants

Apple's `MLModel` instances are not safe for concurrent `predictionFromFeatures:error:` calls on the same object, `MLState` requires exclusive mutation, and SQLite connections require serialized mutation. `ane-sidecar` enforces strict, deadlock-free invariants across all threads:

### CoreML Handle Pool & Reusable Buffers (`crates/ane-coreml/src/lib.rs`, `tensor.rs`, `audit.rs`, `qos.rs`)
- Each `(batch_size, seq_len)` entry point in `CoreMLModel` owns a pool of independent handles:
  ```rust
  pool: Vec<Mutex<ModelHandle>>,
  next_slot: AtomicUsize,
  ```
- Each slot reuses pre-allocated `MLMultiArray` inputs and `MLDictionaryFeatureProvider` wrappers across calls, avoiding per-inference tensor allocations.
- Pool size auto-tunes via `ChipProfile` (`Base = 2`, `Pro = 3`, `Max / Ultra = 4`), overridable via `ANE_SIDECAR_CONCURRENCY` (clamped to `1..=8`).
- `acquire_slot()` advances `next_slot` with `Ordering::Relaxed`, computes `start = idx % len`, and probes every slot with `try_lock()` round-robin. Only if **every** handle is busy does it block on `pool[start].lock()`.
- `CoreMLModel::predict_with_state` enforces exclusive access to `MLState` at compile time via `&mut CoreMLState`.
- When `plans.len() > 1 && pool_size > 1`, `AneEmbedder::embed_batch` spawns `pool_size.min(plans.len())` scoped worker threads (`std::thread::scope`) pulling chunk indices via an `AtomicUsize`, driving multiple ANE handles concurrently without heap-allocating tasks.
- Every prediction runs inside an Objective-C `autoreleasepool` so temporary allocations are reclaimed immediately.
- `audit.rs` serializes `MLComputePlan` audits behind in-process `AUDIT_LOCK` plus a cross-process `flock(LOCK_EX)` on `<cache_dir>/.audit.lock`, and only prunes bundles inside the current executable's `com.apple.e5rt.e5bundlecache` directory when `weights/` exists AND `analytics.mil` is missing or 0 bytes (never pruning bundles with valid `analytics.mil`; disable via `ANE_SIDECAR_DISABLE_AUDIT_CACHE_HEAL=1`).
- `ScopedThreadQos` (`qos.rs`) saves the thread's original `(qos_class, relative_priority)` via `pthread_get_qos_class_np` and restores it on `Drop` so Tokio blocking-pool threads are never permanently downgraded.

### IndexStore Lock Ordering & Non-Blocking Updates (`crates/ane-index/src/store.rs`, `ivf.rs`)
```text
STRICT LOCK ORDER:   conn (Mutex<Connection>)  ──►  vector_cache (Mutex<Option<CachedVectors>>)
                                               └──►  ivf_index (Mutex<Option<MmapIvfIndex>>)
```
- Whenever multiple mutexes are held simultaneously, `conn` is **always** acquired before `vector_cache` and `ivf_index`.
- FTS5 BM25 queries execute **after** releasing `vector_cache` and `ivf_index` locks so concurrent vector/IVF searches are not serialized behind SQLite FTS5 scans.
- Write operations (`upsert_file_chunks`, `remove_file`, `index_workspace`) commit their SQLite transaction while holding `conn` and bump `meta.index_generation` atomically in the same transaction:
  - `vector_cache` is updated **incrementally** via `deleted: HashSet<i64>` tombstones and `delta_ids`/`delta_vectors` buffers (compacting only when `deleted.len() + delta_ids.len() >= DELTA_COMPACT_THRESHOLD` = `2_000`) instead of discarding and reloading SQLite.
  - Existing `.ivf` files are **never** deleted on write, and `search()` **never** rebuilds IVF synchronously. If header `db_generation != index_generation`, `search()` serves the active mmap handle while skipping deleted IDs on metadata hydration (zero ghost hits) and spawns at most one background rebuild thread guarded by `ivf_rebuilding: Arc<AtomicBool>`.
- SQLite is configured with `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA busy_timeout = 5000`, and `PRAGMA foreign_keys = ON`.

### Server State (`crates/ane-server/src/lib.rs`)
- Telemetry counters (`requests_served`, `embed_requests`, `rerank_requests`, `total_tokens_embedded`, `total_tokens_reranked`, `total_latency_us`, plus kernel dispatch histograms exposed via `embed_kernel_dispatches` in `/v1/stats`) use lock-free atomics / low-contention tracking on the hot path.
- GPU utilization and `IOReport` power telemetry refresh in the background every `1 s` (stale-while-revalidate), so `/health` and `/v1/stats` never block on TTL expiry.
- `MLComputePlan` audit reports are computed on demand via `tokio::task::spawn_blocking` and cached behind `tokio::sync::RwLock<Option<ComputePlanReport>>`.
- Blocking CoreML inference and SQLite operations always run off the async runtime or inside `spawn_blocking` handlers; the filesystem watcher coalesces bursts with a `400 ms` debounce window.

---

## 7. Storage Format (`f16` Embeddings + `IVF-Flat + mmap` v2)

### SQLite Blob Encoding
Embeddings stored in `chunks.embedding` are encoded as little-endian IEEE 754 `f16` (`2 bytes/dim`) via `half::f16`, cutting database size and disk I/O in **half** relative to `f32` (`4 bytes/dim`):

- **Example (`dim = 384`):** `768 bytes/chunk` (`f16`) vs `1,536 bytes/chunk` (`f32`).
- **Example (`dim = 1024`, Qwen3):** `2,048 bytes/chunk` (`f16`) vs `4,096 bytes/chunk` (`f32`).
- **Precision:** Roundtrip max absolute error is `< 1e-3` on unit-normalized vectors (verified by `f16_encode_decode_roundtrip_precision` in `store.rs`).
- **Backward Compatibility:** `decode_embedding` inspects blob byte length against `expected_dim` and transparently decodes legacy `f32` rows (`len == dim * 4`) alongside new `f16` rows (`len == dim * 2`) in the same database.
- **Dimension Safety:** `index_workspace` records `embedding_dim` and `model_name` in the `meta` table; if you switch to a model with a different dimension, all files are automatically re-indexed cleanly.

### `IVF-Flat + mmap` v2 Sidecar (`crates/ane-index/src/ivf.rs`)
For corpora exceeding `DEFAULT_IVF_THRESHOLD = 100_000` chunks, `MmapIvfIndex` stores a pure-Rust zero-dependency on-disk index alongside the SQLite DB:
- **Header (`ANEIVF01`, `FORMAT_VERSION = 2`, `HEADER_SIZE = 128` bytes):** Stores dimensions, vector count, list count, section offsets, and `db_generation: u64` (bytes `[64..72]`). `open()` enforces `offset >= HEADER_SIZE`, alignment, bounds, and strict non-overlap across all 4 sections.
- **Backing & `SIGBUS` hardening:** Indexes `<= 128 MiB` load into an 8-byte-aligned owned `Vec<u64>` buffer (zero `SIGBUS` risk from external truncation); larger files fall back to read-only `mmap` guarded by advisory `flock(LOCK_SH)` (override via `ANE_SIDECAR_IVF_STORAGE=owned|mmap`).
- **Crash-Safe Atomic Replacement:** Background rebuilds write to a unique sibling temp file (`*.ivf.tmp.*`), call `sync_all()`, set mode `0o444`, and swap into place with `fs::rename()`.

---

## 8. Security & Privacy Posture

- **Offline-First Runtime:** Inference, tokenization, indexing, and hybrid search perform zero outbound network calls. Once `.mlpackage` artifacts exist locally in `~/.ane-sidecar/models`, the runtime operates completely air-gapped. Outbound HTTPS happens only on explicit `ane-sidecar pull` / `ane-sidecar up` (when a starter model is missing) or offline converter runs.
- **Bundle Integrity Verification:** `ane-sidecar pull` fetches and verifies `SHA256SUMS.txt` automatically from GitHub Releases `models-v1` (or `ANE_SIDECAR_MODEL_BASE_URL` / `--repo`). Custom `--url` downloads without `--sha256 <hex>` are rejected unless `--allow-unverified` is explicitly passed. Archive listings reject path traversal, absolute paths, symlinks, hardlinks, devices, and FIFOs before extraction.
- **Zero Python Runtime:** Eliminates Python interpreter supply-chain risk, GIL contention, and virtual-environment fragility in production. Only `converter/` scripts run Python, strictly offline.
- **Loopback, CORS & `Host` Protection:** `ane-sidecar serve` binds to `127.0.0.1:8765` by default and validates localhost `Host` / `Origin` headers to defend against DNS rebinding.
- **Workspace Sandboxing, `0o600` UDS & Opt-In HTTP MCP:** The shared MCP daemon socket (`~/.ane-sidecar/daemon.sock`) is restricted to owner-only `0o600` permissions, and `ane/register_workspace` is accepted strictly over UDS (HTTP `POST /mcp` rejects it with `-32601`). `--allow-root <dir>` restricts `/v1/search` and MCP filesystem tools (`ane_search`, `ane_pack_context`, `ane_find_similar`, `ane_search_images`, `ane_index_path`) to approved directories. Stdio MCP (`ane-sidecar mcp`) is always enabled; HTTP `POST /mcp` is **disabled by default** and requires `--enable-http-mcp --auth-token <token>` (verified with constant-time comparison).
- **MCP Stdio Hygiene:** `init_tracing()` routes all logs strictly to `stderr`; `stdout` emits only single-line JSON-RPC 2.0 responses so protocol framing cannot be corrupted.
- **Safe Query & File Boundaries:** FTS5 queries pass through `build_fts_queries` escaping; malformed queries gracefully fall back to vector search. Workspace indexing respects `.gitignore`, skips binary payloads and files exceeding `1 MiB`, and never executes indexed content.
- **API Honesty & Zero `sudo`:** 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`) for all inference and auditing. Optional zero-sudo `libIOReport.dylib` GPU Watt energy telemetry falls back cleanly when the library, symbols, or Energy Model channels are absent (runtime `dlsym` cannot guard against undocumented future macOS C ABI changes; bypass via `ANE_SIDECAR_DISABLE_IOREPORT=1` or exclude at build time via `--no-default-features`). GPU utilization uses `ioreg -r -c IOAccelerator -d 1`.
