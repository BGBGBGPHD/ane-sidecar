# Architecture

`ane-sidecar` splits cleanly into two decoupled worlds:

1. **Offline Python Converter (`converter/`)** — runs once per model on a developer machine using `PyTorch`, `transformers`, and `coremltools` to produce a verified multi-function (or `--compat macos14` per-bucket) `.mlpackage`, `tokenizer.json`, `model_manifest.json`, and `ref_check.json`. End users pulling pre-converted bundles via `ane-sidecar pull` do **not** need Python at all.
2. **Native Rust Runtime (`crates/`)** — a single compiled binary (`ane-sidecar`) with **zero Python dependency** that compiles `.mlpackage` artifacts on first load via `CoreML.framework`, dispatches inference onto the Apple Neural Engine (ANE), manages the SQLite + FTS5 hybrid index, runs TEI-style continuous micro-batching, and serves OpenAI-compatible HTTP, a built-in telemetry dashboard, and MCP interfaces.

> **Apple APIs & Telemetry Honesty Notice:** **100% Public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`) for all inference & auditing; optional zero-sudo `libIOReport.dylib` for GPU Watt energy telemetry (graceful fallback if unavailable; `libIOReport` is a macOS system library, not a formal App Store public API).** GPU utilization % and memory counters come from macOS's standard `ioreg -r -c IOAccelerator -d 1` command.

---

## 1. Workspace Crate Graph

The Cargo workspace contains five focused crates plus the offline converter package:

```mermaid
flowchart TD
    CLI["ane-cli (binary: ane-sidecar)"]
    SRV["ane-server (axum HTTP + batcher + Dashboard + MCP)"]
    IDX["ane-index (chunker + SQLite/FTS5 + watcher)"]
    ENG["ane-engine (manifest + hub pull + tokenizer + embed/rerank)"]
    CML["ane-coreml (objc2-core-ml + MLState + pipeline + audit + telemetry)"]
    CONV["converter/ (offline Python: convert.py, convert_qwen3.py, ane_4d_pass.py, bisect.py, publish_hf.py)"]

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
| **`ane-coreml`** | `lib.rs`, `tensor.rs`, `chip.rs`, `stateful.rs`, `pipeline.rs`, `audit.rs`, `telemetry.rs`, `power.rs` | `CoreMLModel` handle pool, runtime `.mlpackage` → `.mlmodelc` compilation cache, `ChipProfile` (`M1–M5` auto-tuning), `CoreMLState` (`MLState`, macOS 15+) & N-D tensor builders, `CoreMLPipeline` multi-stage execution, `MLComputePlan` auditor, `ioreg` GPU utilization, and optional zero-sudo `libIOReport.dylib` GPU power sampler. |
| **`ane-engine`** | `manifest.rs`, `hub.rs`, `embedding.rs`, `stateful_embedder.rs`, `reranker.rs` | `ModelManifest` validation (multi-function, legacy, and `--compat macos14` `bucket_files`), zero-Python `pull_model` Hub downloader with optional SHA-256 verification, HuggingFace `tokenizers` integration, bucket padding, `plan_batch_chunks` static batch packing, `AneEmbedder`, `StatefulAneEmbedder` (chunked `MLState` causal prefill), and `AneReranker`. *(Planned v0.4 multimodal `vision.rs` pending Wave 2.)* |
| **`ane-index`** | `chunker.rs`, `store.rs`, `watcher.rs` | `.gitignore`-aware file collection (`ignore` crate), language-aware chunking (`MAX_FILE_BYTES = 1 MiB`), `blake3` incremental change detection, WAL-mode SQLite + FTS5 BM25 + `f16` vector storage, in-memory normalized cosine cache, RRF fusion (`k = 60`), and 400 ms debounced filesystem watcher (`notify`). |
| **`ane-server`** | `lib.rs`, `batcher.rs`, `openai.rs`, `mcp.rs`, `dashboard.html` | Shared `AppState` (lock-free `ServerStats`, `RwLock`-cached `ComputePlanReport`s, live `gpu_power_watts`), TEI-style `EmbedBatcher` continuous micro-batcher (`max_batch_size = 8`, `wait_window = 1.5 ms`), `axum` HTTP server (`/`, `/dashboard`, `/health`, `/v1/models`, `/v1/catalog`, `/v1/embeddings`, `/v1/rerank`, `/v1/search`, `/v1/ane/audit`, `/v1/stats`, `/mcp`), and MCP JSON-RPC 2.0 stdio server (`ane_search`, `ane_index_path`, `ane_rerank`, `ane_status`). |
| **`ane-cli`** | `main.rs` | `clap` CLI exposing `serve`, `mcp`, `index`, `search`, `embed`, `rerank`, `audit`, `bench`, `pull`, `doctor`, `top`, `install-mcp`, `models list`, and `models catalog`. All logs go exclusively to `stderr` so `stdout` stays clean for MCP JSON-RPC and `--json`. |
| **`converter/`** | `convert.py`, `convert_qwen3.py`, `ane_4d_pass.py`, `bisect.py`, `publish_hf.py`, `models.yaml` | Offline `uv`/`coremltools` exporter producing multi-function FP16/W8A16 INT8 or `--compat macos14` standalone per-bucket `.mlpackage` bundles with precomputed 4D `mask_bias`, optional 4D channels-first `Conv2d` layout rewriting, 2-stage pipeline splitting, deterministic HF release tarballs, per-bucket `MLComputePlan` records, and FP32 parity checks (`ref_check.json`). *(Planned v0.4 `convert_qwen3_stateful.py` & `convert_clip.py` pending Wave 2.)* |

---

## 2. End-to-End Request & Indexing Dataflow

```mermaid
flowchart LR
    subgraph Ingress["Client Ingress"]
        HTTP["HTTP OpenAI API (axum: /v1/embeddings, /v1/rerank, /v1/search, /v1/ane/audit, /v1/stats, /v1/catalog, /health)"]
        MCP["MCP Server (JSON-RPC 2.0 stdio & /mcp)"]
        DASH["Embedded Dashboard (/ and /dashboard)"]
        FS["Local Workspace + 400ms Debounced Watcher (notify + ignore)"]
    end

    subgraph Engine["ane-engine & ane-server: Batching & Tokenization"]
        BATCH["EmbedBatcher (continuous micro-batching: max 8, 1.5ms window)"]
        TOK["HuggingFace Tokenizer (tokenizers crate)"]
        BUCK["Bucket Grouper (64 / 128 / 256 / 512 / 1024)"]
        PLAN["Static Batch Planner (plan_batch_chunks: 1 / 8 / 16)"]
    end

    subgraph Runtime["ane-coreml: Hardware Execution"]
        POOL["CoreMLModel Handle Pool (Mutex ModelHandle slots, try-lock round-robin)"]
        ANE["Apple Neural Engine (CPUAndNeuralEngine; 0 GPU ops)"]
        AUDIT["MLComputePlan Auditor & Telemetry (ioreg + optional libIOReport.dylib)"]
    end

    subgraph Index["ane-index: Hybrid Retrieval Store"]
        SQL["SQLite WAL (chunks, files, meta, f16 BLOB embeddings)"]
        VCACHE["In-Memory Normalized Vector Cache (unrolled dot product -> Top 30)"]
        FTS["SQLite FTS5 BM25 (escaped unicode61 query -> Top 30)"]
        RRF["Reciprocal Rank Fusion (k=60 -> Top 20 candidates)"]
    end

    HTTP --> BATCH --> TOK
    MCP --> TOK
    MCP --> RRF
    DASH --> AUDIT
    FS -->|"chunk + blake3 diff"| TOK

    TOK --> BUCK --> PLAN --> POOL --> ANE
    ANE -->|"embeddings (f32 -> f16 BLOB)"| SQL
    ANE -->|"rerank logits (Top 20)"| MCP
    ANE -->|"vectors / logits"| HTTP

    SQL --> VCACHE --> RRF
    SQL --> FTS --> RRF
    RRF -->|"optional cross-encoder rerank"| PLAN
```

### Hybrid Retrieval Pipeline Details (`IndexStore::search`)

1. **Query Embedding:** `AneEmbedder::embed_query` prepends `manifest.query_prefix` (if configured, e.g., BGE or Qwen3 instruction prefix) and computes a unit-L2-normalized query vector on ANE.
2. **Vector Scan (Top 30):** `IndexStore` acquires `conn`, then `vector_cache`, lazily loading `f16` (or legacy `f32`) BLOBs from SQLite into an in-memory `Vec<(i64, Vec<f32>)>` sorted by `chunk_id` with unit-normalized vectors. Scoring uses `dot_product_unrolled` and `select_nth_unstable_by` to retain the top 30 hits.
3. **Keyword BM25 (Top 30):** `build_fts_query` safely escapes the query for SQLite FTS5 (`unicode61` tokenizer), runs `bm25(chunks_fts)`, negates the score so higher is better, and takes the top 30 keyword matches. Cosine scores for any BM25 hit outside the top-30 vector pool are backfilled via `binary_search_by_key` on the sorted cache.
4. **RRF Fusion (Top 20):** Merges both ranked lists with Reciprocal Rank Fusion (`RRF_K = 60.0`), producing a candidate pool of `max(20, top_k)` snippets.
5. **Cross-Encoder Reranking (Optional):** When `use_rerank` is true and a reranker is loaded, those top candidates are scored as `(query, snippet)` pairs by `AneReranker` on ANE and sorted by raw relevance logit.

---

## 3. Honest Side-by-Side Comparison

Comparison against notable Apple Silicon / local embedding and inference projects, focusing on architecture and verified feature scope rather than cherry-picked claims:

| Project | Runtime Stack | Xcode Required? | CoreML / ANE Audit? | Reranker? | Hybrid Search + MCP? | Continuous Batching? | Long Context | Multimodal | Live Power Telemetry |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ane-sidecar`** *(this project)* | Pure Rust (`objc2-core-ml`, single binary) | **No** *(runtime `MLModel` compile)* | **Yes** (`MLComputePlan` CLI + `/v1/ane/audit` + Dashboard) | **Yes** (cross-encoder on ANE) | **Yes** (SQLite FTS5 + `f16` cosine + RRF + MCP stdio/`/mcp`) | **Yes** (`EmbedBatcher`, `batcher.rs`, v0.4*) | `1024`-tok verified (`Qwen3-0.6B-INT8`); `MLState` chunked prefill (v0.4*) | `CLIP-ViT-B/32` (v0.4*, pending Wave 2) | **Yes** (optional zero-sudo `libIOReport.dylib` + `ioreg`) |
| **`ANERun`** (`junmo-kim/ANERun`) | Swift single binary (CoreML) | No (runtime CoreML compile) | Self-test / manifest verification | Decision models (GLiDE / Elephant); not dedicated cross-encoder RAG server | No (CLI, HTTP API, playground) | Not documented | Model-dependent fixed CoreML buckets | Model-dependent | Not documented |
| **`eeANE`** | Python package (CoreML) | No (Python + `coremltools`) | Not built-in daemon audit | Yes (embeddings + reranking) | No (library / server focus) | Not documented | Fixed CoreML sequence lengths | Not primary focus | No |
| **`embeddinggemma-ane`** (`Anemll/anemll-embeddings`, `erjigit17/embeddinggemma-300m-ane-coreml`) | CoreML packages + Python/Swift scripts | No (runtime compile) | `MLComputePlan` reported on model cards | No (embedding models) | No | No | Fixed sequence lengths (e.g., `128`) | Yes on `embeddinggemma-2-ane` (text/image/audio) | No |
| **`embed-ane`** (`Maolon/embed-ane`) | macOS menu bar app + CLI daemon (CoreML) | No | Not documented as built-in HTTP/CLI audit | No (embedding focus) | No (OpenAI `/v1/embeddings` endpoint) | Not documented | Model-dependent | **Yes** (e.g., WeMM-Embedding-2B text/image/video) | No |
| **`ANEMLL`** (`Anemll/Anemll`, `anemll-profile`) | Python + Swift/CoreML (LLM focus) | Xcode typical for iOS/Swift app builds | **Yes** (`anemll-profile` cost-model profiler) | No (LLM generation focus) | No | No | Stateful KV-cache / chunked LLM prefill | No (LLM focus) | Not primary focus |
| **`MLX`** (`ml-explore/mlx`) | C++ / Metal GPU + Python/Swift | No | N/A (Metal GPU, not ANE) | Via Python scripts (`mlx-lm` / custom) | No (framework, not search server) | Custom / framework-level | Yes (GPU KV-cache) | Yes (via `mlx-vlm`) | No (external `powermetrics`) |
| **`Ollama / llama.cpp`** | C++ / Metal GPU (GGUF) | No | N/A (Metal GPU / CPU, not ANE) | Partial / model-dependent (`/v1/embeddings` primary) | No (external RAG stack needed) | Server slot batching (llama.cpp) | Yes (long GPU KV-cache) | Yes (vision GGUFs) | No |
| **`FastEmbed`** (`qdrant/fastembed`) | Python (ONNX Runtime, CPU/CoreML EP) | No | No (`MLComputePlan` not exposed) | Yes (cross-encoder ONNX models) | No (library; pairs with Qdrant) | Batch API (static per call) | Model-dependent ONNX | Yes (CLIP/sparse/image) | No |

\* *v0.4 components: `EmbedBatcher` (`batcher.rs`), `CoreMLState` (`stateful.rs`), `StatefulAneEmbedder` (`stateful_embedder.rs`), `CoreMLPipeline` (`pipeline.rs`), `bisect.py`, and `ane_4d_pass.py` exist in-tree; final end-to-end Wave 2 benchmarks and `convert_qwen3_stateful.py` / `convert_clip.py` / `vision.rs` verification numbers are pending and intentionally not fabricated here.*

**Takeaway:** Individual CoreML/ANE principles used here (static shapes, 4D channels-first, CPU embedding lookup) are well-established prior art (see [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md)). `ane-sidecar` differentiates on **integration and operational ergonomics**: a single zero-Python, zero-Xcode Rust binary combining embedding + cross-encoder reranking + SQLite FTS5/RRF hybrid search + MCP + live dashboard + `MLComputePlan` auditing + optional `libIOReport` energy telemetry, alongside continuous micro-batching, `bisect.py` pipeline splitting, and `MLState` chunked long-context execution.

---

## 4. Zero-Xcode Runtime Compilation Cache

`ane-sidecar` does **not** require Xcode or `xcrun coremlcompiler`. On first load of any `.mlpackage` or `.mlmodel`, `ane_coreml::ensure_compiled_model` compiles directly via Apple's public `CoreML.framework` API:

```text
~/.ane-sidecar/models/bge-small-en-v1.5/model.mlpackage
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

## 5. Static Batch Planner, Continuous Micro-Batching & Multi-Stage Pipelines

### Chunking (`crates/ane-index/src/chunker.rs`)
- Respects `.gitignore` rules via the `ignore` crate and skips files larger than `MAX_FILE_BYTES` (`1 MiB`) or containing binary bytes.
- Language-aware boundary detection targets `CHUNK_SOFT_MIN_CHARS = 900` to `CHUNK_MAX_CHARS = 1_400` characters (fallback minimum `450`), with `15%` line overlap capped at `260` characters.
- During `index_workspace`, chunks are accumulated into `MEGA_BATCH_SIZE = 128` arrays before invoking `AneEmbedder::embed_batch` to amortize tokenization, grouping, and ANE dispatch overhead.

### Static Batch Packing (`crates/ane-engine/src/manifest.rs`)
`embed_batch` groups tokenized inputs by padded sequence bucket (`64`, `128`, `256`, `512`, `1024`) so short snippets never pay quadratic `O(S²)` attention cost for a single long chunk. Within each bucket, `plan_batch_chunks` greedily selects the largest available static batch function satisfying utilization thresholds:

| Batch Size `b` | Threshold to Select `b` | Example (`avail = [1, 8, 16]`) |
| :---: | :--- | :--- |
| `b >= 16` | `remaining >= (b * 3) / 4` (≥ 75% full) | `12` items → `1 × b16`; `11` items → `1 × b8 + 3 × b1` |
| `4 <= b < 16` | `remaining > b / 2` (> 50% full) | `5` items → `1 × b8`; `4` items → `4 × b1` |
| `b == 2` | `remaining >= 2` | `2` items → `1 × b2` |
| `b == 1` | always | fallback for tail items |

Every output vector is mapped back to its original `orig_idx` so caller ordering is always preserved.

### TEI-Style Continuous Micro-Batcher (`crates/ane-server/src/batcher.rs`)
`EmbedBatcher` coalesces concurrent single-string and multi-string `POST /v1/embeddings` requests into static ANE batches:
- **Queue capacity:** `DEFAULT_QUEUE_CAPACITY = 1024`.
- **Max coalesced batch:** `DEFAULT_MAX_BATCH_SIZE = 8` (matches compiled `b=8` ANE functions).
- **Wait window:** `DEFAULT_WAIT_WINDOW = 1.5 ms` (`ANE_SIDECAR_BATCH_WAIT_MS` override). Dispatches immediately when a full batch arrives and pipelines across the multi-handle CoreML pool.

### Stateful Long-Context & Multi-Stage Pipelines (`ane-coreml` / `ane-engine`)
- **`CoreMLState` (`stateful.rs`) & `StatefulAneEmbedder` (`stateful_embedder.rs`):** Uses public macOS 15+ `MLState` KV-cache buffers to stream causal embeddings in fixed chunks (`DEFAULT_STATEFUL_CHUNK_SIZE = 512`, `DEFAULT_STATEFUL_MAX_SEQ_LEN = 32_768`) while keeping per-step compute fixed.
- **`CoreMLPipeline` (`pipeline.rs`) & `converter/bisect.py`:** Runs sequential bisected `.mlpackage` stages (`stage_0.mlpackage` → `stage_1.mlpackage`), handing stage `0`'s output `MLMultiArray` directly to stage `1` without host `Vec<f32>` round-trips.

---

## 6. Concurrency & Locking Invariants

Apple's `MLModel` instances are not safe for concurrent `predictionFromFeatures:error:` calls on the same object, `MLState` requires exclusive mutation, and SQLite connections require serialized mutation. `ane-sidecar` enforces strict, deadlock-free invariants across all threads:

### CoreML Handle Pool (`crates/ane-coreml/src/lib.rs`)
- Each `(batch_size, seq_len)` entry point in `CoreMLModel` owns a pool of independent handles:
  ```rust
  pool: Vec<Mutex<ModelHandle>>,
  next_slot: AtomicUsize,
  ```
- Pool size auto-tunes via `ChipProfile` (`Base = 2`, `Pro = 3`, `Max / Ultra = 4`), overridable via `ANE_SIDECAR_CONCURRENCY` (clamped to `1..=8`).
- `acquire_slot()` advances `next_slot` with `Ordering::Relaxed`, computes `start = idx % len`, and probes every slot with `try_lock()` round-robin. Only if **every** handle is busy does it block on `pool[start].lock()`.
- `CoreMLModel::predict_with_state` enforces exclusive access to `MLState` at compile time via `&mut CoreMLState`.
- When `plans.len() > 1 && pool_size > 1`, `AneEmbedder::embed_batch` spawns `pool_size.min(plans.len())` scoped worker threads (`std::thread::scope`) pulling chunk indices via an `AtomicUsize`, driving multiple ANE handles concurrently without heap-allocating tasks.
- Every prediction runs inside an Objective-C `autoreleasepool` so temporary `MLDictionaryFeatureProvider` and `NSArray` allocations are reclaimed immediately rather than accumulating on worker threads.

### IndexStore Lock Ordering (`crates/ane-index/src/store.rs`)
```text
STRICT LOCK ORDER:   conn (Mutex<Connection>)  ──►  vector_cache (Mutex<Option<CachedVectors>>)
```
- Whenever both mutexes are held simultaneously (e.g., lazy cache load or top-K vector search + FTS5 BM25 backfill inside `retrieve_candidates`), `conn` is **always** acquired before `vector_cache`.
- Write operations (`upsert_file_chunks`, `remove_file`, `index_workspace`) commit their SQLite transaction while holding `conn`, then call `invalidate_vector_cache()` (setting the cache to `None`) so subsequent reads rebuild strictly from committed state.
- SQLite is configured with `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA busy_timeout = 5000`, and `PRAGMA foreign_keys = ON`.

### Server State (`crates/ane-server/src/lib.rs`)
- Telemetry counters (`requests_served`, `embed_requests`, `rerank_requests`, `total_tokens_embedded`, `total_tokens_reranked`, `total_latency_us`) use `AtomicU64` with `Ordering::Relaxed` — zero mutex contention on the hot path.
- `MLComputePlan` audit reports are computed on demand via `tokio::task::spawn_blocking` and cached behind `tokio::sync::RwLock<Option<ComputePlanReport>>`.
- Blocking CoreML inference and SQLite operations always run off the async runtime or inside `spawn_blocking` handlers; the filesystem watcher coalesces bursts with a `400 ms` debounce window.

---

## 7. Storage Format (`f16` Embeddings + Legacy Compatibility)

Embeddings stored in `chunks.embedding` are encoded as little-endian IEEE 754 `f16` (`2 bytes/dim`) via `half::f16`, cutting database size and disk I/O in **half** relative to `f32` (`4 bytes/dim`):

- **Example (`dim = 384`):** `768 bytes/chunk` (`f16`) vs `1,536 bytes/chunk` (`f32`).
- **Example (`dim = 1024`, Qwen3):** `2,048 bytes/chunk` (`f16`) vs `4,096 bytes/chunk` (`f32`).
- **Precision:** Roundtrip max absolute error is `< 1e-3` on unit-normalized vectors (verified by `f16_encode_decode_roundtrip_precision` in `store.rs`).
- **Backward Compatibility:** `decode_embedding` inspects blob byte length against `expected_dim` and transparently decodes legacy `f32` rows (`len == dim * 4`) alongside new `f16` rows (`len == dim * 2`) in the same database.
- **Dimension Safety:** `index_workspace` records `embedding_dim` and `model_name` in the `meta` table; if you switch to a model with a different dimension, all files are automatically re-indexed cleanly.

---

## 8. Security & Privacy Posture

- **Offline-First Runtime:** Inference, tokenization, indexing, and hybrid search perform zero outbound network calls. Once `.mlpackage` artifacts exist locally in `~/.ane-sidecar/models`, the runtime operates completely air-gapped. Outbound HTTPS happens only on explicit `ane-sidecar pull` (supports `--sha256` verification) or offline converter runs.
- **Zero Python Runtime:** Eliminates Python interpreter supply-chain risk, GIL contention, and virtual-environment fragility in production. Only `converter/` scripts run Python, strictly offline.
- **Loopback by Default:** `ane-sidecar serve` binds to `127.0.0.1:8765` (explicit `--host` required to expose externally).
- **MCP Stdio Hygiene:** `init_tracing()` routes all logs strictly to `stderr`; `stdout` emits only single-line JSON-RPC 2.0 responses so protocol framing cannot be corrupted.
- **Safe Query & File Boundaries:** FTS5 queries pass through `build_fts_query` escaping; malformed queries gracefully fall back to vector search. Workspace indexing respects `.gitignore`, skips binary payloads and files exceeding `1 MiB`, and never executes indexed content.
- **API Honesty & Zero `sudo`:** **100% Public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`) for all inference & auditing; optional zero-sudo `libIOReport.dylib` for GPU Watt energy telemetry (graceful fallback if unavailable; `libIOReport` is a macOS system library, not a formal App Store public API).** GPU utilization uses `ioreg -r -c IOAccelerator -d 1`.
