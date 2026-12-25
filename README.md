<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar — Zero-GPU Apple Neural Engine Sidecar" width="100%" />
</p>

<p align="center">
  <b>English</b> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Apple%20Silicon%20(arm64)-0f172a?logo=apple&logoColor=white" />
  <img alt="License" src="https://img.shields.io/badge/license-MIT-10b981" />
  <img alt="CoreML" src="https://img.shields.io/badge/CoreML-Public%20APIs-38bdf8" />
  <img alt="Xcode" src="https://img.shields.io/badge/Xcode-Not%20Required-6366f1" />
  <img alt="GPU Ops" src="https://img.shields.io/badge/MLComputePlan-0%20GPU%20Ops-059669" />
</p>

**Stop letting your Mac's Apple Neural Engine sit idle.**

`ane-sidecar` is a pure-Rust, zero-Xcode local AI sidecar for Apple Silicon that offloads **Embeddings**, **Reranking**, and **Hybrid Codebase Search (OpenAI API + MCP + Live Web Dashboard)** directly onto the **Apple Neural Engine (ANE)** — leaving your Metal GPU free for local LLMs, rendering, or games.

- **Verified `0` GPU Ops** via Apple's native `MLComputePlan` audit (up to **`99.78%` ANE ops** on 4D Conv2d).
- **Zero-sudo live GPU Watts** via `libIOReport.dylib`: **`0.12–0.41 W`** on ANE vs **`2.4–5.2 W`** on Metal GPU (**`7–13×` lower GPU power**).
- **Drop-in OpenAI API** (`/v1/embeddings` with Matryoshka `dimensions` & `base64`, `/v1/rerank`, `/v1/search`).
- **Native MCP Server** (stdio always enabled; Streamable HTTP `POST /mcp` opt-in via `--enable-http-mcp --auth-token <token>`) for **Claude Code**, **Cursor**, **Codex**, and **Trae**.
- **Built-in Live Dashboard** (`http://127.0.0.1:8765/dashboard`) + ANSI terminal monitor (`ane-sidecar top`).

> **API & Telemetry Note:** Inference & auditing: 100% public CoreML APIs; optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`).
> **Language Note:** `bge-small-en-v1.5*` is **English-only**. For Chinese or multilingual queries, pass `--zh` (`paraphrase-multilingual-minilm-ane4d`) or use `qwen3-embedding-0.6b-int8`.

---

## 30-Second Quickstart (No Rust · No Python · No Xcode)

### 1. Install (Apple Silicon macOS)

```bash
# English 4D ANE starter models (~115 MB total)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# Or Chinese / Multilingual (50+ languages)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

### 2. Start Everything in One Command

```bash
# Pulls starter 4D models if missing, indexes current folder, serves API & opens Dashboard
ane-sidecar up --open

# Chinese / Multilingual mode
ane-sidecar up --zh --open

# Compact W8A16 INT8 mode (for 8 GB Macs)
ane-sidecar up --int8 --open
```

### 3. Pick Your Workflow

| Use Case | Copy-Paste Command / Snippet |
| :--- | :--- |
| **Claude Code / Cursor / Codex (MCP)** | `ane-sidecar install-mcp --client claude-code --workspace .` *(or `--client cursor` / `codex` / `trae`)* |
| **OpenAI Python SDK** | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| **CLI Search / Monitor / Audit** | `ane-sidecar search "MLComputePlan" --path .` · `ane-sidecar top` · `ane-sidecar audit` |

> **Pre-converted model bundles:** `ane-sidecar pull` & `ane-sidecar up` download verified `.tar.gz` bundles + `SHA256SUMS.txt` from GitHub Releases `models-v1` (override mirror with `ANE_SIDECAR_MODEL_BASE_URL`, or use `--repo <hf-org/repo>` / `--url <tarball> --sha256 <hex>`).

---

## Apple M4 Real Hardware Benchmarks

![ANE-Sidecar Apple M4 Real Hardware Benchmark](assets/benchmark-m4.svg)

Measured directly on **Apple M4 (16 GB unified memory, macOS 27.2 `26B123`)**. Raw JSON: [`bench/results/m4_benchmark.json`](bench/results/m4_benchmark.json).

### Peak Batched Throughput & Live GPU Power (`b=8, seq_len=64`, zero-sudo `IOReport`)

| Model | Kind | Disk Size | Throughput | Latency / Item | GPU Power | ANE Op Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`ms-marco-minilm-l6`** | Reranker (FP16) | `47.47 MB` | **`4,085.7 pairs/s`** | **`0.245 ms`** | **`0.242 W`** | **`95.60%` (`0` GPU)** |
| **`bge-small-en-v1.5`** | Embedding (FP16) | `67.92 MB` | **`2,235.9 emb/s`** | **`0.447 ms`** | **`0.360 W`** | **`97.70%` (`0` GPU)** |
| **`paraphrase-multilingual-minilm`** | ZH/EN Embedding (FP16) | `228.70 MB` | **`2,187.6 emb/s`** | **`0.457 ms`** | **`0.257 W`** | **`98.71%` (`0` GPU)** |
| **`bge-small-en-v1.5-int8`** | Embedding (**W8A16**) | **`34.69 MB`** | **`2,187.2 emb/s`** | **`0.457 ms`** | **`0.271 W`** | **`96.43%` (`0` GPU)** |

*(With 4D Conv2d, `paraphrase-multilingual-minilm-ane4d` hits **`3,333.3 emb/s`** at `b8_s64` and `bge-small-en-v1.5-ane4d` hits **`1,281.6 ± 23.8 emb/s`** at `b8_s128` using just **`0.12 W`** GPU power.)*

---

<details>
<summary><b>Detailed Benchmarks: GPU Contention, Head-to-Head, Ollama & Optimization Ladder</b></summary>

### Concurrent Metal GPU Contention (Active Local LLM / Render Simulation)

Sustained PyTorch MPS `FP16` `2048×2048` matmul loop running **concurrently** with continuous background indexing (`bge-small-en-v1.5`, `seq_len=256` unless noted):

| Scenario | Foreground GPU | Slowdown | Background Embed Tput |
| :--- | :---: | :---: | :---: |
| **MPS GPU Solo (Baseline)** | `2.488 TFLOPS` | `0.0%` | — |
| **+ Sidecar on GPU (`CpuAndGPU`)** | `2.058 TFLOPS` | **`-17.3%`** | `76.2 emb/s` |
| **+ Sidecar on ANE FP16 (`b=1`)** | **`2.313 TFLOPS`** | **`-7.0%`** | **`265.7 emb/s` (`3.49×` faster)** |
| **+ Sidecar on ANE INT8 W8A16 (`b=1`)** | **`2.301 TFLOPS`** | **`-7.5%`** | **`261.9 emb/s` (`3.44×` faster)** |
| **+ Sidecar on ANE Batched (`b=8, s=128`)** | **`2.193 TFLOPS`** | **`-11.9%`** | **`803.1 emb/s` (`10.5×` faster)** |

> **Why `-7.0%` instead of `0.0%`?** Honest hardware physics: unified memory bandwidth and the single CPU `ios18.gather` token-embedding lookup still share SoC power/memory budget — yet offloading matrix compute to ANE cuts GPU slowdown by **2.5×** while boosting concurrent indexing throughput by **3.49× to 10.5×**.

### Same-Model Head-to-Head (`BAAI/bge-small-en-v1.5`, Quiet M4) & Preliminary Ollama Contention

Raw JSON: [`bench/results/head_to_head_m4.json`](bench/results/head_to_head_m4.json) (same-model, same-corpus comparison on Apple M4 16 GB):

| Engine | Batch | Throughput | Latency / Item | GPU Power (`IOReport`) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch MPS (FP16)** | `1` / `8` | `41.8` / `113.2 emb/s` | `23.94` / `8.83 ms` | `1.39` / `4.43 W` |
| **MLX (Metal GPU FP16)** | `1` / `8` | `146.8` / `205.4 emb/s` | `6.81` / `4.87 ms` | `5.98` / `5.45 W` |
| **FastEmbed (ONNX CPU)** | `1` / `8` | `185.0` / `196.1 emb/s` | `5.41` / `5.10 ms` | `0.39` / `0.62 W` |
| **`ane-sidecar` CoreML GPU (`s=128`)** | `1` | `167.7 emb/s` | `5.96 ms` | `6.03 W` |
| **`ane-sidecar` ANE FP16 (`s=128`)** | `1` / `8` | **`596.2` / `784.7 emb/s`** | **`1.68` / `1.27 ms`** | **`0.61` / `0.63 W`** |

**Ollama LLM concurrency — preliminary observation (`n=3`, solo stdev `1.34 tok/s`, min `5.429`, max `7.967`)** with **`qwen3.5-9b-abliterated:latest (Q4_K_M)`** (measured back-to-back while a sibling benchmark job was active on the same host, load avg ~24–42):
- **Solo baseline:** `6.95 tok/s` (`±1.34 tok/s`, range `5.43–7.97`)
- **+ PyTorch MPS (`b=8`, GPU):** `5.29 tok/s` (**`-23.8%`**), bg `24.9 emb/s`
- **+ `ane-sidecar` CoreML GPU (`b=1`):** `4.91 tok/s` (**`-29.4%`**), bg `15.8 emb/s`
- **+ `ane-sidecar` ANE INT8 (`b=1`):** `6.55 tok/s` (**`-5.7%`**, within solo noise envelope), bg `134.3 emb/s`
- **+ `ane-sidecar` ANE INT8 (`b=8`):** `5.07 tok/s` (**`-27.0%`**), bg `226.6 emb/s` *(heavy batched ANE traffic still contends on unified memory bandwidth & SoC power)*

### Optimization Progression Ladder (`bge-small-en-v1.5`, `seq_len=128`)

| Config | Throughput | Avg / Batch | Avg / Item | GPU Power (`IOReport`) | ANE / GPU / CPU Ops |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GPU (b=1, w=1)` | `150.7 emb/s` | `6.63 ms` | `6.63 ms` | **`4.036 W`** | `0.0% / 100.0% / 0.0%` |
| `CPU (b=1, w=1)` | `186.3 emb/s` | `5.37 ms` | `5.37 ms` | `0.552 W` | `0.0% / 0.0% / 100.0%` |
| `ANE FP16 (b=1, w=1)` | `572.2 emb/s` | `1.75 ms` | `1.75 ms` | **`0.379 W`** | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=1)` | `672.5 emb/s` | `11.90 ms` | `1.49 ms` | `0.455 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=2)` | **`715.6 emb/s`** | `22.28 ms` | `2.79 ms` | **`0.386 W`** | `97.7% / 0.0% / 2.3%` |
| `ANE INT8 W8A16 (b=1, w=1)` | **`755.9 emb/s`** | **`1.32 ms`** | **`1.32 ms`** | `0.475 W` | `96.4% / 0.0% / 3.6%` |

- **Reranker (`ms-marco-minilm-l6`, `seq_len=128`)**: `GPU b=1` = `257.3/s` (`3.321 W`) vs **`ANE b=8 w=2` = `1,417.3/s` (`0.543 W`, `5.51×` faster)**.
- **Multilingual ZH/EN (`paraphrase-multilingual-minilm`, `seq_len=128`)**: `GPU b=1` = `171.0/s` (`5.167 W`) vs **`ANE b=8` = `772.7/s` (`0.469 W`, `4.52×` faster, `11.0×` lower GPU power)**.

</details>

<details>
<summary><b>7 Hard-Won Apple Silicon CoreML Discoveries</b></summary>

Full write-up in [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md):

1. **`ct.EnumeratedShapes` silently yields 0% ANE on M4 / macOS 27.2** — CoreML falls back to `322/322` CPU ops (`17.4–177.9 ms`). Switching to **CoreML Multi-Function (`save_multifunction`)** with deduplicated weights gives **`14–21×` faster** execution (`0.93–12.78 ms`).
2. **Precomputed 4D `mask_bias` eliminates CPU mask fallbacks** — `bge-small-en-v1.5` drops from `12 → 7` CPU ops (**`97.70%` ANE**, `-16.7%` latency); `paraphrase-multilingual-minilm` drops from **`21 → 4` CPU ops** (**`98.71%` ANE**, `-19.1%` latency).
3. **W8A16 `per_channel` vs `per_block` trap** — `per_channel` `linear_symmetric` INT8 keeps **`96.43%` ANE** (`67.92 MB → 34.69 MB`, **`-48.9%`**, cosine `0.99925+`); `per_block` (`32`/`64`) drops to **`0.0%` ANE** (`2.8×` slower on CPU!).
4. **`b=8` beats `b=16` on M4 ANE** — `b=16` was empirically `3.3–4.9%` *slower* per item than `b=8` for both FP16 and INT8, so `ane-sidecar` defaults to `[1, 8]`.
5. **4D `Conv2d` (`ane_4d_conv2d_bkhq`) A/B on M4 (`bge-small-en-v1.5`, `ms-marco-minilm-l6`, `paraphrase-multilingual-minilm`)** — Raw JSON: [`bench/results/ane_4d_ab_m4.json`](bench/results/ane_4d_ab_m4.json), [`bench/results/multilingual_4d_ab_m4.json`](bench/results/multilingual_4d_ab_m4.json). **Each wins 6/7 shapes** (`b1_s64` favors 3D): `bge-small-en-v1.5-ane4d` hits up to **`1.595×`** (`99.56%` ops / `63.49%` cost @ `b1_s128`, `0` GPU); `ms-marco-minilm-l6-ane4d` (`45.82 MB`) hits up to **`1.585×`** (`99.12–99.23%` ops, `0` GPU); **`paraphrase-multilingual-minilm-ane4d`** (`228.75 MB`) hits up to **`1.614×`** @ `1×256` (**`99.72–99.78%` ops**, `0` GPU, `b8_s64` **`3,333.3 emb/s`**, `min_cos` `0.999988–0.999992`). XLM-RoBERTa support (`pad_token_id=1`, RoBERTa position offset, `RobertaClassificationHead`) for `bge-reranker-base-ane4d` is converter-ready (local M4 export pending weight download).
6. **Stateful Compact-Mask `Qwen3-Embedding-0.6B` (8K Verified) & M4 32K Sink-Collapse Finding** — Compact masks (`valid_key_mask` + `intra_causal_mask`) cut per-call attention mask memory from **`64 MiB → 576 KB` (`113.8×`)**. On M4, the 4-stage `MLState` FP16 **`qwen3-embedding-0.6b-8k-fp16`** model passes numerical parity (`2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU ops, `79.94%` ops / `86.91%` cost). At 32K (`M/B=8` KV blocks), `stage_0` hits an Apple M4 `CPU_AND_NE` precision/attention-sink collapse in *both* FP16 and INT8 (`ref_max=6526.9 → 1181.0`, `all_cos=0.9405`), so we do not ship a failing 32K artifact.
7. **macOS CoreML / E5RT `analytics.mil` audit-cache self-healing** — Concurrent or interrupted `MLComputePlan` compilations can leave poisoned `H16G.bundle/` entries (with `weights/` but missing/0-byte `analytics.mil`) that break future audits while inference keeps working. `crates/ane-coreml/src/audit.rs` serializes audits via `AUDIT_LOCK` and surgically prunes only poisoned audit bundles on retry, never touching healthy inference caches.

</details>

<details>
<summary><b>HTTP Concurrency, IVF-Flat + mmap v2 Scaling & Stage 5 Credibility Benchmarks</b></summary>

### HTTP Server Concurrency (`bench/results/concurrency_m4.json`)

Release build (`target/release/ane-sidecar`, **`6.9 MB`** stripped fat-LTO binary), `POST /v1/embeddings` (`bge-small-en-v1.5-int8`, Rust HTTP/1.1 keep-alive with `TCP_NODELAY`, `crates/ane-server/tests/concurrency_bench.rs`), adaptive micro-batching (`burst_active`: 0 ms when idle, `1.5 ms` coalescing while `in_flight > 0` or `last_batch > 1` within `50 ms`):

| Concurrency | Throughput | P50 Latency | P95 Latency | Batches | Avg Batch Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | **`839.5 req/s`** | **`0.65 ms`** | `3.46 ms` | `128` | `1.00` |
| `c=8` | **`1,726.4 req/s`** | **`4.29 ms`** | `7.20 ms` | `16` | **`8.00`** |
| `c=16` | **`2,237.7 req/s`** | **`6.96 ms`** | **`7.55 ms`** | `16` | **`8.00`** |
| `c=32` | **`2,205.3 req/s`** | `13.89 ms` | `14.98 ms` | `16` | **`8.00`** |

- **Background stale-while-revalidate telemetry (`1 s` refresh)**: `/health` & `/v1/stats` never block on TTL expiry — keep-alive p50 `~0.16 ms` (`47–48 ms → 0.16 ms`), fresh-TCP 2.25 s span max `3.37 ms` / `1.68 ms` (zero `46 ms` spikes).
- **Rerank windowing + adaptive pool (`tailguard`, 10 queries)**: rerank-only `124.7 ms → 19.6 ms` (`6.37×` faster), end-to-end `126.1 ms → 21.2 ms` (`5.94×` faster), tokens `7,307 → 1,574` (`4.64×` fewer), with confidence-gated RRF fusion preventing noisy negative logits from degrading code search.
- **Unified `[0, 1]` search `score` scale**: `score` is always normalized to `[0, 1]` whether reranking is on or off (raw `rrf_score` and `rerank_score` remain preserved on every hit).
- **Auto-prefer installed 4D ANE models & HTTP 8K stateful support**: `serve`/`mcp`/`index`/`search` automatically prefer `bge-small-en-v1.5-ane4d` and `ms-marco-minilm-l6-ane4d` when installed (explicit flags always win; clean fallback to 3D). `serve --embed-model qwen3-embedding-0.6b-8k-fp16` serves 8K stateful `MLState` embeddings over `POST /v1/embeddings` (single-concurrency `Mutex`, `max_batch=8`, `256 KB`/input cap, bounded queue `MAX_STATEFUL_HTTP_QUEUED=4` returning `HTTP 429` when full, and clear `HTTP 400` on `/v1/search`).

### Streaming Workspace Indexing & `IVF-Flat + mmap` v2 (`bench/results/index_scale_m4.json`, `bench/results/ivf_real_m4.json`, `bench/results/ivf_1m_m4.json`)

- `index_workspace` commits in bounded SQLite transactions (`64` files or `512` chunks per batch, clearing in-memory buffers + logging progress, crash-resumable via `blake3` hashes). Up to `100,000` chunks uses a contiguous row-major `f32` vector cache with **Apple Accelerate `cblas_sgemv` (AMX/NEON)**, zero-`O(N)`-alloc top-K selection, and **FTS5 subquery `LIMIT`-before-`JOIN`**:
  - `10,000 chunks`: `15.2 MB` DB / `14.6 MB` cache, vector-only **`p50 = 0.27 ms`** (`p95 = 0.45 ms`), hybrid **`p50 = 0.73 ms`** (`p95 = 1.71 ms`, down from `5.20 ms` / `2.71 ms`)
  - `50,000 chunks`: `64.4 MB` DB / `73.2 MB` cache, vector-only **`p50 = 1.70 ms`** (`p95 = 3.48 ms`), hybrid **`p50 = 3.28 ms`** (`p95 = 5.66 ms`, down from `26.02 ms` / `13.22 ms`)
  - `100,000 chunks`: `127.5 MB` DB / `146.5 MB` cache, vector-only **`p50 = 2.99 ms`** (`p95 = 3.38 ms`), hybrid **`p50 = 6.25 ms`** (`p95 = 6.67 ms`, down from `45.20 ms` / `26.73 ms`)
- **`IVF-Flat + mmap` v2 (pure-Rust, zero external deps, `ANEIVF01` FP16 + `db_generation` header + atomic rename + background rebuild)**: writes bump SQLite `index_generation` without deleting `.ivf` or blocking `search()`; stale snapshots skip deleted rows (zero ghost hits) and rebuild on a background thread; FTS5 BM25 queries no longer hold vector/IVF locks.
  - **Real code manifold (`bench/results/ivf_real_m4.json`, 49,900 indexed + 100 held-out Python chunks embedded on ANE, `K=256`, build `0.57 s`, `37.3 MB`):** `nprobe=16` **`p50=0.20 ms` / `p99=0.27 ms` / `Recall@10=0.9950`**; `nprobe=24` **`p50=0.30 ms` / `p99=0.48 ms` / `Recall@10=0.9990`** *(live delete check: `search_during_stale_ms=0.631`, zero ghost hits, bg rebuild synced `db_generation`)*.
  - **1M synthetic-cluster scaling (`bench/results/ivf_1m_m4.json`, tight clusters `spread=0.06` — throughput/memory test, not a recall proxy):** built in `4.45 s` (`741.6 MB` on disk vs `48.01 ms` exact baseline); `nprobe=24` `p50=0.77 ms` / `p99=1.02 ms`.
- **`--interactive` GPU-load rate-limiter & `ScopedThreadQos` (`bench/results/interactive_contention_m4.json`)**: `ane-sidecar serve --interactive` applies `QOS_CLASS_UTILITY` via an RAII `ScopedThreadQos` guard (restoring the Tokio blocking pool thread's original QoS on drop) and rate-limits background throughput (`batch=1, pacing=5 ms`, ~`166 emb/s` cap) when GPU util `>= 45%`, power `>= 3.0 W`, or `thermal >= Fair`. In a warm-chassis `n=15` rotated M4 MPS test (`15 s` pre-warm, `thermal=fair`, solo median `1.022 TFLOPS`, mean `0.991 ± 0.150`): `normal` `b=8` = `-12.54%` (paired mean `-4.84%`, bg `310.5 emb/s`) vs `--interactive` = `-14.51%` (paired mean `-11.59%`, bg `141.8 emb/s`). *Honest takeaway: under warm-chassis `thermal=fair`, `--interactive` acts as a predictable throughput/heat cap rather than a proven foreground MPS speedup.*
- **Hot-path Rust optimizations (Stage 1, zero new deps)**: per-slot `MLMultiArray` + `MLDictionaryFeatureProvider` reuse (`bge-small-en-v1.5-ane4d` `b1_s128` P50 `1.163 → 1.062 ms`, `0.0%` GPU / `0.01 W`; `ms-marco-minilm-l6-ane4d` `b8_s128` P50 `3.180 ms`, `2,464.6 pairs/s`), plus parallel `encode_batch_fast` tokenization with reusable flat scratch buffers for both embeddings and reranking.

### Stage 5 Credibility Benchmarks (`n=15` Alternating Rounds, Real Code Corpus & Ranking Parity)

Full tables & caveats in [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md#12-stage-5-credibility-evidence--tokenizer-truncation-fix-verified-on-m4):

- **One-command CLI suite (`bench/results/cli_h2h_m4.json`):** `ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json` — on Apple M4 (`bge-small-en-v1.5-ane4d`), **`ANE b=8 s=128`** hits **`1,281.6 ± 23.8 emb/s`** (`0.770 ms/item` P50, **`0.12 W`** GPU, `99.6%` ANE ops) vs `GPU b=1 s=128` `100.2 ± 11.0 emb/s` (**`2.39 W`** GPU) and `CPU b=1 s=128` `261.2 ± 11.8 emb/s`.
- **Real 512-chunk code-corpus H2H (`bench/results/stage5_h2h_m4.json`, `p50=319` tokens, `http_prompt_tokens_first_8_chunks: 2351`, `executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`):**
  - **Dynamic/bucketed `<=512` (`b=8`, now with real `b4_s512`/`b8_s512` kernels):** `ane-sidecar` HTTP ANE 4D FP16 **`91.9 ± 20.2 emb/s`** (**`0.27 W`** GPU) vs PyTorch MPS FP16 `33.9 ± 12.0 emb/s` (**`3.45 W`** GPU, **`2.71×` faster at `12.8×` lower GPU power**) vs FastEmbed ONNX CPU `8.3–10.4 emb/s` (**`8.84×–11.07×` faster**). *(Absolute numbers reflect concurrent host load; relative speedups held across runs.)*
  - **Fixed `s=128` control:** ANE 4D FP16 `b=8` **`772.6 ± 308.6 emb/s`** (`0.28 W` GPU) vs PyTorch MPS `122.2 ± 26.8 emb/s` (`3.33 W` GPU) vs FastEmbed ONNX CPU `27.4–29.6 emb/s`.
- **Internal CoreML-vs-FP32 ranking parity regression suite (`bench/results/retrieval_quality_m4.json`, NOT public MTEB/BEIR; zero `|ΔnDCG@10| > 0.01` failures):**
  - **Track A (curated EN, 25×150, `bge-small-en-v1.5`):** FP32 `0.7329` vs 3D/4D FP16 **`0.7325` (`Δ=-0.0004`)** vs W8A16 INT8 `0.7291` (`Δ=-0.0038`).
  - **Track B (curated ZH/EN, 20×100, `paraphrase-multilingual-MiniLM-L12-v2`):** FP32 `0.2430` vs 3D/4D FP16 **`0.2430` (`Δ=+0.0000`)** *(symmetric paraphrase model, exact ranking parity)*.
  - **Track C (`crates/`, 20 queries, 940 chunks / 32 files):** dense FP32 `0.8843` vs dense 4D FP16 **`0.8843` (`Δ=+0.0000`)** vs dense INT8 `0.8796` (`Δ=-0.0047`) vs live Rust hybrid+rerank `0.8903` (`MRR@10=0.9500`; `±0.006` on 20 queries is not statistically significant).
- **Bug fix:** Cleared conversion-time baked-in `truncation`/`padding` in `ane-engine` (and `converter/ane_4d_pass.py`) after Stage 5 caught `bge-small-en-v1.5-ane4d/tokenizer.json` silently truncating inputs to `128` tokens.
- **Indexing & hybrid retrieval sprint (`bench/results/chunker_ab_m4.json`, `bench/results/index_scale_m4.json`):**
  - **FTS5 stopword + `AND`-first / `OR`-backfill (Cut #2):** 100K hybrid search P50 dropped **`26.73 ms → 6.25 ms` (`4.28×` faster; `7.2×` vs original `45.20 ms`)**.
  - **Data-backed chunker tuning (Cut #1):** 3-tier real `crates/` A/B (`1400` vs `820` vs `460`) promoted **`balanced_820` (`600 / 820` chars)** as default — **`1.67×` faster** full-repo indexing (`25.57 s → 15.32 s`, `>256` tokens `84.3% → 19.2%`), **`+0.0100` `nDCG@10`** (`0.8718 → 0.8818`), and **`+0.0250` `Recall@10`** (`0.8750 → 0.9000`); `aggressive_460` tied wall time (`15.27 s`) while hurting `nDCG@10` (`0.8519`).
  - **Incremental `vector_cache` delta + 3-stage timing (Cuts #3–#4):** Writes patch an in-memory tombstone/delta buffer (`compact >= 2,000`) instead of reloading SQLite; 3-stage profile shows **`embed_ms` is `99.2%`** (`5,352.9 / 5,393.7 ms`) and `sqlite_commit_ms` is **`0.4%` (`23.4 ms`)**, so an async SQLite write pipeline is unnecessary.

</details>

<details>
<summary><b>Build From Source, Offline Model Conversion & Homebrew</b></summary>

```bash
# Build from a local clone (CommandLineTools is enough — no Xcode needed)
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

Homebrew formula: [`packaging/homebrew/ane-sidecar.rb`](packaging/homebrew/ane-sidecar.rb) (includes `service do` block for `brew services start ane-sidecar`).

</details>

---

## HTTP Endpoints (`http://127.0.0.1:8765`)

| Route | Purpose |
| :--- | :--- |
| `GET /` · `GET /dashboard` | Embedded zero-dependency live dark-mode monitor & search playground |
| `POST /v1/embeddings` | Drop-in OpenAI SDK (`input` string/array, Matryoshka `dimensions`, `float`/`base64`) |
| `POST /v1/rerank` | Cohere/Jina-compatible ANE cross-encoder reranking |
| `POST /v1/search` | Hybrid `f16` vector + FTS5 BM25 + RRF + ANE rerank search |
| `POST /mcp` | Opt-in Streamable HTTP JSON-RPC 2.0 MCP endpoint (disabled by default; enable with `--enable-http-mcp --auth-token <token>`) |
| `GET /v1/ane/audit` | Live `MLComputePlan` JSON audit report |
| `GET /v1/stats` · `GET /health` | Requests, tokens, latency, GPU util %, and live `IOReport` GPU Watts |

### Security Defaults

- **Localhost CORS & `Host` protection** enabled by default (binds to `127.0.0.1:8765`).
- **Workspace sandboxing:** Pass `--allow-root <dir>` to restrict `/v1/search` and MCP file/index access to approved directories.
- **HTTP `/mcp` disabled by default:** Stdio MCP (`ane-sidecar mcp`) is always enabled; enable HTTP `POST /mcp` only with `--enable-http-mcp --auth-token <token>`.
- **Bundle integrity:** `ane-sidecar pull` verifies `SHA256SUMS.txt` automatically; custom `--url` downloads without `--sha256 <hex>` require explicit `--allow-unverified`.

---

## Documentation & Ecosystem

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Crate graph, Mermaid dataflow, locking invariants, handle pool
- [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md) — Deep dive into every M4 ANE pitfall & fix
- [`docs/MODELS.md`](docs/MODELS.md) — Model presets, FP16 vs W8A16 guide, custom HF conversion
- [`examples/`](examples/) — Official `openai` Python SDK, LangChain, LlamaIndex, MCP JSONs, `curl_demo.sh`
- [`docs/LAUNCH_KIT.md`](docs/LAUNCH_KIT.md) — Launch playbook (Show HN, r/LocalLLaMA, X, V2EX, Xiaohongshu)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md)

## License

MIT — see [`LICENSE`](LICENSE).
