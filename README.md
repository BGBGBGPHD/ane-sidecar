<p align="center">
  <img src="assets/hero-banner.svg" alt="ANE-Sidecar: Apple Neural Engine sidecar with zero GPU ops" width="100%" />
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

`ane-sidecar` is a Rust daemon for Apple Silicon that runs embeddings, cross-encoder reranking, and hybrid codebase search on the Apple Neural Engine (ANE). It needs no Xcode and no Python at runtime, leaving the Metal GPU available for local LLMs, rendering, or games.

Apple's `MLComputePlan` audit reports 0 GPU ops on the shipped models, with up to 99.78% of ops placed on the ANE for 4D Conv2d builds. An optional, sudo-free `libIOReport.dylib` sampler reports 0.12 to 0.41 W of GPU power during ANE inference, compared with 2.4 to 5.2 W on Metal GPU (roughly 7x to 13x lower). The server exposes OpenAI-compatible HTTP endpoints (`/v1/embeddings` with Matryoshka `dimensions` and `base64`, `/v1/rerank`, `/v1/search`), an 11-tool MCP server over a shared local daemon for Antigravity, WorkBuddy, Codex, VS Code, Claude Code, Cursor, and Trae (stdio enabled by default; HTTP `POST /mcp` off unless started with `--enable-http-mcp --auth-token <token>`), a built-in web dashboard at `http://127.0.0.1:8765/dashboard`, and a terminal monitor (`ane-sidecar top`).

> Inference and auditing use only public CoreML APIs. The `libIOReport.dylib` GPU power sampler is optional; its fallback handles missing libraries, symbols, or channels (not undocumented future macOS ABI changes), and you can disable it at runtime with `ANE_SIDECAR_DISABLE_IOREPORT=1` or at build time with `--no-default-features`.
>
> `bge-small-en-v1.5*` supports English only. For Chinese retrieval, pass `--zh` (`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`), or use `qwen3-embedding-0.6b-int8` for the highest accuracy.

## Quickstart

Runs on Apple Silicon macOS without Rust, Python, or Xcode.

### 1. Install

```bash
# English 4D ANE starter models (~115 MB total)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh

# Or Chinese 4D retrieval stack (bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d)
curl -fsSL https://raw.githubusercontent.com/BGBGBGPHD/ane-sidecar/main/scripts/install.sh | sh -s -- --zh
```

### 2. Start the server

```bash
# Pulls starter 4D models if missing, indexes current folder, serves API & opens Dashboard
ane-sidecar up --open

# Chinese 4D retrieval stack (bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d)
ane-sidecar up --zh --open

# Compact W8A16 INT8 mode (for 8 GB Macs)
ane-sidecar up --int8 --open
```

### 3. Connect a client

| Use case | Command or snippet |
| :--- | :--- |
| Claude Code, Cursor, Codex, Trae, Antigravity, WorkBuddy, or VS Code (MCP) | `ane-sidecar install-mcp --client all --workspace .` (or pick `antigravity`, `workbuddy`, `codex`, `vscode`, `claude-code`, `cursor`, `trae`) |
| Agent skill (`SKILL.md`) for Antigravity, WorkBuddy, or Codex | `ane-sidecar install-skill --client all` |
| Antigravity native plugin (MCP + Skill + Rules + hook) | `ane-sidecar install-plugin` (source bundle in [`plugins/ane-sidecar/`](plugins/ane-sidecar/)) |
| VS Code lightweight extension (zero dependencies) | `code --extensionDevelopmentPath=editors/vscode` (see [`editors/vscode/README.md`](editors/vscode/README.md)) |
| OpenAI Python SDK | `OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local").embeddings.create(model="bge-small-en-v1.5-ane4d", input="hello")` |
| CLI search, monitor, and audit | `ane-sidecar search "MLComputePlan" --path .`, `ane-sidecar top`, `ane-sidecar audit` |

`ane-sidecar pull` and `ane-sidecar up` download pre-converted `.tar.gz` bundles and `SHA256SUMS.txt` from the `models-v1` GitHub Release. You can override the mirror with `ANE_SIDECAR_MODEL_BASE_URL`, pull from Hugging Face with `--repo <hf-org/repo>`, or pass `--url <tarball> --sha256 <hex>`.

## Apple M4 benchmarks

![ANE-Sidecar Apple M4 Real Hardware Benchmark](assets/benchmark-m4.svg)

Measured on an Apple M4 with 16 GB unified memory running macOS 27.2 (`26B123`). Raw numbers are in [`bench/results/m4_benchmark.json`](bench/results/m4_benchmark.json).

### Batched throughput and GPU power (`b=8, seq_len=64`, `IOReport`)

| Model | Kind | Disk size | Throughput | Latency / item | GPU power | ANE op coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-minilm-l6` | Reranker (FP16) | `47.47 MB` | `4,085.7 pairs/s` | `0.245 ms` | `0.242 W` | `95.60%` (`0` GPU) |
| `bge-small-en-v1.5` | Embedding (FP16) | `67.92 MB` | `2,235.9 emb/s` | `0.447 ms` | `0.360 W` | `97.70%` (`0` GPU) |
| `paraphrase-multilingual-minilm` | ZH/EN Embedding (FP16) | `228.70 MB` | `2,187.6 emb/s` | `0.457 ms` | `0.257 W` | `98.71%` (`0` GPU) |
| `bge-small-en-v1.5-int8` | Embedding (W8A16) | `34.69 MB` | `2,187.2 emb/s` | `0.457 ms` | `0.271 W` | `96.43%` (`0` GPU) |

With the 4D Conv2d layout, `paraphrase-multilingual-minilm-ane4d` reaches `3,333.3 emb/s` at `b8_s64`, `bge-small-en-v1.5-ane4d` reaches `1,281.6 ± 23.8 emb/s` at `b8_s128` at `0.12 W` of GPU power, and `bge-small-zh-v1.5-ane4d` (`46.73 MB`, `512-d`, `98.18%` ANE, `0` GPU) runs at `0.623 ms` (`b1_s64`) / `1.591 ms` (`b8_s64`, about `5,028 emb/s`).

<details>
<summary>Detailed benchmarks: GPU contention, head-to-head, Ollama, and optimization ladder</summary>

### Concurrent Metal GPU contention

A sustained PyTorch MPS FP16 `2048×2048` matmul loop runs alongside continuous background indexing (`bge-small-en-v1.5`, `seq_len=256` unless noted) to simulate a local LLM or render job:

| Scenario | Foreground GPU | Slowdown | Background embed throughput |
| :--- | :---: | :---: | :---: |
| MPS GPU solo (baseline) | `2.488 TFLOPS` | `0.0%` | - |
| + Sidecar on GPU (`CpuAndGPU`) | `2.058 TFLOPS` | `-17.3%` | `76.2 emb/s` |
| + Sidecar on ANE FP16 (`b=1`) | `2.313 TFLOPS` | `-7.0%` | `265.7 emb/s` (`3.49×` faster) |
| + Sidecar on ANE INT8 W8A16 (`b=1`) | `2.301 TFLOPS` | `-7.5%` | `261.9 emb/s` (`3.44×` faster) |
| + Sidecar on ANE Batched (`b=8, s=128`) | `2.193 TFLOPS` | `-11.9%` | `803.1 emb/s` (`10.5×` faster) |

Slowdown stops at `-7.0%` instead of `0.0%` because unified memory bandwidth and the single CPU `ios18.gather` token-embedding lookup still share the SoC power and memory budget. Moving matrix compute to the ANE still cuts GPU slowdown by 2.5x while raising background indexing throughput by 3.49x to 10.5x.

### Same-model comparison (`BAAI/bge-small-en-v1.5`, quiet M4) and Ollama concurrency

Raw JSON: [`bench/results/head_to_head_m4.json`](bench/results/head_to_head_m4.json). Same model and corpus on an Apple M4 16 GB:

| Engine | Batch | Throughput | Latency / item | GPU power (`IOReport`) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch MPS (FP16) | `1` / `8` | `41.8` / `113.2 emb/s` | `23.94` / `8.83 ms` | `1.39` / `4.43 W` |
| MLX (Metal GPU FP16) | `1` / `8` | `146.8` / `205.4 emb/s` | `6.81` / `4.87 ms` | `5.98` / `5.45 W` |
| FastEmbed (ONNX CPU) | `1` / `8` | `185.0` / `196.1 emb/s` | `5.41` / `5.10 ms` | `0.39` / `0.62 W` |
| `ane-sidecar` CoreML GPU (`s=128`) | `1` | `167.7 emb/s` | `5.96 ms` | `6.03 W` |
| `ane-sidecar` ANE FP16 (`s=128`) | `1` / `8` | `596.2` / `784.7 emb/s` | `1.68` / `1.27 ms` | `0.61` / `0.63 W` |

Preliminary Ollama concurrency run (`n=3`, solo stdev `1.34 tok/s`, range `5.429` to `7.967`) with `qwen3.5-9b-abliterated:latest (Q4_K_M)`. Runs were captured back to back while another benchmark job was active on the host (load average around 24 to 42):

- Solo baseline: `6.95 tok/s` (`±1.34 tok/s`, range `5.43-7.97`)
- + PyTorch MPS (`b=8`, GPU): `5.29 tok/s` (`-23.8%`), background `24.9 emb/s`
- + `ane-sidecar` CoreML GPU (`b=1`): `4.91 tok/s` (`-29.4%`), background `15.8 emb/s`
- + `ane-sidecar` ANE INT8 (`b=1`): `6.55 tok/s` (`-5.7%`, within solo variance), background `134.3 emb/s`
- + `ane-sidecar` ANE INT8 (`b=8`): `5.07 tok/s` (`-27.0%`), background `226.6 emb/s` (sustained batched ANE traffic still competes for unified memory bandwidth and SoC power)

### Optimization ladder (`bge-small-en-v1.5`, `seq_len=128`)

| Config | Throughput | Avg / batch | Avg / item | GPU power (`IOReport`) | ANE / GPU / CPU ops |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GPU (b=1, w=1)` | `150.7 emb/s` | `6.63 ms` | `6.63 ms` | `4.036 W` | `0.0% / 100.0% / 0.0%` |
| `CPU (b=1, w=1)` | `186.3 emb/s` | `5.37 ms` | `5.37 ms` | `0.552 W` | `0.0% / 0.0% / 100.0%` |
| `ANE FP16 (b=1, w=1)` | `572.2 emb/s` | `1.75 ms` | `1.75 ms` | `0.379 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=1)` | `672.5 emb/s` | `11.90 ms` | `1.49 ms` | `0.455 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=2)` | `715.6 emb/s` | `22.28 ms` | `2.79 ms` | `0.386 W` | `97.7% / 0.0% / 2.3%` |
| `ANE INT8 W8A16 (b=1, w=1)` | `755.9 emb/s` | `1.32 ms` | `1.32 ms` | `0.475 W` | `96.4% / 0.0% / 3.6%` |

Reranker (`ms-marco-minilm-l6`, `seq_len=128`): `GPU b=1` runs at `257.3/s` (`3.321 W`), while `ANE b=8 w=2` runs at `1,417.3/s` (`0.543 W`, `5.51×` faster).

Multilingual ZH/EN (`paraphrase-multilingual-minilm`, `seq_len=128`): `GPU b=1` runs at `171.0/s` (`5.167 W`), while `ANE b=8` runs at `772.7/s` (`0.469 W`, `4.52×` faster, `11.0×` lower GPU power).

</details>

<details>
<summary>CoreML and M4 ANE findings</summary>

Full notes live in [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md).

1. `ct.EnumeratedShapes` silently gets 0% ANE on M4 and macOS 27.2. CoreML falls back to `322/322` CPU ops (`17.4-177.9 ms`). CoreML Multi-Function (`save_multifunction`) with deduplicated weights runs 14x to 21x faster (`0.93-12.78 ms`).
2. Precomputed 4D `mask_bias` removes CPU mask fallbacks. `bge-small-en-v1.5` drops from 12 to 7 CPU ops (`97.70%` ANE, `-16.7%` latency). `paraphrase-multilingual-minilm` drops from 21 to 4 CPU ops (`98.71%` ANE, `-19.1%` latency).
3. For W8A16 quantization, `per_channel` `linear_symmetric` INT8 keeps `96.43%` ANE placement (`67.92 MB` down to `34.69 MB`, `-48.9%`, cosine `0.99925+`). `per_block` (`32`/`64`) drops to `0.0%` ANE and runs `2.8×` slower on CPU.
4. On M4 ANE, `b=8` beats `b=16`. In testing, `b=16` was 3.3% to 4.9% slower per item for both FP16 and INT8, so the default batch list is `[1, 8]`.
5. 4D `Conv2d` (`ane_4d_conv2d_bkhq`) beats 3D on 6 of 7 tested shapes (only `b1_s64` favors 3D) across `bge-small-en-v1.5`, `ms-marco-minilm-l6`, and `paraphrase-multilingual-minilm`. Raw JSON: [`bench/results/ane_4d_ab_m4.json`](bench/results/ane_4d_ab_m4.json) and [`bench/results/multilingual_4d_ab_m4.json`](bench/results/multilingual_4d_ab_m4.json). `bge-small-en-v1.5-ane4d` hits up to `1.595×` (`99.56%` ops / `63.49%` cost at `b1_s128`, `0` GPU). `ms-marco-minilm-l6-ane4d` (`45.82 MB`) hits up to `1.585×` (`99.12-99.23%` ops, `0` GPU). `paraphrase-multilingual-minilm-ane4d` (`228.75 MB`) hits up to `1.614×` at `1×256` (`99.72-99.78%` ops, `0` GPU, `b8_s64` `3,333.3 emb/s`, `min_cos` `0.999988-0.999992`). Both Chinese 4D models are now exported and audited on M4 with 0 GPU ops: `bge-small-zh-v1.5-ane4d` (`46.73 MB`, `512-d`, `432/440` = `98.18%` ANE, `cos` `0.999982-0.999983`, `b1_s64` `0.623 ms` / `b8_s64` `1.591 ms`) and `bge-reranker-base-ane4d` (`535.29 MB`, `1,801/1,805` = `99.78%` ANE, `r=1.000000`, `b1_s64` `3.002 ms` / `b8_s64` `9.435 ms`).
6. Compact attention masks (`valid_key_mask` + `intra_causal_mask`) for stateful `Qwen3-Embedding-0.6B` cut per-call mask memory from `64 MiB` to `576 KB` (`113.8×`). On M4, the 4-stage `MLState` FP16 model `qwen3-embedding-0.6b-8k-fp16` passes numerical parity (`2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU ops, `79.94%` ops / `86.91%` cost). After fixing an off-by-one-chunk `valid_key_mask` bug in `stateful_embedder.rs`, short-input parity vs `qwen3-embedding-0.6b-int8` improved from `0.035-0.281` (with CPU NaNs) to `min_cos=0.996006`, `mean_cos=0.998188`. `StatefulAneEmbedder` now auto-routes inputs `<= 1024` tokens to a compatible static bucketed model (`bench/results/stateful_router_m4.json`): `10` tok drops from `1,036.08 ms` to `12.27 ms` (`84.44×`, `cos=0.998574`), `106` tok drops from `1,065.48 ms` to `12.46 ms` (`85.51×`, `cos=0.998266`), `507` tok drops from `1,044.03 ms` to `80.39 ms` (`12.99×`, `cos=0.998387`), and `883` tok drops from `2,124.70 ms` to `231.52 ms` (`9.18×`, `cos=0.995839`). At 32K (`M/B=8` KV blocks), `stage_0` hits an Apple M4 `CPU_AND_NE` precision and attention-sink collapse in both FP16 and INT8 (`ref_max=6526.9` to `1181.0`, `all_cos=0.9405`), so we do not ship a 32K artifact.
7. Concurrent or interrupted `MLComputePlan` compilations can leave broken `H16G.bundle/` entries in macOS CoreML/E5RT caches (containing `weights/` with a missing or 0-byte `analytics.mil`). Future audits fail while inference keeps working. `crates/ane-coreml/src/audit.rs` serializes audits with `AUDIT_LOCK` and removes only broken audit bundles on retry, leaving healthy inference caches alone.

</details>

<details>
<summary>HTTP concurrency, IVF-Flat + mmap v2 scaling, and corpus benchmarks</summary>

### HTTP server concurrency (`bench/results/concurrency_m4.json`)

Release build (`target/release/ane-sidecar`, `6.9 MB` stripped fat-LTO binary), `POST /v1/embeddings` with `bge-small-en-v1.5-int8`, HTTP/1.1 keep-alive and `TCP_NODELAY` (`crates/ane-server/tests/concurrency_bench.rs`), adaptive micro-batching (`burst_active`: 0 ms wait when idle, `1.5 ms` coalescing while `in_flight > 0` or `last_batch > 1` within `50 ms`):

| Concurrency | Throughput | P50 latency | P95 latency | Batches | Avg batch size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | `1,490.9 req/s` | `0.64 ms` | `0.78 ms` | `128` | `1.00` |
| `c=8` | `1,588.9 req/s` | `4.02 ms` | `10.52 ms` | `17` | `7.53` |
| `c=16` | `2,249.7 req/s` | `6.92 ms` | `7.84 ms` | `16` | `8.00` |
| `c=32` | `2,196.2 req/s` | `13.75 ms` | `15.08 ms` | `16` | `8.00` |

Background telemetry refreshes every 1 s (stale-while-revalidate), so `/health` and `/v1/stats` never block on TTL expiry. Keep-alive P50 dropped from `47-48 ms` to `~0.16 ms`; across a 2.25 s span with fresh TCP connections, max latency was `3.37 ms` / `1.68 ms` with no `46 ms` spikes.

Rerank windowing and adaptive candidate pooling (`tailguard`, 10 queries) cut rerank time from `124.7 ms` to `19.6 ms` (`6.37×`), end-to-end search from `126.1 ms` to `21.2 ms` (`5.94×`), and input tokens from `7,307` to `1,574` (`4.64×`). Confidence-gated RRF fusion prevents noisy negative logits from hurting code search. Every search hit returns a `score` normalized to `[0, 1]` whether reranking is enabled or not, while preserving raw `rrf_score` and `rerank_score`.

`serve`, `mcp`, `index`, and `search` automatically pick `bge-small-en-v1.5-ane4d` and `ms-marco-minilm-l6-ane4d` when installed (explicit flags override; falls back to 3D models if missing). Running `serve --embed-model qwen3-embedding-0.6b-8k-fp16` exposes 8K stateful `MLState` embeddings over `POST /v1/embeddings` with a single-concurrency `Mutex`, `max_batch=8`, a `256 KB` per-input cap, a bounded queue (`MAX_STATEFUL_HTTP_QUEUED=4`, returning `HTTP 429` when full), and an `HTTP 400` response on `/v1/search`.

### Streaming workspace indexing and `IVF-Flat + mmap` v2

Raw JSON: [`bench/results/index_scale_m4.json`](bench/results/index_scale_m4.json), [`bench/results/ivf_real_m4.json`](bench/results/ivf_real_m4.json), [`bench/results/ivf_1m_m4.json`](bench/results/ivf_1m_m4.json).

`index_workspace` commits in bounded SQLite transactions (64 files or 512 chunks per batch), clears in-memory buffers between batches, logs progress, and resumes after crashes via `blake3` hashes. Up to `100,000` chunks, it keeps a contiguous row-major `f32` vector cache scored with Apple Accelerate `cblas_sgemv` (AMX/NEON), zero-`O(N)`-alloc top-K selection, and an FTS5 subquery that applies `LIMIT` before `JOIN`:

- `10,000 chunks`: `15.2 MB` DB / `14.6 MB` cache, vector-only `p50 = 0.27 ms` (`p95 = 0.45 ms`), hybrid `p50 = 0.73 ms` (`p95 = 1.71 ms`, down from `5.20 ms` / `2.71 ms`)
- `50,000 chunks`: `64.4 MB` DB / `73.2 MB` cache, vector-only `p50 = 1.70 ms` (`p95 = 3.48 ms`), hybrid `p50 = 3.28 ms` (`p95 = 5.66 ms`, down from `26.02 ms` / `13.22 ms`)
- `100,000 chunks`: `127.5 MB` DB / `146.5 MB` cache, vector-only `p50 = 2.99 ms` (`p95 = 3.38 ms`), hybrid `p50 = 6.25 ms` (`p95 = 6.67 ms`, down from `45.20 ms` / `26.73 ms`)

`IVF-Flat + mmap` v2 is pure Rust with no external dependencies (`ANEIVF01` FP16 format, `db_generation` header, atomic rename, background rebuild). Writes bump SQLite `index_generation` without deleting `.ivf` or blocking `search()`. Stale snapshots skip deleted rows (zero ghost hits) while a background thread rebuilds the index, and FTS5 BM25 queries run outside the vector and IVF locks.

- Real code manifold (`bench/results/ivf_real_m4.json`, 49,900 indexed plus 100 held-out Python chunks embedded on ANE, `K=256`, build `0.57 s`, `37.3 MB`): `nprobe=16` hits `p50=0.20 ms`, `p99=0.27 ms`, `Recall@10=0.9950`; `nprobe=24` hits `p50=0.30 ms`, `p99=0.48 ms`, `Recall@10=0.9990`. In the live delete check, `search_during_stale_ms=0.631` with zero ghost hits, and background rebuild synced `db_generation`.
- 1M synthetic-cluster scaling (`bench/results/ivf_1m_m4.json`, tight clusters `spread=0.06`, used only for throughput and memory testing, not recall): built in `4.45 s` (`741.6 MB` on disk vs `48.01 ms` exact baseline); `nprobe=24` ran at `p50=0.77 ms` / `p99=1.02 ms`.

`ane-sidecar serve --interactive` sets `QOS_CLASS_UTILITY` via an RAII `ScopedThreadQos` guard (restoring the Tokio blocking pool thread's original QoS on drop) and caps background work (`batch=1`, `pacing=5 ms`, around `166 emb/s`) when GPU utilization hits `>= 45%`, power hits `>= 3.0 W`, or `thermal >= Fair`. In a warm-chassis `n=15` rotated M4 MPS test (`15 s` pre-warm, `thermal=fair`, solo median `1.022 TFLOPS`, mean `0.991 ± 0.150`), `normal b=8` slowed foreground MPS by `-12.54%` (paired mean `-4.84%`, background `310.5 emb/s`) and `--interactive` slowed it by `-14.51%` (paired mean `-11.59%`, background `141.8 emb/s`). Under sustained `thermal=fair` load on a fanless M4, `--interactive` behaves as a throughput and heat cap (`bench/results/interactive_contention_m4.json`).

Per-slot reuse of `MLMultiArray` and `MLDictionaryFeatureProvider` brought `bge-small-en-v1.5-ane4d` `b1_s128` P50 from `1.163 ms` to `1.062 ms` (`0.0%` GPU / `0.01 W`), and `ms-marco-minilm-l6-ane4d` `b8_s128` ran at `3.180 ms` P50 (`2,464.6 pairs/s`). Both embedding and reranking batch paths use parallel `encode_batch_fast` tokenization with reusable flat scratch buffers.

### Alternating `n=15` runs, real code corpus, and ranking parity

Full tables and caveats are in [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md#12-stage-5-credibility-evidence--tokenizer-truncation-fix-verified-on-m4).

- CLI suite (`bench/results/cli_h2h_m4.json`, reproduced with `ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json`): on Apple M4 with `bge-small-en-v1.5-ane4d`, `ANE b=8 s=128` reaches `1,281.6 ± 23.8 emb/s` (`0.770 ms/item` P50, `0.12 W` GPU, `99.6%` ANE ops), compared with `GPU b=1 s=128` at `100.2 ± 11.0 emb/s` (`2.39 W` GPU) and `CPU b=1 s=128` at `261.2 ± 11.8 emb/s`.
- 512-chunk code corpus (`bench/results/stage5_h2h_m4.json`, `p50=319` tokens, `http_prompt_tokens_first_8_chunks: 2351`, `executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`):
  - Dynamic/bucketed `<=512` (`b=8`, using `b4_s512`/`b8_s512` kernels): `ane-sidecar` HTTP ANE 4D FP16 hits `91.9 ± 20.2 emb/s` (`0.27 W` GPU) vs PyTorch MPS FP16 at `33.9 ± 12.0 emb/s` (`3.45 W` GPU, `2.71×` faster at `12.8×` lower GPU power) and FastEmbed ONNX CPU at `8.3-10.4 emb/s` (`8.84×-11.07×` faster). Absolute numbers reflect concurrent host load; relative speedups held across runs.
  - Fixed `s=128` control: ANE 4D FP16 `b=8` hits `772.6 ± 308.6 emb/s` (`0.28 W` GPU) vs PyTorch MPS at `122.2 ± 26.8 emb/s` (`3.33 W` GPU) and FastEmbed ONNX CPU at `27.4-29.6 emb/s`.
- Internal CoreML-vs-FP32 ranking parity suite (`bench/results/retrieval_quality_m4.json`). This is an internal regression check rather than a public MTEB or BEIR evaluation, and no track exceeded `|ΔnDCG@10| > 0.01`:
  - Track A (curated EN, 25×150, `bge-small-en-v1.5`): FP32 `0.7329` vs 3D/4D FP16 `0.7325` (`Δ=-0.0004`) vs W8A16 INT8 `0.7291` (`Δ=-0.0038`).
  - Track B (curated ZH/EN, 20×100, live HTTP comparison in [`bench/results/zh_retrieval_m4.json`](bench/results/zh_retrieval_m4.json)): `paraphrase-multilingual-minilm-ane4d` `0.2430` (`MRR@10=0.3780`, `Recall@10=0.3000`); `bge-small-zh-v1.5-ane4d` `0.4147` (`MRR@10=0.6700`, `Recall@10=0.4125`, `75.8 ms` total); `bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d` `0.5018` (`MRR@10=0.8217`, `Recall@10=0.4625`); `qwen3-embedding-0.6b-int8` dense `0.8623` (`MRR@10=1.0000`, `Recall@10=0.8000`, `1,426.7 ms`). Purely replacing Qwen3's order with the smaller `bge-reranker-base-ane4d` drops it to `0.7624`, so Qwen3 works best standalone on this set.
  - Track C (`crates/`, 20 queries, 940 chunks / 32 files): dense FP32 `0.8843` vs dense 4D FP16 `0.8843` (`Δ=+0.0000`) vs dense INT8 `0.8796` (`Δ=-0.0047`) vs live Rust hybrid+rerank `0.8903` (`MRR@10=0.9500`; `±0.006` on 20 queries is not statistically significant).
- Tokenizer truncation fix: `ane-engine` (and `converter/ane_4d_pass.py`) now strip conversion-time `truncation` and fixed `padding` rules after auditing caught `bge-small-en-v1.5-ane4d/tokenizer.json` silently truncating inputs to 128 tokens.
- Indexing and hybrid search tuning (`bench/results/chunker_ab_m4.json`, `bench/results/index_scale_m4.json`):
  - FTS5 stopword filtering with `AND`-first and `OR`-backfill dropped 100K hybrid search P50 from `26.73 ms` to `6.25 ms` (`4.28×` faster; `7.2×` vs the original `45.20 ms`).
  - A 3-tier A/B test on `crates/` (`1400`, `820`, `460` chars) made `balanced_820` (`600 / 820` chars) the default. Full-repo indexing ran `1.67×` faster (`25.57 s` to `15.32 s`, chunks `>256` tokens down from `84.3%` to `19.2%`), `nDCG@10` rose from `0.8718` to `0.8818` (`+0.0100`), and `Recall@10` rose from `0.8750` to `0.9000` (`+0.0250`). `aggressive_460` matched wall time (`15.27 s`) while dropping `nDCG@10` to `0.8519`.
  - `vector_cache` applies writes through an in-memory tombstone and delta buffer (compacting at `>= 2,000`) instead of reloading SQLite. Three-stage timing showed `embed_ms` accounts for `99.2%` (`5,352.9 / 5,393.7 ms`) and `sqlite_commit_ms` for `0.4%` (`23.4 ms`), so an async SQLite write pipeline is not needed.

</details>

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

`ane-sidecar install-skill --client all` and `ane-sidecar install-plugin` install equivalent guidance automatically. If you are building a custom agent runtime, you can spawn `ane-sidecar mcp` over stdio to share `~/.ane-sidecar/daemon.sock` with other agents, speak newline-delimited JSON-RPC directly to `~/.ane-sidecar/daemon.sock` (sending `ane/register_workspace` on session start, as in `plugins/ane-sidecar/scripts/session_register.sh` and `editors/vscode/src/udsClient.js`), or call `POST /v1/search`, `POST /v1/rerank`, and `POST /v1/embeddings` over localhost HTTP.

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
| `ane_status` | Reports loaded models, `MLComputePlan` ANE coverage, live GPU utilization, watched workspaces, index counts, and memory counts. |
| `ane_audit` | Returns cached or fresh `MLComputePlan` JSON for loaded embedder and reranker models. |

### Cross-agent shared semantic memory

`ane_remember`, `ane_recall`, and `ane_forget` write to a single local SQLite WAL database at `~/.ane-sidecar/memories.db` (override with `ANE_SIDECAR_MEMORY_DB`) with FTS5 full-text search and `f16` embeddings. Antigravity, WorkBuddy, Codex, and VS Code can read and update the same `project` or `global` notes without uploading them. Exact duplicate writes merge tags instead of creating duplicate rows, and switching embedding models automatically re-embeds stored memories in place.

### Client setup

```bash
# Configure MCP for detected clients (supports antigravity/agy, workbuddy/wb, codex, vscode/vs-code, claude-code, cursor, trae, all)
ane-sidecar install-mcp --client all --workspace . --dry-run
ane-sidecar install-mcp --client all --workspace .

# Install the shared SKILL.md into Antigravity, WorkBuddy, and Codex
ane-sidecar install-skill --client all

# Install the Antigravity native plugin (plugin.json, mcp_config.json, hooks.json, rules/AGENTS.md, skills/ane-sidecar/SKILL.md)
ane-sidecar install-plugin --workspace .
```

`install-mcp` writes `~/.gemini/config/mcp_config.json` for Antigravity, `~/.workbuddy-ai/mcp.json` for WorkBuddy, merges `[mcp_servers.ane-sidecar]` into `~/.codex/config.toml` for Codex, and merges `"servers"` with `"type": "stdio"` into `.vscode/mcp.json` for VS Code. Reference templates are in [`examples/`](examples/).

The checked-in Antigravity plugin lives in [`plugins/ane-sidecar/`](plugins/ane-sidecar/). Its `SessionStart` hook runs `scripts/session_register.sh` to register the active workspace with the shared daemon automatically.

The zero-dependency VS Code extension lives in [`editors/vscode/`](editors/vscode/README.md). It connects directly to `~/.ane-sidecar/daemon.sock`, shows live ANE coverage, GPU watts, watched workspaces, chunk count, and memory count in the status bar, and registers commands for Semantic Search, Pack Context to Clipboard, Find Similar Code (also in the editor right-click menu when text is selected), Recall and Remember Shared Memory, Open Web Dashboard, Show MLComputePlan Audit, and Start Shared Daemon.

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

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): crate graph, Mermaid dataflow, locking invariants, handle pool
- [`docs/ANE_ENGINEERING_NOTES.md`](docs/ANE_ENGINEERING_NOTES.md): M4 ANE issues and fixes
- [`docs/MODELS.md`](docs/MODELS.md): model presets, FP16 vs W8A16 guide, custom HF conversion
- [`plugins/ane-sidecar/`](plugins/ane-sidecar/): Antigravity native plugin bundle (MCP config, `SessionStart` hook, rules, skill)
- [`editors/vscode/README.md`](editors/vscode/README.md): zero-dependency VS Code extension guide
- [`examples/`](examples/): OpenAI Python SDK, LangChain, LlamaIndex, MCP configs (`vscode_mcp.json`, `codex_mcp.toml`, `antigravity_workbuddy_mcp.json`, `cursor_mcp.json`, `claude_code_mcp.json`), `curl_demo.sh`
- [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md)

## License

MIT. See [`LICENSE`](LICENSE).
