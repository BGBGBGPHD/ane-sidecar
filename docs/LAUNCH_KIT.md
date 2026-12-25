# `ane-sidecar` Launch Kit (v0.2)

Zero-fluff, engineer-respected launch drafts populated directly from verified Apple M4 hardware benchmarks.

> **Verification & Honesty Notice**
> - All numbers below come directly from verified hardware runs in [`bench/results/m4_benchmark.json`](../bench/results/m4_benchmark.json), [`bench/results/head_to_head_m4.json`](../bench/results/head_to_head_m4.json), and [`bench/results/ane_4d_ab_m4.json`](../bench/results/ane_4d_ab_m4.json) (Apple M4, 16 GB unified memory, macOS 27.2 build `26B123`, `torch 2.7.0`, `coremltools 9.0`).
> - Inference & auditing: 100% public CoreML APIs; optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`).
> - `bge-small-en-v1.5` is **English-only**. For Chinese or multilingual queries, use `paraphrase-multilingual-minilm` or `qwen3-embedding-0.6b-int8`.

---

## Verified Source Checklist

| Metric | Source File / JSON Path | Verified Value | Status |
| :--- | :--- | :--- | :---: |
| Repo URL | `Cargo.toml` / GitHub | `https://github.com/BGBGBGPHD/ane-sidecar` | Verified |
| `bge-small-en-v1.5` ANE Audit (`s=128`) | `m4_benchmark.json` → `audits["bge-small-en-v1.5"]` | `297/304` (`97.70%` ops, `74.44%` cost, `0` GPU, `7` CPU, `409` unscheduled) | Verified |
| `bge-small-en-v1.5` ANE / GPU / CPU GPU Watts (`b=1, s=128`) | `m4_benchmark.json` → `compute_unit_comparison` | `0.38 W` / `4.04 W` / `0.55 W` | Verified |
| `bge-small-en-v1.5-int8` (`b=1, s=128`, W8A16) | `m4_benchmark.json` → `fp16_vs_int8` | `1.323 ms` (`755.9 emb/s`), `34.69 MB`, `297/308` (`96.43%` ops) | Verified |
| `ms-marco-minilm-l6` ANE Audit (`s=128`) | `m4_benchmark.json` → `audits["ms-marco-minilm-l6"]` | `152/159` (`95.60%` ops, `59.46%` cost, `0` GPU, `7` CPU, `217` unscheduled) | Verified |
| Peak Batched `b=8, s=64` | `m4_benchmark.json` → `peak_batched_s64` | `bge`: `2,235.9 emb/s` (`0.360 W`); `ms-marco`: `4,085.7 pairs/s` (`0.242 W`) | Verified |
| `paraphrase-multilingual-minilm` (ZH/EN) | `m4_benchmark.json` → `audits` & `peak_batched_s64` | `306/310` (`98.71%` ops, `0` GPU), `2,187.6 emb/s` @ `8×64` (`0.257 W`) | Verified |
| MPS Contention (`7s` window, `s=256`) | `m4_benchmark.json` → `contention.summary` | Solo `2.488 TFLOPS`; GPU `-17.28%` (`76.2 emb/s`); ANE `b=1` `-7.03%` (`265.7 emb/s`); ANE `b=8, s=128` `-11.86%` (`803.1 emb/s`) | Verified |
| 4D `Conv2d` A/B (`bge-small-en-v1.5`) | `ane_4d_ab_m4.json` | Wins `6/7` shapes (up to `1.595×`); `b1_s64` is `0.899×` (3D faster); `b1_s128`: `99.56%` ops / `63.49%` cost (`ios18.gather` `~36.5%`) | Verified |
| Ollama Concurrency (`qwen3.5-9b-abliterated:latest (Q4_K_M)`) | `head_to_head_m4.json` → `part2_llm_contention` | Preliminary observation (`n=3`, solo stdev `1.34 tok/s`): ANE `b=1` `-5.7%` (`134.3 emb/s`), ANE `b=8` `-27.0%` (`226.6 emb/s`) | Preliminary |

---

## 1. Hacker News — "Show HN"

### Title Options (all strictly <80 chars)
1. **Recommended (76 chars):** `Show HN: ANE-Sidecar – Local embeddings on Apple Neural Engine, not your GPU`
2. **Systems angle (72 chars):** `Show HN: ANE-Sidecar – Pure-Rust Apple Neural Engine sidecar (0 GPU ops)`
3. **Problem-first (72 chars):** `Show HN: Stop wasting your Mac's ANE – pure-Rust embeddings & MCP server`

**URL:** `https://github.com/BGBGBGPHD/ane-sidecar`

### First Comment (paste immediately after submitting)

> Hi HN — I built `ane-sidecar`, a pure-Rust daemon that runs local embeddings, reranking, and hybrid codebase search (OpenAI `/v1/embeddings` + `/v1/rerank` + `/v1/search` + stdio MCP) on the Apple Neural Engine (ANE), leaving the Metal GPU free for local LLMs or rendering.
>
> **API & telemetry honesty:** Inference & auditing use 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan` via `objc2-core-ml`). No Xcode required to build, no Python at runtime. Optional zero-sudo GPU Watt telemetry dynamically loads `/usr/lib/libIOReport.dylib` (a macOS system library, not a formal App Store public API; disable at build time with `--no-default-features`).
>
> Four engineering details I thought HN would appreciate:
>
> **1. The `EnumeratedShapes` 0%-ANE trap**
> If you naively export a HuggingFace transformer to CoreML using `ct.EnumeratedShapes` on Apple M4 (`macOS 27.2`, `coremltools 9.0`) and ask for `CPU_AND_NE`, CoreML silently schedules **322/322 ops on CPU (0% ANE)** — `17.4–177.9 ms` per call.
> Instead, `ane-sidecar` exports fixed-shape buckets (`64 / 128 / 256 / 512`) as multi-function entries (`ct.utils.save_multifunction`), deduplicates the weights into a single `67.92 MB` `.mlpackage`, and dispatches per bucket via `MLModelConfiguration.setFunctionName(...)`. Combined with precomputed 4D `mask_bias`, that moves **297/304 ops (97.70% ops, 74.44% estimated cost)** onto ANE with **0 GPU ops**, dropping latency to **`1.20–14.07 ms`** (**13–15× faster**). There's a built-in `ane-sidecar audit` command wrapping `MLComputePlan` so silent fallbacks can't hide.
>
> **2. Honest `-7.03%` unified memory disclosure (not "zero overhead")**
> Running a sustained PyTorch MPS FP16 `2048×2048` matmul loop (`7s` window) alongside continuous `bge-small-en-v1.5` (`seq_len=256`) indexing on an M4 (16 GB):
> - MPS solo baseline: `2.488 TFLOPS`
> - MPS + sidecar on GPU (`CpuAndGPU`): `2.058 TFLOPS` (**`-17.28%`**), `76.2 emb/s`
> - MPS + sidecar on ANE FP16 (`b=1`): `2.313 TFLOPS` (**`-7.03%`**), `265.7 emb/s` (`3.49×` higher concurrent throughput)
> - MPS + sidecar on ANE Batched (`b=8, s=128`): `2.193 TFLOPS` (**`-11.86%`**), `803.1 emb/s` (`10.5×`)
>
> And in a **preliminary observation (`n=3`, solo stdev `1.34 tok/s`, min `5.429`, max `7.967`)** alongside Ollama `qwen3.5-9b-abliterated:latest (Q4_K_M)` (while a sibling job ran on the host, load avg ~24–42): solo `6.95 tok/s`, `+ ANE INT8 b=1` = `6.55 tok/s` (`-5.7%`, within solo noise envelope, `134.3 emb/s`), while `+ ANE INT8 b=8` = `5.07 tok/s` (`-27.0%`, `226.6 emb/s`). Unified memory bandwidth, the SoC power envelope, and the single CPU `ios18.gather` lookup (25.55% estimated cost on `bge-small-en-v1.5` 3D) are still shared — claiming zero overhead would be dishonest.
>
> **3. 4D `Conv2d` A/B (`ane_4d_ab_m4.json`)**
> Rewriting `bge-small-en-v1.5` into channels-first 4D `Conv2d` (`ane_4d_conv2d_bkhq`) **wins 6/7 shapes (up to `1.595×` at `1×512`); `b1_s64` is `0.899×` (3D faster)**. At `b1_s128`, 4D hits `99.56%` op coverage (`1,800/1,808` ops) and **`63.49%` cost-weighted ANE** (`0` GPU; the single `ios18.gather` CPU lookup accounts for `~36.5%` cost).
>
> **4. Optional zero-sudo GPU Watts via `libIOReport.dylib`**
> Instead of shelling out to `sudo powermetrics`, the telemetry module optionally `dlopen`s `/usr/lib/libIOReport.dylib` and subscribes to `"Energy Model"` (disable via `--no-default-features`). During `bge-small-en-v1.5` (`b=1, seq_len=128`) inference: ANE uses **`0.38 W`** GPU vs **`4.04 W`** when placed on GPU (`CPU` = `0.55 W`).
>
> Same-model head-to-head (`BAAI/bge-small-en-v1.5`, quiet M4, `head_to_head_m4.json`):
> - PyTorch MPS FP16 (`b=1` / `b=8`): `41.8` / `113.2 emb/s` (`1.39` / `4.43 W`)
> - MLX Metal GPU FP16 (`b=1` / `b=8`): `146.8` / `205.4 emb/s` (`5.98` / `5.45 W`)
> - FastEmbed ONNX CPU (`b=1` / `b=8`): `185.0` / `196.1 emb/s` (`0.39` / `0.62 W`)
> - `ane-sidecar` CoreML ANE FP16 (`b=1` / `b=8`, `s=128`): **`596.2` / `784.7 emb/s`** (`0.61` / `0.63 W`)
>
> Standalone `m4_benchmark.json` peak batched (`b=8, s=64`): `bge-small-en-v1.5` = `2,235.9 emb/s` (`0.360 W`), `ms-marco-minilm-l6` = `4,085.7 pairs/s` (`0.242 W`), `paraphrase-multilingual-minilm` (ZH/EN) = `2,187.6 emb/s` (`0.257 W`).
>
> Security defaults: binds to `127.0.0.1` with localhost CORS/`Host` protection, `--allow-root` workspace sandboxing for `/v1/search` & MCP, HTTP `/mcp` disabled by default (opt in via `--enable-http-mcp --auth-token <token>`; stdio MCP always enabled), and SHA-256 verification for `ane-sidecar pull --url` (`--allow-unverified` opt-in).
>
> Caveats / what's rough:
> - First-time setup from source (Rust build + offline Python `uv`/`coremltools` conversion) takes **several minutes**; runtime is a single pure-Rust binary. Prebuilt GitHub Release binaries ship on release tag push; `ane-sidecar pull` requires published bundles or `--url <tarball> --sha256 <hex>`.
> - `bge-small-en-v1.5` is **English-only** — use `paraphrase-multilingual-minilm` or `qwen3-embedding-0.6b-int8` for Chinese/multilingual queries.
> - Only tested on M4 16 GB so far — would love M1/M2/M3/M4 Pro/Max benchmark JSONs via PR.
>
> Happy to answer anything about `MLComputePlan`, CoreML scheduling quirks, or the Rust `objc2-core-ml` bindings.

---

## 2. Reddit — `r/LocalLLaMA`

### Title
`[Release] ane-sidecar: Run local embeddings, reranking & MCP code search on Apple Neural Engine (0 GPU ops, -7.0% MPS slowdown vs -17.3% on GPU)`

### Body

I keep a local LLM running on my M4 MacBook's Metal GPU, and every time I wanted local RAG / codebase embeddings I hated that it either fought the GPU or crawled on CPU while the Neural Engine sat idle.

So I built **`ane-sidecar`** — an MIT-licensed, pure-Rust sidecar that offloads **embeddings, reranking, and SQLite+FTS5+vector hybrid search** onto the **Apple Neural Engine**.

**API & Telemetry Honesty:** Inference & auditing: 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`); optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`).

**Language note:** `bge-small-en-v1.5` is **English-only**. For Chinese or multilingual queries, use `paraphrase-multilingual-minilm` or `qwen3-embedding-0.6b-int8`.

Repo: `https://github.com/BGBGBGPHD/ane-sidecar`

### Test Rig
- **Hardware:** Apple M4, 16 GB unified memory
- **OS / Stack:** macOS 27.2 (`26B123`), PyTorch `2.7.0`, `coremltools 9.0`, pure-Rust runtime (`objc2-core-ml`)
- **Reproduce:** `converter/.venv/bin/python bench/run_benchmark.py` (raw JSON in `bench/results/m4_benchmark.json`)

### Benchmark Results

**1. Standalone Inference (`seq_len=128`, `b=1`, 250 iters, 15 warmup, `m4_benchmark.json`)**

| Model | Target | Avg Latency | P95 Latency | Throughput | GPU Util | GPU Power (`IOReport`) | ANE Op Coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-small-en-v1.5` (FP16) | **ANE** | **`1.747 ms`** | `1.909 ms` | **`572.2 emb/s`** | `26.0%` (idle) | **`0.38 W`** | **`97.70%` (`297/304`, `0` GPU)** |
| `bge-small-en-v1.5` (FP16) | GPU | `6.633 ms` | `9.447 ms` | `150.7 emb/s` | **`84.1%`** | `4.04 W` | `0.0%` |
| `bge-small-en-v1.5` (FP16) | CPU | `5.368 ms` | `6.064 ms` | `186.3 emb/s` | `20.2%` (idle) | `0.55 W` | `0.0%` |
| `bge-small-en-v1.5-int8` | **ANE** | **`1.323 ms`** | `1.422 ms` | **`755.9 emb/s`** | `25.0%` (idle) | `0.48 W` | **`96.43%` (`297/308`, `0` GPU)** |
| `ms-marco-minilm-l6` (FP16) | **ANE** | **`0.989 ms`** | `1.098 ms` | **`1,011.0 pairs/s`** | `34.2%` (idle) | `0.49 W` | **`95.60%` (`152/159`, `0` GPU)** |
| `ms-marco-minilm-l6` (FP16) | GPU | `3.887 ms` | `6.900 ms` | `257.3 pairs/s` | **`85.7%`** | `3.32 W` | `0.0%` |
| `ms-marco-minilm-l6` (FP16) | CPU | `2.510 ms` | `2.968 ms` | `398.4 pairs/s` | `30.1%` (idle) | `0.38 W` | `0.0%` |

**2. Peak Batched (`b=8, s=64`, `m4_benchmark.json`)**
- `ms-marco-minilm-l6` (`47.47 MB`): **`4,085.7 pairs/s`** (`0.245 ms/item`, `0.242 W`, `95.60%` ANE)
- `bge-small-en-v1.5` (`67.92 MB`): **`2,235.9 emb/s`** (`0.447 ms/item`, `0.360 W`, `97.70%` ANE)
- `paraphrase-multilingual-minilm` (`228.70 MB`): **`2,187.6 emb/s`** (`0.457 ms/item`, `0.257 W`, `98.71%` ANE)
- `bge-small-en-v1.5-int8` (`34.69 MB`): **`2,187.2 emb/s`** (`0.457 ms/item`, `0.271 W`, `96.43%` ANE)

**3. Concurrent Contention (Active Local LLM Simulation)**

Sustained PyTorch MPS FP16 `2048×2048` matmul loop (`7s` window) while continuously indexing `bge-small-en-v1.5` (`seq_len=256` unless noted):

| Scenario | Foreground GPU Throughput | Foreground Slowdown | Background Embed Throughput |
| :--- | :---: | :---: | :---: |
| MPS GPU Solo (Baseline) | `2.488 TFLOPS` | `0.0%` | — |
| MPS GPU + Sidecar on GPU | `2.058 TFLOPS` | **`-17.28%`** | `76.2 emb/s` |
| MPS GPU + Sidecar on ANE FP16 (`b=1`) | **`2.313 TFLOPS`** | **`-7.03%`** | **`265.7 emb/s` (`3.49×`)** |
| MPS GPU + Sidecar on ANE INT8 (`b=1`) | **`2.301 TFLOPS`** | **`-7.52%`** | **`261.9 emb/s` (`3.44×`)** |
| MPS GPU + Sidecar on ANE Batched (`b=8, s=128`) | **`2.193 TFLOPS`** | **`-11.86%`** | **`803.1 emb/s` (`10.5×`)** |

**Ollama LLM concurrency — preliminary observation (`n=3`, solo stdev `1.34 tok/s`, min `5.429`, max `7.967`)** with **`qwen3.5-9b-abliterated:latest (Q4_K_M)`** (`head_to_head_m4.json`, sibling benchmark active): solo `6.95 tok/s`, `+ PyTorch MPS b=8` `-23.8%` (`24.9 emb/s`), `+ CoreML GPU b=1` `-29.4%` (`15.8 emb/s`), `+ ANE INT8 b=1` **`-5.7%`** (`134.3 emb/s`), `+ ANE INT8 b=8` **`-27.0%`** (`226.6 emb/s`).

**4. Multi-Function Bucket Sweep (`b=1`, ANE, `m4_benchmark.json`) & 4D `Conv2d` A/B (`ane_4d_ab_m4.json`)**

| Bucket | `bge-small-en-v1.5` (3D) | `ms-marco-minilm-l6` |
| :---: | :---: | :---: |
| `64` | `1.199 ms` (`834.2/s`) | `0.506 ms` (`1,974.2/s`) |
| `128` | `1.747 ms` (`572.2/s`) | `0.989 ms` (`1,011.0/s`) |
| `256` | `4.214 ms` (`237.3/s`) | `2.643 ms` (`378.3/s`) |
| `512` | `14.067 ms` (`71.1/s`) | `6.830 ms` (`146.4/s`) |

4D `Conv2d` (`ane_4d_conv2d_bkhq`, `bge-small-en-v1.5`): **wins 6/7 shapes (up to `1.595×` at `1×512`); `b1_s64` is `0.899×` (3D faster)**. At `b1_s128`: `99.56%` op coverage (`1,800/1,808` ops) and **`63.49%` cost-weighted ANE** (`0` GPU; single `ios18.gather` lookup `~36.5%` cost).

### Security & Setup Notes
- First-time build + offline Python CoreML conversion takes several minutes; runtime is a single pure-Rust binary.
- Localhost CORS/`Host` protection enabled by default; `--allow-root` sandboxes `/v1/search` & MCP; HTTP `/mcp` disabled by default (`--enable-http-mcp --auth-token <token>` to opt in; stdio MCP always enabled); `--allow-unverified` opt-in for custom pull URLs without SHA-256.

```bash
claude mcp add ane-sidecar -- ane-sidecar mcp --workspace /path/to/your/repo
```

Feedback & M1/M2/M3/M4 Pro/Max benchmark PRs very welcome!

---

## 3. X / Twitter Thread (8 Tweets)

*(Attach `assets/benchmark-m4.svg` rendered to PNG on Tweet 1, a `/dashboard` or `ane-sidecar top` screenshot on Tweet 4, and a short terminal GIF of `ane-sidecar audit` + `search` on Tweet 7.)*

**Tweet 1/8 — Hook + Chart**
Your Mac's Apple Neural Engine is probably sitting at 0% while your local LLM fights for every drop of Metal GPU.

I built `ane-sidecar` — a pure-Rust daemon that moves local embeddings, reranking & code search onto ANE.

• `2,236 emb/s` batched on M4 (`b=8, s=64`)
• `0` GPU ops (verified via `MLComputePlan`)
• Inference & auditing: 100% public CoreML APIs

Thread on the traps we hit 👇
`[ATTACH: benchmark-m4.png]`

**Tweet 2/8 — The `EnumeratedShapes` Trap**
Trap #1: Export a CoreML Transformer with `ct.EnumeratedShapes` on Apple M4 (`macOS 27.2`, `coremltools 9.0`) and pick `CPU_AND_NE`…

CoreML silently puts **322/322 ops on CPU (0% ANE!)**. `17.4–177.9 ms`. No warning. No error.

**Tweet 3/8 — The Fix (Multi-Function + 4D `mask_bias`)**
The fix: fixed-shape buckets (`64/128/256/512`) via `ct.utils.save_multifunction` + precomputed 4D `mask_bias`, dispatched with `setFunctionName()`.

Result (`bge-small-en-v1.5`, `s=128`):
• **297/304 ops (97.70% ops, 74.44% cost) on ANE**
• **0 GPU ops**
• `1.20–14.07 ms` (**13–15× faster**)

**Tweet 4/8 — Optional Zero-Sudo GPU Watts**
Want live GPU power without `sudo powermetrics`?

`ane-sidecar` optionally `dlopen`s `/usr/lib/libIOReport.dylib` (disable via `--no-default-features`).

`bge-small-en-v1.5` (`b=1, s=128`):
• GPU path: `4.04 W`
• ANE path: `0.38 W`
`[ATTACH: ane-sidecar top screenshot]`

**Tweet 5/8 — Concurrent Contention (Honest Numbers)**
MPS FP16 `2048×2048` matmul loop + continuous indexing (`s=256`):
• GPU solo: `2.488 TFLOPS`
• + GPU sidecar: `2.058 TFLOPS` (**-17.28%**), `76.2 emb/s`
• + ANE FP16 `b=1`: `2.313 TFLOPS` (**-7.03%**), `265.7 emb/s`

Preliminary Ollama test (`qwen3.5-9b-abliterated:latest (Q4_K_M)`, `n=3`, solo stdev `1.34 tok/s`): ANE `b=1` `-5.7%`, ANE `b=8` `-27.0%`. Real memory bandwidth physics > marketing fluff.

**Tweet 6/8 — 4D `Conv2d` Honesty**
4D `Conv2d` (`ane_4d_conv2d_bkhq`) vs 3D `Linear` on M4:
• Wins **6/7 shapes** (up to `1.595×` at `1×512`)
• `b1_s64` is `0.899×` (3D faster!)
• `b1_s128`: **`99.56%` ops**, **`63.49%` cost** (`ios18.gather` `~36.5%` cost)

Always check both op count AND cost %.

**Tweet 7/8 — Claude Code / Cursor MCP**
Give Claude Code local semantic+BM25+ANE-reranked code search via stdio MCP:

```
claude mcp add ane-sidecar -- ane-sidecar mcp --workspace .
```

HTTP `/mcp` is disabled by default (`--enable-http-mcp --auth-token <token>` to opt in); `--allow-root` sandboxes search paths.

**Tweet 8/8 — CTA + Repo**
MIT-licensed, zero Xcode, tested on Apple M4. Note: `bge-small-en-v1.5` is English-only — use `paraphrase-multilingual-minilm` or `qwen3-embedding-0.6b-int8` for Chinese/multilingual.

Repo: `https://github.com/BGBGBGPHD/ane-sidecar`

---

## 4. V2EX（分享创造）

### 标题
`做了个纯 Rust 的 Apple Neural Engine 边车 ane-sidecar：让 NPU 跑本地 Embedding/Rerank，少抢显卡`

### 正文

买 M4 Mac 跑本地大模型（MLX / Ollama / llama.cpp）的朋友应该都有同感：**GPU 拉满了，旁边的 Neural Engine（ANE）却常年吃灰**。一旦顺手起个本地 RAG / 代码库向量化，要么跟 LLM 抢 Metal 显卡一起卡，要么退回 CPU 慢慢磨。

于是做了个 MIT 开源小工具 **`ane-sidecar`**：**纯 Rust 运行时、无需装 Xcode**，把 Embedding、Rerank 和本地混合代码搜索（OpenAI 兼容接口 + MCP）放到 Apple Neural Engine 上跑。

> **API 与功耗采样说明：** 推理与审计：100% 公开 CoreML API；`libIOReport.dylib` 为可选免 sudo 功耗采样（可通过 `--no-default-features` 禁用）。
> **语言说明：** `bge-small-en-v1.5` **仅支持英文**；中文或多语言检索请用 `paraphrase-multilingual-minilm` 或 `qwen3-embedding-0.6b-int8`。

项目地址：`https://github.com/BGBGBGPHD/ane-sidecar`

### M4 实测数据（16GB，macOS 27.2，原始 JSON 在 `bench/results/`）

**1. 抢显卡压力测试（`m4_benchmark.json`，7s 窗口）**
前台跑 PyTorch MPS FP16 `2048×2048` 矩阵乘，后台持续做 `bge-small-en-v1.5` 向量化：
- 单独跑 GPU：`2.488 TFLOPS`（基准）
- + Sidecar 跑 GPU（`CpuAndGPU`）：`2.058 TFLOPS`（掉速 **`-17.28%`**），`76.2 emb/s`
- **+ Sidecar 跑 ANE FP16（`b=1`）**：`2.313 TFLOPS`（掉速 **`-7.03%`**），**`265.7 emb/s`（`3.49×`）**
- **+ Sidecar 跑 ANE 批处理（`b=8, s=128`）**：`2.193 TFLOPS`（掉速 **`-11.86%`**），**`803.1 emb/s`（`10.5×`）**

**Ollama 并发测试（初步观察，`n=3`，solo stdev `1.34 tok/s`，`head_to_head_m4.json`）**，模型：`qwen3.5-9b-abliterated:latest (Q4_K_M)`（同机有并行基准任务）：
- 单独运行：`6.95 tok/s`（区间 `5.43–7.97`）
- `+ ANE INT8 b=1`：`6.55 tok/s`（`-5.7%`，落在基线波动内），后台 `134.3 emb/s`
- `+ ANE INT8 b=8`：`5.07 tok/s`（`-27.0%`），后台 `226.6 emb/s`

**2. 单跑与 4D `Conv2d` A/B**
- `bge-small-en-v1.5`（FP16，英文）：ANE `b=1, s=128` = **`1.747 ms` / `572.2 emb/s`**（`297/304 = 97.70%` 算子、`74.44%` 成本、`0` GPU，GPU 功耗 `0.38 W`），对比 GPU `6.633 ms`（`150.7 emb/s`，`4.04 W`）。峰值 `b=8, s=64` = **`2,235.9 emb/s`**。
- `ms-marco-minilm-l6`（FP16）：ANE `b=1, s=128` = **`0.989 ms` / `1,011.0 pairs/s`**（`152/159 = 95.60%` 算子、`0` GPU）。峰值 `b=8, s=64` = **`4,085.7 pairs/s`**。
- `paraphrase-multilingual-minilm`（中英/多语言）：`306/310 = 98.71%` 算子、`0` GPU，峰值 `b=8, s=64` = **`2,187.6 emb/s`**（`0.257 W`）。
- **4D `Conv2d`（`ane_4d_ab_m4.json`）**：7 个形状赢下 6 个（最高 `1.595×` @ `1×512`），`b1_s64` 为 `0.899×`（3D 更快）；`b1_s128` 算子覆盖率 **`99.56%`**（`1,800/1,808`），成本加权 ANE **`63.49%`**（单个 `ios18.gather` 占约 `~36.5%`）。

### 安装与默认安全策略
- 首次从源码编译 + 离线 Python 模型转换需要**数分钟**；预编译 Release 二进制随 release tag 发布。
- 默认开启 localhost CORS/`Host` 校验，支持 `--allow-root` 限制检索目录，HTTP `/mcp` 默认关闭（需 `--enable-http-mcp --auth-token <token>` 开启；stdio MCP 默认开启），自定义下载 URL 无 SHA-256 须显式加 `--allow-unverified`。

欢迎各位 M1/M2/M3/M4 Pro/Max 玩家跑 `bench/run_benchmark.py` 提 PR 补齐数据！

---

## 5. 即刻 / 小红书（大白话科普风）

### 标题（小红书封面大字）
`别让你的 M4 神经引擎吃灰了！省电少卡显卡，给 Claude Code 装本地检索外挂`

### 正文

买苹果 M 系列 Mac 的人，很多都浪费了芯片里的 **神经引擎（ANE）**。

跑本地大模型、剪视频、打游戏时显卡呼呼转，而旁边的神经引擎却常年空着。开源工具 **`ane-sidecar`** 可以把 AI 建知识库、代码语义检索、精排这些活交给神经引擎去干：

1. **省电又快**：在 M4 16GB 上跑 `bge-small-en-v1.5`（英文模型），`b=1, s=128` 只要 **`1.75 ms`**（GPU `6.63 ms`），GPU 功耗 **`0.38 W`**（GPU 模式 `4.04 W`）；峰值 `b=8, s=64` 达 **`2,236 emb/s`**。中文请用 **`paraphrase-multilingual-minilm`** 或 **`qwen3-embedding-0.6b-int8`**。
2. **诚实说并发**：边跑 GPU 矩阵乘边建索引，传统 GPU 方案掉速 `-17.3%`，切到 ANE `b=1` 掉速降到 **`-7.0%`**（后台速度 `3.49×`）；Ollama 并发初步观察（`n=3`, `qwen3.5-9b-abliterated:latest (Q4_K_M)`）下，ANE `b=1` 约 `-5.7%`，大批量 `b=8` 仍会 `-27.0%`——统一内存带宽共享，咱不吹零损耗。
3. **推理与审计**：100% 公开 CoreML API；`libIOReport.dylib` 为可选免 sudo 功耗采样（可通过 `--no-default-features` 禁用）。不需要装 Xcode，首次源码编译 + 转模型需要几分钟。
4. **默认更安全**：stdio MCP 默认可用，HTTP `/mcp` 默认关闭，支持 `--allow-root` 沙盒和 localhost 保护。

💡 避坑提醒：CoreML 用 `EnumeratedShapes` 会静默退回 `0%` ANE；我们改用定长分桶多函数 + 4D `mask_bias`，把 **`297/304`（`97.70%`）** 算子放上 ANE，快了 **13–15 倍**。4D `Conv2d` 版本在 7 个形状里赢下 6 个（最高 `1.595×`），但 `1×64` 上 3D 仍更快（`0.899×`）。

开源地址：`https://github.com/BGBGBGPHD/ane-sidecar`

---

## 6. Playbook for Skeptical Comments

1. **"Are you using private Apple APIs?"**
   > "Inference & auditing: 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`). The optional zero-sudo GPU Watt readout loads `/usr/lib/libIOReport.dylib` (a macOS system library, not a formal App Store public API), and you can compile it out entirely with `--no-default-features`."

2. **"Why not `100% ANE`? What about `ios18.gather`?"**
   > "We publish raw `MLComputePlan` JSON for that exact reason. On `bge-small-en-v1.5` (`s=128`), 3D hits `297/304` (`97.70%` ops, `74.44%` cost, `0` GPU, `1` `ios18.gather` at `25.55%` cost). 4D `Conv2d` hits `1,800/1,808` (`99.56%` ops, **`63.49%` cost**, `ios18.gather` `~36.5%` cost) and wins 6/7 shapes (up to `1.595×`), while `b1_s64` is `0.899×` (3D faster)."

3. **"Does ANE really avoid slowing down Ollama?"**
   > "Not completely! Unified memory bandwidth and SoC power are shared. Our Ollama test with `qwen3.5-9b-abliterated:latest (Q4_K_M)` is explicitly a **preliminary observation (`n=3`, solo stdev `1.34 tok/s`)**: ANE `b=1` showed `-5.7%` (within solo noise), while aggressive ANE `b=8` showed `-27.0%` (`226.6 emb/s`)."

4. **"Does `bge-small-en-v1.5` work for Chinese?"**
   > "No — `bge-small-en-v1.5` is **English-only**. Use `paraphrase-multilingual-minilm` or `qwen3-embedding-0.6b-int8` for Chinese or multilingual retrieval."

### Pre-Flight Verification
- [x] Zero template placeholders remaining
- [x] API honesty notice consistent across READMEs and docs
- [x] Current `mask_bias` (`97.70%` / `297/304`) and 4D `Conv2d` (`6/7`, `b1_s64` `0.899×`, `99.56%` ops / `63.49%` cost) numbers match raw JSON
- [x] Ollama test labeled preliminary (`n=3`, solo stdev `1.34 tok/s`) with exact model `qwen3.5-9b-abliterated:latest (Q4_K_M)` and ANE `b=8` `-27.0%` disclosed
- [x] No cross-model `ANERun` speedup multipliers
