# All Apple Silicon Support Matrix

> **One binary, zero Xcode — tuned automatically for every M-series Mac.** Inference & auditing: 100% public CoreML APIs; optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`).

This guide documents hardware coverage, `ChipProfile` auto-tuning rules, macOS compatibility modes, unified memory budgets alongside local LLMs (Ollama / MLX), verified vs. projected benchmarks, and troubleshooting for **Apple M1 through M5**.

> [!NOTE]
> **Live Hardware Verification Scope:** Numbers marked **Verified** were measured directly on **Apple M4 (16 GB, macOS 27.2 `26B123`)**. Entries for **M1, M2, M3, and M5** are currently **projected from `ChipProfile` rules and published hardware specs** and await community benchmark submissions (see [Section 4](#4-honest-benchmark-scope--community-submissions)).

---

## 1. Hardware & Auto-Tuning Matrix (`ChipProfile`)

`ane-sidecar` detects the host Apple Silicon chip at startup and applies deterministic `ChipProfile` defaults without manual configuration:

- **ANE TOPS Estimate:** `M1 = 11` (`22` Ultra) · `M2 = 15.8` (`31.6` Ultra) · `M3 = 18` (`36` Ultra) · `M4 = 38` (`76` Ultra) · `M5 = 45` (`90` Ultra)
- **`recommended_pool_size`** *(independent `MLModel` handle pool)*: `Base = 2` · `Pro = 3` · `Max / Ultra = 4` (overridable via `ANE_SIDECAR_CONCURRENCY`, clamped `1..=8`)
- **`recommended_batch_size`**: **`4`** on `8 GB M1` (tighter unified memory ceiling), **`8`** on all other Apple Silicon configurations (empirically faster per item than `b=16` on ANE)

| Chip | Gen | Tier | ANE Cores | ANE TOPS *(est.)* | Memory Bandwidth | `recommended_pool_size` | `recommended_batch_size` | Expected Runtime Mode | Verification Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Apple M1** *(8 GB)* | M1 | Base | 16 | `11` | `68.25 GB/s` | `2` | **`4`** | `CPU_AND_NE` · `0` GPU ops *(prefer INT8)* | Projected (PR welcome) |
| **Apple M1** *(16 GB)* | M1 | Base | 16 | `11` | `68.25 GB/s` | `2` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M1 Pro** | M1 | Pro | 16 | `11` | `200 GB/s` | `3` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M1 Max** | M1 | Max | 16 | `11` | `400 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M1 Ultra** | M1 | Ultra | 32 | `22` | `800 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops *(dual-die fabric)* | Projected (PR welcome) |
| **Apple M2** | M2 | Base | 16 | `15.8` | `100 GB/s` | `2` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M2 Pro** | M2 | Pro | 16 | `15.8` | `200 GB/s` | `3` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M2 Max** | M2 | Max | 16 | `15.8` | `400 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M2 Ultra** | M2 | Ultra | 32 | `31.6` | `800 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops *(dual-die fabric)* | Projected (PR welcome) |
| **Apple M3** | M3 | Base | 16 | `18` | `100 GB/s` | `2` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M3 Pro** | M3 | Pro | 16 | `18` | `150 GB/s` | `3` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M3 Max** | M3 | Max | 16 | `18` | `300–400 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |
| **Apple M4** | M4 | Base | 16 | `38` | `120 GB/s` | `2` | `8` | `CPU_AND_NE` · **`0` GPU ops (`95.6–98.7%` ANE)** | **Verified Live (16 GB)** |
| **Apple M4 Pro** | M4 | Pro | 16 | `38` | `273 GB/s` | `3` | `8` | `CPU_AND_NE` · `0` GPU ops *(higher LLM headroom)* | Projected (PR welcome) |
| **Apple M4 Max** | M4 | Max | 16 | `38` | `410–546 GB/s` | `4` | `8` | `CPU_AND_NE` · `0` GPU ops *(highest LLM headroom)* | Projected (PR welcome) |
| **Apple M5** | M5 | Base | 16 | `45` *(est.)* | `~153.6 GB/s` | `2` | `8` | `CPU_AND_NE` · `0` GPU ops | Projected (PR welcome) |

### Notes on Scaling Across Tiers
- **Base vs. Pro vs. Max:** Within the same generation (e.g., M4 vs. M4 Pro vs. M4 Max), Apple keeps the 16-core ANE block at similar peak TOPS — **Pro/Max gains come primarily from 2–4.5× higher unified memory bandwidth**, more concurrent handle headroom (`pool_size` 3–4), and dramatically lower contention when a local LLM saturates the GPU and LPDDR5X fabric at the same time.
- **Ultra (32-core ANE):** `ChipProfile` scales Ultra TOPS estimates to `2×` (`22` for M1 Ultra, `31.6` for M2 Ultra; general rule `36` / `76` / `90` for future 32-core Ultra tiers). Because CoreML schedules a single graph per dispatch, higher `pool_size` (`4`) is key to keeping throughput high across concurrent requests.
- **M5 Estimate Note:** The `45 TOPS` (`90` Ultra) figure reflects `ChipProfile`'s built-in heuristic estimate. Public hardware measurements are not yet recorded in this repository.
- **Memory Bandwidth Ranges:** M3 Max ships at `300 GB/s` (30-core GPU) or `400 GB/s` (40-core GPU); M4 Max ships at `410 GB/s` (32-core GPU) or `546 GB/s` (40-core GPU).
- **Expected Runtime Mode:** All tiers target `MLComputeUnits::CPUAndNeuralEngine` (`CPU_AND_NE`) with static shapes and `float16` 4D `mask_bias`. Typical scheduled op placement leaves only the token-embedding lookup (`ios18.gather`) and negligible-cost scalar/cast ops on CPU, with **`0` GPU ops**.

---

## 2. macOS Version Compatibility

`ane-sidecar` supports both modern multi-function CoreML packages and macOS 14 Sonoma via explicit, public-API packaging modes:

| macOS Version | Export Mode | Converter Flag | Manifest / Disk Layout | Multi-Function APIs Required? | `MLComputePlan` Audit |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **macOS 26 / 27** *(incl. verified macOS 27.2 `26B123`)* | **Multi-Function `.mlpackage`** *(default)* | *(default)* | Single deduplicated `model.mlpackage` via `ct.utils.save_multifunction` | Yes (`MLModelConfiguration.functionName`) | Yes |
| **macOS 15 Sequoia** | **Multi-Function `.mlpackage`** *(default)* | *(default)* | Single deduplicated `model.mlpackage` via `ct.utils.save_multifunction` | Yes (`MLModelConfiguration.functionName`) | Yes |
| **macOS 14 Sonoma** | **Standalone Per-Bucket `.mlpackage`** | `--compat macos14` | Separate per-bucket `.mlpackage` files referenced in manifest `bucket_files` | **No** (zero multi-function APIs) | Limited / OS-dependent *(14.4+ adds `MLComputePlan`)* |
| **macOS 13 Ventura & older** | Unsupported | — | — | — | — |

### Mode Details

#### macOS 15 Sequoia & Newer (incl. macOS 26 / 27) — Default
- Uses `ct.utils.MultiFunctionDescriptor` + `ct.utils.save_multifunction` to pack every static `(batch_size, seq_len)` bucket into a **single `.mlpackage` with deduplicated weights**.
- Verified single-package disk sizes: `34.7 MB` (`bge-small-en-v1.5-int8`), `47.5 MB` (`ms-marco-minilm-l6`), `67.9 MB` (`bge-small-en-v1.5`), `228.7 MB` (`paraphrase-multilingual-minilm`).
- At runtime, `ane-engine` picks the tightest matching bucket and selects its compiled entry point with `MLModelConfiguration::setFunctionName(...)`.

#### macOS 14 Sonoma — `--compat macos14`
- macOS 14 predates CoreML multi-function models (`save_multifunction` / `functionName`). Exporting with `--compat macos14` emits **standalone fixed-shape `.mlpackage` files per bucket** and records their mapping under `bucket_files` in `model_manifest.json`.
- Zero multi-function CoreML APIs are required at either conversion or load time.
- **Trade-off:** Because weights are not shared across `.mlpackage` bundles on macOS 14, disk footprint scales roughly linearly with the number of exported buckets (e.g., ~4× for `[64, 128, 256, 512]`). Keep only the buckets you need on disk- or memory-constrained Sonoma systems (e.g., `64, 128, 256`).

> [!WARNING]
> **Why We Never Use `ct.EnumeratedShapes` (Dynamic Shapes Trap)**
>
> Standard CoreML guides often recommend `ct.EnumeratedShapes` for variable sequence lengths. On modern macOS / Apple Silicon, `coremltools` exports it **with zero warnings** — and at runtime CoreML **silently falls back to 100% CPU execution (`0%` ANE)** even when `MLComputeUnits.CPU_AND_NE` is explicitly requested.
>
> Verified Apple M4 measurement (`bge-small-en-v1.5`, `CPU_AND_NE`, `seq_len` `64 → 512`):
>
> | Export Mode | `MLComputePlan` Placement | Latency (`64 → 512`) | Relative Speed |
> | :--- | :--- | :---: | :---: |
> | **`ct.EnumeratedShapes`** | **`322 / 322` ops on CPU (`0%` ANE)** | `17.4 – 177.9 ms` | `1.0×` |
> | **Multi-Function Fixed Shapes** *(default)* | **`297 / 304` ops on ANE (`97.70%`)**, `0` GPU | **`1.20 – 14.07 ms`** | **`13 – 15×` faster** |
>
> Dynamic-dimension metadata forces position-ID generation, masking, and attention reshapes through dynamic ops that the ANE compiler rejects, dragging every transformer block off-ANE silently. Always keep fixed-shape buckets (Multi-Function on macOS 15+, or `--compat macos14` standalone `bucket_files` on macOS 14) and verify with `ane-sidecar audit`. See [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md) for the full root-cause analysis.

---

## 3. Unified Memory Footprint Guide (Co-Running Local LLMs)

On Apple Silicon, macOS, Metal GPU (Ollama / MLX), and the ANE share the same unified memory pool. Running embeddings & reranking on ANE via `ane-sidecar` uses only a **tiny fraction of unified memory**, preserving maximum headroom for local LLMs.

### Disk Footprint per Model

| Model | Kind | Quantization | Dim | Disk Size (`.mlpackage`) | Status / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`bge-small-en-v1.5-int8`** | Embedding | W8A16 `per_channel` | `384` | **`34.7 MB`** *(34.69 MB)* | Verified M4 (`96.43%` ANE, cosine `0.99925+`) |
| **`ms-marco-minilm-l6`** | Reranker | FP16 | `1` | **`47.5 MB`** *(47.47 MB)* | Verified M4 (`95.60%` ANE, `0.242 W` GPU) |
| **`bge-small-en-v1.5`** | Embedding | FP16 | `384` | **`67.9 MB`** *(67.92 MB)* | Verified M4 (`97.70%` ANE, cosine `0.999982+`) |
| **`paraphrase-multilingual-minilm`** | Embedding (50+ langs) | FP16 | `384` | **`228.7 MB`** *(228.70 MB)* | Verified M4 (`98.71%` ANE, `0.257 W` GPU) |
| **`qwen3-embedding-0.6b-int8`** | Embedding (high-cap) | W8A16 `per_channel` | `1024` | **`~600 MB`** *(est.)* | Projected footprint; FP16 preset is `qwen3-embedding-0.6b` |

> *Runtime RAM vs. disk size:* Expect modest additional RSS above `.mlpackage` disk size for compiled `.mlmodelc` state, CoreML activation buffers, handle pool slots (`pool_size`), and SQLite `f16` vector index cache (e.g., 100k `384-d` vectors in `f16` = **~73 MB**; 100k `1024-d` vectors in `f16` = **~195 MB**).

### Recommended Combos by Unified Memory Tier

| Mac Unified Memory | Typical OS Reserve | Recommended `ane-sidecar` Combo | Model Weights Total | Est. Sidecar Peak Footprint* | Headroom Left for Local LLM (Ollama / MLX) |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **8 GB** *(e.g., M1/M2/M3 Base)* | `~2.0–2.5 GB` | **`bge-small-en-v1.5-int8`** *(solo, `--no-rerank` or minimal pool)*<br>or **`bge-small-en-v1.5-int8` + `ms-marco-minilm-l6`** | **`34.7 MB`**<br>`82.2 MB` | **`~0.15–0.30 GB`** | **`~5.2–5.8 GB`** → Fits **7B–8B Q4** (~4.5–5.0 GB) comfortably *(avoid `qwen3-embedding-0.6b-int8` with 8B LLMs on 8 GB)* |
| **16 GB** *(e.g., M4 16 GB)* | `~3.0–4.0 GB` | **`bge-small-en-v1.5` + `ms-marco-minilm-l6`** *(default)*<br>or **`paraphrase-multilingual-minilm` + `ms-marco-minilm-l6`**<br>or **`qwen3-embedding-0.6b-int8` + `ms-marco-minilm-l6`** | `115.4 MB`<br>`276.2 MB`<br>`~647.5 MB` | **`~0.35–1.1 GB`** | **`~11–12.5 GB`** → Fits **8B Q4/Q8** or **14B Q4** (~8.5–9.5 GB) concurrently |
| **24 GB** *(e.g., M4 / M4 Pro)* | `~3.5–4.5 GB` | **`bge-small-en-v1.5` + `ms-marco-minilm-l6`** *(max headroom)*<br>or **`paraphrase-multilingual-minilm` + `ms-marco-minilm-l6`**<br>or **`qwen3-embedding-0.6b-int8` + `ms-marco-minilm-l6`** | `115.4 MB`<br>`276.2 MB`<br>`~647.5 MB` | **`~0.40–1.2 GB`** | **`~18.5–20 GB`** → Fits **14B Q8** or **32B Q4** *(tight)* (~18–19 GB) |
| **32 GB+** *(Pro / Max / Ultra)* | `~4.0–6.0 GB` | **Any combo**, incl. **`qwen3-embedding-0.6b-int8` + `ms-marco-minilm-l6`** *(or multilingual `paraphrase-multilingual-minilm`)* | `115 MB – ~648 MB` | **`~0.45–1.5 GB`** | **`~25+ GB`** on 32 GB (**32B Q4** ~19 GB)<br>**`~55+ GB`** on 64 GB / **`~115+ GB`** on 128 GB (**70B Q4** ~40–43 GB with room to spare) |

\* *Estimated sidecar peak footprint includes weights, CoreML runtime buffers for default `recommended_pool_size`, and a typical local workspace index.*

> [!TIP]
> **Quick LLM-Coexistence Rule of Thumb:** Saving `~100–500 MB` with `bge-small-en-v1.5-int8` (`34.7 MB`) matters most on **8 GB Macs**; on **16 GB+** Macs, running `bge-small-en-v1.5` FP16 (`67.9 MB`) + `ms-marco-minilm-l6` (`47.5 MB`) costs only **`115.4 MB` total** while delivering `0.999982+` cosine parity against PyTorch FP32 and keeping **Metal GPU utilization near idle (`0.24–0.36 W` via `IOReport`)**.

---

## 4. Honest Benchmark Scope & Community Submissions

### What Is Verified Live Today
Only **Apple M4 (16 GB unified memory, macOS 27.2 `26B123`)** numbers are verified directly on real hardware in this repository (raw data: [`bench/results/m4_benchmark.json`](../bench/results/m4_benchmark.json)):

- **Peak batched throughput & GPU power (`b=8, seq_len=64`, zero-sudo `IOReport`):**
  - `ms-marco-minilm-l6` (`47.5 MB`): **`4,085.7 pairs/s`**, `0.245 ms/item`, **`0.242 W`**, **`95.60%` ANE (`0` GPU)**
  - `bge-small-en-v1.5` (`67.9 MB`): **`2,235.9 emb/s`**, `0.447 ms/item`, **`0.360 W`**, **`97.70%` ANE (`0` GPU)**
  - `paraphrase-multilingual-minilm` (`228.7 MB`): **`2,187.6 emb/s`**, `0.457 ms/item`, **`0.257 W`**, **`98.71%` ANE (`0` GPU)**
  - `bge-small-en-v1.5-int8` (`34.7 MB`): **`2,187.2 emb/s`**, `0.457 ms/item`, **`0.271 W`**, **`96.43%` ANE (`0` GPU)**
- **Concurrent GPU contention** (`PyTorch MPS FP16 2048×2048` + `bge-small-en-v1.5`, `s=256`):
  - Sidecar on GPU (`CpuAndGPU`): `-17.3%` foreground slowdown (`76.2 emb/s`)
  - Sidecar on ANE (`CpuAndNeuralEngine`, `b=1`): **`-7.0%`** foreground slowdown (**`265.7 emb/s`, `3.49×` faster**)
  - Sidecar on ANE Batched (`b=8, s=128`): **`-11.9%`** foreground slowdown (**`803.1 emb/s`, `10.5×` faster**)
- **`EnumeratedShapes` regression:** `322/322` CPU ops (`0%` ANE, `17.4–177.9 ms`) vs. Multi-Function (`297/304 = 97.70%` with `mask_bias`, `0` GPU, `1.20–14.07 ms`).

### What Is Projected / Community-Requested
- **M1, M1 Pro/Max/Ultra, M2, M2 Pro/Max/Ultra, M3, M3 Pro/Max, M4 Pro/Max, and M5** rows in Section 1 reflect `ChipProfile` auto-tuning rules and hardware specifications — **we have not fabricated throughput, latency, or wattage numbers for chips we haven't physically benchmarked**.
- Help turn **Projected** rows into **Verified** rows! Run the suite on your Mac and submit a PR with the JSON output:

```bash
# 1. Capture hardware, macOS version, and recommended ChipProfile defaults
ane-sidecar doctor

# 2. Confirm 0 GPU ops via MLComputePlan
ane-sidecar audit --model bge-small-en-v1.5 --compute ane --json

# 3. Export reproducible ANE vs GPU vs CPU benchmark JSON
ane-sidecar bench \
  --model bge-small-en-v1.5 \
  --seq-len 128 \
  --iters 200 \
  --compare-devices \
  --json > bench/results/$(uname -m)_m_series.json
```

Include your **chip model**, **unified memory (GB)**, **macOS version & build**, and the `audit --json` summary in your pull request (see [`CONTRIBUTING.md`](../CONTRIBUTING.md)).

---

## 5. Troubleshooting & Tuning

### Core Commands

```bash
# Inspect chip detection, macOS compatibility mode, memory headroom,
# recommended_pool_size, recommended_batch_size, and installed models
ane-sidecar doctor

# Download/pull pre-converted model bundles into ~/.ane-sidecar/models/
ane-sidecar pull bge-small-en-v1.5
ane-sidecar pull bge-small-en-v1.5-int8
ane-sidecar pull ms-marco-minilm-l6

# Verify real ANE op placement & confirm 0 GPU ops via MLComputePlan
ane-sidecar audit --model bge-small-en-v1.5 --compute ane
ane-sidecar audit --model bge-small-en-v1.5 --compute ane --json

# Override auto-tuned MLModel handle pool concurrency (clamped 1..=8)
ANE_SIDECAR_CONCURRENCY=4 ane-sidecar serve --host 127.0.0.1 --port 8765

# China / restricted network mirror for HuggingFace downloads
HF_ENDPOINT=https://hf-mirror.com ane-sidecar pull bge-small-en-v1.5
HF_ENDPOINT=https://hf-mirror.com converter/.venv/bin/python converter/convert.py --model bge-small-zh-v1.5
```

### Common Issues & Fixes

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| **`ane-sidecar audit` reports `ane=0 (0.0%)` / 100% CPU** | Model exported with `--shape-mode enumerated` or `per_block` INT8 quantization | Re-export with default fixed-shape mode (`multifunction` on macOS 15+, or `--compat macos14` on macOS 14) and `per_channel` INT8 only. |
| **Load error mentioning `functionName` / multi-function on macOS 14** | Running a macOS 15+ Multi-Function `.mlpackage` on macOS 14 Sonoma | Re-export with `--compat macos14` to generate standalone per-bucket `bucket_files` packages. |
| **High memory pressure on an 8 GB Mac running Ollama/MLX** | Heavy embedding/reranker combo or too many concurrent `MLModel` handles | Use `bge-small-en-v1.5-int8` (`34.7 MB`), set `ANE_SIDECAR_CONCURRENCY=1` or `2`, and run `--no-rerank` if memory is critically tight. |
| **Slow or stalled throughput on M1/M2/M3/M4 Pro/Max** | Default pool size overridden too low (`1`) or oversized batch (`b=16`) | Unset manual `ANE_SIDECAR_CONCURRENCY` to let `ChipProfile` pick `2/3/4`, or test `ANE_SIDECAR_CONCURRENCY=3` / `4` with `ane-sidecar bench`. |
| **Slow or timed-out HuggingFace downloads (China / firewall)** | Direct access to `huggingface.co` throttled or blocked | Export `HF_ENDPOINT=https://hf-mirror.com` before running `ane-sidecar pull` or `converter/convert.py`, or pass `--local-files-only` if weights are already cached. |
| **First startup takes a few seconds** | One-time CoreML `.mlpackage` → `.mlmodelc` compilation on your specific chip | Normal on first load; compiled artifacts are cached under `~/.ane-sidecar/cache/` for instant subsequent startups. |
| **Unexpected GPU watts missing in `ane-sidecar top`** | `libIOReport.dylib` or `"Energy Model"` channel unavailable on this macOS build | Safe to ignore — telemetry degrades gracefully without panicking. Run `ane-sidecar doctor` to verify runtime status. |

---

## Related Documentation

- [`docs/MODELS.md`](MODELS.md) — Model preset catalog, FP16 vs. W8A16 guide, and custom HuggingFace conversion
- [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md) — Deep dive into `EnumeratedShapes`, `mask_bias`, `per_channel` INT8, and `libIOReport`
- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — Crate graph, handle pool design, and locking invariants
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — How to submit benchmark PRs for M1 / M2 / M3 / M4 Pro / M4 Max / M5
