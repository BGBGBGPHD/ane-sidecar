# ANE Engineering Notes

Field notes and verified Apple M4 (`16 GB` unified memory, `macOS 27.2` build `26B123`, `coremltools 9.0`, `PyTorch 2.7.0`) measurements gathered while engineering `ane-sidecar` to achieve genuine Apple Neural Engine execution with `0` GPU ops.

Raw baseline benchmark output: [`bench/results/m4_benchmark.json`](../bench/results/m4_benchmark.json).

> **Apple APIs & Telemetry Honesty Notice:** **Inference & auditing: 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`); optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`; graceful fallback if unavailable; `libIOReport` is a macOS system library, not a formal App Store public API).**

---

## 0. Prior Art & Honest Attribution

None of the fundamental CoreML/ANE graph rules documented below are novel discoveries invented by `ane-sidecar`. We stand directly on prior work from Apple and the open-source Apple Silicon community:

- **Apple `ml-ane-transformers` (2022):** Apple ML Research's *"Deploying Transformers on the Apple Neural Engine"* established the core principles used throughout this ecosystem — static tensor shapes, 4D channels-first `(B, C, 1, S)` layouts with `1×1` `Conv2d` projections and split-head einsum attention, and accepting CPU-side token embedding lookup (`gather`) rather than fighting the ANE compiler.
- **Independent Community Projects:**
  - **`ANERun`** (`junmo-kim/ANERun`) — Swift single-binary CLI/HTTP/playground runner for ANE embedding and decision models with pinned CoreML packages and self-tests.
  - **`eeANE`** — Python package for running embedding and reranking models locally on the Apple Neural Engine.
  - **`embeddinggemma-ane`** (`Anemll/anemll-embeddings`, `anemll/anemll-embeddinggemma-2-ane`, `erjigit17/embeddinggemma-300m-ane-coreml`) — CoreML/ANE conversions of EmbeddingGemma using unfused attention and `MLComputePlan` verification.
  - **`embed-ane`** (`Maolon/embed-ane`) — macOS menu bar app and CLI daemon running multimodal embeddings on ANE behind an OpenAI-compatible `/v1/embeddings` endpoint.
  - **`ANEMLL`** (`Anemll/Anemll`, `Anemll/anemll-profile`) — open-source CoreML/ANE LLM conversion pipeline and cost-model profiler (`anemll-profile`).

**Where `ane-sidecar` differentiates:** Rather than claiming new ANE compiler theory, `ane-sidecar` integrates these known-good techniques into **one pure-Rust binary with zero Xcode and zero Python runtime**, unifying embedding + cross-encoder reranking + SQLite FTS5/RRF hybrid search + MCP (stdio & `/mcp`) + live web/TUI dashboard + `MLComputePlan` auditing + optional `libIOReport` energy telemetry, alongside v0.3/v0.4 additions for `Qwen3-Embedding-0.6B-INT8`, `MLState` chunked long-context prefill, `bisect.py` multi-stage pipelines, and TEI-style continuous micro-batching.

---

## 1. Known Trap: `ct.EnumeratedShapes` Silently Yields 0% ANE on M4

Following generic CoreML advice for variable-length transformers and exporting with `ct.EnumeratedShapes(shapes=[[1, 64], [1, 128], [1, 256], [1, 512]])` succeeds in `coremltools` with zero warnings — and at runtime on Apple M4 (`macOS 27.2`, `coremltools 9.0`) CoreML **silently falls back to 100% CPU execution** even when `compute_units=MLComputeUnits.CPU_AND_NE` is explicitly requested.

| Export Mode (`bge-small-en-v1.5`, `CPU_AND_NE`) | `MLComputePlan` Placement | Latency (`seq_len` 64 → 512) | Speedup |
| :--- | :--- | :---: | :---: |
| **`ct.EnumeratedShapes`** | **`322/322` ops on CPU (0% ANE)** | `17.4–177.9 ms` | `1.0×` |
| **Multi-Function Fixed Shapes** (our default) | **`297/304` ops on ANE (97.70%)**, `0` GPU | **`1.20–14.07 ms`** | **`13–15×` faster** |

### Why It Happens & How `ane-sidecar` Avoids It
Dynamic shape metadata in `EnumeratedShapes` forces position-ID generation, masking, and attention reshape subgraphs through dynamic-dimension ops that the M4 ANE compiler rejects, dragging the entire transformer block off-ANE without throwing an error.

`ane-sidecar` avoids `EnumeratedShapes` by default (`--shape-mode multifunction` on macOS 15+, or `--compat macos14` standalone fixed-shape per-bucket packages on macOS 14):
- Each `(batch_size, seq_len)` bucket is traced with **completely static shapes**, keeping position indices (`torch.arange`) and attention matmuls static and ANE-compilable.
- At runtime, `ane-engine` picks the tightest matching bucket and invokes `MLModelConfiguration::setFunctionName(...)` (or loads the matching `bucket_files` entry on macOS 14).
- The built-in `MLComputePlan` auditor (`ane-sidecar audit` / `ane-sidecar doctor`) verifies placement on real hardware so silent fallbacks can never go unnoticed.

*(We retain `--shape-mode enumerated` in `converter/convert.py` purely as a reproducible diagnostic toggle to demonstrate the regression.)*

---

## 2. Multi-Function Weight Deduplication & macOS 14 Compatibility

Exporting separate `.mlpackage` files per `(batch_size, seq_len)` multiplies disk footprint and RAM usage by the number of buckets. CoreML's `ct.utils.save_multifunction` (via `MultiFunctionDescriptor`) merges all fixed-shape functions into a **single `.mlpackage` with shared, deduplicated weights**:

```python
desc = ct.utils.MultiFunctionDescriptor()
for bs, seq_len in fn_specs:
    fn_name = f"b{bs}_s{seq_len}"
    # ... trace & convert static (bs, seq_len) MLProgram -> pkg_b ...
    desc.add_function(str(pkg_b), src_function_name="main", target_function_name=fn_name)

desc.default_function_name = f"b{exported_batch_sizes[0]}_s{buckets[0]}"
ct.utils.save_multifunction(desc, str(mlpackage_path))
```

### Balanced Function Matrix (`_build_function_specs`)
To balance compile time, memory, and indexing throughput, `converter/convert.py` exports:
- **`batch == 1`:** all sequence buckets (e.g., `b1_s64`, `b1_s128`, `b1_s256`, `b1_s512`).
- **`1 < batch <= 8`:** buckets `<= 256` (e.g., `b8_s64`, `b8_s128`, `b8_s256`).
- **`batch > 8`:** `seq_len == 128` (or the smallest bucket if `128` is absent), e.g., `b16_s128`.

Verified single-package sizes on disk (weights deduplicated across all buckets, current `model_manifest.json` builds):
- `bge-small-en-v1.5-int8` (W8A16 `per_channel`, `b1/b8` buckets): **`34.69 MB`**
- `ms-marco-minilm-l6` (FP16, `b1/b8` buckets): **`47.47 MB`**
- `bge-small-en-v1.5` (FP16, `b1/b8` buckets): **`67.92 MB`**
- `paraphrase-multilingual-minilm` (FP16, `b1/b8` buckets): **`228.70 MB`**
- `qwen3-embedding-0.6b-int8` (W8A16 `per_channel`, `b1` × `128/512/1024`): **`573.48 MB`**

### macOS 14 Sonoma Compatibility (`--compat macos14`)
Because macOS 14 predates CoreML multi-function models, `convert.py --compat macos14` sets `minimum_deployment_target = ct.target.macOS14` and emits standalone per-bucket `.mlpackage` files referenced via `manifest.bucket_files` (with `"compat_mode": "macos14"`). Zero multi-function APIs are required at load time; disk usage scales with the number of exported buckets.

---

## 3. Precomputed 4D `mask_bias` Optimization

Standard HuggingFace `transformers` models accept a 2D integer `attention_mask` (`[B, S]`) and construct a 4D additive mask inside `forward()` (often emitting `new_ones`, boolean comparisons, casts, and broadcasts). On CoreML/ANE, that preamble introduces unnecessary CPU-bound ops and graph breaks.

`converter/convert.py` defaults to `--mask-mode bias --mask-dtype float16`, pushing mask construction to the Rust caller (`ane_coreml::tensor::make_mask_bias_4d_array`):

- **Input shape:** `[B, 1, 1, S]` (`Float16` or `Float32`).
- **Values:** `0.0` where `attention_mask != 0` (attend), **`-1e4`** where `attention_mask == 0` (pad).
  - *Why `-1e4` instead of `finfo(float32).min`?* In FP16, values below `-65,504` overflow to `-inf` and can produce `NaN` inside softmax reductions. `-1e4` is safe in FP16 while still driving `exp(-1e4) == 0`.
- **Causal Backbones (Qwen, Llama, Mistral, Gemma, Phi):** `_apply_causal_to_bias` (and static `[1, 1, S, S]` causal buffers in `convert_qwen3.py`) adds the upper-triangular causal bias directly onto `mask_bias` using `-1e4`.
- **Batch-Axis Safety in Pooling:** For `mean` and `last` pooling, `mask_input.squeeze(1).squeeze(1)` only squeezes dims `1` and `2` — **never** dim `0` — so `B=1` and `B>1` always preserve the batch dimension.
- **Eager Attention:** Models load with `attn_implementation="eager"` so tracing emits standard `matmul + softmax` graphs rather than fused SDPA ops that CoreML converters may reject or drop to CPU.

---

## 4. Auditing with `MLComputePlan` (Don't Trust Naive Op Counts)

When inspecting an MLProgram with `MLComputePlan`, calling `computeDeviceUsageForMLProgramOperation(op)` returns **`None`** for many nodes — specifically unscheduled constants, weight declarations, and metadata ops that execute nowhere at runtime.

- Counting `None` as "CPU" or dividing `ane_ops` by raw total ops drastically understates real hardware utilization.
- In the current `bge-small-en-v1.5` audit (`m4_benchmark.json`), there are **`409` unscheduled ops** alongside `304` scheduled ops (`713` raw ops total). Dividing `297 / 713` would falsely report `41.7%` ANE instead of the true **`297 / 304 = 97.70%`**.

`crates/ane-coreml/src/audit.rs` computes true scheduled coverage:

```rust
let scheduled_ops = acc.ane_ops + acc.cpu_ops + acc.gpu_ops;
let ane_op_pct = (acc.ane_ops as f64) * 100.0 / (scheduled_ops as f64);
```

It also recursively walks nested `op.blocks()` and sums `estimatedCostOfMLProgramOperation(&op).weight()` to report both **op-count %** and **cost-weighted %**, plus the top 10 CPU fallback operators.

### Verified Apple M4 `MLComputePlan` Breakdown (`CPU_AND_NE`, `seq_len=128`)

Current installed `model_manifest.json` builds on M4 (`macOS 27.2`):

| Metric | `bge-small-en-v1.5` (FP16) | `bge-small-en-v1.5-int8` (W8A16) | `ms-marco-minilm-l6` (FP16) | `paraphrase-multilingual-minilm` (FP16) | `qwen3-embedding-0.6b-int8` (W8A16) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scheduled Ops** (`total`) | `304` | `308` | `159` | `310` | **`2,270`** |
| **ANE Ops** | **`297` (`97.70%`)** | **`297` (`96.43%`)** | **`152` (`95.60%`)** | **`306` (`98.71%`)** | **`2,262` (`99.65%`)** |
| **GPU Ops** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** | **`0` (`0.00%`)** |
| **CPU Ops** | `7` (`2.30%`) | `11` (`3.57%`) | `7` (`4.40%`) | `4` (`1.29%`) | `8` (`0.35%`) |
| **ANE Cost Share (`s=128` / max bucket)** | `74.44%` / `94.62%` (`s=512`) | `74.44%` / `94.62%` (`s=512`) | `59.46%` / `89.83%` (`s=512`) | `26.25%` / `68.25%` (`s=512`) | **`75.18%` / `95.48%` (`s=1024`)** |
| **Disk Size (`.mlpackage`)** | `67.92 MB` | `34.69 MB` | `47.47 MB` | `228.70 MB` | **`573.48 MB`** |

*(Matches `bench/results/m4_benchmark.json` directly: `409` unscheduled ops on `bge-small-en-v1.5`, `412` on `bge-small-en-v1.5-int8`, `217` on `ms-marco-minilm-l6`, and `413` on `paraphrase-multilingual-minilm`.)*

The single largest CPU cost op is the token-embedding table lookup (`ios18.gather`); the remaining CPU ops are negligible-cost casts/reshapes. That is why **ANE cost share rises monotonically with sequence length** (`75.18%` at `s=128` → `95.48%` at `s=1024` on `qwen3-embedding-0.6b-int8`): the embedding lookup scales linearly `O(S)` on CPU, while transformer attention and MLP matmuls scale `O(S)`–`O(S²)` on ANE.

---

## 5. W8A16 Weight Quantization & `Qwen3-Embedding-0.6B-INT8` (Verified)

For larger models or tight unified-memory budgets, `converter/convert.py` and `converter/convert_qwen3.py` apply W8A16 weight-only INT8 quantization via `coremltools.optimize.coreml`:

```python
qcfg = cto.OptimizationConfig(
    global_config=cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
    )
)
mlmodel = cto.linear_quantize_weights(mlmodel, config=qcfg)
```

Key empirical findings on Apple M4:
- **`per_channel` vs `per_block`:** `granularity="per_channel"` with `mode="linear_symmetric"` preserves **`96.43%`** (`bge-small-en-v1.5-int8`) and **`99.65%`** (`qwen3-embedding-0.6b-int8`) op placement on ANE, whereas `granularity="per_block"` silently falls back **`100%` of ops to CPU**. Never enable `per_block` without auditing `MLComputePlan`.
- **`Qwen3-Embedding-0.6B-INT8` (1024-tok, Verified M4):**
  - Converted with `converter/convert_qwen3.py` using static `(cos, sin)` RoPE buffers, static `[1, 1, S, S]` causal mask, pure 4D head-interleaved GQA repeat-KV (avoiding `aten::Int` and 5D expand issues in `coremltools 9.0`), and in-graph last-token pooling + L2 normalization (`manifest.pooling = "none"`, working for both right- and left-padded inputs).
  - **`MLComputePlan`:** **`2,262 / 2,270` ops on ANE (`99.65%`)**, **`0` GPU ops**, `8` CPU ops.
  - **ANE cost share:** `75.18%` (`s=128`) · `90.16%` (`s=512`) · **`95.48%` (`s=1024`)**.
  - **Size on disk:** **`573.48 MB`**.
  - **Parity vs PyTorch FP32 (`ref_check.json`):** `0.998579` (`s=128`) · `0.998945` (`s=512`) · `0.998908` (`s=1024`).
  - **Cross-lingual quality (EN↔ZH cosine):** **`0.7699`** (verified).
  - **Rust runtime latency (verified):** **`15.16 ms` @ `s=128`** · **`300.66 ms` @ `s=1024`**.
  - **Converter Python CoreML latency (`model_manifest.json`):** `11.303 ms` (`s=128`) · `77.943 ms` (`s=512`) · `224.918 ms` (`s=1024`). *(Python and Rust timings are reported separately because tokenization, buffer staging, and pool dispatch overhead differ.)*
- **Reranker Sensitivity:** For cross-encoder rerankers where raw logit margins matter, FP16 remains the default (`ms-marco-minilm-l6` achieves `max_abs_diff = 0.005–0.011`).

---

## 6. Specialized Pipelines, Multimodal & Runtime Additions

| Addition | Files | What It Does | Status / Benchmark |
| :--- | :--- | :--- | :--- |
| **4D Channels-First `Conv2d` Rewriter** | `converter/ane_4d_pass.py` | Implements Apple `ml-ane-transformers`-style `(B, C, 1, S)` rewriting for BERT/MiniLM/XLM-RoBERTa: converts `nn.Linear` → `1×1` `nn.Conv2d`, channels-first `LayerNorm4D`, split-head 4D einsum attention (`bhst` or Apple's `bkhq` layout), and configurable GELU (`none` / `tanh`). | **Verified M4 A/B (`ane_4d_ab_m4.json`, `multilingual_4d_ab_m4.json`):** wins 6/7 shapes on `bge-small-en-v1.5` (up to `1.595×`), `ms-marco-minilm-l6` (up to `1.585×`), and `paraphrase-multilingual-minilm` (up to `1.614×`, `99.72–99.78%` ops, `0` GPU) |
| **Multi-Stage Pipeline Execution & Bisect Tool** | `converter/bisect.py`, `crates/ane-coreml/src/pipeline.rs` | `CoreMLPipeline` runs sequential `.mlpackage` stages handing each stage's output `MLMultiArray` directly to the next without host `Vec<f32>` round-trips; `bisect.py` splits BERT/MiniLM encoders at layer boundaries. | **4-stage verified** in `qwen3-embedding-0.6b-8k-fp16` (see Section 8); standalone 2-stage BERT/MiniLM bisection remains optional/experimental |
| **Stateful `MLState` Chunked Causal Prefill** | `crates/ane-coreml/src/stateful.rs`, `crates/ane-engine/src/stateful_embedder.rs`, `converter/convert_qwen3_stateful.py` | Uses public macOS 15+ `MLState` KV-cache buffers via `&mut CoreMLState` with compact masks (`64 MiB → 576 KB`, `113.8×`) to stream causal documents in fixed chunks (`DEFAULT_STATEFUL_CHUNK_SIZE = 512`). | **8K FP16 verified on M4** (`qwen3-embedding-0.6b-8k-fp16`: `2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU, `79.94%` ops / `86.91%` cost; served on HTTP `/v1/embeddings`). 32K unshipped due to M4 attention-sink collapse. |
| **Adaptive TEI-Style Continuous Micro-Batcher** | `crates/ane-server/src/batcher.rs`, `crates/ane-coreml/src/qos.rs` | Coalesces concurrent `POST /v1/embeddings` requests into static ANE batches (`DEFAULT_MAX_BATCH_SIZE = 8`, `burst_active`: `0 ms` idle / `1.5 ms` busy, queue cap `1024`), plus `--interactive` rate-limiter with RAII `ScopedThreadQos`. | **Verified M4 (`concurrency_m4.json`):** `c=1` `839.5 req/s` (`0.65 ms` P50), `c=16` `2,237.7 req/s` (`6.96 ms` P50, avg batch `8.00`) |
| **`CLIP-ViT-B/32` Multimodal Vision + Text** | `converter/convert_clip.py`, `crates/ane-engine/src/vision.rs` | Dual-encoder CLIP vision + text inference on ANE using public CoreML APIs, pure-Rust BMP decoding, and macOS `/usr/bin/sips` image preprocessing (`embed-image` / `search-images`). | **Verified M4 (`clip-vit-base-patch32`, `288.85 MB`):** vision `315/315` (`100.0%` ANE, `0` GPU, `11.75 ms`), text `314/330` (`95.15%` ANE, `0` GPU, `2.96 ms`) |
| **Zero-Python Distribution & Diagnostics** | `crates/ane-engine/src/hub.rs`, `converter/publish_hf.py`, `crates/ane-coreml/src/chip.rs`, `crates/ane-cli/src/main.rs`, `scripts/install.sh` | Standalone `curl \| sh` installer, `ane-sidecar up` one-command quickstart, `ane-sidecar pull` defaulting to GitHub Releases `models-v1` (with `SHA256SUMS.txt` verification and `ANE_SIDECAR_MODEL_BASE_URL` / `--repo` / `--url`), `ChipProfile` (`M1–M5`), `doctor`, `top`, and `install-mcp`. | Implemented & verified in-tree |

### Verified 4D `Conv2d` vs 3D `Linear` A/B (`bge-small-en-v1.5`, `ane_4d_ab_m4.json`)

Measured on Apple M4 (`CPU_AND_NE`, `FLOAT16`, `ane_4d_conv2d_bkhq`, `gelu_mode_4d=exact`). **4D wins 6/7 shapes (up to `1.595×`); `b1_s64` is `0.899×` (3D faster).** Disk size is virtually identical (`67.97 MB` 4D vs `67.92 MB` 3D; min cosine `0.999983` vs `0.999982`).

| Shape | 3D Median | 4D Median | Speedup (4D/3D) | Winner | 4D ANE Ops | 4D ANE Cost % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_s64` | **`0.863 ms`** | `0.960 ms` | **`0.899×`** | **3D** | `1,800/1,808` (`99.56%`) | `76.91%` |
| `b1_s128` | `1.470 ms` | **`1.163 ms`** | `1.264×` | 4D | `1,800/1,808` (`99.56%`) | **`63.49%`** (`ios18.gather` `~36.5%`) |
| `b1_s256` | `4.012 ms` | **`2.634 ms`** | `1.523×` | 4D | `1,801/1,808` (`99.61%`) | `83.32%` |
| `b1_s512` | `12.559 ms` | **`7.875 ms`** | **`1.595×`** | 4D | `1,801/1,808` (`99.61%`) | `94.47%` |
| `b8_s64` | `4.008 ms` | **`2.873 ms`** | `1.395×` | 4D | `1,801/1,808` (`99.61%`) | `84.55%` |
| `b8_s128` | `9.365 ms` | **`6.452 ms`** | `1.452×` | 4D | `1,801/1,808` (`99.61%`) | `93.54%` |
| `b8_s256` | `27.804 ms` | **`17.805 ms`** | `1.562×` | 4D | `1,801/1,808` (`99.61%`) | `97.68%` |

*(Always report both op coverage and cost-weighted ANE: at `b1_s128`, `99.56%` op coverage maps to `63.49%` estimated ANE cost because the single CPU `ios18.gather` embedding lookup accounts for `~36.5%` of estimated cost.)*

### Verified 4D `Conv2d` Reranker (`ms-marco-minilm-l6-ane4d` vs 3D)

Same `ane_4d_conv2d_bkhq` pass extended to `AutoModelForSequenceClassification` (`45.82 MB` 4D vs `47.47 MB` 3D, `0` GPU ops on all 7 shapes, `rank_agree = True` on all shapes). **4D wins 6/7 shapes (up to `1.585×`); only `b1_s64` favors 3D (`0.926×`).**

| Shape | 3D Median | 4D Median | Speedup (4D/3D) | Winner | 4D ANE Ops | 4D ANE Cost % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_s64` | **`0.514 ms`** | `0.555 ms` | **`0.926×`** | **3D** | `906/914` (`99.12%`) | `62.54%` |
| `b1_s128` | `0.672 ms` | **`0.620 ms`** | `1.084×` | 4D | `906/914` (`99.12%`) | `46.73%` |
| `b1_s256` | `1.851 ms` | **`1.168 ms`** | **`1.585×`** | 4D | `907/914` (`99.23%`) | `71.57%` |
| `b1_s512` | `6.458 ms` | **`4.078 ms`** | `1.584×` | 4D | `907/914` (`99.23%`) | `89.56%` |
| `b8_s64` | `1.867 ms` | **`1.292 ms`** | `1.445×` | 4D | `907/914` (`99.23%`) | `73.51%` |
| `b8_s128` | `4.666 ms` | **`3.198 ms`** | `1.459×` | 4D | `907/914` (`99.23%`) | `87.97%` |
| `b8_s256` | `13.795 ms` | **`9.016 ms`** | `1.530×` | 4D | `907/914` (`99.23%`) | `95.49%` |

### Verified 4D `Conv2d` Multilingual Embedding (`paraphrase-multilingual-minilm-ane4d` vs 3D, `multilingual_4d_ab_m4.json`)

Same `ane_4d_conv2d_bkhq` pass applied to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (mean pooling, `228.75 MB` 4D vs `228.70 MB` 3D, `0` GPU ops on all 7 shapes, PyTorch 4D parity `max_emb_diff=7.637e-08` / `min_cos=1.000000000`, CoreML FP16 `min_cos=0.999988–0.999992`, `max_abs_diff=0.000616–0.000849`). **4D wins 6/7 shapes (up to `1.614×` at `1×256` and `1.596×` at `1×512`); only `b1_s64` favors 3D (`0.920×`).**

| Shape | 3D Median | 4D Median | Speedup (4D/3D) | Winner | 4D ANE Ops | 4D ANE Cost % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_s64` | **`0.859 ms`** | `0.934 ms` | **`0.920×`** | **3D** | `1,807/1,812` (`99.72%`) | `28.92%` |
| `b1_s128` | `1.158 ms` | **`1.059 ms`** | `1.093×` | 4D | `1,807/1,812` (`99.72%`) | `17.54%` |
| `b1_s256` | `3.504 ms` | **`2.171 ms`** | **`1.614×`** | 4D | `1,808/1,812` (`99.78%`) | `37.88%` |
| `b1_s512` | `12.571 ms` | **`7.876 ms`** | `1.596×` | 4D | `1,808/1,812` (`99.78%`) | `67.60%` |
| `b8_s64` | `3.520 ms` | **`2.400 ms`** | `1.467×` | 4D | `1,808/1,812` (`99.78%`) | `40.06%` |
| `b8_s128` | `9.034 ms` | **`5.967 ms`** | `1.514×` | 4D | `1,808/1,812` (`99.78%`) | `63.90%` |
| `b8_s256` | `27.390 ms` | **`17.615 ms`** | `1.555×` | 4D | `1,808/1,812` (`99.78%`) | `83.71%` |

*(Lower cost-weighted ANE % at `b1_s128` reflects the large `250,037`-token multilingual vocabulary CPU `ios18.gather` lookup dominating estimated cost at small sequence lengths; peak `b8_s64` reaches `3,333.3 emb/s`.)*

### Stateful `Qwen3-Embedding-0.6B` Compact Mask & M4 ANE 32K Sink-Collapse Finding

- **Compact mask (`113.8×` memory reduction):** Replacing `[1, 1, 512, 32768]` (`64 MiB` FP16) with `valid_key_mask [1, 1, 1, max_seq_len]` (`64 KB` @ 32K) + `intra_causal_mask [1, 1, chunk, chunk]` (`512 KB` @ `C=512`) cuts mask memory to **`576 KB`**.
- **Verified 8K FP16 (`qwen3-embedding-0.6b-8k-fp16`, 4 stages, `1,153.39 MB`):** `2,407/3,011` (`79.94%` ops, `86.91%` cost, `0` GPU ops). Multi-chunk parity vs PyTorch FP32:
  - `2048 tok` (4 chunks): `emb_cos = 0.999723`, `last_chunk_hs_cos = 0.999451`, `max_diff = 0.002635`, `935.04 ms/chunk` (**PASS**)
  - `4096 tok` (8 chunks): `emb_cos = 0.999402`, `last_chunk_hs_cos = 0.999266`, `max_diff = 0.003320`, `857.68 ms/chunk` (**PASS**)
- **Isolated Apple M4 `CPU_AND_NE` 32K bug (`M/B = 8` KV blocks):** At 32K, *both* FP16 and INT8 fail parity identically (`2048 tok emb_cos = 0.9838`, `4096 tok = 0.9745`), even though PyTorch FP32 LSE-merge matches exactly (`1.000000`), simulated FP16 matches (`0.999997`), and CoreML `CPU_ONLY` INT8 matches (`0.999978`, `cm_max = 6520.0`). On `CPU_AND_NE`, `stage_0` Layer-2 MLP `down_proj` token-0 attention sink collapses from `ref_max = 6526.9 → 1181.0` (`all_cos = 0.9405` FP16 / `0.9404` INT8). Additionally, `reduce_log_sum_exp` on an all-`-10000` block returns `-45440.0` on `CPU_AND_NE` vs `-9992.0` on `CPU_ONLY`. We do not ship a failing 32K model artifact.

---

## 7. Optional Zero-Sudo GPU Energy Telemetry via `libIOReport.dylib`

Measuring Apple Silicon GPU wattage normally requires `sudo powermetrics`, which is unsuitable for a background developer sidecar. `crates/ane-coreml/src/power.rs` reads live, rootless GPU power by dynamically loading `/usr/lib/libIOReport.dylib` at runtime:

1. `dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY)` and resolve `IOReportCopyChannelsInGroup`, `IOReportCreateSubscription`, `IOReportCreateSamples`, `IOReportCreateSamplesDelta`, `IOReportChannelGetChannelName`, `IOReportChannelGetUnitLabel`, and `IOReportSimpleGetIntegerValue` via `dlsym`.
2. Subscribe to the `"Energy Model"` channel group and capture an initial baseline sample `s1` with `Instant::now()`.
3. On `sample_delta()`, capture `s2`, call `IOReportCreateSamplesDelta(s1, s2, NULL)`, release `s1`, and promote `s2` as the next baseline.
4. Walk the `"IOReportChannels"` `CFArray` to find the channel named **`"GPU Energy"`**, read its integer delta and unit label (`"nJ"`, `"uJ"`/`"µJ"`/`"μJ"`, `"mJ"`, or `"J"`), convert to joules, and compute `watts = joules / elapsed_secs`.
5. **Honesty & Fallback:** `libIOReport.dylib` is a macOS system library, **not** a formal App Store public API. If `libIOReport.dylib` or the `"Energy Model"` group is unavailable or restricted, `PowerSampler::new()` returns `None` cleanly and never panics.

For utilization % and memory counters (`Device Utilization %`, `Renderer Utilization %`, `Tiler Utilization %`, `In use system memory`, `Alloc system memory`), `crates/ane-coreml/src/telemetry.rs` parses `ioreg -r -c IOAccelerator -d 1` (`PerformanceStatistics`).

---

## 8. Why Concurrent GPU Slowdown Isn't Literally `0.0%`

In our real Apple M4 contention benchmark (`PyTorch MPS FP16 2048×2048 matmul` for a 7 s window alongside continuous `bge-small-en-v1.5` at `seq_len=256` unless noted, `m4_benchmark.json`):

| Scenario | MPS Throughput | Foreground GPU Slowdown | Sidecar Throughput | Sidecar Latency (Avg / P95) |
| :--- | :---: | :---: | :---: | :---: |
| **MPS GPU Solo (Baseline)** | `2.488 TFLOPS` | `0.00%` | — | — |
| **MPS GPU + Sidecar on GPU (`CpuAndGPU`)** | `2.058 TFLOPS` | **`-17.28%`** | `76.2 emb/s` | `13.13 ms` / `39.35 ms` |
| **MPS GPU + Sidecar on ANE FP16 (`b=1`)** | **`2.313 TFLOPS`** | **`-7.03%`** | **`265.7 emb/s` (`3.49×`)** | **`3.76 ms` / `4.33 ms`** |
| **MPS GPU + Sidecar on ANE INT8 (`b=1`)** | **`2.301 TFLOPS`** | **`-7.52%`** | **`261.9 emb/s` (`3.44×`)** | **`3.82 ms` / `4.43 ms`** |
| **MPS GPU + Sidecar on ANE Batched (`b=8, s=128`)** | **`2.193 TFLOPS`** | **`-11.86%`** | **`803.1 emb/s` (`10.5×`)** | `9.96 ms` / `11.72 ms` *(batch)* |

Why `-7.03%` instead of `0.00%`? Four real Apple Silicon hardware effects:
1. **Shared Unified Memory Bandwidth:** Both the Metal GPU and the ANE stream weights and activations through the same LPDDR5X memory fabric.
2. **SoC Power & Thermal Envelope:** Running GPU matmuls alongside a saturated ANE shares package power delivery and thermal headroom.
3. **CPU `ios18.gather` Lookup:** As `MLComputePlan` honestly reports, token-embedding lookup (`ios18.gather`, `1` op) still runs on the CPU, competing slightly for memory bandwidth and kernel scheduling while driving the CoreML dispatch loop.
4. **Desktop Baseline:** On this M4 during measurement, macOS WindowServer compositor idle GPU utilization was `~20–34%`.

Even with shared silicon physics, pinning `b=1` embeddings to ANE cuts foreground GPU slowdown by **`2.5×`** (`-17.28%` → `-7.03%`), slashes tail latency by **`9.1×`** (`39.35 ms` → `4.33 ms` P95), and sustains **`3.49×`** higher concurrent indexing throughput.

### Preliminary Ollama Concurrency Observation (`head_to_head_m4.json`)

**Preliminary observation (`n=3`, solo stdev `1.34 tok/s`, min `5.429`, max `7.967`)** with **`qwen3.5-9b-abliterated:latest (Q4_K_M)`** (back-to-back window while sibling `bench_4d_vs_3d.py` was active, load avg ~24–42):
- Solo baseline: `6.947 tok/s` (`±1.34`, range `5.429–7.967`)
- + PyTorch MPS (`b=8`, GPU): `5.293 tok/s` (`-23.81%`), bg `24.94 emb/s`
- + `ane-sidecar` CoreML GPU (`b=1`): `4.905 tok/s` (`-29.40%`), bg `15.84 emb/s`
- + `ane-sidecar` ANE INT8 (`b=1`): `6.554 tok/s` (`-5.66%`, within solo noise envelope), bg `134.32 emb/s`
- + `ane-sidecar` ANE INT8 (`b=8`): `5.070 tok/s` (`-27.02%`), bg `226.60 emb/s`

### Standalone Inference Reference (`seq_len=128`, `m4_benchmark.json`)

| Model | Target | Avg | P50 | P95 | Throughput | GPU Util Avg | ANE Ops |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bge-small-en-v1.5` | **ANE** | **`1.747 ms`** | `1.718 ms` | `1.909 ms` | **`572.2 /s`** | `26.0%` (idle) | **`97.70%`** |
| `bge-small-en-v1.5` | GPU | `6.633 ms` | `5.985 ms` | `9.447 ms` | `150.7 /s` | `84.1%` | `0.0%` |
| `bge-small-en-v1.5` | CPU | `5.368 ms` | `5.314 ms` | `6.064 ms` | `186.3 /s` | `20.2%` (idle) | `0.0%` |
| `ms-marco-minilm-l6` | **ANE** | **`0.989 ms`** | `0.972 ms` | `1.098 ms` | **`1,011.0 /s`** | `34.2%` (idle) | **`95.60%`** |
| `ms-marco-minilm-l6` | GPU | `3.887 ms` | `3.426 ms` | `6.900 ms` | `257.3 /s` | `85.7%` | `0.0%` |
| `ms-marco-minilm-l6` | CPU | `2.510 ms` | `2.422 ms` | `2.968 ms` | `398.4 /s` | `30.1%` (idle) | `0.0%` |

### Multi-Function Bucket Sweep (ANE, `CPU_AND_NE`, `m4_benchmark.json`)

| Bucket (`seq_len`) | `bge-small-en-v1.5` Avg | `bge-small-en-v1.5` Tput | `ms-marco-minilm-l6` Avg | `ms-marco-minilm-l6` Tput |
| :---: | :---: | :---: | :---: | :---: |
| `64` | `1.199 ms` | `834.2 /s` | `0.506 ms` | `1,974.2 /s` |
| `128` | `1.747 ms` | `572.2 /s` | `0.989 ms` | `1,011.0 /s` |
| `256` | `4.214 ms` | `237.3 /s` | `2.643 ms` | `378.3 /s` |
| `512` | `14.067 ms` | `71.1 /s` | `6.830 ms` | `146.4 /s` |

---

## 9. macOS CoreML / E5RT `analytics.mil` Cache Poisoning & Surgical Self-Healing

On Apple M4 / macOS 27.2, running concurrent or interrupted `MLComputePlan` audits can permanently poison the per-process E5RT bundle cache (`~/Library/Caches/<exe>/com.apple.e5rt.e5bundlecache/<os_build>/<model_hash>/<bundle>.bundle/H16G.bundle/`):

- **Root Cause:** `MLComputePlan` creates E5RT audit bundles containing a `weights/` directory alongside `analytics.mil`. When two `MLComputePlan` compilations race or a process is interrupted mid-compile, E5RT can leave behind a bundle directory that has `weights/` but a **missing or 0-byte `analytics.mil`** (or empty `weights/`). Every subsequent `MLComputePlan` call against that model then fails permanently with `Failed to construct compute plan, internal failure` (or returns a degenerate `0/0` unscheduled plan), even though normal `MLModel` inference continues to succeed (inference bundles do not contain a `weights/` directory).
- **Fix (`crates/ane-coreml/src/audit.rs`):**
  1. Serialize all in-process `MLComputePlan` invocations behind a global `AUDIT_LOCK: Mutex<()>` to prevent concurrent compilation races.
  2. When an audit returns a degenerate all-unscheduled plan (`total_ops == 0 && unknown_ops > 0`) or an `"internal failure"` error, retry once after calling `prune_poisoned_e5rt_audit_bundles(...)`.
  3. **Strict safety invariant:** `prune_poisoned_e5rt_audit_bundles_in_dir` only inspects `<chip>.bundle/` directories that contain a `weights/` subdirectory (audit bundles), and only deletes bundles where `analytics.mil` is missing/0-byte (or `weights/` is empty when `include_empty_weights = true`). Healthy audit bundles and normal `MLModel` inference bundles are never touched.
  4. Verified by unit test `prunes_only_poisoned_e5rt_audit_bundles` in `crates/ane-coreml/src/audit.rs`.

---

## 10. Pure-Rust Hot-Path Optimizations (Stage 1, Verified on M4)

Zero new Cargo dependencies:

1. **Per-slot `MLMultiArray` + `MLDictionaryFeatureProvider` reuse (`crates/ane-coreml/src/tensor.rs`, `lib.rs`):** Each `Mutex`-guarded `ModelHandle` caches its input `ids_arr`, `mask_arr`, and `MLDictionaryFeatureProvider` keyed on `(input_ids_name, mask_name, mask_kind, batch_size, seq_len)` and overwrites bytes in place via `getMutableBytesWithHandler` (`write_i32_2d_array` / `write_mask_bias_4d_array`). On M4: `bge-small-en-v1.5-ane4d` `b1_s128` P50 dropped **`1.163 → 1.062 ms`** (`929.6 emb/s`, `0.0%` GPU / `0.01 W`), `b8_s128` avg **`6.338 ms`** (`1,262.2 emb/s`, `0.00 W`), and `ms-marco-minilm-l6-ane4d` `b8_s128` P50 **`3.180 ms`** (`2,464.6 pairs/s`, `0.00 W`).
2. **Parallel batch tokenization + flat scratch buffers (`crates/ane-engine/src/embedding.rs`, `reranker.rs`):** When batch size `>= 4`, calls `tokenizer.encode_batch_fast(..., true)` (trimming trailing pad masks via `rposition` so bucket selection stays invariant even if `tokenizer.json` enables padding), groups lightweight `(orig_idx, enc_idx, token_count)` refs, and packs directly into one reusable `(batch_ids, batch_mask)` scratch pair per worker thread.
3. **Contiguous flat `f32` matrix + Apple Accelerate `cblas_sgemv` + FTS5 `LIMIT`-before-`JOIN` (`crates/ane-index/src/store.rs`, `bench/results/index_scale_m4.json`):** Replacing `Vec<(i64, Vec<f32>)>` with contiguous row-major `vectors: Vec<f32>` + `ids: Vec<i64>` + reusable `scores_scratch` fed to `cblas_sgemv` (AMX/NEON) and a fixed-capacity top-K collector, plus moving `ORDER BY rank ASC LIMIT ?2` inside an FTS5 subquery before joining `chunks`:

| Scale (384-d) | Vector-Only P50 / P95 (`cblas_sgemv`) | Hybrid P50 / P95 (Before → After) | Hybrid Speedup |
| :--- | :---: | :---: | :---: |
| `10,000 chunks` | **`0.20 ms`** / `0.28 ms` | `5.20 ms` → **`2.71 ms`** / `2.82 ms` | **`1.92×`** |
| `50,000 chunks` | **`1.17 ms`** / `1.31 ms` | `26.02 ms` → **`13.22 ms`** / `13.86 ms` | **`1.97×`** |
| `100,000 chunks` | **`2.29 ms`** / `2.65 ms` | `45.20 ms` → **`26.73 ms`** / `28.59 ms` | **`1.69×`** |

*(In the synthetic benchmark where `"handler"` matches all 100K rows, FTS5 `bm25()` scoring accounts for ~24 ms while the 100K exact vector scan takes only **2.29 ms**.)*

---

## 11. Stages 2–4: Short Bucket `s=32`, `--interactive` Foreground Protection & 1M `IVF-Flat + mmap`

Zero new Cargo dependencies:

1. **Stage 2 — Short-sequence `s=32` & Catalog Positioning:** Added `bge-small-en-v1.5-ane4d` and `ms-marco-minilm-l6-ane4d` to `MODEL_CATALOG` (`crates/ane-engine/src/hub.rs`) as the primary 16 GB+ FP16 defaults while scoping `bge-small-en-v1.5-int8` to 8 GB / memory-constrained Macs; added `s=32` routing test in `embedding.rs` and `sample_bucket >= 64` safeguard in `converter/ane_4d_pass.py`.
2. **Stage 3 — Thread QoS (`ScopedThreadQos`) & `--interactive` Rate-Limiter (`crates/ane-coreml/src/qos.rs`, `crates/ane-server/src/batcher.rs`, `bench/results/interactive_contention_m4.json`):** `ane-sidecar serve --interactive` applies `QOS_CLASS_UTILITY` via an RAII `ScopedThreadQos` guard (saving & restoring the exact original `(qos_class, relative_priority)` on drop so Tokio's blocking pool is never permanently downgraded), reads `throttle.qos_class` dynamically on each batch, and acts as a **GPU-load / thermal-triggered rate-limiter**:
   - `thermal >= Serious`: `batch=1`, `6.0 ms` pacing
   - Busy GPU (`util >= 45%` or `power >= 3.0 W` or `thermal == Fair`): `batch=1`, `5.0 ms` pacing (caps background throughput at ~`166 emb/s`)
   - Moderate GPU (`util >= 30%` or `power >= 1.8 W`): `batch=2`, `1.5 ms` pacing
   - Idle GPU: full `batch=8`, `0.0 ms` pacing
   - **Honest warm-chassis M4 MPS `FP16 2048×2048` contention (`n=15` rotated rounds × 4.0 s after 15 s pre-warm, `thermal=fair`):**
     - `solo`: median **`1.0225 TFLOPS`** (mean `0.9912 ± 0.1503`, range `0.648–1.202` — `±15%` host/thermal variance)
     - `normal` (`b=8`): median `0.894 TFLOPS` (`-12.54%` vs solo median; paired median `-12.00%` / mean `-4.84% ± 25.45%`), bg median **`310.5 emb/s`** (`mean 326.8 ± 43.1`)
     - `interactive` (`--qos utility`, `batch=1, 5ms`): median `0.874 TFLOPS` (**`-14.51%`** vs solo median; paired median `-11.55%` / mean `-11.59% ± 12.64%`), bg median **`141.8 emb/s`** (`mean 143.2 ± 16.5`, `-54%` bg throughput)
     - *Takeaway: An earlier `n=3` cold-chassis run showed `-2.58%` median slowdown due to thermal drift across 3 rounds. Under warm-chassis `thermal=fair` (`n=15`), `--interactive` does **not** measurably beat `normal` on raw MPS matmul throughput; it is best understood as a predictable **rate-limiter / heat-cap** when you want to bound sustained background work.*
3. **Stage 4 — Pure-Rust `IVF-Flat + mmap` v2 (`crates/ane-index/src/ivf.rs`, `crates/ane-index/src/store.rs`):** 64-byte-aligned `ANEIVF01` v2 binary format (128-byte header with **`db_generation: u64`**, FP16 unit-normalized vectors) written via unique sibling temp file + `sync_all()` + atomic `rename()`, mapped read-only via POSIX `mmap`.
   - **Crash-safe, non-blocking lifecycle (post-audit fix):** Writes bump SQLite `index_generation` and clear only `vector_cache` — they **never** delete `.ivf` or drop the active `mmap` handle. Stale `.ivf` triggers a single guarded background rebuild thread (`ivf_rebuilding: AtomicBool`); `search()` **never** rebuilds synchronously and skips deleted IDs during metadata lookup (zero ghost hits). Brand-new `>100K` DBs fall back to a bounded 4,096-row streaming SQLite scan instead of loading 1.5 GB into RAM. Lock separation releases `ivf_guard` / `cache_guard` before running FTS5 BM25 queries so concurrent vector scans are not blocked behind lexical scoring.
   - **Real-code-manifold recall (`bench/results/ivf_real_m4.json`, 49,900 indexed + 100 held-out real Python chunks embedded with `bge-small-en-v1.5-ane4d`, `K=256`, build `0.57 s`, `37.3 MB`, naive scalar exact baseline `8.594 ms`):**

| `nprobe` (`K=256`, 50K real code) | Avg | P50 | P95 | P99 | `Recall@10` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `8` | `0.122 ms` | **`0.098 ms`** | `0.265 ms` | `0.368 ms` | `0.9890` |
| `16` | `0.201 ms` | **`0.197 ms`** | `0.253 ms` | **`0.265 ms`** | **`0.9950`** |
| `24` | `0.329 ms` | **`0.300 ms`** | `0.432 ms` | `0.481 ms` | **`0.9990`** |
| `32` | `0.487 ms` | **`0.440 ms`** | `0.743 ms` | `0.964 ms` | **`0.9990`** |
| `48` | `0.646 ms` | `0.614 ms` | `0.918 ms` | `1.039 ms` | `0.9990` |
| `64` | `0.806 ms` | `0.782 ms` | `0.947 ms` | `1.271 ms` | `0.9990` |

   - *(Live-write verification on 2,000 real chunks: `ivf_exists_immediately_after_delete: true`, `search_during_stale_ms: 0.631 ms`, `deleted_row_reappeared: false`, `bg_rebuild_completed: true`, `rebuilt_generation_matches_db: true`.)*
   - **1M synthetic-cluster throughput/memory scaling (`bench/results/ivf_1m_m4.json`, NOT a recall proxy):** 1,000,000 × 384-d (`512` tight clusters, `spread=0.06`, `K=1024`), build **`4.45 s`**, **`741.6 MB`** on disk (`48.01 ms` exact baseline): `nprobe=16` `p50=0.73 ms / p99=1.13 ms`, `nprobe=24` `p50=0.77 ms / p99=1.02 ms`, `nprobe=32` `p50=1.02 ms / p99=1.33 ms`, `nprobe=48` `p50=1.48 ms / p99=1.88 ms` (`Recall@10=1.0000` reflects the synthetic tight clusters; see 50K real-manifold table above for realistic recall).

---

## 12. Stage 5: Credibility Evidence & Tokenizer Truncation Fix (Verified on M4)

All Stage 5 benchmarks use `n=15` alternating interleaved rounds (reverse order on odd rounds), zero-sudo `libIOReport.dylib` GPU Watts, and zero hardcoded home paths in JSON outputs.

### 12.1 Production Bug Caught & Fixed During Stage 5

While auditing the initial Stage 5 HTTP H2H run (`969.7 emb/s` on a `p50=319`-token corpus looked suspiciously close to `fixed s=128`), we discovered that several exported `tokenizer.json` files persisted conversion-time `truncation` (`128`/`256`) and `Fixed` padding:
- `bge-small-en-v1.5-ane4d`: `trunc=128, pad=Fixed(128)`
- `ms-marco-minilm-l6-ane4d`: `trunc=256, pad=Fixed(256)`
- `paraphrase-multilingual-minilm`: `trunc=128, pad=BatchLongest`
- `paraphrase-multilingual-minilm-ane4d`: `trunc=256, pad=Fixed(256)`
- `qwen3-embedding-0.6b-int8`: `trunc=128, pad=Fixed(128)`

**Fix:** `crates/ane-engine/src/{embedding.rs,reranker.rs,stateful_embedder.rs}` now call `tokenizer.with_padding(None); let _ = tokenizer.with_truncation(None);` immediately after resolving `pad_token_id` (unit-tested in `clearing_tokenizer_padding_and_truncation_preserves_pad_id_and_full_length`), and `converter/ane_4d_pass.py` calls `no_truncation()` / `no_padding()` inside `_save_tokenizer_json`. Re-running HTTP H2H with the fixed binary logged `http_prompt_tokens_first_8_chunks: 2351` (`~293.9` tokens/chunk), proving zero silent truncation.

### 12.2 One-Command CLI H2H Suite (`bench/results/cli_h2h_m4.json`)

Reproducible on any Apple Silicon Mac via:

```bash
./target/release/ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json
```

Model: `bge-small-en-v1.5-ane4d` on **Apple M4 (macOS 27.2, 15 alternating rounds, pre-loaded slots)**:

| Config | Target | `b` | `s` | Throughput (emb/s) | P50 (ms) | P95 (ms) | P99 (ms) | ms/item P50 | GPU (W) | ANE ops |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ANE b=1 s=64` | `cpu_and_neural_engine` | 1 | 64 | `1067.7 ± 62.6` | `0.918` | `0.996` | `1.133` | `0.918` | `0.16 W` | `99.6%` |
| `ANE b=1 s=128` | `cpu_and_neural_engine` | 1 | 128 | `928.5 ± 54.3` | `1.056` | `1.165` | `1.520` | `1.056` | `0.12 W` | `99.6%` |
| **`ANE b=8 s=128`** | `cpu_and_neural_engine` | 8 | 128 | **`1281.6 ± 23.8`** | `6.157` | `6.574` | `6.867` | **`0.770`** | **`0.12 W`** | **`99.6%`** |
| `ANE b=8 s=256` | `cpu_and_neural_engine` | 8 | 256 | `444.6 ± 8.7` | `17.628` | `18.797` | `26.409` | `2.204` | `0.16 W` | `99.6%` |
| `GPU b=1 s=128` | `cpu_and_gpu` | 1 | 128 | `100.2 ± 11.0` | `9.644` | `15.314` | `21.415` | `9.644` | **`2.39 W`** | `0.0%` |
| `CPU b=1 s=128` | `cpu_only` | 1 | 128 | `261.2 ± 11.8` | `3.699` | `4.190` | `6.032` | `3.699` | `0.11 W` | `0.0%` |

### 12.3 Real 512-Chunk Code-Corpus H2H with `s=512` Batches & Dispatch Telemetry (`bench/results/stage5_h2h_m4.json`)

After Kimi's audit pointed out that `bge-small-en-v1.5-ane4d` lacked batched `s=512` kernels (`b1_s512` only), we added `--s512-batches` to `converter/ane_4d_pass.py`, benchmarked `b1_s512` / `b4_s512` / `b8_s512` in native Rust (`99.6%` ANE ops, `0` GPU ops, **`+1.28 MB`** bundle size `69.20 MB`), and promoted the 9-function bundle:
- `b1_s512`: `10.690 ms/item` (`93.5 emb/s`, `0.64 W` GPU)
- `b4_s512`: `9.371 ms/item` (`106.7 emb/s`, `0.48 W` GPU, `+14.1%` vs `b1_s512`)
- `b8_s512`: `9.294 ms/item` (`107.6 emb/s`, `0.55 W` GPU, `+15.1%` vs `b1_s512` — ANE compute is already saturated at `s=512`)

We also added `embed_kernel_dispatches` to `/v1/stats` so benchmark reports record the **actual executed kernel batch sizes** instead of only client request batch size.

512 real `.rs/.py/.md` chunks (`token_len min=142 / p50=319.0 / p95=400.0 / max=452 / mean=318.2`), same model `BAAI/bge-small-en-v1.5`, `128` chunks/round × `15` alternating rounds (`ioreport_available: true`, `http_prompt_tokens_first_8_chunks: 2351`, **`executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`**):

| Engine | Padding | Req `b` | Throughput (emb/s) | P50 (ms) | P95 (ms) | P99 (ms) | GPU (W) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ane-sidecar` ANE 4D FP16 (HTTP)** | real bucketed `<=512` | 8 | **`91.9 ± 20.2`** | `78.26` | `139.00` | `191.05` | **`0.27 W`** |
| PyTorch MPS FP16 | dynamic `<=512` | 8 | `33.9 ± 12.0` | `216.95` | `705.11` | `1060.74` | **`3.45 W`** |
| FastEmbed ONNX CPU (`model_optimized.onnx`) | dynamic `<=512` | 1 | `10.4 ± 2.8` | `88.23` | `212.38` | `322.01` | `0.26 W` |
| FastEmbed ONNX CPU (`model_optimized.onnx`) | dynamic `<=512` | 8 | `8.3 ± 2.1` | `891.60` | `1834.93` | `2839.95` | `0.36 W` |
| **`ane-sidecar` CoreML 4D FP16** | fixed `s=128` control | 8 | **`772.6 ± 308.6`** | **`9.49`** | `22.06` | `80.47` | **`0.28 W`** |
| `ane-sidecar` CoreML 4D FP16 | fixed `s=128` control | 1 | `573.2 ± 215.1` | **`1.67`** | `3.40` | `7.91` | `0.30 W` |
| `ane-sidecar` CoreML INT8 W8A16 | fixed `s=128` control | 8 | `590.0 ± 167.8` | `11.91` | `23.66` | `60.51` | `0.27 W` |
| `ane-sidecar` CoreML GPU | fixed `s=128` control | 1 | `74.7 ± 17.8` | `12.64` | `21.66` | `30.53` | `1.71 W` |
| PyTorch MPS FP16 | fixed `s=128` control | 8 | `122.2 ± 26.8` | `51.58` | `88.57` | `577.94` | `3.33 W` |
| FastEmbed ONNX CPU (`model_optimized.onnx`) | fixed `s=128` control | 1 | `27.4 ± 9.0` | `32.71` | `93.82` | `176.34` | `0.24 W` |
| FastEmbed ONNX CPU (`model_optimized.onnx`) | fixed `s=128` control | 8 | `29.6 ± 7.3` | `241.45` | `569.89` | `930.79` | `0.24 W` |

*Relative comparison on this host state (all engines dipped ~30–40% in absolute throughput vs the earlier run due to concurrent background host load): on realistic `p50=319`-token chunks (`<=512`), HTTP ANE 4D `b=8` is **`2.71×` faster than PyTorch MPS FP16 at `12.8×` lower GPU power**, and **`8.84×–11.07×` faster than FastEmbed ONNX CPU**. Note: `coremltools 9.0` also exhibits a lazy `_get_proxy_and_spec` SIGSEGV if a new bucket is initialized mid-inference; `bench/bench_retrieval_quality.py` avoids this by pre-loading all required buckets upfront in an isolated subprocess.*

### 12.4 Internal CoreML-vs-FP32 Ranking Parity Regression Suite (`bench/results/retrieval_quality_m4.json`)

> **Scope disclaimer:** Track A/B are curated in-repo small datasets (NOT public MTEB/BEIR benchmarks), and Track C has `n=20` queries (`±0.006` differences are not statistically significant). Use this suite as an **internal CoreML-vs-PyTorch-FP32 ranking parity regression check** rather than a general IR quality leaderboard.

All CoreML 3D FP16, 4D FP16, and W8A16 INT8 variants passed the **`|ΔnDCG@10| <= 0.01`** parity gate vs PyTorch FP32 (`delta_ndcg_gate_0_01_failures: []`):

- **Track A — English Technical IR (`BAAI/bge-small-en-v1.5`, 25 queries × 150 passages, graded 0/1/2):**
  - `pytorch_fp32`: `nDCG@10 = 0.7329`, `MRR@10 = 0.9244`, `Recall@10 = 0.6400`
  - `coreml_3d_fp16`: `0.7325` (`Δ = -0.0004`, `min_cos = 0.999981`)
  - `coreml_4d_fp16`: `0.7325` (`Δ = -0.0004`, `min_cos = 0.999982`)
  - `coreml_w8a16_int8`: `0.7291` (`Δ = -0.0038`, `min_cos = 0.999029`)
- **Track B — Chinese / Cross-Lingual IR (`paraphrase-multilingual-MiniLM-L12-v2`, 20 queries × 100 passages, graded 0/1/2):**
  - `pytorch_fp32`: `nDCG@10 = 0.2430`, `MRR@10 = 0.3780`, `Recall@10 = 0.3000`
  - `coreml_3d_fp16`: `0.2430` (`Δ = +0.0000`, `min_cos = 0.999945`)
  - `coreml_4d_fp16`: `0.2430` (`Δ = +0.0000`, `min_cos = 0.999916`)
  - *(Honest note: `paraphrase-multilingual-MiniLM-L12-v2` is a symmetric paraphrase model rather than a retrieval-tuned bi-encoder, explaining the modest absolute score `0.2430`, while CoreML 3D/4D preserve FP32 ranking exactly.)*
- **Track C — Real `ane-sidecar/crates` Codebase Retrieval (20 queries, 940 chunks across 32 files, file-level):**
  - `dense_pytorch_fp32`: `nDCG@10 = 0.8843`, `MRR@10 = 0.9250`, `Recall@10 = 0.9750`
  - `dense_coreml_4d_fp16`: `0.8843` (`Δ = +0.0000`, `min_cos = 0.999924`)
  - `dense_coreml_w8a16_int8`: `0.8796` (`Δ = -0.0047`, `min_cos = 0.997089`)
  - `dense_fp32 + un-windowed PyTorch FP32 rerank (top-50)`: `0.8960` (`Δ = +0.0117`, `MRR@10 = 0.9250`, `Recall@10 = 0.9750`)
  - `rust_live_search_no_rerank` (hybrid BM25 + dense + RRF): `0.8903` (`Δ = +0.0060`, **`MRR@10 = 0.9500`**, `Recall@10 = 0.8750`)
  - `rust_live_search_hybrid_4d_rerank` (windowed 4D + confidence-gated RRF): `0.8903` (`Δ = +0.0060`, **`MRR@10 = 0.9500`**, `Recall@10 = 0.8750`)
  - *(Lower file-level `Recall@10 = 0.8750` vs `0.9750` reflects Rust returning top-20 chunks deduplicated to fewer than 10 unique files on some queries; confidence-gated RRF preserved the exact `0.8903 / 0.9500` top ranking.)*

---

## 13. Indexing & Hybrid Retrieval Sprint (Cuts #1–#4, Verified on M4)

All optimizations are pure Rust, zero new dependencies, verified with `162/162` default tests and `126/126` `--no-default-features --lib` tests:

### 13.1 Cut #2 — Smart FTS5 Query (Stopwords + Top-8 Identifiers + `AND`-First / `OR`-Backfill)

`crates/ane-index/src/store.rs` filters common English/code stopwords and 1-char ASCII tokens (preserving single-char CJK tokens and falling back if filtering removes everything), ranks identifiers with `_` / camelCase / digits higher (capped to 8 terms), and runs narrow `AND` (top 3 terms) before backfilling with `OR` up to `BM25_TOP_K=30`.

Updated `bench/results/index_scale_m4.json`:

| Scale (384-d) | Vector-Only P50 / P95 (`cblas_sgemv`) | Hybrid P50 / P95 (Original → Subquery → `AND`-First) | Total Hybrid Speedup |
| :--- | :---: | :---: | :---: |
| `10,000 chunks` | `0.27 ms` / `0.45 ms` | `5.20 ms` → `2.71 ms` → **`0.73 ms` / `1.71 ms`** | **`7.1×` (`3.71×` this cut)** |
| `50,000 chunks` | `1.70 ms` / `3.48 ms` | `26.02 ms` → `13.22 ms` → **`3.28 ms` / `5.66 ms`** | **`7.9×` (`4.03×` this cut)** |
| `100,000 chunks` | `2.99 ms` / `3.38 ms` | `45.20 ms` → `26.73 ms` → **`6.25 ms` / `6.67 ms`** | **`7.2×` (`4.28×` this cut)** |

### 13.2 Cut #1 — Data-Backed Chunker Size A/B (`bench/results/chunker_ab_m4.json`)

Tested three tiers on `ane-sidecar/crates` (32 `.rs` files, `bge-small-en-v1.5-ane4d` + `ms-marco-minilm-l6-ane4d`):

| Tier (`soft_min / max`) | Chunks | DB Size | Wall Index Time | `<=128` | `<=256` | `>256` | Track C `nDCG@10` | `MRR@10` | `Recall@10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_1400` (`900 / 1400`) | `979` | `3.84 MB` | `25.57 s` | `0.8%` | `15.7%` | `84.3%` | `0.8718` | `0.9250` | `0.8750` |
| **`balanced_820` (`600 / 820`)** | **`1,561`** | **`4.66 MB`** | **`15.32 s` (`1.67×` faster)** | `6.5%` | **`80.8%`** | **`19.2%`** | **`0.8818` (`+0.0100`)** | **`0.9250`** | **`0.9000` (`+0.0250`)** |
| `aggressive_460` (`360 / 460`) | `2,677` | `5.21 MB` | `15.27 s` (`1.67×` faster) | `55.7%` | `100.0%` | `0.0%` | `0.8519` (`-0.0199`) | `0.8917` | `0.8750` |

**Decision:** Promoted **`balanced_820`** (`CHUNK_SOFT_MIN_CHARS = 600`, `CHUNK_MAX_CHARS = 820`, `CHUNK_FALLBACK_MIN_CHARS = 300`, `CHUNK_OVERLAP_MAX_CHARS = 150`) as the new default in `crates/ane-index/src/chunker.rs` (overridable via `ANE_SIDECAR_CHUNK_MAX_CHARS` and `ANE_SIDECAR_CHUNK_SOFT_MIN_CHARS`). `aggressive_460` tied wall-clock time while fragmenting code and dropping Track C `nDCG@10` by `-0.0299` vs `820`.

### 13.3 Cut #3 & Cut #4 — Incremental `vector_cache` Delta & 3-Stage Indexing Profile

- **Incremental `vector_cache` delta (`crates/ane-index/src/store.rs`):** `CachedVectors` now retains a `deleted` tombstone set plus contiguous `delta_ids`/`delta_vectors` buffer (compacting automatically once `deleted + delta >= 2,000`). Upserts, updates, and deletes patch memory in place instead of forcing a full SQLite reload during `--watch`.
- **3-stage `index_workspace` timing (`balanced_820`, 32 files / 1,562 chunks):** `embed_ms = 5,352.9 ms` (**`99.2%`**), `sqlite_commit_ms = 23.4 ms` (**`0.4%`**), `total_ms = 5,393.7 ms` (effective read/chunk overhead `17.4 ms`, **`0.3%`**). Because ANE inference accounts for **`99.2%`** of total runtime, a multi-threaded SQLite write pipeline is **not** justified at this time.

---

## 14. Post-Hardening Concurrency, Chinese 4D Stack & Stateful Short-Text Router (M4 Verified)

### 14.1 Refreshed HTTP Concurrency (`bench/results/concurrency_m4.json`)

Re-run post-`batcher.rs` hardening (`Notify`, permit-before-coalesce, `oneshot::is_closed()` pruning, circuit breaker):

| Concurrency | Throughput | P50 Latency | P95 Latency | Batches | Avg Batch |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | **`1,490.9 req/s`** | **`0.64 ms`** | **`0.78 ms`** | `128` | `1.00` |
| `c=8` | `1,588.9 req/s` | `4.02 ms` | `10.52 ms` | `17` | `7.53` |
| `c=16` | **`2,249.7 req/s`** | **`6.92 ms`** | `7.84 ms` | `16` | `8.00` |
| `c=32` | `2,196.2 req/s` | `13.75 ms` | `15.08 ms` | `16` | `8.00` |

### 14.2 Chinese 4D Retrieval & Reranker Stack (`bench/results/zh_retrieval_m4.json`)

Exported on M4 with 0 GPU ops via `converter/ane_4d_pass.py`:
- **`bge-small-zh-v1.5-ane4d`**: `46.73 MB`, `dim=512`, `ANE 432/440 (98.18% ops)`, `0` GPU ops, `b1_s64 = 0.623 ms`, `b8_s64 = 1.591 ms` (`cos = 0.999982–0.999983`), official Chinese retrieval query prefix baked into `model_manifest.json`.
- **`bge-reranker-base-ane4d`**: `535.29 MB`, `ANE 1,801/1,805 (99.78% ops)`, `0` GPU ops, `b1_s64 = 3.002 ms`, `b8_s64 = 9.435 ms` (`r = 1.000000`).

Live HTTP Track B Chinese benchmark (20 queries × 100 passages, internal suite — not public C-MTEB/BEIR):

| Configuration | `nDCG@10` | `MRR@10` | `Recall@10` | Embed Time (120 texts) | Rerank Time (20×20) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `paraphrase-multilingual-minilm-ane4d` (prior `--zh`) | `0.2430` | `0.3780` | `0.3000` | `104.3 ms` | — |
| **`bge-small-zh-v1.5-ane4d` (dense)** | **`0.4147`** | **`0.6700`** | **`0.4125`** | **`75.8 ms`** | — |
| **`bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`** | **`0.5018`** | **`0.8217`** | **`0.4625`** | `75.8 ms` | `825.8 ms` |
| **`qwen3-embedding-0.6b-int8` (dense)** | **`0.8623`** | **`1.0000`** | **`0.8000`** | `1,426.7 ms` | — |
| `qwen3-embedding-0.6b-int8` + `bge-reranker-base-ane4d` | `0.7624` | `0.9500` | `0.7375` | `1,426.7 ms` | `716.8 ms` |

`ane-sidecar up --zh` and `scripts/install.sh --zh` now pull `bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d`.

### 14.3 `StatefulAneEmbedder` `valid_key_mask` Fix & Short-Text Router (`bench/results/stateful_router_m4.json`)

- **Root-cause bug fixed:** `update_valid_key_mask_incremental` in `crates/ane-engine/src/stateful_embedder.rs` returned early on `chunk_idx == 0` (leaving all positions `-1e4`) and lagged one chunk behind on `chunk_idx >= 1`. Aligning it with `convert_qwen3_stateful.py::make_valid_key_mask` (`[chunk_idx * chunk_size .. chunk_idx * chunk_size + valid_in_chunk)`) eliminated CPU NaNs and raised `cos(t1, t1+"\n")` from `0.4986` to `0.997436` (ANE) / `0.997351` (CPU), and cross-model parity vs `qwen3-embedding-0.6b-int8` across 3–799 tokens (EN/ZH/code) from `0.035–0.281` to **`min_cos = 0.996006`, `mean_cos = 0.998188`**.
- **Short-text fast-path router:** `StatefulAneEmbedder::attach_short_router` / `with_short_router` auto-attaches a compatible static bucketed model (`hf_id`, `dim`, `normalize`, `query_prefix` match) in `cmd_serve` and `cmd_embed` (disable via `ANE_SIDECAR_DISABLE_SHORT_ROUTER=1`). Live HTTP `/v1/embeddings` M4 results:

| Case | Tokens | Pure Stateful (`8k-fp16`) | Auto-Routed | Speedup | Cosine vs Stateful |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tok_9` | `10` | `1,036.08 ms` | **`12.27 ms`** | **`84.44×`** | `0.998574` |
| `tok_100` | `106` | `1,065.48 ms` | **`12.46 ms`** | **`85.51×`** | `0.998266` |
| `tok_500` | `507` | `1,044.03 ms` | **`80.39 ms`** | **`12.99×`** | `0.998387` |
| `tok_900` | `883` | `2,124.70 ms` | **`231.52 ms`** | **`9.18×`** | `0.995839` |
| `tok_2048` | `2,151` | `4,797.65 ms` | `4,569.11 ms` | `1.05×` *(fallthrough)* | `1.000000` |
