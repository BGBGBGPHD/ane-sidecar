# Models & Conversion Guide

`ane-sidecar` stores locally installed CoreML packages under `~/.ane-sidecar/models/` (override with `ANE_SIDECAR_MODEL_DIR` or `--model-dir`). Each model directory contains:

- `model.mlpackage` — multi-function CoreML MLProgram bundle with deduplicated weights (or standalone per-bucket `model_*.mlpackage` files under `--compat macos14`)
- `tokenizer.json` — HuggingFace fast tokenizer loaded directly by Rust (`tokenizers` crate)
- `model_manifest.json` — dimensions, pooling, normalization, buckets, batch/function mapping, `mask_bias` metadata, `compat_mode`, and per-bucket `MLComputePlan` summary
- `ref_check.json` — PyTorch FP32 vs CoreML parity verification records across all exported shapes

> **Apple APIs & Telemetry Honesty Notice:** **Inference & auditing: 100% public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`); optional zero-sudo `libIOReport.dylib` GPU Watts (disable via `--no-default-features`; graceful fallback if unavailable; `libIOReport` is a macOS system library, not a formal App Store public API).**

---

## 1. Zero-Python Model Pull (No Python Required)

For supported pre-converted bundles, end users do **not** need Python, `uv`, or `coremltools`:

```bash
# View built-in catalog of pre-converted ANE bundles
ane-sidecar models catalog

# One-command quickstart (pulls starter 4D models, indexes & serves locally)
ane-sidecar up --open        # English 4D ANE (bge-small-en-v1.5-ane4d + ms-marco-minilm-l6-ane4d)
ane-sidecar up --zh --open   # Chinese 4D stack (bge-small-zh-v1.5-ane4d + bge-reranker-base-ane4d)
ane-sidecar up --int8 --open # Compact W8A16 INT8 (~35 MB embedder)

# Download & install directly in Rust (defaults to GitHub Releases `models-v1`)
ane-sidecar pull bge-small-en-v1.5-ane4d
ane-sidecar pull ms-marco-minilm-l6-ane4d
ane-sidecar pull paraphrase-multilingual-minilm-ane4d

# Run readiness diagnostics (chip profile, cache, power telemetry, model audits)
ane-sidecar doctor
```

By default, `ane-sidecar pull` fetches `<name>.tar.gz` and `SHA256SUMS.txt` from GitHub Releases `models-v1` (override the base URL with `ANE_SIDECAR_MODEL_BASE_URL`, pull from Hugging Face with `--repo <hf-org/repo>`, or pass `--url <tarball> --sha256 <hex>`). Maintainers can package deterministic release tarballs (`macos15` multi-function and `macos14` `bucket_files` layouts) using `converter/publish_hf.py --package-only`.

---

## 2. Preset & Verified Model Catalog

### A. Verified Local M4 Builds & Converter Presets (`converter/models.yaml` + `convert_qwen3.py`)

| Model / Preset Name | HuggingFace ID | Kind | Pooling | Norm | Dim | Buckets | Quant | Disk Size | Verified M4 Status / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bge-small-en-v1.5`** | `BAAI/bge-small-en-v1.5` | `embedding` | `cls` | `true` | `384` | `[64, 128, 256, 512]` | FP16 | `67.92 MB` | **English-only.** **`297/304` = `97.70%` ANE**, `0` GPU; `m4_benchmark.json` cos `0.999982–0.999989` |
| **`bge-small-en-v1.5-int8`** | `BAAI/bge-small-en-v1.5` | `embedding` | `cls` | `true` | `384` | `[64, 128, 256, 512]` | `int8` (W8A16 `per_channel`) | `34.69 MB` | **English-only.** **`297/308` = `96.43%` ANE**, `0` GPU; ANE cost `74.44–97.47%` |
| **`ms-marco-minilm-l6`** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `reranker` | `none` | `false` | `1` | `[64, 128, 256, 512]` | FP16 | `47.47 MB` | **`152/159` = `95.60%` ANE**, `0` GPU; max logit diff `0.005–0.011` |
| **`paraphrase-multilingual-minilm`** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `embedding` | `mean` | `true` | `384` | `[64, 128, 256, 512]` | FP16 | `228.70 MB` | **`306/310` = `98.71%` ANE**, `0` GPU; 50+ languages |
| **`paraphrase-multilingual-minilm-ane4d`** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `embedding` | `mean` | `true` | `384` | `[64, 128, 256, 512]` | FP16 (`ane_4d_conv2d_bkhq`) | `228.75 MB` | **Verified M4 (`multilingual_4d_ab_m4.json`):** **`1,807–1,808/1,812` = `99.72–99.78%` ANE**, `0` GPU, wins 6/7 shapes vs 3D (up to **`1.614×`** @ `1×256`), `b8_s64` **`3,333.3 emb/s`**, `min_cos` **`0.999988–0.999992`** |
| **`qwen3-embedding-0.6b-int8`** | `Qwen/Qwen3-Embedding-0.6B` | `embedding` | `none` *(in-graph last-token + L2)* | `true` | `1024` | `[128, 512, 1024]` | `int8` (W8A16 `per_channel`) | **`573.48 MB`** | **Verified M4 (1024-tok):** **`2,262/2,270` = `99.65%` ANE**, `0` GPU, EN↔ZH **`0.7699`**, Rust **`15.16 ms` (`s=128`) / `300.66 ms` (`s=1024`)**, `ref_check.json` cos `0.998579 / 0.998945 / 0.998908` |
| **`bge-small-zh-v1.5-ane4d`** | `BAAI/bge-small-zh-v1.5` | `embedding` | `cls` | `true` | `512` | `[64, 128, 256, 512]` | FP16 (`ane_4d_conv2d_bkhq`) | `46.73 MB` | **Verified M4 (`zh_retrieval_m4.json`):** **`432/440` = `98.18%` ANE**, `0` GPU, `b1_s64` `0.623 ms` / `b8_s64` `1.591 ms` (`cos=0.999982–0.999983`), built-in Chinese retrieval prefix; Track B `nDCG@10` **`0.4147`** (`+bge-reranker-base-ane4d` **`0.5018`**) |
| **`bge-small-zh-v1.5`** | `BAAI/bge-small-zh-v1.5` | `embedding` | `cls` | `true` | `512` | `[64, 128, 256, 512]` | FP16 | `~48 MB` *(est.)* | 3D preset ready (Chinese/English; prefer `-ane4d` above) |
| **`qwen3-embedding-0.6b`** | `Qwen/Qwen3-Embedding-0.6B` | `embedding` | `last` | `true` | `1024` | `[64, 128, 256, 512]` | FP16 | — | FP16 preset in `models.yaml` (`convert.py`); for 1024-tok INT8 use `convert_qwen3.py` |
| **`bge-reranker-base-ane4d`** | `BAAI/bge-reranker-base` | `reranker` | `none` | `false` | `1` | `[64, 128, 256, 512]` | FP16 (`ane_4d_conv2d_bkhq`) | `535.29 MB` | **Verified M4 (`zh_retrieval_m4.json`):** **`1,801/1,805` = `99.78%` ANE**, `0` GPU, `b1_s64` `3.002 ms` / `b8_s64` `9.435 ms` (`r=1.000000`); lifts `bge-small-zh-v1.5-ane4d` Track B `nDCG@10` `0.4147 → 0.5018` (`MRR@10` `0.6700 → 0.8217`) |
| **`bge-reranker-v2-m3`** | `BAAI/bge-reranker-v2-m3` | `reranker` | `none` | `false` | `1` | `[64, 128, 256, 512]` | FP16 | — | Preset ready (multilingual reranker, pinned SHA in `convert.py`) |

*(Note: `qwen3-embedding-0.6b-int8` converter `model_manifest.json` Python CoreML latency is `11.303 ms` @ `s=128` / `77.943 ms` @ `s=512` / `224.918 ms` @ `s=1024`, reported separately from the end-to-end Rust runtime latency `15.16 ms` / `300.66 ms`.)*

### B. Specialized Pipelines & Multimodal Targets

| Pipeline / Target | Tooling / Runtime | Description | Verification Status |
| :--- | :--- | :--- | :--- |
| **Stateful `MLState` Chunked Causal Prefill** | `crates/ane-coreml/src/stateful.rs`, `crates/ane-engine/src/stateful_embedder.rs` (`StatefulAneEmbedder`), `converter/convert_qwen3_stateful.py` | Streams causal documents in fixed chunks (`DEFAULT_STATEFUL_CHUNK_SIZE = 512`) using macOS 15+ public `MLState` KV-cache buffers, compact attention masks (`64 MiB → 576 KB`), and automatic short-text fast-path routing (`<= 1024` tok → compatible static model). | **8K FP16 verified on M4** (`qwen3-embedding-0.6b-8k-fp16`: `2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU ops, `79.94%` ops / `86.91%` cost; `valid_key_mask` fix restored short-input parity to `min_cos=0.996006`, router gives `84.4×–85.5×` speedup at `<= 106` tok). 32K unshipped due to M4 attention-sink collapse. |
| **4D Channels-First `Conv2d` Layout** | `converter/ane_4d_pass.py` | Apple `ml-ane-transformers`-style `(B, C, 1, S)` graph rewriter (`1×1` `Conv2d`, `LayerNorm4D`, split-head `bhst`/`bkhq` einsum attention) for BERT/MiniLM/XLM-RoBERTa encoders and rerankers. | **Verified M4 A/B (`ane_4d_ab_m4.json`, `multilingual_4d_ab_m4.json`, `zh_retrieval_m4.json`):** `bge-small-en-v1.5` wins 6/7 (up to `1.595×`), `ms-marco-minilm-l6` wins 6/7 (up to `1.585×`), `paraphrase-multilingual-minilm` wins 6/7 (up to `1.614×`, `99.72–99.78%` ANE ops, `0` GPU), `bge-small-zh-v1.5-ane4d` (`98.18%` ANE, `0` GPU, `46.73 MB`), `bge-reranker-base-ane4d` (`99.78%` ANE, `0` GPU, `535.29 MB`). |
| **Multi-Stage Pipeline Execution (`CoreMLPipeline`)** | `converter/bisect.py`, `crates/ane-coreml/src/pipeline.rs` (`CoreMLPipeline`) | Chains sequential `.mlpackage` stages with float16 `hidden_states` handoff directly via `MLMultiArray` (no host `Vec<f32>` round-trips). | **4-stage verified** in `qwen3-embedding-0.6b-8k-fp16`; standalone 2-stage BERT/MiniLM bisection optional/experimental |
| **`CLIP-ViT-B/32` Multimodal (Vision + Text)** | `converter/convert_clip.py`, `crates/ane-engine/src/vision.rs` (`AneClipEngine`) | Dual-encoder vision + text embeddings on ANE via public CoreML APIs (`embed-image` / `search-images`, and lazily loaded on demand by MCP `ane_search_images` with zero idle RAM overhead), pure-Rust BMP decoding, and macOS `/usr/bin/sips` preprocessing. | **Verified M4 (`clip-vit-base-patch32`, `288.85 MB`):** vision `315/315` (`100.0%` ANE, `0` GPU, `11.75 ms`), text `314/330` (`95.15%` ANE, `0` GPU, `2.96 ms`) |

List all presets directly from the converter:

```bash
converter/.venv/bin/python converter/convert.py --list
```

---

## 3. Choosing the Right Model

### FP16 (4D Default) vs W8A16 INT8
- **Pick 4D FP16 (`bge-small-en-v1.5-ane4d` + `ms-marco-minilm-l6-ane4d`)** as the primary high-throughput default for Apple M4/M-series Macs with `16 GB+` RAM (`99.56%` / `99.12%` ANE ops, `0` GPU ops, up to **`1.595×` / `1.585×`** faster than 3D; `bge-small-en-v1.5` 3D remains a clean fallback and slightly edges out 4D at `s=64`).
- **Pick W8A16 INT8 (`bge-small-en-v1.5-int8`, `34.69 MB`)** on `8 GB` Macs or memory-constrained deployments. `per_channel` `linear_symmetric` INT8 keeps **`96.43%`** of ops on ANE (unlike `per_block`, which falls back 100% to CPU) and gates cosine similarity **`>= 0.985`**.
- **Short-sequence `s=32` bucket:** `select_bucket` and `ane_4d_pass.py` support `--buckets 32,64,128,256,512` to avoid padding short queries up to 64 tokens.
- **Pick `qwen3-embedding-0.6b-int8` (`573.48 MB`)** when you want higher-capacity 1024-d multilingual/EN↔ZH retrieval (verified EN↔ZH cosine **`0.7699`**, `1024`-tok context, **`99.65%`** ANE ops).
- **For rerankers**, prefer **FP16** so cross-encoder logit ordering margins stay sharp (`max_abs_diff <= 0.011` on `ms-marco-minilm-l6`).

### Language & Modality Pairing
- **English codebases & technical docs:** Start with **`bge-small-en-v1.5` + `ms-marco-minilm-l6`** (`115.4 MB` combined).
- **Mixed multilingual repositories (50+ languages, no query prefix required):** Use **`paraphrase-multilingual-minilm`** (`mean` pooling, `dim=384`) paired with **`bge-reranker-v2-m3`**.
- **Chinese / bilingual Chinese-English corpora:** Default `--zh` pulls **`bge-small-zh-v1.5-ane4d`** (`46.73 MB`, `cls`, `dim=512`, built-in Chinese retrieval prefix) + **`bge-reranker-base-ane4d`** (`535.29 MB`), reaching Track B `nDCG@10 = 0.5018` / `MRR@10 = 0.8217`. For maximum Chinese quality when memory/latency allow, **`qwen3-embedding-0.6b-int8`** (`dim=1024`) alone reaches Track B **`0.8623`** / **`1.0000`** (avoid overriding Qwen3's ranking purely with the smaller `bge-reranker-base-ane4d`, which dropped it to `0.7624`).
- **macOS 14 Sonoma:** Export with `--compat macos14` to emit standalone per-bucket `.mlpackage` files (`manifest.bucket_files`) without multi-function APIs.

> **Tip:** `IndexStore` automatically detects `embedding_dim` changes in `meta` and re-indexes cleanly when you switch between models with different dimensions (e.g., `384` → `512` → `1024`). Cross-agent `MemoryStore` (`~/.ane-sidecar/memories.db`) also detects model or dimension changes and re-embeds stored memories in place automatically.

---

## 4. Converting a Model Offline (Python)

Ensure the offline Python environment is installed once:

```bash
uv venv converter/.venv --python 3.12
uv pip install --python converter/.venv/bin/python -e converter
```

Convert any preset (default: multi-function fixed buckets + `float16` 4D `mask_bias` + batch sizes `1,8,16` for embeddings or `1,8` for rerankers):

```bash
# Starter English embedding + reranker
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5
converter/.venv/bin/python converter/convert.py --model ms-marco-minilm-l6

# Optional W8A16 INT8 variant
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5-int8

# macOS 14 Sonoma standalone per-bucket packaging
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5 --compat macos14

# Multilingual / Chinese / Reranker
converter/.venv/bin/python converter/convert.py --model paraphrase-multilingual-minilm
converter/.venv/bin/python converter/convert.py --model bge-small-zh-v1.5
converter/.venv/bin/python converter/convert.py --model bge-reranker-v2-m3

# Qwen3-Embedding-0.6B W8A16 INT8 (1024-tok, static RoPE + causal mask + in-graph pooling)
converter/.venv/bin/python converter/convert_qwen3.py

# Qwen3-Embedding-0.6B 8K stateful MLState (4-stage FP16, compact masks)
converter/.venv/bin/python converter/convert_qwen3_stateful.py

# CLIP-ViT-B/32 dual-encoder multimodal (vision + text)
converter/.venv/bin/python converter/convert_clip.py

# Optional 2-stage bisected BERT/MiniLM pipeline
converter/.venv/bin/python converter/bisect.py --model bge-small-en-v1.5
```

### Key `convert.py` Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <preset>` | *(required)* | Preset key from `models.yaml`. |
| `--out-name <name>` | preset key | Override output directory name under `--out-dir`. |
| `--out-dir <path>` | `~/.ane-sidecar/models` | Output root directory. |
| `--config <path>` | `converter/models.yaml` | Path to custom YAML preset registry. |
| `--compat` | `macos15` | `macos15` (multi-function deduplicated `.mlpackage`) or `macos14` (standalone per-bucket packages recorded in `bucket_files`). |
| `--shape-mode` | `multifunction` | `multifunction` (shared-weight fixed buckets, **use this for ANE**) or `enumerated` (diagnostic only; 0% ANE on M4). |
| `--mask-mode` | `bias` | `bias` (precomputed 4D additive `mask_bias`, default) or `int` (2D `int32` `attention_mask`). |
| `--mask-dtype` | `float16` | Dtype for `mask_bias` (`float16` or `float32`). |
| `--quantize` | preset or `none` | `none` (FP16) or `int8` (W8A16 `linear_symmetric` `per_channel`). |
| `--batch-sizes` | `1,8,16` (emb) / `1,8` (rerank) | Comma-separated static batch sizes for `multifunction` export. |
| `--local-files-only` | `false` | Require HuggingFace weights to already exist in local HF cache. |

---

## 5. Step-by-Step: Converting Any Custom HuggingFace Model

### Step 1: Add a preset entry to `my_models.yaml` (or `converter/models.yaml`)

```yaml
presets:
  my-custom-embedder:
    hf_id: BAAI/bge-base-en-v1.5       # Any AutoModel or AutoModelForSequenceClassification ID
    kind: embedding                    # "embedding" or "reranker"
    pooling: cls                       # "cls" | "mean" | "last" (use "none" for reranker)
    normalize: true                    # true for cosine embeddings, false for rerankers
    buckets: [64, 128, 256, 512]       # Static sequence length buckets
    dim: 768                           # Hidden dim for embeddings; 1 for rerankers
    max_length: 512
    query_prefix: "Represent this sentence for searching relevant passages: " # or null
    # Optional overrides:
    # quantize: int8
    # batch_sizes: [1, 8, 16]
```

Notes for custom backbones:
- **Embeddings** load via `AutoModel`; **rerankers** load via `AutoModelForSequenceClassification` and output raw `[B, 1]` logits.
- Both load with `attn_implementation="eager"` and `use_cache=False` so `torch.jit.trace` emits ANE-compatible graphs.
- Causal decoders listed in `_CAUSAL_MODEL_TYPES` (`qwen2`, `qwen3`, `llama`, `mistral`, `gemma`, `gemma2`, `gemma3`, `phi`, `phi3`) automatically receive a causal mask over `mask_bias`. For `Qwen3-Embedding-0.6B` INT8 with static RoPE and 4D GQA repeat-KV, use `converter/convert_qwen3.py`.

### Step 2: Run conversion & automatic parity gating

```bash
converter/.venv/bin/python converter/convert.py \
  --config my_models.yaml \
  --model my-custom-embedder
```

During conversion, `convert.py` stages output in `.<name>.staging-<pid>` and enforces:
1. **Trace parity:** `max_abs_diff <= 1e-4` between PyTorch FP32 reference and `torch.jit.trace` for every `(batch_size, seq_len)` function.
2. **CoreML parity across ALL exported shapes (`CPU_AND_NE`):**
   - Embeddings must pass `min_row_cosine >= 0.99` (FP16) or `>= 0.985` (INT8).
   - Rerankers must pass `max_abs_diff <= 0.05` on raw logits.
3. **Atomic promotion:** Only after all checks succeed does the staging directory atomically swap into `~/.ane-sidecar/models/<name>`.

### Step 3: Inspect `ref_check.json`

Verify every bucket and batch size passed in the emitted verification artifact:

```bash
cat ~/.ane-sidecar/models/my-custom-embedder/ref_check.json | jq '.verification'
```

Expected FP16 embedding output (example from verified `bge-small-en-v1.5`):

```json
{
  "64":  { "cosine_sim": 0.999986, "max_abs_diff": 0.000906, "latency_ms": 0.988, "passed": true },
  "128": { "cosine_sim": 0.999982, "max_abs_diff": 0.00096,  "latency_ms": 1.199, "passed": true },
  "256": { "cosine_sim": 0.999989, "max_abs_diff": 0.000666, "latency_ms": 3.645, "passed": true },
  "512": { "cosine_sim": 0.999986, "max_abs_diff": 0.000906, "latency_ms": 12.725, "passed": true }
}
```

### Step 4: Verify live discovery, ANE placement, and latency in Rust

```bash
# 1. Confirm model is discovered with valid manifest
ane-sidecar models list

# 2. Prove ANE placement and 0 GPU ops via MLComputePlan
ane-sidecar audit --model my-custom-embedder --compute ane

# 3. Compare ANE vs GPU vs CPU latency & throughput on your silicon
ane-sidecar bench --model my-custom-embedder --seq-len 128 --compare-devices
```

What to look for in `ane-sidecar audit`:
- **`gpu=0 (0.0%)`** — confirms zero accidental Metal GPU usage.
- **`ane >= ~90%` of scheduled ops** — confirms transformer layers landed on ANE (typical CPU remainder is the single `ios18.gather` token embedding lookup plus negligible-cost scalar/cast ops).
- If `ane=0 (0.0%)`, verify `--shape-mode multifunction` (or `--compat macos14` on Sonoma) was used instead of `enumerated`, avoid `per_block` quantization, and check `top_cpu_fallback_ops` in `ane-sidecar audit --json`.

### Step 5: Use the model at runtime

```bash
ane-sidecar serve --embed-model my-custom-embedder --rerank-model ms-marco-minilm-l6
ane-sidecar index . --model my-custom-embedder
ane-sidecar search "your query" --path . --model my-custom-embedder
```
