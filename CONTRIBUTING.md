# Contributing to ANE-Sidecar

Thank you for contributing! ANE-Sidecar aims to stay fast, minimal, pure-Rust at runtime, and grounded in **100% public Apple APIs** with verifiable ANE execution.

## Prerequisites

- **Apple Silicon Mac** (M1 / M2 / M3 / M4) running macOS 15 or newer (recommended for `MLComputePlan` and multi-function CoreML models).
- **Command Line Tools** (`xcode-select --install`) — full Xcode is **not** required.
- **Rust stable toolchain** with `rustfmt` and `clippy`.
- **`uv` + Python 3.11+** (3.12 recommended) — only needed for offline model conversion and benchmark scripts.

## Local Setup

```bash
# 1. Verify Rust builds and tests pass
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release

# 2. Set up the offline Python converter environment
uv venv converter/.venv --python 3.12
uv pip install --python converter/.venv/bin/python -e converter

# 3. Convert starter models to multi-function FP16 .mlpackage
converter/.venv/bin/python converter/convert.py --model bge-small-en-v1.5
converter/.venv/bin/python converter/convert.py --model ms-marco-minilm-l6
```

Converted models live in `~/.ane-sidecar/models/` and are compiled once at runtime to `~/.ane-sidecar/cache/*.mlmodelc` via `CoreML.framework`.

## Workspace Architecture

Python is strictly an offline converter; the shipped `ane-sidecar` binary has zero Python runtime dependencies.

| Path | Responsibility |
| :--- | :--- |
| `converter/` | Offline `coremltools` exporter (`convert.py`) and preset definitions (`models.yaml`) |
| `crates/ane-coreml/` | Pure-Rust `objc2-core-ml` runtime, `.mlpackage` compiler cache, `MLComputePlan` auditor, and GPU telemetry (`ioreg` / optional `libIOReport`) |
| `crates/ane-engine/` | Model manifest loader, HuggingFace tokenizer, multi-function bucket dispatch, `AneEmbedder`, and `AneReranker` |
| `crates/ane-index/` | `.gitignore`-aware chunker, SQLite + FTS5 + vector hybrid RRF search, ANE reranking, and file watcher |
| `crates/ane-server/` | `axum` OpenAI-compatible HTTP API (`/v1/embeddings`, `/v1/rerank`, `/v1/ane/audit`, `/v1/stats`, `/health`) and MCP JSON-RPC 2.0 stdio server |
| `crates/ane-cli/` | `ane-sidecar` CLI binary (`serve`, `mcp`, `index`, `search`, `embed`, `rerank`, `audit`, `bench`, `models`) |
| `bench/` | Reproducible benchmark harness (`run_benchmark.py`) and SVG chart generator (`generate_charts.py`) |
| `packaging/homebrew/` | Homebrew formula template |

## Adding a New Model Preset

1. Add an entry under `presets:` in [`converter/models.yaml`](converter/models.yaml):

   ```yaml
   my-model-name:
     hf_id: org/model-id
     kind: embedding          # embedding | reranker
     pooling: cls             # cls | mean | last | none
     normalize: true          # true for cosine embeddings, false for rerankers
     buckets: [64, 128, 256, 512]
     dim: 384                 # embedding dim, or 1 for rerankers
     max_length: 512
     query_prefix: null       # optional string prefix for queries
   ```

2. Convert the model using multi-function fixed-shape mode (default):

   ```bash
   converter/.venv/bin/python converter/convert.py --model my-model-name
   ```

   Useful flags in `converter/convert.py`:
   - `--list`: list all configured presets
   - `--shape-mode multifunction` (default): fixed-shape per-bucket functions with shared deduplicated weights (strongly preferred over `enumerated`, which silently falls back to CPU on ANE)
   - `--mask-mode bias` (default) / `--mask-dtype float16` (default)
   - `--quantize none|int8`
   - `--batch-sizes 1,8,16` (comma-separated override)
   - `--out-dir <path>` / `--out-name <name>`

3. Confirm numerical parity printed by `convert.py` and saved to `ref_check.json` inside the model directory (embedding models automatically fail conversion if minimum cosine similarity drops below threshold across buckets).

## Verifying ANE Placement via `MLComputePlan`

Every new or modified model preset **must** be audited to catch silent CPU or GPU fallbacks:

```bash
# Human-readable summary
target/release/ane-sidecar audit --model my-model-name --compute ane

# Machine-readable JSON report
target/release/ane-sidecar audit --model my-model-name --compute ane --json
```

When reviewing placement output:

- **Target `0` GPU ops** (`0.00%` GPU cost) under `--compute ane`.
- Check that the bulk of matrix/attention ops execute on **ANE** rather than falling back to CPU.
- If a model falls back heavily to CPU, confirm you used `--shape-mode multifunction` instead of `enumerated` and inspect any unsupported op types reported by CoreML.
- Include the full `audit --json` summary in your PR description.

## Running Benchmarks

Quick CLI latency and device comparison for a single model:

```bash
target/release/ane-sidecar bench \
  --model bge-small-en-v1.5 \
  --seq-len 128 \
  --iters 200 \
  --compare-devices
```

Full reproducible benchmark suite (including concurrent MPS GPU contention) and chart regeneration:

```bash
converter/.venv/bin/python bench/run_benchmark.py
converter/.venv/bin/python bench/generate_charts.py
```

Raw results are written to `bench/results/` and charts to `assets/`. Note your chip model, unified memory, and macOS version when sharing benchmark numbers.

## Pull Request Checklist

- [ ] Changes are minimal, focused, and follow existing crate boundaries.
- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes.
- [ ] `cargo test --workspace` passes.
- [ ] `cargo build --release` succeeds.
- [ ] `python3 -m py_compile converter/convert.py bench/*.py` passes (if Python files were touched).
- [ ] For model/converter changes: numerical parity across **all** buckets and `ane-sidecar audit --compute ane` results (confirming 0 GPU ops or explaining any unavoidable CPU ops) are included in the PR.
- [ ] No private Apple APIs, unnecessary network calls, or hardcoded local paths were introduced.
