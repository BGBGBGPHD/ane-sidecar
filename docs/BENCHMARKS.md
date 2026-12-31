# Apple M4 Benchmarks

Measured on an Apple M4 with 16 GB unified memory running macOS 27.2 (`26B123`). Raw JSON artifacts live under [`bench/results/`](../bench/results/).

> **API & Telemetry Note:** Inference and `MLComputePlan` auditing use public CoreML APIs (`MLModel`, `MLState`, `MLComputePlan`). GPU Watts are sampled via optional zero-sudo `libIOReport.dylib` (disable with `ANE_SIDECAR_DISABLE_IOREPORT=1` or build with `--no-default-features`).

## 1. Batched throughput and GPU power (`b=8, seq_len=64`, `IOReport`)

![ANE-Sidecar Apple M4 Real Hardware Benchmark](../assets/benchmark-m4.svg)

Raw JSON: [`bench/results/m4_benchmark.json`](../bench/results/m4_benchmark.json).

| Model | Kind | Disk size | Throughput | Latency / item | GPU power | ANE op coverage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ms-marco-minilm-l6` | Reranker (FP16) | `47.47 MB` | `4,085.7 pairs/s` | `0.245 ms` | `0.242 W` | `95.60%` (`0` GPU) |
| `bge-small-en-v1.5` | Embedding (FP16) | `67.92 MB` | `2,235.9 emb/s` | `0.447 ms` | `0.360 W` | `97.70%` (`0` GPU) |
| `paraphrase-multilingual-minilm` | ZH/EN Embedding (FP16) | `228.70 MB` | `2,187.6 emb/s` | `0.457 ms` | `0.257 W` | `98.71%` (`0` GPU) |
| `bge-small-en-v1.5-int8` | Embedding (W8A16) | `34.69 MB` | `2,187.2 emb/s` | `0.457 ms` | `0.271 W` | `96.43%` (`0` GPU) |

With the 4D Conv2d layout:
- `bge-small-en-v1.5-ane4d` (default English embedder): up to `99.56%` ANE ops (`0` GPU), `1,281.6 ± 23.8 emb/s` at `b8_s128` (`0.770 ms/item` P50, `0.12 W` GPU).
- `ms-marco-minilm-l6-ane4d` (default English reranker, `45.82 MB`): `99.12–99.23%` ANE ops (`0` GPU), `b8_s128` `3.180 ms` P50 (`2,464.6 pairs/s`).
- `bge-small-zh-v1.5-ane4d` (Chinese embedder, `46.73 MB`, `512-d`): `98.18%` ANE ops (`0` GPU), `0.623 ms` (`b1_s64`) / `1.591 ms` (`b8_s64`, ~`5,028 emb/s`).
- `bge-reranker-base-ane4d` (Chinese reranker, `535.29 MB`): `99.78%` ANE ops (`0` GPU), `b1_s64` `3.002 ms` / `b8_s64` `9.435 ms` (`r=1.000000`).
- `paraphrase-multilingual-minilm-ane4d` (`228.75 MB`): `99.72–99.78%` ANE ops (`0` GPU), `3,333.3 emb/s` at `b8_s64`.

## 2. Concurrent Metal GPU contention

A sustained PyTorch MPS FP16 `2048×2048` matmul loop runs alongside continuous background indexing (`bge-small-en-v1.5`, `seq_len=256` unless noted) to simulate a local LLM or render job:

| Scenario | Foreground GPU | Slowdown | Background embed throughput |
| :--- | :---: | :---: | :---: |
| MPS GPU solo (baseline) | `2.488 TFLOPS` | `0.0%` | - |
| + Sidecar on GPU (`CpuAndGPU`) | `2.058 TFLOPS` | `-17.3%` | `76.2 emb/s` |
| + Sidecar on ANE FP16 (`b=1`) | `2.313 TFLOPS` | `-7.0%` | `265.7 emb/s` (`3.49×` faster) |
| + Sidecar on ANE INT8 W8A16 (`b=1`) | `2.301 TFLOPS` | `-7.5%` | `261.9 emb/s` (`3.44×` faster) |
| + Sidecar on ANE Batched (`b=8, s=128`) | `2.193 TFLOPS` | `-11.9%` | `803.1 emb/s` (`10.5×` faster) |

Slowdown stops at `-7.0%` instead of `0.0%` because unified memory bandwidth and the single CPU `ios18.gather` token-embedding lookup still share the SoC power and memory budget. Moving matrix compute to the ANE cuts GPU slowdown by ~2.5× while raising background indexing throughput by 3.49× to 10.5×.

### Interactive throttling (`serve --interactive`, warm chassis `n=15`)

`ane-sidecar serve --interactive` applies `QOS_CLASS_UTILITY` via an RAII `ScopedThreadQos` guard and caps background work (`batch=1`, `pacing=5 ms`, ~`166 emb/s`) when GPU utilization hits `>= 45%`, power hits `>= 3.0 W`, or `thermal >= Fair`. In a warm-chassis `n=15` rotated M4 MPS test (`15 s` pre-warm, `thermal=fair`, solo median `1.022 TFLOPS`, mean `0.991 ± 0.150`), `normal b=8` slowed foreground MPS by `-12.54%` (paired mean `-4.84%`, background `310.5 emb/s`) and `--interactive` slowed it by `-14.51%` (paired mean `-11.59%`, background `141.8 emb/s`). Under sustained `thermal=fair` load on a fanless M4, `--interactive` behaves as a throughput and heat cap. Raw JSON: [`bench/results/interactive_contention_m4.json`](../bench/results/interactive_contention_m4.json).

## 3. Same-model head-to-head (`BAAI/bge-small-en-v1.5`) and Ollama concurrency

Raw JSON: [`bench/results/head_to_head_m4.json`](../bench/results/head_to_head_m4.json). Same model and corpus on a quiet Apple M4 16 GB:

| Engine | Batch | Throughput | Latency / item | GPU power (`IOReport`) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch MPS (FP16) | `1` / `8` | `41.8` / `113.2 emb/s` | `23.94` / `8.83 ms` | `1.39` / `4.43 W` |
| MLX (Metal GPU FP16) | `1` / `8` | `146.8` / `205.4 emb/s` | `6.81` / `4.87 ms` | `5.98` / `5.45 W` |
| FastEmbed (ONNX CPU) | `1` / `8` | `185.0` / `196.1 emb/s` | `5.41` / `5.10 ms` | `0.39` / `0.62 W` |
| `ane-sidecar` CoreML GPU (`s=128`) | `1` | `167.7 emb/s` | `5.96 ms` | `6.03 W` |
| `ane-sidecar` ANE FP16 (`s=128`) | `1` / `8` | `596.2` / `784.7 emb/s` | `1.68` / `1.27 ms` | `0.61` / `0.63 W` |

Preliminary Ollama concurrency run (`n=3`, solo stdev `1.34 tok/s`, range `5.429` to `7.967`) with `qwen3.5-9b-abliterated:latest (Q4_K_M)`, captured while another benchmark job was active on the host (load average ~24 to 42):

- Solo baseline: `6.95 tok/s` (`±1.34 tok/s`, range `5.43–7.97`)
- + PyTorch MPS (`b=8`, GPU): `5.29 tok/s` (`-23.8%`), background `24.9 emb/s`
- + `ane-sidecar` CoreML GPU (`b=1`): `4.91 tok/s` (`-29.4%`), background `15.8 emb/s`
- + `ane-sidecar` ANE INT8 (`b=1`): `6.55 tok/s` (`-5.7%`, within solo variance), background `134.3 emb/s`
- + `ane-sidecar` ANE INT8 (`b=8`): `5.07 tok/s` (`-27.0%`), background `226.6 emb/s`

## 4. Optimization ladder (`bge-small-en-v1.5`, `seq_len=128`)

| Config | Throughput | Avg / batch | Avg / item | GPU power (`IOReport`) | ANE / GPU / CPU ops |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GPU (b=1, w=1)` | `150.7 emb/s` | `6.63 ms` | `6.63 ms` | `4.036 W` | `0.0% / 100.0% / 0.0%` |
| `CPU (b=1, w=1)` | `186.3 emb/s` | `5.37 ms` | `5.37 ms` | `0.552 W` | `0.0% / 0.0% / 100.0%` |
| `ANE FP16 (b=1, w=1)` | `572.2 emb/s` | `1.75 ms` | `1.75 ms` | `0.379 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=1)` | `672.5 emb/s` | `11.90 ms` | `1.49 ms` | `0.455 W` | `97.7% / 0.0% / 2.3%` |
| `ANE FP16 (b=8, w=2)` | `715.6 emb/s` | `22.28 ms` | `2.79 ms` | `0.386 W` | `97.7% / 0.0% / 2.3%` |
| `ANE INT8 W8A16 (b=1, w=1)` | `755.9 emb/s` | `1.32 ms` | `1.32 ms` | `0.475 W` | `96.4% / 0.0% / 3.6%` |

Reranker (`ms-marco-minilm-l6`, `seq_len=128`): `GPU b=1` runs at `257.3/s` (`3.321 W`); `ANE b=8 w=2` runs at `1,417.3/s` (`0.543 W`, `5.51×` faster).

Multilingual ZH/EN (`paraphrase-multilingual-minilm`, `seq_len=128`): `GPU b=1` runs at `171.0/s` (`5.167 W`); `ANE b=8` runs at `772.7/s` (`0.469 W`, `4.52×` faster, `11.0×` lower GPU power).

## 5. HTTP server concurrency

Raw JSON: [`bench/results/concurrency_m4.json`](../bench/results/concurrency_m4.json). Release build (`target/release/ane-sidecar`, `6.9 MB` stripped fat-LTO binary), `POST /v1/embeddings` with `bge-small-en-v1.5-int8`, HTTP/1.1 keep-alive and `TCP_NODELAY`, adaptive micro-batching (`burst_active`: 0 ms idle wait, `1.5 ms` coalescing while busy):

| Concurrency | Throughput | P50 latency | P95 latency | Batches | Avg batch size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `c=1` | `1,490.9 req/s` | `0.64 ms` | `0.78 ms` | `128` | `1.00` |
| `c=8` | `1,588.9 req/s` | `4.02 ms` | `10.52 ms` | `17` | `7.53` |
| `c=16` | `2,249.7 req/s` | `6.92 ms` | `7.84 ms` | `16` | `8.00` |
| `c=32` | `2,196.2 req/s` | `13.75 ms` | `15.08 ms` | `16` | `8.00` |

Background telemetry refreshes every 1 s (stale-while-revalidate), so `/health` and `/v1/stats` never block on TTL expiry. Keep-alive P50 dropped from `47–48 ms` to `~0.16 ms`.

Rerank windowing and adaptive candidate pooling (`tailguard`, 10 queries) cut rerank time from `124.7 ms` to `19.6 ms` (`6.37×`), end-to-end search from `126.1 ms` to `21.2 ms` (`5.94×`), and input tokens from `7,307` to `1,574` (`4.64×`).

## 6. Streaming workspace indexing and `IVF-Flat + mmap` v2 scaling

Raw JSON: [`bench/results/index_scale_m4.json`](../bench/results/index_scale_m4.json), [`bench/results/ivf_real_m4.json`](../bench/results/ivf_real_m4.json), [`bench/results/ivf_1m_m4.json`](../bench/results/ivf_1m_m4.json).

Exact flat `f32` `VectorCache` scored with Apple Accelerate `cblas_sgemv` + FTS5 stopword filtering (`AND`-first / `OR`-backfill, `LIMIT` before `JOIN`):

- `10,000 chunks`: `15.2 MB` DB / `14.6 MB` cache, vector-only `p50 = 0.27 ms` (`p95 = 0.45 ms`), hybrid `p50 = 0.73 ms` (`p95 = 1.71 ms`, down from `5.20 ms` / `2.71 ms`)
- `50,000 chunks`: `64.4 MB` DB / `73.2 MB` cache, vector-only `p50 = 1.70 ms` (`p95 = 3.48 ms`), hybrid `p50 = 3.28 ms` (`p95 = 5.66 ms`, down from `26.02 ms` / `13.22 ms`)
- `100,000 chunks`: `127.5 MB` DB / `146.5 MB` cache, vector-only `p50 = 2.99 ms` (`p95 = 3.38 ms`), hybrid `p50 = 6.25 ms` (`p95 = 6.67 ms`, down from `45.20 ms` / `26.73 ms`)

`IVF-Flat + mmap` v2 (`ANEIVF01` FP16, `db_generation` header, atomic rename, background rebuild):
- Real code manifold (`ivf_real_m4.json`, 49,900 indexed + 100 held-out Python chunks embedded on ANE, `K=256`, build `0.57 s`, `37.3 MB`): `nprobe=16` hits `p50=0.20 ms`, `p99=0.27 ms`, `Recall@10=0.9950`; `nprobe=24` hits `p50=0.30 ms`, `p99=0.48 ms`, `Recall@10=0.9990`. Live delete check: `search_during_stale_ms=0.631` with zero ghost hits.
- 1M synthetic-cluster scaling (`ivf_1m_m4.json`, tight clusters `spread=0.06`, throughput/memory test only, not recall): built in `4.45 s` (`741.6 MB` on disk vs `48.01 ms` exact baseline); `nprobe=24` ran at `p50=0.77 ms` / `p99=1.02 ms`.

## 7. Alternating `n=15` runs, real code corpus, chunker A/B, and ranking parity

Full engineering details: [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md#12-stage-5-credibility-evidence--tokenizer-truncation-fix-verified-on-m4).

- CLI suite (`bench/results/cli_h2h_m4.json`, `ane-sidecar bench --suite h2h --rounds 15 --out h2h_report.json`): `bge-small-en-v1.5-ane4d` `ANE b=8 s=128` reaches `1,281.6 ± 23.8 emb/s` (`0.770 ms/item` P50, `0.12 W` GPU, `99.6%` ANE ops) vs `GPU b=1 s=128` at `100.2 ± 11.0 emb/s` (`2.39 W`) and `CPU b=1 s=128` at `261.2 ± 11.8 emb/s`.
- 512-chunk code corpus (`bench/results/stage5_h2h_m4.json`, `p50=319` tokens, `executed_kernel_dispatches: {'b8_s512': 232, 'b1_s256': 220, 'b4_s512': 8, 'b8_s256': 4}`):
  - Dynamic/bucketed `<=512` (`b=8`): HTTP ANE 4D FP16 hits `91.9 ± 20.2 emb/s` (`0.27 W` GPU) vs PyTorch MPS FP16 `33.9 ± 12.0 emb/s` (`3.45 W` GPU, `2.71×` faster at `12.8×` lower GPU power) and FastEmbed ONNX CPU `8.3–10.4 emb/s` (`8.84×–11.07×` faster).
  - Fixed `s=128` control: ANE 4D FP16 `b=8` hits `772.6 ± 308.6 emb/s` (`0.28 W` GPU) vs PyTorch MPS `122.2 ± 26.8 emb/s` (`3.33 W` GPU) and FastEmbed ONNX CPU `27.4–29.6 emb/s`.
- Chunker A/B on `crates/` (`bench/results/chunker_ab_m4.json`): `balanced_820` (`600 / 820` chars) beat `1400` and `460` (`25.57 s → 15.32 s`, `1.67×` faster, chunks `>256` tokens `84.3% → 19.2%`, `nDCG@10` `0.8718 → 0.8818`, `Recall@10` `0.8750 → 0.9000`). `aggressive_460` matched wall time (`15.27 s`) while dropping `nDCG@10` to `0.8519`.
- Three-stage index timing: `embed_ms` accounts for `99.2%` (`5,352.9 / 5,393.7 ms`) and `sqlite_commit_ms` for `0.4%` (`23.4 ms`).
- Internal CoreML-vs-FP32 ranking parity suite (`bench/results/retrieval_quality_m4.json`; internal regression check, not public MTEB/BEIR):
  - Track A (curated EN, 25×150, `bge-small-en-v1.5`): FP32 `0.7329` vs 3D/4D FP16 `0.7325` (`Δ=-0.0004`) vs W8A16 INT8 `0.7291` (`Δ=-0.0038`).
  - Track B (curated ZH/EN, 20×100, [`bench/results/zh_retrieval_m4.json`](../bench/results/zh_retrieval_m4.json)): `paraphrase-multilingual-minilm-ane4d` `0.2430` (`MRR@10=0.3780`); `bge-small-zh-v1.5-ane4d` `0.4147` (`MRR@10=0.6700`, `75.8 ms` total); `bge-small-zh-v1.5-ane4d` + `bge-reranker-base-ane4d` `0.5018` (`MRR@10=0.8217`); `qwen3-embedding-0.6b-int8` dense `0.8623` (`MRR@10=1.0000`, `1,426.7 ms`).
  - Track C (`crates/`, 20 queries, 940 chunks / 32 files): dense FP32 `0.8843` vs 4D FP16 `0.8843` (`Δ=+0.0000`) vs INT8 `0.8796` (`Δ=-0.0047`) vs live Rust hybrid+rerank `0.8903` (`MRR@10=0.9500`).

## 8. Key M4 CoreML engineering findings

Full notes in [`docs/ANE_ENGINEERING_NOTES.md`](ANE_ENGINEERING_NOTES.md):

1. `ct.EnumeratedShapes` silently gets 0% ANE on M4 / macOS 27.2 (`322/322` CPU ops, `17.4–177.9 ms`). Multi-Function (`save_multifunction`) with deduplicated weights runs 14×–21× faster (`0.93–12.78 ms`).
2. Precomputed 4D `mask_bias` removes CPU mask fallbacks (`bge-small-en-v1.5` drops from 12 to 7 CPU ops, `97.70%` ANE; `paraphrase-multilingual-minilm` drops from 21 to 4 CPU ops, `98.71%` ANE).
3. `per_channel` `linear_symmetric` W8A16 INT8 keeps `96.43%` ANE (`67.92 MB → 34.69 MB`, cosine `0.99925+`); `per_block` (`32`/`64`) drops to `0.0%` ANE.
4. On M4 ANE, `b=8` beats `b=16` by 3.3%–4.9% per item.
5. 4D `Conv2d` (`ane_4d_conv2d_bkhq`) beats 3D on 6/7 shapes across `bge-small-en-v1.5`, `ms-marco-minilm-l6`, and `paraphrase-multilingual-minilm` ([`ane_4d_ab_m4.json`](../bench/results/ane_4d_ab_m4.json), [`multilingual_4d_ab_m4.json`](../bench/results/multilingual_4d_ab_m4.json)).
6. Stateful `MLState` 8K FP16 `qwen3-embedding-0.6b-8k-fp16` passes parity (`2048 tok` `cos=0.999723`, `4096 tok` `cos=0.999402`, `0` GPU ops) with compact attention masks (`64 MiB → 576 KB`) and short-text fast-path routing ([`stateful_router_m4.json`](../bench/results/stateful_router_m4.json): `10 tok` `1,036.08 ms → 12.27 ms`, `84.44×`). 32K is unshipped due to M4 attention-sink collapse.
7. Per-slot `MLMultiArray` + `MLDictionaryFeatureProvider` reuse improved `bge-small-en-v1.5-ane4d` `b1_s128` P50 from `1.163 ms` to `1.062 ms` (`0.0%` GPU / `0.01 W`).
