#!/usr/bin/env python3
"""Stage 5 Retrieval Quality Benchmark (3 Tracks, 100% offline).

Track A — English Technical IR (25 queries x 150 curated passages, graded 0/1/2)
  Model: BAAI/bge-small-en-v1.5 (query prefix enabled, CLS pooling)
  Variants: PyTorch FP32 vs CoreML 3D FP16 vs CoreML 4D FP16 vs CoreML W8A16 INT8

Track B — Chinese / Cross-Lingual IR (20 Chinese + EN<->ZH queries x 100 passages, graded 0/1/2)
  Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (mean pooling)
  Variants: PyTorch FP32 vs CoreML 3D FP16 vs CoreML 4D FP16

Track C — Real ane-sidecar codebase retrieval (20 queries against crates/)
  File-level nDCG@10, MRR@10, Recall@10 across:
    - dense PyTorch FP32 (bge-small-en-v1.5)
    - dense CoreML 4D FP16 (bge-small-en-v1.5-ane4d)
    - dense CoreML INT8 (bge-small-en-v1.5-int8)
    - dense FP32 + un-windowed PyTorch FP32 reranker (ms-marco-MiniLM-L-6-v2, top-50)
    - live Rust `ane-sidecar search --no-rerank` (hybrid BM25 + dense + RRF)
    - live Rust `ane-sidecar search` (hybrid + windowed 4D rerank + confidence-gated RRF)

Run with converter/.venv/bin/python:
  converter/.venv/bin/python -u bench/bench_retrieval_quality.py --out bench/results/retrieval_quality_m4.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "ane-sidecar"
MODELS_DIR = Path.home() / ".ane-sidecar" / "models"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"

HF_BGE_DIR = HF_HUB / "models--BAAI--bge-small-en-v1.5" / "snapshots" / "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
HF_MULTI_DIR = (
    HF_HUB
    / "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
    / "snapshots"
    / "86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d"
)
HF_RERANK_DIR = (
    HF_HUB
    / "models--cross-encoder--ms-marco-MiniLM-L-6-v2"
    / "snapshots"
    / "233902d25c440f23af6f7d6e94d2946bac0bee0a"
)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ---------------------------------------------------------------------------
# IR Metrics (graded relevance nDCG@K, MRR@K, Recall@K)
# ---------------------------------------------------------------------------
def dcg_at_k(rels: list[int], k: int = 10) -> float:
    score = 0.0
    for i, r in enumerate(rels[:k]):
        if r > 0:
            score += (2.0**r - 1.0) / math.log2(i + 2.0)
    return score


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    rels = [qrels.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(rels, k) / idcg


def mrr_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    for i, doc_id in enumerate(ranked_ids[:k]):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / (i + 1.0)
    return 0.0


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    total_rel = sum(1 for v in qrels.values() if v > 0)
    if total_rel == 0:
        return 0.0
    found = sum(1 for doc_id in ranked_ids[:k] if qrels.get(doc_id, 0) > 0)
    return found / total_rel


def eval_rankings(
    rankings: dict[str, list[str]],
    qrels_map: dict[str, dict[str, int]],
    k: int = 10,
) -> dict[str, float]:
    ndcgs, mrrs, recalls = [], [], []
    for qid, qrels in qrels_map.items():
        ranked = rankings[qid]
        ndcgs.append(ndcg_at_k(ranked, qrels, k))
        mrrs.append(mrr_at_k(ranked, qrels, k))
        recalls.append(recall_at_k(ranked, qrels, k))
    return {
        f"ndcg_at_{k}": round(statistics.mean(ndcgs), 4),
        f"mrr_at_{k}": round(statistics.mean(mrrs), 4),
        f"recall_at_{k}": round(statistics.mean(recalls), 4),
    }


def rank_by_cosine(
    q_embs: np.ndarray,
    d_embs: np.ndarray,
    qids: list[str],
    dids: list[str],
) -> dict[str, list[str]]:
    scores = q_embs @ d_embs.T
    out: dict[str, list[str]] = {}
    for i, qid in enumerate(qids):
        order = np.argsort(-scores[i], kind="stable")
        out[qid] = [dids[int(j)] for j in order]
    return out


def cosine_stats(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    dots = np.sum(ref * cand, axis=1)
    return {
        "mean_cos_vs_fp32": round(float(np.mean(dots)), 6),
        "min_cos_vs_fp32": round(float(np.min(dots)), 6),
    }


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (x / norms).astype(np.float32)


def make_mask_bias_f16(attn_mask: np.ndarray) -> np.ndarray:
    bias = np.where(attn_mask == 1, 0.0, -1e4).astype(np.float16)
    return bias[:, None, None, :]


# ---------------------------------------------------------------------------
# Encoders (PyTorch FP32 & CoreML multifunction b1_s{64,128,256,512})
# ---------------------------------------------------------------------------
def encode_pytorch_fp32(
    texts: list[str],
    model: Any,
    tokenizer: Any,
    pooling: str,
    batch_size: int = 32,
) -> np.ndarray:
    import torch

    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            out = model(**enc)
            hidden = out.last_hidden_state
            if pooling == "cls":
                emb = hidden[:, 0, :]
            elif pooling == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                raise ValueError(f"Unsupported pooling: {pooling}")
            vecs.append(emb.cpu().numpy().astype(np.float32))
    return l2_normalize(np.concatenate(vecs, axis=0))


def encode_coreml_bucketed(
    texts: list[str],
    mlpackage_path: Path,
    tokenizer: Any,
    buckets: tuple[int, ...] = (64, 128, 256, 512),
    pad_token_id: int = 0,
    compute_unit: Any = None,
) -> np.ndarray:
    import coremltools as ct

    if compute_unit is None:
        compute_unit = ct.ComputeUnit.CPU_AND_NE

    encoded = tokenizer(texts, padding=False, truncation=True, max_length=max(buckets))
    ids_list = encoded["input_ids"]
    mask_list = encoded["attention_mask"]

    # Group items by bucket and load one MLModel upfront per bucket to avoid
    # coremltools 9.0 `_get_proxy_and_spec` SIGSEGV when lazily initializing a
    # new function mid-inference.
    by_bucket: dict[int, list[int]] = {}
    for idx, ids in enumerate(ids_list):
        b = next((x for x in buckets if len(ids) <= x), buckets[-1])
        by_bucket.setdefault(b, []).append(idx)

    models: dict[int, Any] = {}
    for b in sorted(by_bucket.keys()):
        models[b] = ct.models.MLModel(
            str(mlpackage_path),
            compute_units=compute_unit,
            function_name=f"b1_s{b}",
        )

    out_vecs: list[np.ndarray | None] = [None] * len(ids_list)
    for b in sorted(by_bucket.keys()):
        model = models[b]
        for idx in by_bucket[b]:
            ids = ids_list[idx]
            mask = mask_list[idx]
            arr_ids = np.full((1, b), pad_token_id, dtype=np.int32)
            arr_mask = np.zeros((1, b), dtype=np.int32)
            n = min(len(ids), b)
            arr_ids[0, :n] = ids[:n]
            arr_mask[0, :n] = mask[:n]
            pred = model.predict(
                {
                    "input_ids": arr_ids,
                    "mask_bias": make_mask_bias_f16(arr_mask),
                }
            )
            key = "embedding" if "embedding" in pred else next(iter(pred.keys()))
            out_vecs[idx] = np.asarray(pred[key], dtype=np.float32).reshape(1, -1)
    models.clear()
    del models
    return l2_normalize(np.concatenate([v for v in out_vecs if v is not None], axis=0))


# ---------------------------------------------------------------------------
# Track A Data: 25 English Technical IR queries x 150 curated passages
# ---------------------------------------------------------------------------
TRACK_A_TOPICS: list[tuple[str, str, str, str, str]] = [
    # (query, rel2_a, rel2_b, rel1_a, rel1_b)
    (
        "how does Apple Neural Engine execute 4D Conv2d transformer projections",
        "Converting transformer linear layers to 1x1 Conv2d over NHWC/BCHW 4D tensors maps Q, K, V, and MLP projections directly onto Apple Neural Engine MAC arrays with minimal reshape overhead.",
        "The ANE hardware compiler favors 4D tensor layouts [B, C, 1, S] paired with 1x1 convolution kernels because it eliminates repeated 3D-to-4D layout transposes inside every attention block.",
        "Using per-head split matmul attention instead of large 3D batched matmuls helps CoreML place over 99 percent of encoder operations on the Neural Engine.",
        "Static input sequence buckets let the CoreML compiler fuse linear projections, LayerNorm, and GELU activations without dynamic shape fallbacks.",
    ),
    (
        "zero-sudo GPU power measurement using libIOReport on macOS",
        "Loading /usr/lib/libIOReport.dylib dynamically via dlopen and subscribing to the Energy Model channel group measures Apple Silicon GPU wattage without root or sudo privileges.",
        "IOReportCreateSamplesDelta returns raw integer energy counters labeled in nJ, uJ, mJ, or J; dividing converted joules by monotonic elapsed seconds yields average GPU power in watts.",
        "Telemetry samplers that gracefully degrade to None when libIOReport.dylib is unavailable keep CI builds safe on non-Apple hardware.",
        "Running background embeddings at 0.01 W GPU power keeps laptop fans silent and preserves Metal GPU headroom for interactive coding tools.",
    ),
    (
        "preventing E5RT audit cache poisoning in CoreML compute plans",
        "Interrupted CoreML MLComputePlan audit runs can leave behind H16G.bundle directories with weights present but missing or zero-byte analytics.mil files, causing ANE placement to drop to zero.",
        "Detecting and pruning incomplete E5RT bundle cache entries automatically during doctor checks restores normal Neural Engine compilation without wiping valid compiled models.",
        "Content-addressable compilation caches avoid redundant model recompilation across server restarts on Apple Silicon.",
        "MLComputePlan reports exact per-operation hardware placement counts across ANE, GPU, and CPU for each exported function.",
    ),
    (
        "reducing CoreML input allocation overhead with cached MLMultiArray buffers",
        "Reusing pre-allocated MLMultiArray input buffers across sequential CoreML predictions eliminates Objective-C allocation and zeroing overhead on every inference call.",
        "Writing token IDs and float16 additive mask_bias values in place into cached per-worker buffers trims single-item ANE embedding latency by nearly 100 microseconds on Apple M4.",
        "Per-worker scratch buffers avoid heap allocations along the hot tokenization and batch-padding code paths.",
        "Keeping CoreML prediction pools warm removes cold-start graph compilation latency from interactive search requests.",
    ),
    (
        "SQLite FTS5 BM25 query optimization with subquery LIMIT before JOIN",
        "Joining an FTS5 virtual table to a 100,000-row chunks table before sorting by bm25 forces SQLite to materialize every match; wrapping ORDER BY rank ASC LIMIT K inside a subquery cuts latency nearly in half.",
        "Applying LIMIT directly inside the FTS5 MATCH subquery restricts row fetches to top lexical candidates before looking up chunk metadata and text in the main chunks table.",
        "SQLite WAL mode paired with a busy timeout allows concurrent search readers while background indexers write new embeddings.",
        "Reciprocal Rank Fusion blends BM25 lexical ranks with dense semantic cosine similarity scores without fragile raw score calibration.",
    ),
    (
        "exact vector matrix multiplication with Apple Accelerate cblas_sgemv",
        "Storing L2-normalized document embeddings in a contiguous row-major Vec<f32> buffer lets Apple Accelerate cblas_sgemv compute 100,000 dot products in about 2.3 milliseconds via AMX/NEON.",
        "Replacing nested Rust dot-product loops over scattered Vec<Vec<f32>> chunks with a flat matrix fed to cblas_sgemv eliminates cache misses and unlocks hardware SIMD throughput.",
        "Selecting top-K scores using a partial selection heap or nth_element avoids sorting all N similarity scores on every query.",
        "Exact brute-force cosine search stays sub-3 ms up to 100,000 384-dimensional vectors before approximate indexing is needed.",
    ),
    (
        "million-chunk memory-mapped IVF-Flat approximate nearest neighbor index",
        "An ANEIVF01 binary index stores K centroid vectors, cluster counts, and float16 inverted lists aligned to 64 bytes so POSIX mmap pages vectors directly from disk without heap loading.",
        "Training 1,024 spherical k-means++ centroids with Accelerate cblas_sgemm and probing nprobe=16 to 32 lists enables sub-millisecond Recall@10 near 1.0 over one million 384-d vectors.",
        "Decoding float16 inverted-list slices on the fly via vImageConvert_Planar16FtoPlanarF halves on-disk index footprint to ~740 MB for a million chunks.",
        "Removing the sidecar .ivf file automatically whenever SQLite index mutations occur prevents stale approximate search results.",
    ),
    (
        "adaptive QoS and thermal throttling to protect foreground LLM generation",
        "Interactive mode lowers background worker priority via pthread_set_qos_class_self_np to Utility QoS and monitors NSProcessInfo thermalState alongside live GPU utilization.",
        "Shrinking dynamic batch size to 1 and inserting 5 ms pacing delays when GPU utilization exceeds 45 percent or power exceeds 3 W holds foreground Metal LLM slowdown under 3 percent.",
        "Running unthrottled GPU embeddings alongside local LLM chat starves shared unified memory bandwidth and introduces noticeable token generation stutter.",
        "Exposing thermal_state and active pacing metrics on /v1/stats makes contention-avoidance behavior observable during long indexing jobs.",
    ),
    (
        "RoBERTa and XLM-RoBERTa position_id offset handling during conversion",
        "Unlike BERT which indexes positions starting at 0, RoBERTa and XLM-RoBERTa add pad_token_id + 1 (typically 2) to token positions before looking up position embeddings.",
        "Pre-slicing pos_weight starting at pos_offset inside Ane4dBertEmbeddings avoids tracing an aten::add plus integer cast scalar error during torch.jit.trace for CoreML conversion.",
        "Recording pad_token_id explicitly inside model_manifest.json guarantees Rust inference matches Python reference tokenization for both BERT and XLM-RoBERTa.",
        "Multilingual MiniLM relies on mean pooling weighted by attention_mask rather than taking the first CLS token representation.",
    ),
    (
        "confidence-gated reciprocal rank fusion with cross-encoder reranking",
        "Cross-encoder rerankers jointly attend across query and document tokens to re-score top hybrid candidates, sharply improving top-5 precision on ambiguous technical queries.",
        "Confidence-gated fusion downweights noisy reranker scores when logit dispersion is flat so lexical exact-match hits are not demoted by weak cross-encoder signals.",
        "Windowed reranking splits long source files into overlapping passages before scoring each chunk against the query within the 512-token model budget.",
        "A 6-layer MiniLM-L6 reranker compiled to ANE 4D scores batches of 8 query-document pairs in roughly 3.2 ms at near-zero GPU watts.",
    ),
    (
        "weight-only W8A16 palettization quantization trade-offs on macOS",
        "W8A16 palettization quantizes model weights to 8-bit lookup palettes while retaining float16 activations, cutting CoreML bundle disk size roughly in half for memory-constrained Macs.",
        "On 8 GB Apple Silicon laptops, INT8 palettized encoders reduce unified memory pressure while keeping cosine similarity close to FP16 reference outputs.",
        "On 16 GB or larger Apple Silicon machines, native FP16 4D bundles often match or beat W8A16 speed because they avoid palette dequantization overhead.",
        "Evaluating delta nDCG@10 and min cosine similarity against PyTorch FP32 verifies quantization does not degrade ranking quality.",
    ),
    (
        "fixed sequence bucketing versus dynamic padding in embedding benchmarks",
        "Comparing a fixed-shape ANE runner against a dynamically padded ONNX CPU runner on short sentences hides the true cost of padding waste; fair benchmarks report both fixed-length controls and realistic token distributions.",
        "Using real source-code chunks spanning 150 to 450 tokens with alternating interleaved rounds eliminates cold-cache bias and reveals genuine steady-state throughput.",
        "Multi-function CoreML packages share a single weight blob across buckets 64, 128, 256, and 512 so disk usage grows minimally compared to separate models.",
        "Reporting P50, P95, and P99 latencies alongside mean throughput and standard deviation exposes OS scheduling tail spikes.",
    ),
    (
        "preventing async Metal MPS benchmark bugs with torch.mps.synchronize",
        "Calling torch.matmul or model forward passes on PyTorch MPS without periodic torch.mps.synchronize queues thousands of asynchronous Metal command buffers and measures enqueue time instead of real execution.",
        "Always synchronize MPS before reading both start and stop perf_counter timestamps and call torch.mps.synchronize every few iterations in long contention loops to prevent driver hangs.",
        "Similarly, MLX benchmarks require mx.eval inside timed loops to materialize lazy array computation graphs before recording elapsed time.",
        "Subprocess isolation lets PyTorch MPS and ONNX Runtime run in separate Python virtual environments without dependency conflicts.",
    ),
    (
        "incremental file watching and BLAKE3 content hashing for code indexing",
        "A background file watcher debounces rapid editor save bursts before checking BLAKE3 file content hashes against SQLite to skip unchanged source files.",
        "Deleting stale entries from files, chunks, and chunks_fts atomically inside a transaction prevents ghost results when files are renamed or removed.",
        "Respecting ignore patterns for target, node_modules, virtualenvs, and binary files keeps semantic workspace indexes compact and fast.",
        "Tracking file mtime alongside content hash lets full-repo rescan verify tens of thousands of untouched files in milliseconds.",
    ),
    (
        "Model Context Protocol stdio JSON-RPC server integration for coding agents",
        "Running an MCP JSON-RPC 2.0 server over stdin and stdout requires directing all structured tracing logs strictly to stderr so stdout carries only valid protocol frames.",
        "Auto-configuration commands merge ane-sidecar entries cleanly into Claude Code, Codex TOML, Cursor, and Trae MCP settings without overwriting existing servers.",
        "Exposing semantic search tools over MCP lets local coding agents retrieve relevant callers, structs, and documentation completely offline.",
        "Optional HTTP MCP endpoints stay disabled by default and require a bearer authentication token plus explicit allowed workspace roots.",
    ),
    (
        "OpenAI-compatible /v1/embeddings HTTP server batch coalescing in Rust",
        "An Axum HTTP sidecar with a bounded coalescing batcher merges concurrent single-text embedding requests into static b=8 ANE calls to maximize throughput under parallel client load.",
        "Request coalescing checks queue depth and a short gather deadline so interactive single queries return fast while bulk ingestion saturates batched CoreML entry points.",
        "Graceful shutdown drains queued inference work before releasing CoreML model handles and SQLite WAL connections.",
        "Exposing /v1/embeddings with standard OpenAI JSON response shapes makes ane-sidecar a drop-in local replacement for cloud embedding APIs.",
    ),
    (
        "OpenSSL and Hugging Face pinned revision offline reproducibility",
        "Pinning exact Hugging Face commit SHAs during model conversion prevents silent upstream weight or tokenizer changes from breaking parity tests or reranking scores.",
        "Setting HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 ensures local evaluation and CI suites rely strictly on cached snapshots with zero network egress.",
        "SHA-256 checksum verification on downloaded model tarballs protects users from corrupted or tampered pre-converted bundles.",
        "Zero-dependency pure-Rust binaries avoid Xcode and external system libraries while running on standard macOS developer machines.",
    ),
    (
        "safe Rust FFI wrappers around CoreFoundation and Objective-C pointers",
        "Wrapping raw CoreFoundation pointers in owned Rust structs that invoke CFRelease inside Drop guarantees zero memory leaks even when early error returns occur.",
        "Implementing Send only on exclusively owned FFI handles with &mut self access enforces Rust aliasing rules across background telemetry worker threads.",
        "Dynamic runtime loading via dlopen and dlsym lets optional macOS frameworks degrade gracefully when symbols are absent on older OS releases.",
        "Compiling with --no-default-features verifies that optional telemetry modules leave zero forbidden dynamic library symbols inside the release binary.",
    ),
    (
        "multimodal CLIP image and text shared embedding space search",
        "CLIP dual encoders project RGB images and natural language text prompts into a single L2-normalized embedding vector space for zero-shot local image retrieval.",
        "Computing cosine similarity between a text query vector and pre-indexed image feature vectors finds matching screenshots and diagrams without manual tagging.",
        "Running CLIP image and text encoders via CoreML packages keeps personal photo and screenshot indexing completely offline on Mac hardware.",
        "Unit-length normalization converts Euclidean angular distance into a single inner product suitable for fast SIMD scanning.",
    ),
    (
        "asymmetric query instruction prefixes in BGE retrieval models",
        "BGE embedding models improve asymmetric retrieval recall when short user queries are prefixed with 'Represent this sentence for searching relevant passages: ' while documents remain unprefixed.",
        "Storing query_prefix inside model_manifest.json ensures CLI search, HTTP server, and Python evaluation scripts apply identical asymmetric formatting.",
        "Symmetric paraphrase models such as paraphrase-multilingual-MiniLM-L12-v2 omit query prefixes and encode queries and passages identically.",
        "Verifying tokenization parity catches subtle special-token or prefix mismatches between Python converters and Rust tokenizers.",
    ),
    (
        "long-context stateful KV-cache embedding with Qwen3-Embedding-0.6B",
        "Stateful CoreML models export persistent KV-cache buffers that let autoregressive encoders like Qwen3-Embedding-0.6B process 8K-token contexts incrementally on Apple Silicon.",
        "Last-token pooling extracts the final summary representation from causal decoder embedding models, unlike bidirectional encoders that use CLS or mean pooling.",
        "For short code snippets and queries, compact 384-d BERT encoders run an order of magnitude faster than 0.6B-parameter causal models.",
        "Balancing memory footprint, latency, and multilingual recall lets developers pick the right model tier for 8 GB versus 16 GB+ Macs.",
    ),
    (
        "code chunking along function and block boundaries for semantic search",
        "Structure-aware source code chunkers split files along function, struct, and heading boundaries while recording exact start_line and end_line ranges for clickable editor jumps.",
        "Preserving overlapping context lines between adjacent chunks ensures helper definitions and docstrings stay attached to implementation bodies during embedding.",
        "Keeping chunk sizes roughly between 150 and 450 tokens aligns well with fixed sequence buckets 128, 256, and 512 without excessive truncation.",
        "Storing language tags alongside chunk text supports filtered semantic retrieval across Rust, Python, and Markdown files.",
    ),
    (
        "additive float16 attention mask bias to eliminate dynamic branching",
        "Representing padded tokens as an additive float16 mask_bias tensor of 0.0 for valid tokens and -1e4 for padding lets self-attention suppress padding with zero boolean indexing.",
        "CoreML compilers frequently fall back to CPU when encountering boolean mask indexing or dynamic Where ops, whereas additive bias compiles cleanly onto the ANE.",
        "Using -1e4 instead of -inf avoids NaN propagation in float16 softmax rows when numerical rounding occurs inside half-precision accelerators.",
        "In-place conversion from integer attention masks to 4D [B, 1, 1, S] mask_bias arrays happens in microseconds inside Rust.",
    ),
    (
        "Cargo workspace modular architecture for inference sidecars",
        "Splitting the repository into ane-coreml, ane-engine, ane-index, ane-server, and ane-cli crates enforces clean boundaries between FFI bindings, model orchestration, SQLite storage, and transport layers.",
        "Isolating unsafe Objective-C and Accelerate calls inside ane-coreml and ane-index keeps HTTP routing, MCP protocol handling, and CLI logic completely safe Rust.",
        "Release builds with thin LTO and crate-scoped unit tests shorten iteration cycles while keeping the final binary compact and fast to start.",
        "Feature flags let integrators compile telemetry-free builds without modifying downstream server or CLI code.",
    ),
    (
        "structured diagnostic doctor command for local AI developer tooling",
        "An automated doctor command checks chip architecture, unified memory, free disk space, E5RT cache integrity, GPU power telemetry availability, and per-model ANE op coverage.",
        "Emitting machine-readable JSON alongside human-readable PASS/WARN summaries makes hardware readiness verification easy to attach to GitHub issues and CI logs.",
        "Checking installed model manifests ensures deprecated or missing function names are caught before server startup fails.",
        "Bundling a one-command --suite h2h benchmark lets users verify ANE versus GPU versus CPU performance on their own Apple Silicon Mac.",
    ),
]

TRACK_A_DISTRACTORS: list[str] = [
    "PostgreSQL B-tree indexes accelerate equality and range predicates by maintaining balanced multi-way search trees over sorted tuple keys.",
    "Kafka consumer groups partition topic offsets across workers so horizontal scaling preserves per-key message ordering guarantees.",
    "TLS 1.3 reduces handshake latency to one round trip by combining key exchange and cipher suite negotiation inside the initial ClientHello.",
    "Kubernetes HorizontalPodAutoscaler polls metrics servers to adjust deployment replica counts based on CPU utilization or custom RPS targets.",
    "Raft consensus achieves fault tolerance by electing a single leader per term and replicating log entries to a majority quorum before commit.",
    "Redis Streams implement append-only log data structures supporting consumer groups, pending entry lists, and explicit message acknowledgment.",
    "HTTP/3 runs over QUIC UDP sockets to eliminate TCP head-of-line blocking across multiplexed browser asset requests.",
    "Garbage collection write barriers in JVM runtimes track cross-generational pointer mutations to keep young-gen pauses short.",
    "CSS Grid layout enables two-dimensional responsive page structures using explicit track sizing functions such as minmax and repeat.",
    "React Server Components render non-interactive UI trees on the server to ship smaller JavaScript bundles to browser clients.",
    "GraphQL resolvers batch nested database lookups using DataLoader caches to mitigate the classic N+1 query problem.",
    "Docker multi-stage builds separate heavy compiler toolchains from minimal runtime images to shrink container pull times.",
    "Git packfiles compress repository object history using delta encoding against neighboring blob and tree revisions.",
    "WebAssembly linear memory sandboxes untrusted guest modules inside a contiguous bounds-checked byte array.",
    "DNSSEC appends cryptographic RRSIG signatures to DNS resource records to prevent cache poisoning and response spoofing.",
    "Bloom filters provide space-efficient probabilistic set membership testing with tunable false-positive rates and zero false negatives.",
    "LSM-trees buffer random disk writes inside an in-memory memtable before flushing sorted SSTables and compacting them in the background.",
    "Consistent hashing rings map keys and storage nodes to hash intervals so node failures relocate only a fraction of cached keys.",
    "OAuth 2.0 PKCE protects public mobile and desktop apps against authorization code interception using ephemeral code verifiers.",
    "Prometheus scrape jobs collect time-series counter and histogram metrics from HTTP exporters over configurable polling intervals.",
    "SIMD AVX-512 registers process sixteen 32-bit floats per instruction on x86 server CPUs to speed up dense linear algebra.",
    "Brotli compression uses static dictionaries and context modeling to achieve smaller static web asset payloads than gzip.",
    "Zero-knowledge SNARK proofs let a prover convince a verifier that a computation executed validly without revealing private witness inputs.",
    "WebRTC ICE agents traverse NAT gateways using STUN reflexive addresses and TURN relay servers for peer-to-peer video calls.",
    "TypeScript discriminated unions enable exhaustive pattern matching across tagged API response variants at compile time.",
    "Nginx reverse proxies terminate TLS connections and distribute incoming HTTP traffic across upstream workers using least-connections routing.",
    "Terraform state files record mappings between declarative HCL resources and live cloud provider object identifiers.",
    "SQLite vacuum rebuilds database files cleanly to reclaim fragmented free pages after bulk row deletions.",
    "PySpark broadcast joins replicate small lookup tables to every executor node to avoid expensive cluster-wide shuffle phases.",
    "LLVM IR uses static single assignment form so optimizer passes analyze def-use chains directly without mutable variable aliasing.",
    "Linux io_uring uses shared submission and completion ring buffers to amortize syscall overhead for asynchronous disk and network I/O.",
    "POSIX epoll monitors large sets of non-blocking file descriptors with O(1) readiness notification delivery on Linux kernels.",
    "OpenTelemetry spans propagate traceparent headers across microservices so distributed latency waterfalls correlate cleanly.",
    "Protobuf varint encoding serializes small positive integers in fewer bytes than fixed-width 32-bit or 64-bit fields.",
    "CRDTs such as LWW-Element-Set allow offline-first collaborative editors to merge concurrent edits deterministically without central coordination.",
    "Stripe webhook signature verification validates HMAC-SHA256 headers against raw request bodies to block replay attacks.",
    "FFmpeg libx264 tunes GOP intervals and B-frame references to trade video encoding speed against bitrate efficiency.",
    "SVG vector paths scale crisply across Retina displays because browsers rasterize Bézier curves dynamically at viewport DPI.",
    "Tailwind utility classes compile unused selectors away during production builds to produce tiny deterministic stylesheets.",
    "Playwright automates headless Chromium browsers with auto-waiting locators to reduce flakiness in end-to-end UI regression tests.",
    "Clang AddressSanitizer instruments heap and stack allocations with shadow memory to catch out-of-bounds reads during fuzzing.",
    "SIMDUTF transcodes UTF-8, UTF-16, and UTF-32 byte streams at gigabytes per second using vectorized character validation masks.",
    "DuckDB executes columnar vectorized SQL analytics directly over local Parquet files without loading them into a server daemon.",
    "Arrow IPC format defines zero-copy columnar memory layouts shared efficiently across Python, Rust, and C++ data frames.",
    "S3 multipart uploads split multi-gigabyte backups into parallelizable parts with independent retries and ETags.",
    "Terraform provider plugins communicate with core CLI binaries over local gRPC sockets to isolate cloud SDK versions.",
    "PostgreSQL MVCC keeps historical tuple versions so concurrent SELECT queries read consistent snapshots without blocking writers.",
    "WireGuard establishes encrypted VPN tunnels with minimal code footprint using Noise protocol handshakes and ChaCha20-Poly1305.",
    "Bazel remote execution caches hermetic build action outputs keyed by input file digests across distributed CI runners.",
    "eBPF programs attach safely to Linux kernel tracepoints to collect low-overhead syscall and packet latency histograms.",
]

# ---------------------------------------------------------------------------
# Track B Data: 20 Chinese / Cross-Lingual IR queries x 100 curated passages
# ---------------------------------------------------------------------------
TRACK_B_TOPICS: list[tuple[str, str, str, str, str]] = [
    (
        "Apple Neural Engine 如何加速 4D Conv2d Transformer 推理",
        "将 Transformer 的线性投影层转换为 1x1 Conv2d 并使用 4D 张量布局，可以让 Apple Neural Engine 的 MAC 阵列高效执行 QKV 和 MLP 计算。",
        "Converting linear projections to 1x1 Conv2d over 4D tensors maps BERT and MiniLM layers cleanly onto Apple Neural Engine hardware.",
        "固定序列长度分桶有助于 CoreML 编译器提前融合算子，减少运行时的张量重排开销。",
        "MLComputePlan 可以审计每个算子在 ANE、GPU 和 CPU 上的真实放置比例。",
    ),
    (
        "无需 sudo 权限如何在 macOS 上监控 GPU 功耗",
        "通过 dlopen 动态加载 /usr/lib/libIOReport.dylib 并订阅 Energy Model 通道组，无需 root 权限即可读取 Apple Silicon 实时 GPU 功率。",
        "libIOReport.dylib reports hardware energy counters in joules, letting Rust tools compute average GPU watts zero-sudo.",
        "当后台向量索引仅消耗 0.01 W GPU 功耗时，笔记本可以保持安静并避免风扇噪声。",
        "如果当前系统缺少 IOReport 通道，采样器应优雅返回 None 而不是崩溃。",
    ),
    (
        "如何使用 mmap IVF-Flat 索引支持百万级代码片段检索",
        "ANEIVF01 二进制索引将聚簇中心和 float16 倒排列表按 64 字节对齐存储，通过 POSIX mmap 直接从磁盘按需映射以降低内存占用。",
        "A memory-mapped IVF-Flat index achieves sub-millisecond Recall@10 over one million 384-d vectors using Accelerate SIMD.",
        "通过 vImageConvert_Planar16FtoPlanarF 实时解压 float16 向量可以将磁盘索引体积减半。",
        "每当 SQLite 索引发生增删改时，自动删除旧的 .ivf 文件可以防止返回过期结果。",
    ),
    (
        "SQLite FTS5 BM25 混合检索性能优化",
        "在 FTS5 与 chunks 表 JOIN 之前先用子查询执行 ORDER BY rank ASC LIMIT K，可以将十万条数据的混合检索延迟缩短近一半。",
        "Wrapping FTS5 MATCH LIMIT inside a subquery avoids materializing all 100k matching rows before looking up chunk text.",
        "Reciprocal Rank Fusion 将 BM25 词法排名与稠密向量余弦相似度优雅融合。",
        "启用 WAL 模式和 busy_timeout 可以避免后台索引写入与前台搜索产生锁冲突。",
    ),
    (
        "foreground LLM contention protection with adaptive QoS throttling",
        "交互模式会将后台线程切换为 Utility QoS，并在 GPU 利用率超过 45% 或功耗超过 3W 时自动把批大小降到 1 并加入节流休眠。",
        "Adaptive throttling shrinks background batch size and adds pacing delays when NSProcessInfo thermalState rises or the GPU is busy.",
        "在统一内存架构上，未经节流的后台 GPU 任务会抢占显存带宽并拖慢本地大模型生成速度。",
        "/v1/stats 接口会暴露当前热状态和动态节流参数，方便观察争用控制效果。",
    ),
    (
        "RoBERTa 和 XLM-RoBERTa 位置编码偏移量如何处理",
        "与 BERT 从 0 开始不同，RoBERTa 和 XLM-RoBERTa 需要加上 pad_token_id + 1（通常为 2）作为位置编码偏移。",
        "Pre-slicing the position embedding table by pos_offset prevents torch.jit.trace errors during CoreML 4D conversion.",
        "在 model_manifest.json 中记录 pad_token_id 可以保证 Rust 与 Python 分词行为一致。",
        "多语言 MiniLM 模型使用注意力掩码加权平均池化，而不是第一个 CLS token。",
    ),
    (
        "如何防止 CoreML E5RT 审计缓存损坏导致 ANE 回退",
        "异常中断的审计任务会留下包含 weights 但缺少 analytics.mil 的 H16G.bundle 目录，导致模型推理全部回退并无法使用 ANE。",
        "Doctor diagnostics detect and remove poisoned E5RT audit bundles automatically to restore 99%+ ANE placement.",
        "使用内容寻址缓存可以避免相同模型在多次启动间重复编译。",
        "检查每个函数的 gpu_ops 是否为 0 是验证零 GPU 争用的关键步骤。",
    ),
    (
        "交叉编码器重排序与置信度门控融合机制",
        "Cross-encoder 重排序器会联合编码查询和候选文档，大幅提升模糊技术查询的 Top-5 精确率。",
        "Confidence-gated RRF prevents noisy reranker logits from demoting exact lexical matches when score variance is low.",
        "滑窗重排序可以将超过 512 token 的长代码文件切分为重叠片段分别打分。",
        "6 层 MiniLM-L6 重排序模型部署到 ANE 后，8 对并发打分仅需约 3.2 毫秒。",
    ),
    (
        "W8A16 量化和 FP16 模型在 Apple Silicon 上的选择",
        "W8A16 调色板量化把模型权重压缩至 8 比特并保留 FP16 激活值，磁盘占用减半，适合 8GB 内存受限的 Mac。",
        "On 16 GB+ Macs, FP16 4D CoreML bundles are recommended by default because they avoid dequantization overhead.",
        "对比 PyTorch FP32 基线的 nDCG@10 偏差可以确认量化没有破坏检索排序质量。",
        "多版本模型目录应明确标注适用内存档位和速度-体积权衡。",
    ),
    (
        "如何避免 PyTorch MPS 基准测试中的异步计时错误",
        "在 PyTorch MPS 上不调用 torch.mps.synchronize 会导致计时器只测到命令入队时间，甚至在长循环中挂起驱动。",
        "Always synchronize MPS before start and end timers and periodically inside stress loops to avoid command buffer pileups.",
        "MLX 基准测试同样需要在计时循环中调用 mx.eval 强制执行惰性计算图。",
        "使用独立虚拟环境子进程隔离 PyTorch 和 ONNX Runtime 可以避免依赖冲突。",
    ),
    (
        "MCP stdio JSON-RPC 服务如何接入编程助手",
        "MCP stdio 模式要求所有日志输出到 stderr，保证 stdout 只包含合法的 JSON-RPC 2.0 协议消息。",
        "Auto-install commands register ane-sidecar in Claude Code, Cursor, Codex, and Trae configs without clobbering existing servers.",
        "通过 MCP 提供本地混合检索工具，可以让编程助手完全离线查找函数定义和调用方。",
        "HTTP MCP 端点默认关闭，启用时必须提供 Bearer 令牌和显式工作区白名单。",
    ),
    (
        "incremental code indexing with BLAKE3 hashing and file watching",
        "文件监听器会对编辑器的连续保存事件进行防抖，再通过 BLAKE3 内容哈希跳过未改动文件。",
        "Atomic SQLite transactions clean up deleted files from files, chunks, and chunks_fts to eliminate stale search hits.",
        "忽略规则会自动跳过 target、node_modules 和虚拟环境等非源码目录。",
        "结合 mtime 与内容哈希可以在毫秒级内完成大型仓库的增量扫描。",
    ),
    (
        "OpenAI 兼容 /v1/embeddings 接口与动态批处理",
        "Axum HTTP 服务端内置有界批合并队列，将并发的单条文本请求汇聚成 b=8 的 ANE 批调用以提升吞吐量。",
        "Bounded coalescing balances low single-request latency with high batched throughput under concurrent client load.",
        "兼容 OpenAI 返回格式让现有 SDK 和插件无需修改代码即可切换到本地侧车。",
        "优雅退出逻辑会等待队列中的推理请求完成后再释放模型句柄。",
    ),
    (
        "中英文跨语言语义向量检索原理",
        "多语言 MiniLM 通过平行语料对比学习，将中文、英文及其他欧洲语言映射到统一的 384 维语义空间。",
        "Normalized multilingual embeddings enable Chinese queries to retrieve semantically matching English technical documentation.",
        "当用户向仅支持英文的 BGE 模型输入中文查询时，CLI 应给出友好提示建议使用多语言模型。",
        "评估跨语言检索必须同时覆盖中文查中文和中英互查两类测试集。",
    ),
    (
        "float16 加性注意力掩码如何消除动态分支",
        "将填充位置表示为 -1e4、有效位置表示为 0.0 的 float16 加性偏置矩阵，可以避免布尔索引导致的 CPU 回退。",
        "Additive mask_bias tensors allow CoreML to compile self-attention cleanly onto the Neural Engine without branching ops.",
        "在半精度硬件上使用 -1e4 代替负无穷可以防止 softmax 出现 NaN 溢出。",
        "Rust 端可以在微秒级原地填充 [B, 1, 1, S] 的掩码偏置缓冲。",
    ),
    (
        "如何复用 MLMultiArray 输入缓冲区降低单条推理延迟",
        "在多个预测之间复用预先分配的 MLMultiArray 对象，可以消除每次推理时的 Objective-C 分配与清零开销。",
        "In-place buffer writes shave nearly 0.1 ms off single-request ANE embedding latency on Apple M4.",
        "每个工作线程独立的分词与填充缓冲避免了热路径上的堆内存分配。",
        "预热 CoreML 预测池可以消除首批请求的图编译冷启动延迟。",
    ),
    (
        "使用 Apple Accelerate cblas_sgemv 加速精确向量搜索",
        "将 L2 归一化向量连续存放在行主序内存中并调用 cblas_sgemv，可在 2.3 毫秒内完成十万条 384 维内积计算。",
        "Contiguous matrix layout unlocks AMX/NEON SIMD bandwidth and outperforms nested scalar dot-product loops.",
        "结合部分选择算法取 Top-K 分数，可以避免每次查询对全部 N 个结果做完整排序。",
        "十万条以下规模保持精确检索即可获得极佳延迟和 100% 召回率。",
    ),
    (
        "固定分桶与动态填充在 Embedding 基准测试中的公平性",
        "用真实代码片段（150 至 450 token）进行多轮交替顺序测试，同时报告固定长度对照组和动态填充组结果，才能避免测试偏差。",
        "Alternating engine order across 15 rounds eliminates cold-cache and thermal drift bias in head-to-head comparisons.",
        "同时展示 P50、P95、P99 延迟和均值标准差，可以揭示系统调度的长尾抖动。",
        "记录准确的 token 长度分布让第三方能够复现实验并交叉核验结果。",
    ),
    (
        "多模态 CLIP 本地离线图片与文本搜索",
        "CLIP 双塔编码器将图片和自然语言查询投影到同一归一化向量空间，支持离线搜索截图与架构图。",
        "Cosine similarity between text prompt embeddings and stored image vectors powers zero-shot local media retrieval.",
        "将 CLIP 导出为 CoreML 模型后，个人相册和开发截图完全无需上传云端。",
        "单向量内积即可同时完成文本搜图和以图搜图排序。",
    ),
    (
        "纯 Rust 模块化架构与安全 FFI 封装原则",
        "将项目拆分为 ane-coreml、ane-engine、ane-index、ane-server 和 ane-cli 可以清晰隔离底层 FFI 与上层业务逻辑。",
        "Wrapping CoreFoundation pointers in Drop-guarded Rust types guarantees leak-free resource cleanup on errors.",
        "使用 --no-default-features 编译可以确保可选遥测库不会留下多余的动态链接符号。",
        "离线构建和固定版本快照让开发者在无网络环境下依然可以稳定测试。",
    ),
]

TRACK_B_DISTRACTORS: list[str] = [
    "PostgreSQL 的 B-tree 索引通过维护平衡多路搜索树加速等值和范围查询。",
    "Kafka 消费者组通过分区分配在水平扩展时保持单分区消息有序性。",
    "TLS 1.3 将密钥交换与密码套件协商合并在首轮握手中，降低网络往返延迟。",
    "Kubernetes HPA 根据 CPU 利用率或自定义指标自动扩缩容工作负载副本数。",
    "Raft 一致性协议通过领导者选举和多数派日志复制实现分布式容错。",
    "Redis Streams 提供只追加日志数据结构，支持消费者组和消息确认机制。",
    "HTTP/3 基于 QUIC UDP 协议消除多路复用场景下的 TCP 队头阻塞问题。",
    "JVM 垃圾回收写屏障跟踪跨代引用修改，缩短年轻代回收停顿时间。",
    "CSS Grid 布局利用 minmax 和 repeat 等函数实现灵活的二维响应式排版。",
    "React Server Components 在服务端渲染无交互组件树，减少浏览器 JS 体积。",
    "GraphQL 使用 DataLoader 批量合并嵌套查询，缓解经典的 N+1 数据库问题。",
    "Docker 多阶段构建将编译工具链与精简运行时镜像分离，显著缩小镜像体积。",
    "Git packfile 通过增量压缩历史对象有效减少本地仓库磁盘占用。",
    "WebAssembly 线性内存将模块隔离在受边界检查的连续字节数组中。",
    "DNSSEC 为域名解析记录添加密码学签名，防止缓存投毒和响应伪造。",
    "布隆过滤器以极小空间支持概率性成员判断，零假阴性但允许可控假阳性。",
    "LSM-tree 先将随机写缓存至内存表，再顺序刷盘生成 SSTable 并后台合并。",
    "一致性哈希环可在节点宕机时只迁移少量缓存键，降低集群抖动。",
    "OAuth 2.0 PKCE 使用临时校验码防止桌面端和移动端授权码拦截攻击。",
    "LLVM IR 采用静态单赋值形式，便于编译器优化阶段分析数据流依赖。",
]

# ---------------------------------------------------------------------------
# Track C Data: 20 real code queries targeting ane-sidecar/crates
# ---------------------------------------------------------------------------
TRACK_C_QUERIES: list[tuple[str, dict[str, int]]] = [
    (
        "CoreML MLComputePlan audit device placement ANE GPU CPU ops",
        {"ane-coreml/src/audit.rs": 2, "ane-cli/src/main.rs": 1},
    ),
    (
        "libIOReport dynamic dlopen Energy Model GPU power watts sampler",
        {"ane-coreml/src/power.rs": 2, "ane-coreml/src/telemetry.rs": 1},
    ),
    (
        "pthread_set_qos_class_self_np thermal state NSProcessInfo QoS",
        {"ane-coreml/src/qos.rs": 2, "ane-server/src/batcher.rs": 1},
    ),
    (
        "reusable MLMultiArray input buffer in-place write mask_bias float16",
        {"ane-coreml/src/tensor.rs": 2, "ane-coreml/src/lib.rs": 1},
    ),
    (
        "detect Apple Silicon chip brand generation memory unified profile",
        {"ane-coreml/src/chip.rs": 2, "ane-cli/src/main.rs": 1},
    ),
    (
        "stateful CoreML KV cache prediction Qwen3 long context embedding",
        {"ane-coreml/src/stateful.rs": 2, "ane-engine/src/stateful_embedder.rs": 1},
    ),
    (
        "model catalog pre-converted Hugging Face bundle pull sha256 verify",
        {"ane-engine/src/hub.rs": 2, "ane-engine/src/manifest.rs": 1},
    ),
    (
        "ModelManifest parse batch_functions query_prefix pad_token_id",
        {"ane-engine/src/manifest.rs": 2, "ane-engine/src/embedding.rs": 1},
    ),
    (
        "AneEmbedder encode_batch_fast bucket selection padding CLS mean pooling",
        {"ane-engine/src/embedding.rs": 2, "ane-engine/src/manifest.rs": 1},
    ),
    (
        "AneReranker cross encoder windowed scoring query document pairs",
        {"ane-engine/src/reranker.rs": 2, "ane-index/src/store.rs": 1},
    ),
    (
        "CLIP multimodal image and text embedding engine",
        {"ane-engine/src/vision.rs": 2, "ane-cli/src/main.rs": 1},
    ),
    (
        "ANEIVF01 mmap IVF-Flat k-means spherical index vImage float16 search",
        {"ane-index/src/ivf.rs": 2, "ane-index/src/store.rs": 1},
    ),
    (
        "SQLite FTS5 BM25 hybrid search cblas_sgemv reciprocal rank fusion",
        {"ane-index/src/store.rs": 2, "ane-index/src/ivf.rs": 1},
    ),
    (
        "source code file chunker start_line end_line language detection",
        {"ane-index/src/chunker.rs": 2, "ane-index/src/store.rs": 1},
    ),
    (
        "background file watcher debounce editor saves incremental reindex",
        {"ane-index/src/watcher.rs": 2, "ane-index/src/store.rs": 1},
    ),
    (
        "AdaptiveThrottle coalescing batcher max_batch pacing delay interactive",
        {"ane-server/src/batcher.rs": 2, "ane-server/src/openai.rs": 1},
    ),
    (
        "OpenAI compatible /v1/embeddings /v1/rerank /v1/stats HTTP routes",
        {"ane-server/src/openai.rs": 2, "ane-server/src/lib.rs": 1},
    ),
    (
        "MCP JSON-RPC 2.0 stdio server tool dispatch allowed roots",
        {"ane-server/src/mcp.rs": 2, "ane-server/src/lib.rs": 1},
    ),
    (
        "ane-sidecar CLI doctor bench h2h suite install-mcp subcommands",
        {"ane-cli/src/main.rs": 2, "ane-coreml/src/audit.rs": 1},
    ),
    (
        "GPU utilization telemetry IORegistry Accelerator performance statistics",
        {"ane-coreml/src/telemetry.rs": 2, "ane-coreml/src/power.rs": 1},
    ),
]


def build_track_a() -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    queries, qids, docs, dids = [], [], [], []
    qrels: dict[str, dict[str, int]] = {}
    for ti, (q, r2a, r2b, r1a, r1b) in enumerate(TRACK_A_TOPICS):
        qid = f"qa_{ti:02d}"
        qids.append(qid)
        queries.append(q)
        qrels[qid] = {}
        for label, text, grade in (
            ("r2a", r2a, 2),
            ("r2b", r2b, 2),
            ("r1a", r1a, 1),
            ("r1b", r1b, 1),
        ):
            did = f"da_{ti:02d}_{label}"
            dids.append(did)
            docs.append(text)
            qrels[qid][did] = grade
    for di, text in enumerate(TRACK_A_DISTRACTORS):
        dids.append(f"da_dist_{di:02d}")
        docs.append(text)
    assert len(queries) == 25 and len(docs) == 150
    return qids, queries, dids, docs, qrels


def build_track_b() -> tuple[list[str], list[str], list[str], list[str], dict[str, dict[str, int]]]:
    queries, qids, docs, dids = [], [], [], []
    qrels: dict[str, dict[str, int]] = {}
    for ti, (q, r2a, r2b, r1a, r1b) in enumerate(TRACK_B_TOPICS):
        qid = f"qb_{ti:02d}"
        qids.append(qid)
        queries.append(q)
        qrels[qid] = {}
        for label, text, grade in (
            ("r2a", r2a, 2),
            ("r2b", r2b, 2),
            ("r1a", r1a, 1),
            ("r1b", r1b, 1),
        ):
            did = f"db_{ti:02d}_{label}"
            dids.append(did)
            docs.append(text)
            qrels[qid][did] = grade
    for di, text in enumerate(TRACK_B_DISTRACTORS):
        dids.append(f"db_dist_{di:02d}")
        docs.append(text)
    assert len(queries) == 20 and len(docs) == 100
    return qids, queries, dids, docs, qrels


def aggregate_file_rankings(chunk_files: list[str], scores: np.ndarray) -> list[str]:
    best: dict[str, float] = {}
    for f, s in zip(chunk_files, scores):
        val = float(s)
        if f not in best or val > best[f]:
            best[f] = val
    return [f for f, _ in sorted(best.items(), key=lambda kv: kv[1], reverse=True)]


def run_rust_search(ws_dir: Path, query: str, no_rerank: bool) -> list[str]:
    cmd = [
        str(BIN),
        "search",
        query,
        "--path",
        str(ws_dir),
        "--top-k",
        "20",
        "--model",
        "bge-small-en-v1.5-ane4d",
        "--json",
    ]
    if no_rerank:
        cmd.append("--no-rerank")
    else:
        cmd.extend(["--rerank-model", "ms-marco-minilm-l6-ane4d"])
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    data = json.loads(out)
    seen: list[str] = []
    for hit in data.get("hits", []):
        fp = hit["file_path"]
        if fp not in seen:
            seen.append(fp)
    return seen


def encode_coreml_subprocess(
    texts_a: list[str],
    texts_b: list[str],
    mlpackage_path: Path,
    tok_dir: Path,
    pad_token_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CoreML bucketed encoding in a clean subprocess with no PyTorch imported."""
    with tempfile.TemporaryDirectory(prefix="ane_coreml_worker_") as td:
        in_json = Path(td) / "texts.json"
        out_npy = Path(td) / "embs.npy"
        in_json.write_text(json.dumps(texts_a + texts_b), encoding="utf-8")
        subprocess.check_call(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--coreml-worker",
                "--mlpackage",
                str(mlpackage_path),
                "--tok-dir",
                str(tok_dir),
                "--in-json",
                str(in_json),
                "--out-npy",
                str(out_npy),
                "--pad-id",
                str(pad_token_id),
            ]
        )
        all_vecs = np.load(str(out_npy))
    split = len(texts_a)
    return all_vecs[:split], all_vecs[split:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "results" / "retrieval_quality_m4.json",
    )
    parser.add_argument("--coreml-worker", action="store_true")
    parser.add_argument("--mlpackage", type=Path)
    parser.add_argument("--tok-dir", type=Path)
    parser.add_argument("--in-json", type=Path)
    parser.add_argument("--out-npy", type=Path)
    parser.add_argument("--pad-id", type=int, default=0)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.coreml_worker:
        from transformers import AutoTokenizer

        assert args.mlpackage and args.tok_dir and args.in_json and args.out_npy
        texts = json.loads(args.in_json.read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
        vecs = encode_coreml_bucketed(
            texts,
            args.mlpackage,
            tok,
            pad_token_id=args.pad_id,
        )
        np.save(str(args.out_npy), vecs)
        return

    import gc
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)

    # ------------------------------------------------------------------
    # Track A: English Technical IR (BAAI/bge-small-en-v1.5)
    # ------------------------------------------------------------------
    print("[Track A] English Technical IR (25 queries x 150 passages)...", flush=True)
    aqids, aqueries, adids, adocs, aqrels = build_track_a()
    aq_prefixed = [BGE_QUERY_PREFIX + q for q in aqueries]

    bge_tok = AutoTokenizer.from_pretrained(str(HF_BGE_DIR), local_files_only=True)
    bge_pt = AutoModel.from_pretrained(str(HF_BGE_DIR), local_files_only=True).eval()

    a_q_fp32 = encode_pytorch_fp32(aq_prefixed, bge_pt, bge_tok, pooling="cls")
    a_d_fp32 = encode_pytorch_fp32(adocs, bge_pt, bge_tok, pooling="cls")
    a_fp32_metrics = eval_rankings(rank_by_cosine(a_q_fp32, a_d_fp32, aqids, adids), aqrels, 10)
    a_fp32_ndcg = a_fp32_metrics["ndcg_at_10"]

    track_a_results: dict[str, Any] = {
        "pytorch_fp32": {
            **a_fp32_metrics,
            "delta_ndcg_at_10_vs_fp32": 0.0,
            "mean_cos_vs_fp32": 1.0,
            "min_cos_vs_fp32": 1.0,
        }
    }

    print(f"  pytorch_fp32         nDCG@10={a_fp32_metrics['ndcg_at_10']:.4f} (Δ=+0.0000) MRR@10={a_fp32_metrics['mrr_at_10']:.4f} R@10={a_fp32_metrics['recall_at_10']:.4f}", flush=True)
    for vname, mdir in (
        ("coreml_3d_fp16", MODELS_DIR / "bge-small-en-v1.5" / "model.mlpackage"),
        ("coreml_4d_fp16", MODELS_DIR / "bge-small-en-v1.5-ane4d" / "model.mlpackage"),
        ("coreml_w8a16_int8", MODELS_DIR / "bge-small-en-v1.5-int8" / "model.mlpackage"),
    ):
        q_v, d_v = encode_coreml_subprocess(aq_prefixed, adocs, mdir, HF_BGE_DIR, pad_token_id=0)
        met = eval_rankings(rank_by_cosine(q_v, d_v, aqids, adids), aqrels, 10)
        cos = cosine_stats(a_d_fp32, d_v)
        delta = round(met["ndcg_at_10"] - a_fp32_ndcg, 4)
        track_a_results[vname] = {
            **met,
            "delta_ndcg_at_10_vs_fp32": delta,
            **cos,
        }
        print(f"  {vname:<20} nDCG@10={met['ndcg_at_10']:.4f} (Δ={delta:+.4f}) MRR@10={met['mrr_at_10']:.4f} R@10={met['recall_at_10']:.4f} min_cos={cos['min_cos_vs_fp32']:.6f}", flush=True)

    # ------------------------------------------------------------------
    # Track B: Chinese / Cross-Lingual IR (paraphrase-multilingual-MiniLM-L12-v2)
    # ------------------------------------------------------------------
    print("[Track B] Chinese / Cross-Lingual IR (20 queries x 100 passages)...", flush=True)
    bqids, bqueries, bdids, bdocs, bqrels = build_track_b()

    multi_tok = AutoTokenizer.from_pretrained(str(HF_MULTI_DIR), local_files_only=True)
    multi_pt = AutoModel.from_pretrained(str(HF_MULTI_DIR), local_files_only=True).eval()

    b_q_fp32 = encode_pytorch_fp32(bqueries, multi_pt, multi_tok, pooling="mean")
    b_d_fp32 = encode_pytorch_fp32(bdocs, multi_pt, multi_tok, pooling="mean")
    b_fp32_metrics = eval_rankings(rank_by_cosine(b_q_fp32, b_d_fp32, bqids, bdids), bqrels, 10)
    b_fp32_ndcg = b_fp32_metrics["ndcg_at_10"]

    track_b_results: dict[str, Any] = {
        "pytorch_fp32": {
            **b_fp32_metrics,
            "delta_ndcg_at_10_vs_fp32": 0.0,
            "mean_cos_vs_fp32": 1.0,
            "min_cos_vs_fp32": 1.0,
        }
    }

    print(f"  pytorch_fp32         nDCG@10={b_fp32_metrics['ndcg_at_10']:.4f} (Δ=+0.0000) MRR@10={b_fp32_metrics['mrr_at_10']:.4f} R@10={b_fp32_metrics['recall_at_10']:.4f}", flush=True)
    multi_pad_id = multi_tok.pad_token_id or 0
    for vname, mdir in (
        ("coreml_3d_fp16", MODELS_DIR / "paraphrase-multilingual-minilm" / "model.mlpackage"),
        ("coreml_4d_fp16", MODELS_DIR / "paraphrase-multilingual-minilm-ane4d" / "model.mlpackage"),
    ):
        q_v, d_v = encode_coreml_subprocess(bqueries, bdocs, mdir, HF_MULTI_DIR, pad_token_id=multi_pad_id)
        met = eval_rankings(rank_by_cosine(q_v, d_v, bqids, bdids), bqrels, 10)
        cos = cosine_stats(b_d_fp32, d_v)
        delta = round(met["ndcg_at_10"] - b_fp32_ndcg, 4)
        track_b_results[vname] = {
            **met,
            "delta_ndcg_at_10_vs_fp32": delta,
            **cos,
        }
        print(f"  {vname:<20} nDCG@10={met['ndcg_at_10']:.4f} (Δ={delta:+.4f}) MRR@10={met['mrr_at_10']:.4f} R@10={met['recall_at_10']:.4f} min_cos={cos['min_cos_vs_fp32']:.6f}", flush=True)

    del multi_pt, multi_tok
    gc.collect()

    # ------------------------------------------------------------------
    # Track C: Real ane-sidecar/crates codebase retrieval (20 queries)
    # ------------------------------------------------------------------
    print("[Track C] Real ane-sidecar/crates retrieval (20 queries)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="ane_stage5_trackc_") as tmp_str:
        ws_dir = Path(tmp_str) / "crates"
        shutil.copytree(
            ROOT / "crates",
            ws_dir,
            ignore=shutil.ignore_patterns("tests", "examples", "target"),
        )

        print("  Indexing temp copy of crates/ with ane-sidecar...", flush=True)
        subprocess.check_call(
            [
                str(BIN),
                "index",
                str(ws_dir),
                "--model",
                "bge-small-en-v1.5-ane4d",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        db_path = ws_dir / ".ane-sidecar" / "index.db"
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute(
            "SELECT file_path, content FROM chunks ORDER BY id ASC"
        ).fetchall()
        conn.close()
        chunk_files = [r[0] for r in rows]
        chunk_texts = [r[1] for r in rows]
        unique_files = sorted(set(chunk_files))
        print(f"  Indexed {len(chunk_texts)} chunks across {len(unique_files)} files.", flush=True)

        cqids = [f"qc_{i:02d}" for i in range(len(TRACK_C_QUERIES))]
        cqueries = [q for q, _ in TRACK_C_QUERIES]
        cq_prefixed = [BGE_QUERY_PREFIX + q for q in cqueries]
        cqrels = {f"qc_{i:02d}": rels for i, (_, rels) in enumerate(TRACK_C_QUERIES)}

        # Dense FP32
        print("  Encoding dense PyTorch FP32...", flush=True)
        c_q_fp32 = encode_pytorch_fp32(cq_prefixed, bge_pt, bge_tok, pooling="cls")
        c_d_fp32 = encode_pytorch_fp32(chunk_texts, bge_pt, bge_tok, pooling="cls", batch_size=32)
        c_scores_fp32 = c_q_fp32 @ c_d_fp32.T
        rank_c_fp32 = {
            cqids[i]: aggregate_file_rankings(chunk_files, c_scores_fp32[i])
            for i in range(len(cqids))
        }
        met_c_fp32 = eval_rankings(rank_c_fp32, cqrels, 10)
        c_fp32_ndcg = met_c_fp32["ndcg_at_10"]

        # Dense 4D FP16 & INT8 (process-isolated from PyTorch)
        print("  Encoding dense CoreML 4D FP16 (subprocess)...", flush=True)
        c_q_4d, c_d_4d = encode_coreml_subprocess(
            cq_prefixed,
            chunk_texts,
            MODELS_DIR / "bge-small-en-v1.5-ane4d" / "model.mlpackage",
            HF_BGE_DIR,
            pad_token_id=0,
        )
        c_scores_4d = c_q_4d @ c_d_4d.T
        rank_c_4d = {
            cqids[i]: aggregate_file_rankings(chunk_files, c_scores_4d[i])
            for i in range(len(cqids))
        }
        met_c_4d = eval_rankings(rank_c_4d, cqrels, 10)

        print("  Encoding dense CoreML W8A16 INT8 (subprocess)...", flush=True)
        c_q_int8, c_d_int8 = encode_coreml_subprocess(
            cq_prefixed,
            chunk_texts,
            MODELS_DIR / "bge-small-en-v1.5-int8" / "model.mlpackage",
            HF_BGE_DIR,
            pad_token_id=0,
        )
        c_scores_int8 = c_q_int8 @ c_d_int8.T
        rank_c_int8 = {
            cqids[i]: aggregate_file_rankings(chunk_files, c_scores_int8[i])
            for i in range(len(cqids))
        }
        met_c_int8 = eval_rankings(rank_c_int8, cqrels, 10)

        # Dense FP32 top-50 + un-windowed PyTorch FP32 reranker
        print("  Running un-windowed PyTorch FP32 reranker (top-50 x 20 queries)...", flush=True)
        del bge_pt
        gc.collect()
        rr_tok = AutoTokenizer.from_pretrained(str(HF_RERANK_DIR), local_files_only=True)
        rr_pt = AutoModelForSequenceClassification.from_pretrained(str(HF_RERANK_DIR), local_files_only=True).eval()
        rank_c_rr_pt: dict[str, list[str]] = {}
        with torch.no_grad():
            for i, (qid, query) in enumerate(zip(cqids, cqueries)):
                top_idx = np.argsort(-c_scores_fp32[i])[:50]
                pairs_q = [query] * len(top_idx)
                pairs_d = [chunk_texts[int(j)] for j in top_idx]
                enc = rr_tok(
                    pairs_q,
                    pairs_d,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                logits = rr_pt(**enc).logits.squeeze(-1).cpu().numpy()
                top_files = [chunk_files[int(j)] for j in top_idx]
                rank_c_rr_pt[qid] = aggregate_file_rankings(top_files, logits)
        met_c_rr_pt = eval_rankings(rank_c_rr_pt, cqrels, 10)
        del rr_pt, rr_tok
        gc.collect()

        # Live Rust `ane-sidecar search --no-rerank` and full hybrid+rerank
        print("  Running live Rust ane-sidecar search (no-rerank & hybrid+4D-rerank)...", flush=True)
        rank_c_rust_no_rr = {
            cqids[i]: run_rust_search(ws_dir, cqueries[i], no_rerank=True)
            for i in range(len(cqids))
        }
        met_c_rust_no_rr = eval_rankings(rank_c_rust_no_rr, cqrels, 10)

        rank_c_rust_full = {
            cqids[i]: run_rust_search(ws_dir, cqueries[i], no_rerank=False)
            for i in range(len(cqids))
        }
        met_c_rust_full = eval_rankings(rank_c_rust_full, cqrels, 10)

        track_c_results = {
            "dense_pytorch_fp32": {
                **met_c_fp32,
                "delta_ndcg_at_10_vs_fp32": 0.0,
            },
            "dense_coreml_4d_fp16": {
                **met_c_4d,
                "delta_ndcg_at_10_vs_fp32": round(met_c_4d["ndcg_at_10"] - c_fp32_ndcg, 4),
                **cosine_stats(c_d_fp32, c_d_4d),
            },
            "dense_coreml_w8a16_int8": {
                **met_c_int8,
                "delta_ndcg_at_10_vs_fp32": round(met_c_int8["ndcg_at_10"] - c_fp32_ndcg, 4),
                **cosine_stats(c_d_fp32, c_d_int8),
            },
            "dense_fp32_plus_unwindowed_pt_fp32_rerank": {
                **met_c_rr_pt,
                "delta_ndcg_at_10_vs_fp32": round(met_c_rr_pt["ndcg_at_10"] - c_fp32_ndcg, 4),
            },
            "rust_live_search_no_rerank": {
                **met_c_rust_no_rr,
                "delta_ndcg_at_10_vs_fp32": round(met_c_rust_no_rr["ndcg_at_10"] - c_fp32_ndcg, 4),
            },
            "rust_live_search_hybrid_4d_rerank": {
                **met_c_rust_full,
                "delta_ndcg_at_10_vs_fp32": round(met_c_rust_full["ndcg_at_10"] - c_fp32_ndcg, 4),
            },
        }
        for k, v in track_c_results.items():
            print(f"  {k:<42} nDCG@10={v['ndcg_at_10']:.4f} (Δ={v['delta_ndcg_at_10_vs_fp32']:+.4f}) MRR@10={v['mrr_at_10']:.4f} R@10={v['recall_at_10']:.4f}", flush=True)

    # Check delta gate for quantized/4D variants vs FP32.
    gate_failures = []
    for track_name, res in (("track_a", track_a_results), ("track_b", track_b_results), ("track_c", track_c_results)):
        for vname, v in res.items():
            if vname.startswith("coreml_") or vname.startswith("dense_coreml_"):
                if abs(v["delta_ndcg_at_10_vs_fp32"]) > 0.01:
                    gate_failures.append(f"{track_name}.{vname}: ΔnDCG@10={v['delta_ndcg_at_10_vs_fp32']:+.4f}")

    chip = "unknown"
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass

    payload = {
        "benchmark": "stage5_retrieval_quality",
        "hardware": {
            "chip": chip,
            "macos_version": platform.mac_ver()[0] or platform.platform(),
        },
        "track_a_en_technical_ir": {
            "model": "BAAI/bge-small-en-v1.5",
            "queries": len(aqids),
            "passages": len(adids),
            "query_prefix": BGE_QUERY_PREFIX,
            "grading": "0/1/2",
            "results": track_a_results,
        },
        "track_b_zh_cross_lingual_ir": {
            "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "queries": len(bqids),
            "passages": len(bdids),
            "pooling": "mean",
            "grading": "0/1/2",
            "results": track_b_results,
        },
        "track_c_real_codebase_crates": {
            "queries": len(TRACK_C_QUERIES),
            "indexed_files": len(unique_files),
            "indexed_chunks": len(chunk_texts),
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "granularity": "file-level",
            "results": track_c_results,
        },
        "delta_ndcg_gate_0_01_failures": gate_failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}", flush=True)
    if gate_failures:
        print(f"WARNING: |ΔnDCG@10| > 0.01 for: {gate_failures}", flush=True)


if __name__ == "__main__":
    main()
