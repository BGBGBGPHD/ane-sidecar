#!/usr/bin/env python3
"""Data-backed A/B benchmark for chunker size tiers on real ane-sidecar/crates.

Tests three tiers:
  - 1400 (soft_min=900, max=1400): current baseline (many chunks hit s=512)
  - 820  (soft_min=600, max=820) : balanced s=256 target
  - 460  (soft_min=360, max=460) : aggressive s=128 target

For each tier measures:
  - Total `ane-sidecar index` wall-clock time & 3-stage timings (read_chunk/embed/sqlite_commit)
  - Chunk count, DB size MB, estimated f32 cache MB
  - Token length distribution (p50, p95, %<=128, %<=256, %>256)
  - Track C 20-query file-level nDCG@10, MRR@10, Recall@10 (no-rerank & hybrid+4D rerank)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from bench_retrieval_quality import (  # noqa: E402
    BIN,
    HF_BGE_DIR,
    TRACK_C_QUERIES,
    eval_rankings,
    run_rust_search,
)

TIERS: list[tuple[str, int, int]] = [
    ("baseline_1400", 900, 1400),
    ("balanced_820", 600, 820),
    ("aggressive_460", 360, 460),
]


def parse_stage_timings(stderr_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("read_chunk_ms", "embed_ms", "sqlite_commit_ms", "total_ms"):
        m = re.search(rf"{key}=([0-9.]+)", stderr_text)
        if m:
            out[key] = float(m.group(1))
    return out


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = round((p / 100.0) * (len(s) - 1))
    return float(s[max(0, min(len(s) - 1, idx))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "bench" / "results" / "chunker_ab_m4.json")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(HF_BGE_DIR), local_files_only=True)
    cqids = [f"qc_{i:02d}" for i in range(len(TRACK_C_QUERIES))]
    cqueries = [q for q, _ in TRACK_C_QUERIES]
    cqrels = {f"qc_{i:02d}": rels for i, (_, rels) in enumerate(TRACK_C_QUERIES)}

    results: list[dict[str, Any]] = []
    for name, soft_min, max_c in TIERS:
        print(f"\n=== Tier: {name} (soft_min={soft_min}, max={max_c}) ===", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"ane_chunk_ab_{name}_") as td:
            ws = Path(td) / "crates"
            shutil.copytree(
                ROOT / "crates",
                ws,
                ignore=shutil.ignore_patterns("tests", "examples", "target"),
            )
            env = {
                **os.environ,
                "ANE_SIDECAR_CHUNK_SOFT_MIN_CHARS": str(soft_min),
                "ANE_SIDECAR_CHUNK_MAX_CHARS": str(max_c),
                "RUST_LOG": "info",
            }
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(BIN), "index", str(ws), "--model", "bge-small-en-v1.5-ane4d"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                check=True,
            )
            wall_s = time.perf_counter() - t0
            stage_ms = parse_stage_timings(proc.stderr + "\n" + proc.stdout)

            db_path = ws / ".ane-sidecar" / "index.db"
            wal_path = ws / ".ane-sidecar" / "index.db-wal"
            db_bytes = (db_path.stat().st_size if db_path.exists() else 0) + (
                wal_path.stat().st_size if wal_path.exists() else 0
            )
            conn = sqlite3.connect(str(db_path))
            texts = [r[0] for r in conn.execute("SELECT content FROM chunks ORDER BY id ASC").fetchall()]
            conn.close()

            enc = tok(texts, padding=False, truncation=True, max_length=512)
            lens = [len(x) for x in enc["input_ids"]]
            n_chunks = len(lens)
            pct_128 = round(100.0 * sum(1 for l in lens if l <= 128) / max(n_chunks, 1), 1)
            pct_256 = round(100.0 * sum(1 for l in lens if l <= 256) / max(n_chunks, 1), 1)
            pct_gt256 = round(100.0 * sum(1 for l in lens if l > 256) / max(n_chunks, 1), 1)

            print(
                f"  chunks={n_chunks} db={db_bytes/(1024*1024):.2f}MB wall={wall_s:.2f}s "
                f"stages={stage_ms} tok_p50={percentile(lens, 50):.0f} tok_p95={percentile(lens, 95):.0f} "
                f"<=128:{pct_128}% <=256:{pct_256}% >256:{pct_gt256}%",
                flush=True,
            )

            rank_no_rr = {cqids[i]: run_rust_search(ws, cqueries[i], no_rerank=True) for i in range(len(cqids))}
            met_no_rr = eval_rankings(rank_no_rr, cqrels, 10)
            rank_full = {cqids[i]: run_rust_search(ws, cqueries[i], no_rerank=False) for i in range(len(cqids))}
            met_full = eval_rankings(rank_full, cqrels, 10)

            print(
                f"  no_rerank: nDCG@10={met_no_rr['ndcg_at_10']:.4f} MRR@10={met_no_rr['mrr_at_10']:.4f} R@10={met_no_rr['recall_at_10']:.4f}",
                flush=True,
            )
            print(
                f"  hybrid+4d: nDCG@10={met_full['ndcg_at_10']:.4f} MRR@10={met_full['mrr_at_10']:.4f} R@10={met_full['recall_at_10']:.4f}",
                flush=True,
            )

            results.append(
                {
                    "tier": name,
                    "soft_min_chars": soft_min,
                    "max_chars": max_c,
                    "chunks": n_chunks,
                    "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                    "est_f32_cache_mb": round(n_chunks * 384 * 4 / (1024 * 1024), 2),
                    "index_wall_secs": round(wall_s, 2),
                    "chunks_per_sec_wall": round(n_chunks / wall_s, 1) if wall_s > 0 else 0.0,
                    "stage_timings_ms": stage_ms,
                    "token_len_p50": percentile(lens, 50),
                    "token_len_p95": percentile(lens, 95),
                    "token_len_max": max(lens) if lens else 0,
                    "pct_le_128": pct_128,
                    "pct_le_256": pct_256,
                    "pct_gt_256": pct_gt256,
                    "track_c_no_rerank": met_no_rr,
                    "track_c_hybrid_4d_rerank": met_full,
                }
            )

    payload = {
        "benchmark": "chunker_size_ab_real_crates",
        "corpus": "ane-sidecar/crates (32 .rs files, tests/examples excluded)",
        "embed_model": "bge-small-en-v1.5-ane4d",
        "rerank_model": "ms-marco-minilm-l6-ane4d",
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
