#!/usr/bin/env python3
"""Evaluate Chinese retrieval quality on the Track B query/passage benchmark via live Rust HTTP server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

from bench_retrieval_quality import (  # noqa: E402
    build_track_b,
    eval_rankings,
    rank_by_cosine,
)

CLI_BIN = REPO_ROOT / "target" / "release" / "ane-sidecar"
OUT_PATH = REPO_ROOT / "bench" / "results" / "zh_retrieval_m4.json"
BENCH_PORT = 18768


def _wait_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 90.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Server exited early with code {rc}: {err.strip()}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def _post_json(url: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _embed_via_http(base_url: str, model: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        payload = _post_json(f"{base_url}/v1/embeddings", {"model": model, "input": chunk})
        for item in sorted(payload["data"], key=lambda x: x["index"]):
            vectors.append(item["embedding"])
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


def _rerank_via_http(base_url: str, model: str, query: str, docs: list[str]) -> list[int]:
    payload = _post_json(
        f"{base_url}/v1/rerank",
        {"model": model, "query": query, "documents": docs},
    )
    return [int(r["index"]) for r in payload["results"]]


def _read_query_prefix(model_name: str) -> str:
    manifest_path = Path.home() / ".ane-sidecar" / "models" / model_name / "model_manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        prefix = data.get("query_prefix")
        if isinstance(prefix, str):
            return prefix
    return ""


def _evaluate_dense_and_rerank(
    embed_model: str,
    rerank_model: str | None,
    qids: list[str],
    qtexts: list[str],
    dids: list[str],
    dtexts: list[str],
    qrels: dict[str, dict[str, int]],
    top_k_rerank: int = 20,
) -> dict[str, Any]:
    prefix = _read_query_prefix(embed_model)
    q_inputs = [f"{prefix}{q}" if prefix else q for q in qtexts]

    base_url = f"http://127.0.0.1:{BENCH_PORT}"
    args = [
        str(CLI_BIN),
        "serve",
        "--embed-model",
        embed_model,
        "--rerank-model",
        rerank_model or "",
        "--host",
        "127.0.0.1",
        "--port",
        str(BENCH_PORT),
    ]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        _wait_ready(base_url, proc)
        t0 = time.perf_counter()
        q_embs = _embed_via_http(base_url, embed_model, q_inputs)
        d_embs = _embed_via_http(base_url, embed_model, dtexts)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        dense_rankings = rank_by_cosine(q_embs, d_embs, qids, dids)
        dense_metrics = eval_rankings(dense_rankings, qrels, k=10)

        out: dict[str, Any] = {
            "embed_model": embed_model,
            "query_prefix_used": bool(prefix),
            "embed_total_ms": round(embed_ms, 1),
            "dense": dense_metrics,
        }

        if rerank_model is not None:
            id_to_text = dict(zip(dids, dtexts))
            reranked: dict[str, list[str]] = {}
            t1 = time.perf_counter()
            for qid, qtext in zip(qids, qtexts):
                cands = dense_rankings[qid][:top_k_rerank]
                cand_texts = [id_to_text[cid] for cid in cands]
                order = _rerank_via_http(base_url, rerank_model, qtext, cand_texts)
                reranked[qid] = [cands[idx] for idx in order] + dense_rankings[qid][top_k_rerank:]
            rerank_ms = (time.perf_counter() - t1) * 1000.0
            out["rerank_model"] = rerank_model
            out["rerank_top_k"] = top_k_rerank
            out["rerank_total_ms"] = round(rerank_ms, 1)
            out["with_rerank"] = eval_rankings(reranked, qrels, k=10)

        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def main() -> int:
    if not CLI_BIN.is_file():
        raise FileNotFoundError(f"Release binary not found at {CLI_BIN}")

    qids, qtexts, dids, dtexts, qrels = build_track_b()
    print(f"Track B dataset: {len(qids)} queries x {len(dids)} passages")

    models_dir = Path.home() / ".ane-sidecar" / "models"
    results: list[dict[str, Any]] = []

    configs: list[tuple[str, str | None]] = [
        ("paraphrase-multilingual-minilm-ane4d", None),
        ("bge-small-zh-v1.5-ane4d", "bge-reranker-base-ane4d"),
        ("qwen3-embedding-0.6b-int8", "bge-reranker-base-ane4d"),
    ]

    for embed_model, rerank_model in configs:
        if not (models_dir / embed_model / "model_manifest.json").is_file():
            print(f"Skipping missing embed model: {embed_model}")
            continue
        rr = (
            rerank_model
            if (rerank_model and (models_dir / rerank_model / "model_manifest.json").is_file())
            else None
        )
        print(f"Evaluating {embed_model}" + (f" + {rr}" if rr else "") + " ...")
        res = _evaluate_dense_and_rerank(
            embed_model=embed_model,
            rerank_model=rr,
            qids=qids,
            qtexts=qtexts,
            dids=dids,
            dtexts=dtexts,
            qrels=qrels,
            top_k_rerank=20,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        results.append(res)

    report = {
        "benchmark": "track_b_zh_en_retrieval_live_rust_ane",
        "note": "Internal Track B regression suite (20 queries x 100 passages); NOT public C-MTEB/BEIR.",
        "machine": "Apple M4 (16 GB)",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "num_queries": len(qids),
        "num_passages": len(dids),
        "results": results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=OUT_PATH.parent) as tmp:
        json.dump(report, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(OUT_PATH)
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
