#!/usr/bin/env python3
"""Benchmark StatefulAneEmbedder short-text fast-path routing on Apple M4 via HTTP /v1/embeddings."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "target" / "release" / "ane-sidecar"
OUT_PATH = REPO_ROOT / "bench" / "results" / "stateful_router_m4.json"

STATEFUL_MODEL = "qwen3-embedding-0.6b-8k-fp16"
SHORT_MODEL = "qwen3-embedding-0.6b-int8"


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
            time.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def _post_embed(base_url: str, text: str) -> tuple[list[float], int, float]:
    body = json.dumps({"model": STATEFUL_MODEL, "input": text}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/embeddings",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    emb = payload["data"][0]["embedding"]
    tokens = int(payload.get("usage", {}).get("prompt_tokens", 0))
    return emb, tokens, elapsed_ms


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 0 else 0.0


def _run_mode(port: int, disable_router: bool, cases: list[tuple[str, str]], runs: int = 5) -> dict[str, dict[str, Any]]:
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    if disable_router:
        env["ANE_SIDECAR_DISABLE_SHORT_ROUTER"] = "1"
    else:
        env.pop("ANE_SIDECAR_DISABLE_SHORT_ROUTER", None)

    proc = subprocess.Popen(
        [
            str(CLI_BIN),
            "serve",
            "--embed-model",
            STATEFUL_MODEL,
            "--rerank-model",
            "",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(base_url, proc, timeout_s=90.0)
        results: dict[str, dict[str, Any]] = {}
        for label, text in cases:
            # 1 warmup call
            emb, tokens, _ = _post_embed(base_url, text)
            lats: list[float] = []
            for _ in range(runs):
                emb, tokens, ms = _post_embed(base_url, text)
                lats.append(ms)
            med = float(np.median(lats))
            results[label] = {
                "tokens": tokens,
                "median_ms": round(med, 2),
                "min_ms": round(float(np.min(lats)), 2),
                "max_ms": round(float(np.max(lats)), 2),
                "runs_ms": [round(x, 2) for x in lats],
                "embedding": emb,
            }
            mode_tag = "stateful_only" if disable_router else "auto_routed"
            print(f"  [{mode_tag}] {label:10s} tokens={tokens:4d} median={med:7.2f} ms (min={min(lats):.2f}, max={max(lats):.2f})")
        return results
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

    cases = [
        ("tok_9", "Apple Neural Engine local embedding sidecar benchmark."),
        ("tok_100", ("CoreML MLState enables streaming long documents with bounded KV-cache memory overhead. " * 7).strip()),
        ("tok_500", ("pub struct IndexStore { conn: Mutex<Connection>, ivf: Mutex<Option<MmapIvfIndex>> }\n" * 22).strip()),
        ("tok_900", ("FlashDecoding splits attention key-value caches into fixed blocks and merges softmax outputs with logsumexp weights. " * 42).strip()),
        ("tok_2048", ("In local code search, hybrid retrieval combines filtered BM25 lexical matching with dense vector similarity and cross-encoder reranking. " * 86).strip()),
    ]

    print("Running pure stateful baseline (ANE_SIDECAR_DISABLE_SHORT_ROUTER=1)...")
    base = _run_mode(18766, True, cases, runs=5)
    print("Running auto-routed mode (short-text router enabled)...")
    routed = _run_mode(18767, False, cases, runs=5)

    rows: list[dict[str, Any]] = []
    for label, _ in cases:
        b = base[label]
        r = routed[label]
        cos = _cosine(b["embedding"], r["embedding"])
        speedup = b["median_ms"] / r["median_ms"] if r["median_ms"] > 0 else 0.0
        rows.append(
            {
                "case": label,
                "tokens": r["tokens"],
                "route": "short_static_int8" if r["tokens"] <= 1024 else "stateful_8k_fp16",
                "stateful_only_median_ms": b["median_ms"],
                "stateful_only_runs_ms": b["runs_ms"],
                "routed_median_ms": r["median_ms"],
                "routed_runs_ms": r["runs_ms"],
                "speedup": round(speedup, 2),
                "cosine_sim": round(cos, 6),
            }
        )
        print(
            f"  PAIR {label:10s} tok={r['tokens']:4d}  "
            f"base={b['median_ms']:7.2f} ms  routed={r['median_ms']:7.2f} ms  "
            f"speedup={speedup:6.2f}x  cos={cos:.6f}"
        )

    report = {
        "benchmark": "stateful_short_text_router_http_m4",
        "stateful_model": STATEFUL_MODEL,
        "short_router_model": SHORT_MODEL,
        "short_router_max_tokens": 1024,
        "machine": "Apple M4 (16 GB)",
        "runs_per_case": 5,
        "warmup_per_case": 1,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results": rows,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=OUT_PATH.parent) as tmp:
        json.dump(report, tmp, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    tmp_path.replace(OUT_PATH)
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
