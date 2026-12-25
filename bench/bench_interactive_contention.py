#!/usr/bin/env python3
"""Reproducible Apple M4 foreground GPU contention benchmark for --interactive mode.

Measures PyTorch MPS FP16 2048x2048 matmul throughput across 3 alternating rounds:
  1. Solo GPU baseline (no sidecar traffic)
  2. + ane-sidecar serve (normal b=8 concurrent mode)
  3. + ane-sidecar serve --interactive (QoS Utility + GPU/thermal adaptive throttling)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

BIN = "./target/release/ane-sidecar"
SENTENCES = [
    "Apple Neural Engine accelerates on-device machine learning inference with low GPU contention.",
    "Continuous micro-batching coalesces concurrent embedding requests into static ANE shapes.",
    "Hybrid retrieval combines contiguous vector scans with SQLite FTS5 BM25 and RRF fusion.",
    "Foreground-safe interactive throttling adjusts batch sizes and pacing from live GPU telemetry.",
]


def _wait_ready(base_url: str, proc: subprocess.Popen[bytes], stderr_path: Path, timeout_s: float = 180.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early ({proc.returncode}): {stderr_path.read_text(errors='replace')}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"server timed out starting: {stderr_path.read_text(errors='replace')}")


def _post_embed(base_url: str, texts: list[str]) -> int:
    body = json.dumps({"input": texts, "model": "bge-small-en-v1.5-ane4d"}).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/embeddings",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15.0) as r:
        data = json.loads(r.read())
    return len(data["data"])


def _get_stats(base_url: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{base_url}/v1/stats", timeout=2.0) as r:
        return json.loads(r.read())


def _run_mps_window(duration_s: float, a: torch.Tensor, b: torch.Tensor) -> tuple[float, int]:
    # Warm up slightly before timing
    for _ in range(5):
        _ = torch.matmul(a, b)
    torch.mps.synchronize()
    flops_per_mm = 2.0 * (2048**3)
    iters = 0
    sync_every = 8
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < duration_s:
        _ = torch.matmul(a, b)
        iters += 1
        if iters % sync_every == 0:
            torch.mps.synchronize()
    torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    tflops = (iters * flops_per_mm) / (elapsed * 1e12)
    return tflops, iters


def _measure_with_sidecar(
    base_url: str | None,
    duration_s: float,
    a: torch.Tensor,
    b: torch.Tensor,
    clients: int = 8,
) -> dict[str, Any]:
    if base_url is None:
        tflops, iters = _run_mps_window(duration_s, a, b)
        return {"tflops": round(tflops, 4), "mps_iters": iters, "bg_emb_per_sec": 0.0, "stats": None}

    stop = threading.Event()
    total_items = 0
    lock = threading.Lock()
    errors = 0

    def worker(wid: int) -> None:
        nonlocal total_items, errors
        payload = [SENTENCES[(wid + j) % len(SENTENCES)] for j in range(4)]
        while not stop.is_set():
            try:
                n = _post_embed(base_url, payload)
                with lock:
                    total_items += n
            except Exception:
                with lock:
                    errors += 1
                time.sleep(0.01)

    t_bg0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        futs = [pool.submit(worker, i) for i in range(clients)]
        time.sleep(0.25)  # let background load stabilize
        tflops, iters = _run_mps_window(duration_s, a, b)
        stats_snap = _get_stats(base_url)
        stop.set()
        for f in futs:
            f.result()
    bg_elapsed = time.perf_counter() - t_bg0
    return {
        "tflops": round(tflops, 4),
        "mps_iters": iters,
        "bg_emb_per_sec": round(total_items / bg_elapsed, 2),
        "bg_errors": errors,
        "stats": {
            "thermal_state": stats_snap.get("thermal_state"),
            "gpu_util_pct": stats_snap.get("gpu", {}).get("device_util_pct"),
            "gpu_power_watts": stats_snap.get("gpu", {}).get("gpu_power_watts"),
            "batcher": stats_snap.get("batcher"),
        },
    }


def _start_server(port: int, extra_args: list[str], model: str) -> tuple[subprocess.Popen[bytes], Path]:
    stderr_f = tempfile.NamedTemporaryFile(mode="w+b", delete=False)
    stderr_path = Path(stderr_f.name)
    cmd = [BIN, "serve", "--host", "127.0.0.1", "--port", str(port), "--embed-model", model, "--rerank-model", ""] + extra_args
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=stderr_f)
    stderr_f.close()
    _wait_ready(f"http://127.0.0.1:{port}", proc, stderr_path)
    return proc, stderr_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--phase-secs", "--window-s", dest="window_s", type=float, default=4.0)
    parser.add_argument("--prewarm-secs", type=float, default=15.0)
    parser.add_argument("--model", default="bge-small-en-v1.5-ane4d")
    parser.add_argument("--out", default="bench/results/interactive_contention_m4.json")
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is not available")

    a = torch.randn((2048, 2048), device="mps", dtype=torch.float16)
    b = torch.randn((2048, 2048), device="mps", dtype=torch.float16)
    _run_mps_window(1.5, a, b)  # GPU warmup

    print("Starting normal and interactive servers...", flush=True)
    p_norm, err_norm = _start_server(18771, [], args.model)
    print("Normal server ready.", flush=True)
    p_inter, err_inter = _start_server(18772, ["--interactive", "--qos", "utility"], args.model)
    print("Interactive server ready.", flush=True)

    try:
        # Pre-warm chassis to steady-state thermal regime BEFORE Round 1.
        if args.prewarm_secs > 0:
            print(f"Pre-warming MPS GPU for {args.prewarm_secs:.1f}s to settle thermal state...", flush=True)
            prewarm_tflops, _ = _run_mps_window(args.prewarm_secs, a, b)
            print(f"Pre-warm done ({prewarm_tflops:.3f} TFLOPS).", flush=True)

        solo_runs: list[dict[str, Any]] = []
        norm_runs: list[dict[str, Any]] = []
        inter_runs: list[dict[str, Any]] = []

        for r in range(args.rounds):
            # Rotate order across rounds to cancel thermal drift bias.
            orders = [
                [("solo", None), ("normal", "http://127.0.0.1:18771"), ("interactive", "http://127.0.0.1:18772")],
                [("normal", "http://127.0.0.1:18771"), ("interactive", "http://127.0.0.1:18772"), ("solo", None)],
                [("interactive", "http://127.0.0.1:18772"), ("solo", None), ("normal", "http://127.0.0.1:18771")],
            ]
            order = orders[r % 3]
            for name, url in order:
                time.sleep(0.5)  # brief settle between phases
                res = _measure_with_sidecar(url, args.window_s, a, b)
                if name == "solo":
                    solo_runs.append(res)
                elif name == "normal":
                    norm_runs.append(res)
                else:
                    inter_runs.append(res)
                print(f"[round {r+1}/{args.rounds}] {name:<12} tflops={res['tflops']:.3f} bg={res['bg_emb_per_sec']:6.1f} emb/s thermal={res['stats']['thermal_state'] if res['stats'] else 'n/a'}", flush=True)
    finally:
        for p, ep in [(p_norm, err_norm), (p_inter, err_inter)]:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
            ep.unlink(missing_ok=True)

    def _dist(xs: list[float]) -> dict[str, float]:
        return {
            "median": round(statistics.median(xs), 4),
            "mean": round(statistics.mean(xs), 4),
            "stdev": round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0,
            "min": round(min(xs), 4),
            "max": round(max(xs), 4),
        }

    solo_vals = [x["tflops"] for x in solo_runs]
    norm_vals = [x["tflops"] for x in norm_runs]
    inter_vals = [x["tflops"] for x in inter_runs]
    norm_bgs = [x["bg_emb_per_sec"] for x in norm_runs]
    inter_bgs = [x["bg_emb_per_sec"] for x in inter_runs]

    solo_med = statistics.median(solo_vals)
    norm_med = statistics.median(norm_vals)
    inter_med = statistics.median(inter_vals)
    solo_mean = statistics.mean(solo_vals)
    norm_mean = statistics.mean(norm_vals)
    inter_mean = statistics.mean(inter_vals)

    norm_bg_med = statistics.median(norm_bgs)
    inter_bg_med = statistics.median(inter_bgs)

    # Paired per-round slowdown vs same-round solo baseline.
    norm_paired = [((n - s) / s) * 100.0 for n, s in zip(norm_vals, solo_vals)]
    inter_paired = [((i - s) / s) * 100.0 for i, s in zip(inter_vals, solo_vals)]

    norm_delta_pct = ((norm_med - solo_med) / solo_med) * 100.0
    inter_delta_pct = ((inter_med - solo_med) / solo_med) * 100.0

    report = {
        "benchmark": "Apple M4 warm-chassis foreground PyTorch MPS FP16 2048x2048 matmul contention",
        "mechanism_note": "GPU-load-triggered adaptive rate limiter: when GPU util >= 45% (or power >= 3.0 W or thermal >= Fair), clamps max_batch=1 and adds 5.0 ms pacing (~166 emb/s cap) with ScopedThreadQos(Utility) restored on drop.",
        "model": args.model,
        "rounds": args.rounds,
        "prewarm_secs": args.prewarm_secs,
        "window_secs": args.window_s,
        "solo": {
            "median_tflops": round(solo_med, 4),
            "tflops_stats": _dist(solo_vals),
            "runs": solo_runs,
        },
        "normal": {
            "median_tflops": round(norm_med, 4),
            "mean_tflops": round(norm_mean, 4),
            "tflops_stats": _dist(norm_vals),
            "slowdown_pct": round(norm_delta_pct, 2),
            "mean_slowdown_pct": round(((norm_mean - solo_mean) / solo_mean) * 100.0, 2),
            "paired_slowdown_pct_stats": _dist(norm_paired),
            "median_bg_emb_per_sec": round(norm_bg_med, 2),
            "bg_emb_stats": _dist(norm_bgs),
            "runs": norm_runs,
        },
        "interactive": {
            "median_tflops": round(inter_med, 4),
            "mean_tflops": round(inter_mean, 4),
            "tflops_stats": _dist(inter_vals),
            "slowdown_pct": round(inter_delta_pct, 2),
            "mean_slowdown_pct": round(((inter_mean - solo_mean) / solo_mean) * 100.0, 2),
            "paired_slowdown_pct_stats": _dist(inter_paired),
            "median_bg_emb_per_sec": round(inter_bg_med, 2),
            "bg_emb_stats": _dist(inter_bgs),
            "runs": inter_runs,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSUMMARY (n={args.rounds}, prewarm={args.prewarm_secs:.0f}s): "
        f"solo med={solo_med:.3f} (mean={solo_mean:.3f} ± {report['solo']['tflops_stats']['stdev']:.3f}) | "
        f"normal med={norm_med:.3f} ({norm_delta_pct:+.2f}%, paired mean={report['normal']['paired_slowdown_pct_stats']['mean']:+.2f}%, bg med={norm_bg_med:.1f} emb/s) | "
        f"interactive med={inter_med:.3f} ({inter_delta_pct:+.2f}%, paired mean={report['interactive']['paired_slowdown_pct_stats']['mean']:+.2f}%, bg med={inter_bg_med:.1f} emb/s)"
    )
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
