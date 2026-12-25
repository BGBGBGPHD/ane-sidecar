#!/usr/bin/env python3
"""Upgraded Apple M4 hardware benchmark suite for ane-sidecar (v0.2).

Suites:
  1. MLComputePlan audits & artifact sizes for every installed model
     (`bge-small-en-v1.5`, `bge-small-en-v1.5-int8`, `ms-marco-minilm-l6`,
     `paraphrase-multilingual-minilm` — skipping absent models).
  2. Optimization progression ladder (`bge-small-en-v1.5`, `seq_len=128`):
     gpu (b=1, w=1) -> cpu (b=1, w=1) -> ane (b=1, w=1) -> ane (b=8, w=1)
     -> ane (b=16, w=1) -> ane (b=8, w=2) -> ane (b=16, w=2).
  3. FP16 vs W8A16 INT8 comparison (`bge-small-en-v1.5` vs `bge-small-en-v1.5-int8`):
     model package disk size (MB), b=1, b=8, b=8 w=2, GPU Watts.
  4. Reranker batching (`ms-marco-minilm-l6`, `seq_len=128`):
     gpu b=1, cpu b=1, ane b=1 w=1, ane b=8 w=1, ane b=8 w=2.
  5. Multilingual (`paraphrase-multilingual-minilm`, `seq_len=128`):
     gpu b=1, ane b=1 w=1, ane b=8 w=1 (if installed).
  6. ANE bucket sweep (`64, 128, 256, 512`) for `bge-small-en-v1.5` and
     `ms-marco-minilm-l6`.
  7. Concurrent Metal GPU contention (PyTorch MPS FP16 2048x2048 matmul, 10s window):
     Solo baseline, +Sidecar GPU (seq=256, b=1), +Sidecar ANE FP16 (seq=256, b=1),
     +Sidecar ANE INT8 (seq=256, b=1, if installed),
     +Sidecar ANE Batched (seq=128, b=8, if exported).

Writes raw measured results to `bench/results/m4_benchmark.json`.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "ane-sidecar"
OUT_JSON = ROOT / "bench" / "results" / "m4_benchmark.json"

ALL_AUDIT_MODELS = [
    "bge-small-en-v1.5",
    "bge-small-en-v1.5-int8",
    "ms-marco-minilm-l6",
    "paraphrase-multilingual-minilm",
]

DEFAULT_BUCKETS = [64, 128, 256, 512]


def get_models_dir() -> Path:
    custom = os.environ.get("ANE_SIDECAR_MODEL_DIR", "").strip()
    if custom:
        return Path(custom).expanduser()
    return Path.home() / ".ane-sidecar" / "models"


def run_cmd(args: list[str], timeout: int = 240) -> str:
    proc = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.stdout


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_file() and not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


def parse_exported_shapes(manifest: dict[str, Any]) -> set[tuple[int, int]]:
    """Parse available `(batch_size, seq_len)` pairs matching `ane-engine` precedence."""
    shapes: set[tuple[int, int]] = set()
    batch_fns = manifest.get("batch_functions")
    fn_names = manifest.get("function_names")
    raw_buckets = manifest.get("buckets") or []

    if isinstance(batch_fns, dict) and batch_fns:
        for key, fn in batch_fns.items():
            if not isinstance(key, str) or not isinstance(fn, str) or not fn.strip():
                continue
            parts = key.strip().lower().split("x", 1)
            if len(parts) != 2:
                continue
            try:
                b, s = int(parts[0].strip()), int(parts[1].strip())
            except ValueError:
                continue
            if b > 0 and s > 0:
                shapes.add((b, s))

    if isinstance(fn_names, dict) and fn_names:
        for key, fn in fn_names.items():
            if not isinstance(fn, str) or not fn.strip():
                continue
            try:
                s = int(str(key).strip())
            except ValueError:
                continue
            if s > 0:
                shapes.add((1, s))

    if not shapes and isinstance(raw_buckets, list):
        for item in raw_buckets:
            try:
                s = int(item)
            except (TypeError, ValueError):
                continue
            if s > 0:
                shapes.add((1, s))

    return shapes


def discover_model(name: str) -> dict[str, Any] | None:
    model_dir = get_models_dir() / name
    if not model_dir.is_dir():
        return None
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.is_file():
        manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception as exc:
        print(f"  [WARN] Failed to parse manifest for {name}: {exc}", flush=True)
        return None

    model_file = manifest.get("model_file")
    if not isinstance(model_file, str) or not model_file.strip():
        return None
    artifact_path = model_dir / model_file
    if not artifact_path.exists():
        print(f"  [WARN] Missing model artifact {artifact_path} for {name}; skipping", flush=True)
        return None

    shapes = parse_exported_shapes(manifest)
    size_bytes = dir_size_bytes(artifact_path)
    sorted_shapes = sorted(shapes, key=lambda pair: (pair[1], pair[0]))
    batch_sizes = sorted({b for b, _s in shapes})
    buckets = sorted({s for _b, s in shapes})

    return {
        "name": name,
        "manifest_name": manifest.get("name", name),
        "dir": str(model_dir),
        "manifest_path": str(manifest_path),
        "model_file": model_file,
        "model_size_bytes": size_bytes,
        "model_size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
        "buckets": buckets,
        "batch_sizes": batch_sizes,
        "exported_shapes": shapes,
        "exported_shape_keys": [f"{b}x{s}" for b, s in sorted_shapes],
        "has_batch_functions": bool(manifest.get("batch_functions")),
    }


def model_public_meta(info: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": info["name"],
        "manifest_name": info["manifest_name"],
        "dir": info["dir"],
        "manifest_path": info["manifest_path"],
        "model_file": info["model_file"],
        "model_size_bytes": info["model_size_bytes"],
        "model_size_mb": info["model_size_mb"],
        "buckets": info["buckets"],
        "batch_sizes": info["batch_sizes"],
        "exported_shapes": info["exported_shape_keys"],
        "has_batch_functions": info["has_batch_functions"],
    }


def has_shape(info: dict[str, Any] | None, batch_size: int, seq_len: int) -> bool:
    if info is None:
        return False
    return (batch_size, seq_len) in info["exported_shapes"]


def get_system_info() -> dict[str, Any]:
    def sysctl(name: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True).strip()
        except Exception:
            return "unknown"

    sw: dict[str, str] = {}
    try:
        out = subprocess.check_output(["sw_vers"], text=True)
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                sw[k.strip()] = v.strip()
    except Exception:
        pass

    mem_bytes = 0
    try:
        mem_bytes = int(sysctl("hw.memsize"))
    except ValueError:
        pass

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "arch": platform.machine(),
        "memory_gb": round(mem_bytes / (1024**3), 1) if mem_bytes else None,
        "os_name": sw.get("ProductName", "macOS"),
        "os_version": sw.get("ProductVersion", "unknown"),
        "os_build": sw.get("BuildVersion", "unknown"),
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "models_dir": str(get_models_dir()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def fmt_opt(val: Any, suffix: str = "", prec: int = 2) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.{prec}f}{suffix}"
    return "n/a"


def print_bench_row(prefix: str, row: dict[str, Any]) -> None:
    avg_ms = row.get("avg_ms")
    avg_item_ms = row.get("avg_item_ms", avg_ms)
    tput = row.get("throughput_per_sec")
    gpu_w = row.get("gpu_power_watts")
    gpu_util = row.get("avg_gpu_util_pct")
    ane_pct = row.get("ane_op_pct")
    gpu_pct = row.get("gpu_op_pct")
    cpu_pct = row.get("cpu_op_pct")
    print(
        f"  {prefix:28s} "
        f"tput={fmt_opt(tput, '/s', 1):>10s} "
        f"avg={fmt_opt(avg_ms, 'ms', 2):>8s} "
        f"item={fmt_opt(avg_item_ms, 'ms', 2):>8s} "
        f"p50={fmt_opt(row.get('p50_ms'), 'ms', 2):>8s} "
        f"p95={fmt_opt(row.get('p95_ms'), 'ms', 2):>8s} "
        f"gpuW={fmt_opt(gpu_w, 'W', 3):>8s} "
        f"gpu%={fmt_opt(gpu_util, '%', 1):>6s} "
        f"ops(A/G/C)={fmt_opt(ane_pct, '%', 1)}/{fmt_opt(gpu_pct, '%', 1)}/{fmt_opt(cpu_pct, '%', 1)}",
        flush=True,
    )


def default_iters_for(batch_size: int, seq_len: int) -> tuple[int, int]:
    if batch_size >= 16:
        return (100, 8)
    if batch_size >= 8:
        return (150, 10)
    if seq_len >= 512:
        return (80, 8)
    if seq_len >= 256:
        return (200, 10)
    return (250, 15)


def run_bench_case(
    model_info: dict[str, Any],
    compute: str,
    seq_len: int,
    batch_size: int = 1,
    workers: int = 1,
    iters: int | None = None,
    warmup: int | None = None,
    cache: dict[tuple[str, str, int, int, int], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    name = model_info["name"]
    if not has_shape(model_info, batch_size, seq_len):
        print(
            f"  [SKIP] {name} compute={compute} shape={batch_size}x{seq_len} not exported in manifest",
            flush=True,
        )
        return None

    key = (name, compute, seq_len, batch_size, workers)
    if cache is not None and key in cache:
        return dict(cache[key])

    if iters is None or warmup is None:
        d_iters, d_warmup = default_iters_for(batch_size, seq_len)
        iters = d_iters if iters is None else iters
        warmup = d_warmup if warmup is None else warmup

    cmd = [
        str(BIN),
        "bench",
        "--model",
        name,
        "--compute",
        compute,
        "--seq-len",
        str(seq_len),
        "--batch-size",
        str(batch_size),
        "--workers",
        str(workers),
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--json",
    ]
    raw = run_cmd(cmd)
    parsed = json.loads(raw)
    row = parsed[0] if isinstance(parsed, list) else parsed

    # Ensure key upgraded fields exist for downstream scripts (None if missing).
    row.setdefault("batch_size", batch_size)
    row.setdefault("workers", workers)
    for field in (
        "gpu_power_watts",
        "avg_item_ms",
        "gpu_op_pct",
        "cpu_op_pct",
        "ane_op_pct",
        "avg_gpu_util_pct",
        "max_gpu_util_pct",
    ):
        row.setdefault(field, None)

    if cache is not None:
        cache[key] = dict(row)
    return row


def run_labeled_suite(
    model_info: dict[str, Any] | None,
    seq_len: int,
    specs: list[tuple[str, str, str, int, int]],
    cache: dict[tuple[str, str, int, int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run `(label, short_label, compute, batch_size, workers)` specs on one model."""
    if model_info is None:
        return []
    entries: list[dict[str, Any]] = []
    for label, short_label, compute, batch_size, workers in specs:
        row = run_bench_case(
            model_info,
            compute=compute,
            seq_len=seq_len,
            batch_size=batch_size,
            workers=workers,
            cache=cache,
        )
        if row is None:
            continue
        entry = dict(row)
        entry["label"] = label
        entry["short_label"] = short_label
        entry["compute_short"] = compute
        entry["batch_size"] = batch_size
        entry["workers"] = workers
        print_bench_row(label, entry)
        entries.append(entry)
    return entries


def sample_gpu_util_once() -> float | None:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
            text=True,
            timeout=2,
        )
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def measure_mps_workload(duration_secs: float = 10.0, n: int = 2048) -> dict[str, Any]:
    """Run sustained FP16 matmul loop on Apple Metal GPU via PyTorch MPS."""
    device = torch.device("mps")
    a = torch.randn((n, n), dtype=torch.float16, device=device)
    b = torch.randn((n, n), dtype=torch.float16, device=device)

    for _ in range(10):
        _ = torch.matmul(a, b)
    torch.mps.synchronize()

    gpu_samples: list[float] = []
    stop_evt = threading.Event()

    def sampler() -> None:
        while not stop_evt.is_set():
            v = sample_gpu_util_once()
            if v is not None:
                gpu_samples.append(v)
            time.sleep(0.08)

    t_samp = threading.Thread(target=sampler, daemon=True)
    t_samp.start()

    iters = 0
    batch_sync = 4
    start = time.perf_counter()
    deadline = start + duration_secs
    while time.perf_counter() < deadline:
        for _ in range(batch_sync):
            _ = torch.matmul(a, b)
        torch.mps.synchronize()
        iters += batch_sync
    elapsed = time.perf_counter() - start

    stop_evt.set()
    t_samp.join(timeout=2)

    flops_per_matmul = 2.0 * (n**3)
    steps_per_sec = iters / elapsed
    tflops = (iters * flops_per_matmul) / elapsed / 1e12

    return {
        "matrix_size": n,
        "dtype": "float16",
        "elapsed_secs": round(elapsed, 3),
        "iters": iters,
        "steps_per_sec": round(steps_per_sec, 2),
        "tflops": round(tflops, 3),
        "gpu_samples": len(gpu_samples),
        "avg_gpu_util_pct": round(sum(gpu_samples) / len(gpu_samples), 1)
        if gpu_samples
        else None,
        "max_gpu_util_pct": round(max(gpu_samples), 1) if gpu_samples else None,
    }


def run_contention_trial(
    label: str,
    key: str,
    sidecar_compute: str | None,
    model: str = "bge-small-en-v1.5",
    seq_len: int = 256,
    batch_size: int = 1,
    workers: int = 1,
    mps_duration: float = 10.0,
) -> dict[str, Any]:
    print(f"  [Contention] Running trial: {label} ...", flush=True)
    proc: subprocess.Popen[str] | None = None
    sidecar_report: dict[str, Any] | None = None

    if sidecar_compute is not None:
        sidecar_duration = mps_duration + 3.0
        proc = subprocess.Popen(
            [
                str(BIN),
                "bench",
                "--model",
                model,
                "--compute",
                sidecar_compute,
                "--seq-len",
                str(seq_len),
                "--batch-size",
                str(batch_size),
                "--workers",
                str(workers),
                "--warmup",
                "10",
                "--duration-secs",
                f"{sidecar_duration:.1f}",
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Allow CoreML handle load and warmup before starting MPS measurement window.
        time.sleep(2.0)
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(
                f"Sidecar bench exited prematurely ({proc.returncode}):\nSTDOUT: {out}\nSTDERR: {err}"
            )

    mps_stats = measure_mps_workload(duration_secs=mps_duration, n=2048)

    if proc is not None:
        sidecar_out, sidecar_err = proc.communicate(timeout=45)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Sidecar bench failed ({proc.returncode}):\nSTDOUT: {sidecar_out}\nSTDERR: {sidecar_err}"
            )
        parsed = json.loads(sidecar_out)
        sidecar_report = parsed[0] if isinstance(parsed, list) else parsed

    return {
        "key": key,
        "label": label,
        "sidecar_model": model if sidecar_compute is not None else None,
        "sidecar_compute": sidecar_compute,
        "seq_len": seq_len if sidecar_compute is not None else None,
        "batch_size": batch_size if sidecar_compute is not None else None,
        "workers": workers if sidecar_compute is not None else None,
        "mps": mps_stats,
        "sidecar": sidecar_report,
    }


def main() -> int:
    if not BIN.exists():
        print(f"ERROR: release binary not found at {BIN}", file=sys.stderr)
        return 1

    print("=== ANE-Sidecar Apple M4 Real Hardware Benchmark (v0.2) ===", flush=True)
    sys_info = get_system_info()
    print(json.dumps(sys_info, indent=2), flush=True)

    # Discover installed models and their manifests/sizes.
    discovered: dict[str, dict[str, Any]] = {}
    for name in ALL_AUDIT_MODELS:
        info = discover_model(name)
        if info is not None:
            discovered[name] = info
        else:
            print(f"  [SKIP] Model not installed: {name}", flush=True)

    if not discovered:
        print(f"ERROR: no valid models found in {get_models_dir()}", file=sys.stderr)
        return 1

    bench_cache: dict[tuple[str, str, int, int, int], dict[str, Any]] = {}

    # 1. MLComputePlan audits for every installed model.
    print("\n[1/7] Auditing MLComputePlan placement & model sizes ...", flush=True)
    audits: dict[str, Any] = {}
    models_meta: dict[str, Any] = {}
    for name, info in discovered.items():
        models_meta[name] = model_public_meta(info)
        raw = run_cmd([str(BIN), "audit", "--model", name, "--compute", "ane", "--json"])
        audit_report = json.loads(raw)
        audits[name] = audit_report
        print(
            f"  {name:30s} {info['model_size_mb']:6.2f} MB | "
            f"shapes={len(info['exported_shape_keys'])} | "
            f"{audit_report.get('preferred_device_summary', 'n/a')}",
            flush=True,
        )

    # 2. Optimization progression ladder (bge-small-en-v1.5, seq_len=128).
    print("\n[2/7] Optimization progression ladder (bge-small-en-v1.5, seq_len=128) ...", flush=True)
    bge_info = discovered.get("bge-small-en-v1.5")
    ladder_specs = [
        ("GPU (b=1, w=1)", "GPU b=1", "gpu", 1, 1),
        ("CPU (b=1, w=1)", "CPU b=1", "cpu", 1, 1),
        ("ANE (b=1, w=1)", "ANE b=1", "ane", 1, 1),
        ("ANE (b=8, w=1)", "ANE b=8", "ane", 8, 1),
        ("ANE (b=16, w=1)", "ANE b=16", "ane", 16, 1),
        ("ANE (b=8, w=2)", "ANE b=8 w=2", "ane", 8, 2),
        ("ANE (b=16, w=2)", "ANE b=16 w=2", "ane", 16, 2),
    ]
    ladder_entries = run_labeled_suite(bge_info, 128, ladder_specs, bench_cache)
    optimization_ladder = {
        "available": bool(ladder_entries),
        "model": "bge-small-en-v1.5",
        "seq_len": 128,
        "entries": ladder_entries,
    }

    # 3. FP16 vs W8A16 INT8 (bge-small-en-v1.5 vs bge-small-en-v1.5-int8).
    print("\n[3/7] FP16 vs W8A16 INT8 comparison (seq_len=128) ...", flush=True)
    int8_info = discovered.get("bge-small-en-v1.5-int8")
    fp16_vs_int8: dict[str, Any] = {"available": False}
    if bge_info is not None and int8_info is not None:
        fp16_mb = bge_info["model_size_mb"]
        int8_mb = int8_info["model_size_mb"]
        reduction_pct = ((fp16_mb - int8_mb) / fp16_mb * 100.0) if fp16_mb > 0 else 0.0
        size_ratio = (fp16_mb / int8_mb) if int8_mb > 0 else None
        print(
            f"  Disk size: FP16={fp16_mb:.2f} MB vs INT8={int8_mb:.2f} MB "
            f"({reduction_pct:.1f}% smaller, {fmt_opt(size_ratio, 'x', 2)})",
            flush=True,
        )
        comparisons: list[dict[str, Any]] = []
        for cfg_label, b, w in [("b=1, w=1", 1, 1), ("b=8, w=1", 8, 1), ("b=8, w=2", 8, 2)]:
            fp16_row = run_bench_case(bge_info, "ane", 128, batch_size=b, workers=w, cache=bench_cache)
            int8_row = run_bench_case(int8_info, "ane", 128, batch_size=b, workers=w, cache=bench_cache)
            if fp16_row is None and int8_row is None:
                continue
            if fp16_row is not None:
                print_bench_row(f"FP16 ANE ({cfg_label})", fp16_row)
            if int8_row is not None:
                print_bench_row(f"INT8 ANE ({cfg_label})", int8_row)
            comparisons.append(
                {
                    "config": cfg_label,
                    "batch_size": b,
                    "workers": w,
                    "fp16": fp16_row,
                    "int8": int8_row,
                }
            )
        fp16_vs_int8 = {
            "available": True,
            "seq_len": 128,
            "fp16_model": "bge-small-en-v1.5",
            "int8_model": "bge-small-en-v1.5-int8",
            "fp16_size_mb": fp16_mb,
            "int8_size_mb": int8_mb,
            "size_reduction_pct": round(reduction_pct, 2),
            "size_ratio": round(size_ratio, 3) if size_ratio is not None else None,
            "comparisons": comparisons,
        }
    else:
        print("  [SKIP] bge-small-en-v1.5-int8 not installed; skipping FP16 vs INT8.", flush=True)

    # 4. Reranker batching (ms-marco-minilm-l6, seq_len=128).
    print("\n[4/7] Reranker batching (ms-marco-minilm-l6, seq_len=128) ...", flush=True)
    rr_info = discovered.get("ms-marco-minilm-l6")
    reranker_specs = [
        ("GPU (b=1, w=1)", "GPU b=1", "gpu", 1, 1),
        ("CPU (b=1, w=1)", "CPU b=1", "cpu", 1, 1),
        ("ANE (b=1, w=1)", "ANE b=1", "ane", 1, 1),
        ("ANE (b=8, w=1)", "ANE b=8", "ane", 8, 1),
        ("ANE (b=8, w=2)", "ANE b=8 w=2", "ane", 8, 2),
    ]
    reranker_entries = run_labeled_suite(rr_info, 128, reranker_specs, bench_cache)
    reranker_batching = {
        "available": bool(reranker_entries),
        "model": "ms-marco-minilm-l6",
        "seq_len": 128,
        "entries": reranker_entries,
    }

    # 5. Multilingual (paraphrase-multilingual-minilm, seq_len=128).
    print("\n[5/7] Multilingual benchmark (paraphrase-multilingual-minilm, seq_len=128) ...", flush=True)
    multi_info = discovered.get("paraphrase-multilingual-minilm")
    multi_specs = [
        ("GPU (b=1, w=1)", "GPU b=1", "gpu", 1, 1),
        ("ANE (b=1, w=1)", "ANE b=1", "ane", 1, 1),
        ("ANE (b=8, w=1)", "ANE b=8", "ane", 8, 1),
    ]
    multi_entries = run_labeled_suite(multi_info, 128, multi_specs, bench_cache)
    multilingual = {
        "available": bool(multi_entries),
        "model": "paraphrase-multilingual-minilm",
        "seq_len": 128,
        "entries": multi_entries,
    }

    # Backward-compatible compute_unit_comparison (b=1, w=1, seq_len=128).
    compute_unit_comparison: dict[str, list[dict[str, Any]]] = {}
    for model_name, entries in [
        ("bge-small-en-v1.5", ladder_entries),
        ("ms-marco-minilm-l6", reranker_entries),
    ]:
        b1_rows = [
            e
            for e in entries
            if e.get("batch_size") == 1 and e.get("workers") == 1
        ]
        # Prefer ANE, GPU, CPU order.
        order = {"cpu_and_neural_engine": 0, "cpu_and_gpu": 1, "cpu_only": 2}
        b1_rows.sort(key=lambda r: order.get(r.get("compute_target", ""), 9))
        if b1_rows:
            compute_unit_comparison[model_name] = b1_rows

    # 6. Bucket sweep on ANE (64, 128, 256, 512).
    print("\n[6/7] ANE bucket sweep (64/128/256/512) ...", flush=True)
    bucket_sweep: dict[str, list[dict[str, Any]]] = {}
    for model_name in ["bge-small-en-v1.5", "ms-marco-minilm-l6"]:
        info = discovered.get(model_name)
        if info is None:
            continue
        rows: list[dict[str, Any]] = []
        for seq_len in DEFAULT_BUCKETS:
            row = run_bench_case(info, "ane", seq_len, batch_size=1, workers=1, cache=bench_cache)
            if row is not None:
                print_bench_row(f"{model_name} seq={seq_len:3d}", row)
                rows.append(row)
        bucket_sweep[model_name] = rows

    # 7. Concurrent Metal GPU contention benchmark.
    contention: dict[str, Any] = {"available": False}
    if torch.backends.mps.is_available() and has_shape(bge_info, 1, 256):
        print("\n[7/7] Concurrent Metal GPU contention benchmark ...", flush=True)
        mps_dur = 10.0
        trials: list[dict[str, Any]] = []

        baseline = run_contention_trial(
            "MPS GPU Solo (Baseline)",
            "baseline",
            None,
            mps_duration=mps_dur,
        )
        trials.append(baseline)
        time.sleep(2.0)

        with_gpu = run_contention_trial(
            "MPS GPU + Sidecar on GPU (CpuAndGPU)",
            "with_sidecar_gpu",
            "gpu",
            model="bge-small-en-v1.5",
            seq_len=256,
            batch_size=1,
            workers=1,
            mps_duration=mps_dur,
        )
        trials.append(with_gpu)
        time.sleep(2.0)

        with_ane = run_contention_trial(
            "MPS GPU + Sidecar on ANE FP16 (CpuAndNeuralEngine)",
            "with_sidecar_ane",
            "ane",
            model="bge-small-en-v1.5",
            seq_len=256,
            batch_size=1,
            workers=1,
            mps_duration=mps_dur,
        )
        trials.append(with_ane)

        with_ane_int8: dict[str, Any] | None = None
        if has_shape(int8_info, 1, 256):
            time.sleep(2.0)
            with_ane_int8 = run_contention_trial(
                "MPS GPU + Sidecar on ANE INT8 (CpuAndNeuralEngine)",
                "with_sidecar_ane_int8",
                "ane",
                model="bge-small-en-v1.5-int8",
                seq_len=256,
                batch_size=1,
                workers=1,
                mps_duration=mps_dur,
            )
            trials.append(with_ane_int8)
        else:
            print("  [SKIP] INT8 contention trial (model or 1x256 not exported).", flush=True)

        with_ane_batched: dict[str, Any] | None = None
        if has_shape(bge_info, 8, 128):
            time.sleep(2.0)
            with_ane_batched = run_contention_trial(
                "MPS GPU + Sidecar on ANE Batched (b=8, seq=128)",
                "with_sidecar_ane_batched",
                "ane",
                model="bge-small-en-v1.5",
                seq_len=128,
                batch_size=8,
                workers=1,
                mps_duration=mps_dur,
            )
            trials.append(with_ane_batched)
        else:
            print("  [SKIP] Batched ANE contention trial (8x128 not exported).", flush=True)

        base_tflops = baseline["mps"]["tflops"]

        def slowdown(trial: dict[str, Any]) -> float:
            t = trial["mps"]["tflops"]
            return round(((base_tflops - t) / base_tflops * 100.0), 2) if base_tflops else 0.0

        summary: dict[str, Any] = {
            "baseline_tflops": base_tflops,
            "gpu_sidecar_tflops": with_gpu["mps"]["tflops"],
            "ane_sidecar_tflops": with_ane["mps"]["tflops"],
            "gpu_sidecar_slowdown_pct": slowdown(with_gpu),
            "ane_sidecar_slowdown_pct": slowdown(with_ane),
            "gpu_sidecar_embed_tput": with_gpu["sidecar"]["throughput_per_sec"],
            "ane_sidecar_embed_tput": with_ane["sidecar"]["throughput_per_sec"],
            "gpu_sidecar_gpu_power_watts": with_gpu["sidecar"].get("gpu_power_watts"),
            "ane_sidecar_gpu_power_watts": with_ane["sidecar"].get("gpu_power_watts"),
        }
        if with_ane_int8 is not None:
            summary["ane_int8_sidecar_tflops"] = with_ane_int8["mps"]["tflops"]
            summary["ane_int8_sidecar_slowdown_pct"] = slowdown(with_ane_int8)
            summary["ane_int8_sidecar_embed_tput"] = with_ane_int8["sidecar"]["throughput_per_sec"]
            summary["ane_int8_sidecar_gpu_power_watts"] = with_ane_int8["sidecar"].get("gpu_power_watts")
        if with_ane_batched is not None:
            summary["ane_batched_sidecar_tflops"] = with_ane_batched["mps"]["tflops"]
            summary["ane_batched_sidecar_slowdown_pct"] = slowdown(with_ane_batched)
            summary["ane_batched_sidecar_embed_tput"] = with_ane_batched["sidecar"]["throughput_per_sec"]
            summary["ane_batched_sidecar_gpu_power_watts"] = with_ane_batched["sidecar"].get("gpu_power_watts")

        contention = {
            "available": True,
            "workload": "PyTorch MPS FP16 2048x2048 matmul (10s window)",
            "sidecar_model": "bge-small-en-v1.5 (seq_len=256)",
            "baseline": baseline,
            "with_sidecar_gpu": with_gpu,
            "with_sidecar_ane": with_ane,
            "with_sidecar_ane_int8": with_ane_int8,
            "with_sidecar_ane_batched": with_ane_batched,
            "trials": trials,
            "summary": summary,
        }
        print("\n  Contention Summary:", json.dumps(summary, indent=2), flush=True)
    else:
        print("\n[7/7] WARNING: MPS unavailable or bge-small-en-v1.5 1x256 missing; skipping contention.", flush=True)

    results = {
        "schema_version": 2,
        "system": sys_info,
        "models": models_meta,
        "audits": audits,
        "optimization_ladder": optimization_ladder,
        "fp16_vs_int8": fp16_vs_int8,
        "reranker_batching": reranker_batching,
        "multilingual": multilingual,
        "compute_unit_comparison": compute_unit_comparison,
        "bucket_sweep_ane": bucket_sweep,
        "contention": contention,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved real benchmark results to {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
