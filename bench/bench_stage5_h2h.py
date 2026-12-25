#!/usr/bin/env python3
"""Stage 5 Credibility H2H Benchmark on a real 512-chunk code corpus (n=15 alternating rounds).

Same model (BAAI/bge-small-en-v1.5), live libIOReport.dylib GPU Watts, offline-only.
Compares:
  - ane-sidecar ANE 4D FP16 (HTTP /v1/embeddings on temp port, real texts, b=8)
  - ane-sidecar ANE 4D FP16 (CoreML b8_s128 & b1_s128, fixed s=128)
  - ane-sidecar ANE INT8    (CoreML b8_s128, fixed s=128)
  - ane-sidecar CoreML GPU  (CoreML b1_s128, CPU_AND_GPU, fixed s=128)
  - FastEmbed ONNX CPU      (bench/.venv persistent worker, model_optimized.onnx):
      both fixed s=128 control (b=1, b=8) and dynamic padding max_length=512 (b=1, b=8)
  - PyTorch MPS FP16        (converter/.venv, fixed s=128 & dynamic max_length=512, b=8)

Run with converter/.venv/bin/python:
  converter/.venv/bin/python -u bench/bench_stage5_h2h.py --rounds 15 --out bench/results/stage5_h2h_m4.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import http.client
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

from head_to_head import IOReportPowerSampler  # noqa: E402

BIN = ROOT / "target" / "release" / "ane-sidecar"
BENCH_PY = ROOT / "bench" / ".venv" / "bin" / "python"
MODELS_DIR = Path.home() / ".ane-sidecar" / "models"
ONNX_PATH = Path.home() / ".cache" / "fastembed_ms" / "bge-small-en-v1.5-onnx-Q" / "model_optimized.onnx"
HF_BGE_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--BAAI--bge-small-en-v1.5"
    / "snapshots"
    / "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = round((p / 100.0) * (len(s) - 1))
    return float(s[max(0, min(len(s) - 1, idx))])


def build_real_code_corpus(target_count: int = 512) -> list[str]:
    """Deterministically slice real .rs, .py, .md source files into realistic 150-450 token chunks."""
    source_dirs = [ROOT / "crates", ROOT / "converter", ROOT / "bench", ROOT / "docs"]
    exts = {".rs", ".py", ".md"}
    files: list[Path] = []
    for d in source_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix not in exts:
                continue
            parts = p.parts
            if any(x in parts for x in (".venv", "target", "__pycache__", "results")):
                continue
            files.append(p)

    chunks: list[str] = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        if not lines:
            continue
        # Slide non-overlapping windows aiming for 700-1400 chars (~150-400 tokens).
        buf: list[str] = []
        buf_len = 0
        for line in lines:
            buf.append(line)
            buf_len += len(line) + 1
            if buf_len >= 950:
                chunk = "\n".join(buf).strip()
                if 600 <= len(chunk) <= 1800:
                    chunks.append(chunk)
                buf = []
                buf_len = 0
                if len(chunks) >= target_count * 2:
                    break
        if len(chunks) >= target_count * 2:
            break

    # Uniformly subsample to exactly target_count for broad file diversity.
    if len(chunks) < target_count:
        raise RuntimeError(f"Only collected {len(chunks)} chunks, need {target_count}")
    step = len(chunks) / target_count
    selected = [chunks[int(i * step)] for i in range(target_count)]
    return selected


def get_chip_and_os() -> dict[str, Any]:
    chip = "unknown"
    mem_gb = 0.0
    os_ver = platform.mac_ver()[0] or platform.platform()
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        pass
    try:
        mem_bytes = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        )
        mem_gb = round(mem_bytes / (1024**3), 1)
    except Exception:
        pass
    os_build = ""
    try:
        os_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    except Exception:
        pass
    return {
        "chip": chip,
        "memory_gb": mem_gb,
        "macos_version": os_ver,
        "macos_build": os_build,
    }


def make_mask_bias_f16(attn_mask: np.ndarray) -> np.ndarray:
    """Convert [B, S] int attention mask to [B, 1, 1, S] additive float16 bias."""
    bias = np.where(attn_mask == 1, 0.0, -1e4).astype(np.float16)
    return bias[:, None, None, :]


def start_onnx_worker(onnx_path: Path) -> subprocess.Popen[str]:
    worker_code = r"""
import json, sys, time
import numpy as np
import onnxruntime as ort

onnx_path = sys.argv[1]
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
print(json.dumps({"ready": True}), flush=True)

for line in sys.stdin:
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    if req.get("cmd") == "run_batches":
        batches = req["batches"]
        lat_ms = []
        t_total0 = time.perf_counter()
        for b_ids, b_mask in batches:
            ids = np.asarray(b_ids, dtype=np.int64)
            mask = np.asarray(b_mask, dtype=np.int64)
            tt = np.zeros_like(ids, dtype=np.int64)
            t0 = time.perf_counter()
            out = sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": tt})[0]
            _ = out[:, 0, :]
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed = time.perf_counter() - t_total0
        print(json.dumps({"elapsed": elapsed, "lat_ms": lat_ms}), flush=True)
"""
    proc = subprocess.Popen(
        [str(BENCH_PY), "-u", "-c", worker_code, str(onnx_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline()
    if not ready or '"ready": true' not in ready:
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"ONNX worker failed to start: {ready!r} stderr={err!r}")
    return proc


def onnx_run_batches(
    proc: subprocess.Popen[str],
    batches: list[tuple[list[list[int]], list[list[int]]]],
) -> tuple[float, list[float]]:
    assert proc.stdin is not None and proc.stdout is not None
    payload = json.dumps({"cmd": "run_batches", "batches": batches})
    proc.stdin.write(payload + "\n")
    proc.stdin.flush()
    resp_line = proc.stdout.readline()
    if not resp_line:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"ONNX worker exited unexpectedly: {err}")
    resp = json.loads(resp_line)
    return float(resp["elapsed"]), [float(x) for x in resp["lat_ms"]]


def wait_for_http(url: str, timeout_s: float = 90.0, proc: subprocess.Popen[Any] | None = None) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.perf_counter() + timeout_s
    last_err: Exception | None = None
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"HTTP server exited early with code {proc.returncode}")
        try:
            with opener.open(url, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for HTTP server at {url} (last_err={last_err})")


def http_embed_batch(conn: http.client.HTTPConnection, texts: list[str]) -> tuple[float, int]:
    data = json.dumps({"model": "bge-small-en-v1.5-ane4d", "input": texts}).encode("utf-8")
    t0 = time.perf_counter()
    conn.request(
        "POST",
        "/v1/embeddings",
        body=data,
        headers={"Content-Type": "application/json", "Connection": "keep-alive"},
    )
    resp = conn.getresponse()
    body = resp.read()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {body[:200]!r}")
    prompt_tokens = 0
    try:
        parsed = json.loads(body)
        prompt_tokens = int(parsed.get("usage", {}).get("prompt_tokens", 0))
    except Exception:
        pass
    return elapsed_ms, prompt_tokens


def build_fixed_batches(
    tok_ids: list[list[int]],
    tok_masks: list[list[int]],
    batch_size: int,
    seq_len: int,
    pad_id: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    batches = []
    for i in range(0, len(tok_ids), batch_size):
        chunk_ids = tok_ids[i : i + batch_size]
        chunk_masks = tok_masks[i : i + batch_size]
        b_ids = np.full((len(chunk_ids), seq_len), pad_id, dtype=np.int32)
        b_mask = np.zeros((len(chunk_ids), seq_len), dtype=np.int32)
        for r, (ids, m) in enumerate(zip(chunk_ids, chunk_masks)):
            n = min(len(ids), seq_len)
            b_ids[r, :n] = ids[:n]
            b_mask[r, :n] = m[:n]
        batches.append((b_ids, b_mask))
    return batches


def build_dynamic_batches(
    tok_ids: list[list[int]],
    tok_masks: list[list[int]],
    batch_size: int,
    max_len: int = 512,
    pad_id: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    batches = []
    for i in range(0, len(tok_ids), batch_size):
        chunk_ids = tok_ids[i : i + batch_size]
        chunk_masks = tok_masks[i : i + batch_size]
        slen = min(max_len, max(len(x) for x in chunk_ids))
        b_ids = np.full((len(chunk_ids), slen), pad_id, dtype=np.int32)
        b_mask = np.zeros((len(chunk_ids), slen), dtype=np.int32)
        for r, (ids, m) in enumerate(zip(chunk_ids, chunk_masks)):
            n = min(len(ids), slen)
            b_ids[r, :n] = ids[:n]
            b_mask[r, :n] = m[:n]
        batches.append((b_ids, b_mask))
    return batches


def fetch_embed_kernel_dispatches(port: int) -> dict[str, int]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/v1/stats", timeout=5.0) as r:
            if r.status == 200:
                payload = json.loads(r.read().decode("utf-8"))
                raw = payload.get("embed_kernel_dispatches", {})
                if isinstance(raw, dict):
                    return {str(k): int(v) for k, v in raw.items()}
    except Exception:
        pass
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--chunks-per-round", type=int, default=128)
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "results" / "stage5_h2h_m4.json",
    )
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import coremltools as ct
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"Cached ONNX model missing: {ONNX_PATH}")
    if not BENCH_PY.exists():
        raise FileNotFoundError(f"bench venv python missing: {BENCH_PY}")
    if not BIN.exists():
        raise FileNotFoundError(f"Release binary missing: {BIN}")

    print("[1/5] Building 512-chunk real code corpus...", flush=True)
    corpus = build_real_code_corpus(512)
    tokenizer = AutoTokenizer.from_pretrained(str(HF_BGE_DIR), local_files_only=True)
    encoded_all = tokenizer(corpus, padding=False, truncation=True, max_length=512)
    lengths = [len(ids) for ids in encoded_all["input_ids"]]
    corpus_stats = {
        "chunks": len(corpus),
        "chunks_per_round": args.chunks_per_round,
        "token_len_min": int(min(lengths)),
        "token_len_p50": round(percentile([float(x) for x in lengths], 50.0), 1),
        "token_len_p95": round(percentile([float(x) for x in lengths], 95.0), 1),
        "token_len_max": int(max(lengths)),
        "token_len_mean": round(statistics.mean(lengths), 1),
        "char_len_min": int(min(len(c) for c in corpus)),
        "char_len_max": int(max(len(c) for c in corpus)),
    }
    print(f"  Corpus token stats: {corpus_stats}", flush=True)

    # Pre-slice 4 rotating windows of 128 chunks (covers all 512 chunks).
    n_cpr = args.chunks_per_round
    windows_ids = [
        encoded_all["input_ids"][(r % 4) * n_cpr : ((r % 4) + 1) * n_cpr]
        for r in range(args.rounds)
    ]
    windows_masks = [
        encoded_all["attention_mask"][(r % 4) * n_cpr : ((r % 4) + 1) * n_cpr]
        for r in range(args.rounds)
    ]
    windows_texts = [
        corpus[(r % 4) * n_cpr : ((r % 4) + 1) * n_cpr] for r in range(args.rounds)
    ]

    print("[2/5] Starting HTTP sidecar first (avoids CoreML mtime bump & 22-handle contention)...", flush=True)
    import tempfile

    http_err_f = tempfile.NamedTemporaryFile(mode="w+b", prefix="ane_h2h_http_", delete=False)
    http_err_path = Path(http_err_f.name)
    http_env = {**os.environ, "ANE_SIDECAR_CONCURRENCY": "1"}
    http_proc = subprocess.Popen(
        [
            str(BIN),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--embed-model",
            "bge-small-en-v1.5-ane4d",
            "--rerank-model",
            "",
        ],
        stdout=subprocess.DEVNULL,
        stderr=http_err_f,
        env=http_env,
    )
    http_err_f.close()

    http_conn: http.client.HTTPConnection | None = None
    onnx_proc: subprocess.Popen[str] | None = None
    try:
        try:
            wait_for_http(f"http://127.0.0.1:{args.port}/health", timeout_s=150.0, proc=http_proc)
        except Exception:
            tail = http_err_path.read_text(errors="replace")[-2000:]
            print(f"HTTP server stderr tail:\n{tail}", flush=True)
            raise
        http_conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=30.0)
        print("  HTTP sidecar ready.", flush=True)

        print("  Loading Python CoreML models, PyTorch MPS, and ONNX worker...", flush=True)
        cm_4d_path = str(MODELS_DIR / "bge-small-en-v1.5-ane4d" / "model.mlpackage")
        cm_int8_path = str(MODELS_DIR / "bge-small-en-v1.5-int8" / "model.mlpackage")

        cm_4d_b8 = ct.models.MLModel(
            cm_4d_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            function_name="b8_s128",
        )
        cm_4d_b1 = ct.models.MLModel(
            cm_4d_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            function_name="b1_s128",
        )
        cm_int8_b8 = ct.models.MLModel(
            cm_int8_path,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            function_name="b8_s128",
        )
        cm_gpu_b1 = ct.models.MLModel(
            cm_4d_path,
            compute_units=ct.ComputeUnit.CPU_AND_GPU,
            function_name="b1_s128",
        )

        pt_model = AutoModel.from_pretrained(str(HF_BGE_DIR), local_files_only=True)
        pt_model.eval().to("mps", dtype=torch.float16)

        onnx_proc = start_onnx_worker(ONNX_PATH)

        # Build reusable input batches for each round window (only 4 unique windows!).
        fixed_b8_cm = [
            [
                {
                    "input_ids": ids.astype(np.int32),
                    "mask_bias": make_mask_bias_f16(m),
                }
                for ids, m in build_fixed_batches(windows_ids[w], windows_masks[w], 8, 128)
            ]
            for w in range(4)
        ]
        fixed_b1_cm = [
            [
                {
                    "input_ids": ids.astype(np.int32),
                    "mask_bias": make_mask_bias_f16(m),
                }
                for ids, m in build_fixed_batches(windows_ids[w], windows_masks[w], 1, 128)
            ]
            for w in range(4)
        ]
        fixed_b1_onnx = [
            [(ids.tolist(), m.tolist()) for ids, m in build_fixed_batches(windows_ids[w], windows_masks[w], 1, 128)]
            for w in range(4)
        ]
        fixed_b8_onnx = [
            [(ids.tolist(), m.tolist()) for ids, m in build_fixed_batches(windows_ids[w], windows_masks[w], 8, 128)]
            for w in range(4)
        ]
        dyn_b1_onnx = [
            [(ids.tolist(), m.tolist()) for ids, m in build_dynamic_batches(windows_ids[w], windows_masks[w], 1, 512)]
            for w in range(4)
        ]
        dyn_b8_onnx = [
            [(ids.tolist(), m.tolist()) for ids, m in build_dynamic_batches(windows_ids[w], windows_masks[w], 8, 512)]
            for w in range(4)
        ]
        fixed_b8_pt = [
            [
                (
                    torch.tensor(ids, dtype=torch.long, device="mps"),
                    torch.tensor(m, dtype=torch.long, device="mps"),
                )
                for ids, m in build_fixed_batches(windows_ids[w], windows_masks[w], 8, 128)
            ]
            for w in range(4)
        ]
        dyn_b8_pt = [
            [
                (
                    torch.tensor(ids, dtype=torch.long, device="mps"),
                    torch.tensor(m, dtype=torch.long, device="mps"),
                )
                for ids, m in build_dynamic_batches(windows_ids[w], windows_masks[w], 8, 512)
            ]
            for w in range(4)
        ]

        def make_cm_runner(model: Any, batches_by_win: list[list[dict[str, np.ndarray]]]) -> Callable[[int], tuple[float, list[float]]]:
            def run(r: int) -> tuple[float, list[float]]:
                w = r % 4
                lats = []
                t_all = time.perf_counter()
                for inp in batches_by_win[w]:
                    t0 = time.perf_counter()
                    _ = model.predict(inp)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                return time.perf_counter() - t_all, lats
            return run

        def make_pt_runner(batches_by_win: list[list[tuple[Any, Any]]]) -> Callable[[int], tuple[float, list[float]]]:
            def run(r: int) -> tuple[float, list[float]]:
                w = r % 4
                lats = []
                torch.mps.synchronize()
                t_all = time.perf_counter()
                with torch.no_grad():
                    for ids, m in batches_by_win[w]:
                        t0 = time.perf_counter()
                        out = pt_model(input_ids=ids, attention_mask=m)
                        _ = out.last_hidden_state[:, 0, :]
                        torch.mps.synchronize()
                        lats.append((time.perf_counter() - t0) * 1000.0)
                return time.perf_counter() - t_all, lats
            return run

        http_prompt_tokens_sample: int | None = None

        def run_http_b8(r: int) -> tuple[float, list[float]]:
            nonlocal http_prompt_tokens_sample
            assert http_conn is not None
            w = r % 4
            texts = windows_texts[w]
            lats = []
            t_all = time.perf_counter()
            for i in range(0, len(texts), 8):
                ms, ptoks = http_embed_batch(http_conn, texts[i : i + 8])
                lats.append(ms)
                if http_prompt_tokens_sample is None and ptoks > 0:
                    http_prompt_tokens_sample = ptoks
            return time.perf_counter() - t_all, lats

        runners: list[dict[str, Any]] = [
            {
                "id": "ane_sidecar_http_4d_fp16_b8",
                "label": "ane-sidecar ANE 4D FP16 (HTTP /v1/embeddings, real len, b=8)",
                "runtime": "ane-sidecar-http",
                "padding": "real-bucketed",
                "batch_size": 8,
                "seq_len": "bucketed(64-512)",
                "fn": run_http_b8,
            },
            {
                "id": "ane_sidecar_coreml_4d_fp16_b8",
                "label": "ane-sidecar ANE 4D FP16 (CoreML, fixed s=128, b=8)",
                "runtime": "coreml-ane",
                "padding": "fixed-128",
                "batch_size": 8,
                "seq_len": 128,
                "fn": make_cm_runner(cm_4d_b8, fixed_b8_cm),
            },
            {
                "id": "ane_sidecar_coreml_4d_fp16_b1",
                "label": "ane-sidecar ANE 4D FP16 (CoreML, fixed s=128, b=1)",
                "runtime": "coreml-ane",
                "padding": "fixed-128",
                "batch_size": 1,
                "seq_len": 128,
                "fn": make_cm_runner(cm_4d_b1, fixed_b1_cm),
            },
            {
                "id": "ane_sidecar_coreml_int8_b8",
                "label": "ane-sidecar ANE INT8 (CoreML, fixed s=128, b=8)",
                "runtime": "coreml-ane",
                "padding": "fixed-128",
                "batch_size": 8,
                "seq_len": 128,
                "fn": make_cm_runner(cm_int8_b8, fixed_b8_cm),
            },
            {
                "id": "ane_sidecar_coreml_gpu_b1",
                "label": "ane-sidecar CoreML GPU (CPU_AND_GPU, fixed s=128, b=1)",
                "runtime": "coreml-gpu",
                "padding": "fixed-128",
                "batch_size": 1,
                "seq_len": 128,
                "fn": make_cm_runner(cm_gpu_b1, fixed_b1_cm),
            },
            {
                "id": "fastembed_onnx_cpu_fixed128_b1",
                "label": "FastEmbed ONNX CPU (fixed s=128 control, b=1)",
                "runtime": "onnxruntime-cpu",
                "padding": "fixed-128",
                "batch_size": 1,
                "seq_len": 128,
                "fn": lambda r: onnx_run_batches(onnx_proc, fixed_b1_onnx[r % 4]),
            },
            {
                "id": "fastembed_onnx_cpu_fixed128_b8",
                "label": "FastEmbed ONNX CPU (fixed s=128 control, b=8)",
                "runtime": "onnxruntime-cpu",
                "padding": "fixed-128",
                "batch_size": 8,
                "seq_len": 128,
                "fn": lambda r: onnx_run_batches(onnx_proc, fixed_b8_onnx[r % 4]),
            },
            {
                "id": "fastembed_onnx_cpu_dynamic_b1",
                "label": "FastEmbed ONNX CPU (dynamic max=512, b=1)",
                "runtime": "onnxruntime-cpu",
                "padding": "dynamic-512",
                "batch_size": 1,
                "seq_len": "dynamic(<=512)",
                "fn": lambda r: onnx_run_batches(onnx_proc, dyn_b1_onnx[r % 4]),
            },
            {
                "id": "fastembed_onnx_cpu_dynamic_b8",
                "label": "FastEmbed ONNX CPU (dynamic max=512, b=8)",
                "runtime": "onnxruntime-cpu",
                "padding": "dynamic-512",
                "batch_size": 8,
                "seq_len": "dynamic(<=512)",
                "fn": lambda r: onnx_run_batches(onnx_proc, dyn_b8_onnx[r % 4]),
            },
            {
                "id": "pytorch_mps_fp16_fixed128_b8",
                "label": "PyTorch MPS FP16 (fixed s=128 control, b=8)",
                "runtime": "pytorch-mps",
                "padding": "fixed-128",
                "batch_size": 8,
                "seq_len": 128,
                "fn": make_pt_runner(fixed_b8_pt),
            },
            {
                "id": "pytorch_mps_fp16_dynamic_b8",
                "label": "PyTorch MPS FP16 (dynamic max=512, b=8)",
                "runtime": "pytorch-mps",
                "padding": "dynamic-512",
                "batch_size": 8,
                "seq_len": "dynamic(<=512)",
                "fn": make_pt_runner(dyn_b8_pt),
            },
        ]

        print("[3/5] Warming up all 11 engines...", flush=True)
        for item in runners:
            item["fn"](0)
            item["round_tput"] = []
            item["lat_ms"] = []
            item["gpu_watts"] = []

        power = IOReportPowerSampler()
        print(f"  IOReport available: {power.available}", flush=True)

        print(f"[4/5] Running {args.rounds} alternating interleaved rounds ({n_cpr} chunks/round)...", flush=True)
        http_dispatches_before = fetch_embed_kernel_dispatches(args.port)
        for r in range(args.rounds):
            order = list(range(len(runners)))
            if r % 2 == 1:
                order.reverse()
            for idx in order:
                item = runners[idx]
                power.reset()
                elapsed, lats = item["fn"](r)
                ps = power.sample_delta()
                tput = n_cpr / elapsed if elapsed > 0 else 0.0
                item["round_tput"].append(tput)
                item["lat_ms"].extend(lats)
                w = ps.get("gpu_power_watts")
                if w is not None and math.isfinite(w) and w >= 0.0:
                    item["gpu_watts"].append(float(w))
            if (r + 1) % 3 == 0 or r == 0 or r == args.rounds - 1:
                print(f"  round {r + 1}/{args.rounds} complete", flush=True)

        http_dispatches_after = fetch_embed_kernel_dispatches(args.port)
        http_dispatch_delta: dict[str, int] = {}
        for k, after_v in sorted(http_dispatches_after.items()):
            delta_v = after_v - http_dispatches_before.get(k, 0)
            if delta_v > 0:
                http_dispatch_delta[k] = delta_v

        ioreport_ok = bool(power.available)
        power.close()

        print("[5/5] Writing results...", flush=True)
        print(f"  http_prompt_tokens_sample (first 8 chunks): {http_prompt_tokens_sample}", flush=True)
        print(f"  http_executed_kernel_dispatches: {http_dispatch_delta}", flush=True)
        results = []
        for item in runners:
            tputs = item["round_tput"]
            lats = item["lat_ms"]
            watts = item["gpu_watts"]
            rec = {
                "id": item["id"],
                "label": item["label"],
                "runtime": item["runtime"],
                "padding": item["padding"],
                "batch_size": item["batch_size"],
                "seq_len": item["seq_len"],
                "rounds": len(tputs),
                "chunks_per_round": n_cpr,
                "throughput_mean": round(statistics.mean(tputs), 2),
                "throughput_stdev": round(statistics.stdev(tputs), 2) if len(tputs) > 1 else 0.0,
                "throughput_p50": round(statistics.median(tputs), 2),
                "latency_p50_ms": round(percentile(lats, 50.0), 3),
                "latency_p95_ms": round(percentile(lats, 95.0), 3),
                "latency_p99_ms": round(percentile(lats, 99.0), 3),
                "item_ms_p50": round(percentile(lats, 50.0) / item["batch_size"], 3),
                "gpu_power_watts_mean": round(statistics.mean(watts), 3) if watts else None,
            }
            if item["id"] == "ane_sidecar_http_4d_fp16_b8":
                rec["request_batch_size"] = item["batch_size"]
                rec["executed_kernel_dispatches"] = http_dispatch_delta
            results.append(rec)
            gw = f"{rec['gpu_power_watts_mean']:.2f} W" if rec["gpu_power_watts_mean"] is not None else "n/a"
            print(
                f"  {rec['id']:<34} {rec['throughput_mean']:>8.1f} ± {rec['throughput_stdev']:>5.1f} emb/s "
                f"| P50={rec['latency_p50_ms']:>6.2f} P95={rec['latency_p95_ms']:>6.2f} P99={rec['latency_p99_ms']:>6.2f} ms "
                f"| GPU={gw}",
                flush=True,
            )

        out_payload = {
            "benchmark": "stage5_real_corpus_h2h",
            "model": "BAAI/bge-small-en-v1.5",
            "onnx_variant": "model_optimized.onnx (fastembed Q / CPUExecutionProvider)",
            "hardware": get_chip_and_os(),
            "versions": {
                "torch": torch.__version__,
                "coremltools": ct.__version__,
            },
            "rounds": args.rounds,
            "alternating_order": True,
            "corpus": {**corpus_stats, "http_prompt_tokens_first_8_chunks": http_prompt_tokens_sample},
            "ioreport_available": ioreport_ok,
            "results": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved -> {args.out}", flush=True)
    finally:
        if http_conn is not None:
            try:
                http_conn.close()
            except Exception:
                pass
        if onnx_proc is not None:
            try:
                if onnx_proc.stdin:
                    onnx_proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    onnx_proc.stdin.flush()
                onnx_proc.wait(timeout=5)
            except Exception:
                onnx_proc.kill()
        try:
            http_proc.terminate()
            http_proc.wait(timeout=5)
        except Exception:
            http_proc.kill()
        http_err_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
