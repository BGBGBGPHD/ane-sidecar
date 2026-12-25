#!/usr/bin/env python3
"""Collect real unmodified Python source chunks, embed on ANE, and benchmark real-manifold IVF-Flat.

Writes temporary float16 embedding dump in /tmp (cleaned up automatically) and invokes:
  cargo run --release --offline -p ane-index --example bench_ivf_real -- <tmp.bin> <out.json>
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "ane-sidecar"
SITE_PKGS = ROOT / "converter" / ".venv" / "lib" / "python3.12" / "site-packages"


def collect_real_chunks(target: int) -> list[str]:
    chunks: list[str] = []
    py_files = sorted(SITE_PKGS.rglob("*.py"))
    for p in py_files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        buf: list[str] = []
        buf_len = 0
        for line in lines:
            stripped = line.rstrip()
            if not stripped:
                continue
            buf.append(stripped)
            buf_len += len(stripped) + 1
            if buf_len >= 380:
                c = "\n".join(buf)
                if 160 <= len(c) <= 520:
                    chunks.append(c)
                buf = []
                buf_len = 0
                if len(chunks) >= target:
                    return chunks[:target]
    return chunks


def wait_ready(port: int, timeout_s: float = 180.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for sidecar on port {port}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--port", type=int, default=18778)
    parser.add_argument("--model", default="bge-small-en-v1.5-ane4d")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", default=str(ROOT / "bench" / "results" / "ivf_real_m4.json"))
    args = parser.parse_args()

    print(f"[1/3] Collecting {args.count} real Python chunks from local venv site-packages...", flush=True)
    chunks = collect_real_chunks(args.count)
    print(f"  Collected {len(chunks)} real chunks.", flush=True)
    if len(chunks) < 1000:
        raise RuntimeError(f"Too few chunks collected: {len(chunks)}")

    proc = subprocess.Popen(
        [
            str(BIN),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--embed-model",
            args.model,
            "--rerank-model",
            "",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    conn: http.client.HTTPConnection | None = None
    with tempfile.TemporaryDirectory(prefix="ane_ivf_real_py_") as td:
        bin_path = Path(td) / "embs.bin"
        try:
            wait_ready(args.port)
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60.0)
            print(f"[2/3] Embedding {len(chunks)} real chunks on ANE ({args.model})...", flush=True)
            t0 = time.perf_counter()
            all_vecs: list[np.ndarray] = []
            bs = args.batch_size
            for i in range(0, len(chunks), bs):
                batch = chunks[i : i + bs]
                body = json.dumps({"model": args.model, "input": batch}).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/embeddings",
                    body=body,
                    headers={"Content-Type": "application/json", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:200]!r}")
                parsed = json.loads(raw)
                mat = np.asarray([d["embedding"] for d in parsed["data"]], dtype=np.float32)
                # Ensure unit normalization
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms > 1e-12, norms, 1.0)
                mat = mat / norms
                all_vecs.append(mat.astype(np.float16))
                done = i + len(batch)
                if done % 10_000 == 0 or done == len(chunks):
                    dt = time.perf_counter() - t0
                    print(f"  embedded {done}/{len(chunks)} ({done / dt:.1f} emb/s)", flush=True)

            arr = np.concatenate(all_vecs, axis=0)
            n, dim = arr.shape
            with open(bin_path, "wb") as f:
                f.write(struct.pack("<II", n, dim))
                f.write(arr.tobytes())
            print(f"  Wrote temp {bin_path.stat().st_size / (1024*1024):.1f} MB ({n} x {dim} f16).", flush=True)
        finally:
            if conn is not None:
                conn.close()
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        print("[3/3] Running Rust bench_ivf_real (exact Recall@10 + live-write rebuild check)...", flush=True)
        env = os.environ.copy()
        env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
        subprocess.check_call(
            [
                "cargo",
                "run",
                "--release",
                "--offline",
                "-p",
                "ane-index",
                "--example",
                "bench_ivf_real",
                "--",
                str(bin_path),
                args.out,
            ],
            cwd=str(ROOT),
            env=env,
        )


if __name__ == "__main__":
    main()
