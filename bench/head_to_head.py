#!/usr/bin/env python3
"""Real-world external competitor head-to-head benchmark for ane-sidecar on Apple M4.

Part 1 — Same-Machine M4 Standalone Head-to-Head (identical 128 real code/text sentences):
  Measures throughput (emb/s), latency (ms/item), and zero-sudo libIOReport GPU Power (W) across:
    1. FastEmbed (ONNX Runtime CPU, BAAI/bge-small-en-v1.5, batch_size=1, 8, 32)
    2. PyTorch MPS (converter/.venv subprocess, BAAI/bge-small-en-v1.5, float16, b=1, b=8, b=32)
    3. MLX (mlx-embeddings if available, BAAI/bge-small-en-v1.5, Metal GPU — skips cleanly otherwise)
    4. Ollama (all-minilm and/or nomic-embed-text via /api/embed if pulled — arch difference noted!)
    5. ane-sidecar (./target/release/ane-sidecar bench):
       - ANE FP16 b=1 (seq_len=128)
       - ANE FP16 b=8 (seq_len=128)
       - ANE INT8 b=1 (seq_len=128)
       - ANE INT8 b=8 (seq_len=128)
       - ANE FP16 Peak b=8 (seq_len=64)

Part 2 — Real Foreground Ollama LLM tokens/sec Under Background Indexing:
  Runs 3 clean trials generating num_predict=220 tokens (seed=42, temperature=0) computing
  exact eval_count / (eval_duration / 1e9) = real tokens/sec + live IOReport GPU Watts:
    1. Ollama LLM Solo (Baseline)
    2. Ollama LLM + Background Ollama Embedding (all-minilm on GPU, continuous /api/embed loop)
    3. Ollama LLM + Background ane-sidecar on ANE (bge-small-en-v1.5-int8, b=1, seq_len=128)
    4. Ollama LLM + Background ane-sidecar on ANE Batched (bge-small-en-v1.5-int8, b=8, seq_len=128)

Outputs 100% real measured JSON to:
  bench/results/head_to_head_m4.json
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "ane-sidecar"
CONVERTER_PY = ROOT / "converter" / ".venv" / "bin" / "python"
OUT_JSON = ROOT / "bench" / "results" / "head_to_head_m4.json"

# ---------------------------------------------------------------------------
# 128 deterministic, realistic software engineering / systems text sentences
# ---------------------------------------------------------------------------
CORPUS_128: list[str] = [
    "CoreML compiles neural network graphs into MIL programs targeting the Apple Neural Engine.",
    "Zero-sudo GPU power telemetry loads libIOReport.dylib dynamically via dlopen and ctypes.",
    "Rust async runtimes multiplex thousands of concurrent HTTP embedding requests over Tokio.",
    "Batching eight fixed-shape sequences dramatically amortizes ANE dispatch overhead per item.",
    "CLS pooling extracts the normalized representation vector from the first transformer token.",
    "Attention masks represented as additive float16 bias matrices eliminate dynamic branching.",
    "Multifunction CoreML packages share a single weight blob across multiple sequence buckets.",
    "Static tensor shapes allow the Apple Neural Engine compiler to fuse linear and activation ops.",
    "MLComputePlan reports exact per-operation hardware placement across ANE, GPU, and CPU.",
    "Weight-only INT8 palettization cuts model package disk footprint roughly in half on macOS.",
    "SQLite WAL mode allows concurrent readers while background indexers commit new embeddings.",
    "Cosine similarity compares L2-normalized document vectors via a single dense dot product.",
    "Hybrid retrieval combines BM25 lexical scores with dense semantic vector rankings using RRF.",
    "A background file watcher debounces rapid editor saves before re-chunking modified sources.",
    "Incremental indexing skips unchanged files by comparing content hashes stored in SQLite.",
    "Tokenizers loaded from tokenizer.json run natively in Rust without Python runtime overhead.",
    "Memory-mapped weight tensors let CoreML avoid redundant copies across unified RAM pages.",
    "Running embedding models on the GPU contends directly with foreground LLM token generation.",
    "Offloading background indexing to the Neural Engine preserves Metal GPU bandwidth for chat.",
    "Each transformer layer contains query, key, value projections followed by a feed-forward MLP.",
    "Layer normalization stabilizes hidden state variance before self-attention residual additions.",
    "GELU activations approximate smooth gating behavior inside BERT and MiniLM encoder blocks.",
    "On Apple M4 unified memory is shared between CPU performance cores, GPU cores, and the ANE.",
    "Fixed sequence buckets of 64, 128, 256, and 512 tokens balance padding waste and cache hits.",
    "P95 latency matters more than mean latency when serving interactive IDE semantic code search.",
    "Cross-encoder rerankers jointly score query-document pairs to sharpen top-K retrieval precision.",
    "Multilingual MiniLM encoders project English, Chinese, and European text into one vector space.",
    "The HTTP sidecar exposes OpenAI-compatible embeddings endpoints for drop-in client integration.",
    "Axum route handlers validate payload sizes and route batches onto bounded worker channels.",
    "Keeping CoreML prediction pools warm eliminates cold-start compilation latency on requests.",
    "IOReportCreateSamplesDelta returns raw integer energy counters scaled by nJ, uJ, mJ, or J.",
    "Computing delta energy divided by monotonic elapsed seconds yields average GPU wattage.",
    "Power sampling without sudo makes CI benchmarking and local developer profiling practical.",
    "ONNX Runtime CPU execution scales with thread count but saturates shared L2 cache bandwidth.",
    "PyTorch MPS executes float16 tensor operations over Metal Performance Shaders on macOS.",
    "MLX dispatches lazy computation graphs directly to Apple Silicon Metal command queues.",
    "Ollama serves quantized GGUF language and embedding models over a local REST HTTP daemon.",
    "Deterministic LLM evaluation fixes temperature to zero and sets an explicit random seed.",
    "Ollama reports eval_count and eval_duration in nanoseconds for exact decode token throughput.",
    "Prompt evaluation speed is memory-bandwidth bound while decode speed scales with KV cache.",
    "Continuous background embedding floods the GPU command queue and stalls LLM frame pacing.",
    "Thermal throttling on fanless MacBook Air chassis amplifies energy-efficiency differences.",
    "Energy per thousand embeddings is a cleaner metric than raw latency on battery-powered laptops.",
    "Rust release builds enable link-time optimization and abort-on-panic for compact binaries.",
    "Cargo workspaces separate coreml FFI, inference engine, indexer, and HTTP server crates.",
    "Safe Rust wrappers around raw CoreFoundation pointers enforce release semantics in Drop impls.",
    "Bounding retry loops and timeouts prevents hung HTTP probes from stalling benchmark suites.",
    "Subprocess isolation lets PyTorch MPS and FastEmbed run cleanly in separate Python venvs.",
    "Content-addressable cache directories prevent redundant CoreML model recompilation across runs.",
    "Structured JSON benchmark outputs enable automated regression tracking and chart generation.",
    "Recursive chunking splits source files along function and class boundaries before embedding.",
    "Tree-sitter AST parsers preserve syntactic context inside semantic code search chunks.",
    "Prepending query instruction prefixes improves asymmetric retrieval recall for BGE models.",
    "Unit-length L2 normalization maps cosine similarity directly onto inner product search.",
    "HNSW graphs trade small memory overhead for sub-linear approximate nearest neighbor lookup.",
    "Flat brute-force dot products stay sub-millisecond up to tens of thousands of 384-d vectors.",
    "SIMD NEON intrinsics accelerate vector distance loops on ARM64 Apple Silicon processors.",
    "Quantizing embeddings to int8 or binary sketches reduces index RAM by four to thirty times.",
    "Write-ahead logging paired with busy timeouts avoids SQLITE_BUSY errors under load.",
    "Graceful shutdown signals drain in-flight inference queues before releasing model handles.",
    "Health endpoints report active model name, vector dimension, loaded buckets, and ANE ratio.",
    "Request coalescing merges concurrent single-text calls into higher-throughput batched calls.",
    "Bounded queues apply backpressure when ingestion rates temporarily exceed worker throughput.",
    "Warmup iterations populate instruction caches and stabilize Metal and ANE clock frequencies.",
    "Reporting min, median, mean, and p95 latencies exposes occasional scheduling tail spikes.",
    "Comparing identical input sentences prevents tokenizer or length skew between frameworks.",
    "Documenting dynamic padding versus fixed bucket padding keeps cross-runtime comparisons fair.",
    "Background indexing pipelines extract docstrings, signatures, and Markdown headings first.",
    "Ignore rules skip target, node_modules, virtualenvs, and binary artifacts during scans.",
    "Incremental git diff indexing updates only lines modified since the previous workspace commit.",
    "Embedding model upgrades require bumping index schema versions and re-encoding stored chunks.",
    "Local-first developer tools keep proprietary source code completely offline on the workstation.",
    "Zero cloud API latency enables search-as-you-type semantic navigation inside large monorepos.",
    "Removing API token charges lets agents index entire repositories on every branch switch.",
    "Code review assistants fetch relevant callers and tests via local hybrid vector retrieval.",
    "RAG pipelines combine retrieved context snippets with compact quantized local chat models.",
    "Keeping the foreground coding assistant responsive during full-repo reindexing is essential.",
    "Measuring LLM tokens per second alongside background throughput captures true UX impact.",
    "Unified memory contention occurs whenever two accelerators saturate the same DRAM channels.",
    "Dedicated ANE SRAM scratchpads reduce external DRAM traffic for compact encoder networks.",
    "Small BERT-style encoders fit comfortably inside on-chip caches across twelve transformer layers.",
    "Sequence length scaling is quadratic in self-attention scores and linear in MLP projections.",
    "Bucket 64 handles short queries and symbols at over one thousand embeddings per second.",
    "Bucket 128 covers typical code chunks and documentation paragraphs with balanced overhead.",
    "Bucket 256 accommodates longer function implementations without aggressive middle truncation.",
    "Bucket 512 processes full README sections and multi-paragraph technical architecture specs.",
    "FP16 precision retains full cosine fidelity against PyTorch FP32 reference embeddings.",
    "W8A16 quantization halves model storage while keeping activations in native half precision.",
    "Evaluating cosine similarity drift confirms quantization preserves top-K retrieval rankings.",
    "Dynamic shape CoreML models often fall back to CPU or GPU for unsupported reshape operators.",
    "Explicit attention bias masks avoid boolean tensor indexing ops that break ANE compilation.",
    "Replacing unsupported Einsum patterns with standard MatMul improves ANE placement percentage.",
    "Tracing with torch.jit.trace produces clean static graphs suitable for coremltools conversion.",
    "Pinning minimum deployment target to macOS 15 unlocks multifunction CoreML package support.",
    "Automated smoke tests assert non-empty embeddings, exact vector dimensions, and finite norms.",
    "Diagnostic CLI commands inspect installed models, compiled cache paths, and hardware telemetry.",
    "Reproducible benchmarks record OS build, chip brand, RAM capacity, and exact package versions.",
    "Running three independent trials captures variance from OS scheduling and thermal states.",
    "Mean and standard deviation summarize steady-state token generation rates across trials.",
    "Keeping Ollama models pinned with keep_alive avoids reloading weights between timing trials.",
    "Checking whether port 11434 is already bound prevents colliding with a user daemon instance.",
    "Registering cleanup handlers guarantees spawned benchmark servers terminate even on errors.",
    "Separating stdout JSON payloads from stderr INFO logs simplifies programmatic result parsing.",
    "FastEmbed downloads quantized ONNX models once and runs efficiently via onnxruntime on CPU.",
    "Comparing CPU, MPS GPU, MLX GPU, Ollama GPU, and ANE highlights each engine's sweet spot.",
    "Throughput alone hides power draw; watts and embeddings per joule tell the efficiency story.",
    "Developer laptops on battery benefit from running silent background work at sub-watt GPU draw.",
    "Interactive autocomplete stays snappy when foreground Metal shaders face zero queue contention.",
    "Low-latency reranking narrows fifty BM25 candidates down to the top five grounded passages.",
    "Structured metadata filters scope vector retrieval to specific directories, languages, or dates.",
    "Streaming server-sent events let UI dashboards display live indexing progress and wattage.",
    "Prometheus-compatible metrics export request counts, latency histograms, and queue depth.",
    "Thread-local scratch buffers eliminate heap allocations along hot tokenization code paths.",
    "Lock-free atomic counters track total embedded tokens and cumulative batch sizes cheaply.",
    "Back-to-back MPS benchmark loops require torch.mps.synchronize before reading stop timestamps.",
    "Async command buffers otherwise under-report real GPU execution time by measuring enqueue only.",
    "MLX arrays require mx.eval inside timed loops to force eager execution of graph computations.",
    "HTTP keep-alive sessions eliminate repeated TCP handshake overhead during embedding benchmarks.",
    "Warmup HTTP calls ensure server worker pools and model weights are resident before measurement.",
    "Fair architecture comparisons explicitly label when a competitor uses a different encoder model.",
    "Reporting skipped competitors with concrete error details avoids silent gaps in evaluation data.",
    "Self-contained benchmark scripts keep results auditable, repeatable, and easy to peer review.",
    "Raw trial arrays preserved in JSON let downstream charting tools plot distributions accurately.",
    "Verifying GPU wattage deltas are finite and non-negative guards against counter wraparound.",
    "Combining foreground LLM responsiveness with background indexing proves the sidecar thesis.",
    "Apple Neural Engine headroom remains largely unused by typical local developer toolchains.",
    "Tapping that idle silicon delivers fast, quiet, zero-contention semantic search on macOS.",
    "Every reported metric in this benchmark suite comes directly from live hardware measurements.",
]

assert len(CORPUS_128) == 128, f"Expected 128 sentences, got {len(CORPUS_128)}"

LLM_PROMPT = (
    "Explain how Apple Silicon unified memory architecture works across CPU, GPU, "
    "and the Neural Engine, and why concurrent background workloads can cause "
    "memory bandwidth contention. Be clear and structured."
)


# ---------------------------------------------------------------------------
# Zero-sudo libIOReport.dylib GPU Power Sampler (ctypes)
# ---------------------------------------------------------------------------
class _CFAllocatorRef(ctypes.c_void_p):
    pass


K_CF_STRING_ENCODING_UTF8 = 0x08000100


class IOReportPowerSampler:
    """Zero-sudo Apple Silicon GPU power sampler via /usr/lib/libIOReport.dylib."""

    def __init__(self) -> None:
        self.available = False
        self.error: str | None = None
        self.channels_found: list[str] = []
        self._cf = None
        self._ior = None
        self._sub = None
        self._subbed_channels = None
        self._channels_key = None
        self._prev_sample = None
        self._prev_time = 0.0

        try:
            cf = ctypes.CDLL(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")

            # CoreFoundation signatures
            cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            cf.CFStringCreateWithCString.restype = ctypes.c_void_p

            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool

            cf.CFDictionaryCreateMutableCopy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_long,
                ctypes.c_void_p,
            ]
            cf.CFDictionaryCreateMutableCopy.restype = ctypes.c_void_p

            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p

            cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
            cf.CFArrayGetCount.restype = ctypes.c_long

            cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
            cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

            cf.CFRelease.argtypes = [ctypes.c_void_p]
            cf.CFRelease.restype = None

            # IOReport signatures
            ior.IOReportCopyChannelsInGroup.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
            ]
            ior.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p

            ior.IOReportCreateSubscription.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_uint64,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSubscription.restype = ctypes.c_void_p

            ior.IOReportCreateSamples.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamples.restype = ctypes.c_void_p

            ior.IOReportCreateSamplesDelta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ior.IOReportCreateSamplesDelta.restype = ctypes.c_void_p

            ior.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetChannelName.restype = ctypes.c_void_p

            ior.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
            ior.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p

            ior.IOReportSimpleGetIntegerValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
            ]
            ior.IOReportSimpleGetIntegerValue.restype = ctypes.c_int64

            self._cf = cf
            self._ior = ior

            group_cf = cf.CFStringCreateWithCString(
                None, b"Energy Model", K_CF_STRING_ENCODING_UTF8
            )
            if not group_cf:
                raise RuntimeError("CFStringCreateWithCString('Energy Model') failed")
            raw_channels = ior.IOReportCopyChannelsInGroup(group_cf, None, 0, 0, 0)
            cf.CFRelease(group_cf)
            if not raw_channels:
                raise RuntimeError("IOReportCopyChannelsInGroup returned null")

            mut_channels = cf.CFDictionaryCreateMutableCopy(None, 0, raw_channels)
            cf.CFRelease(raw_channels)
            if not mut_channels:
                raise RuntimeError("CFDictionaryCreateMutableCopy returned null")

            subbed = ctypes.c_void_p(None)
            sub = ior.IOReportCreateSubscription(
                None, mut_channels, ctypes.byref(subbed), 0, None
            )
            cf.CFRelease(mut_channels)
            if not sub or not subbed.value:
                if subbed.value:
                    cf.CFRelease(subbed.value)
                if sub:
                    cf.CFRelease(sub)
                raise RuntimeError("IOReportCreateSubscription failed")

            key_cf = cf.CFStringCreateWithCString(
                None, b"IOReportChannels", K_CF_STRING_ENCODING_UTF8
            )
            if not key_cf:
                cf.CFRelease(subbed.value)
                cf.CFRelease(sub)
                raise RuntimeError("CFStringCreateWithCString('IOReportChannels') failed")

            self._sub = sub
            self._subbed_channels = subbed.value
            self._channels_key = key_cf

            prev = ior.IOReportCreateSamples(self._sub, self._subbed_channels, None)
            if not prev:
                raise RuntimeError("Initial IOReportCreateSamples returned null")
            self._prev_sample = prev
            self._prev_time = time.perf_counter()
            self.available = True
            self.channels_found = self._list_channels(prev)
        except Exception as exc:
            self.error = str(exc)
            self.close()

    def _cf_str(self, ptr: int | None) -> str | None:
        if not ptr or not self._cf:
            return None
        buf = ctypes.create_string_buffer(256)
        ok = self._cf.CFStringGetCString(
            ptr, buf, ctypes.sizeof(buf), K_CF_STRING_ENCODING_UTF8
        )
        if not ok:
            return None
        return buf.value.decode("utf-8", errors="replace")

    def _list_channels(self, sample: int) -> list[str]:
        names: list[str] = []
        arr = self._cf.CFDictionaryGetValue(sample, self._channels_key)
        if not arr:
            return names
        count = self._cf.CFArrayGetCount(arr)
        for i in range(count):
            item = self._cf.CFArrayGetValueAtIndex(arr, i)
            if not item:
                continue
            name = self._cf_str(self._ior.IOReportChannelGetChannelName(item))
            if name:
                names.append(name)
        return names

    @staticmethod
    def _energy_to_joules(raw_val: int, unit: str) -> float | None:
        if raw_val < 0:
            return None
        scale_map = {
            "nJ": 1e-9,
            "uJ": 1e-6,
            "µJ": 1e-6,
            "μJ": 1e-6,
            "mJ": 1e-3,
            "J": 1.0,
        }
        scale = scale_map.get(unit.strip())
        if scale is None:
            return None
        return float(raw_val) * scale

    def reset(self) -> None:
        if not self.available:
            return
        cur = self._ior.IOReportCreateSamples(self._sub, self._subbed_channels, None)
        now = time.perf_counter()
        if cur:
            if self._prev_sample:
                self._cf.CFRelease(self._prev_sample)
            self._prev_sample = cur
            self._prev_time = now

    def sample_delta(self) -> dict[str, float | None]:
        """Return delta power in Watts for GPU Energy (plus ANE/CPU if present)."""
        out: dict[str, float | None] = {
            "elapsed_secs": 0.0,
            "gpu_power_watts": None,
            "ane_power_watts": None,
            "cpu_power_watts": None,
        }
        if not self.available or not self._prev_sample:
            return out

        now = time.perf_counter()
        elapsed = now - self._prev_time
        out["elapsed_secs"] = elapsed

        cur = self._ior.IOReportCreateSamples(self._sub, self._subbed_channels, None)
        if not cur:
            return out

        delta = self._ior.IOReportCreateSamplesDelta(self._prev_sample, cur, None)
        if delta:
            try:
                arr = self._cf.CFDictionaryGetValue(delta, self._channels_key)
                if arr and elapsed > 0.0:
                    count = self._cf.CFArrayGetCount(arr)
                    for i in range(count):
                        item = self._cf.CFArrayGetValueAtIndex(arr, i)
                        if not item:
                            continue
                        name = self._cf_str(
                            self._ior.IOReportChannelGetChannelName(item)
                        )
                        if name not in ("GPU Energy", "ANE", "ANE Energy", "CPU Energy"):
                            continue
                        unit = (
                            self._cf_str(self._ior.IOReportChannelGetUnitLabel(item))
                            or ""
                        )
                        raw = self._ior.IOReportSimpleGetIntegerValue(item, 0)
                        joules = self._energy_to_joules(raw, unit)
                        if joules is None:
                            continue
                        watts = joules / elapsed
                        if watts < 0.0 or watts > 500.0:
                            continue
                        if name == "GPU Energy":
                            out["gpu_power_watts"] = watts
                        elif name in ("ANE", "ANE Energy"):
                            out["ane_power_watts"] = watts
                        elif name == "CPU Energy":
                            out["cpu_power_watts"] = watts
            finally:
                self._cf.CFRelease(delta)

        self._cf.CFRelease(self._prev_sample)
        self._prev_sample = cur
        self._prev_time = now
        return out

    def close(self) -> None:
        if self._cf:
            if self._prev_sample:
                self._cf.CFRelease(self._prev_sample)
                self._prev_sample = None
            if self._channels_key:
                self._cf.CFRelease(self._channels_key)
                self._channels_key = None
            if self._subbed_channels:
                self._cf.CFRelease(self._subbed_channels)
                self._subbed_channels = None
            if self._sub:
                self._cf.CFRelease(self._sub)
                self._sub = None
        self.available = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_system_info() -> dict[str, Any]:
    def sh(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"

    mem_bytes_s = sh(["sysctl", "-n", "hw.memsize"])
    mem_gb = round(int(mem_bytes_s) / (1024**3), 1) if mem_bytes_s.isdigit() else None
    return {
        "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "memory_gb": mem_gb,
        "os": f"macOS {sh(['sw_vers', '-productVersion'])} ({sh(['sw_vers', '-buildVersion'])})",
        "kernel": platform.platform(),
        "python": sys.version.split()[0],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_size": len(CORPUS_128),
    }


def is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


def parse_last_json_obj(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in output: {text[:400]!r}")
    return json.loads(text[start : end + 1])


def round_opt(val: float | None, ndigits: int = 3) -> float | None:
    if val is None:
        return None
    return round(val, ndigits)


def fmt_num(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:{spec}}{suffix}"


def stats_summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "median": round(statistics.median(values), 3),
    }


# ---------------------------------------------------------------------------
# Ollama server lifecycle manager
# ---------------------------------------------------------------------------
class OllamaServer:
    def __init__(self, preferred_port: int = 11434, alt_port: int = 11435) -> None:
        self.proc: subprocess.Popen[str] | None = None
        self.started_by_us = False
        self.port = preferred_port
        self.host = "127.0.0.1"
        self.alt_port = alt_port
        self.base_url = f"http://{self.host}:{self.port}"
        self.env = os.environ.copy()
        self.ollama_bin = shutil.which("ollama")

    def start(self) -> tuple[bool, str]:
        if not self.ollama_bin:
            return False, "ollama binary not found in PATH"

        if is_port_free(self.host, self.port):
            chosen_port = self.port
        else:
            print(
                f"  [Ollama] port {self.port} already in use; binding dedicated server to {self.host}:{self.alt_port}",
                flush=True,
            )
            chosen_port = self.alt_port

        self.port = chosen_port
        self.base_url = f"http://{self.host}:{self.port}"
        self.env["OLLAMA_HOST"] = f"{self.host}:{self.port}"

        self.proc = subprocess.Popen(
            [self.ollama_bin, "serve"],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.started_by_us = True

        import requests

        deadline = time.time() + 20.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False, f"ollama serve exited early with code {self.proc.returncode}"
            try:
                r = requests.get(f"{self.base_url}/api/tags", timeout=1.0)
                if r.status_code == 200:
                    return True, self.base_url
            except Exception:
                pass
            time.sleep(0.25)
        self.stop()
        return False, "timed out waiting for ollama serve /api/tags"

    def has_model(self, model: str) -> bool:
        import requests

        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5.0)
            if r.status_code != 200:
                return False
            models = r.json().get("models", [])
            want = model if ":" in model else f"{model}:latest"
            for m in models:
                name = m.get("name", "")
                if name == model or name == want or name.startswith(f"{model}:"):
                    return True
        except Exception:
            pass
        return False

    def pull(self, model: str, timeout_secs: int = 300) -> tuple[bool, str]:
        if self.has_model(model):
            return True, f"already cached: {model}"
        assert self.ollama_bin
        print(f"  [Ollama] pulling {model} (timeout={timeout_secs}s)...", flush=True)
        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [self.ollama_bin, "pull", model],
                env=self.env,
                capture_output=True,
                text=True,
                timeout=timeout_secs,
            )
            dt = time.perf_counter() - t0
            if proc.returncode == 0:
                return True, f"pulled {model} in {dt:.1f}s"
            err = (proc.stderr or proc.stdout).strip()[-400:]
            return False, f"ollama pull {model} failed (rc={proc.returncode}): {err}"
        except subprocess.TimeoutExpired:
            return False, f"ollama pull {model} timed out after {timeout_secs}s"
        except Exception as exc:
            return False, f"ollama pull {model} error: {exc}"

    def stop(self) -> None:
        if self.started_by_us and self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            except Exception:
                pass
            finally:
                self.proc = None
                self.started_by_us = False


# ---------------------------------------------------------------------------
# Part 1 — Standalone Competitors
# ---------------------------------------------------------------------------
def bench_fastembed(
    sampler: IOReportPowerSampler, batch_sizes: list[int]
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    try:
        from fastembed import TextEmbedding
        import onnxruntime as ort
    except Exception as exc:
        return [
            {
                "engine": "FastEmbed (ONNX Runtime CPU)",
                "model": "BAAI/bge-small-en-v1.5",
                "status": "skipped",
                "reason": f"import failed: {exc}",
            }
        ]

    print("\n[Part 1.1] FastEmbed (ONNX Runtime CPU, BAAI/bge-small-en-v1.5)...", flush=True)
    ms_local_dir = Path.home() / ".cache" / "fastembed_ms" / "bge-small-en-v1.5-onnx-Q"
    try:
        t_load = time.perf_counter()
        init_kwargs: dict[str, Any] = {
            "model_name": "BAAI/bge-small-en-v1.5",
            "providers": ["CPUExecutionProvider"],
        }
        source_note = "default cache/HF"
        if (ms_local_dir / "model_optimized.onnx").is_file():
            init_kwargs["specific_model_path"] = str(ms_local_dir)
            source_note = f"local ModelScope mirror ({ms_local_dir.name})"
        model = TextEmbedding(**init_kwargs)
        load_s = time.perf_counter() - t_load
        print(f"  loaded in {load_s:.2f}s (ort={ort.__version__}, CPUExecutionProvider, {source_note})", flush=True)
    except Exception as exc:
        return [
            {
                "engine": "FastEmbed (ONNX Runtime CPU)",
                "model": "BAAI/bge-small-en-v1.5",
                "status": "skipped",
                "reason": f"model init failed: {exc}",
            }
        ]

    # Warmup
    _ = list(model.embed(CORPUS_128[:8], batch_size=8))

    for bs in batch_sizes:
        # Run enough passes for a stable >= ~1.0s energy window
        passes = 4 if bs >= 8 else 2
        total_items = passes * len(CORPUS_128)

        sampler.reset()
        t0 = time.perf_counter()
        emb_count = 0
        for _ in range(passes):
            for i in range(0, len(CORPUS_128), bs):
                chunk = CORPUS_128[i : i + bs]
                vecs = list(model.embed(chunk, batch_size=bs))
                emb_count += len(vecs)
        elapsed = time.perf_counter() - t0
        pwr = sampler.sample_delta()

        throughput = emb_count / elapsed if elapsed > 0 else 0.0
        ms_per_item = (elapsed * 1000.0) / emb_count if emb_count > 0 else 0.0
        row = {
            "engine": "FastEmbed (ONNX CPU)",
            "model": "BAAI/bge-small-en-v1.5",
            "model_match": "exact",
            "device": "CPU (ONNX Runtime CPUExecutionProvider)",
            "precision": "FP16 (fused ONNX, FP32 out)",
            "batch_size": bs,
            "seq_len": "dynamic (<=512, corpus ~15-25 tok)",
            "items_processed": emb_count,
            "elapsed_secs": round(elapsed, 4),
            "throughput_emb_per_sec": round(throughput, 2),
            "latency_ms_per_item": round(ms_per_item, 3),
            "gpu_power_watts": round_opt(pwr["gpu_power_watts"], 3),
            "ane_power_watts": round_opt(pwr["ane_power_watts"], 3),
            "cpu_power_watts": round_opt(pwr["cpu_power_watts"], 3),
            "notes": f"onnxruntime {ort.__version__}, {source_note}, Qdrant/bge-small-en-v1.5-onnx-Q model_optimized.onnx (63.4 MiB, SkipLayerNorm fused), {passes}x128 sentences, dynamic padding",
            "status": "ok",
        }
        results.append(row)
        print(
            f"  b={bs:<2d}: {throughput:8.1f} emb/s | {ms_per_item:6.3f} ms/item | "
            f"GPU {fmt_num(pwr['gpu_power_watts'], '.2f', ' W')}",
            flush=True,
        )
    return results


def bench_pytorch_mps(
    sampler: IOReportPowerSampler, batch_sizes: list[int]
) -> list[dict[str, Any]]:
    print("\n[Part 1.2] PyTorch MPS (converter/.venv, BAAI/bge-small-en-v1.5, fp16)...", flush=True)
    if not CONVERTER_PY.is_file():
        return [
            {
                "engine": "PyTorch MPS (FP16)",
                "model": "BAAI/bge-small-en-v1.5",
                "status": "skipped",
                "reason": f"converter python not found at {CONVERTER_PY}",
            }
        ]

    # Run inside converter/.venv subprocess, measuring IOReport GPU power in parent around a READY->DONE sync protocol!
    worker_code = r'''
import json, sys, time
import torch
from transformers import AutoTokenizer, AutoModel

payload = json.loads(sys.stdin.read())
texts = payload["texts"]
batch_sizes = payload["batch_sizes"]
max_len = payload["max_len"]

if not torch.backends.mps.is_available():
    print(json.dumps({"error": "MPS not available"}))
    sys.exit(0)

model_id = "BAAI/bge-small-en-v1.5"
tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16, local_files_only=True).to("mps").eval()

# Pre-tokenize identically to fixed seq_len=128 bucket for apples-to-apples FLOPs vs ANE
enc_all = tok(texts, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
input_ids_all = enc_all["input_ids"]
attn_mask_all = enc_all["attention_mask"]

# Pre-tokenize dynamic padding too? No, keep fixed max_len=128 clearly labeled.
with torch.no_grad():
    for _ in range(3):
        b = {k: v[:8].to("mps") for k, v in enc_all.items()}
        out = model(**b).last_hidden_state[:, 0]
        out = torch.nn.functional.normalize(out, p=2, dim=-1)
    torch.mps.synchronize()

print(json.dumps({"event": "ready", "torch": torch.__version__}), flush=True)

for bs in batch_sizes:
    cmd = sys.stdin.readline().strip()
    if cmd != "go":
        break
    # Run enough passes for stable >= ~1.5s energy window
    passes = 8 if bs >= 8 else 3
    t0 = time.perf_counter()
    count = 0
    with torch.no_grad():
        for _ in range(passes):
            for i in range(0, len(texts), bs):
                ids = input_ids_all[i:i+bs].to("mps", non_blocking=False)
                msk = attn_mask_all[i:i+bs].to("mps", non_blocking=False)
                out = model(input_ids=ids, attention_mask=msk).last_hidden_state[:, 0]
                out = torch.nn.functional.normalize(out, p=2, dim=-1)
                _ = out.shape
                count += ids.shape[0]
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    print(json.dumps({"event": "done", "batch_size": bs, "count": count, "elapsed": elapsed}), flush=True)
'''

    results: list[dict[str, Any]] = []
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"texts": CORPUS_128, "batch_sizes": batch_sizes, "max_len": 128}, tf)
        cfg_path = tf.name

    worker_code_v2 = worker_code.replace(
        "payload = json.loads(sys.stdin.read())",
        f"payload = json.loads(open({cfg_path!r}).read())",
    )

    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [str(CONVERTER_PY), "-c", worker_code_v2],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin and proc.stdout and proc.stderr
        first_line = proc.stdout.readline()
        if not first_line:
            err = proc.stderr.read()[-500:]
            return [
                {
                    "engine": "PyTorch MPS (FP16)",
                    "model": "BAAI/bge-small-en-v1.5",
                    "status": "skipped",
                    "reason": f"MPS worker failed before ready: {err}",
                }
            ]
        msg = json.loads(first_line)
        if "error" in msg:
            return [
                {
                    "engine": "PyTorch MPS (FP16)",
                    "model": "BAAI/bge-small-en-v1.5",
                    "status": "skipped",
                    "reason": msg["error"],
                }
            ]
        torch_ver = msg.get("torch", "unknown")
        print(f"  MPS worker ready (torch={torch_ver})", flush=True)

        for bs in batch_sizes:
            sampler.reset()
            proc.stdin.write("go\n")
            proc.stdin.flush()
            done_line = proc.stdout.readline()
            pwr = sampler.sample_delta()
            if not done_line:
                err = proc.stderr.read()[-400:]
                results.append(
                    {
                        "engine": "PyTorch MPS (FP16)",
                        "model": "BAAI/bge-small-en-v1.5",
                        "batch_size": bs,
                        "status": "error",
                        "reason": f"worker died: {err}",
                    }
                )
                break
            d = json.loads(done_line)
            count = int(d["count"])
            elapsed = float(d["elapsed"])
            throughput = count / elapsed if elapsed > 0 else 0.0
            ms_per_item = (elapsed * 1000.0) / count if count > 0 else 0.0
            row = {
                "engine": "PyTorch MPS (Metal GPU)",
                "model": "BAAI/bge-small-en-v1.5",
                "model_match": "exact",
                "device": "Metal GPU (MPS)",
                "precision": "FP16",
                "batch_size": bs,
                "seq_len": 128,
                "items_processed": count,
                "elapsed_secs": round(elapsed, 4),
                "throughput_emb_per_sec": round(throughput, 2),
                "latency_ms_per_item": round(ms_per_item, 3),
                "gpu_power_watts": round_opt(pwr["gpu_power_watts"], 3),
                "ane_power_watts": round_opt(pwr["ane_power_watts"], 3),
                "cpu_power_watts": round_opt(pwr["cpu_power_watts"], 3),
                "notes": f"torch {torch_ver}, float16, padding=max_length=128, synchronized",
                "status": "ok",
            }
            results.append(row)
            print(
                f"  b={bs:<2d}: {throughput:8.1f} emb/s | {ms_per_item:6.3f} ms/item | "
                f"GPU {fmt_num(pwr['gpu_power_watts'], '.2f', ' W')}",
                flush=True,
            )
    finally:
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        except Exception:
            pass
        try:
            os.unlink(cfg_path)
        except OSError:
            pass
    return results


def bench_mlx(
    sampler: IOReportPowerSampler, batch_sizes: list[int]
) -> list[dict[str, Any]]:
    print("\n[Part 1.3] Native MLX (Metal GPU FP16, BAAI/bge-small-en-v1.5)...", flush=True)
    try:
        import numpy as np
        import mlx.core as mx  # type: ignore
        import mlx.nn as nn  # type: ignore
        from safetensors import safe_open  # type: ignore
        from tokenizers import Tokenizer  # type: ignore
    except Exception as exc:
        print(f"  [SKIP] MLX unavailable: {exc}", flush=True)
        return [
            {
                "engine": "MLX (Metal GPU)",
                "model": "BAAI/bge-small-en-v1.5",
                "status": "skipped",
                "reason": f"mlx unavailable: {exc}",
            }
        ]

    snaps = sorted(
        Path.home().glob(
            ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/*"
        )
    )
    snap = next((s for s in snaps if (s / "model.safetensors").is_file()), None)
    if snap is None:
        return [
            {
                "engine": "MLX (Metal GPU)",
                "model": "BAAI/bge-small-en-v1.5",
                "status": "skipped",
                "reason": "cached BAAI/bge-small-en-v1.5 model.safetensors not found",
            }
        ]

    cfg = json.loads((snap / "config.json").read_text())
    hidden = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    head_dim = hidden // num_heads
    inter = int(cfg["intermediate_size"])
    ln_eps = float(cfg.get("layer_norm_eps", 1e-12))

    class BertLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(hidden, hidden)
            self.k = nn.Linear(hidden, hidden)
            self.v = nn.Linear(hidden, hidden)
            self.out_proj = nn.Linear(hidden, hidden)
            self.attn_ln = nn.LayerNorm(hidden, eps=ln_eps)
            self.fc1 = nn.Linear(hidden, inter)
            self.fc2 = nn.Linear(inter, hidden)
            self.ffn_ln = nn.LayerNorm(hidden, eps=ln_eps)

        def __call__(self, x: mx.array, attn_bias: mx.array) -> mx.array:
            b, s, _ = x.shape
            q = self.q(x).reshape(b, s, num_heads, head_dim).transpose(0, 2, 1, 3)
            k = self.k(x).reshape(b, s, num_heads, head_dim).transpose(0, 2, 1, 3)
            v = self.v(x).reshape(b, s, num_heads, head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=head_dim**-0.5, mask=attn_bias
            )
            attn = attn.transpose(0, 2, 1, 3).reshape(b, s, hidden)
            x = self.attn_ln(x + self.out_proj(attn))
            ff = self.fc2(nn.gelu(self.fc1(x)))
            return self.ffn_ln(x + ff)

    class BertEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.word_emb = nn.Embedding(int(cfg["vocab_size"]), hidden)
            self.pos_emb = nn.Embedding(int(cfg["max_position_embeddings"]), hidden)
            self.tok_emb = nn.Embedding(int(cfg["type_vocab_size"]), hidden)
            self.emb_ln = nn.LayerNorm(hidden, eps=ln_eps)
            self.layers = [BertLayer() for _ in range(num_layers)]

        def __call__(self, ids: mx.array, mask: mx.array) -> mx.array:
            b, s = ids.shape
            pos = mx.arange(s)[None, :]
            tok = mx.zeros((b, s), dtype=ids.dtype)
            x = self.emb_ln(self.word_emb(ids) + self.pos_emb(pos) + self.tok_emb(tok))
            # Additive bias mask broadcastable to (B, 1, 1, S)
            bias = (1.0 - mask.astype(x.dtype)) * mx.array(-1e4, dtype=x.dtype)
            bias = bias[:, None, None, :]
            for layer in self.layers:
                x = layer(x, bias)
            cls = x[:, 0, :]
            norm = mx.sqrt(mx.sum(cls * cls, axis=-1, keepdims=True) + 1e-12)
            return cls / norm

    def load_weights_fp16(model: BertEncoder, st_path: Path) -> None:
        raw: dict[str, Any] = {}
        with safe_open(str(st_path), framework="np") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)

        def arr(key: str) -> mx.array:
            return mx.array(raw[key].astype(np.float16))

        weights: list[tuple[str, mx.array]] = [
            ("word_emb.weight", arr("embeddings.word_embeddings.weight")),
            ("pos_emb.weight", arr("embeddings.position_embeddings.weight")),
            ("tok_emb.weight", arr("embeddings.token_type_embeddings.weight")),
            ("emb_ln.weight", arr("embeddings.LayerNorm.weight")),
            ("emb_ln.bias", arr("embeddings.LayerNorm.bias")),
        ]
        for i in range(num_layers):
            p = f"encoder.layer.{i}"
            weights.extend(
                [
                    (f"layers.{i}.q.weight", arr(f"{p}.attention.self.query.weight")),
                    (f"layers.{i}.q.bias", arr(f"{p}.attention.self.query.bias")),
                    (f"layers.{i}.k.weight", arr(f"{p}.attention.self.key.weight")),
                    (f"layers.{i}.k.bias", arr(f"{p}.attention.self.key.bias")),
                    (f"layers.{i}.v.weight", arr(f"{p}.attention.self.value.weight")),
                    (f"layers.{i}.v.bias", arr(f"{p}.attention.self.value.bias")),
                    (f"layers.{i}.out_proj.weight", arr(f"{p}.attention.output.dense.weight")),
                    (f"layers.{i}.out_proj.bias", arr(f"{p}.attention.output.dense.bias")),
                    (f"layers.{i}.attn_ln.weight", arr(f"{p}.attention.output.LayerNorm.weight")),
                    (f"layers.{i}.attn_ln.bias", arr(f"{p}.attention.output.LayerNorm.bias")),
                    (f"layers.{i}.fc1.weight", arr(f"{p}.intermediate.dense.weight")),
                    (f"layers.{i}.fc1.bias", arr(f"{p}.intermediate.dense.bias")),
                    (f"layers.{i}.fc2.weight", arr(f"{p}.output.dense.weight")),
                    (f"layers.{i}.fc2.bias", arr(f"{p}.output.dense.bias")),
                    (f"layers.{i}.ffn_ln.weight", arr(f"{p}.output.LayerNorm.weight")),
                    (f"layers.{i}.ffn_ln.bias", arr(f"{p}.output.LayerNorm.bias")),
                ]
            )
        model.load_weights(weights)
        mx.eval(model.parameters())

    results: list[dict[str, Any]] = []
    model_id = "BAAI/bge-small-en-v1.5"
    try:
        tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        tok.enable_truncation(max_length=128)
        tok.enable_padding(length=128, pad_id=0)
        encs = tok.encode_batch(CORPUS_128)
        ids_np = np.array([e.ids for e in encs], dtype=np.int32)
        msk_np = np.array([e.attention_mask for e in encs], dtype=np.int32)

        model = BertEncoder()
        load_weights_fp16(model, snap / "model.safetensors")

        # Cosine fidelity check vs PyTorch FP32 reference (via converter/.venv)
        cos_note = ""
        min_cos_ref: float | None = None
        if CONVERTER_PY.is_file():
            try:
                sample_mlx = np.array(
                    model(mx.array(ids_np[:8]), mx.array(msk_np[:8])).astype(mx.float32)
                )
                ref_script = (
                    "import json, sys, numpy as np, torch\n"
                    "from transformers import AutoTokenizer, AutoModel\n"
                    "texts = json.loads(sys.stdin.read())\n"
                    "tok = AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5', local_files_only=True)\n"
                    "m = AutoModel.from_pretrained('BAAI/bge-small-en-v1.5', local_files_only=True).eval()\n"
                    "enc = tok(texts, padding='max_length', truncation=True, max_length=128, return_tensors='pt')\n"
                    "with torch.no_grad():\n"
                    "    out = m(**enc).last_hidden_state[:, 0]\n"
                    "    out = torch.nn.functional.normalize(out, p=2, dim=-1)\n"
                    "print(json.dumps(out.numpy().tolist()))\n"
                )
                ref_p = subprocess.run(
                    [str(CONVERTER_PY), "-c", ref_script],
                    input=json.dumps(CORPUS_128[:8]),
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=True,
                )
                ref_np = np.array(json.loads(ref_p.stdout), dtype=np.float32)
                cos = (sample_mlx * ref_np).sum(axis=-1)
                min_cos_ref = float(cos.min())
                cos_note = f", min_cos_vs_fp32={min_cos_ref:.6f}"
                print(
                    f"  MLX FP16 loaded (mlx={mx.__version__}, device={mx.default_device()}{cos_note})",
                    flush=True,
                )
            except Exception as cex:
                print(f"  MLX FP16 loaded (cos check skipped: {cex})", flush=True)

        ids_all = mx.array(ids_np)
        msk_all = mx.array(msk_np)
        mx.eval(ids_all, msk_all)

        # Warmup
        for _ in range(5):
            y = model(ids_all[:8], msk_all[:8])
            mx.eval(y)

        for bs in batch_sizes:
            passes = 10 if bs >= 8 else 4
            sampler.reset()
            t0 = time.perf_counter()
            count = 0
            for _ in range(passes):
                for i in range(0, len(CORPUS_128), bs):
                    vec = model(ids_all[i : i + bs], msk_all[i : i + bs])
                    mx.eval(vec)
                    count += min(bs, len(CORPUS_128) - i)
            elapsed = time.perf_counter() - t0
            pwr = sampler.sample_delta()
            throughput = count / elapsed if elapsed > 0 else 0.0
            ms_per_item = (elapsed * 1000.0) / count if count > 0 else 0.0
            results.append(
                {
                    "engine": "MLX (Metal GPU FP16)",
                    "model": model_id,
                    "model_match": "exact",
                    "device": f"Metal GPU ({mx.default_device()})",
                    "precision": "FP16",
                    "batch_size": bs,
                    "seq_len": 128,
                    "items_processed": count,
                    "elapsed_secs": round(elapsed, 4),
                    "throughput_emb_per_sec": round(throughput, 2),
                    "latency_ms_per_item": round(ms_per_item, 3),
                    "gpu_power_watts": round_opt(pwr["gpu_power_watts"], 3),
                    "ane_power_watts": round_opt(pwr["ane_power_watts"], 3),
                    "cpu_power_watts": round_opt(pwr["cpu_power_watts"], 3),
                    "min_cos_vs_fp32": round_opt(min_cos_ref, 6),
                    "notes": f"native mlx {mx.__version__} BertEncoder w/ scaled_dot_product_attention, fp16, padding=max_length=128{cos_note}",
                    "status": "ok",
                }
            )
            print(
                f"  b={bs:<2d}: {throughput:8.1f} emb/s | {ms_per_item:6.3f} ms/item | "
                f"GPU {fmt_num(pwr['gpu_power_watts'], '.2f', ' W')}",
                flush=True,
            )
    except Exception as exc:
        print(f"  [SKIP] MLX execution error: {exc}", flush=True)
        return [
            {
                "engine": "MLX (Metal GPU FP16)",
                "model": model_id,
                "status": "skipped",
                "reason": f"mlx execution error: {exc}",
            }
        ]
    return results


def bench_ollama_embed(
    ollama_url: str,
    model: str,
    sampler: IOReportPowerSampler,
    batch_sizes: list[int],
) -> list[dict[str, Any]]:
    import requests

    print(f"\n[Part 1.4] Ollama /api/embed ({model}, Metal GPU)...", flush=True)
    sess = requests.Session()
    results: list[dict[str, Any]] = []

    # Warmup
    try:
        r = sess.post(
            f"{ollama_url}/api/embed",
            json={"model": model, "input": CORPUS_128[:8], "keep_alive": "10m"},
            timeout=60,
        )
        r.raise_for_status()
        dim = len(r.json()["embeddings"][0])
    except Exception as exc:
        return [
            {
                "engine": "Ollama (Metal GPU)",
                "model": model,
                "status": "skipped",
                "reason": f"warmup /api/embed failed: {exc}",
            }
        ]

    for bs in batch_sizes:
        passes = 3 if bs >= 8 else 1
        sampler.reset()
        t0 = time.perf_counter()
        count = 0
        for _ in range(passes):
            for i in range(0, len(CORPUS_128), bs):
                chunk = CORPUS_128[i : i + bs]
                r = sess.post(
                    f"{ollama_url}/api/embed",
                    json={"model": model, "input": chunk, "keep_alive": "10m"},
                    timeout=60,
                )
                r.raise_for_status()
                count += len(r.json()["embeddings"])
        elapsed = time.perf_counter() - t0
        pwr = sampler.sample_delta()
        throughput = count / elapsed if elapsed > 0 else 0.0
        ms_per_item = (elapsed * 1000.0) / count if count > 0 else 0.0
        results.append(
            {
                "engine": f"Ollama ({model})",
                "model": model,
                "model_match": "different_arch (bge-small not in Ollama registry)",
                "dim": dim,
                "device": "Metal GPU (Ollama)",
                "precision": "GGUF default",
                "batch_size": bs,
                "seq_len": "dynamic",
                "items_processed": count,
                "elapsed_secs": round(elapsed, 4),
                "throughput_emb_per_sec": round(throughput, 2),
                "latency_ms_per_item": round(ms_per_item, 3),
                "gpu_power_watts": round_opt(pwr["gpu_power_watts"], 3),
                "ane_power_watts": round_opt(pwr["ane_power_watts"], 3),
                "cpu_power_watts": round_opt(pwr["cpu_power_watts"], 3),
                "notes": f"HTTP localhost /api/embed, keep_alive=10m, dim={dim}",
                "status": "ok",
            }
        )
        print(
            f"  b={bs:<2d}: {throughput:8.1f} emb/s | {ms_per_item:6.3f} ms/item | "
            f"GPU {fmt_num(pwr['gpu_power_watts'], '.2f', ' W')}",
            flush=True,
        )
    return results


def bench_ane_sidecar(sampler: IOReportPowerSampler) -> list[dict[str, Any]]:
    print("\n[Part 1.5] ane-sidecar (Apple Neural Engine via CoreML)...", flush=True)
    configs = [
        ("ane-sidecar CoreML GPU b=1 s=128", "bge-small-en-v1.5", 1, 128, "FP16", "gpu"),
        ("ane-sidecar ANE FP16 b=1 s=128", "bge-small-en-v1.5", 1, 128, "FP16", "ane"),
        ("ane-sidecar ANE FP16 b=8 s=128", "bge-small-en-v1.5", 8, 128, "FP16", "ane"),
        ("ane-sidecar ANE INT8 b=1 s=128", "bge-small-en-v1.5-int8", 1, 128, "W8A16 INT8", "ane"),
        ("ane-sidecar ANE INT8 b=8 s=128", "bge-small-en-v1.5-int8", 8, 128, "W8A16 INT8", "ane"),
        ("ane-sidecar ANE FP16 Peak b=8 s=64", "bge-small-en-v1.5", 8, 64, "FP16", "ane"),
    ]
    results: list[dict[str, Any]] = []
    for label, model_name, bs, seq_len, prec, compute in configs:
        cmd = [
            str(BIN),
            "bench",
            "--model",
            model_name,
            "--seq-len",
            str(seq_len),
            "--batch-size",
            str(bs),
            "--workers",
            "1",
            "--compute",
            compute,
            "--warmup",
            "10",
            "--duration-secs",
            "4",
            "--json",
        ]
        device_label = "Metal GPU (CoreML)" if compute == "gpu" else "Apple Neural Engine (CoreML)"
        try:
            sampler.reset()
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
            pwr = sampler.sample_delta()
            data = parse_last_json_obj(proc.stdout)
            internal_w = data.get("gpu_power_watts")
            ext_w = pwr["gpu_power_watts"]
            row = {
                "engine": label,
                "model": f"{model_name} (BAAI/bge-small-en-v1.5)",
                "model_match": "exact",
                "device": device_label,
                "precision": prec,
                "batch_size": bs,
                "seq_len": seq_len,
                "items_processed": data.get("items_processed"),
                "elapsed_secs": round(float(data.get("elapsed_secs", 0.0)), 4),
                "throughput_emb_per_sec": round(float(data.get("throughput_per_sec", 0.0)), 2),
                "latency_ms_per_item": round(float(data.get("avg_item_ms", 0.0)), 3),
                "batch_avg_ms": round(float(data.get("avg_ms", 0.0)), 3),
                "batch_p95_ms": round(float(data.get("p95_ms", 0.0)), 3),
                "gpu_power_watts": round_opt(internal_w, 3),
                "gpu_power_watts_external_ioreport": round_opt(ext_w, 3),
                "ane_op_pct": round_opt(data.get("ane_op_pct"), 2),
                "ane_cost_pct": round_opt(data.get("ane_cost_pct"), 2),
                "gpu_op_pct": round_opt(data.get("gpu_op_pct"), 2),
                "avg_gpu_util_pct": round_opt(data.get("avg_gpu_util_pct"), 2),
                "notes": "internal gpu_power_watts measured strictly inside timed loop; external includes load+warmup",
                "status": "ok",
            }
            results.append(row)
            print(
                f"  {label:<36s}: {row['throughput_emb_per_sec']:8.1f} emb/s | "
                f"{row['latency_ms_per_item']:6.3f} ms/item | "
                f"GPU {fmt_num(internal_w, '.2f', ' W')} | ANE ops {fmt_num(row['ane_op_pct'], '.1f', '%')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [ERROR] {label}: {exc}", flush=True)
            results.append(
                {
                    "engine": label,
                    "model": model_name,
                    "batch_size": bs,
                    "seq_len": seq_len,
                    "status": "error",
                    "reason": str(exc),
                }
            )
    return results


# ---------------------------------------------------------------------------
# Part 2 — Real Foreground Ollama LLM tokens/sec Under Background Indexing
# ---------------------------------------------------------------------------
def ollama_generate_trial(
    sess: Any,
    ollama_url: str,
    llm_model: str,
    num_predict: int,
    sampler: IOReportPowerSampler,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": llm_model,
        "prompt": LLM_PROMPT,
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "options": {
            "num_predict": num_predict,
            "seed": 42,
            "temperature": 0,
        },
    }
    sampler.reset()
    t0 = time.perf_counter()
    r = sess.post(f"{ollama_url}/api/generate", json=body, timeout=180)
    r.raise_for_status()
    wall_s = time.perf_counter() - t0
    pwr = sampler.sample_delta()
    data = r.json()

    eval_count = int(data.get("eval_count", 0))
    eval_dur_ns = int(data.get("eval_duration", 0))
    prompt_eval_count = int(data.get("prompt_eval_count", 0))
    prompt_eval_dur_ns = int(data.get("prompt_eval_duration", 0))

    tok_s = eval_count / (eval_dur_ns / 1e9) if eval_dur_ns > 0 else 0.0
    prompt_tok_s = (
        prompt_eval_count / (prompt_eval_dur_ns / 1e9) if prompt_eval_dur_ns > 0 else 0.0
    )
    return {
        "eval_count": eval_count,
        "eval_duration_s": round(eval_dur_ns / 1e9, 4),
        "tokens_per_sec": round(tok_s, 3),
        "prompt_eval_count": prompt_eval_count,
        "prompt_tokens_per_sec": round(prompt_tok_s, 2),
        "wall_secs": round(wall_s, 4),
        "gpu_power_watts": round_opt(pwr["gpu_power_watts"], 3),
        "ane_power_watts": round_opt(pwr["ane_power_watts"], 3),
        "cpu_power_watts": round_opt(pwr["cpu_power_watts"], 3),
    }


def wait_for_ane_ready(proc: subprocess.Popen[str], timeout_s: float = 25.0) -> list[str]:
    """Read stderr lines until ane-sidecar reports 'loaded CoreML model'."""
    lines: list[str] = []
    ready_ev = threading.Event()

    def reader() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            lines.append(line.rstrip())
            if "loaded CoreML model" in line:
                ready_ev.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    ready_ev.wait(timeout=timeout_s)
    # Small cushion for warmup iterations to finish and enter the timed loop
    time.sleep(0.5)
    return lines


def run_part2_contention(
    ollama_url: str,
    llm_model: str,
    embed_model: str,
    embed_ready: bool,
    embed_skip_reason: str,
    trials: int,
    num_predict: int,
    sampler: IOReportPowerSampler,
) -> dict[str, Any]:
    import requests
    import tempfile

    print(
        f"\n[Part 2] KILLER DEMO — Foreground Ollama LLM ({llm_model}, {num_predict} tok, {trials} trials)",
        flush=True,
    )
    sess = requests.Session()

    # Warm up foreground LLM
    print(f"  Warming up {llm_model}...", flush=True)
    r = sess.post(
        f"{ollama_url}/api/generate",
        json={
            "model": llm_model,
            "prompt": "Hello in one sentence.",
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {"num_predict": 32, "seed": 42, "temperature": 0},
        },
        timeout=180,
    )
    r.raise_for_status()

    if embed_ready:
        print(f"  Warming up {embed_model}...", flush=True)
        r = sess.post(
            f"{ollama_url}/api/embed",
            json={"model": embed_model, "input": CORPUS_128[:8], "keep_alive": "15m"},
            timeout=120,
        )
        r.raise_for_status()

    scenarios: list[dict[str, Any]] = []
    skipped_scenarios: list[dict[str, str]] = []

    def record_scenario(
        name: str,
        bg_desc: str,
        trial_rows: list[dict[str, Any]],
        bg_metrics: dict[str, Any],
        baseline_tps: float | None,
    ) -> dict[str, Any]:
        tps_vals = [t["tokens_per_sec"] for t in trial_rows]
        w_vals = [t["gpu_power_watts"] for t in trial_rows if t["gpu_power_watts"] is not None]
        mean_tps = statistics.mean(tps_vals)
        delta_pct = (
            ((mean_tps - baseline_tps) / baseline_tps) * 100.0
            if baseline_tps and baseline_tps > 0
            else 0.0
        )
        entry = {
            "scenario": name,
            "background": bg_desc,
            "trials": trial_rows,
            "tokens_per_sec": stats_summary(tps_vals),
            "gpu_power_watts": stats_summary(w_vals) if w_vals else None,
            "delta_vs_solo_pct": round(delta_pct, 2),
            "background_metrics": bg_metrics,
        }
        scenarios.append(entry)
        w_mean = statistics.mean(w_vals) if w_vals else None
        print(
            f"  => {name:<54s}: {mean_tps:6.2f} tok/s ({delta_pct:+6.1f}%) | "
            f"GPU {fmt_num(w_mean, '.2f', ' W')} | trials={[round(x, 2) for x in tps_vals]}",
            flush=True,
        )
        return entry

    # Scenario 1: Solo Baseline
    print("\n  [2.1] Ollama LLM Solo (Baseline)...", flush=True)
    time.sleep(1.5)
    solo_trials = [
        ollama_generate_trial(sess, ollama_url, llm_model, num_predict, sampler)
        for _ in range(trials)
    ]
    solo_entry = record_scenario(
        "Ollama LLM Solo (Baseline)",
        "None",
        solo_trials,
        {},
        None,
    )
    baseline_tps = solo_entry["tokens_per_sec"]["mean"]

    # Scenario 2: Ollama LLM + Background Ollama Embedding (if pulled)
    if embed_ready:
        print(f"\n  [2.2] Ollama LLM + Background Ollama Embed ({embed_model}, GPU)...", flush=True)
        stop_ev = threading.Event()
        bg_lock = threading.Lock()
        bg_stats = {"embedded": 0, "requests": 0, "errors": 0}

        def ollama_bg_loop() -> None:
            bg_sess = requests.Session()
            idx = 0
            while not stop_ev.is_set():
                chunk = CORPUS_128[idx : idx + 8]
                idx = (idx + 8) % len(CORPUS_128)
                if len(chunk) < 8:
                    chunk = CORPUS_128[:8]
                try:
                    resp = bg_sess.post(
                        f"{ollama_url}/api/embed",
                        json={"model": embed_model, "input": chunk, "keep_alive": "15m"},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    n = len(resp.json().get("embeddings", []))
                    with bg_lock:
                        bg_stats["embedded"] += n
                        bg_stats["requests"] += 1
                except Exception:
                    with bg_lock:
                        bg_stats["errors"] += 1

        time.sleep(1.5)
        bg_thread = threading.Thread(target=ollama_bg_loop, daemon=True)
        bg_thread.start()
        time.sleep(1.0)
        bg_embed_start_emb = bg_stats["embedded"]
        t_bg0 = time.perf_counter()
        gpu_bg_trials = [
            ollama_generate_trial(sess, ollama_url, llm_model, num_predict, sampler)
            for _ in range(trials)
        ]
        t_bg_dt = time.perf_counter() - t_bg0
        bg_embed_during = bg_stats["embedded"] - bg_embed_start_emb
        stop_ev.set()
        bg_thread.join(timeout=15)

        record_scenario(
            f"Ollama LLM + Ollama Embed ({embed_model}, GPU)",
            f"Continuous /api/embed (batch=8, {embed_model}) on Metal GPU",
            gpu_bg_trials,
            {
                "bg_embeddings_during_trials": bg_embed_during,
                "bg_window_secs": round(t_bg_dt, 3),
                "bg_throughput_emb_per_sec": round(bg_embed_during / t_bg_dt, 2) if t_bg_dt > 0 else 0.0,
                "bg_errors": bg_stats["errors"],
            },
            baseline_tps,
        )
    else:
        skipped_scenarios.append(
            {
                "scenario": f"Ollama LLM + Ollama Embed ({embed_model}, GPU)",
                "reason": embed_skip_reason,
            }
        )
        print(f"\n  [2.2] SKIP Ollama Embed ({embed_model}): {embed_skip_reason}", flush=True)

    # Scenario 3: Ollama LLM + Background PyTorch MPS Embedding (same bge-small-en-v1.5, Metal GPU)
    if CONVERTER_PY.is_file():
        print("\n  [2.3] Ollama LLM + PyTorch MPS Embed (bge-small, b=8, GPU)...", flush=True)
        time.sleep(1.5)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump({"texts": CORPUS_128, "batch_size": 8, "max_len": 128}, tf)
            mps_cfg = tf.name
        mps_worker = f'''
import json, signal, sys, time
import torch
from transformers import AutoTokenizer, AutoModel

cfg = json.loads(open({mps_cfg!r}).read())
stop = False
def _h(sig, frame):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _h)
signal.signal(signal.SIGINT, _h)

tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", torch_dtype=torch.float16, local_files_only=True).to("mps").eval()
enc = tok(cfg["texts"], padding="max_length", truncation=True, max_length=cfg["max_len"], return_tensors="pt")
ids_all = enc["input_ids"].to("mps")
msk_all = enc["attention_mask"].to("mps")
bs = cfg["batch_size"]

with torch.no_grad():
    for _ in range(3):
        out = model(input_ids=ids_all[:bs], attention_mask=msk_all[:bs]).last_hidden_state[:, 0]
    torch.mps.synchronize()

print(json.dumps({{"event": "ready"}}), flush=True)
count = 0
t0 = time.perf_counter()
idx = 0
with torch.no_grad():
    while not stop:
        sl_i = ids_all[idx:idx+bs]
        sl_m = msk_all[idx:idx+bs]
        out = model(input_ids=sl_i, attention_mask=sl_m).last_hidden_state[:, 0]
        _ = torch.nn.functional.normalize(out, p=2, dim=-1)
        torch.mps.synchronize()
        count += sl_i.shape[0]
        idx = (idx + bs) % len(cfg["texts"])
dt = time.perf_counter() - t0
print(json.dumps({{"event": "done", "count": count, "elapsed": dt, "emb_per_sec": count/dt if dt>0 else 0}}), flush=True)
'''
        mps_proc = subprocess.Popen(
            [str(CONVERTER_PY), "-c", mps_worker],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        mps_bg_metrics: dict[str, Any] = {}
        try:
            assert mps_proc.stdout is not None
            ready_line = mps_proc.stdout.readline()
            if not ready_line:
                err = mps_proc.stderr.read()[-400:] if mps_proc.stderr else ""
                raise RuntimeError(f"PyTorch MPS bg worker failed: {err}")
            time.sleep(0.5)
            mps_trials = [
                ollama_generate_trial(sess, ollama_url, llm_model, num_predict, sampler)
                for _ in range(trials)
            ]
            mps_proc.terminate()
            out_rest, _ = mps_proc.communicate(timeout=15)
            try:
                d = parse_last_json_obj(out_rest)
                mps_bg_metrics = {
                    "bg_model": "BAAI/bge-small-en-v1.5 (PyTorch MPS FP16)",
                    "bg_batch_size": 8,
                    "bg_seq_len": 128,
                    "bg_throughput_emb_per_sec": round(float(d.get("emb_per_sec", 0.0)), 2),
                    "bg_items_processed": int(d.get("count", 0)),
                    "bg_duration_secs": round(float(d.get("elapsed", 0.0)), 3),
                }
            except Exception:
                mps_bg_metrics = {"bg_model": "BAAI/bge-small-en-v1.5 (PyTorch MPS FP16)"}
            record_scenario(
                "Ollama LLM + PyTorch MPS (bge-small, b=8, GPU)",
                "Continuous PyTorch MPS FP16 embedding (b=8, s=128) on Metal GPU",
                mps_trials,
                mps_bg_metrics,
                baseline_tps,
            )
        except Exception as exc:
            skipped_scenarios.append(
                {
                    "scenario": "Ollama LLM + PyTorch MPS (bge-small, b=8, GPU)",
                    "reason": str(exc),
                }
            )
            print(f"  [SKIP] PyTorch MPS bg: {exc}", flush=True)
        finally:
            if mps_proc.poll() is None:
                mps_proc.terminate()
                try:
                    mps_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    mps_proc.kill()
            try:
                os.unlink(mps_cfg)
            except OSError:
                pass

    # Scenarios 4, 5, 6: Ollama LLM + Background ane-sidecar (CoreML GPU, ANE b=1, ANE b=8)
    ane_configs = [
        (
            "Ollama LLM + ane-sidecar CoreML GPU (b=1, s=128)",
            "bge-small-en-v1.5",
            1,
            128,
            "gpu",
        ),
        (
            "Ollama LLM + ane-sidecar ANE (int8, b=1, s=128)",
            "bge-small-en-v1.5-int8",
            1,
            128,
            "ane",
        ),
        (
            "Ollama LLM + ane-sidecar ANE (int8, b=8, s=128)",
            "bge-small-en-v1.5-int8",
            8,
            128,
            "ane",
        ),
    ]
    for label, model_name, bs, seq_len, compute in ane_configs:
        print(f"\n  [2.x] {label}...", flush=True)
        time.sleep(1.5)
        est_trial_s = max(solo_entry["trials"][0]["wall_secs"] * 1.4, 3.0)
        bg_dur = max(int(est_trial_s * trials) + 6, 18)

        proc = subprocess.Popen(
            [
                str(BIN),
                "bench",
                "--model",
                model_name,
                "--seq-len",
                str(seq_len),
                "--batch-size",
                str(bs),
                "--workers",
                "1",
                "--compute",
                compute,
                "--warmup",
                "10",
                "--duration-secs",
                str(bg_dur),
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        bg_metrics: dict[str, Any] = {}
        try:
            wait_for_ane_ready(proc, timeout_s=25.0)
            if proc.poll() is not None:
                raise RuntimeError(f"ane-sidecar exited early with rc={proc.returncode}")
            ane_trials = [
                ollama_generate_trial(sess, ollama_url, llm_model, num_predict, sampler)
                for _ in range(trials)
            ]
            try:
                stdout_str, _ = proc.communicate(timeout=max(bg_dur + 5, 10))
                ane_data = parse_last_json_obj(stdout_str)
                bg_metrics = {
                    "bg_model": model_name,
                    "bg_compute": compute,
                    "bg_batch_size": bs,
                    "bg_seq_len": seq_len,
                    "bg_throughput_emb_per_sec": round(
                        float(ane_data.get("throughput_per_sec", 0.0)), 2
                    ),
                    "bg_avg_item_ms": round(float(ane_data.get("avg_item_ms", 0.0)), 3),
                    "bg_ane_op_pct": round_opt(ane_data.get("ane_op_pct"), 2),
                    "bg_gpu_op_pct": round_opt(ane_data.get("gpu_op_pct"), 2),
                    "bg_duration_secs": round(float(ane_data.get("elapsed_secs", 0.0)), 3),
                }
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
                bg_metrics = {"bg_model": model_name, "bg_compute": compute, "bg_note": "terminated after trials"}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

        record_scenario(
            label,
            f"Continuous ane-sidecar bench ({model_name}, {compute}, b={bs}, s={seq_len})",
            ane_trials,
            bg_metrics,
            baseline_tps,
        )

    return {
        "llm_model": llm_model,
        "embed_model_competitor": embed_model,
        "num_predict": num_predict,
        "trials_per_scenario": trials,
        "seed": 42,
        "temperature": 0,
        "prompt": LLM_PROMPT,
        "scenarios": scenarios,
        "skipped_scenarios": skipped_scenarios,
    }


# ---------------------------------------------------------------------------
# Pretty table printing
# ---------------------------------------------------------------------------
def print_tables(payload: dict[str, Any]) -> None:
    print("\n" + "=" * 98)
    print("PART 1 — SAME-MACHINE APPLE M4 STANDALONE HEAD-TO-HEAD (128 real code/text sentences)")
    print("=" * 98)
    hdr = f"{'Engine':<38s} {'Model':<24s} {'B':>3s} {'emb/s':>9s} {'ms/item':>9s} {'GPU W':>7s} {'Status'}"
    print(hdr)
    print("-" * len(hdr))
    for r in payload.get("part1_standalone", []):
        if r.get("status") != "ok":
            print(
                f"{r.get('engine','?'):<38s} {r.get('model','?'):<24s} {'-':>3s} {'-':>9s} {'-':>9s} {'-':>7s} "
                f"SKIP: {r.get('reason','')[:50]}"
            )
            continue
        model_short = str(r.get("model", ""))[:24]
        print(
            f"{r['engine']:<38s} {model_short:<24s} {r.get('batch_size', '-'):>3} "
            f"{r['throughput_emb_per_sec']:9.1f} {r['latency_ms_per_item']:9.3f} "
            f"{fmt_num(r.get('gpu_power_watts'), '.2f'):>7s} ok"
        )

    p2 = payload.get("part2_llm_contention")
    if p2 and p2.get("status") == "ok":
        print("\n" + "=" * 98)
        print(
            f"PART 2 — REAL FOREGROUND OLLAMA LLM ({p2['llm_model']}) TOKENS/SEC UNDER BACKGROUND INDEXING"
        )
        print("=" * 98)
        hdr2 = f"{'Scenario':<50s} {'tok/s':>8s} {'±std':>6s} {'vs Solo':>9s} {'GPU W':>7s} {'BG emb/s':>9s}"
        print(hdr2)
        print("-" * len(hdr2))
        for s in p2["scenarios"]:
            bg_emb = s.get("background_metrics", {}).get("bg_throughput_emb_per_sec")
            gw = s["gpu_power_watts"]["mean"] if s.get("gpu_power_watts") else None
            print(
                f"{s['scenario']:<50s} {s['tokens_per_sec']['mean']:8.2f} "
                f"{s['tokens_per_sec']['stdev']:6.2f} {s['delta_vs_solo_pct']:+8.1f}% "
                f"{fmt_num(gw, '.2f'):>7s} {fmt_num(bg_emb, '.1f'):>9s}"
            )
        for sk in p2.get("skipped_scenarios", []):
            print(f"  SKIP {sk['scenario']}: {sk['reason'][:90]}")
    elif p2:
        print(f"\n[Part 2] status={p2.get('status')} reason={p2.get('reason')}")
    print("=" * 98 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="ane-sidecar M4 head-to-head benchmark")
    parser.add_argument("--llm-model", default="qwen3.5-9b-abliterated:latest")
    parser.add_argument("--embed-model", default="all-minilm")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--num-predict", type=int, default=200)
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--skip-part2", action="store_true")
    parser.add_argument("--skip-fastembed", action="store_true")
    parser.add_argument("--skip-mps", action="store_true")
    parser.add_argument("--skip-mlx", action="store_true")
    parser.add_argument("--skip-ollama-embed", action="store_true", default=True)
    parser.add_argument("--include-ollama-embed", action="store_true")
    parser.add_argument("--mlx-skip-reason", default="skipped via CLI flag")
    parser.add_argument("--pull-timeout", type=int, default=90)
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()
    if args.include_ollama_embed:
        args.skip_ollama_embed = False

    sampler = IOReportPowerSampler()
    key_chans = [c for c in sampler.channels_found if "Energy" in c or c in ("ANE", "GPU", "DRAM")]
    print(
        f"IOReport GPU power sampler: available={sampler.available}"
        + (f" ({len(sampler.channels_found)} channels, key={key_chans})" if sampler.available else f" (err={sampler.error})"),
        flush=True,
    )

    ollama = OllamaServer()
    payload: dict[str, Any] = {
        "system": get_system_info(),
        "ioreport": {
            "available": sampler.available,
            "error": sampler.error,
            "channel_count": len(sampler.channels_found),
            "key_energy_channels": key_chans,
        },
        "part1_standalone": [],
        "part2_llm_contention": None,
    }

    try:
        need_ollama = (not args.skip_part2) or (not args.skip_part1 and not args.skip_ollama_embed)
        ollama_ok = False
        ollama_err = ""
        embed_ready = False
        embed_msg = ""
        llm_ready = False
        llm_msg = ""

        if need_ollama:
            ollama_ok, ollama_info = ollama.start()
            if ollama_ok:
                print(f"[Ollama] running dedicated server at {ollama.base_url}", flush=True)
                if not args.skip_ollama_embed:
                    embed_ready, embed_msg = ollama.pull(args.embed_model, timeout_secs=args.pull_timeout)
                    print(f"[Ollama] embed model: {embed_msg}", flush=True)
                else:
                    embed_msg = "skipped via --skip-ollama-embed"
                if not args.skip_part2:
                    llm_ready, llm_msg = ollama.pull(args.llm_model, timeout_secs=args.pull_timeout)
                    print(f"[Ollama] LLM model: {llm_msg}", flush=True)
            else:
                ollama_err = ollama_info
                print(f"[Ollama] unavailable: {ollama_err}", flush=True)

        if not args.skip_part1:
            if not args.skip_fastembed:
                payload["part1_standalone"].extend(bench_fastembed(sampler, [1, 8, 32]))
            if not args.skip_mps:
                payload["part1_standalone"].extend(bench_pytorch_mps(sampler, [1, 8]))
            if not args.skip_mlx:
                payload["part1_standalone"].extend(bench_mlx(sampler, [1, 8]))
            else:
                payload["part1_standalone"].append(
                    {
                        "engine": "MLX (Metal GPU)",
                        "model": "BAAI/bge-small-en-v1.5",
                        "status": "skipped",
                        "reason": args.mlx_skip_reason,
                    }
                )
            if not args.skip_ollama_embed:
                if ollama_ok and embed_ready:
                    payload["part1_standalone"].extend(
                        bench_ollama_embed(ollama.base_url, args.embed_model, sampler, [1, 8, 32])
                    )
                else:
                    payload["part1_standalone"].append(
                        {
                            "engine": f"Ollama ({args.embed_model})",
                            "model": args.embed_model,
                            "status": "skipped",
                            "reason": ollama_err or embed_msg or f"model {args.embed_model} not available",
                        }
                    )
            payload["part1_standalone"].extend(bench_ane_sidecar(sampler))

        if not args.skip_part2:
            if ollama_ok and llm_ready:
                p2 = run_part2_contention(
                    ollama.base_url,
                    args.llm_model,
                    args.embed_model,
                    embed_ready,
                    ollama_err or embed_msg,
                    args.trials,
                    args.num_predict,
                    sampler,
                )
                p2["status"] = "ok"
                payload["part2_llm_contention"] = p2
            else:
                reason = ollama_err or llm_msg or f"llm_ready={llm_ready}"
                payload["part2_llm_contention"] = {"status": "skipped", "reason": reason}

    finally:
        ollama.stop()
        sampler.close()
        print("[Cleanup] stopped temporary Ollama server and closed IOReport.", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results to {out_path}", flush=True)
    print_tables(payload)


if __name__ == "__main__":
    main()
