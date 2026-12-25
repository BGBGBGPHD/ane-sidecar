#!/usr/bin/env python3
"""OpenAI Python SDK + ANE-Sidecar integration example.

Demonstrates:
  1. Single embedding via the official `openai` SDK
  2. Batch embeddings (float format) + cosine similarity check
  3. Matryoshka dimension truncation (`dimensions=128`)
  4. Base64-encoded float32 embeddings (`encoding_format="base64"`)
  5. Cross-encoder reranking via `POST /v1/rerank` (stdlib urllib)
  6. Live `MLComputePlan` ANE audit via `GET /v1/ane/audit` (stdlib urllib)

Start the server first:
    ane-sidecar serve --host 127.0.0.1 --port 8765

Install the OpenAI SDK:
    pip install openai
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import sys
import urllib.error
import urllib.request
from typing import Any

BASE_URL = os.environ.get("ANE_SIDECAR_URL", "http://127.0.0.1:8765").rstrip("/")
EMBED_MODEL = os.environ.get("ANE_EMBED_MODEL", "bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("ANE_RERANK_MODEL", "ms-marco-minilm-l6")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def decode_base64_f32(b64_str: str) -> list[float]:
    raw = base64.b64decode(b64_str)
    if len(raw) % 4 != 0:
        raise ValueError(f"Expected byte length divisible by 4, got {len(raw)}")
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


def http_json(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach ane-sidecar at {BASE_URL} ({exc.reason}). "
            "Start it with: ane-sidecar serve --host 127.0.0.1 --port 8765"
        ) from exc


def main() -> int:
    try:
        from openai import APIConnectionError, BadRequestError, OpenAI
    except ImportError:
        print(
            "Missing dependency: 'openai'.\n"
            "Install it with:\n"
            "  pip install openai\n"
            "or with uv:\n"
            "  uv pip install openai",
            file=sys.stderr,
        )
        return 1

    # Point the official OpenAI client at your local ANE-Sidecar server.
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key="ane-local")

    print(f"=== ANE-Sidecar OpenAI SDK Demo ({BASE_URL}) ===")

    try:
        # 1. Single embedding
        single = client.embeddings.create(
            model=EMBED_MODEL,
            input="Zero-GPU local embeddings on the Apple Neural Engine.",
        )
        vec0 = single.data[0].embedding
        print(f"\n[1] Single embedding: model={single.model}, dim={len(vec0)}, tokens={single.usage.total_tokens}")
        print(f"    first 4 floats: {[round(x, 5) for x in vec0[:4]]}")

        # 2. Batch embeddings (float format)
        texts = [
            "CoreML runs matrix multiplications on the Apple Neural Engine.",
            "Apple Silicon ANE accelerates transformer inference without using the Metal GPU.",
            "Classic Margherita pizza uses tomatoes, fresh mozzarella, and basil.",
        ]
        batch = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts,
            encoding_format="float",
        )
        vecs = [item.embedding for item in sorted(batch.data, key=lambda d: d.index)]
        print(f"\n[2] Batch embeddings: count={len(vecs)}, dim={len(vecs[0])}, tokens={batch.usage.total_tokens}")
        print(f"    sim(ane_0, ane_1)   = {cosine_similarity(vecs[0], vecs[1]):.4f}")
        print(f"    sim(ane_0, pizza_2) = {cosine_similarity(vecs[0], vecs[2]):.4f}")

        # 3. Matryoshka truncation (dimensions=128)
        matryoshka = client.embeddings.create(
            model=EMBED_MODEL,
            input="Truncated Matryoshka representation for compact vector indexes.",
            dimensions=128,
        )
        m_vec = matryoshka.data[0].embedding
        m_norm = math.sqrt(sum(x * x for x in m_vec))
        print(f"\n[3] Matryoshka (dimensions=128): dim={len(m_vec)}, l2_norm={m_norm:.4f}")

        # 4. Base64 encoding format
        b64_resp = client.embeddings.create(
            model=EMBED_MODEL,
            input="Compact base64 float32 wire format.",
            encoding_format="base64",
        )
        b64_payload = b64_resp.data[0].embedding
        if isinstance(b64_payload, str):
            decoded = decode_base64_f32(b64_payload)
            print(
                f"\n[4] Base64 embedding: chars={len(b64_payload)}, "
                f"decoded_dim={len(decoded)}, first 4={[round(x, 5) for x in decoded[:4]]}"
            )
        else:
            print(f"\n[4] Base64 embedding returned list of len={len(b64_payload)}")

    except APIConnectionError as exc:
        print(
            f"\nConnection error: {exc}\n"
            f"Make sure ane-sidecar is running:\n"
            f"  ane-sidecar serve --host 127.0.0.1 --port 8765",
            file=sys.stderr,
        )
        return 1
    except BadRequestError as exc:
        print(f"\nServer rejected request (HTTP 400): {exc}", file=sys.stderr)
        return 1

    # 5. ANE cross-encoder reranking (/v1/rerank)
    docs = [
        "How to bake sourdough bread with a Dutch oven.",
        "MLComputePlan verifies zero GPU ops for CoreML neural engine execution.",
        "PostgreSQL vacuum tuning guidelines for write-heavy workloads.",
    ]
    rerank = http_json(
        "POST",
        "/v1/rerank",
        {
            "model": RERANK_MODEL,
            "query": "verify Apple Neural Engine placement",
            "documents": docs,
            "top_n": 3,
            "return_documents": True,
        },
    )
    print(f"\n[5] Rerank (/v1/rerank): model={rerank.get('model')}, tokens={rerank.get('usage', {}).get('total_tokens')}")
    for item in rerank.get("results", []):
        doc_text = (item.get("document") or {}).get("text", docs[item["index"]])
        print(f"    idx={item['index']} score={item['relevance_score']:.4f} | {doc_text}")

    # 6. Live MLComputePlan audit (/v1/ane/audit)
    audit = http_json("GET", "/v1/ane/audit")
    print("\n[6] ANE Compute Plan Audit (/v1/ane/audit):")
    for role in ("embedder", "reranker"):
        report = audit.get(role)
        if not report:
            print(f"    {role}: not loaded")
            continue
        print(
            f"    {role}: ANE {report['ane_ops']}/{report['total_ops']} "
            f"({report['ane_op_pct']:.1f}% ops) | GPU {report['gpu_ops']} ops | CPU {report['cpu_ops']} ops"
        )
        print(f"      summary: {report.get('preferred_device_summary', '')}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
