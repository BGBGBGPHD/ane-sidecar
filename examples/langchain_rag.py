#!/usr/bin/env python3
"""Minimal local RAG retrieval + ANE reranking example using LangChain.

Uses `langchain_openai.OpenAIEmbeddings` pointed at the local ANE-Sidecar
OpenAI-compatible endpoint (`http://127.0.0.1:8765/v1`) and a lightweight
stdlib helper calling `POST /v1/rerank`.

Start the server first:
    ane-sidecar serve --host 127.0.0.1 --port 8765

Install dependency:
    pip install langchain-openai
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.error
import urllib.request
from typing import Any

BASE_URL = os.environ.get("ANE_SIDECAR_URL", "http://127.0.0.1:8765").rstrip("/")
EMBED_MODEL = os.environ.get("ANE_EMBED_MODEL", "bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("ANE_RERANK_MODEL", "ms-marco-minilm-l6")

CORPUS = [
    "ane-sidecar compiles CoreML .mlpackage models at runtime with zero Xcode dependency.",
    "Multi-function CoreML models avoid the EnumeratedShapes ANE fallback on Apple Silicon.",
    "MLComputePlan audits confirm how many ops execute on ANE vs CPU vs GPU.",
    "SQLite FTS5 provides BM25 keyword search fused with vector search via RRF.",
    "The MCP stdio server exposes ane_search, ane_index_path, ane_rerank, and ane_status.",
    "Pour-over coffee tastes best with water around 93C and a medium-fine grind.",
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def ane_rerank(
    query: str,
    documents: list[str],
    top_n: int = 3,
    *,
    base_url: str = BASE_URL,
    model: str = RERANK_MODEL,
) -> list[dict[str, Any]]:
    """Call ANE-Sidecar's Cohere/Jina-compatible `/v1/rerank` endpoint."""
    url = f"{base_url.rstrip('/')}/v1/rerank"
    body = json.dumps(
        {
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach ane-sidecar at {base_url} ({exc.reason}). "
            "Start it with: ane-sidecar serve --host 127.0.0.1 --port 8765"
        ) from exc
    return payload.get("results", [])


def main() -> int:
    try:
        from langchain_openai import OpenAIEmbeddings
    except ImportError:
        print(
            "Missing dependency: 'langchain-openai'.\n"
            "Install it with:\n"
            "  pip install langchain-openai\n"
            "or with uv:\n"
            "  uv pip install langchain-openai",
            file=sys.stderr,
        )
        return 1

    # `check_embedding_ctx_length=False` is critical for local OpenAI-compatible
    # servers so LangChain sends raw strings instead of tiktoken integer ID arrays.
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        base_url=f"{BASE_URL}/v1",
        api_key="ane-local",
        check_embedding_ctx_length=False,
    )

    query = "How does ane-sidecar verify ops run on the Neural Engine instead of GPU?"
    print(f"=== LangChain + ANE-Sidecar Local RAG ({BASE_URL}) ===")
    print(f"Query: {query}\n")

    try:
        doc_vectors = embeddings.embed_documents(CORPUS)
        query_vector = embeddings.embed_query(query)
    except Exception as exc:
        print(
            f"Embedding call failed: {exc}\n"
            "Ensure ane-sidecar is running: ane-sidecar serve --host 127.0.0.1 --port 8765",
            file=sys.stderr,
        )
        return 1

    # Stage 1: Dense vector retrieval (top 4 candidates)
    scored = sorted(
        (
            (cosine_similarity(query_vector, vec), idx, text)
            for idx, (text, vec) in enumerate(zip(CORPUS, doc_vectors))
        ),
        key=lambda row: row[0],
        reverse=True,
    )
    candidates = scored[:4]

    print("[Stage 1] Dense embedding candidates (ANE):")
    for rank, (sim, idx, text) in enumerate(candidates, start=1):
        print(f"  {rank}. sim={sim:.4f} (doc {idx}) | {text}")

    # Stage 2: Cross-encoder rerank (ANE /v1/rerank)
    candidate_texts = [text for _, _, text in candidates]
    reranked = ane_rerank(query, candidate_texts, top_n=3)

    print("\n[Stage 2] Cross-encoder reranked results (ANE):")
    for rank, item in enumerate(reranked, start=1):
        text = (item.get("document") or {}).get("text", candidate_texts[item["index"]])
        print(f"  {rank}. score={item['relevance_score']:.4f} | {text}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
