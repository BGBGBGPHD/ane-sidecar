#!/usr/bin/env python3
"""Minimal local indexing & retrieval example using LlamaIndex.

Points `llama_index.embeddings.openai.OpenAIEmbedding` at the local
ANE-Sidecar server (`http://127.0.0.1:8765/v1`) and builds an in-memory
`VectorStoreIndex` with zero GPU usage.

Note: If your installed `llama-index-embeddings-openai` version rejects custom
model names via enum validation, install `llama-index-embeddings-openai-like`
and swap `OpenAIEmbedding` for `OpenAILikeEmbedding`.

Start the server first:
    ane-sidecar serve --host 127.0.0.1 --port 8765

Install dependencies:
    pip install llama-index-core llama-index-embeddings-openai
"""

from __future__ import annotations

import os
import sys

BASE_URL = os.environ.get("ANE_SIDECAR_URL", "http://127.0.0.1:8765").rstrip("/")
EMBED_MODEL = os.environ.get("ANE_EMBED_MODEL", "bge-small-en-v1.5")

DOCUMENTS = [
    "ane-sidecar is a pure-Rust local AI sidecar that runs embeddings and reranking on the Apple Neural Engine.",
    "Runtime CoreML compilation converts .mlpackage bundles to .mlmodelc without requiring Xcode.",
    "Hybrid search fuses SQLite FTS5 BM25 scores and dense vector similarity using Reciprocal Rank Fusion.",
    "The /v1/ane/audit endpoint returns live MLComputePlan counts of ANE, GPU, and CPU operations.",
    "Bicycles with wider gravel tires offer more comfort on unpaved fire roads.",
]


def main() -> int:
    try:
        from llama_index.core import Document, Settings, VectorStoreIndex
        from llama_index.embeddings.openai import OpenAIEmbedding
    except ImportError:
        print(
            "Missing LlamaIndex dependencies.\n"
            "Install them with:\n"
            "  pip install llama-index-core llama-index-embeddings-openai\n"
            "or with uv:\n"
            "  uv pip install llama-index-core llama-index-embeddings-openai",
            file=sys.stderr,
        )
        return 1

    # Configure LlamaIndex to use ANE-Sidecar for all embeddings.
    embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_base=f"{BASE_URL}/v1",
        api_key="ane-local",
    )
    Settings.embed_model = embed_model

    print(f"=== LlamaIndex + ANE-Sidecar Local Indexing ({BASE_URL}) ===")
    docs = [Document(text=text, id_=f"doc-{i}") for i, text in enumerate(DOCUMENTS)]

    try:
        index = VectorStoreIndex.from_documents(docs, show_progress=False)
        retriever = index.as_retriever(similarity_top_k=3)
        query = "How does hybrid search combine keyword and semantic retrieval?"
        nodes = retriever.retrieve(query)
    except Exception as exc:
        print(
            f"LlamaIndex request failed: {exc}\n"
            "Ensure ane-sidecar is running: ane-sidecar serve --host 127.0.0.1 --port 8765",
            file=sys.stderr,
        )
        return 1

    print(f"Query: {query}\n")
    print("Top retrieved nodes (embedded on ANE):")
    for rank, node in enumerate(nodes, start=1):
        score = f"{node.score:.4f}" if node.score is not None else "n/a"
        print(f"  {rank}. score={score} id={node.node_id} | {node.get_content()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
