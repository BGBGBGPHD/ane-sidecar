---
name: Model preset request
description: Request a new HuggingFace embedding or reranker preset in converter/models.yaml.
title: "[Model]: "
labels: ["enhancement", "model-request"]
assignees: []
---

## Model Details

- **HuggingFace ID**: <!-- e.g. BAAI/bge-base-en-v1.5 -->
- **Task**: <!-- embedding | reranker -->
- **Pooling**: <!-- cls | mean | last | none (for rerankers) -->
- **L2 normalize**: <!-- true | false -->
- **Output dimension**: <!-- e.g. 384, 768, 1024, or 1 for rerankers -->
- **Desired buckets (`seq_len`)**: <!-- e.g. [64, 128, 256, 512] -->
- **Query prefix (if any)**: <!-- e.g. "Represent this sentence for searching relevant passages: " or none -->
- **Model license**: <!-- e.g. MIT, Apache-2.0, custom -->

## Why This Model?

Briefly explain the use case (languages, domain, quality/latency trade-off, context length, etc.).

## Conversion / ANE Notes (Optional)

If you already tried converting with `converter/convert.py`, share:

- Architecture / `model_type` (e.g. `bert`, `xlm-roberta`, `qwen3`)
- Numerical parity results against PyTorch FP32
- `ane-sidecar audit --model <name> --compute ane` placement summary
- Any unsupported ops or CPU/GPU fallbacks encountered
