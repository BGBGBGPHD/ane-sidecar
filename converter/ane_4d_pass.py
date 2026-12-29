#!/usr/bin/env python3
"""Genuine Apple `ml-ane-transformers` 4D Channels-First (B, C, 1, S) Conv2d
graph rewriter for BERT / MiniLM encoders (e.g. BAAI/bge-small-en-v1.5).

Key transformations vs standard 3D HF BertModel:
  - Hidden states stay strictly 4D channels-first: (B, C, 1, S).
  - All nn.Linear(C_in, C_out) replaced by nn.Conv2d(C_in, C_out, kernel_size=1)
    with weights copied verbatim as (C_out, C_in, 1, 1).
  - Split-head 4D einsum attention (no rank-changing 4D<->3D transposes):
      * attn_layout="bhst": torch.einsum("bchs,bcht->bhst", qi, ki), softmax(dim=-1)
      * attn_layout="bkhq": Apple classic torch.einsum("bchq,bchk->bkhq", qi, ki), softmax(dim=1)
      * Outputs concatenated back along channel dim=1 -> (B, C, 1, S).
  - Channels-first LayerNorm4D normalized over dim=1 (mean/var keepdim=True).
  - Configurable GELU mode ("none" exact erf vs "tanh" approx) for ANE FP16 parity checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

GeluApprox = Literal["none", "tanh"]
AttnLayout = Literal["bhst", "bkhq"]
TaskMode = Literal["auto", "embedding", "reranker"]

PINNED_REVISIONS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-small-zh-v1.5": "7999e1d3359715c523056ef9478215996d62a620",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d",
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
}

DEFAULT_QUERY_PREFIXES: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-small-zh-v1.5": "为这个句子生成表示以用于检索相关文章：",
}

_ROBERTA_MODEL_TYPES = {"roberta", "xlm-roberta", "camembert"}


def _roberta_pos_offset(config: Any) -> int:
    """Return position_ids start offset (pad_token_id + 1) for RoBERTa-family models, else 0."""
    model_type = (getattr(config, "model_type", "") or "").lower()
    if model_type in _ROBERTA_MODEL_TYPES:
        pad_id = getattr(config, "pad_token_id", 1)
        return int(1 if pad_id is None else pad_id) + 1
    return 0


def _save_tokenizer_json(tokenizer: Any, out_path: Path) -> None:
    if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
        backend = tokenizer.backend_tokenizer
        if hasattr(backend, "no_truncation"):
            backend.no_truncation()
        if hasattr(backend, "no_padding"):
            backend.no_padding()
        backend.save(str(out_path))
        return
    tokenizer.save_pretrained(str(out_path.parent))
    if not out_path.exists():
        raise RuntimeError(f"Tokenizer did not produce {out_path}")


def linear_to_conv2d_1x1(linear: nn.Linear) -> nn.Conv2d:
    """Convert nn.Linear(C_in, C_out) to equivalent nn.Conv2d(C_in, C_out, kernel_size=1)."""
    conv = nn.Conv2d(
        in_channels=linear.in_features,
        out_channels=linear.out_features,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=linear.bias is not None,
    )
    with torch.no_grad():
        conv.weight.copy_(linear.weight.detach().view(linear.out_features, linear.in_features, 1, 1))
        if linear.bias is not None and conv.bias is not None:
            conv.bias.copy_(linear.bias.detach())
    return conv


class LayerNorm4D(nn.Module):
    """Channels-first LayerNorm for (B, C, 1, S) tensors normalized along dim=1."""

    def __init__(self, num_channels: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    @classmethod
    def from_layer_norm(cls, ln: nn.LayerNorm) -> "LayerNorm4D":
        if len(ln.normalized_shape) != 1:
            raise ValueError(f"Expected 1D normalized_shape, got {ln.normalized_shape}")
        c = ln.normalized_shape[0]
        mod = cls(num_channels=c, eps=ln.eps)
        with torch.no_grad():
            mod.weight.copy_(ln.weight.detach().view(1, c, 1, 1))
            mod.bias.copy_(ln.bias.detach().view(1, c, 1, 1))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        norm = diff * torch.rsqrt(var + self.eps)
        return norm * self.weight + self.bias


class Ane4dBertEmbeddings(nn.Module):
    """BERT embeddings emitted directly in 4D channels-first (B, C, 1, S) layout."""

    def __init__(self, hf_emb: nn.Module, pos_offset: int = 0) -> None:
        super().__init__()
        vocab_size, hidden_size = hf_emb.word_embeddings.weight.shape
        max_pos = hf_emb.position_embeddings.weight.shape[0]
        type_vocab_size = hf_emb.token_type_embeddings.weight.shape[0]

        self.hidden_size = hidden_size
        self.pos_offset = int(pos_offset)
        self.word_embeddings = nn.Embedding(
            vocab_size, hidden_size, padding_idx=hf_emb.word_embeddings.padding_idx
        )
        self.position_embeddings = nn.Embedding(max_pos, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        self.LayerNorm = LayerNorm4D.from_layer_norm(hf_emb.LayerNorm)

        with torch.no_grad():
            self.word_embeddings.weight.copy_(hf_emb.word_embeddings.weight.detach())
            self.position_embeddings.weight.copy_(hf_emb.position_embeddings.weight.detach())
            self.token_type_embeddings.weight.copy_(hf_emb.token_type_embeddings.weight.detach())

        # Precompute channels-first buffers for zero-gather constant pos/type additions.
        # Pre-slice by pos_offset so forward() uses a pure [:seq_len] slice with no traced int ops.
        # pos_table_4d: (1, C, 1, max_pos - pos_offset), type0_4d: (1, C, 1, 1)
        pos_weight = hf_emb.position_embeddings.weight.detach()
        if self.pos_offset > 0:
            pos_weight = pos_weight[self.pos_offset :]
        self.register_buffer(
            "pos_table_4d",
            pos_weight.transpose(0, 1).unsqueeze(0).unsqueeze(2).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "type0_4d",
            hf_emb.token_type_embeddings.weight.detach()[0].view(1, hidden_size, 1, 1).contiguous(),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # word_embeddings: (B, S, C) -> (B, C, 1, S)
        word_4d = self.word_embeddings(input_ids).permute(0, 2, 1).unsqueeze(2)
        seq_len = input_ids.shape[1]

        if position_ids is None:
            pos_4d = self.pos_table_4d[:, :, :, :seq_len]
        else:
            pos_4d = self.position_embeddings(position_ids).permute(0, 2, 1).unsqueeze(2)

        if token_type_ids is None:
            tok_4d = self.type0_4d
        else:
            tok_4d = self.token_type_embeddings(token_type_ids).permute(0, 2, 1).unsqueeze(2)

        return self.LayerNorm(word_4d + pos_4d + tok_4d)


class Ane4dBertSelfAttention(nn.Module):
    """Split-head 4D einsum self-attention operating strictly in (B, C, 1, S) layout."""

    def __init__(
        self,
        hf_attn_self: nn.Module,
        attn_layout: AttnLayout = "bhst",
    ) -> None:
        super().__init__()
        self.num_heads = int(hf_attn_self.num_attention_heads)
        self.head_dim = int(hf_attn_self.attention_head_size)
        self.all_head_size = self.num_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.attn_layout = attn_layout

        self.query = linear_to_conv2d_1x1(hf_attn_self.query)
        self.key = linear_to_conv2d_1x1(hf_attn_self.key)
        self.value = linear_to_conv2d_1x1(hf_attn_self.value)

    def forward(self, hidden_states: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, C, 1, S)
            mask_bias: (B, 1, 1, S) additive mask (0 for valid, -1e4 for pad)
        Returns:
            context: (B, C, 1, S)
        """
        q = self.query(hidden_states)  # (B, C, 1, S)
        k = self.key(hidden_states)    # (B, C, 1, S)
        v = self.value(hidden_states)  # (B, C, 1, S)

        mh_q = q.split(self.head_dim, dim=1)  # H x (B, head_dim, 1, S)
        mh_k = k.split(self.head_dim, dim=1)
        mh_v = v.split(self.head_dim, dim=1)

        out_heads = []
        if self.attn_layout == "bhst":
            for qi, ki, vi in zip(mh_q, mh_k, mh_v):
                scores = torch.einsum("bchs,bcht->bhst", qi, ki) * self.scale
                scores = scores + mask_bias
                probs = torch.softmax(scores, dim=-1)
                out_i = torch.einsum("bhst,bcht->bchs", probs, vi)
                out_heads.append(out_i)
        elif self.attn_layout == "bkhq":
            # Classic Apple ml-ane-transformers layout: softmax over channel dim=1.
            # mask_bias: (B, 1, 1, S) -> (B, S, 1, 1)
            mask_k = mask_bias.permute(0, 3, 1, 2)
            for qi, ki, vi in zip(mh_q, mh_k, mh_v):
                scores = torch.einsum("bchq,bchk->bkhq", qi, ki) * self.scale
                scores = scores + mask_k
                probs = torch.softmax(scores, dim=1)
                out_i = torch.einsum("bkhq,bchk->bchq", probs, vi)
                out_heads.append(out_i)
        else:
            raise ValueError(f"Unsupported attn_layout: {self.attn_layout}")

        return torch.cat(out_heads, dim=1)  # (B, C, 1, S)


class Ane4dBertAttention(nn.Module):
    def __init__(self, hf_attn: nn.Module, attn_layout: AttnLayout = "bhst") -> None:
        super().__init__()
        self.self_attn = Ane4dBertSelfAttention(hf_attn.self, attn_layout=attn_layout)
        self.output_dense = linear_to_conv2d_1x1(hf_attn.output.dense)
        self.output_layernorm = LayerNorm4D.from_layer_norm(hf_attn.output.LayerNorm)

    def forward(self, hidden_states: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(hidden_states, mask_bias)
        proj = self.output_dense(attn_out)
        return self.output_layernorm(proj + hidden_states)


class Ane4dBertLayer(nn.Module):
    def __init__(
        self,
        hf_layer: nn.Module,
        gelu_approx: GeluApprox = "none",
        attn_layout: AttnLayout = "bhst",
    ) -> None:
        super().__init__()
        self.gelu_approx = gelu_approx
        self.attention = Ane4dBertAttention(hf_layer.attention, attn_layout=attn_layout)
        self.intermediate_dense = linear_to_conv2d_1x1(hf_layer.intermediate.dense)
        self.output_dense = linear_to_conv2d_1x1(hf_layer.output.dense)
        self.output_layernorm = LayerNorm4D.from_layer_norm(hf_layer.output.LayerNorm)

    def forward(self, hidden_states: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(hidden_states, mask_bias)
        inter = F.gelu(self.intermediate_dense(attn_out), approximate=self.gelu_approx)
        out = self.output_dense(inter)
        return self.output_layernorm(out + attn_out)


class Ane4dBertEncoder(nn.Module):
    """Full 4D channels-first (B, C, 1, S) Conv2d BERT/MiniLM encoder.

    Mirrors unmodified HuggingFace BertModel weights verbatim.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        gelu_approx: GeluApprox = "none",
        attn_layout: AttnLayout = "bhst",
    ) -> None:
        super().__init__()
        self.config = hf_model.config
        self.hidden_size = int(hf_model.config.hidden_size)
        self.num_layers = int(hf_model.config.num_hidden_layers)
        self.gelu_approx = gelu_approx
        self.attn_layout = attn_layout

        self.embeddings = Ane4dBertEmbeddings(
            hf_model.embeddings, pos_offset=_roberta_pos_offset(hf_model.config)
        )
        self.layers = nn.ModuleList(
            [
                Ane4dBertLayer(layer, gelu_approx=gelu_approx, attn_layout=attn_layout)
                for layer in hf_model.encoder.layer
            ]
        )

    @classmethod
    def from_hf(
        cls,
        hf_model: nn.Module,
        gelu_approx: GeluApprox = "none",
        attn_layout: AttnLayout = "bhst",
    ) -> "Ane4dBertEncoder":
        return cls(hf_model, gelu_approx=gelu_approx, attn_layout=attn_layout).eval()

    def forward(self, input_ids: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (B, S) integer token ids
            mask_bias: (B, 1, 1, S) additive float mask (0 valid, -1e4 pad)
        Returns:
            hidden_states: (B, C, 1, S)
        """
        hidden = self.embeddings(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, mask_bias)
        return hidden


class Ane4dEmbeddingWrapper(nn.Module):
    """Wraps Ane4dBertEncoder with pooling and optional L2 normalization."""

    def __init__(
        self,
        encoder: Ane4dBertEncoder,
        pooling: str = "cls",
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        self.normalize = normalize

    def forward(self, input_ids: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        hidden_4d = self.encoder(input_ids, mask_bias)  # (B, C, 1, S)
        if self.pooling == "cls":
            pooled = hidden_4d[:, :, 0, 0]  # (B, C)
        elif self.pooling == "mean":
            # mask_bias: (B, 1, 1, S)
            mask = (mask_bias >= -1.0).to(hidden_4d.dtype)  # (B, 1, 1, S)
            summed = (hidden_4d * mask).sum(dim=3).squeeze(2)  # (B, C)
            counts = mask.sum(dim=3).squeeze(2).clamp(min=1e-9)  # (B, 1)
            pooled = summed / counts
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
        return pooled.to(torch.float32)


class Ane4dSequenceClassificationWrapper(nn.Module):
    """Wraps Ane4dBertEncoder + BERT/RoBERTa classification head as 1x1 Conv2d for rerankers."""

    def __init__(
        self,
        hf_cls_model: nn.Module,
        gelu_approx: GeluApprox = "none",
        attn_layout: AttnLayout = "bkhq",
    ) -> None:
        super().__init__()
        backbone = getattr(hf_cls_model, "bert", None) or getattr(hf_cls_model, "roberta", None)
        if backbone is None:
            raise ValueError(
                f"Expected BERT/RoBERTa sequence classification model with .bert or .roberta backbone, "
                f"got {type(hf_cls_model).__name__}"
            )
        self.encoder = Ane4dBertEncoder.from_hf(
            backbone, gelu_approx=gelu_approx, attn_layout=attn_layout
        )
        cls_head = hf_cls_model.classifier
        if isinstance(cls_head, nn.Linear):
            pooler = getattr(backbone, "pooler", None)
            if pooler is not None and hasattr(pooler, "dense") and isinstance(pooler.dense, nn.Linear):
                self.pooler_dense: nn.Conv2d | None = linear_to_conv2d_1x1(pooler.dense)
            else:
                self.pooler_dense = None
            self.classifier = linear_to_conv2d_1x1(cls_head)
        elif hasattr(cls_head, "dense") and hasattr(cls_head, "out_proj"):
            # RobertaClassificationHead / XLMRobertaClassificationHead
            self.pooler_dense = linear_to_conv2d_1x1(cls_head.dense)
            self.classifier = linear_to_conv2d_1x1(cls_head.out_proj)
        else:
            raise ValueError(
                f"Expected nn.Linear or RobertaClassificationHead classifier, got {type(cls_head).__name__}"
            )
        self.num_labels = int(hf_cls_model.config.num_labels)

    def forward(self, input_ids: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        hidden_4d = self.encoder(input_ids, mask_bias)  # (B, C, 1, S)
        cls_4d = hidden_4d[:, :, :, 0:1]                # (B, C, 1, 1)
        if self.pooler_dense is not None:
            cls_4d = torch.tanh(self.pooler_dense(cls_4d))
        logits_4d = self.classifier(cls_4d)             # (B, num_labels, 1, 1)
        return logits_4d.squeeze(-1).squeeze(-1).to(torch.float32)  # (B, num_labels)


def _detect_task(hf_id: str, config: Any, task: TaskMode) -> Literal["embedding", "reranker"]:
    if task != "auto":
        return task
    archs = [a.lower() for a in (getattr(config, "architectures", None) or [])]
    if any("forsequenceclassification" in a for a in archs):
        return "reranker"
    lid = hf_id.lower()
    if "cross-encoder" in lid or "rerank" in lid or "ms-marco" in lid:
        return "reranker"
    return "embedding"


def _analyze_compute_plan_4d(compiled_model_path: str, function_name: str = "main") -> dict[str, Any]:
    import coremltools as ct
    from coremltools.models.compute_device import (
        MLCPUComputeDevice,
        MLGPUComputeDevice,
        MLNeuralEngineComputeDevice,
    )
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(
        compiled_model_path,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    program = plan.model_structure.program
    if program is None:
        return {
            "total_ops": 0,
            "ane_ops": 0,
            "cpu_ops": 0,
            "gpu_ops": 0,
            "ane_op_pct": 0.0,
            "ane_cost_pct": 0.0,
        }
    fn = program.functions.get(function_name)
    if fn is None:
        fn = program.functions[next(iter(program.functions.keys()))]

    total_ops = ane_ops = cpu_ops = gpu_ops = 0
    total_cost = ane_cost = 0.0
    ane_counts: Counter[str] = Counter()
    cpu_counts: Counter[str] = Counter()
    gpu_counts: Counter[str] = Counter()

    for op in fn.block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        preferred = usage.preferred_compute_device
        cost_obj = plan.get_estimated_cost_for_mlprogram_operation(op)
        weight = float(cost_obj.weight) if cost_obj is not None else 0.0
        total_ops += 1
        total_cost += weight
        if isinstance(preferred, MLNeuralEngineComputeDevice):
            ane_ops += 1
            ane_cost += weight
            ane_counts[op.operator_name] += 1
        elif isinstance(preferred, MLGPUComputeDevice):
            gpu_ops += 1
            gpu_counts[op.operator_name] += 1
        else:
            cpu_ops += 1
            cpu_counts[op.operator_name] += 1

    return {
        "total_ops": total_ops,
        "ane_ops": ane_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "ane_op_pct": round(100.0 * ane_ops / total_ops, 2) if total_ops > 0 else 0.0,
        "ane_cost_pct": round(100.0 * ane_cost / total_cost, 2) if total_cost > 0 else 0.0,
        "cpu_op_counts": dict(cpu_counts.most_common()),
        "ane_op_counts": dict(ane_counts.most_common()),
        "gpu_op_counts": dict(gpu_counts.most_common()),
    }


def _dir_size_mb(path: Path) -> float:
    total = sum(
        os.path.getsize(os.path.join(root, fname))
        for root, _, files in os.walk(path)
        for fname in files
    )
    return round(total / (1024 * 1024), 2)


def _attention_mask_to_bias(attention_mask: Any, dtype: Any) -> Any:
    import numpy as np

    return ((1.0 - attention_mask.astype(np.float32))[:, None, None, :] * -1e4).astype(dtype)


def _export_4d_single(
    wrapper: nn.Module,
    bs: int,
    seq_len: int,
    out_pkg: Path,
) -> Any:
    import coremltools as ct
    import numpy as np

    dummy_ids = torch.ones((bs, seq_len), dtype=torch.long)
    dummy_attn = torch.ones((bs, seq_len), dtype=torch.long)
    for row in range(bs):
        valid_len = max(1, (seq_len * (row % 3 + 1)) // 4)
        dummy_attn[row, valid_len:] = 0
    dummy_mask = (1.0 - dummy_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (dummy_ids, dummy_mask), strict=False).eval()

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name="input_ids", shape=(bs, seq_len), dtype=np.int32),
            ct.TensorType(name="mask_bias", shape=(bs, 1, 1, seq_len), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    mlmodel.save(str(out_pkg))
    return mlmodel


def _bench_ab_alternating(
    model_a: Any,
    model_b: Any,
    inp: dict[str, Any],
    warmup: int,
    iters: int,
) -> tuple[list[float], list[float]]:
    for _ in range(warmup):
        model_a.predict(inp)
        model_b.predict(inp)
    times_a: list[float] = []
    times_b: list[float] = []
    for i in range(iters):
        if i % 2 == 0:
            t0 = time.perf_counter()
            model_a.predict(inp)
            times_a.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            model_b.predict(inp)
            times_b.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            model_b.predict(inp)
            times_b.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            model_a.predict(inp)
            times_a.append((time.perf_counter() - t0) * 1000.0)
    return times_a, times_b


def _reranker_sample_pairs(multilingual: bool = False) -> list[tuple[str, str]]:
    if multilingual:
        return [
            ("what is apple neural engine", "Apple Neural Engine accelerates on-device machine learning inference."),
            ("what is apple neural engine", "The quick brown fox jumps over the lazy dog near the riverbank."),
            ("引用验证器是怎么工作的", "引用验证器会逐条核对模型回答中的 citationId 是否真实存在于检索结果里。"),
            ("引用验证器是怎么工作的", "今天的晚餐是番茄炒蛋和米饭，非常美味。"),
            ("如何降低后台向量索引对前台大模型的影响", "把 Embedding 和 Rerank 卸载到 Apple 神经引擎（ANE）可以显著降低 GPU 争用。"),
            ("如何降低后台向量索引对前台大模型的影响", "巴黎是法国的首都，也是欧洲著名的历史文化名城。"),
            ("rust async runtime", "Tokio is an event-driven, non-blocking I/O platform for writing async Rust."),
            ("rust async runtime", "Water boils at one hundred degrees Celsius at standard atmospheric pressure."),
        ]
    return [
        ("what is apple neural engine", "Apple Neural Engine accelerates on-device machine learning inference."),
        ("what is apple neural engine", "The quick brown fox jumps over the lazy dog near the riverbank."),
        ("how does coreml compile models", "CoreML compiles MLProgram graphs into hardware-specific execution plans."),
        ("how does coreml compile models", "A classic margherita pizza uses tomatoes, mozzarella, and fresh basil."),
        ("rust async runtime", "Tokio is an event-driven, non-blocking I/O platform for writing async Rust."),
        ("rust async runtime", "Water boils at one hundred degrees Celsius at standard atmospheric pressure."),
        ("capital of france", "Paris is the capital and most populous city of France."),
        ("capital of france", "Quantum entanglement connects the states of spatially separated particles."),
    ]


def _embedding_sample_texts() -> list[str]:
    return [
        "Apple Neural Engine accelerates on-device machine learning inference.",
        "The quick brown fox jumps over the lazy dog near the riverbank.",
        "CoreML compiles MLProgram graphs into hardware-specific execution plans.",
        "苹果神经引擎可以在低功耗下加速本地向量检索和语义重排。",
        "引用验证器会逐条核对回答中的引用编号是否真实存在。",
        "今天的晚餐是番茄炒蛋和米饭，味道非常不错。",
    ]


def _load_model_and_tokenizer(
    hf_id: str,
    task: TaskMode,
    local_files_only: bool,
    revision: str | None = None,
) -> tuple[nn.Module, Any, Literal["embedding", "reranker"]]:
    is_local = os.path.isdir(hf_id)
    eff_local = True if is_local else local_files_only
    eff_rev = None if is_local else (revision or PINNED_REVISIONS.get(hf_id))
    rev_kwargs: dict[str, Any] = {} if not eff_rev else {"revision": eff_rev}

    config = AutoConfig.from_pretrained(hf_id, local_files_only=eff_local, **rev_kwargs)
    resolved_task = _detect_task(hf_id, config, task)
    loader = AutoModelForSequenceClassification if resolved_task == "reranker" else AutoModel

    load_kwargs: dict[str, Any] = {
        "config": config,
        "local_files_only": eff_local,
        "attn_implementation": "eager",
        "use_safetensors": True,
        **rev_kwargs,
    }
    try:
        model = loader.from_pretrained(hf_id, dtype=torch.float32, **load_kwargs)
    except TypeError:
        model = loader.from_pretrained(hf_id, torch_dtype=torch.float32, **load_kwargs)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, local_files_only=eff_local, **rev_kwargs)
    return model, tokenizer, resolved_task


def export_reranker_4d(
    hf_id: str,
    out_dir: Path,
    buckets: list[int],
    batch_sizes: list[int],
    attn_layout: AttnLayout = "bkhq",
    gelu_approx: GeluApprox = "none",
    local_files_only: bool = True,
    revision: str | None = None,
    baseline_3d_dir: Path | None = None,
    out_json: Path | None = None,
    s512_batch_sizes: tuple[int, ...] = (4,),
    bench_iters: int | None = None,
) -> dict[str, Any]:
    import coremltools as ct
    import numpy as np

    model, tokenizer, resolved_task = _load_model_and_tokenizer(
        hf_id, task="reranker", local_files_only=local_files_only, revision=revision
    )
    if resolved_task != "reranker":
        raise ValueError(f"Expected reranker task for {hf_id}, got {resolved_task}")

    wrapper = Ane4dSequenceClassificationWrapper(
        model, gelu_approx=gelu_approx, attn_layout=attn_layout
    ).eval()

    # Include explicit s=512 batched shapes (e.g. b4_s512 / b8_s512) when requested.
    fn_specs: list[tuple[int, int]] = []
    for bs in batch_sizes:
        for s in buckets:
            if bs > 1 and s >= 512:
                continue
            fn_specs.append((bs, s))
    if any(s >= 512 for s in buckets):
        for s in buckets:
            if s >= 512:
                for bs in s512_batch_sizes:
                    if bs > 1 and (bs, s) not in fn_specs:
                        fn_specs.append((bs, s))

    lid = hf_id.lower()
    is_multilingual = ("bge-reranker" in lid) or ("xlm" in lid) or ("multilingual" in lid)
    pairs = _reranker_sample_pairs(multilingual=is_multilingual)
    min_bucket = min((b for b in buckets if b >= 64), default=min(buckets))
    for i, (q, d) in enumerate(pairs):
        enc_check = tokenizer(q, d, truncation=False, add_special_tokens=True)
        tok_len = len(enc_check["input_ids"])
        if tok_len > min_bucket:
            raise ValueError(
                f"Sample pair {i} token length {tok_len} exceeds smallest bucket {min_bucket}"
            )

    def _tok_batch(bs: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        qs = [pairs[i % len(pairs)][0] for i in range(bs)]
        ds = [pairs[i % len(pairs)][1] for i in range(bs)]
        enc = tokenizer(
            qs,
            ds,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        return enc["input_ids"].astype(np.int32), enc["attention_mask"].astype(np.int32)

    def _hf_logits(ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            ids_t = torch.from_numpy(ids_np.astype(np.int64))
            attn_t = torch.from_numpy(mask_np.astype(np.int64))
            # Use unmodified model call so RoBERTa/XLM-RoBERTa apply their real padding_idx offsets.
            out = model(
                input_ids=ids_t,
                attention_mask=attn_t,
                return_dict=False,
            )[0]
        return out.cpu().numpy().astype(np.float32)

    # 1. PyTorch FP32 parity check
    worst_pt_diff = 0.0
    for bs, seq_len in fn_specs:
        ids_np, mask_np = _tok_batch(bs, seq_len)
        ref = _hf_logits(ids_np, mask_np)
        mb_t = torch.from_numpy(_attention_mask_to_bias(mask_np, np.float32))
        with torch.no_grad():
            pred = wrapper(torch.from_numpy(ids_np.astype(np.int64)), mb_t).cpu().numpy()
        worst_pt_diff = max(worst_pt_diff, float(np.max(np.abs(ref - pred))))
    print(f"[PyTorch 4D {attn_layout} gelu={gelu_approx}] max_logit_diff={worst_pt_diff:.3e}")
    if gelu_approx == "none" and worst_pt_diff >= 1e-4:
        raise AssertionError(f"PyTorch 4D reranker parity failed: {worst_pt_diff:.3e}")

    # 2. Export multi-function 4D mlpackage
    t_exp = time.perf_counter()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            desc = ct.utils.MultiFunctionDescriptor()
            compute_plans_by_bucket: dict[str, dict[str, Any]] = {}
            per_fn_plans: dict[str, dict[str, Any]] = {}

            for bs, seq_len in fn_specs:
                fn_name = f"b{bs}_s{seq_len}"
                pkg = tmp / f"{fn_name}.mlpackage"
                t0 = time.perf_counter()
                _export_4d_single(wrapper, bs, seq_len, pkg)
                loaded = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
                plan = _analyze_compute_plan_4d(loaded.get_compiled_model_path(), "main")
                per_fn_plans[fn_name] = plan
                bkey = str(seq_len) if bs == 1 else f"{bs}x{seq_len}"
                compute_plans_by_bucket[bkey] = plan
                desc.add_function(str(pkg), src_function_name="main", target_function_name=fn_name)
                print(
                    f"  exported {fn_name:<8} in {time.perf_counter()-t0:5.1f}s | "
                    f"ANE={plan['ane_ops']}/{plan['total_ops']} ({plan['ane_op_pct']:.2f}% ops, "
                    f"{plan['ane_cost_pct']:.2f}% cost) CPU={plan['cpu_ops']} GPU={plan['gpu_ops']}"
                )

            desc.default_function_name = f"b{fn_specs[0][0]}_s{fn_specs[0][1]}"
            dst_mlpkg = staging / "model.mlpackage"
            ct.utils.save_multifunction(desc, str(dst_mlpkg))
            disk_mb = _dir_size_mb(dst_mlpkg)
            print(f"Merged {len(fn_specs)} functions into {dst_mlpkg.name} ({disk_mb:.2f} MB) in {time.perf_counter()-t_exp:.1f}s")

        # 3. Verify CoreML parity + optional A/B benchmark vs 3D
        if baseline_3d_dir is None and "ms-marco" in lid:
            cand = out_dir.parent / "ms-marco-minilm-l6"
            baseline_3d_dir = cand if (cand / "model.mlpackage").exists() else None
        baseline_pkg = (baseline_3d_dir / "model.mlpackage") if baseline_3d_dir else None

        ab_results: dict[str, Any] = {}
        verification: dict[str, Any] = {}
        latency_ms: dict[str, float] = {}
        tput_ips: dict[str, float] = {}
        batch_latency_ms: dict[str, float] = {}
        batch_tput_ips: dict[str, float] = {}

        for bs, seq_len in fn_specs:
            fn_name = f"b{bs}_s{seq_len}"
            shape_key = f"{bs}x{seq_len}"
            ver_key = str(seq_len) if bs == 1 else shape_key
            if bench_iters is not None:
                warmup = min(1, max(0, bench_iters))
                iters = max(1, bench_iters)
            else:
                warmup = 15
                iters = 100 if seq_len <= 128 else 40

            ids_np, mask_np = _tok_batch(bs, seq_len)
            mb_np = _attention_mask_to_bias(mask_np, np.float16)
            inp = {"input_ids": ids_np, "mask_bias": mb_np}
            ref = _hf_logits(ids_np, mask_np)

            m4d = ct.models.MLModel(str(dst_mlpkg), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
            pred_4d = np.asarray(m4d.predict(inp)["output"], dtype=np.float32)
            max_diff_4d = float(np.max(np.abs(ref - pred_4d)))
            corr_4d = float(np.corrcoef(ref.reshape(-1), pred_4d.reshape(-1))[0, 1]) if ref.size > 1 else 1.0
            rank_agree_4d = bool(np.array_equal(np.argsort(ref.reshape(-1)), np.argsort(pred_4d.reshape(-1)))) if ref.size > 1 else True

            row: dict[str, Any] = {
                "shape": shape_key,
                "max_abs_diff_4d": round(max_diff_4d, 6),
                "pearson_corr_4d": round(corr_4d, 6),
                "rank_agree_4d": rank_agree_4d,
                "compute_plan_4d": per_fn_plans[fn_name],
            }

            if baseline_pkg and baseline_pkg.exists():
                m3d = ct.models.MLModel(str(baseline_pkg), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
                pred_3d = np.asarray(m3d.predict(inp)["output"], dtype=np.float32)
                max_diff_3d = float(np.max(np.abs(ref - pred_3d)))
                t3d, t4d = _bench_ab_alternating(m3d, m4d, inp, warmup=warmup, iters=iters)
                med_3d = round(float(np.median(t3d)), 3)
                med_4d = round(float(np.median(t4d)), 3)
                p95_3d = round(float(np.percentile(t3d, 95)), 3)
                p95_4d = round(float(np.percentile(t4d, 95)), 3)
                speedup = round(med_3d / med_4d, 4) if med_4d > 0 else 0.0
                winner = "4d" if med_4d < med_3d else "3d"
                row.update({
                    "median_ms_3d": med_3d,
                    "p95_ms_3d": p95_3d,
                    "max_abs_diff_3d": round(max_diff_3d, 6),
                    "median_ms_4d": med_4d,
                    "p95_ms_4d": p95_4d,
                    "speedup_4d_over_3d": speedup,
                    "winner": winner,
                })
                print(
                    f"  {fn_name:<8} | 3D={med_3d:6.3f}ms (diff={max_diff_3d:.4f}) | "
                    f"4D={med_4d:6.3f}ms (diff={max_diff_4d:.4f}, r={corr_4d:.6f}, rank={rank_agree_4d}) | "
                    f"4D/3D={speedup:.3f}x [{winner.upper()}] | "
                    f"ANE={per_fn_plans[fn_name]['ane_op_pct']:.2f}% ops / {per_fn_plans[fn_name]['ane_cost_pct']:.2f}% cost"
                )
            else:
                for _ in range(warmup):
                    m4d.predict(inp)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    m4d.predict(inp)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                med_4d = round(float(np.median(ts)), 3)
                row["median_ms_4d"] = med_4d
                print(
                    f"  {fn_name:<8} | 4D={med_4d:6.3f}ms (diff={max_diff_4d:.4f}, r={corr_4d:.6f}, rank={rank_agree_4d})"
                )

            ips_4d = round(bs * 1000.0 / med_4d, 2) if med_4d > 0 else 0.0
            latency_ms[ver_key] = med_4d
            tput_ips[ver_key] = ips_4d
            batch_latency_ms[shape_key] = med_4d
            batch_tput_ips[shape_key] = ips_4d
            verification[ver_key] = {
                "max_abs_diff": round(max_diff_4d, 6),
                "pearson_corr": round(corr_4d, 6),
                "rank_agree": rank_agree_4d,
                "latency_ms": med_4d,
                "throughput_items_per_sec": ips_4d,
                "passed": (max_diff_4d < 0.1) and (corr_4d >= 0.999) and (per_fn_plans[fn_name]["gpu_ops"] == 0),
            }
            ab_results[fn_name] = row

        tokenizer_path = staging / "tokenizer.json"
        _save_tokenizer_json(tokenizer, tokenizer_path)

        function_names = {str(s): f"b1_s{s}" for s in buckets}
        batch_functions = {f"{b}x{s}": f"b{b}_s{s}" for b, s in fn_specs}
        eff_rev = revision or PINNED_REVISIONS.get(hf_id)
        pad_id_raw = getattr(model.config, "pad_token_id", None)
        pad_token_id = int(pad_id_raw) if pad_id_raw is not None else None

        manifest: dict[str, Any] = {
            "name": out_dir.name,
            "hf_id": hf_id,
            "revision": eff_rev,
            "kind": "reranker",
            "pooling": "none",
            "dim": wrapper.num_labels,
            "buckets": buckets,
            "max_length": max(buckets),
            "normalize": False,
            "query_prefix": None,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "shape_mode": "multifunction",
            "layout": f"ane_4d_conv2d_{attn_layout}",
            "gelu_mode": "exact" if gelu_approx == "none" else "tanh",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": "none",
            "batch_sizes": batch_sizes,
            "compute_plan": compute_plans_by_bucket.get("128") or next(iter(compute_plans_by_bucket.values())),
            "function_names": function_names,
            "batch_functions": batch_functions,
            "compute_plans_by_bucket": compute_plans_by_bucket,
            "latency_ms": latency_ms,
            "throughput_items_per_sec": tput_ips,
            "batch_latency_ms": batch_latency_ms,
            "batch_throughput_items_per_sec": batch_tput_ips,
            "disk_size_mb": disk_mb,
        }
        if pad_token_id is not None:
            manifest["pad_token_id"] = pad_token_id
        (staging / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        samples_payload = []
        ids_s, mask_s = _tok_batch(min(len(pairs), 8), min_bucket)
        ref_s = _hf_logits(ids_s, mask_s)
        for i in range(ids_s.shape[0]):
            ref_val = round(float(ref_s[i, 0]), 6)
            samples_payload.append({
                "query": pairs[i][0],
                "document": pairs[i][1],
                "doc": pairs[i][1],
                "bucket": min_bucket,
                "input_ids": ids_s[i].tolist(),
                "attention_mask": mask_s[i].tolist(),
                "pytorch_fp32_output": [ref_val],
                "ref_score": ref_val,
            })

        ref_check = {
            "name": out_dir.name,
            "hf_id": hf_id,
            "revision": eff_rev,
            "kind": "reranker",
            "dim": wrapper.num_labels,
            "bucket": min_bucket,
            "shape_mode": "multifunction",
            "layout": f"ane_4d_conv2d_{attn_layout}",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": "none",
            "pytorch_max_logit_diff": round(worst_pt_diff, 8),
            "ab_benchmark": ab_results,
            "verification": verification,
            "samples": samples_payload,
        }
        (staging / "ref_check.json").write_text(json.dumps(ref_check, indent=2) + "\n", encoding="utf-8")

        if out_json is not None:
            summary = {
                "name": out_dir.name,
                "hf_id": hf_id,
                "revision": eff_rev,
                "kind": "reranker",
                "layout": f"ane_4d_conv2d_{attn_layout}",
                "gelu_mode": "exact" if gelu_approx == "none" else "tanh",
                "pad_token_id": pad_token_id,
                "buckets": buckets,
                "batch_sizes": batch_sizes,
                "disk_size_mb": disk_mb,
                "has_baseline_3d": bool(baseline_pkg and baseline_pkg.exists()),
                "baseline_3d_name": baseline_3d_dir.name if (baseline_pkg and baseline_pkg.exists() and baseline_3d_dir) else None,
                "pytorch_max_logit_diff": round(worst_pt_diff, 8),
                "compute_plan_default_128": compute_plans_by_bucket.get("128"),
                "shapes": ab_results,
                "verification": verification,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Saved JSON summary -> {out_json}")

        gpu_total = sum(p["gpu_ops"] for p in per_fn_plans.values())
        if gpu_total != 0:
            raise RuntimeError(f"Expected 0 GPU ops across all functions, got {gpu_total}")

        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(staging, out_dir)
        print(f"\nSaved 4D reranker -> {out_dir} ({disk_mb:.2f} MB)")
        return {"manifest": manifest, "ref_check": ref_check, "ab_results": ab_results}
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def export_embedding_4d(
    hf_id: str,
    out_dir: Path,
    buckets: list[int],
    batch_sizes: list[int],
    pooling: str = "mean",
    normalize: bool = True,
    attn_layout: AttnLayout = "bkhq",
    gelu_approx: GeluApprox = "none",
    local_files_only: bool = True,
    revision: str | None = None,
    baseline_3d_dir: Path | None = None,
    out_json: Path | None = None,
    s512_batch_sizes: tuple[int, ...] = (4,),
    query_prefix: str | None = None,
    bench_iters: int | None = None,
) -> dict[str, Any]:
    import coremltools as ct
    import numpy as np

    model, tokenizer, resolved_task = _load_model_and_tokenizer(
        hf_id, task="embedding", local_files_only=local_files_only, revision=revision
    )
    if resolved_task != "embedding":
        raise ValueError(f"Expected embedding task for {hf_id}, got {resolved_task}")

    encoder = Ane4dBertEncoder.from_hf(
        model, gelu_approx=gelu_approx, attn_layout=attn_layout
    )
    wrapper = Ane4dEmbeddingWrapper(
        encoder, pooling=pooling, normalize=normalize
    ).eval()
    dim = int(model.config.hidden_size)

    fn_specs: list[tuple[int, int]] = []
    for bs in batch_sizes:
        for s in buckets:
            if bs > 1 and s >= 512:
                continue
            fn_specs.append((bs, s))
    if any(s >= 512 for s in buckets):
        for s in buckets:
            if s >= 512:
                for bs in s512_batch_sizes:
                    if bs > 1 and (bs, s) not in fn_specs:
                        fn_specs.append((bs, s))

    texts = _embedding_sample_texts()
    min_bucket = min((b for b in buckets if b >= 64), default=min(buckets))
    for i, t in enumerate(texts):
        tok_len = len(tokenizer(t, truncation=False, add_special_tokens=True)["input_ids"])
        if tok_len > min_bucket:
            raise ValueError(
                f"Sample text {i} token length {tok_len} exceeds smallest bucket {min_bucket}"
            )

    def _tok_batch(bs: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        batch_texts = [texts[i % len(texts)] for i in range(bs)]
        enc = tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        return enc["input_ids"].astype(np.int32), enc["attention_mask"].astype(np.int32)

    def _hf_embed(ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            ids_t = torch.from_numpy(ids_np.astype(np.int64))
            attn_t = torch.from_numpy(mask_np.astype(np.int64))
            hidden = model(
                input_ids=ids_t,
                attention_mask=attn_t,
                return_dict=False,
            )[0]  # (B, S, C)
            if pooling == "cls":
                pooled = hidden[:, 0, :]
            elif pooling == "mean":
                m = attn_t.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            else:
                raise ValueError(f"Unsupported pooling: {pooling}")
            if normalize:
                pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
        return pooled.to(torch.float32).cpu().numpy()

    def _min_row_cos(a: np.ndarray, b: np.ndarray) -> float:
        sims = []
        for i in range(a.shape[0]):
            ai = a[i].astype(np.float64)
            bi = b[i].astype(np.float64)
            denom = float(np.linalg.norm(ai) * np.linalg.norm(bi))
            sims.append(float(np.dot(ai, bi) / denom) if denom > 0 else 0.0)
        return min(sims)

    # 1. PyTorch FP32 parity check
    worst_pt_diff = 0.0
    worst_pt_cos = 1.0
    for bs, seq_len in fn_specs:
        ids_np, mask_np = _tok_batch(bs, seq_len)
        ref = _hf_embed(ids_np, mask_np)
        mb_t = torch.from_numpy(_attention_mask_to_bias(mask_np, np.float32))
        with torch.no_grad():
            pred = wrapper(torch.from_numpy(ids_np.astype(np.int64)), mb_t).cpu().numpy()
        worst_pt_diff = max(worst_pt_diff, float(np.max(np.abs(ref - pred))))
        worst_pt_cos = min(worst_pt_cos, _min_row_cos(ref, pred))
    print(f"[PyTorch 4D {attn_layout} gelu={gelu_approx}] max_emb_diff={worst_pt_diff:.3e} min_cos={worst_pt_cos:.9f}")
    if gelu_approx == "none" and worst_pt_diff >= 1e-4:
        raise AssertionError(f"PyTorch 4D embedding parity failed: {worst_pt_diff:.3e}")

    # 2. Export multi-function 4D mlpackage
    t_exp = time.perf_counter()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            desc = ct.utils.MultiFunctionDescriptor()
            compute_plans_by_bucket: dict[str, dict[str, Any]] = {}
            per_fn_plans: dict[str, dict[str, Any]] = {}

            for bs, seq_len in fn_specs:
                fn_name = f"b{bs}_s{seq_len}"
                pkg = tmp / f"{fn_name}.mlpackage"
                t0 = time.perf_counter()
                _export_4d_single(wrapper, bs, seq_len, pkg)
                loaded = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
                plan = _analyze_compute_plan_4d(loaded.get_compiled_model_path(), "main")
                per_fn_plans[fn_name] = plan
                bkey = str(seq_len) if bs == 1 else f"{bs}x{seq_len}"
                compute_plans_by_bucket[bkey] = plan
                desc.add_function(str(pkg), src_function_name="main", target_function_name=fn_name)
                print(
                    f"  exported {fn_name:<8} in {time.perf_counter()-t0:5.1f}s | "
                    f"ANE={plan['ane_ops']}/{plan['total_ops']} ({plan['ane_op_pct']:.2f}% ops, "
                    f"{plan['ane_cost_pct']:.2f}% cost) CPU={plan['cpu_ops']} GPU={plan['gpu_ops']}"
                )

            desc.default_function_name = f"b{fn_specs[0][0]}_s{fn_specs[0][1]}"
            dst_mlpkg = staging / "model.mlpackage"
            ct.utils.save_multifunction(desc, str(dst_mlpkg))
            disk_mb = _dir_size_mb(dst_mlpkg)
            print(f"Merged {len(fn_specs)} functions into {dst_mlpkg.name} ({disk_mb:.2f} MB) in {time.perf_counter()-t_exp:.1f}s")

        # 3. Verify CoreML parity + optional A/B benchmark vs 3D
        baseline_pkg = (baseline_3d_dir / "model.mlpackage") if baseline_3d_dir else None
        ab_results: dict[str, Any] = {}
        verification: dict[str, Any] = {}
        latency_ms: dict[str, float] = {}
        tput_ips: dict[str, float] = {}
        batch_latency_ms: dict[str, float] = {}
        batch_tput_ips: dict[str, float] = {}

        for bs, seq_len in fn_specs:
            fn_name = f"b{bs}_s{seq_len}"
            shape_key = f"{bs}x{seq_len}"
            ver_key = str(seq_len) if bs == 1 else shape_key
            if bench_iters is not None:
                warmup = min(1, max(0, bench_iters))
                iters = max(1, bench_iters)
            else:
                warmup = 15
                iters = 100 if seq_len <= 128 else 40

            ids_np, mask_np = _tok_batch(bs, seq_len)
            mb_np = _attention_mask_to_bias(mask_np, np.float16)
            inp = {"input_ids": ids_np, "mask_bias": mb_np}
            ref = _hf_embed(ids_np, mask_np)

            m4d = ct.models.MLModel(str(dst_mlpkg), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
            pred_4d = np.asarray(m4d.predict(inp)["output"], dtype=np.float32)
            min_cos_4d = _min_row_cos(ref, pred_4d)
            max_diff_4d = float(np.max(np.abs(ref - pred_4d)))

            row: dict[str, Any] = {
                "shape": shape_key,
                "min_cosine_4d": round(min_cos_4d, 6),
                "max_abs_diff_4d": round(max_diff_4d, 6),
                "compute_plan_4d": per_fn_plans[fn_name],
            }

            if baseline_pkg and baseline_pkg.exists():
                m3d = ct.models.MLModel(str(baseline_pkg), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
                pred_3d = np.asarray(m3d.predict(inp)["output"], dtype=np.float32)
                min_cos_3d = _min_row_cos(ref, pred_3d)
                t3d, t4d = _bench_ab_alternating(m3d, m4d, inp, warmup=warmup, iters=iters)
                med_3d = round(float(np.median(t3d)), 3)
                med_4d = round(float(np.median(t4d)), 3)
                p95_3d = round(float(np.percentile(t3d, 95)), 3)
                p95_4d = round(float(np.percentile(t4d, 95)), 3)
                speedup = round(med_3d / med_4d, 4) if med_4d > 0 else 0.0
                winner = "4d" if med_4d < med_3d else "3d"
                row.update({
                    "median_ms_3d": med_3d,
                    "p95_ms_3d": p95_3d,
                    "min_cosine_3d": round(min_cos_3d, 6),
                    "median_ms_4d": med_4d,
                    "p95_ms_4d": p95_4d,
                    "speedup_4d_over_3d": speedup,
                    "winner": winner,
                })
                print(
                    f"  {fn_name:<8} | 3D={med_3d:6.3f}ms (cos={min_cos_3d:.6f}) | "
                    f"4D={med_4d:6.3f}ms (cos={min_cos_4d:.6f}, diff={max_diff_4d:.5f}) | "
                    f"4D/3D={speedup:.3f}x [{winner.upper()}] | "
                    f"ANE={per_fn_plans[fn_name]['ane_op_pct']:.2f}% ops / {per_fn_plans[fn_name]['ane_cost_pct']:.2f}% cost"
                )
            else:
                for _ in range(warmup):
                    m4d.predict(inp)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    m4d.predict(inp)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                med_4d = round(float(np.median(ts)), 3)
                row["median_ms_4d"] = med_4d
                print(
                    f"  {fn_name:<8} | 4D={med_4d:6.3f}ms (cos={min_cos_4d:.6f}, diff={max_diff_4d:.5f})"
                )

            ips_4d = round(bs * 1000.0 / med_4d, 2) if med_4d > 0 else 0.0
            latency_ms[ver_key] = med_4d
            tput_ips[ver_key] = ips_4d
            batch_latency_ms[shape_key] = med_4d
            batch_tput_ips[shape_key] = ips_4d
            verification[ver_key] = {
                "cosine_sim": round(min_cos_4d, 6),
                "max_abs_diff": round(max_diff_4d, 6),
                "latency_ms": med_4d,
                "throughput_items_per_sec": ips_4d,
                "passed": (min_cos_4d >= 0.999) and (per_fn_plans[fn_name]["gpu_ops"] == 0),
            }
            ab_results[fn_name] = row

        tokenizer_path = staging / "tokenizer.json"
        _save_tokenizer_json(tokenizer, tokenizer_path)

        function_names = {str(s): f"b1_s{s}" for s in buckets}
        batch_functions = {f"{b}x{s}": f"b{b}_s{s}" for b, s in fn_specs}
        eff_rev = revision or PINNED_REVISIONS.get(hf_id)
        pad_id_raw = getattr(model.config, "pad_token_id", None)
        pad_token_id = int(pad_id_raw) if pad_id_raw is not None else None

        manifest: dict[str, Any] = {
            "name": out_dir.name,
            "hf_id": hf_id,
            "revision": eff_rev,
            "kind": "embedding",
            "pooling": pooling,
            "dim": dim,
            "buckets": buckets,
            "max_length": max(buckets),
            "normalize": normalize,
            "query_prefix": query_prefix if query_prefix is not None else DEFAULT_QUERY_PREFIXES.get(hf_id),
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "shape_mode": "multifunction",
            "layout": f"ane_4d_conv2d_{attn_layout}",
            "gelu_mode": "exact" if gelu_approx == "none" else "tanh",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": "none",
            "batch_sizes": batch_sizes,
            "compute_plan": compute_plans_by_bucket.get("128") or next(iter(compute_plans_by_bucket.values())),
            "function_names": function_names,
            "batch_functions": batch_functions,
            "compute_plans_by_bucket": compute_plans_by_bucket,
            "latency_ms": latency_ms,
            "throughput_items_per_sec": tput_ips,
            "batch_latency_ms": batch_latency_ms,
            "batch_throughput_items_per_sec": batch_tput_ips,
            "disk_size_mb": disk_mb,
        }
        if pad_token_id is not None:
            manifest["pad_token_id"] = pad_token_id
        (staging / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        samples_payload = []
        ids_s, mask_s = _tok_batch(len(texts), min_bucket)
        ref_s = _hf_embed(ids_s, mask_s)
        for i in range(ids_s.shape[0]):
            samples_payload.append({
                "text": texts[i],
                "bucket": min_bucket,
                "input_ids": ids_s[i].tolist(),
                "attention_mask": mask_s[i].tolist(),
                "pytorch_fp32_output": [float(x) for x in ref_s[i].reshape(-1)],
            })

        ref_check = {
            "name": out_dir.name,
            "hf_id": hf_id,
            "revision": eff_rev,
            "kind": "embedding",
            "pooling": pooling,
            "dim": dim,
            "bucket": min_bucket,
            "shape_mode": "multifunction",
            "layout": f"ane_4d_conv2d_{attn_layout}",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": "none",
            "pytorch_max_emb_diff": round(worst_pt_diff, 8),
            "pytorch_min_cos": round(worst_pt_cos, 9),
            "ab_benchmark": ab_results,
            "verification": verification,
            "samples": samples_payload,
        }
        (staging / "ref_check.json").write_text(json.dumps(ref_check, indent=2) + "\n", encoding="utf-8")

        if out_json is not None:
            summary = {
                "name": out_dir.name,
                "hf_id": hf_id,
                "revision": eff_rev,
                "kind": "embedding",
                "pooling": pooling,
                "dim": dim,
                "layout": f"ane_4d_conv2d_{attn_layout}",
                "gelu_mode": "exact" if gelu_approx == "none" else "tanh",
                "pad_token_id": pad_token_id,
                "buckets": buckets,
                "batch_sizes": batch_sizes,
                "disk_size_mb": disk_mb,
                "has_baseline_3d": bool(baseline_pkg and baseline_pkg.exists()),
                "baseline_3d_name": baseline_3d_dir.name if (baseline_pkg and baseline_pkg.exists() and baseline_3d_dir) else None,
                "pytorch_max_emb_diff": round(worst_pt_diff, 8),
                "pytorch_min_cos": round(worst_pt_cos, 9),
                "compute_plan_default_128": compute_plans_by_bucket.get("128"),
                "shapes": ab_results,
                "verification": verification,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Saved JSON summary -> {out_json}")

        gpu_total = sum(p["gpu_ops"] for p in per_fn_plans.values())
        if gpu_total != 0:
            raise RuntimeError(f"Expected 0 GPU ops across all functions, got {gpu_total}")
        failed = [k for k, v in verification.items() if not v["passed"]]
        if failed:
            raise RuntimeError(f"4D embedding verification failed for shapes: {failed}")

        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(staging, out_dir)
        print(f"\nSaved 4D embedding -> {out_dir} ({disk_mb:.2f} MB)")
        return {"manifest": manifest, "ref_check": ref_check, "ab_results": ab_results}
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def verify_pytorch_parity(
    hf_id: str = "BAAI/bge-small-en-v1.5",
    local_files_only: bool = True,
    shapes: tuple[tuple[int, int], ...] = ((1, 64), (1, 128), (1, 256), (1, 512), (8, 64), (8, 128)),
    tol: float = 1e-5,
) -> dict[str, dict[str, float]]:
    """Verify exact PyTorch FP32 parity between unmodified HF AutoModel and Ane4dBertEncoder."""
    hf_model = AutoModel.from_pretrained(
        hf_id,
        dtype=torch.float32,
        local_files_only=local_files_only,
        attn_implementation="eager",
    ).eval()

    results: dict[str, dict[str, float]] = {}
    for attn_layout in ("bhst", "bkhq"):
        for gelu_approx in ("none", "tanh"):
            enc = Ane4dBertEncoder.from_hf(hf_model, gelu_approx=gelu_approx, attn_layout=attn_layout)
            wrap = Ane4dEmbeddingWrapper(enc, pooling="cls", normalize=True).eval()

            worst_hidden = 0.0
            worst_emb = 0.0
            worst_cos = 1.0

            with torch.no_grad():
                for bs, seq_len in shapes:
                    torch.manual_seed(42 + bs * 1000 + seq_len)
                    input_ids = torch.randint(10, 20000, (bs, seq_len), dtype=torch.long)
                    attn_mask = torch.ones((bs, seq_len), dtype=torch.long)
                    for row in range(bs):
                        valid = max(2, (seq_len * (row % 3 + 1)) // 4)
                        attn_mask[row, valid:] = 0
                    pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
                    tok_type_ids = torch.zeros_like(input_ids)
                    mask_bias = (1.0 - attn_mask.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4

                    ref_hidden = hf_model(
                        input_ids=input_ids,
                        attention_mask=mask_bias,
                        position_ids=pos_ids,
                        token_type_ids=tok_type_ids,
                        return_dict=False,
                    )[0]  # (B, S, C)
                    ref_emb = F.normalize(ref_hidden[:, 0, :], p=2, dim=-1, eps=1e-12)

                    pred_hidden_4d = enc(input_ids, mask_bias)  # (B, C, 1, S)
                    pred_hidden = pred_hidden_4d.squeeze(2).transpose(1, 2)  # (B, S, C)
                    pred_emb = wrap(input_ids, mask_bias)

                    h_diff = float((ref_hidden - pred_hidden).abs().max().item())
                    e_diff = float((ref_emb - pred_emb).abs().max().item())
                    cos = float(F.cosine_similarity(ref_emb, pred_emb, dim=-1).min().item())

                    worst_hidden = max(worst_hidden, h_diff)
                    worst_emb = max(worst_emb, e_diff)
                    worst_cos = min(worst_cos, cos)

            key = f"{attn_layout}_gelu-{gelu_approx}"
            results[key] = {
                "max_hidden_abs_diff": worst_hidden,
                "max_emb_abs_diff": worst_emb,
                "min_cosine_sim": worst_cos,
            }
            print(
                f"[parity {key:<18}] max_hidden_diff={worst_hidden:.3e} "
                f"max_emb_diff={worst_emb:.3e} min_cos={worst_cos:.9f}"
            )
            if gelu_approx == "none" and worst_hidden >= tol:
                raise AssertionError(
                    f"4D exact GELU parity failed for {key}: max_hidden_diff={worst_hidden:.3e} >= {tol:.1e}"
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ANE 4D Conv2d pass & exporter for BERT/MiniLM/XLM-RoBERTa encoders and rerankers.")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5", help="HuggingFace repo ID or local path")
    parser.add_argument("--task", choices=["auto", "embedding", "reranker"], default="auto")
    parser.add_argument("--pooling", choices=["auto", "cls", "mean"], default="auto")
    parser.add_argument("--revision", default=None, help="Pinned HF commit SHA")
    parser.add_argument("--out-dir", default=None, help="Output directory to export multifunction .mlpackage")
    parser.add_argument("--out-json", default=None, help="Optional path to write clean JSON benchmark summary")
    parser.add_argument("--buckets", default="64,128,256,512")
    parser.add_argument("--batch-sizes", default="1,8")
    parser.add_argument(
        "--s512-batches",
        default="4",
        help="Comma-separated batch sizes >1 to also export for seq_len>=512 (e.g. '4', '4,8', or '' to skip).",
    )
    parser.add_argument("--attn-layout", choices=["bkhq", "bhst"], default="bkhq")
    parser.add_argument("--gelu-approx", choices=["none", "tanh"], default="none")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--no-local-files-only", action="store_false", dest="local_files_only")
    parser.add_argument("--baseline-3d-dir", default=None)
    parser.add_argument("--query-prefix", default=None, help="Optional query prefix saved into model_manifest.json (defaults to official BGE prefixes when known).")
    parser.add_argument("--bench-iters", type=int, default=None, help="Override per-shape benchmark iteration count (uses warmup=min(1, N)).")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    is_local = os.path.isdir(args.model)
    eff_rev = None if is_local else (args.revision or PINNED_REVISIONS.get(args.model))
    rev_kwargs: dict[str, Any] = {} if not eff_rev else {"revision": eff_rev}
    out_json_path = Path(args.out_json).expanduser().resolve() if args.out_json else None

    if args.verify_only or args.out_dir is None:
        if args.task == "reranker" or "ms-marco" in args.model.lower() or "reranker" in args.model.lower():
            model, tok, _ = _load_model_and_tokenizer(
                args.model, task="reranker", local_files_only=args.local_files_only, revision=args.revision
            )
            wrap = Ane4dSequenceClassificationWrapper(model, gelu_approx=args.gelu_approx, attn_layout=args.attn_layout).eval()
            lid = args.model.lower()
            pairs = _reranker_sample_pairs(multilingual=("bge-reranker" in lid or "xlm" in lid or "multilingual" in lid))
            enc = tok([p[0] for p in pairs[:4]], [p[1] for p in pairs[:4]], padding="max_length", max_length=128, truncation=True, return_tensors="pt")
            mb = (1.0 - enc["attention_mask"].to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
            with torch.no_grad():
                ref = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], return_dict=False)[0]
                pred = wrap(enc["input_ids"], mb)
            print(f"[reranker parity] max_diff={(ref - pred).abs().max().item():.3e}")
        else:
            verify_pytorch_parity(hf_id=args.model, local_files_only=args.local_files_only)
    else:
        buckets = [int(x.strip()) for x in args.buckets.split(",") if x.strip()]
        batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        s512_batch_sizes = tuple(int(x.strip()) for x in args.s512_batches.split(",") if x.strip())
        cfg = AutoConfig.from_pretrained(args.model, local_files_only=(True if is_local else args.local_files_only), **rev_kwargs)
        resolved = _detect_task(args.model, cfg, args.task)
        baseline_dir = Path(args.baseline_3d_dir).expanduser().resolve() if args.baseline_3d_dir else None
        if resolved == "reranker":
            export_reranker_4d(
                hf_id=args.model,
                out_dir=Path(args.out_dir).expanduser().resolve(),
                buckets=buckets,
                batch_sizes=batch_sizes,
                attn_layout=args.attn_layout,
                gelu_approx=args.gelu_approx,
                local_files_only=args.local_files_only,
                revision=args.revision,
                baseline_3d_dir=baseline_dir,
                out_json=out_json_path,
                s512_batch_sizes=s512_batch_sizes,
                bench_iters=args.bench_iters,
            )
        else:
            if args.pooling == "auto":
                pooling = "mean" if "multilingual" in args.model.lower() or "paraphrase" in args.model.lower() else "cls"
            else:
                pooling = args.pooling
            export_embedding_4d(
                hf_id=args.model,
                out_dir=Path(args.out_dir).expanduser().resolve(),
                buckets=buckets,
                batch_sizes=batch_sizes,
                pooling=pooling,
                normalize=True,
                attn_layout=args.attn_layout,
                gelu_approx=args.gelu_approx,
                local_files_only=args.local_files_only,
                revision=args.revision,
                baseline_3d_dir=baseline_dir,
                out_json=out_json_path,
                s512_batch_sizes=s512_batch_sizes,
                query_prefix=args.query_prefix,
                bench_iters=args.bench_iters,
            )
