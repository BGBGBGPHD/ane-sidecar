#!/usr/bin/env python3
"""Offline converter: Qwen/Qwen3-Embedding-0.6B -> CoreML W8A16 INT8 ANE multi-function .mlpackage.

Design notes:
- Inputs match Rust `ane-engine` zero-change contract:
    * `input_ids`: `[B, S]` int32
    * `mask_bias`: `[B, 1, 1, S]` float16 (`0.0` = attend, `-1e4` = pad)
- Causal mask (`[1, 1, S, S]`) and RoPE `(cos, sin)` (`[1, S, head_dim]`) are precomputed as
  static buffers per fixed bucket `S`, eliminating runtime mask/arange/trig ops for ANE.
- Last-token pooling + L2 normalization are baked inside the CoreML graph so `manifest.pooling`
  is `"none"`. The pooling logic locates the last token with `mask_bias >= -1.0`, so it works
  for BOTH right-padded (Rust `ane-engine`) and left-padded sequences.
- Applies `per_channel` `linear_symmetric` W8A16 INT8 weight quantization BEFORE
  `ct.utils.save_multifunction` (on Apple M4, `per_block` falls back 100% to CPU whereas
  `per_channel` keeps transformer matmuls on ANE).
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

HF_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_NAME = "qwen3-embedding-0.6b-int8"
DEFAULT_OUT_DIR = Path("~/.ane-sidecar/models").expanduser()
QUERY_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)
MASK_NEG_INF = -1e4
COS_THRESHOLD = 0.99


def _official_last_token_pool(
    last_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact Qwen3-Embedding last-token pooling supporting both left and right padding."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


class Qwen3RefWrapper(nn.Module):
    """Unmodified HuggingFace Qwen3Model FP32 reference wrapper."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        pooled = _official_last_token_pool(out.last_hidden_state, attention_mask)
        return F.normalize(pooled.to(torch.float32), p=2, dim=-1, eps=1e-12)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return weight * (x * torch.rsqrt(variance + eps))


def _rotate_half(x: torch.Tensor, half_dim: int) -> torch.Tensor:
    return torch.cat((-x[..., half_dim:], x[..., :half_dim]), dim=-1)


def _repeat_kv_static(x: torch.Tensor, n_rep: int, bs: int, num_kv_heads: int, seq_len: int, head_dim: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    # Pure 4D head-interleave avoiding aten::Int and 5D expand/reshape issues in coremltools 9.0.
    parts = [x[:, i : i + 1, :, :] for i in range(num_kv_heads) for _ in range(n_rep)]
    return torch.cat(parts, dim=1)


class Qwen3AneWrapper(nn.Module):
    """Trace-clean, ANE-friendly Qwen3-Embedding wrapper for a fixed `(B, S)` bucket.

    Avoids `aten::Int`, dynamic shape unpacking, `create_causal_mask`, and `DynamicCache` by
    invoking the exact Qwen3 parameter modules with static Python shapes `(bs, seq_len)`.

    Accepts `input_ids: [B, S]` and `mask_bias: [B, 1, 1, S]` (`0.0` = attend, `-1e4` = pad).
    Outputs L2-normalized `[B, hidden_size]` FP32 embedding.
    """

    def __init__(self, model: nn.Module, batch_size: int, seq_len: int) -> None:
        super().__init__()
        self.model = model
        self.bs = int(batch_size)
        self.seq_len = int(seq_len)
        cfg = model.config
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.half_dim = self.head_dim // 2
        self.hidden_size = int(cfg.hidden_size)
        self.attn_dim = self.num_heads * self.head_dim
        self.scaling = float(self.head_dim ** -0.5)
        self.rms_eps = float(cfg.rms_norm_eps)

        # Static position ids [1, S]
        pos_ids = torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0)
        self.register_buffer("pos_ids_f", pos_ids.to(torch.float32), persistent=False)

        # Static causal additive mask [1, 1, S, S]: 0.0 for kv <= q, -1e4 for kv > q
        causal_bool = torch.triu(
            torch.ones((self.seq_len, self.seq_len), dtype=torch.bool), diagonal=1
        )
        causal_bias = causal_bool.to(torch.float32).unsqueeze(0).unsqueeze(0) * MASK_NEG_INF
        self.register_buffer("causal_bias", causal_bias, persistent=False)

        # Precompute static RoPE cos/sin [1, 1, S, head_dim] directly from the model's rotary_emb
        dummy_x = torch.zeros((1, self.seq_len, self.hidden_size), dtype=torch.float32)
        with torch.no_grad():
            cos, sin = model.rotary_emb(dummy_x, pos_ids)
        self.register_buffer("rope_cos", cos.to(torch.float32).unsqueeze(1), persistent=False)
        self.register_buffer("rope_sin", sin.to(torch.float32).unsqueeze(1), persistent=False)

        # Precomputed neg-one tensor matching pos_ids_f shape for branchless torch.where
        self.register_buffer(
            "neg_one", torch.full_like(self.pos_ids_f, -1.0), persistent=False
        )

    def forward(self, input_ids: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
        bs = self.bs
        seq_len = self.seq_len
        num_heads = self.num_heads
        num_kv_heads = self.num_kv_heads
        n_rep = self.n_rep
        head_dim = self.head_dim
        half_dim = self.half_dim
        hidden_size = self.hidden_size
        attn_dim = self.attn_dim
        scaling = self.scaling
        eps = self.rms_eps
        cos = self.rope_cos
        sin = self.rope_sin

        # Combine static causal mask [1, 1, S, S] with incoming padding mask_bias [B, 1, 1, S].
        # Result: [B, 1, S, S] (values in {0, -1e4, -2e4}, all safe in FP16 range [-65504, 65504]).
        attn_4d = self.causal_bias + mask_bias.to(torch.float32)

        hidden_states = self.model.embed_tokens(input_ids)

        for layer in self.model.layers:
            # Pre-norm + Self-Attention
            residual = hidden_states
            normed = _rms_norm(hidden_states, layer.input_layernorm.weight, eps)
            attn = layer.self_attn

            q = attn.q_proj(normed).reshape(bs, seq_len, num_heads, head_dim)
            q = _rms_norm(q, attn.q_norm.weight, eps).transpose(1, 2)
            k = attn.k_proj(normed).reshape(bs, seq_len, num_kv_heads, head_dim)
            k = _rms_norm(k, attn.k_norm.weight, eps).transpose(1, 2)
            v = attn.v_proj(normed).reshape(bs, seq_len, num_kv_heads, head_dim).transpose(1, 2)

            # Static RoPE
            q = (q * cos) + (_rotate_half(q, half_dim) * sin)
            k = (k * cos) + (_rotate_half(k, half_dim) * sin)

            # GQA repeat KV
            k = _repeat_kv_static(k, n_rep, bs, num_kv_heads, seq_len, head_dim)
            v = _repeat_kv_static(v, n_rep, bs, num_kv_heads, seq_len, head_dim)

            # Scaled dot-product attention (scale Q to save S*S mul at long context)
            attn_weights = torch.matmul(q * scaling, k.transpose(2, 3)) + attn_4d
            attn_probs = F.softmax(attn_weights, dim=-1)
            attn_out = torch.matmul(attn_probs, v)
            attn_out = attn_out.transpose(1, 2).reshape(bs, seq_len, attn_dim)
            hidden_states = residual + attn.o_proj(attn_out)

            # Post-norm + SwiGLU MLP
            residual = hidden_states
            normed_mlp = _rms_norm(hidden_states, layer.post_attention_layernorm.weight, eps)
            mlp = layer.mlp
            mlp_out = mlp.down_proj(F.silu(mlp.gate_proj(normed_mlp)) * mlp.up_proj(normed_mlp))
            hidden_states = residual + mlp_out

        hidden_states = _rms_norm(hidden_states, self.model.norm.weight, eps)  # [B, S, H]

        # Last-token pooling from mask_bias ([B, 1, 1, S]) >= -1.0.
        # Works for both right-padded and left-padded sequences without dim-0 squeeze.
        valid_bool = mask_bias.squeeze(1).squeeze(1) >= -1.0  # [B, S]
        valid_pos = torch.where(valid_bool, self.pos_ids_f, self.neg_one)  # [B, S]
        max_pos = valid_pos.max(dim=1, keepdim=True).values.clamp(min=0.0)  # [B, 1]
        last_mask = (self.pos_ids_f == max_pos).unsqueeze(-1).to(hidden_states.dtype)  # [B, S, 1]
        pooled = (hidden_states * last_mask).sum(dim=1)  # [B, H]

        pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
        return pooled.to(torch.float32)


def _attention_mask_to_bias(attention_mask: np.ndarray, dtype: Any) -> np.ndarray:
    """Convert [B, S] int attention_mask (1=attend, 0=pad) to [B, 1, 1, S] additive bias."""
    return ((1.0 - attention_mask.astype(np.float32))[:, None, None, :] * MASK_NEG_INF).astype(dtype)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def _min_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return min(_cosine_similarity(a[i], b[i]) for i in range(a.shape[0]))


def _dir_size_mb(path: Path) -> float:
    total = sum(
        os.path.getsize(os.path.join(root, fname))
        for root, _, files in os.walk(path)
        for fname in files
    )
    return round(total / (1024 * 1024), 2)


def _save_tokenizer_json(tokenizer: Any, out_path: Path) -> None:
    if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
        tokenizer.backend_tokenizer.save(str(out_path))
        return
    tokenizer.save_pretrained(str(out_path.parent))
    if not out_path.exists():
        raise RuntimeError(f"Tokenizer did not produce {out_path}")


def _analyze_compute_plan(
    compiled_model_path: str, function_name: str = "main"
) -> tuple[dict[str, Any], dict[str, Counter[str]]]:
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
        empty = {
            "total_ops": 0,
            "ane_ops": 0,
            "cpu_ops": 0,
            "gpu_ops": 0,
            "ane_op_pct": 0.0,
            "ane_cost_pct": 0.0,
        }
        return empty, {"cpu": Counter(), "gpu": Counter()}

    fn = program.functions.get(function_name)
    if fn is None:
        fn_key = next(iter(program.functions.keys()))
        fn = program.functions[fn_key]

    total_ops = 0
    ane_ops = 0
    cpu_ops = 0
    gpu_ops = 0
    total_cost = 0.0
    ane_cost = 0.0
    cpu_op_types: Counter[str] = Counter()
    gpu_op_types: Counter[str] = Counter()

    for op in fn.block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        preferred = usage.preferred_compute_device
        cost_obj = plan.get_estimated_cost_for_mlprogram_operation(op)
        weight = float(cost_obj.weight) if cost_obj is not None else 0.0
        op_type = getattr(op, "op_type", None) or getattr(op, "operator_name", "unknown")

        total_ops += 1
        total_cost += weight
        if isinstance(preferred, MLNeuralEngineComputeDevice):
            ane_ops += 1
            ane_cost += weight
        elif isinstance(preferred, MLGPUComputeDevice):
            gpu_ops += 1
            gpu_op_types[str(op_type)] += 1
        elif isinstance(preferred, MLCPUComputeDevice):
            cpu_ops += 1
            cpu_op_types[str(op_type)] += 1
        else:
            cpu_ops += 1
            cpu_op_types[str(op_type)] += 1

    summary = {
        "total_ops": total_ops,
        "ane_ops": ane_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "ane_op_pct": round(100.0 * ane_ops / total_ops, 2) if total_ops > 0 else 0.0,
        "ane_cost_pct": round(100.0 * ane_cost / total_cost, 2) if total_cost > 0 else 0.0,
    }
    return summary, {"cpu": cpu_op_types, "gpu": gpu_op_types}


def _benchmark_latency_ms(
    model: ct.models.MLModel,
    inp: dict[str, np.ndarray],
    warmup: int = 5,
    iters: int = 20,
) -> float:
    for _ in range(warmup):
        model.predict(inp)
    samples_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(inp)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(samples_ms)), 3)


def _sample_inputs() -> list[dict[str, str]]:
    return [
        {
            "text": (
                f"{QUERY_PREFIX}Apple Neural Engine accelerates on-device machine learning inference."
            )
        },
        {"text": "The quick brown fox jumps over the lazy dog near the riverbank."},
        {
            "text": "CoreML compiles MLProgram graphs into hardware-specific execution plans."
        },
    ]


def _long_sample_for_bucket(bucket: int) -> dict[str, str]:
    base = (
        "Apple Silicon unifies the CPU, GPU, and Neural Engine around a high-bandwidth shared "
        "memory architecture, allowing CoreML MLProgram graphs to execute quantized transformer "
        "workloads directly on the ANE with minimal host-device copying overhead. "
        "Long-context causal embedding models such as Qwen3-Embedding rely on rotary position "
        "embeddings, grouped-query attention with QK RMS normalization, SwiGLU feed-forward "
        "networks, and last-token pooling followed by L2 normalization. "
    )
    repeats = max(1, (bucket // 45) + 1)
    return {"text": base * repeats}


def _tokenize_right_padded(
    tokenizer: Any,
    text: str,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
    finally:
        tokenizer.padding_side = old_side
    return enc["input_ids"].astype(np.int32), enc["attention_mask"].astype(np.int32)


def _tokenize_left_padded(
    tokenizer: Any,
    text: str,
    max_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
    finally:
        tokenizer.padding_side = old_side
    return enc["input_ids"].astype(np.int32), enc["attention_mask"].astype(np.int32)


PINNED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def _load_qwen3_fp32(
    model_source: str,
    local_files_only: bool,
    revision: str | None = None,
) -> tuple[nn.Module, Any]:
    is_local_dir = Path(model_source).is_dir()
    effective_revision = None if is_local_dir else (revision or PINNED_REVISION)
    rev_kwargs: dict[str, Any] = {"revision": effective_revision} if effective_revision else {}

    config = AutoConfig.from_pretrained(model_source, local_files_only=local_files_only, **rev_kwargs)
    config.use_cache = False
    load_kwargs: dict[str, Any] = {
        "config": config,
        "dtype": torch.float32,
        "local_files_only": local_files_only,
        "use_safetensors": True,
        "attn_implementation": "eager",
        **rev_kwargs,
    }
    try:
        model = AutoModel.from_pretrained(model_source, **load_kwargs)
    except TypeError:
        load_kwargs.pop("dtype", None)
        load_kwargs["torch_dtype"] = torch.float32
        model = AutoModel.from_pretrained(model_source, **load_kwargs)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_files_only, **rev_kwargs)
    return model, tokenizer


def _apply_int8_weight_quantization(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    import coremltools.optimize.coreml as cto

    qcfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
        )
    )
    return cto.linear_quantize_weights(mlmodel, config=qcfg)


def _diagnose_model_numerics(
    base_model: nn.Module,
    tokenizer: Any,
    ref_wrapper: Qwen3RefWrapper,
) -> None:
    """Sanity-check hidden-state magnitudes and right/left padding behavior in PyTorch FP32."""
    sample_text = _sample_inputs()[0]["text"]
    ids_r, mask_r = _tokenize_right_padded(tokenizer, sample_text, 128)
    ids_l, mask_l = _tokenize_left_padded(tokenizer, sample_text, 128)

    with torch.no_grad():
        raw_out = base_model(
            input_ids=torch.from_numpy(ids_r.astype(np.int64)),
            attention_mask=torch.from_numpy(mask_r.astype(np.int64)),
            use_cache=False,
            return_dict=True,
        )
        hs = raw_out.last_hidden_state
        max_abs_hs = float(hs.abs().max().item())
        last_idx = int(mask_r.sum()) - 1
        last_vec = hs[0, last_idx]
        last_norm = float(torch.linalg.norm(last_vec).item())
        last_max_abs = float(last_vec.abs().max().item())

        # Check unpadded vs right-padded exact equivalence (causal attention invariant)
        unpad_len = int(mask_r.sum())
        ref_r = ref_wrapper(
            torch.from_numpy(ids_r.astype(np.int64)),
            torch.from_numpy(mask_r.astype(np.int64)),
        )
        ref_unpad = ref_wrapper(
            torch.from_numpy(ids_r[:, :unpad_len].astype(np.int64)),
            torch.ones((1, unpad_len), dtype=torch.int64),
        )
        diff_unpad = float((ref_r - ref_unpad).abs().max().item())

        # Check wrapper matches unmodified AutoModel on right-padded AND left-padded inputs
        wrap_128 = Qwen3AneWrapper(base_model, batch_size=1, seq_len=128).eval()
        mb_r = torch.from_numpy(_attention_mask_to_bias(mask_r, np.float32))
        mb_l = torch.from_numpy(_attention_mask_to_bias(mask_l, np.float32))
        out_wrap_r = wrap_128(torch.from_numpy(ids_r.astype(np.int64)), mb_r)
        diff_wrap_r = float((ref_r - out_wrap_r).abs().max().item())

        ref_l = ref_wrapper(
            torch.from_numpy(ids_l.astype(np.int64)),
            torch.from_numpy(mask_l.astype(np.int64)),
        )
        out_wrap_l = wrap_128(torch.from_numpy(ids_l.astype(np.int64)), mb_l)
        diff_wrap_l = float((ref_l - out_wrap_l).abs().max().item())

    print(
        f"[Diagnostics] tokenizer.padding_side={tokenizer.padding_side!r}, "
        f"pad_token_id={tokenizer.pad_token_id}, eos_token_id={tokenizer.eos_token_id}, "
        f"hidden_size={base_model.config.hidden_size}, layers={base_model.config.num_hidden_layers}, "
        f"heads={base_model.config.num_attention_heads}/{base_model.config.num_key_value_heads}"
    )
    print(
        f"[Diagnostics] last_hidden_state max_abs={max_abs_hs:.3f}, "
        f"last_token_max_abs={last_max_abs:.3f}, last_token_l2_norm={last_norm:.3f}"
    )
    print(
        f"[Diagnostics] diff(right_pad vs unpad)={diff_unpad:.3e}, "
        f"diff(wrapper vs ref, right_pad)={diff_wrap_r:.3e}, "
        f"diff(wrapper vs ref, left_pad)={diff_wrap_l:.3e}"
    )
    if diff_wrap_r > 1e-4 or diff_wrap_l > 1e-4:
        raise RuntimeError(
            f"Wrapper mismatch vs official HF Qwen3Model: right={diff_wrap_r:.3e}, left={diff_wrap_l:.3e}"
        )


def _parse_specs(raw_buckets: str, include_b4: bool) -> list[tuple[int, int]]:
    buckets = sorted({int(x.strip()) for x in raw_buckets.split(",") if x.strip()})
    if not buckets or any(b <= 0 for b in buckets):
        raise ValueError(f"Invalid buckets: {raw_buckets}")
    specs = [(1, b) for b in buckets]
    if include_b4 and 128 in buckets:
        specs.append((4, 128))
    return specs


def convert_qwen3(
    out_dir: Path,
    buckets: list[int],
    include_b4: bool,
    quantize: str,
    local_files_only: bool,
    warmup: int,
    iters: int,
    model_path: str | None = None,
    skip_quant_check: bool = False,
    revision: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_name = MODEL_NAME if quantize == "int8" else "qwen3-embedding-0.6b-fp16"
    target_dir = out_dir / effective_name
    staging_dir = out_dir / f".{effective_name}.staging-{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    mlpackage_path = staging_dir / "model.mlpackage"
    tokenizer_path = staging_dir / "tokenizer.json"
    manifest_path = staging_dir / "model_manifest.json"
    ref_check_path = staging_dir / "ref_check.json"

    fn_specs = [(1, b) for b in buckets]
    if include_b4 and 128 in buckets:
        fn_specs.append((4, 128))

    print(
        f"\n=== Converting {effective_name} ({HF_ID}) "
        f"[quant={quantize} specs={fn_specs} mask=mask_bias:float16] ==="
    )

    try:
        t0 = time.perf_counter()
        model_source = model_path or HF_ID
        base_model, tokenizer = _load_qwen3_fp32(
            model_source=model_source,
            local_files_only=local_files_only or (model_path is not None),
            revision=revision,
        )
        dim = int(base_model.config.hidden_size)
        print(f"Loaded {model_source} (hf_id={HF_ID}, dim={dim}) in {time.perf_counter() - t0:.2f}s")

        ref_wrapper = Qwen3RefWrapper(base_model).eval()
        _diagnose_model_numerics(base_model, tokenizer, ref_wrapper)

        function_names: dict[str, str] = {}
        batch_functions: dict[str, str] = {}
        per_bucket_compute_plans: dict[str, dict[str, Any]] = {}
        exported_batch_sizes: list[int] = []

        t_conv = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="qwen3_ane_") as tmpdir:
            desc = ct.utils.MultiFunctionDescriptor()
            for bs, seq_len in fn_specs:
                fn_name = f"b{bs}_s{seq_len}"
                shape_key = f"{bs}x{seq_len}"
                t_fn = time.perf_counter()

                wrapper = Qwen3AneWrapper(base_model, batch_size=bs, seq_len=seq_len).eval()
                dummy_ids = torch.randint(10, 1000, (bs, seq_len), dtype=torch.long)
                dummy_attn = torch.ones((bs, seq_len), dtype=torch.long)
                for row in range(bs):
                    valid_len = max(1, (seq_len * (row % 3 + 1)) // 4)
                    dummy_attn[row, valid_len:] = 0
                dummy_mask = (1.0 - dummy_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * MASK_NEG_INF

                with torch.no_grad():
                    traced = torch.jit.trace(wrapper, (dummy_ids, dummy_mask), strict=False).eval()
                    ref_out = ref_wrapper(dummy_ids, dummy_attn)
                    traced_out = traced(dummy_ids, dummy_mask)
                    if ref_out.shape != (bs, dim):
                        raise RuntimeError(
                            f"Unexpected output shape {tuple(ref_out.shape)}, expected ({bs}, {dim})"
                        )
                    trace_diff = float((ref_out - traced_out).abs().max().item())
                    if trace_diff > 1e-4:
                        raise RuntimeError(f"Trace mismatch at {shape_key}: max_diff={trace_diff:.3e}")

                print(f"  [{fn_name}] traced OK (max_diff={trace_diff:.3e}); running ct.convert...")
                mlmodel_b = ct.convert(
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

                if quantize == "int8":
                    print(f"  [{fn_name}] applying per_channel linear_symmetric INT8 quantization...")
                    mlmodel_b = _apply_int8_weight_quantization(mlmodel_b)

                pkg_b = Path(tmpdir) / f"{fn_name}.mlpackage"
                mlmodel_b.save(str(pkg_b))
                pkg_b_mb = _dir_size_mb(pkg_b)

                # Free conversion graph before loading compiled model for MLComputePlan
                del mlmodel_b, traced, wrapper
                gc.collect()

                loaded_b = ct.models.MLModel(str(pkg_b), compute_units=ct.ComputeUnit.CPU_AND_NE)
                plan_b, op_breakdown = _analyze_compute_plan(loaded_b.get_compiled_model_path(), "main")
                del loaded_b
                gc.collect()

                if bs == 1:
                    function_names[str(seq_len)] = fn_name
                    per_bucket_compute_plans[str(seq_len)] = plan_b
                else:
                    per_bucket_compute_plans[shape_key] = plan_b
                batch_functions[shape_key] = fn_name
                if bs not in exported_batch_sizes:
                    exported_batch_sizes.append(bs)

                desc.add_function(str(pkg_b), src_function_name="main", target_function_name=fn_name)
                print(
                    f"  [{fn_name}] saved ({pkg_b_mb:.2f} MB) in {time.perf_counter() - t_fn:.1f}s | "
                    f"ANE={plan_b['ane_ops']}/{plan_b['total_ops']} ({plan_b['ane_op_pct']:.2f}% ops, "
                    f"{plan_b['ane_cost_pct']:.2f}% cost) CPU={plan_b['cpu_ops']} GPU={plan_b['gpu_ops']}"
                )
                if op_breakdown["cpu"]:
                    print(f"    CPU op types: {dict(op_breakdown['cpu'].most_common(12))}")
                if op_breakdown["gpu"]:
                    print(f"    GPU op types: {dict(op_breakdown['gpu'].most_common(12))}")

            default_fn = f"b1_s{buckets[0]}"
            desc.default_function_name = default_fn
            print(f"Merging {len(fn_specs)} functions via save_multifunction (default={default_fn})...")
            ct.utils.save_multifunction(desc, str(mlpackage_path))

        size_mb = _dir_size_mb(mlpackage_path)
        print(
            f"Merged multifunction package -> {mlpackage_path} ({size_mb:.2f} MB) "
            f"in {time.perf_counter() - t_conv:.1f}s"
        )

        # Verify tokenizer.json
        _save_tokenizer_json(tokenizer, tokenizer_path)
        print(f"Saved {tokenizer_path} ({os.path.getsize(tokenizer_path) / (1024*1024):.2f} MB)")

        # Numerical verification & latency benchmarking across ALL exported functions
        samples = _sample_inputs()
        verification: dict[str, Any] = {}
        latency_ms: dict[str, float] = {}
        throughput_items_per_sec: dict[str, float] = {}
        batch_latency_ms: dict[str, float] = {}
        batch_throughput_items_per_sec: dict[str, float] = {}
        all_passed = True

        print("\nVerifying numerical parity & latency across ALL buckets (CPU_AND_NE):")
        for idx, (bs, seq_len) in enumerate(fn_specs):
            shape_key = f"{bs}x{seq_len}"
            fn_name = batch_functions[shape_key]
            if bs == 1:
                sample = samples[idx] if seq_len <= 128 else _long_sample_for_bucket(seq_len)
                ids_np, mask_np = _tokenize_right_padded(tokenizer, sample["text"], seq_len)
            else:
                ids_l = []
                mask_l = []
                for row in range(bs):
                    s_row = samples[row % len(samples)]
                    i_r, m_r = _tokenize_right_padded(tokenizer, s_row["text"], seq_len)
                    ids_l.append(i_r)
                    mask_l.append(m_r)
                ids_np = np.concatenate(ids_l, axis=0)
                mask_np = np.concatenate(mask_l, axis=0)

            active_tokens = [int(mask_np[r].sum()) for r in range(bs)]
            with torch.no_grad():
                ref = ref_wrapper(
                    torch.from_numpy(ids_np.astype(np.int64)),
                    torch.from_numpy(mask_np.astype(np.int64)),
                ).cpu().numpy()

            coreml_inp = {
                "input_ids": ids_np,
                "mask_bias": _attention_mask_to_bias(mask_np, np.float16),
            }
            loaded_fn = ct.models.MLModel(
                str(mlpackage_path),
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                function_name=fn_name,
            )
            pred = np.asarray(loaded_fn.predict(coreml_inp)["output"], dtype=np.float32)
            lat = _benchmark_latency_ms(loaded_fn, coreml_inp, warmup=warmup, iters=iters)
            tput = round(bs * 1000.0 / lat, 2) if lat > 0 else 0.0
            del loaded_fn
            gc.collect()

            batch_latency_ms[shape_key] = lat
            batch_throughput_items_per_sec[shape_key] = tput
            ver_key = str(seq_len) if bs == 1 else shape_key
            latency_ms[ver_key] = lat
            throughput_items_per_sec[ver_key] = tput

            cos = _min_row_cosine(ref, pred)
            max_diff = float(np.max(np.abs(ref - pred)))
            has_nan = bool(np.isnan(pred).any() or np.isinf(pred).any())
            pred_norm = float(np.linalg.norm(pred[0]))
            passed = (not has_nan) and (cos >= COS_THRESHOLD)

            verification[ver_key] = {
                "cosine_sim": round(cos, 6),
                "max_abs_diff": round(max_diff, 6),
                "pred_l2_norm": round(pred_norm, 6),
                "active_tokens": active_tokens,
                "latency_ms": lat,
                "throughput_items_per_sec": tput,
                "passed": passed,
            }
            print(
                f"  {fn_name:<8} ({shape_key:<6}, tok={active_tokens}): "
                f"cos={cos:.6f}, max_diff={max_diff:.6f}, norm={pred_norm:.5f}, "
                f"lat={lat:.3f} ms, tput={tput:.2f} items/s [{'PASS' if passed else 'FAIL'}]"
            )
            if not passed:
                all_passed = False

        # Reference check records at b=1, s=128 (or smallest bucket if 128 absent)
        ref_bucket = 128 if 128 in buckets else buckets[0]
        ref_fn_name = function_names[str(ref_bucket)]
        ref_model = ct.models.MLModel(
            str(mlpackage_path),
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            function_name=ref_fn_name,
        )
        ref_records: list[dict[str, Any]] = []
        for s_idx, sample in enumerate(samples):
            ids_np, mask_np = _tokenize_right_padded(tokenizer, sample["text"], ref_bucket)
            with torch.no_grad():
                ref = ref_wrapper(
                    torch.from_numpy(ids_np.astype(np.int64)),
                    torch.from_numpy(mask_np.astype(np.int64)),
                ).cpu().numpy()
            coreml_inp = {
                "input_ids": ids_np,
                "mask_bias": _attention_mask_to_bias(mask_np, np.float16),
            }
            pred = np.asarray(ref_model.predict(coreml_inp)["output"], dtype=np.float32)
            cos_s = _cosine_similarity(ref, pred)
            max_diff_s = float(np.max(np.abs(ref - pred)))
            ref_records.append(
                {
                    **sample,
                    "bucket": ref_bucket,
                    "input_ids": ids_np[0].tolist(),
                    "attention_mask": mask_np[0].tolist(),
                    "pytorch_fp32_output": [float(x) for x in ref.reshape(-1)],
                    "coreml_fp16_output": [float(x) for x in pred.reshape(-1)],
                    "cosine_sim": round(cos_s, 6),
                    "max_abs_diff": round(max_diff_s, 6),
                }
            )
            print(f"  ref_check[{s_idx}] @ b1_s{ref_bucket}: cos={cos_s:.6f}, max_diff={max_diff_s:.6f}")
            if cos_s < COS_THRESHOLD:
                all_passed = False

        # Also test left-padding parity at ref_bucket (non-fatal info check)
        ids_lp, mask_lp = _tokenize_left_padded(tokenizer, samples[0]["text"], ref_bucket)
        with torch.no_grad():
            ref_lp = ref_wrapper(
                torch.from_numpy(ids_lp.astype(np.int64)),
                torch.from_numpy(mask_lp.astype(np.int64)),
            ).cpu().numpy()
        pred_lp = np.asarray(
            ref_model.predict(
                {
                    "input_ids": ids_lp,
                    "mask_bias": _attention_mask_to_bias(mask_lp, np.float16),
                }
            )["output"],
            dtype=np.float32,
        )
        print(
            f"  left-pad sanity check @ b1_s{ref_bucket}: "
            f"cos={_cosine_similarity(ref_lp, pred_lp):.6f}, "
            f"max_diff={float(np.max(np.abs(ref_lp - pred_lp))):.6f}"
        )
        del ref_model
        gc.collect()

        summary_key = "128" if "128" in per_bucket_compute_plans else str(buckets[0])
        manifest: dict[str, Any] = {
            "name": effective_name,
            "hf_id": HF_ID,
            "kind": "embedding",
            "pooling": "none",
            "dim": dim,
            "buckets": buckets,
            "max_length": max(buckets),
            "normalize": True,
            "query_prefix": QUERY_PREFIX,
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "shape_mode": "multifunction",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": quantize,
            "batch_sizes": exported_batch_sizes,
            "function_names": function_names,
            "batch_functions": batch_functions,
            "compute_plan": dict(per_bucket_compute_plans[summary_key]),
            "compute_plans_by_bucket": per_bucket_compute_plans,
            "latency_ms": latency_ms,
            "throughput_items_per_sec": throughput_items_per_sec,
            "batch_latency_ms": batch_latency_ms,
            "batch_throughput_items_per_sec": batch_throughput_items_per_sec,
            "disk_size_mb": size_mb,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {manifest_path}")

        ref_payload = {
            "name": effective_name,
            "kind": "embedding",
            "dim": dim,
            "bucket": ref_bucket,
            "shape_mode": "multifunction",
            "mask_input": "mask_bias",
            "mask_dtype": "float16",
            "quantize": quantize,
            "verification": verification,
            "samples": ref_records,
        }
        ref_check_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {ref_check_path}")

        if not all_passed and not skip_quant_check:
            raise RuntimeError(
                f"Verification failed (cosine_sim < {COS_THRESHOLD}): {json.dumps(verification, indent=2)}"
            )

        # Atomic swap into target_dir
        backup_dir = None
        if target_dir.exists():
            backup_dir = out_dir / f".{effective_name}.backup-{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        print(f"\nPromoted verified model -> {target_dir} ({size_mb:.2f} MB)")
        return {"manifest": manifest, "verification": verification}
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Qwen/Qwen3-Embedding-0.6B to CoreML W8A16 INT8 ANE multi-function .mlpackage."
    )
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model-path", type=str, default=None, help="Optional local model directory")
    parser.add_argument("--buckets", type=str, default="128,512,1024")
    parser.add_argument("--include-b4", action="store_true", help="Also export b4_s128")
    parser.add_argument("--quantize", choices=["int8", "none"], default="int8")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--revision",
        type=str,
        default=PINNED_REVISION,
        help="HuggingFace commit SHA revision to load (ignored for local --model-path)",
    )
    args = parser.parse_args()

    buckets = sorted({int(x.strip()) for x in args.buckets.split(",") if x.strip()})
    out_dir = Path(args.out_dir).expanduser().resolve()
    convert_qwen3(
        out_dir=out_dir,
        buckets=buckets,
        include_b4=args.include_b4,
        quantize=args.quantize,
        local_files_only=args.local_files_only,
        warmup=args.warmup,
        iters=args.iters,
        model_path=args.model_path,
        revision=args.revision,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
