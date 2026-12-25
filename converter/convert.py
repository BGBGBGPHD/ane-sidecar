#!/usr/bin/env python3
"""Offline HuggingFace -> CoreML (.mlpackage) converter optimized for ANE."""

from __future__ import annotations

import argparse
import inspect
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
import yaml
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "models.yaml"
DEFAULT_OUT_DIR = Path("~/.ane-sidecar/models").expanduser()


def load_presets(config_path: Path) -> dict[str, dict[str, Any]]:
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["presets"]


_ROBERTA_MODEL_TYPES = {"roberta", "xlm-roberta", "camembert"}


def _roberta_pos_offset(config: Any) -> int:
    """Return position_ids start offset (pad_token_id + 1) for RoBERTa-family models, else 0."""
    model_type = (getattr(config, "model_type", "") or "").lower()
    if model_type in _ROBERTA_MODEL_TYPES:
        pad_id = getattr(config, "pad_token_id", 1)
        return int(1 if pad_id is None else pad_id) + 1
    return 0


def _build_dynamic_position_ids(
    input_ids: torch.Tensor,
    pos_offset: int = 0,
    max_pos: int | None = None,
) -> torch.Tensor:
    """Compute [batch, seq_len] position IDs without freezing seq_len during trace."""
    pos = torch.cumsum(torch.ones_like(input_ids, dtype=torch.long), dim=1) - 1 + pos_offset
    if max_pos is not None:
        pos = pos.clamp(max=max_pos - 1)
    return pos


def _build_fixed_position_ids(
    input_ids: torch.Tensor,
    pos_offset: int = 0,
    max_pos: int | None = None,
) -> torch.Tensor:
    """Compute [1, seq_len] position IDs with arange (ANE-friendly for fixed buckets)."""
    pos = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0) + pos_offset
    if max_pos is not None:
        pos = pos.clamp(max=max_pos - 1)
    return pos


_CAUSAL_MODEL_TYPES = {
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "gemma",
    "gemma2",
    "gemma3",
    "phi",
    "phi3",
}


def _build_4d_attention_mask(
    attention_mask: torch.Tensor,
    is_causal: bool,
    dynamic_seq: bool,
) -> torch.Tensor:
    """Precompute a 4D additive float mask to bypass transformers masking_utils new_ones op."""
    # Use -1e4 (FP16-safe) instead of finfo(float32).min to avoid FP16 overflow/NaN.
    pad_mask = (1.0 - attention_mask.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
    if not is_causal:
        return pad_mask
    pos = _build_dynamic_position_ids(attention_mask) if dynamic_seq else _build_fixed_position_ids(attention_mask)
    causal_bool = pos.unsqueeze(2) < pos.unsqueeze(1)  # [B, S, S] where kv > q
    causal_mask = causal_bool.to(torch.float32).unsqueeze(1) * -1e4
    return pad_mask + causal_mask


def _apply_causal_to_bias(mask_bias: torch.Tensor, input_ids: torch.Tensor, dynamic_seq: bool) -> torch.Tensor:
    pos = _build_dynamic_position_ids(input_ids) if dynamic_seq else _build_fixed_position_ids(input_ids)
    causal_bool = pos.unsqueeze(2) < pos.unsqueeze(1)  # [B, S, S] where kv > q
    causal_mask = causal_bool.to(mask_bias.dtype).unsqueeze(1) * -1e4
    return mask_bias + causal_mask


def _attention_mask_to_bias(attention_mask: np.ndarray, dtype: Any) -> np.ndarray:
    """Convert [B, S] int attention_mask (1=attend, 0=pad) to [B, 1, 1, S] additive bias."""
    return ((1.0 - attention_mask.astype(np.float32))[:, None, None, :] * -1e4).astype(dtype)


def _accepts_arg(module: nn.Module, arg_name: str) -> bool:
    try:
        sig = inspect.signature(module.forward)
        return arg_name in sig.parameters
    except (TypeError, ValueError):
        return False


class EmbeddingWrapper(nn.Module):
    """Wraps a transformer backbone with pooling and optional L2 normalization."""

    def __init__(
        self,
        model: nn.Module,
        pooling: str,
        normalize: bool,
        dynamic_seq: bool = False,
        mask_mode: str = "bias",
    ) -> None:
        super().__init__()
        self.model = model
        self.pooling = pooling
        self.normalize = normalize
        self.dynamic_seq = dynamic_seq
        self.mask_mode = mask_mode
        self.has_position_ids = _accepts_arg(model, "position_ids")
        self.has_token_type_ids = _accepts_arg(model, "token_type_ids") and (
            getattr(model.config, "type_vocab_size", 0) or 0
        ) > 0
        model_type = (getattr(model.config, "model_type", "") or "").lower()
        self.is_causal = bool(getattr(model.config, "is_decoder", False)) or model_type in _CAUSAL_MODEL_TYPES
        self.pos_offset = _roberta_pos_offset(model.config)
        self.max_pos: int | None = getattr(model.config, "max_position_embeddings", None)

    def _pos_ids(
        self,
        input_ids: torch.Tensor,
        pos_offset: int | None = None,
        max_pos: int | None = None,
    ) -> torch.Tensor:
        eff_offset = self.pos_offset if pos_offset is None else pos_offset
        eff_max = self.max_pos if max_pos is None else max_pos
        return (
            _build_dynamic_position_ids(input_ids, pos_offset=eff_offset, max_pos=eff_max)
            if self.dynamic_seq
            else _build_fixed_position_ids(input_ids, pos_offset=eff_offset, max_pos=eff_max)
        )

    def forward(self, input_ids: torch.Tensor, mask_input: torch.Tensor) -> torch.Tensor:
        if self.mask_mode == "bias":
            attn_4d = (
                _apply_causal_to_bias(mask_input, input_ids, self.dynamic_seq)
                if self.is_causal
                else mask_input
            )
        else:
            attn_4d = _build_4d_attention_mask(mask_input, self.is_causal, self.dynamic_seq)

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_4d,
            "return_dict": False,
        }
        if self.has_position_ids:
            kwargs["position_ids"] = self._pos_ids(input_ids)
        if self.has_token_type_ids:
            kwargs["token_type_ids"] = torch.zeros_like(input_ids)

        outputs = self.model(**kwargs)
        hidden = outputs[0]  # [B, S, H]

        if self.pooling == "cls":
            pooled = hidden[:, 0, :]
        elif self.pooling == "mean":
            if self.mask_mode == "bias":
                # Only squeeze dims 1 (never dim 0 so B=1 and B>1 preserve batch axis).
                mb = mask_input.squeeze(1).squeeze(1).unsqueeze(-1)  # [B, S, 1]
                mask = (mb >= -1.0).to(hidden.dtype)
            else:
                mask = mask_input.unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
        elif self.pooling == "last":
            pos = self._pos_ids(input_ids, pos_offset=0, max_pos=None)
            if self.mask_mode == "bias":
                valid_bool = mask_input.squeeze(1).squeeze(1) >= -1.0
            else:
                valid_bool = mask_input > 0
            valid_pos = torch.where(valid_bool, pos, torch.full_like(pos, -1))
            max_pos = valid_pos.max(dim=1, keepdim=True).values.clamp(min=0)
            last_mask = (pos == max_pos).unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * last_mask).sum(dim=1)
        else:
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")

        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)

        return pooled.to(torch.float32)


class RerankerWrapper(nn.Module):
    """Wraps a sequence classification model outputting raw [B, 1] logits."""

    def __init__(self, model: nn.Module, dynamic_seq: bool = False, mask_mode: str = "bias") -> None:
        super().__init__()
        self.model = model
        self.dynamic_seq = dynamic_seq
        self.mask_mode = mask_mode
        self.has_position_ids = _accepts_arg(model, "position_ids")
        self.has_token_type_ids = _accepts_arg(model, "token_type_ids") and (
            getattr(model.config, "type_vocab_size", 0) or 0
        ) > 0
        model_type = (getattr(model.config, "model_type", "") or "").lower()
        self.is_causal = bool(getattr(model.config, "is_decoder", False)) or model_type in _CAUSAL_MODEL_TYPES
        self.pos_offset = _roberta_pos_offset(model.config)
        self.max_pos: int | None = getattr(model.config, "max_position_embeddings", None)

    def forward(self, input_ids: torch.Tensor, mask_input: torch.Tensor) -> torch.Tensor:
        if self.mask_mode == "bias":
            attn_4d = (
                _apply_causal_to_bias(mask_input, input_ids, self.dynamic_seq)
                if self.is_causal
                else mask_input
            )
        else:
            attn_4d = _build_4d_attention_mask(mask_input, self.is_causal, self.dynamic_seq)

        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_4d,
            "return_dict": False,
        }
        if self.has_position_ids:
            kwargs["position_ids"] = (
                _build_dynamic_position_ids(input_ids, pos_offset=self.pos_offset, max_pos=self.max_pos)
                if self.dynamic_seq
                else _build_fixed_position_ids(input_ids, pos_offset=self.pos_offset, max_pos=self.max_pos)
            )
        if self.has_token_type_ids:
            kwargs["token_type_ids"] = torch.zeros_like(input_ids)

        outputs = self.model(**kwargs)
        logits = outputs[0]  # [B, num_labels]
        return logits.to(torch.float32)


PINNED_REVISIONS: dict[str, str] = {
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d",
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}


def _load_hf_model(
    hf_id: str,
    kind: str,
    local_files_only: bool,
    revision: str | None = None,
) -> tuple[nn.Module, Any]:
    is_local_dir = Path(hf_id).is_dir()
    effective_revision = None if is_local_dir else (revision or PINNED_REVISIONS.get(hf_id))
    rev_kwargs: dict[str, Any] = {"revision": effective_revision} if effective_revision else {}

    config = AutoConfig.from_pretrained(hf_id, local_files_only=local_files_only, **rev_kwargs)
    if hasattr(config, "use_cache"):
        config.use_cache = False

    load_kwargs: dict[str, Any] = {
        "config": config,
        "dtype": torch.float32,
        "local_files_only": local_files_only,
        "use_safetensors": True,
        # Force eager attention so tracing emits standard matmul+softmax ops friendly to ANE.
        "attn_implementation": "eager",
        **rev_kwargs,
    }

    loader = AutoModel if kind == "embedding" else AutoModelForSequenceClassification
    try:
        model = loader.from_pretrained(hf_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("dtype", None)
        load_kwargs["torch_dtype"] = torch.float32
        model = loader.from_pretrained(hf_id, **load_kwargs)
    except ValueError:
        load_kwargs.pop("attn_implementation", None)
        model = loader.from_pretrained(hf_id, **load_kwargs)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_id, local_files_only=local_files_only, **rev_kwargs)
    return model, tokenizer


def _sample_inputs_for_kind(kind: str, query_prefix: str | None) -> list[dict[str, Any]]:
    if kind == "embedding":
        prefix = query_prefix or ""
        return [
            {"text": f"{prefix}Apple Neural Engine accelerates on-device machine learning inference."},
            {"text": "The quick brown fox jumps over the lazy dog near the riverbank."},
            {"text": "CoreML compiles MLProgram graphs into hardware-specific execution plans."},
        ]
    return [
        {
            "query": "What is the Apple Neural Engine?",
            "document": "The Apple Neural Engine (ANE) is a dedicated NPU integrated into Apple Silicon for low-power ML inference.",
        },
        {
            "query": "What is the Apple Neural Engine?",
            "document": "Bananas are a good source of potassium and dietary fiber.",
        },
        {
            "query": "How does CoreML optimize transformers?",
            "document": "CoreML converts PyTorch models to FP16 MLProgram format and dispatches supported ops to ANE.",
        },
    ]


def _tokenize_sample(
    tokenizer: Any,
    sample: dict[str, Any],
    kind: str,
    bucket: int,
) -> tuple[np.ndarray, np.ndarray]:
    if kind == "embedding":
        encoded = tokenizer(
            sample["text"],
            padding="max_length",
            truncation=True,
            max_length=bucket,
            return_tensors="np",
        )
    else:
        encoded = tokenizer(
            sample["query"],
            sample["document"],
            padding="max_length",
            truncation=True,
            max_length=bucket,
            return_tensors="np",
        )
    return encoded["input_ids"].astype(np.int32), encoded["attention_mask"].astype(np.int32)


def _tokenize_batch(
    tokenizer: Any,
    samples: list[dict[str, Any]],
    kind: str,
    batch_size: int,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    ids_list = []
    mask_list = []
    for i in range(batch_size):
        ids_i, mask_i = _tokenize_sample(tokenizer, samples[i % len(samples)], kind, seq_len)
        ids_list.append(ids_i)
        mask_list.append(mask_i)
    return np.concatenate(ids_list, axis=0), np.concatenate(mask_list, axis=0)


def _analyze_compute_plan(compiled_model_path: str, function_name: str = "main") -> dict[str, Any]:
    from coremltools.models.compute_plan import MLComputePlan
    from coremltools.models.compute_device import (
        MLCPUComputeDevice,
        MLGPUComputeDevice,
        MLNeuralEngineComputeDevice,
    )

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
        fn_key = next(iter(program.functions.keys()))
        fn = program.functions[fn_key]

    total_ops = 0
    ane_ops = 0
    cpu_ops = 0
    gpu_ops = 0
    total_cost = 0.0
    ane_cost = 0.0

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
        elif isinstance(preferred, MLGPUComputeDevice):
            gpu_ops += 1
        elif isinstance(preferred, MLCPUComputeDevice):
            cpu_ops += 1
        else:
            cpu_ops += 1

    return {
        "total_ops": total_ops,
        "ane_ops": ane_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "ane_op_pct": round(100.0 * ane_ops / total_ops, 2) if total_ops > 0 else 0.0,
        "ane_cost_pct": round(100.0 * ane_cost / total_cost, 2) if total_cost > 0 else 0.0,
    }


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a_flat, b_flat) / denom)


def _min_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return min(_cosine_similarity(a[i], b[i]) for i in range(a.shape[0]))


def _save_tokenizer_json(tokenizer: Any, out_path: Path) -> None:
    if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
        tokenizer.backend_tokenizer.save(str(out_path))
        return
    tokenizer.save_pretrained(str(out_path.parent))
    if not out_path.exists():
        raise RuntimeError(f"Tokenizer did not produce {out_path}")


def _dir_size_bytes(path: Path) -> int:
    return sum(
        os.path.getsize(os.path.join(root, fname))
        for root, _, files in os.walk(path)
        for fname in files
    )


def _dir_size_mb(path: Path) -> float:
    return round(_dir_size_bytes(path) / (1024 * 1024), 2)


def _make_coreml_inputs(
    ids_np: np.ndarray,
    mask_np: np.ndarray,
    mask_mode: str,
    mask_dtype_np: Any,
) -> dict[str, np.ndarray]:
    if mask_mode == "bias":
        return {
            "input_ids": ids_np,
            "mask_bias": _attention_mask_to_bias(mask_np, mask_dtype_np),
        }
    return {"input_ids": ids_np, "attention_mask": mask_np}


def _benchmark_latency_ms(
    model: ct.models.MLModel,
    inp: dict[str, np.ndarray],
    warmup: int = 10,
    iters: int = 30,
) -> float:
    for _ in range(warmup):
        model.predict(inp)
    samples_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.predict(inp)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(samples_ms)), 3)


def _build_wrapper(
    base_model: nn.Module,
    kind: str,
    pooling: str,
    normalize: bool,
    dynamic_seq: bool,
    mask_mode: str = "bias",
) -> nn.Module:
    if kind == "embedding":
        return EmbeddingWrapper(
            base_model,
            pooling=pooling,
            normalize=normalize,
            dynamic_seq=dynamic_seq,
            mask_mode=mask_mode,
        ).eval()
    if kind == "reranker":
        return RerankerWrapper(base_model, dynamic_seq=dynamic_seq, mask_mode=mask_mode).eval()
    raise ValueError(f"Unknown model kind: {kind}")


def _build_function_specs(buckets: list[int], batch_sizes: list[int]) -> list[tuple[int, int]]:
    """Build (batch, seq_len) pairs keeping compile time & memory balanced.

    - batch == 1: all sequence buckets (e.g. 64, 128, 256, 512)
    - 1 < batch <= 8: buckets <= 256 (e.g. 64, 128, 256)
    - batch > 8: seq_len == 128 (or smallest bucket if 128 absent)
    """
    specs: list[tuple[int, int]] = []
    for bs in batch_sizes:
        if bs == 1:
            seq_list = list(buckets)
        elif bs <= 8:
            seq_list = [s for s in buckets if s <= 256] or [buckets[0]]
        else:
            seq_list = [128] if 128 in buckets else [buckets[0]]
        for seq_len in seq_list:
            specs.append((bs, seq_len))
    return specs


def _apply_int8_weight_quantization(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    import coremltools.optimize.coreml as cto

    # Empirically on M4: per_channel linear_symmetric keeps ~96.4% ops on ANE,
    # whereas per_block falls back 100% of ops to CPU.
    qcfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
        )
    )
    return cto.linear_quantize_weights(mlmodel, config=qcfg)


def _parse_batch_sizes(raw: str | None, kind: str, preset: dict[str, Any]) -> list[int]:
    if raw is not None:
        sizes = [int(x.strip()) for x in raw.split(",") if x.strip()]
    elif "batch_sizes" in preset and preset["batch_sizes"]:
        sizes = [int(x) for x in preset["batch_sizes"]]
    else:
        # Capped at batch_size=8 by default: on Apple M4, b16_s128 regressed per-item throughput
        # vs b8_s128 on both FP16 (838.6 vs 867.3 items/s) and INT8 (870.1 vs 915.3 items/s).
        sizes = [1, 8]
    # Deduplicate preserving ascending order
    sizes = sorted(set(sizes))
    if not sizes or any(s <= 0 for s in sizes):
        raise ValueError(f"Invalid batch_sizes: {sizes}")
    return sizes


def convert_preset(
    name: str,
    preset: dict[str, Any],
    out_dir: Path,
    local_files_only: bool = False,
    shape_mode: str = "multifunction",
    mask_mode: str = "bias",
    mask_dtype: str = "float16",
    quantize: str = "none",
    batch_sizes_override: str | None = None,
    out_name: str | None = None,
    compat: str = "macos15",
    revision: str | None = None,
) -> dict[str, Any]:
    hf_id = preset["hf_id"]
    kind = preset["kind"]
    pooling = preset.get("pooling", "none" if kind == "reranker" else "mean")
    normalize = bool(preset.get("normalize", kind == "embedding"))
    buckets = [int(b) for b in preset["buckets"]]
    dim = int(preset["dim"])
    max_length = int(preset.get("max_length", max(buckets)))
    query_prefix = preset.get("query_prefix")
    effective_name = out_name or name

    if compat not in ("macos14", "macos15"):
        raise ValueError(f"Unsupported compat mode: {compat}")
    deploy_target = ct.target.macOS14 if compat == "macos14" else ct.target.macOS15
    effective_shape_mode = (
        "per_bucket" if (compat == "macos14" and shape_mode == "multifunction") else shape_mode
    )

    if mask_mode == "bias":
        mask_input_name = "mask_bias"
        mask_dtype_str = mask_dtype
        mask_dtype_np: Any = np.float16 if mask_dtype == "float16" else np.float32
    else:
        mask_input_name = "attention_mask"
        mask_dtype_str = "int32"
        mask_dtype_np = np.int32

    if effective_shape_mode == "multifunction":
        batch_sizes = _parse_batch_sizes(batch_sizes_override, kind, preset)
    elif effective_shape_mode == "per_bucket":
        batch_sizes = (
            _parse_batch_sizes(batch_sizes_override, kind, preset)
            if batch_sizes_override is not None
            else [1]
        )
    else:
        batch_sizes = [1]

    out_dir.mkdir(parents=True, exist_ok=True)
    target_dir = out_dir / effective_name
    staging_dir = out_dir / f".{effective_name}.staging-{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    mlpackage_path = staging_dir / "model.mlpackage"
    tokenizer_path = staging_dir / "tokenizer.json"
    manifest_path = staging_dir / "model_manifest.json"
    ref_check_path = staging_dir / "ref_check.json"

    print(
        f"\n=== Converting {effective_name} ({hf_id}) "
        f"[compat={compat} mode={effective_shape_mode} mask={mask_input_name}:{mask_dtype_str} "
        f"quant={quantize} batches={batch_sizes}] ==="
    )
    print(f"kind={kind} pooling={pooling} normalize={normalize} dim={dim} buckets={buckets}")

    try:
        t0 = time.perf_counter()
        base_model, tokenizer = _load_hf_model(
            hf_id, kind, local_files_only=local_files_only, revision=revision
        )
        print(f"Loaded HuggingFace model & tokenizer in {time.perf_counter() - t0:.2f}s")

        # Keep an FP32 int-mask reference wrapper for unambiguous numerical verification
        ref_wrapper = _build_wrapper(base_model, kind, pooling, normalize, dynamic_seq=False, mask_mode="int")

        function_names: dict[str, str] = {}
        batch_functions: dict[str, str] = {}
        bucket_files: dict[str, str] = {}
        fn_specs: list[tuple[int, int]] = []
        per_bucket_compute_plans: dict[str, dict[str, Any]] = {}
        exported_batch_sizes: list[int] = []

        if effective_shape_mode in ("multifunction", "per_bucket"):
            wrapper = _build_wrapper(base_model, kind, pooling, normalize, dynamic_seq=False, mask_mode=mask_mode)
            fn_specs = _build_function_specs(buckets, batch_sizes)
            t_conv = time.perf_counter()
            is_multi = effective_shape_mode == "multifunction"
            with tempfile.TemporaryDirectory() as tmpdir:
                desc = ct.utils.MultiFunctionDescriptor() if is_multi else None
                for bs, seq_len in fn_specs:
                    fn_name = f"b{bs}_s{seq_len}"
                    shape_key = f"{bs}x{seq_len}"

                    dummy_ids = torch.ones((bs, seq_len), dtype=torch.long)
                    dummy_attn = torch.ones((bs, seq_len), dtype=torch.long)
                    if seq_len > 1:
                        for row in range(bs):
                            valid_len = max(1, (seq_len * (row % 3 + 1)) // 4)
                            dummy_attn[row, valid_len:] = 0

                    if mask_mode == "bias":
                        dummy_mask = (1.0 - dummy_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
                        mask_ct_type = ct.TensorType(
                            name=mask_input_name,
                            shape=(bs, 1, 1, seq_len),
                            dtype=mask_dtype_np,
                        )
                    else:
                        dummy_mask = dummy_attn
                        mask_ct_type = ct.TensorType(
                            name=mask_input_name,
                            shape=(bs, seq_len),
                            dtype=np.int32,
                        )

                    with torch.no_grad():
                        traced = torch.jit.trace(wrapper, (dummy_ids, dummy_mask), strict=False).eval()
                        ref_out = ref_wrapper(dummy_ids, dummy_attn)
                        traced_out = traced(dummy_ids, dummy_mask)
                        if ref_out.shape != (bs, dim):
                            raise RuntimeError(
                                f"Unexpected output shape {tuple(ref_out.shape)}, expected ({bs}, {dim})"
                            )
                        max_trace_diff = float((ref_out - traced_out).abs().max().item())
                        if max_trace_diff > 1e-4:
                            raise RuntimeError(
                                f"Trace mismatch at {shape_key}: max_abs_diff={max_trace_diff:.6e}"
                            )

                    mlmodel_b = ct.convert(
                        traced,
                        convert_to="mlprogram",
                        inputs=[
                            ct.TensorType(name="input_ids", shape=(bs, seq_len), dtype=np.int32),
                            mask_ct_type,
                        ],
                        outputs=[ct.TensorType(name="output", dtype=np.float32)],
                        compute_precision=ct.precision.FLOAT16,
                        minimum_deployment_target=deploy_target,
                        compute_units=ct.ComputeUnit.CPU_AND_NE,
                    )

                    if quantize == "int8":
                        mlmodel_b = _apply_int8_weight_quantization(mlmodel_b)

                    if is_multi:
                        pkg_b = Path(tmpdir) / f"{fn_name}.mlpackage"
                    else:
                        bucket_filename = f"model_{shape_key}.mlpackage"
                        pkg_b = staging_dir / bucket_filename
                        bucket_files[shape_key] = bucket_filename

                    mlmodel_b.save(str(pkg_b))

                    # Record exact per-function/per-bucket MLComputePlan.
                    loaded_b = ct.models.MLModel(str(pkg_b), compute_units=ct.ComputeUnit.CPU_AND_NE)
                    plan_b = _analyze_compute_plan(loaded_b.get_compiled_model_path(), "main")
                    if bs == 1:
                        if is_multi:
                            function_names[str(seq_len)] = fn_name
                        per_bucket_compute_plans[str(seq_len)] = plan_b
                    else:
                        per_bucket_compute_plans[shape_key] = plan_b
                    if is_multi:
                        batch_functions[shape_key] = fn_name
                    if bs not in exported_batch_sizes:
                        exported_batch_sizes.append(bs)

                    if is_multi:
                        assert desc is not None
                        desc.add_function(str(pkg_b), src_function_name="main", target_function_name=fn_name)
                    label = fn_name if is_multi else bucket_files[shape_key]
                    print(
                        f"  exported {label:<22} ({shape_key:<6}): "
                        f"ANE={plan_b['ane_ops']}/{plan_b['total_ops']} ({plan_b['ane_op_pct']:.2f}% ops, "
                        f"{plan_b['ane_cost_pct']:.2f}% cost) CPU={plan_b['cpu_ops']} GPU={plan_b['gpu_ops']}"
                    )

                if is_multi:
                    assert desc is not None
                    default_fn = f"b{exported_batch_sizes[0]}_s{buckets[0]}"
                    desc.default_function_name = default_fn
                    ct.utils.save_multifunction(desc, str(mlpackage_path))
                    print(
                        f"Converted & merged {len(fn_specs)} fixed-shape functions (default={default_fn}) into "
                        f"{mlpackage_path} ({_dir_size_mb(mlpackage_path)} MB) in {time.perf_counter() - t_conv:.2f}s"
                    )
                else:
                    total_mb = round(
                        sum(_dir_size_bytes(staging_dir / f) for f in bucket_files.values()) / (1024 * 1024),
                        2,
                    )
                    print(
                        f"Converted {len(fn_specs)} standalone macOS 14 packages into "
                        f"{staging_dir} ({total_mb} MB total) in {time.perf_counter() - t_conv:.2f}s"
                    )
        elif effective_shape_mode == "enumerated":
            if quantize != "none":
                raise ValueError("--quantize is currently supported only with --shape-mode multifunction")
            wrapper = _build_wrapper(base_model, kind, pooling, normalize, dynamic_seq=True, mask_mode=mask_mode)
            trace_len = 96 if 96 not in buckets else buckets[len(buckets) // 2]
            dummy_ids = torch.ones((1, trace_len), dtype=torch.long)
            dummy_attn = torch.ones((1, trace_len), dtype=torch.long)
            dummy_attn[0, trace_len // 2 :] = 0
            dummy_mask = (
                (1.0 - dummy_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
                if mask_mode == "bias"
                else dummy_attn
            )
            with torch.no_grad():
                traced = torch.jit.trace(wrapper, (dummy_ids, dummy_mask), strict=False).eval()
                for b in buckets:
                    test_ids = torch.randint(10, 1000, (1, b), dtype=torch.long)
                    test_attn = torch.ones((1, b), dtype=torch.long)
                    test_attn[0, max(1, b // 2) :] = 0
                    test_mask = (
                        (1.0 - test_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
                        if mask_mode == "bias"
                        else test_attn
                    )
                    ref_out = wrapper(test_ids, test_mask)
                    traced_out = traced(test_ids, test_mask)
                    if float((ref_out - traced_out).abs().max().item()) > 1e-4:
                        raise RuntimeError(f"Trace mismatch at bucket {b}")

            enum_id_shapes = ct.EnumeratedShapes(shapes=[[1, b] for b in buckets], default=[1, buckets[0]])
            enum_mask_shapes = (
                ct.EnumeratedShapes(shapes=[[1, 1, 1, b] for b in buckets], default=[1, 1, 1, buckets[0]])
                if mask_mode == "bias"
                else enum_id_shapes
            )
            t_conv = time.perf_counter()
            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                inputs=[
                    ct.TensorType(name="input_ids", shape=enum_id_shapes, dtype=np.int32),
                    ct.TensorType(name=mask_input_name, shape=enum_mask_shapes, dtype=mask_dtype_np),
                ],
                outputs=[ct.TensorType(name="output", dtype=np.float32)],
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=deploy_target,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
            )
            mlmodel.save(str(mlpackage_path))
            print(
                f"Converted enumerated-shape MLProgram -> {mlpackage_path} "
                f"({_dir_size_mb(mlpackage_path)} MB) in {time.perf_counter() - t_conv:.2f}s"
            )
            fn_specs = [(1, b) for b in buckets]
            exported_batch_sizes = [1]
        else:
            raise ValueError(f"Unsupported shape_mode: {effective_shape_mode}")

        _save_tokenizer_json(tokenizer, tokenizer_path)
        print(f"Saved {tokenizer_path}")

        # Verify numerical parity and benchmark latency across ALL exported functions/buckets
        samples = _sample_inputs_for_kind(kind, query_prefix)
        verification: dict[str, Any] = {}
        latency_ms: dict[str, float] = {}
        throughput_items_per_sec: dict[str, float] = {}
        batch_latency_ms: dict[str, float] = {}
        batch_throughput_items_per_sec: dict[str, float] = {}
        all_passed = True
        cos_threshold = 0.985 if quantize == "int8" else 0.99

        def _load_target(shape_key: str, fn_name: str) -> ct.models.MLModel:
            if effective_shape_mode == "multifunction":
                return ct.models.MLModel(
                    str(mlpackage_path),
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                    function_name=fn_name,
                )
            if effective_shape_mode == "per_bucket":
                return ct.models.MLModel(
                    str(staging_dir / bucket_files[shape_key]),
                    compute_units=ct.ComputeUnit.CPU_AND_NE,
                )
            return ct.models.MLModel(str(mlpackage_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

        shared_enum_model = None if effective_shape_mode != "enumerated" else _load_target("", "main")

        print("Verifying numerical parity & throughput across ALL exported functions/buckets (CPU_AND_NE):")
        for idx, (bs, seq_len) in enumerate(fn_specs):
            shape_key = f"{bs}x{seq_len}"
            fn_name = batch_functions[shape_key] if effective_shape_mode == "multifunction" else "main"
            if bs == 1:
                ids_np, mask_np = _tokenize_sample(tokenizer, samples[idx % len(samples)], kind, seq_len)
            else:
                ids_np, mask_np = _tokenize_batch(tokenizer, samples, kind, bs, seq_len)

            loaded_fn = (
                _load_target(shape_key, fn_name)
                if effective_shape_mode in ("multifunction", "per_bucket")
                else shared_enum_model
            )
            assert loaded_fn is not None

            with torch.no_grad():
                ref = ref_wrapper(
                    torch.from_numpy(ids_np.astype(np.int64)),
                    torch.from_numpy(mask_np.astype(np.int64)),
                ).cpu().numpy()

            coreml_inp = _make_coreml_inputs(ids_np, mask_np, mask_mode, mask_dtype_np)
            pred = np.asarray(loaded_fn.predict(coreml_inp)["output"], dtype=np.float32)
            lat = _benchmark_latency_ms(loaded_fn, coreml_inp)
            tput = round(bs * 1000.0 / lat, 2) if lat > 0 else 0.0

            batch_latency_ms[shape_key] = lat
            batch_throughput_items_per_sec[shape_key] = tput
            if bs == 1:
                latency_ms[str(seq_len)] = lat
                throughput_items_per_sec[str(seq_len)] = tput
            else:
                latency_ms[shape_key] = lat
                throughput_items_per_sec[shape_key] = tput

            ver_key = str(seq_len) if bs == 1 else shape_key
            display_label = fn_name if effective_shape_mode == "multifunction" else (
                bucket_files[shape_key] if effective_shape_mode == "per_bucket" else "main"
            )
            if kind == "embedding":
                cos = _min_row_cosine(ref, pred)
                max_diff = float(np.max(np.abs(ref - pred)))
                passed = cos >= cos_threshold
                verification[ver_key] = {
                    "cosine_sim": round(cos, 6),
                    "max_abs_diff": round(max_diff, 6),
                    "latency_ms": lat,
                    "throughput_items_per_sec": tput,
                    "passed": passed,
                }
                print(
                    f"  {display_label:<22} ({shape_key:<6}): min_cos={cos:.6f}, max_abs_diff={max_diff:.6f}, "
                    f"lat={lat:.3f} ms, tput={tput:.1f} items/s [{'PASS' if passed else 'FAIL'}]"
                )
                if not passed:
                    all_passed = False
            else:
                max_diff = float(np.max(np.abs(ref - pred)))
                passed = max_diff <= 0.05
                verification[ver_key] = {
                    "ref_logit": round(float(ref.reshape(-1)[0]), 6),
                    "coreml_logit": round(float(pred.reshape(-1)[0]), 6),
                    "max_abs_diff": round(max_diff, 6),
                    "latency_ms": lat,
                    "throughput_items_per_sec": tput,
                    "passed": passed,
                }
                print(
                    f"  {display_label:<22} ({shape_key:<6}): ref={float(ref.reshape(-1)[0]):.6f}, "
                    f"coreml={float(pred.reshape(-1)[0]):.6f}, max_abs_diff={max_diff:.6f}, "
                    f"lat={lat:.3f} ms, tput={tput:.1f} items/s [{'PASS' if passed else 'WARN'}]"
                )
                if not passed:
                    all_passed = False

        # Reference check records at smallest bucket for Rust Phase 0 parity gate
        ref_bs = exported_batch_sizes[0]
        ref_bucket = buckets[0]
        ref_shape_key = f"{ref_bs}x{ref_bucket}"
        ref_fn_name = (
            batch_functions[ref_shape_key] if effective_shape_mode == "multifunction" else "main"
        )
        ref_model = (
            _load_target(ref_shape_key, ref_fn_name)
            if effective_shape_mode in ("multifunction", "per_bucket")
            else shared_enum_model
        )
        assert ref_model is not None
        ref_records: list[dict[str, Any]] = []
        for sample in samples:
            ids_np, mask_np = _tokenize_sample(tokenizer, sample, kind, ref_bucket)
            if ref_bs > 1:
                ids_np = np.repeat(ids_np, ref_bs, axis=0)
                mask_np = np.repeat(mask_np, ref_bs, axis=0)
            with torch.no_grad():
                ref = ref_wrapper(
                    torch.from_numpy(ids_np.astype(np.int64)),
                    torch.from_numpy(mask_np.astype(np.int64)),
                ).cpu().numpy()
            coreml_inp = _make_coreml_inputs(ids_np, mask_np, mask_mode, mask_dtype_np)
            pred = np.asarray(ref_model.predict(coreml_inp)["output"], dtype=np.float32)
            rec: dict[str, Any] = {
                **sample,
                "bucket": ref_bucket,
                "input_ids": ids_np[0].tolist(),
                "attention_mask": mask_np[0].tolist(),
                "pytorch_fp32_output": [float(x) for x in ref[0].reshape(-1)],
                "coreml_fp16_output": [float(x) for x in pred[0].reshape(-1)],
            }
            if kind == "embedding":
                rec["cosine_sim"] = round(_cosine_similarity(ref[0], pred[0]), 6)
            else:
                rec["max_abs_diff"] = round(float(np.max(np.abs(ref[0] - pred[0]))), 6)
            ref_records.append(rec)

        if kind == "reranker":
            ref_scores = np.array([r["pytorch_fp32_output"][0] for r in ref_records], dtype=np.float64)
            pred_scores = np.array([r["coreml_fp16_output"][0] for r in ref_records], dtype=np.float64)
            corr = float(np.corrcoef(ref_scores, pred_scores)[0, 1]) if len(ref_records) > 1 else 1.0
            print(f"  reranker sample correlation: {corr:.6f}")

        if effective_shape_mode in ("multifunction", "per_bucket"):
            summary_key = (
                "128"
                if "128" in per_bucket_compute_plans
                else (str(buckets[0]) if str(buckets[0]) in per_bucket_compute_plans else next(iter(per_bucket_compute_plans)))
            )
            compute_plan_info = dict(per_bucket_compute_plans[summary_key])
        else:
            assert shared_enum_model is not None
            compiled_path = shared_enum_model.get_compiled_model_path()
            compute_plan_info = _analyze_compute_plan(compiled_path, "main")

        if effective_shape_mode == "per_bucket":
            size_mb = round(
                sum(_dir_size_bytes(staging_dir / fname) for fname in bucket_files.values()) / (1024 * 1024),
                2,
            )
            default_model_file = bucket_files.get(f"1x{buckets[0]}", next(iter(bucket_files.values())))
        else:
            size_mb = _dir_size_mb(mlpackage_path)
            default_model_file = "model.mlpackage"

        manifest: dict[str, Any] = {
            "name": effective_name,
            "hf_id": hf_id,
            "kind": kind,
            "pooling": pooling,
            "dim": dim,
            "buckets": buckets,
            "max_length": max_length,
            "normalize": normalize,
            "query_prefix": query_prefix,
            "compat_mode": compat,
            "model_file": default_model_file,
            "tokenizer_file": "tokenizer.json",
            "shape_mode": effective_shape_mode,
            "mask_input": mask_input_name,
            "mask_dtype": mask_dtype_str,
            "quantize": quantize,
            "batch_sizes": exported_batch_sizes,
            "compute_plan": compute_plan_info,
        }
        pad_id = getattr(base_model.config, "pad_token_id", None)
        if pad_id is not None:
            manifest["pad_token_id"] = int(pad_id)
        if effective_shape_mode == "multifunction":
            manifest["function_names"] = function_names
            manifest["batch_functions"] = batch_functions
            manifest["compute_plans_by_bucket"] = per_bucket_compute_plans
        elif effective_shape_mode == "per_bucket":
            manifest["bucket_files"] = bucket_files
            manifest["compute_plans_by_bucket"] = per_bucket_compute_plans
        manifest["latency_ms"] = latency_ms
        manifest["throughput_items_per_sec"] = throughput_items_per_sec
        manifest["batch_latency_ms"] = batch_latency_ms
        manifest["batch_throughput_items_per_sec"] = batch_throughput_items_per_sec
        manifest["disk_size_mb"] = size_mb

        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {manifest_path}")

        ref_payload = {
            "name": effective_name,
            "kind": kind,
            "dim": dim,
            "bucket": ref_bucket,
            "compat_mode": compat,
            "shape_mode": effective_shape_mode,
            "mask_input": mask_input_name,
            "mask_dtype": mask_dtype_str,
            "quantize": quantize,
            "verification": verification,
            "samples": ref_records,
        }
        ref_check_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {ref_check_path}")

        if kind == "embedding" and not all_passed:
            raise RuntimeError(
                f"Embedding verification failed (min cosine_sim < {cos_threshold}): {verification}"
            )

        # Atomic swap into target_dir only after full verification succeeded.
        backup_dir = None
        if target_dir.exists():
            backup_dir = out_dir / f".{effective_name}.backup-{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        print(f"Promoted verified model -> {target_dir} ({size_mb} MB)")

        return {"manifest": manifest, "verification": verification}
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert HuggingFace models to CoreML ANE packages.")
    parser.add_argument("--model", type=str, help="Preset name from models.yaml")
    parser.add_argument("--out-name", type=str, default=None, help="Override output model directory name")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output root directory")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to models.yaml")
    parser.add_argument("--list", action="store_true", help="List available presets")
    parser.add_argument("--local-files-only", action="store_true", help="Only load cached HuggingFace files")
    parser.add_argument(
        "--shape-mode",
        choices=["multifunction", "enumerated"],
        default="multifunction",
        help="multifunction (fixed ANE-friendly buckets merged with shared weights, default) or enumerated",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["bias", "int"],
        default="bias",
        help="bias (precomputed 4D additive mask_bias, default) or int (2D int32 attention_mask)",
    )
    parser.add_argument(
        "--mask-dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Dtype for mask_bias input (default: float16)",
    )
    parser.add_argument(
        "--quantize",
        choices=["none", "int8"],
        default=None,
        help="Weight quantization mode (default: preset quantize field or 'none')",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default=None,
        help="Comma-separated batch sizes for multifunction mode (default: 1,8)",
    )
    parser.add_argument(
        "--compat",
        choices=["macos14", "macos15"],
        default="macos15",
        help="Target macOS compatibility: macos15 (multi-function, default) or macos14 (standalone per-bucket packages)",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional HuggingFace commit SHA override (known presets default to pinned revisions)",
    )
    args = parser.parse_args()

    presets = load_presets(Path(args.config).expanduser())

    if args.list:
        print("Available presets:")
        for key, cfg in presets.items():
            print(
                f"  {key:<32} {cfg['kind']:<10} dim={cfg['dim']:<4} "
                f"pooling={cfg.get('pooling', 'none'):<5} {cfg['hf_id']}"
            )
        return 0

    if not args.model:
        parser.error("--model is required unless --list is passed")
    if args.model not in presets:
        parser.error(f"Unknown preset '{args.model}'. Use --list to see available presets.")

    preset = presets[args.model]
    quantize = args.quantize if args.quantize is not None else preset.get("quantize", "none")

    out_dir = Path(args.out_dir).expanduser().resolve()
    convert_preset(
        args.model,
        preset,
        out_dir,
        local_files_only=args.local_files_only,
        shape_mode=args.shape_mode,
        mask_mode=args.mask_mode,
        mask_dtype=args.mask_dtype,
        quantize=quantize,
        batch_sizes_override=args.batch_sizes,
        out_name=args.out_name,
        compat=args.compat,
        revision=args.revision,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
