#!/usr/bin/env python3
"""Automatic multi-stage CoreML (ANE) pipeline splitter for BERT/MiniLM encoders.

Splits a HuggingFace encoder at layer boundaries (default: 2 stages at N // 2):
  - stage_0.mlpackage: embeddings + layers [0..mid) -> hidden_states [1, S, H] (float16)
  - stage_1.mlpackage: layers [mid..N) + pooling + L2 normalize -> output [1, H] (float32)

Writes model_manifest.json (with pipeline_stages and exact io_names), tokenizer.json,
and ref_check.json after verifying end-to-end CoreML pipeline parity vs PyTorch FP32
and MLComputePlan device placement on every stage.
"""

from __future__ import annotations

import sys
from pathlib import Path

# NOTE: This file is named `bisect.py`, which shadows Python's stdlib `bisect`
# module whenever any script inside `converter/` is invoked directly.
# - When imported as `bisect`, transparently re-export stdlib `bisect` so
#   sibling scripts (`convert.py`, `convert_clip.py`, etc.) keep working.
# - When executed as a script (`python converter/bisect.py`), strip this
#   directory from `sys.path` before importing `torch`/`coremltools`.
if __name__ == "bisect":
    import importlib.util as _ilu
    import sysconfig as _sc

    _stdlib_path = Path(_sc.get_path("stdlib")) / "bisect.py"
    _spec = _ilu.spec_from_file_location("_real_stdlib_bisect", _stdlib_path)
    assert _spec is not None and _spec.loader is not None
    _real_bisect = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_real_bisect)
    sys.modules["bisect"] = _real_bisect
    globals().update({k: getattr(_real_bisect, k) for k in dir(_real_bisect) if not k.startswith("__")})

else:
    _THIS_DIR = Path(__file__).resolve().parent
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != _THIS_DIR]

    import argparse
    import json
    import os
    import shutil
    import time
    from typing import Any

    import coremltools as ct
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import yaml
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    SCRIPT_DIR = _THIS_DIR
    DEFAULT_CONFIG = SCRIPT_DIR / "models.yaml"


    def _load_presets(config_path: Path) -> dict[str, dict[str, Any]]:
        if not config_path.exists():
            return {}
        with config_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("presets", {})


    def _resolve_model(model_arg: str, config_path: Path) -> tuple[str, str, dict[str, Any]]:
        presets = _load_presets(config_path)
        if model_arg in presets:
            cfg = presets[model_arg]
            return model_arg, cfg["hf_id"], cfg
        # Allow passing a raw HF repo ID directly (e.g. BAAI/bge-small-en-v1.5)
        for preset_name, cfg in presets.items():
            if cfg.get("hf_id") == model_arg:
                return preset_name, model_arg, cfg
        short_name = model_arg.rstrip("/").split("/")[-1]
        return short_name, model_arg, {}


    def _attention_mask_to_bias(attention_mask: np.ndarray, dtype: Any) -> np.ndarray:
        """Convert [B, S] int attention_mask (1=attend, 0=pad) to [B, 1, 1, S] additive bias."""
        return ((1.0 - attention_mask.astype(np.float32))[:, None, None, :] * -1e4).astype(dtype)


    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_flat = a.reshape(-1).astype(np.float64)
        b_flat = b.reshape(-1).astype(np.float64)
        denom = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
        if denom == 0.0:
            return 0.0
        return float(np.dot(a_flat, b_flat) / denom)


    def _dir_size_bytes(path: Path) -> int:
        return sum(
            os.path.getsize(os.path.join(root, fname))
            for root, _, files in os.walk(path)
            for fname in files
        )


    def _dir_size_mb(path: Path) -> float:
        return round(_dir_size_bytes(path) / (1024 * 1024), 2)


    def _save_tokenizer_json(tokenizer: Any, out_path: Path) -> None:
        if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
            tokenizer.backend_tokenizer.save(str(out_path))
            return
        tokenizer.save_pretrained(str(out_path.parent))
        if not out_path.exists():
            raise RuntimeError(f"Tokenizer did not produce {out_path}")


    def _analyze_compute_plan(compiled_model_path: str, function_name: str = "main") -> dict[str, Any]:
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
            fn_key = next(iter(program.functions.keys()))
            fn = program.functions[fn_key]

        total_ops = 0
        ane_ops = 0
        cpu_ops = 0
        gpu_ops = 0
        total_cost = 0.0
        ane_cost = 0.0
        cpu_op_types: dict[str, int] = {}
        gpu_op_types: dict[str, int] = {}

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
                gpu_op_types[op.operator_name] = gpu_op_types.get(op.operator_name, 0) + 1
            elif isinstance(preferred, MLCPUComputeDevice):
                cpu_ops += 1
                cpu_op_types[op.operator_name] = cpu_op_types.get(op.operator_name, 0) + 1
            else:
                cpu_ops += 1
                cpu_op_types[op.operator_name] = cpu_op_types.get(op.operator_name, 0) + 1

        result: dict[str, Any] = {
            "total_ops": total_ops,
            "ane_ops": ane_ops,
            "cpu_ops": cpu_ops,
            "gpu_ops": gpu_ops,
            "ane_op_pct": round(100.0 * ane_ops / total_ops, 2) if total_ops > 0 else 0.0,
            "ane_cost_pct": round(100.0 * ane_cost / total_cost, 2) if total_cost > 0 else 0.0,
        }
        if cpu_op_types:
            result["cpu_op_types"] = dict(sorted(cpu_op_types.items(), key=lambda kv: -kv[1]))
        if gpu_op_types:
            result["gpu_op_types"] = dict(sorted(gpu_op_types.items(), key=lambda kv: -kv[1]))
        return result


    def _get_encoder_layers(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
        """Extract (embeddings, layer_list) from BERT/MiniLM/RoBERTa/XLM-RoBERTa encoders."""
        if hasattr(model, "embeddings") and hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
            return model.embeddings, model.encoder.layer
        raise ValueError(
            f"Unsupported encoder architecture: {type(model).__name__}. "
            "Expected attributes `.embeddings` and `.encoder.layer`."
        )


    def _compute_split_ranges(num_layers: int, stages: int) -> list[tuple[int, int]]:
        if stages < 2:
            raise ValueError(f"--stages must be >= 2, got {stages}")
        if stages > num_layers:
            raise ValueError(f"--stages ({stages}) exceeds num_layers ({num_layers})")
        base = num_layers // stages
        rem = num_layers % stages
        ranges: list[tuple[int, int]] = []
        cur = 0
        for i in range(stages):
            size = base + (1 if i < rem else 0)
            ranges.append((cur, cur + size))
            cur += size
        return ranges


    class EncoderEntryStage(nn.Module):
        """Stage 0: embeddings + encoder layers [start..end) -> hidden_states."""

        def __init__(
            self,
            embeddings: nn.Module,
            layers: list[nn.Module],
            has_token_type_ids: bool,
        ) -> None:
            super().__init__()
            self.embeddings = embeddings
            self.layers = nn.ModuleList(layers)
            self.has_token_type_ids = has_token_type_ids

        def forward(self, input_ids: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0)
            emb_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "position_ids": position_ids,
            }
            if self.has_token_type_ids:
                emb_kwargs["token_type_ids"] = torch.zeros_like(input_ids)
            hidden_states = self.embeddings(**emb_kwargs)
            for layer in self.layers:
                out = layer(hidden_states, mask_bias)
                hidden_states = out[0] if isinstance(out, tuple) else out
            return hidden_states


    class EncoderMiddleStage(nn.Module):
        """Intermediate stage: encoder layers [start..end) -> hidden_states."""

        def __init__(self, layers: list[nn.Module]) -> None:
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, hidden_states: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                out = layer(hidden_states, mask_bias)
                hidden_states = out[0] if isinstance(out, tuple) else out
            return hidden_states


    class EncoderExitStage(nn.Module):
        """Final stage: encoder layers [start..end) + pooling + optional L2 normalize -> output."""

        def __init__(self, layers: list[nn.Module], pooling: str, normalize: bool) -> None:
            super().__init__()
            self.layers = nn.ModuleList(layers)
            self.pooling = pooling
            self.normalize = normalize

        def forward(self, hidden_states: torch.Tensor, mask_bias: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                out = layer(hidden_states, mask_bias)
                hidden_states = out[0] if isinstance(out, tuple) else out

            if self.pooling == "cls":
                pooled = hidden_states[:, 0, :]
            elif self.pooling == "mean":
                mb = mask_bias.squeeze(1).squeeze(1).unsqueeze(-1)
                mask = (mb >= -1.0).to(hidden_states.dtype)
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                raise ValueError(f"Unsupported pooling mode: {self.pooling}")

            if self.normalize:
                pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
            return pooled.to(torch.float32)


    class FullReferenceEncoder(nn.Module):
        """Full FP32 reference wrapper using the exact same embeddings, layers, pooling, and norm."""

        def __init__(
            self,
            model: nn.Module,
            pooling: str,
            normalize: bool,
            has_token_type_ids: bool,
        ) -> None:
            super().__init__()
            self.model = model
            self.pooling = pooling
            self.normalize = normalize
            self.has_token_type_ids = has_token_type_ids

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            attn_4d = (1.0 - attention_mask.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4
            pos_ids = torch.arange(input_ids.shape[1], device=input_ids.device, dtype=torch.long).unsqueeze(0)
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_4d,
                "position_ids": pos_ids,
                "return_dict": False,
            }
            if self.has_token_type_ids:
                kwargs["token_type_ids"] = torch.zeros_like(input_ids)
            hidden = self.model(**kwargs)[0]
            if self.pooling == "cls":
                pooled = hidden[:, 0, :]
            elif self.pooling == "mean":
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                raise ValueError(f"Unsupported pooling mode: {self.pooling}")
            if self.normalize:
                pooled = F.normalize(pooled, p=2, dim=-1, eps=1e-12)
            return pooled.to(torch.float32)


    def _load_hf_model(hf_id: str, local_files_only: bool) -> tuple[nn.Module, Any]:
        config = AutoConfig.from_pretrained(hf_id, local_files_only=local_files_only)
        if hasattr(config, "use_cache"):
            config.use_cache = False
        load_kwargs: dict[str, Any] = {
            "config": config,
            "dtype": torch.float32,
            "local_files_only": local_files_only,
            "attn_implementation": "eager",
        }
        try:
            model = AutoModel.from_pretrained(hf_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = torch.float32
            model = AutoModel.from_pretrained(hf_id, **load_kwargs)
        except ValueError:
            load_kwargs.pop("attn_implementation", None)
            model = AutoModel.from_pretrained(hf_id, **load_kwargs)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(hf_id, local_files_only=local_files_only)
        return model, tokenizer


    def _benchmark_stage_ms(
        mlmodel: ct.models.MLModel,
        inp: dict[str, np.ndarray],
        warmup: int = 10,
        iters: int = 50,
    ) -> float:
        for _ in range(warmup):
            mlmodel.predict(inp)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mlmodel.predict(inp)
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(times)), 3)


    def _run_pipeline(
        loaded_stages: list[ct.models.MLModel],
        ids_np: np.ndarray,
        bias_np: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        intermediates: list[np.ndarray] = []
        h: np.ndarray | None = None
        for idx, st_model in enumerate(loaded_stages):
            if idx == 0:
                out = st_model.predict({"input_ids": ids_np, "mask_bias": bias_np})
            else:
                assert h is not None
                out = st_model.predict({"hidden_states": h, "mask_bias": bias_np})
            if idx < len(loaded_stages) - 1:
                h = np.asarray(out["hidden_states"], dtype=np.float16)
                intermediates.append(h)
            else:
                return np.asarray(out["output"], dtype=np.float32), intermediates
        raise RuntimeError("Empty pipeline")


    def _benchmark_pipeline_ms(
        loaded_stages: list[ct.models.MLModel],
        ids_np: np.ndarray,
        bias_np: np.ndarray,
        warmup: int = 10,
        iters: int = 50,
    ) -> float:
        for _ in range(warmup):
            _run_pipeline(loaded_stages, ids_np, bias_np)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _run_pipeline(loaded_stages, ids_np, bias_np)
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(times)), 3)


    def bisect_model(
        model_arg: str,
        stages: int,
        seq_len: int,
        out_dir: Path,
        config_path: Path = DEFAULT_CONFIG,
        pooling_override: str | None = None,
        normalize_override: bool | None = None,
        local_files_only: bool = False,
        mask_dtype: str = "float16",
        compat: str = "macos15",
        min_cosine: float = 0.999,
    ) -> dict[str, Any]:
        name, hf_id, preset = _resolve_model(model_arg, config_path)
        pooling = pooling_override or preset.get("pooling", "cls")
        if pooling not in ("cls", "mean"):
            raise ValueError(f"bisect.py supports pooling 'cls' or 'mean', got '{pooling}'")
        normalize = (
            bool(normalize_override)
            if normalize_override is not None
            else bool(preset.get("normalize", True))
        )
        query_prefix = preset.get("query_prefix") or ""
        deploy_target = ct.target.macOS14 if compat == "macos14" else ct.target.macOS15
        mask_dtype_np: Any = np.float16 if mask_dtype == "float16" else np.float32

        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n=== Bisecting {name} ({hf_id}) into {stages} ANE pipeline stages "
            f"[seq_len={seq_len} pooling={pooling} normalize={normalize} mask=mask_bias:{mask_dtype}] ==="
        )

        t0 = time.perf_counter()
        base_model, tokenizer = _load_hf_model(hf_id, local_files_only=local_files_only)
        embeddings, layer_list = _get_encoder_layers(base_model)
        num_layers = len(layer_list)
        hidden_size = int(base_model.config.hidden_size)
        max_length = int(preset.get("max_length", getattr(base_model.config, "max_position_embeddings", seq_len)))
        has_token_type_ids = (getattr(base_model.config, "type_vocab_size", 0) or 0) > 0
        print(
            f"Loaded {hf_id} in {time.perf_counter() - t0:.2f}s "
            f"(layers={num_layers}, hidden_size={hidden_size}, token_type_ids={has_token_type_ids})"
        )

        split_ranges = _compute_split_ranges(num_layers, stages)
        print(f"Layer splits: {split_ranges}")

        # Build PyTorch stage modules & full reference
        stage_modules: list[nn.Module] = []
        for idx, (start, end) in enumerate(split_ranges):
            sublayers = [layer_list[i] for i in range(start, end)]
            if idx == 0:
                stage_modules.append(EncoderEntryStage(embeddings, sublayers, has_token_type_ids).eval())
            elif idx == stages - 1:
                stage_modules.append(EncoderExitStage(sublayers, pooling=pooling, normalize=normalize).eval())
            else:
                stage_modules.append(EncoderMiddleStage(sublayers).eval())

        ref_model = FullReferenceEncoder(base_model, pooling=pooling, normalize=normalize, has_token_type_ids=has_token_type_ids).eval()

        # Dummy inputs for tracing + strict PyTorch split parity check
        dummy_ids = torch.ones((1, seq_len), dtype=torch.long)
        dummy_attn = torch.ones((1, seq_len), dtype=torch.long)
        dummy_attn[0, max(1, seq_len // 2) :] = 0
        dummy_bias = (1.0 - dummy_attn.to(torch.float32)).unsqueeze(1).unsqueeze(2) * -1e4

        with torch.no_grad():
            ref_dummy = ref_model(dummy_ids, dummy_attn)
            cur_h: torch.Tensor | None = None
            traced_stages: list[torch.jit.ScriptModule] = []
            for idx, mod in enumerate(stage_modules):
                if idx == 0:
                    traced = torch.jit.trace(mod, (dummy_ids, dummy_bias), strict=False).eval()
                    cur_h = traced(dummy_ids, dummy_bias)
                else:
                    assert cur_h is not None
                    traced = torch.jit.trace(mod, (cur_h, dummy_bias), strict=False).eval()
                    cur_h = traced(cur_h, dummy_bias)
                traced_stages.append(traced)
            assert cur_h is not None
            split_diff = float((ref_dummy - cur_h).abs().max().item())
            print(f"PyTorch split trace check: max_abs_diff={split_diff:.6e}")
            if split_diff > 1e-4:
                raise RuntimeError(f"PyTorch split mismatch: max_abs_diff={split_diff:.6e}")

        # Convert each stage to CoreML MLProgram FP16
        pipeline_stages: list[str] = []
        io_names: dict[str, Any] = {}
        stage_paths: list[Path] = []
        loaded_stages: list[ct.models.MLModel] = []
        compute_plans: dict[str, dict[str, Any]] = {}
        stage_sizes_mb: dict[str, float] = {}

        for idx, (traced, (start, end)) in enumerate(zip(traced_stages, split_ranges)):
            stage_key = f"stage_{idx}"
            pkg_name = f"{stage_key}.mlpackage"
            pkg_path = out_dir / pkg_name
            if pkg_path.exists():
                shutil.rmtree(pkg_path)

            if idx == 0:
                ct_inputs = [
                    ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=np.int32),
                    ct.TensorType(name="mask_bias", shape=(1, 1, 1, seq_len), dtype=mask_dtype_np),
                ]
                inputs_meta = {
                    "input_ids": {"shape": [1, seq_len], "dtype": "int32"},
                    "mask_bias": {"shape": [1, 1, 1, seq_len], "dtype": mask_dtype},
                }
            else:
                ct_inputs = [
                    ct.TensorType(name="hidden_states", shape=(1, seq_len, hidden_size), dtype=np.float16),
                    ct.TensorType(name="mask_bias", shape=(1, 1, 1, seq_len), dtype=mask_dtype_np),
                ]
                inputs_meta = {
                    "hidden_states": {"shape": [1, seq_len, hidden_size], "dtype": "float16"},
                    "mask_bias": {"shape": [1, 1, 1, seq_len], "dtype": mask_dtype},
                }

            if idx < stages - 1:
                ct_outputs = [ct.TensorType(name="hidden_states", dtype=np.float16)]
                outputs_meta = {
                    "hidden_states": {"shape": [1, seq_len, hidden_size], "dtype": "float16"},
                }
            else:
                ct_outputs = [ct.TensorType(name="output", dtype=np.float32)]
                outputs_meta = {
                    "output": {"shape": [1, hidden_size], "dtype": "float32"},
                }

            t_conv = time.perf_counter()
            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                inputs=ct_inputs,
                outputs=ct_outputs,
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=deploy_target,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
            )
            mlmodel.save(str(pkg_path))
            size_mb = _dir_size_mb(pkg_path)

            loaded = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
            plan = _analyze_compute_plan(loaded.get_compiled_model_path(), "main")

            pipeline_stages.append(pkg_name)
            stage_paths.append(pkg_path)
            loaded_stages.append(loaded)
            compute_plans[stage_key] = plan
            stage_sizes_mb[stage_key] = size_mb
            io_names[stage_key] = {
                "file": pkg_name,
                "layers": [start, end],
                "inputs": inputs_meta,
                "outputs": outputs_meta,
            }
            print(
                f"  {pkg_name} (layers {start}..{end}, {size_mb:.2f} MB, {time.perf_counter() - t_conv:.2f}s): "
                f"ANE={plan['ane_ops']}/{plan['total_ops']} ({plan['ane_op_pct']:.2f}% ops, "
                f"{plan['ane_cost_pct']:.2f}% cost) CPU={plan['cpu_ops']} GPU={plan['gpu_ops']}"
            )

        # Save tokenizer.json
        tokenizer_path = out_dir / "tokenizer.json"
        _save_tokenizer_json(tokenizer, tokenizer_path)

        # Numerical verification on real tokenized sentences vs PyTorch FP32
        texts = [
            f"{query_prefix}Apple Neural Engine accelerates on-device machine learning inference.",
            "The quick brown fox jumps over the lazy dog near the riverbank.",
            "CoreML compiles MLProgram graphs into hardware-specific execution plans.",
        ]
        sample_records: list[dict[str, Any]] = []
        min_cos = 1.0
        max_diff_overall = 0.0
        first_ids_np: np.ndarray | None = None
        first_bias_np: np.ndarray | None = None

        for text in texts:
            enc = tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=seq_len,
                return_tensors="np",
            )
            ids_np = enc["input_ids"].astype(np.int32)
            mask_np = enc["attention_mask"].astype(np.int32)
            bias_np = _attention_mask_to_bias(mask_np, mask_dtype_np)
            if first_ids_np is None:
                first_ids_np = ids_np
                first_bias_np = bias_np

            with torch.no_grad():
                ref_out = ref_model(
                    torch.from_numpy(ids_np.astype(np.int64)),
                    torch.from_numpy(mask_np.astype(np.int64)),
                ).cpu().numpy()

            pred_out, _ = _run_pipeline(loaded_stages, ids_np, bias_np)
            cos = _cosine_similarity(ref_out, pred_out)
            max_diff = float(np.max(np.abs(ref_out - pred_out)))
            min_cos = min(min_cos, cos)
            max_diff_overall = max(max_diff_overall, max_diff)
            sample_records.append(
                {
                    "text": text,
                    "cosine_sim": round(cos, 6),
                    "max_abs_diff": round(max_diff, 6),
                    "output_dtype": str(pred_out.dtype),
                    "output_shape": list(pred_out.shape),
                }
            )
            print(f"  sample cos={cos:.6f} max_abs_diff={max_diff:.6f} | {text[:55]}")

        assert first_ids_np is not None and first_bias_np is not None

        # Benchmark per-stage & end-to-end latency
        stage_latency_ms: dict[str, float] = {}
        _, intermediates = _run_pipeline(loaded_stages, first_ids_np, first_bias_np)
        for idx, st_model in enumerate(loaded_stages):
            stage_key = f"stage_{idx}"
            if idx == 0:
                inp = {"input_ids": first_ids_np, "mask_bias": first_bias_np}
            else:
                inp = {"hidden_states": intermediates[idx - 1], "mask_bias": first_bias_np}
            stage_latency_ms[stage_key] = _benchmark_stage_ms(st_model, inp)
        pipeline_latency_ms = _benchmark_pipeline_ms(loaded_stages, first_ids_np, first_bias_np)
        stage_latency_ms["pipeline_e2e"] = pipeline_latency_ms

        print(
            "  latency_ms: "
            + ", ".join(f"{k}={v:.3f}" for k, v in stage_latency_ms.items())
        )

        total_size_mb = round(sum(_dir_size_bytes(p) for p in stage_paths) / (1024 * 1024), 2)
        gpu_ops_total = sum(p["gpu_ops"] for p in compute_plans.values())
        passed = min_cos >= min_cosine and gpu_ops_total == 0

        manifest: dict[str, Any] = {
            "name": name,
            "hf_id": hf_id,
            "kind": "embedding",
            "mode": "pipeline",
            "pooling": pooling,
            "normalize": normalize,
            "dim": hidden_size,
            "seq_len": seq_len,
            "buckets": [seq_len],
            "max_length": max_length,
            "num_layers": num_layers,
            "stages": stages,
            "split_layers": [[s, e] for s, e in split_ranges],
            "pipeline_stages": pipeline_stages,
            "io_names": io_names,
            "tokenizer_file": "tokenizer.json",
            "mask_input": "mask_bias",
            "mask_dtype": mask_dtype,
            "compat_mode": compat,
            "compute_plans": compute_plans,
            "stage_sizes_mb": stage_sizes_mb,
            "latency_ms": stage_latency_ms,
            "disk_size_mb": total_size_mb,
        }
        manifest_path = out_dir / "model_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        ref_check: dict[str, Any] = {
            "name": name,
            "hf_id": hf_id,
            "stages": stages,
            "seq_len": seq_len,
            "min_cosine_sim": round(min_cos, 6),
            "max_abs_diff": round(max_diff_overall, 6),
            "gpu_ops_total": gpu_ops_total,
            "passed": passed,
            "samples": sample_records,
        }
        ref_check_path = out_dir / "ref_check.json"
        ref_check_path.write_text(json.dumps(ref_check, indent=2) + "\n", encoding="utf-8")

        print(f"Saved {manifest_path} & {ref_check_path} (total={total_size_mb:.2f} MB)")
        if min_cos < min_cosine:
            raise RuntimeError(f"End-to-end cosine_sim {min_cos:.6f} < threshold {min_cosine}")
        if gpu_ops_total != 0:
            raise RuntimeError(f"Expected 0 GPU ops across stages, got {gpu_ops_total}: {compute_plans}")
        print(f"PASS: min_cosine_sim={min_cos:.6f}, gpu_ops_total=0, pipeline_e2e={pipeline_latency_ms:.3f} ms")
        return {"manifest": manifest, "ref_check": ref_check}


    def main() -> int:
        parser = argparse.ArgumentParser(
            description="Split a HuggingFace BERT/MiniLM encoder into a multi-stage CoreML ANE pipeline."
        )
        parser.add_argument("--model", required=True, help="Preset name from models.yaml or HuggingFace repo ID")
        parser.add_argument("--stages", type=int, default=2, help="Number of pipeline stages (default: 2)")
        parser.add_argument("--seq-len", type=int, default=128, help="Fixed sequence length (default: 128)")
        parser.add_argument("--out-dir", required=True, help="Output directory for stage packages & manifest")
        parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to models.yaml")
        parser.add_argument("--pooling", choices=["cls", "mean"], default=None, help="Override pooling mode")
        parser.add_argument("--no-normalize", action="store_true", help="Disable L2 normalization")
        parser.add_argument("--mask-dtype", choices=["float16", "float32"], default="float16")
        parser.add_argument("--compat", choices=["macos14", "macos15"], default="macos15")
        parser.add_argument("--local-files-only", action="store_true", help="Use only cached HuggingFace files")
        parser.add_argument("--min-cosine", type=float, default=0.999, help="Minimum end-to-end cosine similarity")
        args = parser.parse_args()

        bisect_model(
            model_arg=args.model,
            stages=args.stages,
            seq_len=args.seq_len,
            out_dir=Path(args.out_dir).expanduser().resolve(),
            config_path=Path(args.config).expanduser(),
            pooling_override=args.pooling,
            normalize_override=False if args.no_normalize else None,
            local_files_only=args.local_files_only,
            mask_dtype=args.mask_dtype,
            compat=args.compat,
            min_cosine=args.min_cosine,
        )
        return 0


    if __name__ == "__main__":
        sys.exit(main())
