#!/usr/bin/env python3
"""Convert openai/clip-vit-base-patch32 into two CoreML ANE .mlpackage models:
  - vision.mlpackage: pixel_values [1, 3, 224, 224] -> image_embedding [1, 512] (L2-norm float32)
  - text.mlpackage:   input_ids [1, 77] (int32)    -> text_embedding [1, 512] (L2-norm float32)

Saves tokenizer.json, model_manifest.json, and ref_check.json after verifying:
  - MLComputePlan placement on BOTH encoders (gpu_ops == 0)
  - Numerical parity vs PyTorch FP32 (cosine_sim >= 0.998)
  - Semantic image-text matching sanity check (red square / blue circle / green square)
  - Median inference latency on Apple Neural Engine
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPConfig, CLIPModel

DEFAULT_HF_ID = "openai/clip-vit-base-patch32"
# Pinned HuggingFace commit SHA for openai/clip-vit-base-patch32 (from local HF cache refs/main).
PINNED_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
# Verified SHA256 of cached ModelScope mirror pytorch_model.bin (when --allow-pickle is used).
PINNED_PYTORCH_BIN_SHA256 = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
DEFAULT_OUT_DIR = Path("~/.ane-sidecar/models/clip-vit-base-patch32").expanduser()

# Standard OpenAI CLIP preprocessing normalization constants
CLIP_IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(1, 3, 1, 1)
CLIP_IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 3, 1, 1)

CLIP_COMMON_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "preprocessor_config.json",
]
CLIP_FILES = CLIP_COMMON_FILES + ["model.safetensors", "pytorch_model.bin"]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_pickle_weights(bin_path: Path, hf_id: str, revision: str | None) -> str:
    sha = _sha256_file(bin_path)
    print(f"  [security] pytorch_model.bin SHA256: {sha}")
    if hf_id == DEFAULT_HF_ID and revision == PINNED_REVISION:
        if sha != PINNED_PYTORCH_BIN_SHA256:
            raise RuntimeError(
                f"SHA256 mismatch for {bin_path}: got {sha}, expected {PINNED_PYTORCH_BIN_SHA256}"
            )
        print("  [security] pytorch_model.bin SHA256 matches pinned digest.")
    return sha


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


def _download_from_modelscope(model_id: str, dest_dir: Path, allow_pickle: bool = False) -> Path:
    """Fallback downloader via ModelScope public HTTP API."""
    candidates = [model_id]
    if model_id == "openai/clip-vit-base-patch32":
        candidates = ["openai-mirror/clip-vit-base-patch32", model_id]

    dest_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for candidate in candidates:
        try:
            for fname in CLIP_COMMON_FILES:
                out_file = dest_dir / fname
                if out_file.exists() and out_file.stat().st_size > 0:
                    continue
                tmp_file = out_file.with_suffix(out_file.suffix + ".part")
                url = (
                    f"https://modelscope.cn/api/v1/models/{candidate}/repo"
                    f"?Revision=master&FilePath={fname}"
                )
                print(f"  [modelscope] downloading {fname} from {candidate} ...")
                t0 = time.perf_counter()
                req = urllib.request.Request(url, headers={"User-Agent": "ane-sidecar/1.0"})
                try:
                    with urllib.request.urlopen(req, timeout=300) as resp, tmp_file.open("wb") as f:
                        shutil.copyfileobj(resp, f, length=1024 * 1024)
                    tmp_file.replace(out_file)
                except Exception:
                    if tmp_file.exists():
                        tmp_file.unlink()
                    raise
                dt = max(time.perf_counter() - t0, 1e-6)
                mb = out_file.stat().st_size / (1024 * 1024)
                print(f"    -> {mb:.2f} MB in {dt:.1f}s ({mb / dt:.2f} MB/s)")

            # Prefer model.safetensors; fall back to pytorch_model.bin only with --allow-pickle.
            st_file = dest_dir / "model.safetensors"
            bin_file = dest_dir / "pytorch_model.bin"
            if not (st_file.exists() and st_file.stat().st_size > 0):
                tmp_st = st_file.with_suffix(st_file.suffix + ".part")
                st_url = (
                    f"https://modelscope.cn/api/v1/models/{candidate}/repo"
                    f"?Revision=master&FilePath=model.safetensors"
                )
                try:
                    print(f"  [modelscope] trying model.safetensors from {candidate} ...")
                    req = urllib.request.Request(st_url, headers={"User-Agent": "ane-sidecar/1.0"})
                    with urllib.request.urlopen(req, timeout=300) as resp, tmp_st.open("wb") as f:
                        shutil.copyfileobj(resp, f, length=1024 * 1024)
                    tmp_st.replace(st_file)
                except Exception as exc:
                    if tmp_st.exists():
                        tmp_st.unlink()
                    print(f"  [modelscope] model.safetensors unavailable ({exc})")

            if not (st_file.exists() and st_file.stat().st_size > 0):
                if not allow_pickle:
                    raise RuntimeError(
                        f"Refusing to load pickle weights (pytorch_model.bin) for {candidate}: "
                        f"model.safetensors was not found. Pass --allow-pickle to explicitly permit it."
                    )
                if not (bin_file.exists() and bin_file.stat().st_size > 0):
                    tmp_bin = bin_file.with_suffix(bin_file.suffix + ".part")
                    bin_url = (
                        f"https://modelscope.cn/api/v1/models/{candidate}/repo"
                        f"?Revision=master&FilePath=pytorch_model.bin"
                    )
                    print(f"  [modelscope] downloading pytorch_model.bin (--allow-pickle) from {candidate} ...")
                    t0 = time.perf_counter()
                    req = urllib.request.Request(bin_url, headers={"User-Agent": "ane-sidecar/1.0"})
                    try:
                        with urllib.request.urlopen(req, timeout=300) as resp, tmp_bin.open("wb") as f:
                            shutil.copyfileobj(resp, f, length=1024 * 1024)
                        tmp_bin.replace(bin_file)
                    except Exception:
                        if tmp_bin.exists():
                            tmp_bin.unlink()
                        raise
                    dt = max(time.perf_counter() - t0, 1e-6)
                    mb = bin_file.stat().st_size / (1024 * 1024)
                    print(f"    -> {mb:.2f} MB in {dt:.1f}s ({mb / dt:.2f} MB/s)")
            return dest_dir
        except RuntimeError:
            raise
        except Exception as exc:
            last_err = exc
            print(f"  [modelscope] {candidate} failed: {exc}")
    raise RuntimeError(f"ModelScope download failed for {model_id}: {last_err}")


def _resolve_model_path(
    hf_id: str,
    local_files_only: bool,
    source: str,
    revision: str | None = PINNED_REVISION,
    allow_pickle: bool = False,
) -> str:
    if os.path.isdir(hf_id):
        return hf_id
    if local_files_only:
        return hf_id
    if source == "modelscope":
        cache_dir = Path("~/.cache/modelscope/hub").expanduser() / hf_id.replace("/", "--")
        return str(_download_from_modelscope(hf_id, cache_dir, allow_pickle=allow_pickle))

    # Try HuggingFace first (snapshot_download respects HF cache automatically).
    try:
        from huggingface_hub import snapshot_download

        t0 = time.perf_counter()
        # Prefer safetensors first; avoid downloading pickle bin unless needed and explicitly permitted.
        patterns = CLIP_COMMON_FILES + ["model.safetensors"]
        local_path = snapshot_download(
            repo_id=hf_id,
            revision=revision,
            allow_patterns=patterns,
        )
        if not (Path(local_path) / "model.safetensors").is_file():
            if not allow_pickle:
                raise RuntimeError(
                    f"Only pytorch_model.bin (pickle) weights are available for {hf_id}@{revision}. "
                    f"Refusing to download/load pickle weights without --allow-pickle."
                )
            local_path = snapshot_download(
                repo_id=hf_id,
                revision=revision,
                allow_patterns=CLIP_COMMON_FILES + ["pytorch_model.bin"],
            )
        print(
            f"Resolved HuggingFace snapshot ({hf_id}@{revision or 'default'}) "
            f"in {time.perf_counter() - t0:.2f}s -> {local_path}"
        )
        return local_path
    except RuntimeError:
        if "Refusing to download/load pickle" in str(sys.exc_info()[1]):
            raise
        if source == "hf":
            raise
        exc = sys.exc_info()[1]
        print(f"HuggingFace download failed ({exc}); falling back to ModelScope ...")
        cache_dir = Path("~/.cache/modelscope/hub").expanduser() / hf_id.replace("/", "--")
        return str(_download_from_modelscope(hf_id, cache_dir, allow_pickle=allow_pickle))
    except Exception as exc:
        if source == "hf":
            raise
        print(f"HuggingFace download failed ({exc}); falling back to ModelScope ...")
        cache_dir = Path("~/.cache/modelscope/hub").expanduser() / hf_id.replace("/", "--")
        return str(_download_from_modelscope(hf_id, cache_dir, allow_pickle=allow_pickle))


class CLIPVisionWrapper(nn.Module):
    """Wraps CLIP vision encoder + visual_projection + L2 normalize."""

    def __init__(self, clip_model: CLIPModel) -> None:
        super().__init__()
        self.vision_model = clip_model.vision_model
        self.visual_projection = clip_model.visual_projection

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.vision_model.embeddings(pixel_values)
        hidden_states = self.vision_model.pre_layrnorm(hidden_states)
        encoder_out = self.vision_model.encoder(inputs_embeds=hidden_states, return_dict=False)
        last_hidden = encoder_out[0]
        pooled = last_hidden[:, 0, :]
        pooled = self.vision_model.post_layernorm(pooled)
        proj = self.visual_projection(pooled)
        normed = F.normalize(proj, p=2, dim=-1, eps=1e-12)
        return normed.to(torch.float32)


class CLIPTextWrapper(nn.Module):
    """Wraps CLIP text encoder + static causal bias + EOS pool + projection + L2 norm."""

    def __init__(self, clip_model: CLIPModel, seq_len: int) -> None:
        super().__init__()
        self.text_model = clip_model.text_model
        self.text_projection = clip_model.text_projection
        self.seq_len = seq_len
        self.eos_token_id = int(clip_model.text_model.eos_token_id)

        # Static FP16-safe upper-triangular causal attention bias: [1, 1, S, S]
        causal_bool = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        causal_bias = causal_bool.to(torch.float32).unsqueeze(0).unsqueeze(0) * -1e4
        self.register_buffer("causal_mask", causal_bias)
        self.register_buffer("position_ids", torch.arange(seq_len, dtype=torch.long).unsqueeze(0))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_model.embeddings(
            input_ids=input_ids,
            position_ids=self.position_ids,
        )
        encoder_out = self.text_model.encoder(
            inputs_embeds=hidden_states,
            attention_mask=self.causal_mask,
            return_dict=False,
        )
        last_hidden = self.text_model.final_layer_norm(encoder_out[0])

        # Select FIRST occurrence of eos_token_id (matching CLIPTextModel even when pad == eos).
        # Using mask + cumsum avoids dynamic gather/advanced-indexing CPU/GPU fallbacks on ANE.
        if self.eos_token_id == 2:
            # Legacy CLIP config: EOT is the highest token ID in the sequence.
            # One-hot over argmax gives exact parity.
            eos_idx = input_ids.to(torch.int32).argmax(dim=-1)
            eos_mask = F.one_hot(eos_idx, num_classes=self.seq_len).to(last_hidden.dtype)
        else:
            is_eos = (input_ids == self.eos_token_id).to(torch.float32)
            cs = torch.cumsum(is_eos, dim=-1)
            eos_mask = ((cs == 1.0) & (is_eos == 1.0)).to(last_hidden.dtype)

        pooled = (last_hidden * eos_mask.unsqueeze(-1)).sum(dim=1)
        proj = self.text_projection(pooled)
        normed = F.normalize(proj, p=2, dim=-1, eps=1e-12)
        return normed.to(torch.float32)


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


def _benchmark_latency_ms(
    mlmodel: ct.models.MLModel,
    inp: dict[str, np.ndarray],
    warmup: int = 10,
    iters: int = 40,
) -> float:
    for _ in range(warmup):
        mlmodel.predict(inp)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict(inp)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 3)


def _make_synthetic_images(size: int = 224) -> list[tuple[str, np.ndarray]]:
    """Create crisp CLIP-normalized synthetic RGB test images [1, 3, 224, 224]."""
    yy, xx = np.mgrid[0:size, 0:size]
    images: list[tuple[str, np.ndarray]] = []

    def _norm(img_hwc: np.ndarray) -> np.ndarray:
        chw = np.transpose(img_hwc, (2, 0, 1))[None, :, :, :].astype(np.float32)
        return (chw - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD

    # Red square on white background
    red = np.ones((size, size, 3), dtype=np.float32)
    red[40:184, 40:184] = [1.0, 0.0, 0.0]
    images.append(("red_square", _norm(red)))

    # Blue circle on white background
    blue = np.ones((size, size, 3), dtype=np.float32)
    mask = (xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2 <= (size * 0.32) ** 2
    blue[mask] = [0.0, 0.0, 1.0]
    images.append(("blue_circle", _norm(blue)))

    # Green square on white background
    green = np.ones((size, size, 3), dtype=np.float32)
    green[40:184, 40:184] = [0.0, 0.8, 0.0]
    images.append(("green_square", _norm(green)))

    return images


def _extract_pooler_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unexpected CLIP output type: {type(out)}")


def _save_tokenizer_json(tokenizer: Any, out_path: Path) -> None:
    if getattr(tokenizer, "is_fast", False) and hasattr(tokenizer, "backend_tokenizer"):
        tokenizer.backend_tokenizer.save(str(out_path))
        return
    tokenizer.save_pretrained(str(out_path.parent))
    if not out_path.exists():
        raise RuntimeError(f"Tokenizer did not produce {out_path}")


def convert_clip(
    hf_id: str,
    out_dir: Path,
    quantize: str = "none",
    vision_input_dtype: str = "float32",
    compat: str = "macos15",
    local_files_only: bool = False,
    source: str = "auto",
    min_cosine: float = 0.998,
    revision: str | None = PINNED_REVISION,
    allow_pickle: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    deploy_target = ct.target.macOS14 if compat == "macos14" else ct.target.macOS15
    vis_dtype_np: Any = np.float16 if vision_input_dtype == "float16" else np.float32

    print(
        f"\n=== Converting {hf_id} (rev={revision or 'default'}) -> CoreML ANE "
        f"[quant={quantize} vision_input={vision_input_dtype} compat={compat} "
        f"allow_pickle={allow_pickle}] ==="
    )

    model_src = _resolve_model_path(
        hf_id,
        local_files_only=local_files_only,
        source=source,
        revision=revision,
        allow_pickle=allow_pickle,
    )
    is_local_dir = os.path.isdir(model_src)
    effective_local_only = True if is_local_dir else local_files_only
    rev_kwargs: dict[str, Any] = {} if is_local_dir or not revision else {"revision": revision}

    weights_file = "model.safetensors"
    weights_sha256: str | None = None
    use_safetensors = True
    if is_local_dir:
        st_path = Path(model_src) / "model.safetensors"
        bin_path = Path(model_src) / "pytorch_model.bin"
        if st_path.is_file():
            use_safetensors = True
            weights_file = "model.safetensors"
            weights_sha256 = _sha256_file(st_path)
            print(f"  [security] model.safetensors SHA256: {weights_sha256}")
        elif bin_path.is_file():
            if not allow_pickle:
                raise RuntimeError(
                    f"Refusing to load pickle checkpoint {bin_path}: model.safetensors not found. "
                    f"Pass --allow-pickle to explicitly permit loading pytorch_model.bin."
                )
            weights_sha256 = _verify_pickle_weights(bin_path, hf_id, revision)
            use_safetensors = False
            weights_file = "pytorch_model.bin"

    t0 = time.perf_counter()
    config = CLIPConfig.from_pretrained(model_src, local_files_only=effective_local_only, **rev_kwargs)
    # Force eager attention so tracing emits standard matmul+softmax ops friendly to ANE.
    config._attn_implementation = "eager"
    if hasattr(config, "text_config"):
        config.text_config._attn_implementation = "eager"
    if hasattr(config, "vision_config"):
        config.vision_config._attn_implementation = "eager"

    load_kwargs: dict[str, Any] = {
        "config": config,
        "local_files_only": effective_local_only,
        "attn_implementation": "eager",
        "use_safetensors": use_safetensors,
        **rev_kwargs,
    }
    def _load_clip(kwargs: dict[str, Any]) -> CLIPModel:
        try:
            return CLIPModel.from_pretrained(model_src, dtype=torch.float32, **kwargs)
        except TypeError:
            return CLIPModel.from_pretrained(model_src, torch_dtype=torch.float32, **kwargs)

    try:
        clip_model = _load_clip(load_kwargs)
    except Exception as exc:
        if use_safetensors and not is_local_dir:
            if not allow_pickle:
                raise RuntimeError(
                    f"Safetensors load failed for {hf_id}@{revision or 'default'} ({exc}). "
                    f"Refusing to fall back to pickle pytorch_model.bin without --allow-pickle."
                ) from exc
            print(f"  [security] safetensors unavailable ({exc}); loading pytorch_model.bin (--allow-pickle).")
            load_kwargs["use_safetensors"] = False
            weights_file = "pytorch_model.bin"
            clip_model = _load_clip(load_kwargs)
        else:
            raise
    clip_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        model_src,
        local_files_only=effective_local_only,
        **rev_kwargs,
    )

    image_size = int(config.vision_config.image_size)
    seq_len = int(config.text_config.max_position_embeddings)
    embed_dim = int(config.projection_dim)
    eos_id = int(clip_model.text_model.eos_token_id)
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or getattr(config.text_config, "pad_token_id", 49407))
    logit_scale = float(clip_model.logit_scale.detach().exp().item())
    print(
        f"Loaded CLIP in {time.perf_counter() - t0:.2f}s "
        f"(image_size={image_size}, seq_len={seq_len}, embed_dim={embed_dim}, "
        f"eos_token_id={eos_id}, pad_token_id={pad_id}, logit_scale={logit_scale:.4f})"
    )

    # Save tokenizer.json cleanly
    tokenizer_path = out_dir / "tokenizer.json"
    _save_tokenizer_json(tokenizer, tokenizer_path)
    # Also copy tokenizer_config/preprocessor_config if available for convenience
    if os.path.isdir(model_src):
        for extra in ("preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"):
            src_extra = Path(model_src) / extra
            if src_extra.exists():
                shutil.copy2(src_extra, out_dir / extra)

    # Build PyTorch wrappers
    vision_wrapper = CLIPVisionWrapper(clip_model).eval()
    text_wrapper = CLIPTextWrapper(clip_model, seq_len=seq_len).eval()

    # Build semantic test cases
    syn_images = _make_synthetic_images(size=image_size)
    prompts = [
        "a photo of a red square",
        "a photo of a blue circle",
        "a photo of a green square",
    ]
    tokenized_prompts: list[np.ndarray] = []
    for p in prompts:
        enc = tokenizer(
            p,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        tokenized_prompts.append(enc["input_ids"].astype(np.int32))

    # Strict PyTorch wrapper vs CLIPModel.get_*_features check before tracing
    with torch.no_grad():
        for name, img_np in syn_images:
            img_t = torch.from_numpy(img_np)
            ref_img = F.normalize(
                _extract_pooler_tensor(clip_model.get_image_features(pixel_values=img_t)),
                p=2,
                dim=-1,
                eps=1e-12,
            )
            wrap_img = vision_wrapper(img_t)
            diff = float((ref_img - wrap_img).abs().max().item())
            if diff > 1e-5:
                raise RuntimeError(f"Vision wrapper mismatch on {name}: max_abs_diff={diff:.6e}")

        for p, ids_np in zip(prompts, tokenized_prompts):
            ids_t = torch.from_numpy(ids_np.astype(np.int64))
            ref_txt = F.normalize(
                _extract_pooler_tensor(clip_model.get_text_features(input_ids=ids_t)),
                p=2,
                dim=-1,
                eps=1e-12,
            )
            wrap_txt = text_wrapper(ids_t)
            diff = float((ref_txt - wrap_txt).abs().max().item())
            if diff > 1e-4:
                raise RuntimeError(f"Text wrapper mismatch on '{p}': max_abs_diff={diff:.6e}")
    print("PyTorch wrapper parity verified against CLIPModel.get_{image,text}_features.")

    # Trace & convert vision encoder
    vision_pkg = out_dir / "vision.mlpackage"
    if vision_pkg.exists():
        shutil.rmtree(vision_pkg)
    print("\n--- Converting vision.mlpackage ---")
    t_vis = time.perf_counter()
    dummy_img = torch.from_numpy(syn_images[0][1])
    with torch.no_grad():
        traced_vision = torch.jit.trace(vision_wrapper, (dummy_img,), strict=False).eval()
    ml_vision = ct.convert(
        traced_vision,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="pixel_values", shape=(1, 3, image_size, image_size), dtype=vis_dtype_np)],
        outputs=[ct.TensorType(name="image_embedding", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=deploy_target,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    if quantize == "int8":
        ml_vision = _apply_int8_weight_quantization(ml_vision)
    ml_vision.save(str(vision_pkg))
    vis_size_mb = _dir_size_mb(vision_pkg)
    loaded_vision = ct.models.MLModel(str(vision_pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
    vision_plan = _analyze_compute_plan(loaded_vision.get_compiled_model_path(), "main")
    print(
        f"  vision.mlpackage ({vis_size_mb:.2f} MB, {time.perf_counter() - t_vis:.2f}s): "
        f"ANE={vision_plan['ane_ops']}/{vision_plan['total_ops']} ({vision_plan['ane_op_pct']:.2f}% ops, "
        f"{vision_plan['ane_cost_pct']:.2f}% cost) CPU={vision_plan['cpu_ops']} GPU={vision_plan['gpu_ops']}"
    )

    # Trace & convert text encoder
    text_pkg = out_dir / "text.mlpackage"
    if text_pkg.exists():
        shutil.rmtree(text_pkg)
    print("\n--- Converting text.mlpackage ---")
    t_txt = time.perf_counter()
    dummy_ids = torch.from_numpy(tokenized_prompts[0].astype(np.int64))
    with torch.no_grad():
        traced_text = torch.jit.trace(text_wrapper, (dummy_ids,), strict=False).eval()
    ml_text = ct.convert(
        traced_text,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=np.int32)],
        outputs=[ct.TensorType(name="text_embedding", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=deploy_target,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    if quantize == "int8":
        ml_text = _apply_int8_weight_quantization(ml_text)
    ml_text.save(str(text_pkg))
    txt_size_mb = _dir_size_mb(text_pkg)
    loaded_text = ct.models.MLModel(str(text_pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
    text_plan = _analyze_compute_plan(loaded_text.get_compiled_model_path(), "main")
    print(
        f"  text.mlpackage ({txt_size_mb:.2f} MB, {time.perf_counter() - t_txt:.2f}s): "
        f"ANE={text_plan['ane_ops']}/{text_plan['total_ops']} ({text_plan['ane_op_pct']:.2f}% ops, "
        f"{text_plan['ane_cost_pct']:.2f}% cost) CPU={text_plan['cpu_ops']} GPU={text_plan['gpu_ops']}"
    )

    # Verify numerical parity vs PyTorch FP32
    print("\n--- Verifying numerical parity & semantic match ---")
    ref_img_embs = []
    cm_img_embs = []
    vision_records = []
    vis_min_cos = 1.0
    vis_max_diff = 0.0
    for name, img_np in syn_images:
        with torch.no_grad():
            ref = vision_wrapper(torch.from_numpy(img_np)).cpu().numpy()
        pred = np.asarray(
            loaded_vision.predict({"pixel_values": img_np.astype(vis_dtype_np)})["image_embedding"],
            dtype=np.float32,
        )
        cos = _cosine_similarity(ref, pred)
        diff = float(np.max(np.abs(ref - pred)))
        vis_min_cos = min(vis_min_cos, cos)
        vis_max_diff = max(vis_max_diff, diff)
        ref_img_embs.append(ref[0])
        cm_img_embs.append(pred[0])
        vision_records.append(
            {"image": name, "cosine_sim": round(cos, 6), "max_abs_diff": round(diff, 6)}
        )
        print(f"  [vision] {name:<14}: cos={cos:.6f}, max_abs_diff={diff:.6f}")

    # Also test random Gaussian noise image for robustness
    rng = np.random.default_rng(42)
    rand_img = rng.standard_normal((1, 3, image_size, image_size)).astype(np.float32)
    with torch.no_grad():
        ref_rand = vision_wrapper(torch.from_numpy(rand_img)).cpu().numpy()
    pred_rand = np.asarray(
        loaded_vision.predict({"pixel_values": rand_img.astype(vis_dtype_np)})["image_embedding"],
        dtype=np.float32,
    )
    rand_cos = _cosine_similarity(ref_rand, pred_rand)
    rand_diff = float(np.max(np.abs(ref_rand - pred_rand)))
    vis_min_cos = min(vis_min_cos, rand_cos)
    vis_max_diff = max(vis_max_diff, rand_diff)
    vision_records.append(
        {"image": "random_noise", "cosine_sim": round(rand_cos, 6), "max_abs_diff": round(rand_diff, 6)}
    )
    print(f"  [vision] {'random_noise':<14}: cos={rand_cos:.6f}, max_abs_diff={rand_diff:.6f}")

    ref_txt_embs = []
    cm_txt_embs = []
    text_records = []
    txt_min_cos = 1.0
    txt_max_diff = 0.0
    for p, ids_np in zip(prompts, tokenized_prompts):
        with torch.no_grad():
            ref = text_wrapper(torch.from_numpy(ids_np.astype(np.int64))).cpu().numpy()
        pred = np.asarray(
            loaded_text.predict({"input_ids": ids_np})["text_embedding"],
            dtype=np.float32,
        )
        cos = _cosine_similarity(ref, pred)
        diff = float(np.max(np.abs(ref - pred)))
        txt_min_cos = min(txt_min_cos, cos)
        txt_max_diff = max(txt_max_diff, diff)
        ref_txt_embs.append(ref[0])
        cm_txt_embs.append(pred[0])
        text_records.append(
            {"prompt": p, "cosine_sim": round(cos, 6), "max_abs_diff": round(diff, 6)}
        )
        print(f"  [text]   {p:<26}: cos={cos:.6f}, max_abs_diff={diff:.6f}")

    # Semantic image-text similarity matrix (3x3)
    ref_img_mat = np.stack(ref_img_embs, axis=0)
    cm_img_mat = np.stack(cm_img_embs, axis=0)
    ref_txt_mat = np.stack(ref_txt_embs, axis=0)
    cm_txt_mat = np.stack(cm_txt_embs, axis=0)

    ref_sim = ref_img_mat @ ref_txt_mat.T
    cm_sim = cm_img_mat @ cm_txt_mat.T
    diag_matches = int(sum(int(np.argmax(cm_sim[i])) == i for i in range(len(syn_images))))
    print("\n  CoreML image x text cosine similarity matrix:")
    header = "               " + "  ".join(f"{p.replace('a photo of a ', ''):>12}" for p in prompts)
    print(header)
    for i, (img_name, _) in enumerate(syn_images):
        row_str = "  ".join(f"{cm_sim[i, j]:>12.4f}" for j in range(len(prompts)))
        top = prompts[int(np.argmax(cm_sim[i]))].replace("a photo of a ", "")
        print(f"  {img_name:<13}{row_str}   -> top1: {top}")
    print(f"  Diagonal semantic top-1 matches: {diag_matches}/{len(syn_images)}")

    # Benchmark latencies on M4 ANE
    vis_lat_ms = _benchmark_latency_ms(
        loaded_vision, {"pixel_values": syn_images[0][1].astype(vis_dtype_np)}
    )
    txt_lat_ms = _benchmark_latency_ms(
        loaded_text, {"input_ids": tokenized_prompts[0]}
    )
    print(f"\n  Latency (median, CPU_AND_NE): vision={vis_lat_ms:.3f} ms, text={txt_lat_ms:.3f} ms")

    total_size_mb = round(vis_size_mb + txt_size_mb, 2)
    gpu_ops_total = vision_plan["gpu_ops"] + text_plan["gpu_ops"]
    passed = (
        vis_min_cos >= min_cosine
        and txt_min_cos >= min_cosine
        and gpu_ops_total == 0
        and diag_matches == len(syn_images)
    )

    manifest: dict[str, Any] = {
        "name": "clip-vit-base-patch32",
        "hf_id": hf_id,
        "revision": revision,
        "weights_file": weights_file,
        "weights_sha256": weights_sha256,
        "kind": "multimodal_clip",
        "dim": embed_dim,
        "normalize": True,
        "image_size": image_size,
        "image_mean": CLIP_IMAGE_MEAN.reshape(-1).tolist(),
        "image_std": CLIP_IMAGE_STD.reshape(-1).tolist(),
        "max_length": seq_len,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "logit_scale": round(logit_scale, 6),
        "quantize": quantize,
        "compat_mode": compat,
        "vision_model_file": "vision.mlpackage",
        "text_model_file": "text.mlpackage",
        "tokenizer_file": "tokenizer.json",
        "io_names": {
            "vision": {
                "inputs": {
                    "pixel_values": {"shape": [1, 3, image_size, image_size], "dtype": vision_input_dtype}
                },
                "outputs": {
                    "image_embedding": {"shape": [1, embed_dim], "dtype": "float32"}
                },
            },
            "text": {
                "inputs": {
                    "input_ids": {"shape": [1, seq_len], "dtype": "int32"}
                },
                "outputs": {
                    "text_embedding": {"shape": [1, embed_dim], "dtype": "float32"}
                },
            },
        },
        "compute_plans": {
            "vision": vision_plan,
            "text": text_plan,
        },
        "latency_ms": {
            "vision": vis_lat_ms,
            "text": txt_lat_ms,
        },
        "sizes_mb": {
            "vision": vis_size_mb,
            "text": txt_size_mb,
        },
        "disk_size_mb": total_size_mb,
    }
    manifest_path = out_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ref_check: dict[str, Any] = {
        "name": "clip-vit-base-patch32",
        "hf_id": hf_id,
        "quantize": quantize,
        "vision_min_cosine_sim": round(vis_min_cos, 6),
        "vision_max_abs_diff": round(vis_max_diff, 6),
        "text_min_cosine_sim": round(txt_min_cos, 6),
        "text_max_abs_diff": round(txt_max_diff, 6),
        "gpu_ops_total": gpu_ops_total,
        "semantic_top1_matches": f"{diag_matches}/{len(syn_images)}",
        "pytorch_similarity_matrix": [[round(float(x), 6) for x in row] for row in ref_sim],
        "coreml_similarity_matrix": [[round(float(x), 6) for x in row] for row in cm_sim],
        "vision_samples": vision_records,
        "text_samples": text_records,
        "images": [name for name, _ in syn_images],
        "prompts": prompts,
        "passed": passed,
    }
    ref_check_path = out_dir / "ref_check.json"
    ref_check_path.write_text(json.dumps(ref_check, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved {manifest_path} & {ref_check_path} (total={total_size_mb:.2f} MB)")
    if vis_min_cos < min_cosine:
        raise RuntimeError(f"Vision parity failed: min_cosine_sim={vis_min_cos:.6f} < {min_cosine}")
    if txt_min_cos < min_cosine:
        raise RuntimeError(f"Text parity failed: min_cosine_sim={txt_min_cos:.6f} < {min_cosine}")
    if gpu_ops_total != 0:
        raise RuntimeError(
            f"Expected 0 GPU ops across vision+text, got {gpu_ops_total} "
            f"(vision={vision_plan['gpu_ops']}, text={text_plan['gpu_ops']})"
        )
    if diag_matches != len(syn_images):
        raise RuntimeError(f"Semantic match check failed: {diag_matches}/{len(syn_images)}")

    print(
        f"PASS: vision_cos={vis_min_cos:.6f} text_cos={txt_min_cos:.6f} "
        f"gpu_ops=0 semantic={diag_matches}/{len(syn_images)} "
        f"vision_lat={vis_lat_ms:.3f}ms text_lat={txt_lat_ms:.3f}ms"
    )
    return {"manifest": manifest, "ref_check": ref_check}


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert CLIP ViT-B/32 to CoreML ANE vision+text packages.")
    parser.add_argument("--model", default=DEFAULT_HF_ID, help=f"HuggingFace repo ID (default: {DEFAULT_HF_ID})")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help=f"Output dir (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--quantize", choices=["none", "int8"], default="none", help="Weight quantization mode")
    parser.add_argument("--vision-input-dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--compat", choices=["macos14", "macos15"], default="macos15")
    parser.add_argument("--source", choices=["auto", "hf", "modelscope"], default="auto")
    parser.add_argument(
        "--revision",
        default=None,
        help=f"Pinned HuggingFace commit SHA (default for {DEFAULT_HF_ID}: {PINNED_REVISION})",
    )
    parser.add_argument(
        "--allow-pickle",
        action="store_true",
        help="Allow loading pickle pytorch_model.bin weights when model.safetensors is unavailable.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--min-cosine", type=float, default=0.998)
    args = parser.parse_args()

    effective_revision = args.revision if args.revision is not None else (
        PINNED_REVISION if args.model == DEFAULT_HF_ID else None
    )

    convert_clip(
        hf_id=args.model,
        out_dir=Path(args.out_dir).expanduser().resolve(),
        quantize=args.quantize,
        vision_input_dtype=args.vision_input_dtype,
        compat=args.compat,
        local_files_only=args.local_files_only,
        source=args.source,
        min_cosine=args.min_cosine,
        revision=effective_revision,
        allow_pickle=args.allow_pickle,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
