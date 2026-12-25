#!/usr/bin/env python3
"""Offline converter: Qwen/Qwen3-Embedding-0.6B -> CoreML Stateful (MLState) 32K Chunked Prefill.

Exports a pipeline-sharded (`num_stages = 4`, 7 layers/stage by default) fixed-chunk
(`chunk_size = 512`) causal transformer backed by CoreML `ct.StateType` KV-cache buffers targeting
**32,768 tokens** on Apple M4 (16 GB) with `gpu_ops == 0`.

Empirically verified CoreML 9.0 / macOS 27.2 / M4 ANE limits (recorded during bring-up):
  1. Single `softmax` width 32,768 triggers CoreML error `-14` -> solved by **FlashDecoding
     LSE-merge** (`kv_block_size = 4096`), using only ANE-native `softmax` + `logsumexp` + `matmul`.
  2. Single `.mlpackage` with >= ~16 stateful layers OR >= ~1.5 GiB `MLState` triggers error `-14`
     (even when packed into 2 states `[28, 8, ...]`) -> solved by **4-stage pipeline sharding**
     (7 layers / stage = 14 FP16 `MLState` tensors = 0.875 GiB / stage; 3.50 GiB total KV cache).

Per-stage contract (compact masks: 64 KB + 512 KB FP16 vs legacy 64 MiB):
  - `stage_0.mlpackage`: (`embed_tokens` + layers 0..6)
      inputs:  `input_ids [1, C] int32`, `pos_ids [1, C] int32`,
               `valid_key_mask [1, 1, 1, M] fp16`, `intra_causal_mask [1, 1, C, C] fp16`,
               `write_start [1] int32`
      output:  `hidden_states [1, C, H] fp16`
  - `stage_1.mlpackage` / `stage_2.mlpackage`: (layers 7..13, 14..20)
      inputs:  `hidden_states_in [1, C, H] fp16`, `pos_ids [1, C] int32`,
               `valid_key_mask [1, 1, 1, M] fp16`, `intra_causal_mask [1, 1, C, C] fp16`,
               `write_start [1] int32`
      output:  `hidden_states [1, C, H] fp16`
  - `stage_3.mlpackage`: (layers 21..27 + final `RMSNorm`)
      inputs:  `hidden_states_in [1, C, H] fp16`, `pos_ids [1, C] int32`,
               `valid_key_mask [1, 1, 1, M] fp16`, `intra_causal_mask [1, 1, C, C] fp16`,
               `write_start [1] int32`
      output:  `hidden_states [1, C, H] fp32`
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from convert_qwen3 import (  # noqa: E402
    COS_THRESHOLD,
    HF_ID,
    MASK_NEG_INF,
    QUERY_PREFIX,
    _analyze_compute_plan,
    _apply_int8_weight_quantization,
    _cosine_similarity,
    _dir_size_mb,
    _rms_norm,
    _rotate_half,
    _save_tokenizer_json,
)

# Pinned HuggingFace commit SHA for Qwen/Qwen3-Embedding-0.6B (from local HF cache refs/main).
PINNED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_OUT_DIR = Path("~/.ane-sidecar/models/qwen3-embedding-0.6b-32k-int8").expanduser()
REF_CACHE_DIR = Path(
    os.environ.get(
        "ANE_SIDECAR_REF_CACHE",
        "~/.cache/ane-sidecar/qwen3-embedding-0.6b-stateful-ref",
    )
).expanduser()


def _find_cached_model_path() -> str | None:
    ms_dir = Path("~/.cache/qwen3-embedding-0.6b-ms").expanduser()
    if (ms_dir / "model.safetensors").is_file():
        return str(ms_dir)
    hub = Path("~/.cache/huggingface/hub").expanduser() / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots"
    if hub.is_dir():
        snaps = sorted([p for p in hub.iterdir() if p.is_dir() and (p / "model.safetensors").is_file()])
        if snaps:
            return str(snaps[-1])
    return None


def _load_qwen3_fp32_sdpa(
    model_source: str,
    local_files_only: bool,
    revision: str | None = PINNED_REVISION,
) -> tuple[nn.Module, Any]:
    """Load Qwen3 in FP32 with SDPA attention and safetensors enforced."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    is_local_dir = os.path.isdir(model_source)
    eff_local = True if is_local_dir else local_files_only
    rev_kwargs: dict[str, Any] = {} if is_local_dir or not revision else {"revision": revision}

    config = AutoConfig.from_pretrained(model_source, local_files_only=eff_local, **rev_kwargs)
    config.use_cache = False
    load_kwargs: dict[str, Any] = {
        "config": config,
        "dtype": torch.float32,
        "local_files_only": eff_local,
        "attn_implementation": "sdpa",
        "use_safetensors": True,
        **rev_kwargs,
    }
    try:
        model = AutoModel.from_pretrained(model_source, **load_kwargs)
    except TypeError:
        load_kwargs.pop("dtype", None)
        load_kwargs["torch_dtype"] = torch.float32
        model = AutoModel.from_pretrained(model_source, **load_kwargs)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=eff_local, **rev_kwargs)
    return model, tokenizer


def make_chunk_causal_mask(
    offset: int,
    chunk_size: int,
    max_seq_len: int,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Build `[1, 1, chunk_size, max_seq_len]` additive causal mask (`0.0` = attend, `-1e4` = mask)."""
    q_abs = np.arange(offset, offset + chunk_size, dtype=np.int32)[:, None]
    kv_abs = np.arange(max_seq_len, dtype=np.int32)[None, :]
    allowed = kv_abs <= q_abs
    mask = np.where(allowed, 0.0, MASK_NEG_INF).astype(dtype)
    return mask[None, None, :, :]


def make_valid_key_mask(
    offset: int,
    chunk_size: int,
    max_seq_len: int,
    valid_in_chunk: int | None = None,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Build compact `[1, 1, 1, max_seq_len]` valid-key mask (`0.0` = valid, `-1e4` = masked).

    For chunk starting at `offset` with `valid_in_chunk` valid tokens (defaults to `chunk_size`),
    keys `< offset + valid_in_chunk` are marked valid (`0.0`) and future/padded keys are `-1e4`.
    Combined with `intra_causal_mask` inside the model for the current chunk slice.
    """
    vc = chunk_size if valid_in_chunk is None else int(valid_in_chunk)
    limit = min(offset + vc, max_seq_len)
    mask = np.full((1, 1, 1, max_seq_len), MASK_NEG_INF, dtype=dtype)
    if limit > 0:
        mask[:, :, :, :limit] = 0.0
    return mask


def make_intra_causal_mask(
    chunk_size: int,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Build compact `[1, 1, chunk_size, chunk_size]` intra-chunk causal mask (`0.0` / `-1e4`)."""
    tri = np.triu(np.ones((chunk_size, chunk_size), dtype=bool), k=1)
    mask = np.where(tri, MASK_NEG_INF, 0.0).astype(dtype)
    return mask[None, None, :, :]


def _build_real_text_and_code_corpus(tokenizer: Any, target_tokens: int) -> np.ndarray:
    """Deterministic, diverse real text + code sequence of exact length `target_tokens`."""
    blocks = [
        f"{QUERY_PREFIX}Analyze the memory hierarchy and CoreML MLState KV-cache execution strategy for long-context transformer inference on Apple Silicon.\n\n",
        (
            "Apple Silicon unifies the CPU, GPU, and Neural Engine around a high-bandwidth shared "
            "memory architecture, allowing CoreML MLProgram graphs to execute quantized transformer "
            "workloads directly on the ANE with minimal host-device copying overhead. Long-context "
            "causal embedding models such as Qwen3-Embedding rely on rotary position embeddings, "
            "grouped-query attention with QK RMS normalization, SwiGLU feed-forward networks, and "
            "last-token pooling followed by L2 normalization.\n\n"
        ),
        (
            "```rust\n"
            "pub struct StatefulPrefillRunner {\n"
            "    pub chunk_size: usize,\n"
            "    pub max_seq_len: usize,\n"
            "    pub dim: usize,\n"
            "}\n"
            "impl StatefulPrefillRunner {\n"
            "    pub fn build_mask(&self, offset: usize) -> Vec<f32> {\n"
            "        let mut mask = vec![-1e4_f32; self.chunk_size * self.max_seq_len];\n"
            "        for q in 0..self.chunk_size {\n"
            "            let limit = (offset + q + 1).min(self.max_seq_len);\n"
            "            for k in 0..limit {\n"
            "                mask[q * self.max_seq_len + k] = 0.0;\n"
            "            }\n"
            "        }\n"
            "        mask\n"
            "    }\n"
            "}\n"
            "```\n\n"
        ),
        (
            "```python\n"
            "def flash_decoding_lse_merge(q, k_buf, v_buf, mask, kb):\n"
            "    outs, lses = [], []\n"
            "    for off in range(0, k_buf.shape[-1], kb):\n"
            "        sb = (q @ k_buf[..., off:off+kb]) + mask[..., off:off+kb]\n"
            "        outs.append(F.softmax(sb, dim=-1) @ v_buf[..., off:off+kb, :])\n"
            "        lses.append(torch.logsumexp(sb, dim=-1, keepdim=True))\n"
            "    w = F.softmax(torch.cat(lses, dim=-1), dim=-1)\n"
            "    return sum(o * w[..., i:i+1] for i, o in enumerate(outs))\n"
            "```\n\n"
        ),
        (
            "When evaluating retrieval embeddings across 2K, 4K, 8K, 16K, and 32K contexts, "
            "numerical stability under FP16 activation precision depends heavily on keeping "
            "attention logits bounded, merging block softmax outputs via logsumexp weights, and "
            "preserving exact rotary phase tables across chunk boundaries. Each section ends with "
            "a distinct factual identifier so last-token pooling truly depends on long-range KV state.\n\n"
        ),
    ]
    pieces: list[str] = []
    idx = 0
    approx_chars = 0
    target_chars = target_tokens * 5
    while approx_chars < target_chars:
        s = f"[Section {idx:04d}] " + blocks[idx % len(blocks)]
        pieces.append(s)
        approx_chars += len(s)
        idx += 1
    full_text = "".join(pieces)
    ids = tokenizer(full_text, add_special_tokens=True, return_tensors="np")["input_ids"][0]
    if len(ids) < target_tokens:
        reps = (target_tokens // len(ids)) + 1
        ids = np.tile(ids, reps)
    return ids[:target_tokens].astype(np.int32)


def _apply_int8_skip_gather(mlmodel: ct.models.MLModel) -> ct.models.MLModel:
    """Apply per_channel linear_symmetric W8A16 INT8 quantization, skipping `gather` ops.

    Quantizing `embed_tokens` (`gather`) triggers `invalid value encountered in divide/cast` in
    coremltools 9.0 and collapses Qwen3's token-0 attention sink (6526.88 -> 1183.00, cos 0.941);
    skipping `gather` restores `overall_cos = 0.999978` while keeping all transformer matmuls INT8.
    """
    import coremltools.optimize.coreml as cto

    qcfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
        ),
        op_type_configs={"gather": None, "slice_update": None},
    )
    return cto.linear_quantize_weights(mlmodel, config=qcfg)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = vec.astype(np.float32)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v
    return v / norm


class Qwen3StatefulStageWrapper(nn.Module):
    """One pipeline stage `[layer_start, layer_end)` of stateful chunked Qwen3-Embedding-0.6B."""

    def __init__(
        self,
        model: nn.Module,
        layer_start: int,
        layer_end: int,
        include_embed: bool,
        include_norm: bool,
        chunk_size: int,
        max_seq_len: int,
        kv_block_size: int,
        rope_cos_table: torch.Tensor,
        rope_sin_table: torch.Tensor,
        mlp_down_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.layer_start = int(layer_start)
        self.layer_end = int(layer_end)
        self.include_embed = bool(include_embed)
        self.include_norm = bool(include_norm)
        self.chunk_size = int(chunk_size)
        self.max_seq_len = int(max_seq_len)
        self.kv_block_size = int(kv_block_size)
        self.mlp_down_scale = float(mlp_down_scale)

        if self.max_seq_len % self.chunk_size != 0:
            raise ValueError(f"max_seq_len ({max_seq_len}) must be divisible by chunk_size ({chunk_size})")
        if self.max_seq_len % self.kv_block_size != 0:
            raise ValueError(f"max_seq_len ({max_seq_len}) must be divisible by kv_block_size ({kv_block_size})")
        if self.kv_block_size % self.chunk_size != 0:
            raise ValueError(f"kv_block_size ({kv_block_size}) must be divisible by chunk_size ({chunk_size})")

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

        # Hold ONLY the submodules needed for this stage so tracing/RAM stay minimal.
        if self.include_embed:
            self.embed_tokens = model.embed_tokens
        self.layers = nn.ModuleList([model.layers[i] for i in range(self.layer_start, self.layer_end)])
        if self.include_norm:
            self.norm = model.norm

        self.register_buffer("rope_cos_table", rope_cos_table, persistent=False)
        self.register_buffer("rope_sin_table", rope_sin_table, persistent=False)

        for local_i, global_i in enumerate(range(self.layer_start, self.layer_end)):
            self.register_buffer(
                f"k_cache_{global_i}",
                torch.zeros((1, self.num_kv_heads, self.head_dim, self.max_seq_len), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                f"v_cache_{global_i}",
                torch.zeros((1, self.num_kv_heads, self.max_seq_len, self.head_dim), dtype=torch.float32),
                persistent=False,
            )

    def reset_caches(self) -> None:
        with torch.no_grad():
            for global_i in range(self.layer_start, self.layer_end):
                getattr(self, f"k_cache_{global_i}").zero_()
                getattr(self, f"v_cache_{global_i}").zero_()

    def state_specs(self) -> list[ct.StateType]:
        states: list[ct.StateType] = []
        for global_i in range(self.layer_start, self.layer_end):
            states.append(
                ct.StateType(
                    wrapped_type=ct.TensorType(
                        shape=(1, self.num_kv_heads, self.head_dim, self.max_seq_len),
                        dtype=np.float16,
                    ),
                    name=f"k_cache_{global_i}",
                )
            )
            states.append(
                ct.StateType(
                    wrapped_type=ct.TensorType(
                        shape=(1, self.num_kv_heads, self.max_seq_len, self.head_dim),
                        dtype=np.float16,
                    ),
                    name=f"v_cache_{global_i}",
                )
            )
        return states

    def forward(
        self,
        primary_in: torch.Tensor,
        pos_ids: torch.Tensor,
        valid_key_mask: torch.Tensor,
        intra_causal_mask: torch.Tensor,
        write_start: torch.Tensor,
    ) -> torch.Tensor:
        C = self.chunk_size
        M = self.max_seq_len
        B = self.kv_block_size
        num_heads = self.num_heads
        num_kv_heads = self.num_kv_heads
        n_rep = self.n_rep
        head_dim = self.head_dim
        half_dim = self.half_dim
        attn_dim = self.attn_dim
        scaling = self.scaling
        eps = self.rms_eps

        flat_pos = pos_ids.reshape(C).to(torch.long)
        cos = self.rope_cos_table.index_select(0, flat_pos).reshape(1, 1, C, head_dim)
        sin = self.rope_sin_table.index_select(0, flat_pos).reshape(1, 1, C, head_dim)

        s = write_start[0]
        e = s + C

        # Reconstruct per-block attention masks ONCE per stage from compact inputs using O(1)
        # slice_update (instead of a 64-slot loop that overflows CoreML 9.0's -14 graph limit at 32K):
        #   valid_key_mask:    [1, 1, 1, M] (64 KB FP16 @ 32K)
        #   intra_causal_mask: [1, 1, C, C] (512 KB FP16 @ C=512)
        # Total input mask buffer: 576 KB (>113x smaller than legacy 64 MiB [1, 1, C, M]).
        m_full = torch.zeros((1, 1, C, M), dtype=intra_causal_mask.dtype, device=intra_causal_mask.device)
        m_full[:, :, :, s:e] = intra_causal_mask
        m_blocks: list[torch.Tensor] = []
        for off in range(0, M, B):
            bm = torch.clamp(
                valid_key_mask[:, :, :, off : off + B] + m_full[:, :, :, off : off + B],
                min=MASK_NEG_INF,
            )
            m_blocks.append(torch.cat([bm] * n_rep, dim=2))  # [1, 1, n_rep * C, B]

        hidden_states = self.embed_tokens(primary_in) if self.include_embed else primary_in

        for local_i, layer in enumerate(self.layers):
            global_i = self.layer_start + local_i
            residual = hidden_states
            normed = _rms_norm(hidden_states, layer.input_layernorm.weight, eps)
            attn = layer.self_attn

            q = attn.q_proj(normed).reshape(1, C, num_heads, head_dim)
            q = _rms_norm(q, attn.q_norm.weight, eps).transpose(1, 2)
            k = attn.k_proj(normed).reshape(1, C, num_kv_heads, head_dim)
            k = _rms_norm(k, attn.k_norm.weight, eps).transpose(1, 2)
            v = attn.v_proj(normed).reshape(1, C, num_kv_heads, head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q, half_dim) * sin)
            k = (k * cos) + (_rotate_half(k, half_dim) * sin)

            k_buf = getattr(self, f"k_cache_{global_i}")
            v_buf = getattr(self, f"v_cache_{global_i}")
            k_buf[:, :, :, s:e] = k.transpose(2, 3)
            v_buf[:, :, s:e, :] = v

            # Pure 4D GQA grouped Q: zero KV cache duplication across max_seq_len!
            q_g = q.reshape(1, num_kv_heads, n_rep * C, head_dim) * scaling

            if M <= B:
                scores = torch.matmul(q_g, k_buf) + m_blocks[0]
                probs = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, v_buf)
            else:
                # FlashDecoding LSE-merge: ANE-native softmax + logsumexp + matmul, FP16 overflow-safe.
                outs: list[torch.Tensor] = []
                lses: list[torch.Tensor] = []
                for bi, off in enumerate(range(0, M, B)):
                    sb = torch.matmul(q_g, k_buf[:, :, :, off : off + B]) + m_blocks[bi]
                    pb = F.softmax(sb, dim=-1)
                    outs.append(torch.matmul(pb, v_buf[:, :, off : off + B, :]))
                    lses.append(torch.logsumexp(sb, dim=-1, keepdim=True))
                w = F.softmax(torch.cat(lses, dim=-1), dim=-1)
                acc = outs[0] * w[:, :, :, 0:1]
                for bi in range(1, len(outs)):
                    acc = acc + outs[bi] * w[:, :, :, bi : bi + 1]
                attn_out = acc

            attn_out = attn_out.reshape(1, num_heads, C, head_dim).transpose(1, 2).reshape(1, C, attn_dim)
            hidden_states = residual + attn.o_proj(attn_out)

            residual = hidden_states
            normed_mlp = _rms_norm(hidden_states, layer.post_attention_layernorm.weight, eps)
            mlp = layer.mlp
            mlp_prod = F.silu(mlp.gate_proj(normed_mlp)) * mlp.up_proj(normed_mlp)
            if self.mlp_down_scale != 1.0:
                mlp_out = mlp.down_proj(mlp_prod * (1.0 / self.mlp_down_scale)) * self.mlp_down_scale
            else:
                mlp_out = mlp.down_proj(mlp_prod)
            hidden_states = residual + mlp_out

        if self.include_norm:
            hidden_states = _rms_norm(hidden_states, self.norm.weight, eps)
            return hidden_states.to(torch.float32)
        return hidden_states


# Process-wide keepalive list to prevent CoreML 9.0 MLE5ExecutionStream resetAfterLingering:
# off-GIL dealloc race (_PyObject_Free SIGSEGV) on NumPy input/output buffers passed to predict().
_COREML_PREDICT_KEEPALIVE: list[Any] = []


def _run_pipeline_stream(
    stages: list[ct.models.MLModel],
    token_ids: np.ndarray,
    chunk_size: int,
    max_seq_len: int,
    measure: bool = False,
    log_every: int = 0,
) -> tuple[np.ndarray, list[float], list[list[float]]]:
    """Stream `token_ids` through pipeline stages with persistent per-stage `MLState`."""
    total_len = int(len(token_ids))
    if total_len % chunk_size != 0:
        raise ValueError(f"total_len={total_len} not divisible by chunk_size={chunk_size}")
    if total_len > max_seq_len:
        raise ValueError(f"total_len={total_len} exceeds max_seq_len={max_seq_len}")

    states = [m.make_state() for m in stages]
    num_chunks = total_len // chunk_size
    chunk_times_ms: list[float] = []
    stage_times_ms: list[list[float]] = [[] for _ in stages]
    last_hs = None

    intra_np = make_intra_causal_mask(chunk_size, dtype=np.float16)
    for c in range(num_chunks):
        off = c * chunk_size
        pos_np = np.arange(off, off + chunk_size, dtype=np.int32).reshape(1, chunk_size)
        vkm_np = make_valid_key_mask(off, chunk_size, max_seq_len, dtype=np.float16)
        ws_np = np.array([off], dtype=np.int32)
        ids_np = token_ids[off : off + chunk_size].reshape(1, chunk_size).astype(np.int32)

        t_chunk = time.perf_counter()
        cur = None
        for si, (model, st) in enumerate(zip(stages, states)):
            t_s = time.perf_counter()
            if si == 0:
                inp = {
                    "input_ids": ids_np,
                    "pos_ids": pos_np,
                    "valid_key_mask": vkm_np,
                    "intra_causal_mask": intra_np,
                    "write_start": ws_np,
                }
            else:
                inp = {
                    "hidden_states_in": cur,
                    "pos_ids": pos_np,
                    "valid_key_mask": vkm_np,
                    "intra_causal_mask": intra_np,
                    "write_start": ws_np,
                }
            _COREML_PREDICT_KEEPALIVE.append(inp)
            out = model.predict(inp, state=st)
            _COREML_PREDICT_KEEPALIVE.append(out)
            cur = np.asarray(out["hidden_states"])
            if measure:
                stage_times_ms[si].append((time.perf_counter() - t_s) * 1000.0)
        if measure:
            c_ms = (time.perf_counter() - t_chunk) * 1000.0
            chunk_times_ms.append(c_ms)
            if log_every and ((c + 1) % log_every == 0 or c == 0 or c + 1 == num_chunks):
                print(
                    f"    chunk {c+1:2d}/{num_chunks} (off={off:5d}): {c_ms:.1f} ms "
                    f"[{', '.join(f's{si}={stage_times_ms[si][-1]:.0f}' for si in range(len(stages)))}]",
                    flush=True,
                )
        last_hs = np.asarray(cur, dtype=np.float32)

    assert last_hs is not None
    del states
    return last_hs, chunk_times_ms, stage_times_ms


def _run_pytorch_ref_last_hidden_and_emb(
    base_model: nn.Module,
    token_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ids_t = torch.from_numpy(token_ids.astype(np.int64)).unsqueeze(0)
    attn_t = torch.ones_like(ids_t)
    with torch.no_grad():
        out = base_model(input_ids=ids_t, attention_mask=attn_t, use_cache=False, return_dict=True)
        hs = out.last_hidden_state[0].cpu().numpy().astype(np.float32)
    return hs, _l2_normalize(hs[-1])


def _aggregate_compute_plans(per_stage_plans: list[dict[str, Any]], per_stage_ops: list[dict[str, Counter[str]]]) -> dict[str, Any]:
    total_ops = sum(p["total_ops"] for p in per_stage_plans)
    ane_ops = sum(p["ane_ops"] for p in per_stage_plans)
    cpu_ops = sum(p["cpu_ops"] for p in per_stage_plans)
    gpu_ops = sum(p["gpu_ops"] for p in per_stage_plans)
    # Weighted cost average across stages (stages are balanced 7 layers each).
    ane_cost_pct = float(np.mean([p["ane_cost_pct"] for p in per_stage_plans])) if per_stage_plans else 0.0
    cpu_counter: Counter[str] = Counter()
    gpu_counter: Counter[str] = Counter()
    for bd in per_stage_ops:
        cpu_counter.update(bd["cpu"])
        gpu_counter.update(bd["gpu"])
    return {
        "total_ops": total_ops,
        "ane_ops": ane_ops,
        "cpu_ops": cpu_ops,
        "gpu_ops": gpu_ops,
        "ane_op_pct": round(100.0 * ane_ops / total_ops, 2) if total_ops > 0 else 0.0,
        "ane_cost_pct": round(ane_cost_pct, 2),
        "cpu_op_types": {str(k): int(v) for k, v in cpu_counter.most_common()},
        "gpu_op_types": {str(k): int(v) for k, v in gpu_counter.most_common()},
    }


def _build_stage_ranges(num_layers: int, num_stages: int) -> list[tuple[int, int]]:
    if num_layers % num_stages != 0:
        raise ValueError(f"num_layers ({num_layers}) must be divisible by num_stages ({num_stages})")
    step = num_layers // num_stages
    return [(i * step, (i + 1) * step) for i in range(num_stages)]


def convert_qwen3_stateful(
    out_dir: Path,
    max_seq_len: int,
    chunk_size: int,
    kv_block_size: int,
    num_stages: int,
    quantize: str,
    model_path: str | None,
    local_files_only: bool,
    verify_lengths: list[int],
    bench_full: bool,
    bench_chunks: int | None,
    revision: str | None = PINNED_REVISION,
    mlp_down_scale: float = 1.0,
) -> dict[str, Any]:
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.staging-{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = staging_dir / "tokenizer.json"
    manifest_path = staging_dir / "model_manifest.json"
    ref_check_path = staging_dir / "ref_check.json"

    kv_bytes = 28 * 2 * 8 * max_seq_len * 128 * 2
    stage_kv_bytes = kv_bytes // num_stages
    print(
        f"\n=== Converting Qwen3-Embedding-0.6B Stateful MLState ({num_stages}-Stage Pipeline) ===\n"
        f"  chunk_size={chunk_size}, max_seq_len={max_seq_len}, kv_block_size={kv_block_size}, "
        f"attn_mode=lse_merge, quantize={quantize}\n"
        f"  KV state: {kv_bytes / (1024**3):.3f} GiB total ({kv_bytes / (1000**3):.3f} GB) | "
        f"{stage_kv_bytes / (1024**3):.3f} GiB/stage ({56 // num_stages} FP16 tensors/stage)\n"
        f"  Target dir: {out_dir}",
        flush=True,
    )

    try:
        t_start = time.perf_counter()
        resolved_source = model_path or _find_cached_model_path() or HF_ID
        use_local = local_files_only or (Path(resolved_source).exists())
        base_model, tokenizer = _load_qwen3_fp32_sdpa(
            resolved_source, local_files_only=use_local, revision=revision
        )
        dim = int(base_model.config.hidden_size)
        num_layers = int(base_model.config.num_hidden_layers)
        stage_ranges = _build_stage_ranges(num_layers, num_stages)
        print(
            f"Loaded {resolved_source} in {time.perf_counter() - t_start:.2f}s "
            f"(layers={num_layers}, dim={dim}, stages={stage_ranges})",
            flush=True,
        )

        # Save tokenizer.json early.
        _save_tokenizer_json(tokenizer, tokenizer_path)
        print(f"Saved {tokenizer_path} ({os.path.getsize(tokenizer_path) / (1024*1024):.2f} MB)", flush=True)

        # Deterministic real text+code corpus covering full max_seq_len.
        corpus_ids = _build_real_text_and_code_corpus(tokenizer, max(max(verify_lengths), max_seq_len))
        print(f"Built real text+code corpus ({len(corpus_ids)} tokens).", flush=True)

        # Load/compute unmodified PyTorch FP32 references BEFORE exporting stages.
        REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        refs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for vlen in verify_lengths:
            if vlen <= max_seq_len:
                cache_file = REF_CACHE_DIR / f"qwen3_ref_{vlen}.npz"
                if cache_file.is_file():
                    data = np.load(cache_file)
                    ref_hs = data["hs"].astype(np.float32)
                    ref_emb = data["emb"].astype(np.float32)
                    print(f"  ref[{vlen} tok] loaded from cache (norm={np.linalg.norm(ref_hs[-1]):.3f})", flush=True)
                else:
                    t_ref = time.perf_counter()
                    ref_hs_full, ref_emb = _run_pytorch_ref_last_hidden_and_emb(base_model, corpus_ids[:vlen])
                    ref_hs = ref_hs_full[-chunk_size:]
                    np.savez(cache_file, hs=ref_hs, emb=ref_emb)
                    print(f"  ref[{vlen} tok] computed in {time.perf_counter() - t_ref:.2f}s", flush=True)
                refs[vlen] = (ref_hs, ref_emb)

        # Precompute shared RoPE cos/sin tables [max_seq_len, head_dim] once.
        all_pos = torch.arange(max_seq_len, dtype=torch.long).unsqueeze(0)
        dummy_x_rope = torch.zeros((1, max_seq_len, dim), dtype=torch.float32)
        with torch.no_grad():
            rope_cos, rope_sin = base_model.rotary_emb(dummy_x_rope, all_pos)
        rope_cos_table = rope_cos[0].to(torch.float32).contiguous()
        rope_sin_table = rope_sin[0].to(torch.float32).contiguous()

        # Quick PyTorch LSE-merge sanity check across 2 stages (only @ 1024 tok with kb=512).
        py_len = min(1024, max_seq_len)
        py_kb = chunk_size
        py_stages = [
            Qwen3StatefulStageWrapper(
                base_model, ls, le,
                include_embed=(si == 0),
                include_norm=(si == num_stages - 1),
                chunk_size=chunk_size,
                max_seq_len=py_len,
                kv_block_size=py_kb,
                rope_cos_table=rope_cos_table[:py_len],
                rope_sin_table=rope_sin_table[:py_len],
            ).eval()
            for si, (ls, le) in enumerate(stage_ranges)
        ]
        ref_py_hs, ref_py_emb = _run_pytorch_ref_last_hidden_and_emb(base_model, corpus_ids[:py_len])
        max_py_diff = 0.0
        last_py_emb = None
        with torch.no_grad():
            intra_t = torch.from_numpy(make_intra_causal_mask(chunk_size, dtype=np.float32))
            for c in range(py_len // chunk_size):
                off = c * chunk_size
                cur_t = torch.from_numpy(corpus_ids[off : off + chunk_size].astype(np.int64)).unsqueeze(0)
                pos_t = torch.arange(off, off + chunk_size, dtype=torch.long).unsqueeze(0)
                vkm_t = torch.from_numpy(make_valid_key_mask(off, chunk_size, py_len, dtype=np.float32))
                ws_t = torch.tensor([off], dtype=torch.int32)
                for st_mod in py_stages:
                    cur_t = st_mod(cur_t, pos_t, vkm_t, intra_t, ws_t)
                diff_c = float(np.max(np.abs(cur_t[0].numpy() - ref_py_hs[off : off + chunk_size])))
                max_py_diff = max(max_py_diff, diff_c)
                if c == (py_len // chunk_size) - 1:
                    last_py_emb = _l2_normalize(cur_t[0, -1].numpy())
        assert last_py_emb is not None
        py_cos = _cosine_similarity(ref_py_emb, last_py_emb)
        print(f"  [PyTorch {num_stages}-stage LSE-merge parity @ {py_len} tok] cos={py_cos:.6f}, max_hs_diff={max_py_diff:.3e}", flush=True)
        if py_cos < 0.99999 or max_py_diff > 1e-3:
            raise RuntimeError(f"PyTorch stage parity failed: cos={py_cos}, diff={max_py_diff}")
        del py_stages, ref_py_hs
        gc.collect()

        # Export each pipeline stage sequentially to keep peak RAM low on 16 GB M4.
        stage_files: list[str] = []
        stage_sizes_mb: dict[str, float] = {}
        dummy_ids = torch.randint(10, 1000, (1, chunk_size), dtype=torch.long)
        dummy_hs = torch.randn((1, chunk_size, dim), dtype=torch.float32) * 0.1
        dummy_pos = torch.arange(chunk_size, dtype=torch.long).unsqueeze(0)
        dummy_vkm = torch.from_numpy(make_valid_key_mask(0, chunk_size, max_seq_len, dtype=np.float32))
        dummy_intra = torch.from_numpy(make_intra_causal_mask(chunk_size, dtype=np.float32))
        dummy_ws = torch.tensor([0], dtype=torch.int32)

        for si, (ls, le) in enumerate(stage_ranges):
            t_st = time.perf_counter()
            is_first = si == 0
            is_last = si == num_stages - 1
            stage_name = f"stage_{si}.mlpackage"
            stage_path = staging_dir / stage_name
            print(f"\n--- Exporting {stage_name} (layers {ls}..{le-1}, embed={is_first}, norm={is_last}) ---", flush=True)

            st_mod = Qwen3StatefulStageWrapper(
                base_model, ls, le,
                include_embed=is_first,
                include_norm=is_last,
                chunk_size=chunk_size,
                max_seq_len=max_seq_len,
                kv_block_size=kv_block_size,
                rope_cos_table=rope_cos_table,
                rope_sin_table=rope_sin_table,
                mlp_down_scale=mlp_down_scale,
            ).eval()
            st_mod.reset_caches()
            state_specs = st_mod.state_specs()
            primary_dummy = dummy_ids if is_first else dummy_hs

            t_tr = time.perf_counter()
            with torch.no_grad():
                traced = torch.jit.trace(
                    st_mod, (primary_dummy, dummy_pos, dummy_vkm, dummy_intra, dummy_ws), strict=False
                ).eval()
            print(f"  [{stage_name}] traced in {time.perf_counter() - t_tr:.1f}s", flush=True)
            del st_mod
            gc.collect()

            primary_ct_in = (
                ct.TensorType(name="input_ids", shape=(1, chunk_size), dtype=np.int32)
                if is_first
                else ct.TensorType(name="hidden_states_in", shape=(1, chunk_size, dim), dtype=np.float16)
            )
            out_dtype = np.float32 if is_last else np.float16

            t_cv = time.perf_counter()
            mlmodel = ct.convert(
                traced,
                convert_to="mlprogram",
                inputs=[
                    primary_ct_in,
                    ct.TensorType(name="pos_ids", shape=(1, chunk_size), dtype=np.int32),
                    ct.TensorType(name="valid_key_mask", shape=(1, 1, 1, max_seq_len), dtype=np.float16),
                    ct.TensorType(name="intra_causal_mask", shape=(1, 1, chunk_size, chunk_size), dtype=np.float16),
                    ct.TensorType(name="write_start", shape=(1,), dtype=np.int32),
                ],
                outputs=[ct.TensorType(name="hidden_states", dtype=out_dtype)],
                states=state_specs,
                compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
            )
            del traced
            gc.collect()
            print(f"  [{stage_name}] ct.convert OK in {time.perf_counter() - t_cv:.1f}s", flush=True)

            if quantize == "int8":
                t_q = time.perf_counter()
                mlmodel = _apply_int8_skip_gather(mlmodel)
                print(f"  [{stage_name}] INT8 quantized (skip gather) in {time.perf_counter() - t_q:.1f}s", flush=True)

            mlmodel.save(str(stage_path))
            mb = _dir_size_mb(stage_path)
            del mlmodel
            gc.collect()
            stage_files.append(stage_name)
            stage_sizes_mb[stage_name] = mb
            print(f"  [{stage_name}] saved ({mb:.2f} MB) in {time.perf_counter() - t_st:.1f}s total", flush=True)

        # Free PyTorch model completely before compiling/loading 4 CoreML stages + 3.50 GiB KV state!
        del base_model, rope_cos_table, rope_sin_table, dummy_hs
        gc.collect()

        # Compile & load all stages on CPU_AND_NE and inspect MLComputePlan per stage.
        loaded_stages: list[ct.models.MLModel] = []
        per_stage_plans: list[dict[str, Any]] = []
        per_stage_ops: list[dict[str, Counter[str]]] = []
        compute_plans_by_stage: dict[str, Any] = {}

        print("\nCompiling & loading all stages on CPU_AND_NE...", flush=True)
        for si, sfile in enumerate(stage_files):
            t_ld = time.perf_counter()
            sp = staging_dir / sfile
            loaded = ct.models.MLModel(str(sp), compute_units=ct.ComputeUnit.CPU_AND_NE)
            compiled_path = loaded.get_compiled_model_path()
            plan_s, ops_s = _analyze_compute_plan(compiled_path, "main")
            loaded_stages.append(loaded)
            per_stage_plans.append(plan_s)
            per_stage_ops.append(ops_s)
            compute_plans_by_stage[sfile] = {
                **plan_s,
                "cpu_op_types": {str(k): int(v) for k, v in ops_s["cpu"].most_common()},
                "gpu_op_types": {str(k): int(v) for k, v in ops_s["gpu"].most_common()},
            }
            print(
                f"  [{sfile}] compiled in {time.perf_counter() - t_ld:.1f}s | "
                f"ANE={plan_s['ane_ops']}/{plan_s['total_ops']} ({plan_s['ane_op_pct']:.2f}% ops, "
                f"{plan_s['ane_cost_pct']:.2f}% cost) CPU={plan_s['cpu_ops']} GPU={plan_s['gpu_ops']}",
                flush=True,
            )

        agg_plan = _aggregate_compute_plans(per_stage_plans, per_stage_ops)
        print(
            f"  [AGGREGATE] ANE={agg_plan['ane_ops']}/{agg_plan['total_ops']} "
            f"({agg_plan['ane_op_pct']:.2f}% ops, {agg_plan['ane_cost_pct']:.2f}% cost) "
            f"CPU={agg_plan['cpu_ops']} GPU={agg_plan['gpu_ops']}",
            flush=True,
        )
        print(f"    CPU ops: {agg_plan['cpu_op_types']}", flush=True)
        if agg_plan["gpu_op_types"]:
            print(f"    GPU ops: {agg_plan['gpu_op_types']}", flush=True)

        # Multi-chunk numerical verification (2048 & 4096 real text+code tokens!)
        verification: dict[str, Any] = {}
        ref_records: list[dict[str, Any]] = []
        all_passed = True

        print("\nRunning multi-chunk MLState numerical verification vs unmodified PyTorch FP32:", flush=True)
        for vlen, (ref_hs, ref_emb) in refs.items():
            last_hs, chunk_ms, _ = _run_pipeline_stream(
                loaded_stages, corpus_ids[:vlen], chunk_size, max_seq_len, measure=True
            )
            pred_emb = _l2_normalize(last_hs[0, -1])
            cos = _cosine_similarity(ref_emb, pred_emb)
            max_diff = float(np.max(np.abs(ref_emb - pred_emb)))
            ref_chunk = ref_hs[-chunk_size:] if ref_hs.shape[0] > chunk_size else ref_hs
            hs_cos = _cosine_similarity(ref_chunk, last_hs[0])
            has_nan = bool(np.isnan(last_hs).any() or np.isinf(last_hs).any())
            passed = (not has_nan) and (cos >= COS_THRESHOLD)
            if not passed:
                all_passed = False
            med_ms = float(np.median(chunk_ms))
            tot_ms = float(np.sum(chunk_ms))
            verification[str(vlen)] = {
                "num_chunks": vlen // chunk_size,
                "cosine_sim": round(cos, 6),
                "last_chunk_hs_cosine_sim": round(hs_cos, 6),
                "max_abs_diff": round(max_diff, 6),
                "has_nan": has_nan,
                "median_chunk_ms": round(med_ms, 2),
                "total_ms": round(tot_ms, 2),
                "per_chunk_ms": [round(x, 2) for x in chunk_ms],
                "passed": passed,
            }
            ref_records.append(
                {
                    "seq_len": vlen,
                    "num_chunks": vlen // chunk_size,
                    "cosine_sim": round(cos, 6),
                    "last_chunk_hs_cosine_sim": round(hs_cos, 6),
                    "max_abs_diff": round(max_diff, 6),
                    "pytorch_fp32_output": [float(x) for x in ref_emb.reshape(-1)],
                    "coreml_output": [float(x) for x in pred_emb.reshape(-1)],
                }
            )
            print(
                f"  [{vlen:5d} tok, {vlen // chunk_size:2d} chunks] "
                f"emb_cos={cos:.6f} last_chunk_hs_cos={hs_cos:.6f} max_diff={max_diff:.6f} "
                f"med={med_ms:.1f}ms/chunk total={tot_ms:.1f}ms [{'PASS' if passed else 'FAIL'}]",
                flush=True,
            )

        # Full max_seq_len streaming latency benchmark
        latency_info: dict[str, Any] = {}
        if bench_full:
            n_chunks_total = max_seq_len // chunk_size
            run_chunks = bench_chunks if bench_chunks is not None else n_chunks_total
            run_tokens = run_chunks * chunk_size
            print(
                f"\nRunning full streaming latency benchmark ({run_chunks}/{n_chunks_total} chunks = {run_tokens} tokens)...",
                flush=True,
            )
            t_bench = time.perf_counter()
            last_hs, full_chunk_ms, stage_ms = _run_pipeline_stream(
                loaded_stages, corpus_ids[:run_tokens], chunk_size, max_seq_len,
                measure=True, log_every=8,
            )
            wall_s = time.perf_counter() - t_bench
            has_nan_full = bool(np.isnan(last_hs).any() or np.isinf(last_hs).any())
            med_ms = float(np.median(full_chunk_ms))
            mean_ms = float(np.mean(full_chunk_ms))
            p95_ms = float(np.percentile(full_chunk_ms, 95))
            est_full_s = (mean_ms * n_chunks_total) / 1000.0
            tok_per_s = run_tokens / wall_s if wall_s > 0 else 0.0
            latency_info = {
                "chunk_size": chunk_size,
                "bench_tokens": run_tokens,
                "bench_chunks": run_chunks,
                "total_chunks_for_max_seq": n_chunks_total,
                "median_chunk_ms": round(med_ms, 2),
                "mean_chunk_ms": round(mean_ms, 2),
                "p95_chunk_ms": round(p95_ms, 2),
                "min_chunk_ms": round(float(np.min(full_chunk_ms)), 2),
                "max_chunk_ms": round(float(np.max(full_chunk_ms)), 2),
                "per_stage_median_ms": {
                    stage_files[si]: round(float(np.median(stage_ms[si])), 2) for si in range(num_stages)
                },
                "wall_total_sec": round(wall_s, 3),
                "estimated_full_context_sec": round(est_full_s, 3),
                "prefill_tokens_per_sec": round(tok_per_s, 1),
                "has_nan": has_nan_full,
            }
            print(
                f"  Benchmark: med={med_ms:.1f} ms/chunk, mean={mean_ms:.1f} ms/chunk, p95={p95_ms:.1f} ms/chunk\n"
                f"  Total wall ({run_tokens} tok): {wall_s:.2f}s ({tok_per_s:.1f} tok/s), "
                f"est full {max_seq_len} tok: {est_full_s:.2f}s, nan={has_nan_full}",
                flush=True,
            )
            if has_nan_full:
                all_passed = False

        del loaded_stages
        gc.collect()

        total_disk_mb = round(sum(stage_sizes_mb.values()), 2)
        manifest: dict[str, Any] = {
            "name": out_dir.name,
            "hf_id": HF_ID,
            "revision": revision,
            "kind": "embedding",
            "pooling": "last_token_norm",
            "dim": dim,
            "max_length": max_seq_len,
            "stateful": True,
            "compact_mask": True,
            "valid_key_mask_input": "valid_key_mask",
            "intra_causal_mask_input": "intra_causal_mask",
            "stateful_chunk_size": chunk_size,
            "kv_block_size": kv_block_size,
            "attn_mode": "lse_merge",
            "pipeline_stages": num_stages,
            "stage_files": stage_files,
            "stage_layer_ranges": [list(r) for r in stage_ranges],
            "stage_sizes_mb": stage_sizes_mb,
            "normalize": True,
            "query_prefix": QUERY_PREFIX,
            "model_file": stage_files[0],
            "tokenizer_file": "tokenizer.json",
            "shape_mode": "stateful_chunked_pipelined",
            "inputs": {
                "input_ids": {"shape": [1, chunk_size], "dtype": "int32"},
                "pos_ids": {"shape": [1, chunk_size], "dtype": "int32"},
                "valid_key_mask": {"shape": [1, 1, 1, max_seq_len], "dtype": "float16"},
                "intra_causal_mask": {"shape": [1, 1, chunk_size, chunk_size], "dtype": "float16"},
                "write_start": {"shape": [1], "dtype": "int32"},
            },
            "outputs": {
                "hidden_states": {"shape": [1, chunk_size, dim], "dtype": "float32"},
            },
            "num_state_tensors": num_layers * 2,
            "state_tensors_per_stage": (num_layers * 2) // num_stages,
            "kv_cache_size_mb": round(kv_bytes / (1024 ** 2), 2),
            "kv_cache_per_stage_mb": round(stage_kv_bytes / (1024 ** 2), 2),
            "quantize": quantize,
            "mlp_down_scale": mlp_down_scale,
            "compute_plan": agg_plan,
            "compute_plans_by_stage": compute_plans_by_stage,
            "latency_ms": latency_info,
            "verification_summary": {
                k: {kk: vv for kk, vv in v.items() if kk != "per_chunk_ms"}
                for k, v in verification.items()
            },
            "disk_size_mb": total_disk_mb,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        ref_payload = {
            "name": out_dir.name,
            "hf_id": HF_ID,
            "stateful": True,
            "pipeline_stages": num_stages,
            "stage_files": stage_files,
            "chunk_size": chunk_size,
            "max_seq_len": max_seq_len,
            "kv_block_size": kv_block_size,
            "attn_mode": "lse_merge",
            "quantize": quantize,
            "verification": verification,
            "samples": ref_records,
        }
        ref_check_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")

        if agg_plan["gpu_ops"] != 0:
            raise RuntimeError(f"Expected gpu_ops == 0, got {agg_plan['gpu_ops']}")
        if not all_passed:
            raise RuntimeError(f"Verification failed: {json.dumps(manifest['verification_summary'], indent=2)}")

        backup_dir = None
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.backup-{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            out_dir.rename(backup_dir)
        staging_dir.rename(out_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)

        print(f"\nPromoted verified 32K stateful model -> {out_dir} ({total_disk_mb:.2f} MB across {num_stages} stages)", flush=True)
        return {"manifest": manifest, "verification": verification}
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Qwen/Qwen3-Embedding-0.6B to CoreML Stateful (MLState) Pipelined 32K Prefill."
    )
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--kv-block-size", type=int, default=4096)
    parser.add_argument("--num-stages", type=int, default=4)
    parser.add_argument("--quantize", choices=["int8", "none"], default="int8")
    parser.add_argument(
        "--mlp-down-scale",
        type=float,
        default=1.0,
        help="Exact-math pre-scale factor before MLP down_proj (divides input, multiplies output).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=PINNED_REVISION,
        help=f"Pinned HuggingFace commit SHA (default: {PINNED_REVISION})",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--verify-lengths", type=str, default="2048,4096")
    parser.add_argument("--skip-bench-full", action="store_true")
    parser.add_argument("--bench-chunks", type=int, default=None)
    args = parser.parse_args()

    verify_lengths = sorted({int(x.strip()) for x in args.verify_lengths.split(",") if x.strip()})
    convert_qwen3_stateful(
        out_dir=Path(args.out_dir).expanduser().resolve(),
        max_seq_len=args.max_seq_len,
        chunk_size=args.chunk_size,
        kv_block_size=args.kv_block_size,
        num_stages=args.num_stages,
        quantize=args.quantize,
        model_path=args.model_path,
        local_files_only=args.local_files_only,
        verify_lengths=verify_lengths,
        bench_full=not args.skip_bench_full,
        bench_chunks=args.bench_chunks,
        revision=args.revision,
        mlp_down_scale=args.mlp_down_scale,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
