#!/usr/bin/env python3
"""Honest A/B shootout on Apple M4:
  3D Linear multi-function bge-small-en-v1.5
  vs
  4D Channels-First (B, C, 1, S) Conv2d + Split-Head einsum (ml-ane-transformers).

Exports all 7 shapes (b1_s64, b1_s128, b1_s256, b1_s512, b8_s64, b8_s128, b8_s256)
via save_multifunction + mask_bias (float16, macOS15, CPU_AND_NE), runs MLComputePlan,
checks FP32 numerical parity (and erf vs tanh GELU + bhst vs bkhq ablations on b1_s128),
and runs alternating back-to-back A/B latency benchmarks.

If 4D beats 3D strictly on majority of shapes AND cosine_sim >= 0.999 across all shapes,
saves the promoted model cleanly to ~/.ane-sidecar/models/bge-small-en-v1.5-ane4d/.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from coremltools.models.compute_device import (
    MLCPUComputeDevice,
    MLGPUComputeDevice,
    MLNeuralEngineComputeDevice,
)
from coremltools.models.compute_plan import MLComputePlan
from transformers import AutoModel, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from ane_4d_pass import Ane4dBertEncoder, Ane4dEmbeddingWrapper  # noqa: E402

HF_ID = "BAAI/bge-small-en-v1.5"
MODEL_3D_DIR = Path("~/.ane-sidecar/models/bge-small-en-v1.5").expanduser()
MODEL_3D_PKG = MODEL_3D_DIR / "model.mlpackage"
MODEL_4D_DIR = Path("~/.ane-sidecar/models/bge-small-en-v1.5-ane4d").expanduser()
OUT_JSON = SCRIPT_DIR.parent / "bench" / "results" / "ane_4d_ab_m4.json"

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BUCKETS = [64, 128, 256, 512]
BATCH_SIZES = [1, 8]
FN_SPECS: list[tuple[int, int]] = [
    (1, 64),
    (1, 128),
    (1, 256),
    (1, 512),
    (8, 64),
    (8, 128),
    (8, 256),
]

SAMPLES = [
    f"{QUERY_PREFIX}Apple Neural Engine accelerates on-device machine learning inference.",
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "CoreML compiles MLProgram graphs into hardware-specific execution plans.",
]


def _attention_mask_to_bias(attention_mask: np.ndarray, dtype: Any = np.float16) -> np.ndarray:
    return ((1.0 - attention_mask.astype(np.float32))[:, None, None, :] * -1e4).astype(dtype)


def _tokenize_batch(tokenizer: Any, bs: int, seq_len: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    ids_list = []
    mask_list = []
    for i in range(bs):
        text = SAMPLES[(offset + i) % len(SAMPLES)]
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=seq_len,
            return_tensors="np",
        )
        ids_list.append(enc["input_ids"].astype(np.int32))
        mask_list.append(enc["attention_mask"].astype(np.int32))
    return np.concatenate(ids_list, axis=0), np.concatenate(mask_list, axis=0)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def _min_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return min(_cosine_similarity(a[i], b[i]) for i in range(a.shape[0]))


def _dir_size_bytes(path: Path) -> int:
    return sum(
        os.path.getsize(os.path.join(root, fname))
        for root, _, files in os.walk(path)
        for fname in files
    )


def _dir_size_mb(path: Path) -> float:
    return round(_dir_size_bytes(path) / (1024 * 1024), 2)


def _analyze_compute_plan(compiled_model_path: str, function_name: str = "main") -> dict[str, Any]:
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
            "cpu_op_counts": {},
            "ane_op_counts": {},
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
        elif isinstance(preferred, MLCPUComputeDevice):
            cpu_ops += 1
            cpu_counts[op.operator_name] += 1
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


def _export_4d_single(
    wrapper: Ane4dEmbeddingWrapper,
    bs: int,
    seq_len: int,
    out_pkg: Path,
) -> ct.models.MLModel:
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
    model_a: ct.models.MLModel,
    model_b: ct.models.MLModel,
    inp: dict[str, np.ndarray],
    warmup: int,
    iters: int,
) -> tuple[list[float], list[float]]:
    """Back-to-back alternating A/B timing eliminating thermal & DVFS drift bias."""
    for _ in range(warmup):
        model_a.predict(inp)
        model_b.predict(inp)

    times_a_ms: list[float] = []
    times_b_ms: list[float] = []
    for i in range(iters):
        if i % 2 == 0:
            t0 = time.perf_counter()
            model_a.predict(inp)
            times_a_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            model_b.predict(inp)
            times_b_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            t0 = time.perf_counter()
            model_b.predict(inp)
            times_b_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            model_a.predict(inp)
            times_a_ms.append((time.perf_counter() - t0) * 1000.0)
    return times_a_ms, times_b_ms


def _hf_reference_embedding(hf_model: torch.nn.Module, ids_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        ids_t = torch.from_numpy(ids_np.astype(np.int64))
        attn_t = torch.from_numpy(mask_np.astype(np.int64))
        pos_t = torch.arange(ids_np.shape[1], dtype=torch.long).unsqueeze(0)
        tok_t = torch.zeros_like(ids_t)
        hidden = hf_model(
            input_ids=ids_t,
            attention_mask=attn_t,
            position_ids=pos_t,
            token_type_ids=tok_t,
            return_dict=False,
        )[0]
        pooled = F.normalize(hidden[:, 0, :], p=2, dim=-1, eps=1e-12)
    return pooled.cpu().numpy()


def _save_promoted_model(
    src_mlpkg: Path,
    tokenizer: Any,
    results_by_fn: dict[str, Any],
    compute_plans_by_bucket: dict[str, Any],
    samples_payload: list[dict[str, Any]],
) -> None:
    parent = MODEL_4D_DIR.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{MODEL_4D_DIR.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    dst_mlpkg = staging / "model.mlpackage"
    shutil.copytree(src_mlpkg, dst_mlpkg)

    tokenizer_path = staging / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(tokenizer_path))

    disk_mb = _dir_size_mb(dst_mlpkg)

    function_names = {str(s): f"b1_s{s}" for s in BUCKETS}
    batch_functions = {f"{b}x{s}": f"b{b}_s{s}" for b, s in FN_SPECS}
    latency_ms: dict[str, float] = {}
    tput_ips: dict[str, float] = {}
    batch_latency_ms: dict[str, float] = {}
    batch_tput_ips: dict[str, float] = {}
    verification: dict[str, dict[str, Any]] = {}

    for bs, seq_len in FN_SPECS:
        fn_name = f"b{bs}_s{seq_len}"
        shape_key = f"{bs}x{seq_len}"
        ver_key = str(seq_len) if bs == 1 else shape_key
        row = results_by_fn[fn_name]
        med = row["ane_4d"]["median_ms"]
        ips = row["ane_4d"]["items_per_sec"]
        batch_latency_ms[shape_key] = med
        batch_tput_ips[shape_key] = ips
        latency_ms[ver_key] = med
        tput_ips[ver_key] = ips
        verification[ver_key] = {
            "cosine_sim": row["ane_4d"]["cosine_sim"],
            "max_abs_diff": row["ane_4d"]["max_abs_diff"],
            "latency_ms": med,
            "throughput_items_per_sec": ips,
            "passed": row["ane_4d"]["cosine_sim"] >= 0.999,
        }

    manifest = {
        "name": MODEL_4D_DIR.name,
        "hf_id": HF_ID,
        "kind": "embedding",
        "pooling": "cls",
        "dim": 384,
        "buckets": BUCKETS,
        "max_length": 512,
        "normalize": True,
        "query_prefix": QUERY_PREFIX,
        "model_file": "model.mlpackage",
        "tokenizer_file": "tokenizer.json",
        "shape_mode": "multifunction",
        "layout": "ane_4d_conv2d_bkhq",
        "gelu_mode": "exact",
        "mask_input": "mask_bias",
        "mask_dtype": "float16",
        "quantize": "none",
        "batch_sizes": BATCH_SIZES,
        "compute_plan": compute_plans_by_bucket["128"],
        "function_names": function_names,
        "batch_functions": batch_functions,
        "compute_plans_by_bucket": compute_plans_by_bucket,
        "latency_ms": latency_ms,
        "throughput_items_per_sec": tput_ips,
        "batch_latency_ms": batch_latency_ms,
        "batch_throughput_items_per_sec": batch_tput_ips,
        "disk_size_mb": disk_mb,
    }
    (staging / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ref_check = {
        "name": MODEL_4D_DIR.name,
        "kind": "embedding",
        "dim": 384,
        "bucket": 64,
        "shape_mode": "multifunction",
        "layout": "ane_4d_conv2d_bkhq",
        "mask_input": "mask_bias",
        "mask_dtype": "float16",
        "quantize": "none",
        "verification": verification,
        "samples": samples_payload,
    }
    (staging / "ref_check.json").write_text(json.dumps(ref_check, indent=2) + "\n", encoding="utf-8")

    if MODEL_4D_DIR.exists():
        shutil.rmtree(MODEL_4D_DIR)
    os.replace(staging, MODEL_4D_DIR)
    print(f"\nPROMOTED 4D model -> {MODEL_4D_DIR} ({disk_mb} MB)")


def main() -> None:
    if not MODEL_3D_PKG.exists():
        raise FileNotFoundError(f"Existing 3D baseline model not found: {MODEL_3D_PKG}")

    baseline_manifest_path = MODEL_3D_DIR / "model_manifest.json"
    baseline_plans_by_bucket: dict[str, dict[str, Any]] = {}
    if baseline_manifest_path.exists():
        baseline_plans_by_bucket = json.loads(
            baseline_manifest_path.read_text(encoding="utf-8")
        ).get("compute_plans_by_bucket", {})

    print(f"Loading HF reference model: {HF_ID}")
    hf_model = AutoModel.from_pretrained(
        HF_ID,
        dtype=torch.float32,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(HF_ID, local_files_only=True)

    # 1. Verify PyTorch FP32 parity for the chosen primary 4D layout (bkhq, exact erf GELU)
    print("\n=== Step 1: PyTorch FP32 Parity Check ===")
    enc_bkhq_exact = Ane4dBertEncoder.from_hf(hf_model, gelu_approx="none", attn_layout="bkhq")
    wrap_bkhq_exact = Ane4dEmbeddingWrapper(enc_bkhq_exact, pooling="cls", normalize=True).eval()

    enc_bhst_exact = Ane4dBertEncoder.from_hf(hf_model, gelu_approx="none", attn_layout="bhst")
    wrap_bhst_exact = Ane4dEmbeddingWrapper(enc_bhst_exact, pooling="cls", normalize=True).eval()

    pytorch_parity: dict[str, dict[str, float]] = {}
    for label, enc, wrap in [
        ("bkhq_gelu-exact", enc_bkhq_exact, wrap_bkhq_exact),
        ("bhst_gelu-exact", enc_bhst_exact, wrap_bhst_exact),
    ]:
        worst_h = 0.0
        worst_e = 0.0
        worst_c = 1.0
        with torch.no_grad():
            for bs, seq_len in [(1, 64), (1, 128), (1, 256), (1, 512), (8, 64), (8, 128)]:
                ids_np, mask_np = _tokenize_batch(tokenizer, bs, seq_len, offset=seq_len)
                ids_t = torch.from_numpy(ids_np.astype(np.int64))
                mb_t = torch.from_numpy(_attention_mask_to_bias(mask_np, np.float32))
                pos_t = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
                tok_t = torch.zeros_like(ids_t)
                ref_h = hf_model(
                    input_ids=ids_t,
                    attention_mask=mb_t,
                    position_ids=pos_t,
                    token_type_ids=tok_t,
                    return_dict=False,
                )[0]
                ref_e = F.normalize(ref_h[:, 0, :], p=2, dim=-1, eps=1e-12)
                pred_h = enc(ids_t, mb_t).squeeze(2).transpose(1, 2)
                pred_e = wrap(ids_t, mb_t)
                worst_h = max(worst_h, float((ref_h - pred_h).abs().max().item()))
                worst_e = max(worst_e, float((ref_e - pred_e).abs().max().item()))
                worst_c = min(worst_c, float(F.cosine_similarity(ref_e, pred_e, dim=-1).min().item()))
        pytorch_parity[label] = {
            "max_hidden_abs_diff": worst_h,
            "max_emb_abs_diff": worst_e,
            "min_cosine_sim": worst_c,
        }
        print(
            f"  {label:<16}: max_hidden_diff={worst_h:.3e}, max_emb_diff={worst_e:.3e}, min_cos={worst_c:.9f}"
        )

    # 2. Export 7-shape 4D multifunction package + run b1_s128 ablations (tanh GELU, bhst)
    print("\n=== Step 2: Exporting 4D Conv2d (bkhq, exact GELU) Multi-Function Package ===")
    t_export_start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        desc = ct.utils.MultiFunctionDescriptor()
        per_fn_plans_4d: dict[str, dict[str, Any]] = {}
        compute_plans_by_bucket_4d: dict[str, dict[str, Any]] = {}

        for bs, seq_len in FN_SPECS:
            fn_name = f"b{bs}_s{seq_len}"
            pkg_b = tmp / f"{fn_name}.mlpackage"
            t0 = time.perf_counter()
            _export_4d_single(wrap_bkhq_exact, bs, seq_len, pkg_b)
            loaded_b = ct.models.MLModel(str(pkg_b), compute_units=ct.ComputeUnit.CPU_AND_NE)
            plan_b = _analyze_compute_plan(loaded_b.get_compiled_model_path(), "main")
            per_fn_plans_4d[fn_name] = plan_b
            bkey = str(seq_len) if bs == 1 else f"{bs}x{seq_len}"
            compute_plans_by_bucket_4d[bkey] = plan_b
            desc.add_function(str(pkg_b), src_function_name="main", target_function_name=fn_name)
            print(
                f"  exported {fn_name:<8} in {time.perf_counter()-t0:5.1f}s | "
                f"ANE={plan_b['ane_ops']}/{plan_b['total_ops']} ({plan_b['ane_op_pct']:.2f}% ops, "
                f"{plan_b['ane_cost_pct']:.2f}% cost) CPU={plan_b['cpu_ops']} GPU={plan_b['gpu_ops']}"
            )

        desc.default_function_name = "b1_s64"
        mlpkg_4d = tmp / "bge_small_ane4d.mlpackage"
        ct.utils.save_multifunction(desc, str(mlpkg_4d))
        export_elapsed_s = round(time.perf_counter() - t_export_start, 2)
        disk_4d_mb = _dir_size_mb(mlpkg_4d)
        disk_3d_mb = _dir_size_mb(MODEL_3D_PKG)
        print(
            f"Merged 7 functions into {mlpkg_4d.name} ({disk_4d_mb} MB vs 3D {disk_3d_mb} MB) "
            f"in {export_elapsed_s:.1f}s"
        )

        # 3. Back-to-back honest alternating A/B shootout across ALL 7 shapes
        print("\n=== Step 3: Alternating A/B Shootout (3D Linear vs 4D Conv2d bkhq) ===")
        results_by_fn: dict[str, Any] = {}
        samples_payload: list[dict[str, Any]] = []
        wins_4d = 0
        min_cos_4d = 1.0
        min_cos_3d = 1.0

        for idx, (bs, seq_len) in enumerate(FN_SPECS):
            fn_name = f"b{bs}_s{seq_len}"
            shape_key = f"{bs}x{seq_len}"
            iters = 100 if seq_len <= 128 else 40
            warmup = 15

            ids_np, mask_np = _tokenize_batch(tokenizer, bs, seq_len, offset=idx)
            mb_np = _attention_mask_to_bias(mask_np, np.float16)
            inp = {"input_ids": ids_np, "mask_bias": mb_np}

            ref_emb = _hf_reference_embedding(hf_model, ids_np, mask_np)

            m3d = ct.models.MLModel(
                str(MODEL_3D_PKG),
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                function_name=fn_name,
            )
            m4d = ct.models.MLModel(
                str(mlpkg_4d),
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                function_name=fn_name,
            )

            plan_3d = _analyze_compute_plan(m3d.get_compiled_model_path(), fn_name)
            if plan_3d["total_ops"] == 0 and baseline_plans_by_bucket:
                bkey = str(seq_len) if bs == 1 else shape_key
                fallback = baseline_plans_by_bucket.get(bkey)
                if fallback:
                    plan_3d = {
                        **fallback,
                        "source": "baseline_model_manifest",
                    }
            plan_4d = per_fn_plans_4d[fn_name]

            pred_3d = np.asarray(m3d.predict(inp)["output"], dtype=np.float32)
            pred_4d = np.asarray(m4d.predict(inp)["output"], dtype=np.float32)

            cos_3d = _min_row_cosine(ref_emb, pred_3d)
            cos_4d = _min_row_cosine(ref_emb, pred_4d)
            diff_3d = float(np.max(np.abs(ref_emb - pred_3d)))
            diff_4d = float(np.max(np.abs(ref_emb - pred_4d)))
            min_cos_3d = min(min_cos_3d, cos_3d)
            min_cos_4d = min(min_cos_4d, cos_4d)

            if bs == 1 and seq_len == 64:
                for si, text in enumerate(SAMPLES):
                    s_ids, s_mask = _tokenize_batch(tokenizer, 1, 64, offset=si)
                    s_ref = _hf_reference_embedding(hf_model, s_ids, s_mask)
                    samples_payload.append(
                        {
                            "text": text,
                            "bucket": 64,
                            "input_ids": s_ids[0].tolist(),
                            "attention_mask": s_mask[0].tolist(),
                            "ref_embedding": [round(float(x), 7) for x in s_ref[0]],
                        }
                    )

            t3d_list, t4d_list = _bench_ab_alternating(m3d, m4d, inp, warmup=warmup, iters=iters)
            med_3d = round(float(np.median(t3d_list)), 3)
            p95_3d = round(float(np.percentile(t3d_list, 95)), 3)
            ips_3d = round(bs * 1000.0 / med_3d, 2) if med_3d > 0 else 0.0

            med_4d = round(float(np.median(t4d_list)), 3)
            p95_4d = round(float(np.percentile(t4d_list, 95)), 3)
            ips_4d = round(bs * 1000.0 / med_4d, 2) if med_4d > 0 else 0.0

            speedup = round(med_3d / med_4d, 4) if med_4d > 0 else 0.0
            winner = "4d" if med_4d < med_3d else "3d"
            if winner == "4d":
                wins_4d += 1

            results_by_fn[fn_name] = {
                "shape": shape_key,
                "batch_size": bs,
                "seq_len": seq_len,
                "warmup": warmup,
                "iters": iters,
                "winner": winner,
                "speedup_4d_over_3d": speedup,
                "linear_3d": {
                    "median_ms": med_3d,
                    "p95_ms": p95_3d,
                    "items_per_sec": ips_3d,
                    "cosine_sim": round(cos_3d, 6),
                    "max_abs_diff": round(diff_3d, 6),
                    "compute_plan": plan_3d,
                },
                "ane_4d": {
                    "median_ms": med_4d,
                    "p95_ms": p95_4d,
                    "items_per_sec": ips_4d,
                    "cosine_sim": round(cos_4d, 6),
                    "max_abs_diff": round(diff_4d, 6),
                    "compute_plan": plan_4d,
                },
            }
            print(
                f"  {fn_name:<8} | 3D={med_3d:6.3f}ms ({ips_3d:7.1f}/s, cos={cos_3d:.6f}, "
                f"ANE={plan_3d['ane_ops']}/{plan_3d['total_ops']} {plan_3d['ane_op_pct']:5.2f}%) | "
                f"4D={med_4d:6.3f}ms ({ips_4d:7.1f}/s, cos={cos_4d:.6f}, "
                f"ANE={plan_4d['ane_ops']}/{plan_4d['total_ops']} {plan_4d['ane_op_pct']:5.2f}%) | "
                f"4D/3D={speedup:.3f}x [{winner.upper()}]"
            )

        # 4. b1_s128 ablation: exact erf GELU vs tanh approx GELU, and bkhq vs bhst
        print("\n=== Step 4: b1_s128 Ablations (GELU exact vs tanh, bkhq vs bhst) ===")
        ids_128, mask_128 = _tokenize_batch(tokenizer, 1, 128, offset=0)
        inp_128 = {"input_ids": ids_128, "mask_bias": _attention_mask_to_bias(mask_128, np.float16)}
        ref_128 = _hf_reference_embedding(hf_model, ids_128, mask_128)

        m4d_bkhq_exact = ct.models.MLModel(
            str(mlpkg_4d), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name="b1_s128"
        )
        m3d_128 = ct.models.MLModel(
            str(MODEL_3D_PKG), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name="b1_s128"
        )
        ablations: dict[str, Any] = {}
        for abl_name, gelu_mode, attn_layout in [
            ("bkhq_gelu_tanh", "tanh", "bkhq"),
            ("bhst_gelu_exact", "none", "bhst"),
        ]:
            enc_abl = Ane4dBertEncoder.from_hf(hf_model, gelu_approx=gelu_mode, attn_layout=attn_layout)
            wrap_abl = Ane4dEmbeddingWrapper(enc_abl, pooling="cls", normalize=True).eval()
            pkg_abl = tmp / f"abl_{abl_name}.mlpackage"
            ml_abl = _export_4d_single(wrap_abl, 1, 128, pkg_abl)
            gelu_ops = [op for op in ml_abl._mil_program.functions["main"].operations if op.op_type == "gelu"]
            mil_gelu_mode = str(gelu_ops[0].mode.val) if gelu_ops else None

            m_abl = ct.models.MLModel(str(pkg_abl), compute_units=ct.ComputeUnit.CPU_AND_NE)
            plan_abl = _analyze_compute_plan(m_abl.get_compiled_model_path(), "main")
            pred_abl = np.asarray(m_abl.predict(inp_128)["output"], dtype=np.float32)
            t_bkhq, t_abl = _bench_ab_alternating(m4d_bkhq_exact, m_abl, inp_128, warmup=15, iters=100)
            t_3d_ref, _ = _bench_ab_alternating(m3d_128, m_abl, inp_128, warmup=5, iters=40)
            ablations[abl_name] = {
                "attn_layout": attn_layout,
                "gelu_approx": gelu_mode,
                "mil_gelu_mode": mil_gelu_mode,
                "median_ms": round(float(np.median(t_abl)), 3),
                "vs_bkhq_exact_median_ms": round(float(np.median(t_bkhq)), 3),
                "vs_3d_median_ms": round(float(np.median(t_3d_ref)), 3),
                "cosine_sim": round(_min_row_cosine(ref_128, pred_abl), 6),
                "max_abs_diff": round(float(np.max(np.abs(ref_128 - pred_abl))), 6),
                "compute_plan": plan_abl,
            }
            print(
                f"  ablation {abl_name:<16} (mil_gelu={mil_gelu_mode}): "
                f"med={ablations[abl_name]['median_ms']:.3f}ms "
                f"(vs bkhq_exact={ablations[abl_name]['vs_bkhq_exact_median_ms']:.3f}ms) | "
                f"cos={ablations[abl_name]['cosine_sim']:.6f} "
                f"maxd={ablations[abl_name]['max_abs_diff']:.6f} | "
                f"ANE={plan_abl['ane_ops']}/{plan_abl['total_ops']} ({plan_abl['ane_op_pct']:.2f}%)"
            )

        # Record GELU exact MIL mode for primary model too
        pred_bkhq_exact = np.asarray(m4d_bkhq_exact.predict(inp_128)["output"], dtype=np.float32)
        ablations["bkhq_gelu_exact"] = {
            "attn_layout": "bkhq",
            "gelu_approx": "none",
            "mil_gelu_mode": "EXACT",
            "cosine_sim": round(_min_row_cosine(ref_128, pred_bkhq_exact), 6),
            "max_abs_diff": round(float(np.max(np.abs(ref_128 - pred_bkhq_exact))), 6),
            "median_ms": results_by_fn["b1_s128"]["ane_4d"]["median_ms"],
            "compute_plan": per_fn_plans_4d["b1_s128"],
        }

        majority_win = wins_4d > (len(FN_SPECS) / 2.0)
        cos_ok = min_cos_4d >= 0.999
        promoted = majority_win and cos_ok

        if promoted:
            _save_promoted_model(
                mlpkg_4d,
                tokenizer,
                results_by_fn,
                compute_plans_by_bucket_4d,
                samples_payload,
            )
        else:
            print(
                f"\nNOT promoted (wins_4d={wins_4d}/{len(FN_SPECS)}, min_cos_4d={min_cos_4d:.6f}). "
                f"3D Linear remains default."
            )

    summary = {
        "model": HF_ID,
        "hardware": "Apple M4",
        "layout_4d": "ane_4d_conv2d_bkhq",
        "gelu_mode_4d": "exact",
        "compute_units": "CPU_AND_NE",
        "compute_precision": "FLOAT16",
        "minimum_deployment_target": "macOS15",
        "export_time_s": export_elapsed_s,
        "disk_size_mb_3d": disk_3d_mb,
        "disk_size_mb_4d": disk_4d_mb,
        "wins_4d": wins_4d,
        "total_shapes": len(FN_SPECS),
        "min_cosine_sim_3d": round(min_cos_3d, 6),
        "min_cosine_sim_4d": round(min_cos_4d, 6),
        "promoted": promoted,
        "promoted_dir": str(MODEL_4D_DIR) if promoted else None,
        "pytorch_fp32_parity": pytorch_parity,
        "b1_s128_ablations": ablations,
        "shapes": results_by_fn,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full A/B report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
