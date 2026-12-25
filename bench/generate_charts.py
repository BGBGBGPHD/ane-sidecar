#!/usr/bin/env python3
"""Generate publication-grade 3-panel dark-theme SVG chart from real M4 benchmark JSON.

Reads `bench/results/m4_benchmark.json` (supports both v0.2 schema with
GPU power watts / optimization ladder / optional INT8 & multilingual models,
and legacy v0.1 schema gracefully) and writes `assets/benchmark-m4.svg` (1280x680).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "bench" / "results" / "m4_benchmark.json"
OUT_SVG = ROOT / "assets" / "benchmark-m4.svg"

WIDTH = 1280
HEIGHT = 680

SHORT_MODEL_NAMES = {
    "bge-small-en-v1.5": "bge-small FP16",
    "bge-small-en-v1.5-int8": "bge-small INT8",
    "ms-marco-minilm-l6": "ms-marco-MiniLM",
    "paraphrase-multilingual-minilm": "multilingual-MiniLM",
}


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def fmt_watts(w: float | None) -> str:
    if w is None:
        return "n/a"
    if w < 0.1:
        return f"{w:.3f} W"
    if w < 10.0:
        return f"{w:.2f} W"
    return f"{w:.1f} W"


def fmt_ratio(ratio: float) -> str:
    if ratio >= 10.0:
        return f"{ratio:.0f}×"
    return f"{ratio:.1f}×"


def fmt_delta(slowdown_pct: float) -> str:
    # slowdown_pct > 0 means slower than baseline (negative delta).
    if abs(slowdown_pct) < 0.05:
        return "0.0%"
    return f"-{slowdown_pct:.1f}%" if slowdown_pct > 0 else f"+{abs(slowdown_pct):.1f}%"


def find_b1_by_target(data: dict[str, Any], model: str = "bge-small-en-v1.5") -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    cmp_rows = data.get("compute_unit_comparison", {}).get(model, [])
    for r in cmp_rows:
        tgt = r.get("compute_target")
        if tgt:
            result[tgt] = r
    if not result:
        for r in data.get("optimization_ladder", {}).get("entries", []):
            if r.get("batch_size", 1) == 1 and r.get("workers", 1) == 1:
                tgt = r.get("compute_target")
                if tgt:
                    result[tgt] = r
    return result


def get_ladder_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    ladder = data.get("optimization_ladder", {})
    entries = ladder.get("entries")
    if isinstance(entries, list) and entries:
        return entries

    # Legacy v0.1 fallback: GPU -> CPU -> ANE from compute_unit_comparison.
    by_tgt = find_b1_by_target(data, "bge-small-en-v1.5")
    fallback: list[dict[str, Any]] = []
    for tgt, short_label, label in [
        ("cpu_and_gpu", "GPU b=1", "GPU (b=1, w=1)"),
        ("cpu_only", "CPU b=1", "CPU (b=1, w=1)"),
        ("cpu_and_neural_engine", "ANE b=1", "ANE (b=1, w=1)"),
    ]:
        if tgt in by_tgt:
            item = dict(by_tgt[tgt])
            item["label"] = label
            item["short_label"] = short_label
            item["batch_size"] = 1
            item["workers"] = 1
            fallback.append(item)
    return fallback


def build_power_panel(data: dict[str, Any]) -> str:
    """Panel 1: Real GPU Power (Watts, zero-sudo IOReport) vertical bar chart."""
    bge_b1 = find_b1_by_target(data, "bge-small-en-v1.5")
    ane = bge_b1.get("cpu_and_neural_engine", {})
    gpu = bge_b1.get("cpu_and_gpu", {})
    cpu = bge_b1.get("cpu_only", {})

    # Optional INT8 b=1 power reading.
    int8_b1: dict[str, Any] | None = None
    fp16_int8 = data.get("fp16_vs_int8") or {}
    if fp16_int8.get("available"):
        for c in fp16_int8.get("comparisons", []):
            if c.get("batch_size") == 1 and c.get("workers") == 1 and c.get("int8"):
                int8_b1 = c["int8"]
                break

    use_watts = (
        isinstance(ane.get("gpu_power_watts"), (int, float))
        and isinstance(gpu.get("gpu_power_watts"), (int, float))
        and isinstance(cpu.get("gpu_power_watts"), (int, float))
    )

    if use_watts:
        metric_title = "1. Real GPU Power"
        metric_sub = "Zero-sudo IOReport · bge-small (seq=128, b=1)"
        ane_val = float(ane["gpu_power_watts"])
        gpu_val = float(gpu["gpu_power_watts"])
        cpu_val = float(cpu["gpu_power_watts"])
        bars: list[tuple[str, str, float, str, str, str]] = [
            ("ANE", "FP16", ane_val, fmt_watts(ane_val), "url(#aneVert)", "#6ee7b7"),
        ]
        if int8_b1 and isinstance(int8_b1.get("gpu_power_watts"), (int, float)):
            iv = float(int8_b1["gpu_power_watts"])
            bars.append(("ANE", "INT8", iv, fmt_watts(iv), "url(#tealVert)", "#5eead4"))
        bars.extend(
            [
                ("CPU", "Only", cpu_val, fmt_watts(cpu_val), "url(#cpuVert)", "#cbd5e1"),
                ("GPU", "Metal", gpu_val, fmt_watts(gpu_val), "url(#gpuVert)", "#fca5a5"),
            ]
        )
        if ane_val > 0 and gpu_val > ane_val:
            ratio = gpu_val / ane_val
            badge_main = f"{fmt_ratio(ratio)} lower GPU power"
            badge_sub = f"ANE {fmt_watts(ane_val)} vs GPU {fmt_watts(gpu_val)} (lower is better)"
        elif ane_val <= 0.0 and gpu_val > 0.0:
            badge_main = "Near-0 W GPU draw on ANE"
            badge_sub = f"ANE {fmt_watts(ane_val)} vs GPU {fmt_watts(gpu_val)}"
        else:
            badge_main = f"ANE {fmt_watts(ane_val)} · GPU {fmt_watts(gpu_val)}"
            badge_sub = "Direct IOReport GPU energy telemetry"
        badge_fill = "#064e3b"
        badge_stroke = "#10b981"
        badge_color = "#6ee7b7"
    else:
        # Graceful fallback for legacy v0.1 JSON without IOReport watts.
        metric_title = "1. GPU Utilization"
        metric_sub = "IOAccelerator util % · bge-small (seq=128, b=1)"
        ane_val = float(ane.get("avg_gpu_util_pct") or 0.0)
        gpu_val = float(gpu.get("avg_gpu_util_pct") or 0.0)
        cpu_val = float(cpu.get("avg_gpu_util_pct") or 0.0)
        bars = [
            ("ANE", "FP16", ane_val, f"{ane_val:.1f}%", "url(#aneVert)", "#6ee7b7"),
            ("CPU", "Only", cpu_val, f"{cpu_val:.1f}%", "url(#cpuVert)", "#cbd5e1"),
            ("GPU", "Metal", gpu_val, f"{gpu_val:.1f}%", "url(#gpuVert)", "#fca5a5"),
        ]
        if ane_val > 0 and gpu_val > ane_val:
            badge_main = f"{gpu_val / ane_val:.1f}× lower GPU util"
        else:
            badge_main = f"ANE {ane_val:.1f}% vs GPU {gpu_val:.1f}%"
        badge_sub = "avg IOAccelerator Device Utilization % (lower is better)"
        badge_fill = "#064e3b"
        badge_stroke = "#10b981"
        badge_color = "#6ee7b7"

    max_val = max((b[2] for b in bars), default=1.0)
    if max_val <= 0:
        max_val = 1.0

    # Vertical column layout inside x=58..360 (w=302).
    baseline_y = 450.0
    max_bar_h = 172.0
    n_bars = len(bars)
    col_w = 50.0 if n_bars == 4 else 62.0
    gap = 18.0 if n_bars == 4 else 28.0
    total_w = n_bars * col_w + (n_bars - 1) * gap
    start_x = 58.0 + (302.0 - total_w) / 2.0

    parts = [
        f'  <!-- PANEL 1: Real GPU Power -->',
        f'  <rect x="36" y="110" width="346" height="488" rx="14" fill="#111827" stroke="#1f2937" stroke-width="1"/>',
        f'  <text x="58" y="142" fill="#f8fafc" font-size="16" font-weight="700">{esc(metric_title)}</text>',
        f'  <text x="58" y="161" fill="#94a3b8" font-size="11.5">{esc(metric_sub)}</text>',
        f'  <rect x="58" y="177" width="302" height="58" rx="10" fill="{badge_fill}" fill-opacity="0.5" stroke="{badge_stroke}" stroke-width="1"/>',
        f'  <text x="209" y="203" text-anchor="middle" fill="{badge_color}" font-size="18" font-weight="800" letter-spacing="-0.3">{esc(badge_main)}</text>',
        f'  <text x="209" y="222" text-anchor="middle" fill="#a7f3d0" font-size="10.5">{esc(badge_sub)}</text>',
        # Subtle chart gridlines
        f'  <line x1="64" y1="{baseline_y - max_bar_h:.1f}" x2="354" y2="{baseline_y - max_bar_h:.1f}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>',
        f'  <line x1="64" y1="{baseline_y - max_bar_h * 0.5:.1f}" x2="354" y2="{baseline_y - max_bar_h * 0.5:.1f}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>',
        f'  <line x1="64" y1="{baseline_y:.1f}" x2="354" y2="{baseline_y:.1f}" stroke="#334155" stroke-width="1.2"/>',
    ]

    for i, (lbl1, lbl2, val, val_str, fill_ref, text_col) in enumerate(bars):
        x = start_x + i * (col_w + gap)
        cx = x + col_w / 2.0
        h = max(6.0, (val / max_val) * max_bar_h) if val > 0 else 4.0
        y = baseline_y - h
        parts.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{col_w:.1f}" height="{h:.1f}" rx="5" fill="{fill_ref}"/>'
        )
        parts.append(
            f'  <text x="{cx:.1f}" y="{y - 8:.1f}" text-anchor="middle" fill="{text_col}" font-size="11.5" font-weight="700">{esc(val_str)}</text>'
        )
        parts.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 18:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11.5" font-weight="700">{esc(lbl1)}</text>'
        )
        parts.append(
            f'  <text x="{cx:.1f}" y="{baseline_y + 32:.1f}" text-anchor="middle" fill="#64748b" font-size="10">{esc(lbl2)}</text>'
        )

    # Bottom insight card: FP16 vs INT8 if available, else compute latency/util note.
    if fp16_int8.get("available"):
        fp16_mb = float(fp16_int8.get("fp16_size_mb") or 0.0)
        int8_mb = float(fp16_int8.get("int8_size_mb") or 0.0)
        red_pct = float(fp16_int8.get("size_reduction_pct") or 0.0)
        b8_note = "W8A16 weight compression on ANE"
        for c in fp16_int8.get("comparisons", []):
            if c.get("batch_size") == 8 and c.get("workers") == 1:
                fp_t = (c.get("fp16") or {}).get("throughput_per_sec")
                in_t = (c.get("int8") or {}).get("throughput_per_sec")
                if isinstance(fp_t, (int, float)) and isinstance(in_t, (int, float)):
                    b8_note = f"b=8 ANE: FP16 {fp_t:,.0f}/s · INT8 {in_t:,.0f}/s"
                break
        card_title = "FP16 vs W8A16 INT8 Artifact"
        card_line1 = f"{fp16_mb:.1f} MB → {int8_mb:.1f} MB ({red_pct:.0f}% smaller)"
        card_line2 = b8_note
    else:
        ane_ms = ane.get("avg_ms")
        gpu_ms = gpu.get("avg_ms")
        cpu_ms = cpu.get("avg_ms")
        card_title = "Standalone Latency (b=1, seq=128)"
        card_line1 = (
            f"ANE {ane_ms:.2f}ms · CPU {cpu_ms:.2f}ms · GPU {gpu_ms:.2f}ms"
            if all(isinstance(v, (int, float)) for v in (ane_ms, cpu_ms, gpu_ms))
            else "Single-stream CoreML inference latency"
        )
        ane_gpu_pct = ane.get("avg_gpu_util_pct")
        gpu_gpu_pct = gpu.get("avg_gpu_util_pct")
        card_line2 = (
            f"Avg GPU util: ANE {ane_gpu_pct:.1f}% vs GPU {gpu_gpu_pct:.1f}%"
            if isinstance(ane_gpu_pct, (int, float)) and isinstance(gpu_gpu_pct, (int, float))
            else "Dedicated Neural Engine keeps Metal GPU free"
        )

    parts.extend(
        [
            '  <rect x="58" y="508" width="302" height="68" rx="9" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>',
            f'  <text x="72" y="528" fill="#64748b" font-size="10" font-weight="700" letter-spacing="0.4">{esc(card_title.upper())}</text>',
            f'  <text x="72" y="547" fill="#f1f5f9" font-size="12.5" font-weight="700">{esc(card_line1)}</text>',
            f'  <text x="72" y="564" fill="#94a3b8" font-size="10.5">{esc(card_line2)}</text>',
        ]
    )
    return "\n".join(parts)


def build_contention_panel(data: dict[str, Any]) -> str:
    """Panel 2: Concurrent Metal GPU Contention."""
    contention = data.get("contention") or {}
    cs = contention.get("summary") or {}

    rows: list[tuple[str, float, str, str, str, str]] = []
    # (title, tflops, delta_str, grad_id, text_color, subtext)

    base_tflops = float(cs.get("baseline_tflops") or 0.0)
    gpu_tflops = float(cs.get("gpu_sidecar_tflops") or 0.0)
    ane_tflops = float(cs.get("ane_sidecar_tflops") or 0.0)
    gpu_slow = float(cs.get("gpu_sidecar_slowdown_pct") or 0.0)
    ane_slow = float(cs.get("ane_sidecar_slowdown_pct") or 0.0)
    gpu_tput = float(cs.get("gpu_sidecar_embed_tput") or 0.0)
    ane_tput = float(cs.get("ane_sidecar_embed_tput") or 0.0)

    rows.append(
        (
            "MPS GPU Solo (Baseline)",
            base_tflops,
            "100%",
            "url(#baseGrad)",
            "#93c5fd",
            "Reference foreground Metal FP16 speed",
        )
    )

    gpu_sub = f"Background: {gpu_tput:,.0f} emb/s · steals Metal GPU"
    if isinstance(cs.get("gpu_sidecar_gpu_power_watts"), (int, float)):
        gpu_sub = f"Background: {gpu_tput:,.0f} emb/s · {fmt_watts(float(cs['gpu_sidecar_gpu_power_watts']))} GPU"
    rows.append(
        (
            "+ Sidecar on GPU (CpuAndGPU)",
            gpu_tflops,
            fmt_delta(gpu_slow),
            "url(#gpuGrad)",
            "#fca5a5",
            gpu_sub,
        )
    )

    ane_sub = f"Background: {ane_tput:,.0f} emb/s · Neural Engine"
    if isinstance(cs.get("ane_sidecar_gpu_power_watts"), (int, float)):
        ane_sub = f"Background: {ane_tput:,.0f} emb/s · {fmt_watts(float(cs['ane_sidecar_gpu_power_watts']))} GPU"
    rows.append(
        (
            "+ Sidecar on ANE FP16",
            ane_tflops,
            fmt_delta(ane_slow),
            "url(#aneGrad)",
            "#6ee7b7",
            ane_sub,
        )
    )

    if isinstance(cs.get("ane_int8_sidecar_tflops"), (int, float)):
        int8_t = float(cs["ane_int8_sidecar_tflops"])
        int8_s = float(cs.get("ane_int8_sidecar_slowdown_pct") or 0.0)
        int8_tp = float(cs.get("ane_int8_sidecar_embed_tput") or 0.0)
        sub = f"Background: {int8_tp:,.0f} emb/s · W8A16 ANE"
        if isinstance(cs.get("ane_int8_sidecar_gpu_power_watts"), (int, float)):
            sub = f"Background: {int8_tp:,.0f} emb/s · {fmt_watts(float(cs['ane_int8_sidecar_gpu_power_watts']))} GPU"
        rows.append(
            (
                "+ Sidecar on ANE INT8",
                int8_t,
                fmt_delta(int8_s),
                "url(#tealGrad)",
                "#5eead4",
                sub,
            )
        )

    if isinstance(cs.get("ane_batched_sidecar_tflops"), (int, float)):
        bat_t = float(cs["ane_batched_sidecar_tflops"])
        bat_s = float(cs.get("ane_batched_sidecar_slowdown_pct") or 0.0)
        bat_tp = float(cs.get("ane_batched_sidecar_embed_tput") or 0.0)
        rows.append(
            (
                "+ ANE Batched (b=8, seq=128)",
                bat_t,
                fmt_delta(bat_s),
                "url(#skyGrad)",
                "#7dd3fc",
                f"Background: {bat_tp:,.0f} emb/s · batched ANE",
            )
        )

    max_tflops = max((r[1] for r in rows), default=1.0)
    if max_tflops <= 0:
        max_tflops = 1.0

    bar_w = 378.0
    n_rows = len(rows)
    if n_rows >= 5:
        step = 60.0
        bar_h = 18.0
        start_y = 196.0
    elif n_rows == 4:
        step = 74.0
        bar_h = 22.0
        start_y = 202.0
    else:
        step = 94.0
        bar_h = 26.0
        start_y = 212.0

    parts = [
        '  <!-- PANEL 2: Concurrent Metal GPU Contention -->',
        '  <rect x="400" y="110" width="422" height="488" rx="14" fill="#111827" stroke="#1f2937" stroke-width="1"/>',
        '  <text x="422" y="142" fill="#f8fafc" font-size="16" font-weight="700">2. Concurrent GPU Contention</text>',
        '  <text x="422" y="161" fill="#94a3b8" font-size="11.5">PyTorch MPS FP16 2048×2048 matmul (10s window)</text>',
        '  <text x="422" y="177" fill="#64748b" font-size="10.5">Foreground TFLOPS while continuously indexing (seq=256)</text>',
    ]

    for i, (title, tflops, delta_str, grad, col, subtext) in enumerate(rows):
        y = start_y + i * step
        fill_w = max(4.0, (tflops / max_tflops) * bar_w) if tflops > 0 else 4.0
        val_txt = f"{tflops:.2f} TFLOPS ({delta_str})" if i > 0 else f"{tflops:.2f} TFLOPS"
        parts.extend(
            [
                f'  <text x="422" y="{y + 11:.1f}" fill="#e2e8f0" font-size="11.5" font-weight="600">{esc(title)}</text>',
                f'  <text x="800" y="{y + 11:.1f}" text-anchor="end" fill="{col}" font-size="11.5" font-weight="700">{esc(val_txt)}</text>',
                f'  <rect x="422" y="{y + 17:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="5" fill="#1e293b"/>',
                f'  <rect x="422" y="{y + 17:.1f}" width="{fill_w:.1f}" height="{bar_h:.1f}" rx="5" fill="{grad}"/>',
                f'  <text x="422" y="{y + 17 + bar_h + 13:.1f}" fill="#94a3b8" font-size="10.2">{esc(subtext)}</text>',
            ]
        )

    ane_retain = (ane_tflops / base_tflops * 100.0) if base_tflops > 0 else 0.0
    accent = "#10b981" if ane_slow < 5.0 else "#f59e0b"
    accent_bg = "#064e3b" if ane_slow < 5.0 else "#451a03"
    chip = data.get("system", {}).get("chip", "Apple M4")

    parts.extend(
        [
            f'  <rect x="422" y="508" width="378" height="68" rx="9" fill="{accent_bg}" fill-opacity="0.45" stroke="{accent}" stroke-width="1"/>',
            f'  <text x="611" y="531" text-anchor="middle" fill="{accent}" font-size="13.5" font-weight="800">ANE retains {ane_retain:.1f}% foreground GPU speed</text>',
            f'  <text x="611" y="549" text-anchor="middle" fill="#cbd5e1" font-size="10.8">GPU sidecar slowdown: {fmt_delta(gpu_slow)} · ANE FP16: {fmt_delta(ane_slow)}</text>',
            f'  <text x="611" y="565" text-anchor="middle" fill="#64748b" font-size="10">Measured live on {esc(chip)} · zero synthetic numbers</text>',
        ]
    )
    return "\n".join(parts)


def ladder_gradient(entry: dict[str, Any]) -> tuple[str, str]:
    tgt = entry.get("compute_target", "")
    b = int(entry.get("batch_size") or 1)
    w = int(entry.get("workers") or 1)
    if tgt == "cpu_and_gpu":
        return ("url(#gpuGrad)", "#fca5a5")
    if tgt == "cpu_only":
        return ("url(#cpuGrad)", "#cbd5e1")
    if w >= 2:
        return ("url(#skyGrad)", "#7dd3fc")
    if b >= 8:
        return ("url(#tealGrad)", "#5eead4")
    return ("url(#aneGrad)", "#6ee7b7")


def build_ladder_panel(data: dict[str, Any]) -> str:
    """Panel 3: Optimization Progression Ladder (horizontal bars)."""
    entries = get_ladder_entries(data)
    max_tput = max((float(e.get("throughput_per_sec") or 0.0) for e in entries), default=1.0)
    if max_tput <= 0:
        max_tput = 1.0

    # Key anchors for speedup badge.
    gpu_b1_tput = None
    ane_b1_tput = None
    best_entry = None
    for e in entries:
        tp = float(e.get("throughput_per_sec") or 0.0)
        if best_entry is None or tp > float(best_entry.get("throughput_per_sec") or 0.0):
            best_entry = e
        if e.get("compute_target") == "cpu_and_gpu" and int(e.get("batch_size") or 1) == 1:
            gpu_b1_tput = tp
        if (
            e.get("compute_target") == "cpu_and_neural_engine"
            and int(e.get("batch_size") or 1) == 1
            and int(e.get("workers") or 1) == 1
        ):
            ane_b1_tput = tp

    n = len(entries)
    bar_w = 360.0
    if n >= 7:
        step = 43.0
        bar_h = 14.0
        start_y = 191.0
    elif n >= 5:
        step = 54.0
        bar_h = 18.0
        start_y = 198.0
    else:
        step = 78.0
        bar_h = 24.0
        start_y = 216.0

    parts = [
        '  <!-- PANEL 3: Optimization Progression Ladder -->',
        '  <rect x="840" y="110" width="404" height="488" rx="14" fill="#111827" stroke="#1f2937" stroke-width="1"/>',
        '  <text x="862" y="142" fill="#f8fafc" font-size="16" font-weight="700">3. Optimization Ladder</text>',
        '  <text x="862" y="161" fill="#94a3b8" font-size="11.5">bge-small-en-v1.5 · seq_len=128 · emb/s (higher = better)</text>',
        '  <text x="862" y="177" fill="#64748b" font-size="10.5">Batching + worker pool scaling on Apple Neural Engine</text>',
    ]

    for i, e in enumerate(entries):
        y = start_y + i * step
        tput = float(e.get("throughput_per_sec") or 0.0)
        avg_item = e.get("avg_item_ms")
        if not isinstance(avg_item, (int, float)):
            avg_item = e.get("avg_ms")
        item_str = f"{float(avg_item):.2f} ms/item" if isinstance(avg_item, (int, float)) else "n/a"
        label = e.get("short_label") or e.get("label") or e.get("compute_target", "?")
        grad, col = ladder_gradient(e)
        fill_w = max(4.0, (tput / max_tput) * bar_w) if tput > 0 else 4.0

        parts.extend(
            [
                f'  <text x="862" y="{y + 11:.1f}" fill="#e2e8f0" font-size="11.5" font-weight="600">{esc(label)}</text>',
                f'  <text x="1222" y="{y + 11:.1f}" text-anchor="end" fill="{col}" font-size="11.5" font-weight="700">{tput:,.0f}/s · {esc(item_str)}</text>',
                f'  <rect x="862" y="{y + 17:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4" fill="#1e293b"/>',
                f'  <rect x="862" y="{y + 17:.1f}" width="{fill_w:.1f}" height="{bar_h:.1f}" rx="4" fill="{grad}"/>',
            ]
        )

    best_tput = float(best_entry.get("throughput_per_sec") or 0.0) if best_entry else 0.0
    best_label = (
        best_entry.get("short_label") or best_entry.get("label") or "ANE"
        if best_entry
        else "n/a"
    )
    gains: list[str] = []
    if ane_b1_tput and ane_b1_tput > 0 and best_tput > ane_b1_tput * 1.05:
        gains.append(f"{best_tput / ane_b1_tput:.1f}× vs ANE b=1")
    if gpu_b1_tput and gpu_b1_tput > 0:
        gains.append(f"{best_tput / gpu_b1_tput:.1f}× vs GPU b=1")
    headline = " · ".join(gains) if gains else f"Peak: {best_tput:,.0f} emb/s"

    # Optional reranker best line inside card.
    rr_note = f"Peak config: {best_label} ({best_tput:,.0f} emb/s)"
    rr_entries = (data.get("reranker_batching") or {}).get("entries") or []
    rr_ane_best = max(
        (float(r.get("throughput_per_sec") or 0.0) for r in rr_entries if r.get("compute_target") == "cpu_and_neural_engine"),
        default=0.0,
    )
    if rr_ane_best > 0:
        rr_note += f" · Rerank: {rr_ane_best:,.0f} pairs/s"

    parts.extend(
        [
            '  <rect x="862" y="508" width="360" height="68" rx="9" fill="#082f49" fill-opacity="0.55" stroke="#0ea5e9" stroke-width="1"/>',
            f'  <text x="1042" y="531" text-anchor="middle" fill="#7dd3fc" font-size="14" font-weight="800">{esc(headline)}</text>',
            f'  <text x="1042" y="549" text-anchor="middle" fill="#e2e8f0" font-size="10.8">{esc(rr_note)}</text>',
            '  <text x="1042" y="565" text-anchor="middle" fill="#64748b" font-size="10">CoreML Multi-Function fixed-shape ANE dispatch</text>',
        ]
    )
    return "\n".join(parts)


def build_footer(data: dict[str, Any]) -> tuple[str, str]:
    audits = data.get("audits") or {}
    audit_parts: list[str] = []
    for name, report in audits.items():
        short = SHORT_MODEL_NAMES.get(name, name)
        ane_pct = report.get("ane_op_pct")
        gpu_ops = report.get("gpu_ops")
        ane_str = f"{float(ane_pct):.1f}% ANE" if isinstance(ane_pct, (int, float)) else "n/a ANE"
        gpu_str = f"{int(gpu_ops)} GPU" if isinstance(gpu_ops, (int, float)) else "n/a GPU"
        audit_parts.append(f"{short}: {ane_str} ({gpu_str})")
    audit_line = "MLComputePlan: " + (" · ".join(audit_parts) if audit_parts else "n/a")

    sys_info = data.get("system") or {}
    chip = sys_info.get("chip", "Apple M4")
    mem_gb = sys_info.get("memory_gb")
    os_ver = sys_info.get("os_version", "macOS")
    os_build = sys_info.get("os_build", "")
    torch_ver = sys_info.get("torch_version", "")

    hw_parts = [str(chip)]
    if isinstance(mem_gb, (int, float)):
        hw_parts.append(f"{mem_gb:.0f} GB Unified Memory")
    hw_parts.append(f"macOS {os_ver}" + (f" ({os_build})" if os_build else ""))
    if torch_ver:
        hw_parts.append(f"PyTorch {torch_ver}")
    hw_line = " · ".join(hw_parts)

    return audit_line, hw_line


def build_header_badge(data: dict[str, Any]) -> tuple[str, str]:
    audits = data.get("audits") or {}
    total_gpu_ops = 0
    gpu_known = False
    ane_pcts: list[float] = []
    for report in audits.values():
        g = report.get("gpu_ops")
        if isinstance(g, (int, float)):
            total_gpu_ops += int(g)
            gpu_known = True
        p = report.get("ane_op_pct")
        if isinstance(p, (int, float)):
            ane_pcts.append(float(p))

    n_models = len(audits)
    if gpu_known and ane_pcts:
        avg_or_top = max(ane_pcts)
        sub = f"{n_models} models · GPU Ops: {total_gpu_ops} · up to {avg_or_top:.1f}% ANE"
    else:
        sub = f"{n_models} models audited"
    return "MLCOMPUTEPLAN AUDIT", sub


def main() -> int:
    if not IN_JSON.is_file():
        raise FileNotFoundError(f"Benchmark JSON not found at {IN_JSON}")
    data = json.loads(IN_JSON.read_text())
    sys_info = data.get("system") or {}
    chip = sys_info.get("chip", "Apple M4")
    mem_gb = sys_info.get("memory_gb")
    mem_str = f"{mem_gb:.0f} GB Unified Memory" if isinstance(mem_gb, (int, float)) else "Unified Memory"
    os_ver = sys_info.get("os_version", "macOS")

    badge_title, badge_sub = build_header_badge(data)
    panel1 = build_power_panel(data)
    panel2 = build_contention_panel(data)
    panel3 = build_ladder_panel(data)
    audit_line, hw_line = build_footer(data)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Inter, Helvetica, Arial, sans-serif">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a0f1d"/>
      <stop offset="55%" stop-color="#0d1424"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="aneGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="tealGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0d9488"/>
      <stop offset="100%" stop-color="#2dd4bf"/>
    </linearGradient>
    <linearGradient id="skyGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="gpuGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#dc2626"/>
      <stop offset="100%" stop-color="#f87171"/>
    </linearGradient>
    <linearGradient id="baseGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#60a5fa"/>
    </linearGradient>
    <linearGradient id="cpuGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#475569"/>
      <stop offset="100%" stop-color="#94a3b8"/>
    </linearGradient>
    <linearGradient id="aneVert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="tealVert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#0d9488"/>
      <stop offset="100%" stop-color="#5eead4"/>
    </linearGradient>
    <linearGradient id="cpuVert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#475569"/>
      <stop offset="100%" stop-color="#94a3b8"/>
    </linearGradient>
    <linearGradient id="gpuVert" x1="0" y1="1" x2="0" y2="0">
      <stop offset="0%" stop-color="#b91c1c"/>
      <stop offset="100%" stop-color="#f87171"/>
    </linearGradient>
  </defs>

  <!-- Background -->
  <rect width="{WIDTH}" height="{HEIGHT}" rx="18" fill="url(#bg)"/>
  <rect x="1" y="1" width="{WIDTH - 2}" height="{HEIGHT - 2}" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>

  <!-- Header -->
  <text x="36" y="46" fill="#f8fafc" font-size="25" font-weight="800" letter-spacing="-0.4">ANE-Sidecar — {esc(chip)} Hardware Benchmark</text>
  <text x="36" y="70" fill="#94a3b8" font-size="13">{esc(chip)} · {esc(mem_str)} · macOS {esc(os_ver)} · CoreML Multi-Function · Zero Private APIs</text>

  <!-- Header Audit Badge -->
  <rect x="954" y="24" width="290" height="48" rx="10" fill="#064e3b" fill-opacity="0.55" stroke="#10b981" stroke-width="1"/>
  <text x="1099" y="44" text-anchor="middle" fill="#6ee7b7" font-size="10.5" font-weight="700" letter-spacing="0.6">{esc(badge_title)}</text>
  <text x="1099" y="61" text-anchor="middle" fill="#ecfdf5" font-size="11.5" font-weight="600">{esc(badge_sub)}</text>

  <!-- Top Divider -->
  <line x1="36" y1="90" x2="1244" y2="90" stroke="#1e293b" stroke-width="1"/>

{panel1}

{panel2}

{panel3}

  <!-- Bottom Divider & Footer -->
  <line x1="36" y1="614" x2="1244" y2="614" stroke="#1e293b" stroke-width="1"/>
  <text x="36" y="636" fill="#94a3b8" font-size="10.8">{esc(audit_line)}</text>
  <text x="36" y="656" fill="#64748b" font-size="10.2">{esc(hw_line)}</text>
  <text x="1244" y="656" text-anchor="end" fill="#475569" font-size="10.2">bench/results/m4_benchmark.json → assets/benchmark-m4.svg</text>
</svg>
"""

    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg)
    print(f"Generated chart: {OUT_SVG} ({WIDTH}x{HEIGHT})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
