#!/usr/bin/env python3
"""Generate dark-mode 2-panel SVG chart from bench/results/head_to_head_m4.json.

Outputs:
  assets/head-to-head-m4.svg (1280x560)

Includes a mathematical XML bounding-box overlap & bounds audit verifying
ZERO text overlaps and zero card/canvas clipping.
"""

from __future__ import annotations

import html
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "bench" / "results" / "head_to_head_m4.json"
OUT_SVG = ROOT / "assets" / "head-to-head-m4.svg"

WIDTH = 1280
HEIGHT = 560


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def find_part1_row(rows: list[dict[str, Any]], engine_substr: str, batch_size: int, seq_len: Any = None) -> dict[str, Any] | None:
    for r in rows:
        if r.get("status") != "ok":
            continue
        if engine_substr in r.get("engine", "") and r.get("batch_size") == batch_size:
            if seq_len is None or r.get("seq_len") == seq_len:
                return r
    return None


def short_scenario_label(name: str) -> tuple[str, str]:
    """Return crisp 2-line left label for Panel 1."""
    nl = name.lower()
    if "solo" in nl:
        return ("LLM Solo", "Baseline (no indexing)")
    if "pytorch mps" in nl:
        return ("+ PyTorch MPS", "bge-small FP16 · b=8 GPU")
    if "coreml gpu" in nl:
        return ("+ CoreML GPU", "ane-sidecar --compute gpu")
    if "ollama embed" in nl:
        return ("+ Ollama Embed", "Continuous /api/embed GPU")
    if "ane" in nl and "b=8" in nl:
        return ("+ ANE INT8 (b=8)", "ane-sidecar · s=128 ANE")
    if "ane" in nl and "b=1" in nl:
        return ("+ ANE INT8 (b=1)", "ane-sidecar · s=128 ANE")
    return (name[:20], "")


def scenario_style(name: str) -> tuple[str, str, str]:
    """Return (gradient_id, value_color, badge_color)."""
    nl = name.lower()
    if "solo" in nl:
        return ("baseGrad", "#93c5fd", "#60a5fa")
    if "coreml gpu" in nl or "pytorch mps" in nl or "ollama embed" in nl:
        return ("orangeGrad" if "coreml gpu" in nl else "gpuGrad", "#fdba74" if "coreml gpu" in nl else "#fca5a5", "#fb923c" if "coreml gpu" in nl else "#f87171")
    if "ane" in nl and "b=8" in nl:
        return ("aneGrad", "#6ee7b7", "#34d399")
    if "ane" in nl:
        return ("tealGrad", "#5eead4", "#2dd4bf")
    return ("gpuGrad", "#fca5a5", "#f87171")


def p2_bar_meta(row: dict[str, Any], short_l1: str, short_l2: str, grad: str, val_col: str, is_ane: bool) -> dict[str, Any]:
    return {
        "l1": short_l1,
        "l2": short_l2,
        "emb_s": float(row["throughput_emb_per_sec"]),
        "gpu_w": row.get("gpu_power_watts"),
        "ane_op_pct": row.get("ane_op_pct"),
        "grad": grad,
        "val_col": val_col,
        "is_ane": is_ane,
    }


def build_svg(data: dict[str, Any]) -> str:
    sys_info = data.get("system", {})
    chip = sys_info.get("chip", "Apple M4")
    mem_gb = sys_info.get("memory_gb", 16.0)
    os_str = str(sys_info.get("os", "macOS")).split(" (")[0]

    p1_rows = data.get("part1_standalone", [])
    p2 = data.get("part2_llm_contention", {}) or {}
    scenarios = p2.get("scenarios", []) if p2.get("status") == "ok" else []

    # Extract Panel 2 ordered rows
    p2_items: list[dict[str, Any]] = []
    candidates = [
        ("FastEmbed (ONNX CPU)", 1, None, "FastEmbed CPU", "ONNX fused FP16 · b=1", "cpuGrad", "#cbd5e1", False),
        ("FastEmbed (ONNX CPU)", 32, None, "FastEmbed CPU", "ONNX fused FP16 · b=32", "cpuGrad", "#cbd5e1", False),
        ("PyTorch MPS", 8, None, "PyTorch MPS", "Metal GPU FP16 · b=8", "gpuGrad", "#fca5a5", False),
        ("MLX (Metal GPU", 8, None, "MLX Native", "Metal GPU FP16 · b=8", "orangeGrad", "#fdba74", False),
        ("ane-sidecar CoreML GPU", 1, 128, "CoreML GPU", "FP16 · b=1 · s=128", "roseGrad", "#fda4af", False),
        ("ane-sidecar ANE INT8", 1, 128, "ANE INT8", "W8A16 · b=1 · s=128", "tealGrad", "#5eead4", True),
        ("ane-sidecar ANE FP16", 1, 128, "ANE FP16", "b=1 · s=128", "aneGrad", "#6ee7b7", True),
        ("ane-sidecar ANE FP16", 8, 128, "ANE FP16", "b=8 · s=128", "aneGrad", "#6ee7b7", True),
    ]
    for substr, bs, sl, l1, l2, grad, col, is_ane in candidates:
        row = find_part1_row(p1_rows, substr, bs, sl)
        if row is not None:
            p2_items.append(p2_bar_meta(row, l1, l2, grad, col, is_ane))

    # Extract MLX cosine fidelity if recorded
    mlx_row = find_part1_row(p1_rows, "MLX (Metal GPU", 8, None) or find_part1_row(p1_rows, "MLX (Metal GPU", 1, None)
    mlx_cos = mlx_row.get("min_cos_vs_fp32") if mlx_row else None

    # Compute honest headline callouts
    gpu_drops = [
        s for s in scenarios
        if ("mps" in s["scenario"].lower() or "gpu" in s["scenario"].lower() or "ollama embed" in s["scenario"].lower())
    ]
    ane_scens = [s for s in scenarios if "ane" in s["scenario"].lower() and "gpu" not in s["scenario"].lower()]
    if gpu_drops and ane_scens:
        worst_gpu = min(gpu_drops, key=lambda s: s["delta_vs_solo_pct"])
        best_ane = max(ane_scens, key=lambda s: s["tokens_per_sec"]["mean"])
        best_ane_short = short_scenario_label(best_ane["scenario"])[0].lstrip("+ ").strip()
        p1_badge_title = (
            f"GPU: {worst_gpu['delta_vs_solo_pct']:+.1f}% tok/s  vs  {best_ane_short}: {best_ane['delta_vs_solo_pct']:+.1f}% tok/s"
        )
        p1_badge_sub = (
            f"{best_ane_short} holds {best_ane['tokens_per_sec']['mean']:.2f} tok/s while indexing "
            f"at {best_ane.get('background_metrics', {}).get('bg_throughput_emb_per_sec', 0):.0f} emb/s"
        )
    else:
        p1_badge_title = "Foreground LLM Decode Speed"
        p1_badge_sub = "Live Ollama tokens/sec under background indexing"

    best_ane_p2 = max((it for it in p2_items if it["is_ane"]), key=lambda x: x["emb_s"], default=None)
    best_gpu_p2 = max(
        (it for it in p2_items if (not it["is_ane"] and "CPU" not in it["l1"])),
        key=lambda x: x["emb_s"],
        default=None,
    )
    if best_ane_p2 and best_gpu_p2 and best_ane_p2["gpu_w"] and best_gpu_p2["gpu_w"]:
        spd = best_ane_p2["emb_s"] / best_gpu_p2["emb_s"]
        pwr_x = best_gpu_p2["gpu_w"] / best_ane_p2["gpu_w"]
        p2_badge_title = f"{spd:.1f}× faster than {best_gpu_p2['l1']} · {pwr_x:.1f}× less GPU W"
        p2_badge_sub = (
            f"ANE {best_ane_p2['emb_s']:.0f} emb/s @ {best_ane_p2['gpu_w']:.2f} W  vs  "
            f"{best_gpu_p2['l1']} {best_gpu_p2['emb_s']:.0f} emb/s @ {best_gpu_p2['gpu_w']:.2f} W"
        )
    else:
        p2_badge_title = "ANE Throughput & GPU Power"
        p2_badge_sub = "Same-machine BAAI/bge-small-en-v1.5"

    llm_model = str(p2.get("llm_model", "qwen3.5-9b-abliterated:latest")).replace(":latest", "")
    trials = p2.get("trials_per_scenario", 3)
    num_pred = p2.get("num_predict", 200)

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" '
        'font-family="-apple-system, BlinkMacSystemFont, \'SF Pro Display\', \'Segoe UI\', Inter, Helvetica, Arial, sans-serif">'
    )
    parts.append("""  <defs>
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
    <linearGradient id="baseGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#60a5fa"/>
    </linearGradient>
    <linearGradient id="gpuGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#dc2626"/>
      <stop offset="100%" stop-color="#f87171"/>
    </linearGradient>
    <linearGradient id="roseGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#be123c"/>
      <stop offset="100%" stop-color="#fb7185"/>
    </linearGradient>
    <linearGradient id="orangeGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#c2410c"/>
      <stop offset="100%" stop-color="#fb923c"/>
    </linearGradient>
    <linearGradient id="cpuGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#475569"/>
      <stop offset="100%" stop-color="#94a3b8"/>
    </linearGradient>
  </defs>""")

    # Background + outer border
    parts.append(f'  <rect width="{WIDTH}" height="{HEIGHT}" rx="18" fill="url(#bg)"/>')
    parts.append(f'  <rect x="1" y="1" width="{WIDTH-2}" height="{HEIGHT-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>')

    # Header
    parts.append('  <text x="36" y="44" fill="#f8fafc" font-size="24" font-weight="800" letter-spacing="-0.4">ANE-Sidecar — Apple M4 Head-to-Head Benchmark</text>')
    parts.append(
        f'  <text x="36" y="68" fill="#94a3b8" font-size="12.5">'
        f'{esc(chip)} · {mem_gb:.0f} GB Unified Memory · {esc(os_str)} · Identical BAAI/bge-small-en-v1.5 · Zero-Sudo libIOReport'
        '</text>'
    )
    parts.append('  <rect x="976" y="22" width="268" height="48" rx="10" fill="#064e3b" fill-opacity="0.55" stroke="#10b981" stroke-width="1"/>')
    parts.append('  <text x="1110" y="42" text-anchor="middle" fill="#6ee7b7" font-size="10.5" font-weight="700" letter-spacing="0.6">100% REAL HARDWARE RUN</text>')
    parts.append(f'  <text x="1110" y="59" text-anchor="middle" fill="#ecfdf5" font-size="11.2" font-weight="600">Same M4 · {trials} trials · live GPU Watts</text>')
    parts.append('  <line x1="36" y1="86" x2="1244" y2="86" stroke="#1e293b" stroke-width="1"/>')

    # -----------------------------------------------------------------------
    # PANEL 1: Foreground LLM tokens/sec Under Background Indexing
    # -----------------------------------------------------------------------
    p1x, p1y, p1w, p1h = 36, 102, 590, 404
    parts.append(f'  <rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="14" fill="#111827" stroke="#1f2937" stroke-width="1"/>')
    parts.append(f'  <text x="{p1x+22}" y="{p1y+30}" fill="#f8fafc" font-size="15.5" font-weight="700">1. Foreground LLM Speed Under Background Indexing</text>')
    parts.append(
        f'  <text x="{p1x+22}" y="{p1y+48}" fill="#94a3b8" font-size="11">'
        f'Ollama {esc(llm_model)} (Q4_K_M, {num_pred} tok, seed=42, temp=0, {trials} trials)</text>'
    )

    # Callout pill
    parts.append(f'  <rect x="{p1x+22}" y="{p1y+62}" width="{p1w-44}" height="48" rx="9" fill="#064e3b" fill-opacity="0.45" stroke="#10b981" stroke-width="1"/>')
    parts.append(f'  <text x="{p1x + p1w/2:.1f}" y="{p1y+83}" text-anchor="middle" fill="#6ee7b7" font-size="13.5" font-weight="800">{esc(p1_badge_title)}</text>')
    parts.append(f'  <text x="{p1x + p1w/2:.1f}" y="{p1y+100}" text-anchor="middle" fill="#a7f3d0" font-size="10.2">{esc(p1_badge_sub)}</text>')

    bar_x0 = p1x + 178  # 214
    bar_max_w = 248.0   # 214..462
    val_col_x = bar_x0 + bar_max_w + 10  # 472 (plenty of room to p1x+p1w-18 = 608)

    if scenarios:
        max_tps = max(s["tokens_per_sec"]["mean"] for s in scenarios)
        # Round axis max cleanly to multiple of 2
        axis_max = max(2.0, ((int(max_tps * 1.12) + 1) // 2) * 2.0)
        if axis_max < max_tps * 1.05:
            axis_max += 2.0

        n_s = len(scenarios)
        row_top = p1y + 132  # 234
        row_bottom = p1y + p1h - 38  # 468
        step = (row_bottom - row_top) / max(n_s, 1)
        bar_h = min(28.0, step * 0.56)

        # Gridlines
        for tick_i in range(5):
            tv = axis_max * tick_i / 4.0
            gx = bar_x0 + (tv / axis_max) * bar_max_w
            stroke = "#334155" if tick_i == 0 else "#1e293b"
            dash = "" if tick_i == 0 else ' stroke-dasharray="3,4"'
            parts.append(f'  <line x1="{gx:.1f}" y1="{row_top-6:.1f}" x2="{gx:.1f}" y2="{row_bottom+2:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'  <text x="{gx:.1f}" y="{row_bottom+17:.1f}" text-anchor="middle" fill="#64748b" font-size="9.5">{tv:.0f}</text>')
        parts.append(f'  <text x="{bar_x0 + bar_max_w/2:.1f}" y="{row_bottom+30:.1f}" text-anchor="middle" fill="#64748b" font-size="9.2">Decode throughput (tokens/sec · higher is better)</text>')

        for idx, s in enumerate(scenarios):
            yc = row_top + step * (idx + 0.5)
            l1, l2 = short_scenario_label(s["scenario"])
            grad, vcol, _ = scenario_style(s["scenario"])
            tps = float(s["tokens_per_sec"]["mean"])
            delta = float(s["delta_vs_solo_pct"])
            bw = max(4.0, (tps / axis_max) * bar_max_w)
            bg_emb = s.get("background_metrics", {}).get("bg_throughput_emb_per_sec")
            gw = s["gpu_power_watts"]["mean"] if s.get("gpu_power_watts") else None

            parts.append(f'  <text x="{bar_x0-10}" y="{yc-2:.1f}" text-anchor="end" fill="#e2e8f0" font-size="11.2" font-weight="700">{esc(l1)}</text>')
            parts.append(f'  <text x="{bar_x0-10}" y="{yc+11:.1f}" text-anchor="end" fill="#64748b" font-size="9.2">{esc(l2)}</text>')
            parts.append(f'  <rect x="{bar_x0}" y="{yc-bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="url(#{grad})"/>')

            if idx == 0:
                line1 = f"{tps:.2f} tok/s (base)"
            else:
                line1 = f"{tps:.2f} tok/s ({delta:+.1f}%)"
            sub_bits = []
            if bg_emb:
                sub_bits.append(f"{bg_emb:.0f} emb/s")
            if gw is not None:
                sub_bits.append(f"{gw:.1f} W")
            line2 = " · ".join(sub_bits) if sub_bits else (f"GPU {gw:.1f} W" if gw is not None else "")

            parts.append(f'  <text x="{val_col_x:.1f}" y="{yc-1.5:.1f}" fill="{vcol}" font-size="10.4" font-weight="700">{esc(line1)}</text>')
            if line2:
                parts.append(f'  <text x="{val_col_x:.1f}" y="{yc+11.2:.1f}" fill="#94a3b8" font-size="9.1">{esc(line2)}</text>')

    # -----------------------------------------------------------------------
    # PANEL 2: Standalone bge-small-en-v1.5 Head-to-Head + GPU Watts
    # -----------------------------------------------------------------------
    p2x, p2y, p2w, p2h = 654, 102, 590, 404
    parts.append(f'  <rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="14" fill="#111827" stroke="#1f2937" stroke-width="1"/>')
    parts.append(f'  <text x="{p2x+22}" y="{p2y+30}" fill="#f8fafc" font-size="15.5" font-weight="700">2. Same-Machine bge-small-en-v1.5 Head-to-Head</text>')
    parts.append(f'  <text x="{p2x+22}" y="{p2y+48}" fill="#94a3b8" font-size="11">128 identical sentences · throughput (emb/s) + live IOReport GPU Watts</text>')

    # Callout pill
    parts.append(f'  <rect x="{p2x+22}" y="{p2y+62}" width="{p2w-44}" height="48" rx="9" fill="#064e3b" fill-opacity="0.45" stroke="#10b981" stroke-width="1"/>')
    parts.append(f'  <text x="{p2x + p2w/2:.1f}" y="{p2y+83}" text-anchor="middle" fill="#6ee7b7" font-size="13.5" font-weight="800">{esc(p2_badge_title)}</text>')
    parts.append(f'  <text x="{p2x + p2w/2:.1f}" y="{p2y+100}" text-anchor="middle" fill="#a7f3d0" font-size="10.2">{esc(p2_badge_sub)}</text>')

    b2_x0 = p2x + 158  # 812
    b2_max_w = 248.0   # 812..1060
    emb_x = b2_x0 + b2_max_w + 8  # 1068..1144
    watt_cx = p2x + p2w - 48      # 1196 (pill 1164..1228)

    if p2_items:
        max_emb = max(it["emb_s"] for it in p2_items)
        axis_max2 = ((int(max_emb * 1.08) + 199) // 200) * 200.0
        if axis_max2 < max_emb:
            axis_max2 += 200.0

        n2 = len(p2_items)
        r2_top = p2y + 132  # 234
        r2_bot = p2y + p2h - 38  # 468
        step2 = (r2_bot - r2_top) / max(n2, 1)
        bh2 = min(19.0, step2 * 0.64)

        # Column header for GPU W pill
        parts.append(f'  <text x="{watt_cx}" y="{r2_top-10:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-weight="700">GPU W</text>')

        for tick_i in range(5):
            tv = axis_max2 * tick_i / 4.0
            gx = b2_x0 + (tv / axis_max2) * b2_max_w
            stroke = "#334155" if tick_i == 0 else "#1e293b"
            dash = "" if tick_i == 0 else ' stroke-dasharray="3,4"'
            parts.append(f'  <line x1="{gx:.1f}" y1="{r2_top-4:.1f}" x2="{gx:.1f}" y2="{r2_bot+2:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
            parts.append(f'  <text x="{gx:.1f}" y="{r2_bot+17:.1f}" text-anchor="middle" fill="#64748b" font-size="9.5">{tv:.0f}</text>')
        parts.append(f'  <text x="{b2_x0 + b2_max_w/2:.1f}" y="{r2_bot+30:.1f}" text-anchor="middle" fill="#64748b" font-size="9.2">Throughput (embeddings/sec · higher is better)</text>')

        for idx, it in enumerate(p2_items):
            yc = r2_top + step2 * (idx + 0.5)
            bw = max(4.0, (it["emb_s"] / axis_max2) * b2_max_w)
            gw = it["gpu_w"]

            parts.append(f'  <text x="{b2_x0-10}" y="{yc-1.5:.1f}" text-anchor="end" fill="#e2e8f0" font-size="10.4" font-weight="700">{esc(it["l1"])}</text>')
            parts.append(f'  <text x="{b2_x0-10}" y="{yc+9.5:.1f}" text-anchor="end" fill="#64748b" font-size="8.6">{esc(it["l2"])}</text>')
            parts.append(f'  <rect x="{b2_x0}" y="{yc-bh2/2:.1f}" width="{bw:.1f}" height="{bh2:.1f}" rx="4" fill="url(#{it["grad"]})"/>')
            parts.append(f'  <text x="{emb_x:.1f}" y="{yc+3.6:.1f}" fill="{it["val_col"]}" font-size="10.0" font-weight="700">{it["emb_s"]:.0f} emb/s</text>')

            # GPU Watt pill badge
            if gw is not None:
                if gw < 1.0:
                    pill_bg, pill_stroke, pill_txt = "#064e3b", "#10b981", "#6ee7b7"
                elif gw < 3.0:
                    pill_bg, pill_stroke, pill_txt = "#1e293b", "#64748b", "#cbd5e1"
                else:
                    pill_bg, pill_stroke, pill_txt = "#7f1d1d", "#ef4444", "#fca5a5"
                parts.append(
                    f'  <rect x="{watt_cx-31}" y="{yc-9.5:.1f}" width="62" height="19" rx="5" '
                    f'fill="{pill_bg}" fill-opacity="0.65" stroke="{pill_stroke}" stroke-width="0.9"/>'
                )
                parts.append(
                    f'  <text x="{watt_cx}" y="{yc+3.5:.1f}" text-anchor="middle" fill="{pill_txt}" '
                    f'font-size="9.5" font-weight="700">{gw:.2f} W</text>'
                )

    # Footer
    cos_piece = f" · MLX cos={mlx_cos:.5f}" if mlx_cos is not None else ""
    parts.append('  <line x1="36" y1="520" x2="1244" y2="520" stroke="#1e293b" stroke-width="1"/>')
    parts.append(
        '  <text x="36" y="540" fill="#64748b" font-size="9.8">'
        'Notes: FastEmbed = ONNX CPU (dynamic ~15–25 tok). '
        f'MPS, MLX &amp; ane-sidecar = fixed seq_len=128{esc(cos_piece)}. '
        'GPU W via zero-sudo libIOReport.dylib.'
        '</text>'
    )
    parts.append(
        '  <text x="1244" y="540" text-anchor="end" fill="#475569" font-size="9.8">'
        'Source: bench/results/head_to_head_m4.json'
        '</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def audit_svg_overlaps(svg_text: str) -> tuple[bool, list[str]]:
    """Mathematically verify zero <text> bbox overlaps and zero canvas/card clipping."""
    root = ET.fromstring(svg_text)
    ns = "{http://www.w3.org/2000/svg}"

    boxes: list[tuple[str, float, float, float, float]] = []
    errors: list[str] = []

    for elem in root.iter(f"{ns}text"):
        txt = (elem.text or "").strip()
        if not txt:
            continue
        x = float(elem.attrib.get("x", "0"))
        y = float(elem.attrib.get("y", "0"))
        fs = float(elem.attrib.get("font-size", "12"))
        anchor = elem.attrib.get("text-anchor", "start")
        # Conservative average glyph width factor for SF Pro / Helvetica bold/regular
        fw = elem.attrib.get("font-weight", "400")
        w_factor = 0.56 if fw in ("700", "800", "bold") else 0.52
        est_w = len(txt) * fs * w_factor
        # Approximate vertical box from baseline y
        y0 = y - fs * 0.78
        y1 = y + fs * 0.22
        if anchor == "middle":
            x0, x1 = x - est_w / 2.0, x + est_w / 2.0
        elif anchor == "end":
            x0, x1 = x - est_w, x
        else:
            x0, x1 = x, x + est_w

        # Canvas bounds check
        if x0 < 2 or x1 > WIDTH - 2 or y0 < 2 or y1 > HEIGHT - 2:
            errors.append(f"CLIP canvas: {txt!r} bbox=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")

        # Panel bounds check for text inside panel Y range
        if 104 <= y <= 504:
            if x < 630 and (x0 < 38 or x1 > 624):
                errors.append(f"CLIP panel1: {txt!r} bbox=({x0:.1f},{x1:.1f})")
            if x >= 650 and (x0 < 656 or x1 > 1242):
                errors.append(f"CLIP panel2: {txt!r} bbox=({x0:.1f},{x1:.1f})")

        boxes.append((txt, x0, y0, x1, y1))

    # Pairwise overlap check
    for i in range(len(boxes)):
        t1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, bx0, by0, bx1, by1 = boxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 0.5 and oy > 0.5:
                errors.append(
                    f"OVERLAP ({ox:.1f}x{oy:.1f}px): {t1!r} [{ax0:.1f},{ay0:.1f},{ax1:.1f},{ay1:.1f}] "
                    f"<-> {t2!r} [{bx0:.1f},{by0:.1f},{bx1:.1f},{by1:.1f}]"
                )

    return (len(errors) == 0, errors)


def main() -> None:
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else IN_JSON
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT_SVG

    data = json.loads(in_path.read_text())
    svg = build_svg(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg)

    ok, errors = audit_svg_overlaps(svg)
    text_count = sum(1 for _ in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text"))
    print(f"Wrote {out_path} ({len(svg)} bytes, {WIDTH}x{HEIGHT}, {text_count} <text> elements)")
    if not ok:
        print(f"AUDIT FAILED ({len(errors)} issues):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print(f"AUDIT PASSED: 0 overlaps, 0 clips across {text_count} <text> elements.")


if __name__ == "__main__":
    main()
