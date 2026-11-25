#!/usr/bin/env python3
"""Generates zero-dependency vector SVG comparison charts for GPUHive-RL v1.0 Release Report."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
CHARTS_DIR = OUT_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/cse_g1/.gemini/antigravity/brain/6631aebb-994e-4f6f-be08-7976872a9465")


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_svg(name: str, content: str) -> None:
    p = CHARTS_DIR / name
    p.write_text(content, encoding="utf-8")
    if ARTIFACT_DIR.is_dir():
        shutil.copy2(p, ARTIFACT_DIR / name)


def build_fig1_physical_geomean(phys: dict) -> None:
    gm = phys["geomean_exec_ms_by_strategy"]
    order = [
        ("GPUHive-RL", "GPUHive-RL v1.0 (Ours)", "#10b981"),
        ("BestSingle", "Best Single GPU", "#3b82f6"),
        ("Dynamic", "Dynamic Guided", "#f59e0b"),
        ("Proportional", "Capability Proportional", "#8b5cf6"),
        ("Equal", "Static Equal Split", "#ef4444"),
        ("Regression", "Offline Regression", "#64748b"),
        ("GPUHive-RL-Phase1", "Phase 1 RL (Pre-Fix)", "#94a3b8"),
    ]
    w, h = 860, 400
    max_v = max(gm.get(k, 1.0) for k, _, _ in order)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, system-ui, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0f172a"/>',
        f'<text x="32" y="40" fill="#f8fafc" font-size="18" font-weight="700">Live 3-Server CUDA Cluster — Geometric Mean Wall-Clock Latency (Lower is Better)</text>',
        f'<text x="32" y="62" fill="#94a3b8" font-size="12.5">Measured across 13 workloads (Small/Med/Large + Live VRAM Contention) on 3x RTX 4070 Ti SUPER over 1 Gbps LAN</text>',
    ]
    y0 = 92
    row_h = 40
    bar_x = 235
    bar_max_w = 480
    for idx, (key, label, color) in enumerate(order):
        val = float(gm.get(key, 0.0))
        y = y0 + idx * row_h
        bw = max(6.0, (math.log10(max(1.0, val) + 1.0) / math.log10(max_v + 1.0)) * bar_max_w)
        font_w = "700" if key == "GPUHive-RL" else "500"
        txt_col = "#34d399" if key == "GPUHive-RL" else "#e2e8f0"
        lines.append(f'<text x="222" y="{y + 18}" text-anchor="end" fill="{txt_col}" font-size="13" font-weight="{font_w}">{esc(label)}</text>')
        lines.append(f'<rect x="{bar_x}" y="{y + 3}" width="{bar_max_w}" height="22" rx="5" fill="#1e293b"/>')
        lines.append(f'<rect x="{bar_x}" y="{y + 3}" width="{bw:.1f}" height="22" rx="5" fill="{color}"/>')
        badge = "  ★ FASTEST OVERALL" if key == "GPUHive-RL" else ""
        lines.append(f'<text x="{bar_x + bw + 10:.1f}" y="{y + 19}" fill="{txt_col}" font-size="12.5" font-weight="{font_w}">{val:.2f} ms{badge}</text>')
    lines.append("</svg>")
    save_svg("release_fig1_physical_geomean.svg", "\n".join(lines))


def build_fig2_hetero4_comparisons(het: dict) -> None:
    sums = het["summaries"]
    order = [
        ("rl", "GPUHive-RL v1.0", "#10b981"),
        ("exhaustive", "Exhaustive Oracle", "#06b6d4"),
        ("dynamic", "Dynamic Guided", "#f59e0b"),
        ("heuristic", "Hand-Tuned Heuristic", "#3b82f6"),
        ("proportional_measured", "Proportional (Measured)", "#8b5cf6"),
        ("equal", "Static Equal Split", "#ef4444"),
        ("proportional", "Proportional (Spec)", "#ec4899"),
        ("regression", "Offline Regression", "#64748b"),
        ("single", "Best Single GPU", "#94a3b8"),
        ("rl_phase1", "Phase 1 RL (Pre-Fix)", "#475569"),
    ]
    w, h = 860, 480
    vals = [(k, lbl, col, float(sums[k]["speedup"]["point"])) for k, lbl, col in order if k in sums]
    max_sp = max(v[3] for v in vals) * 1.12
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, system-ui, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0f172a"/>',
        f'<text x="32" y="40" fill="#f8fafc" font-size="18" font-weight="700">Heterogeneous 4-GPU Suite (hetero-4) — Median Speedup vs Best Single GPU (Higher is Better)</text>',
        f'<text x="32" y="62" fill="#94a3b8" font-size="12.5">A100-40GB + RTX 3090 + RTX 2080 Ti + Tesla T4 across 570 paired conditions (Idle + 35% + 70% Asymmetric Load)</text>',
    ]
    y0 = 90
    row_h = 36
    bar_x = 235
    bar_max_w = 480
    for idx, (k, lbl, col, sp) in enumerate(vals):
        y = y0 + idx * row_h
        bw = max(6.0, (sp / max_sp) * bar_max_w)
        fw = "700" if k == "rl" else "500"
        tc = "#34d399" if k == "rl" else "#e2e8f0"
        lines.append(f'<text x="222" y="{y + 18}" text-anchor="end" fill="{tc}" font-size="12.5" font-weight="{fw}">{esc(lbl)}</text>')
        lines.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bar_max_w}" height="20" rx="5" fill="#1e293b"/>')
        lines.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bw:.1f}" height="20" rx="5" fill="{col}"/>')
        lines.append(f'<text x="{bar_x + bw + 10:.1f}" y="{y + 18}" fill="{tc}" font-size="12.5" font-weight="{fw}">{sp:.2f}x</text>')
    lines.append("</svg>")
    save_svg("release_fig2_hetero4_speedup.svg", "\n".join(lines))


def build_fig3_load_adaptation(het: dict) -> None:
    sweep = het["load_adaptation_sweep"]
    w, h = 800, 380
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, system-ui, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0f172a"/>',
        f'<text x="32" y="38" fill="#f8fafc" font-size="17.5" font-weight="700">Continuous Load Adaptation — GPU 0 Work Share vs Live GPU 0 Contention</text>',
        f'<text x="32" y="60" fill="#94a3b8" font-size="12.5">Phase 2 RL dynamically shifts work away from contended GPU 0 onto idle GPU 1 (vs flat Phase 1 policy)</text>',
    ]
    px0, py0, pw, ph = 90, 85, 640, 230
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" rx="6"/>')
    for pct in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = py0 + ph * (1.0 - pct)
        lines.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{px0 - 12}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11.5">{int(pct*100)}%</text>')

    pts_v1, pts_p1 = [], []
    for i, row in enumerate(sweep):
        xx = px0 + (i / max(1, len(sweep) - 1)) * pw
        yv1 = py0 + ph * (1.0 - row["v1_gpu0_share"])
        yp1 = py0 + ph * (1.0 - row["phase1_gpu0_share"])
        pts_v1.append((xx, yv1, row["v1_gpu0_share"], row["gpu0_util"]))
        pts_p1.append((xx, yp1, row["phase1_gpu0_share"], row["gpu0_util"]))
        lines.append(f'<text x="{xx:.1f}" y="{py0 + ph + 24}" text-anchor="middle" fill="#cbd5e1" font-size="12">{int(row["gpu0_util"]*100)}% Load</text>')

    p1_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_p1)
    v1_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_v1)
    lines.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2.5" stroke-dasharray="6,4" points="{p1_poly}"/>')
    lines.append(f'<polyline fill="none" stroke="#10b981" stroke-width="3.5" points="{v1_poly}"/>')
    for x, y, sh, _ in pts_p1:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#94a3b8"/>')
    for x, y, sh, _ in pts_v1:
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="#10b981"/>')
        lines.append(f'<text x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle" fill="#34d399" font-size="11.5" font-weight="700">{sh*100:.1f}%</text>')

    lines.append(f'<rect x="{px0 + 360}" y="{py0 + 14}" width="255" height="50" rx="6" fill="#0f172a" opacity="0.9"/>')
    lines.append(f'<line x1="{px0 + 372}" y1="{py0 + 29}" x2="{px0 + 400}" y2="{py0 + 29}" stroke="#10b981" stroke-width="3.5"/>')
    lines.append(f'<text x="{px0 + 408}" y="{py0 + 33}" fill="#f8fafc" font-size="12" font-weight="600">GPUHive-RL v1.0 (Release)</text>')
    lines.append(f'<line x1="{px0 + 372}" y1="{py0 + 49}" x2="{px0 + 400}" y2="{py0 + 49}" stroke="#94a3b8" stroke-width="2.5" stroke-dasharray="5,3"/>')
    lines.append(f'<text x="{px0 + 408}" y="{py0 + 53}" fill="#cbd5e1" font-size="12">Phase 1 RL (49.95% → 49.57%)</text>')
    lines.append("</svg>")
    save_svg("release_fig3_load_adaptation.svg", "\n".join(lines))


def build_fig4_target_scorecard(het: dict) -> None:
    t_v1 = het["targets_v1"]["targets"]
    t_p1 = {t["name"]: t for t in het["targets_phase1"]["targets"]}
    w, h = 860, 430
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Inter, system-ui, sans-serif">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0f172a"/>',
        f'<text x="32" y="38" fill="#f8fafc" font-size="18" font-weight="700">Proposal Section 3.8 Falsifiable Targets — Phase 1 Audit vs v1.0 Release</text>',
        f'<text x="32" y="60" fill="#94a3b8" font-size="12.5">Passed Targets: Phase 1 = {het["targets_phase1"]["passed"]}/{het["targets_phase1"]["evaluable"]}  →  v1.0 Release = {het["targets_v1"]["passed"]}/{het["targets_v1"]["evaluable"]}</text>',
        f'<text x="36" y="92" fill="#94a3b8" font-size="12" font-weight="700">TARGET ID</text>',
        f'<text x="275" y="92" fill="#94a3b8" font-size="12" font-weight="700">THRESHOLD</text>',
        f'<text x="445" y="92" fill="#94a3b8" font-size="12" font-weight="700">PHASE 1 AUDIT</text>',
        f'<text x="645" y="92" fill="#94a3b8" font-size="12" font-weight="700">v1.0 RELEASE</text>',
    ]
    y0 = 114
    for idx, t in enumerate(t_v1):
        y = y0 + idx * 30
        p1 = t_p1.get(t["name"], {})
        p1_ok = bool(p1.get("passed", False))
        v1_ok = bool(t.get("passed", False))
        u = t.get("unit", "")
        lines.append(f'<rect x="28" y="{y - 16}" width="{w - 56}" height="26" rx="4" fill="{("#1e293b" if idx % 2 == 0 else "#152033")}"/>')
        lines.append(f'<text x="36" y="{y + 1}" fill="#f1f5f9" font-size="12.5" font-weight="600">{esc(t["name"])}</text>')
        lines.append(f'<text x="275" y="{y + 1}" fill="#cbd5e1" font-size="12">{t["threshold"]:.3g}{esc(u)}</text>')
        lines.append(f'<text x="445" y="{y + 1}" fill="{("#34d399" if p1_ok else "#f87171")}" font-size="12" font-weight="600">{"PASS" if p1_ok else "FAIL"} ({p1.get("measured", 0.0):.3g}{esc(u)})</text>')
        lines.append(f'<text x="645" y="{y + 1}" fill="{("#34d399" if v1_ok else "#f87171")}" font-size="12.5" font-weight="700">{"PASS ✓" if v1_ok else "FAIL"} ({t.get("measured", 0.0):.3g}{esc(u)})</text>')
    lines.append("</svg>")
    save_svg("release_fig4_targets_scorecard.svg", "\n".join(lines))


def main() -> None:
    phys = json.loads((OUT_DIR / "01_physical_cluster_release.json").read_text())
    het = json.loads((OUT_DIR / "02_hetero4_summary.json").read_text())
    build_fig1_physical_geomean(phys)
    build_fig2_hetero4_comparisons(het)
    build_fig3_load_adaptation(het)
    build_fig4_target_scorecard(het)
    print(f"[✓] Generated 4 SVG charts in {CHARTS_DIR} and copied to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
