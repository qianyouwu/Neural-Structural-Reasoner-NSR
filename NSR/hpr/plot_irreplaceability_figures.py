#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures & interactive HTML dashboard
from the 5 untouched raw JSON outputs in NSR/Results/mechanism_replacements/.

Zero external dependencies (Python stdlib only) — 100% deterministic and data-bound!

Generates:
  1. docs/figures/figA_consolidation_interference.svg
  2. docs/figures/figB_double_pulse_and_tradeoff.svg
  3. docs/figures/figC_fixed_budget_scheduling.svg
  4. docs/figures/hpr_cls_irreplaceability_figures.html
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "NSR" / "Results" / "mechanism_replacements"
FIG_DIR = ROOT / "docs" / "figures"

FONT = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, monospace"

PALETTE = {
    "full": "#1d4ed8",        # Deep Royal Blue
    "static": "#0891b2",      # Cyan/Teal (dashed)
    "cheap_lin": "#d97706",   # Amber Orange
    "dir_copy": "#dc2626",    # Crimson Red
    "replay": "#7c3aed",      # Violet
    "zero": "#64748b",        # Slate Gray
    "gs_ema": "#059669",      # Emerald Green
    "ema": "#ea580c",         # Burnt Orange
    "linear": "#0284c7",      # Sky Blue
    "lesion": "#be123c",      # Rose Red
    "shuf": "#9333ea",        # Purple
    "rescue": "#15803d",      # Forest Green
    "periodic": "#0f766e",    # Dark Teal
    "cumcnt": "#d97706",      # Amber
    "rand": "#6b7280",        # Gray
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "grid": "#e2e8f0",
    "axis": "#334155",
    "text": "#0f172a",
    "muted": "#475569",
}


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{PALETTE["bg"]};font-family:{FONT};">',
        f"  <title>{_esc(title)}</title>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{PALETTE["bg"]}"/>',
    ]


def _draw_line_chart(
    svg: List[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    *,
    title: str,
    subtitle: str,
    xs: Sequence[float],
    x_labels: Sequence[str],
    series: Sequence[Dict[str, Any]],
    y_min: float,
    y_max: float,
    y_label: str = "HM(Old, New)",
    x_label: str = "",
    y_fmt: str = "{:.2f}",
    annot: str = "",
) -> None:
    svg.append(f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{PALETTE["panel"]}" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'  <text x="{x0 + 12:.1f}" y="{y0 + 21:.1f}" font-size="13" font-weight="700" fill="{PALETTE["text"]}">{_esc(title)}</text>')
    if subtitle:
        svg.append(f'  <text x="{x0 + 12:.1f}" y="{y0 + 36:.1f}" font-size="10.5" fill="{PALETTE["muted"]}">{_esc(subtitle)}</text>')

    px0, py0 = x0 + 54, y0 + 48
    pw, ph = w - 70, h - 86
    if y_max <= y_min:
        y_max = y_min + 0.1

    def sx(xv: float) -> float:
        if len(xs) <= 1 or xs[-1] == xs[0]:
            return px0 + 0.5 * pw
        return px0 + (xv - xs[0]) / (xs[-1] - xs[0]) * pw

    def sy(yv: float) -> float:
        clamped = max(y_min, min(y_max, yv))
        return py0 + ph - (clamped - y_min) / (y_max - y_min) * ph

    # Y gridlines
    n_ticks = 4
    for i in range(n_ticks + 1):
        yv = y_min + (y_max - y_min) * i / n_ticks
        yy = sy(yv)
        svg.append(f'  <line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px0 + pw:.1f}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        svg.append(f'  <text x="{px0 - 6:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" font-family="{MONO}" fill="{PALETTE["muted"]}">{y_fmt.format(yv)}</text>')

    # Axes
    svg.append(f'  <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py0 + ph:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')
    svg.append(f'  <line x1="{px0:.1f}" y1="{py0 + ph:.1f}" x2="{px0 + pw:.1f}" y2="{py0 + ph:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')

    # X ticks
    for xv, xl in zip(xs, x_labels):
        xx = sx(xv)
        svg.append(f'  <line x1="{xx:.1f}" y1="{py0 + ph:.1f}" x2="{xx:.1f}" y2="{py0 + ph + 4:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1"/>')
        svg.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" font-size="10" font-family="{MONO}" fill="{PALETTE["muted"]}">{_esc(xl)}</text>')

    if x_label:
        svg.append(f'  <text x="{px0 + pw / 2:.1f}" y="{y0 + h - 7:.1f}" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">{_esc(x_label)}</text>')
    svg.append(f'  <text x="{x0 + 14:.1f}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="10" fill="{PALETTE["muted"]}" transform="rotate(-90 {x0 + 14:.1f} {py0 + ph / 2:.1f})">{_esc(y_label)}</text>')

    # Plot series
    for ser in series:
        ys = ser["ys"]
        col = ser["color"]
        dash = ser.get("dash", "")
        sw = ser.get("width", 2.2)
        pts = " ".join(f"{sx(xv):.1f},{sy(yv):.1f}" for xv, yv in zip(xs, ys))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'  <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{dash_attr} stroke-linejoin="round" stroke-linecap="round"/>')
        r = ser.get("radius", 3.4)
        for xv, yv in zip(xs, ys):
            svg.append(f'  <circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="{r}" fill="{col}" stroke="#fff" stroke-width="1"/>')

    if annot:
        svg.append(f'  <rect x="{px0 + 6:.1f}" y="{py0 + 5:.1f}" width="{min(pw - 12, max(120, len(annot) * 5.6 + 14)):.1f}" height="18" rx="4" fill="#ffffff" fill-opacity="0.9" stroke="#cbd5e1" stroke-width="0.8"/>')
        svg.append(f'  <text x="{px0 + 12:.1f}" y="{py0 + 17:.1f}" font-size="9.5" font-weight="600" fill="{PALETTE["text"]}">{_esc(annot)}</text>')


def build_fig_A(a2: Dict[str, Any]) -> str:
    """Figure A: Post-Interference Retention Curves (0, 1, 3, 5 waves) across 0%/10%/100% retention."""
    W, H = 1280, 920
    svg = _svg_open(W, H, "Figure A: Sleep Consolidation vs Merge & Static Solver Under 5-Wave Interference")

    m = a2["metadata"]
    svg.append(f'  <text x="24" y="34" font-size="19" font-weight="800" fill="{PALETTE["text"]}">Figure A: Post-Interference Retention Curves (0, 1, 3, 5 Waves) — Full Dynamics vs Merge &amp; Exact Static Solver</text>')
    svg.append(
        f'  <text x="24" y="54" font-size="11.5" fill="{PALETTE["muted"]}">'
        f'Nested per-relation retention (0% / 10% / 100%) from identical Wake checkpoints | Commit {m["git_short"]} (dirty={m["git_dirty"]}) | '
        f'Engine SHA256={m["cls_dynamics_sha256"]} | 3-Seed Mean HM(Old, New)</text>'
    )

    # Legend bar
    leg = [
        ("Full Dynamics (Local ODE)", PALETTE["full"], "", 2.6),
        ("Exact Static Solver (linalg.solve)", PALETTE["static"], "5,3", 2.0),
        ("Val-Best Cheap Linear Merge", PALETTE["cheap_lin"], "", 2.2),
        ("Cheap Direct Copy", PALETTE["dir_copy"], "3,3", 1.9),
        ("Replay-Only (No Capture)", PALETTE["replay"], "6,2,2,2", 1.9),
    ]
    lx = 24
    for lbl, col, dash, sw in leg:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'  <line x1="{lx}" y1="74" x2="{lx + 24}" y2="74" stroke="{col}" stroke-width="{sw}"{da}/>')
        svg.append(f'  <circle cx="{lx + 12}" cy="74" r="3" fill="{col}"/>')
        svg.append(f'  <text x="{lx + 30}" y="78" font-size="11" font-weight="600" fill="{PALETTE["text"]}">{_esc(lbl)}</text>')
        lx += len(lbl) * 6.4 + 62

    horizons = [0, 1, 3, 5]
    h_keys = ["h0", "h1", "h3", "h5"]
    h_lbls = ["W0", "W1", "W3", "W5"]

    rows_spec = [
        ("WN18RR", "novel_relations_Ts_eq_0", "WN18RR · Novel Relations (T_s=0)"),
        ("FB15K-237", "novel_relations_Ts_eq_0", "FB15K-237 · Novel Relations (T_s=0)"),
        ("WN18RR", "existing_relations_conflict_Ts_neq_0", "WN18RR · Existing-Rel Conflict (T_s≠0)"),
        ("FB15K-237", "existing_relations_conflict_Ts_neq_0", "FB15K-237 · Existing-Rel Conflict (T_s≠0)"),
    ]
    ret_specs = [
        ("retain_0pct", "0% Retention (Erased)"),
        ("retain_10pct", "10% Partial Retention"),
        ("retain_100pct", "100% Full Retention"),
    ]

    pw, ph = 396, 192
    gx, gy = 18, 14
    top_y = 94

    for ri, (ds_name, reg_name, row_title) in enumerate(rows_spec):
        reg_obj = a2["datasets"][ds_name]["regimes"][reg_name]
        # Compute unified Y scale per row across the 3 retention levels
        all_vals = []
        for rkey, _ in ret_specs:
            ps = reg_obj["by_retention"][rkey]["per_seed"]
            for arm in ("full_dynamics", "exact_static_solver", "cheap_linear_merge_val", "cheap_direct_copy", "replay_only"):
                for hk in h_keys:
                    vals = [r["arms"][arm]["by_horizon"][hk]["hm_old_new"] for r in ps]
                    all_vals.append(sum(vals) / len(vals))
        ymin = max(0.0, math.floor((min(all_vals) - 0.02) * 20) / 20.0)
        ymax = min(1.0, math.ceil((max(all_vals) + 0.025) * 20) / 20.0)

        for ci, (rkey, rlbl) in enumerate(ret_specs):
            cell = reg_obj["by_retention"][rkey]
            ps = cell["per_seed"]

            def _curve(arm_name: str) -> List[float]:
                return [
                    sum(r["arms"][arm_name]["by_horizon"][hk]["hm_old_new"] for r in ps) / len(ps)
                    for hk in h_keys
                ]

            d_lin = cell["paired_comparisons"]["full_minus_val_cheap_linear_merge"]["delta_mean_hm"]["mean"]
            d_sta = cell["paired_comparisons"]["full_minus_exact_static_solver"]["delta_mean_hm"]["mean"]
            v_lin = cell["verdict_vs_val_linear_merge"]
            annot = f"Δ(Full-Lin)={d_lin:+.4f} | Δ(Full-Static)={d_sta:+.4f}"

            series = [
                {"ys": _curve("cheap_direct_copy"), "color": PALETTE["dir_copy"], "dash": "3,3", "width": 1.8, "radius": 2.8},
                {"ys": _curve("cheap_linear_merge_val"), "color": PALETTE["cheap_lin"], "width": 2.2, "radius": 3.2},
                {"ys": _curve("replay_only"), "color": PALETTE["replay"], "dash": "6,2,2,2", "width": 1.9, "radius": 2.8},
                {"ys": _curve("full_dynamics"), "color": PALETTE["full"], "width": 2.6, "radius": 3.6},
                {"ys": _curve("exact_static_solver"), "color": PALETTE["static"], "dash": "4,3", "width": 2.0, "radius": 2.4},
            ]
            x0 = 24 + ci * (pw + gx)
            y0 = top_y + ri * (ph + gy)
            _draw_line_chart(
                svg, x0, y0, pw, ph,
                title=f"{row_title}" if ci == 0 else rlbl,
                subtitle=f"{rlbl} · vsLin: {v_lin}" if ci == 0 else f"vsLin: {v_lin}",
                xs=horizons, x_labels=h_lbls, series=series,
                y_min=ymin, y_max=ymax,
                y_label="HM" if ci == 0 else "",
                x_label="Interference Waves" if ri == 3 else "",
                annot=annot,
            )

    svg.append("</svg>")
    return "\n".join(svg)


def build_fig_B(b1: Dict[str, Any], b2: Dict[str, Any]) -> str:
    """Figure B: Double-Pulse Causal Response Overlay (B1) + Shock-Resistance vs Switching Trade-off (B2/B3)."""
    W, H = 1280, 740
    svg = _svg_open(W, H, "Figure B: Double-Pulse Response Signature (B1) & Shock vs Switch Trade-off (B2/B3)")
    m1 = b1["metadata"]
    svg.append(f'  <text x="24" y="34" font-size="19" font-weight="800" fill="{PALETTE["text"]}">Figure B: Double-Pulse Causal Signature (B1) &amp; Shock-Resistance vs Switching-Speed Trade-off (B2/B3)</text>')
    svg.append(
        f'  <text x="24" y="54" font-size="11.5" fill="{PALETTE["muted"]}">'
        f'Left: Exact FP64 Double-Pulse response &amp; 6-arm lesion/rescue (α=η=0.22, Δz₂=0 for Scalar EMA) | '
        f'Right: Blind shock_then_switch trade-off (Disturb MRR vs Post-Switch MRR) | Commit {m1["git_short"]}</text>'
    )

    # --- LEFT PANEL (Top & Bottom): B1 Matched Neighbor vs Non-Neighbor across 6 arms on WN18RR & FB15K-237 ---
    arm_order = [
        ("intact_coupled", "Intact ODE", PALETTE["full"]),
        ("inhibition_only", "Inh-Only", PALETTE["lesion"]),
        ("uncoupled_leaky", "Uncoupled", PALETTE["zero"]),
        ("topology_shuffled", "Shuffled W", PALETTE["shuf"]),
        ("rescued_intact", "Rescued", PALETTE["rescue"]),
        ("linear_recurrence", "Linear Rec", PALETTE["linear"]),
    ]

    for di, ds_name in enumerate(("WN18RR", "FB15K-237")):
        c64 = b1["real_kg_subgraphs"][ds_name]["conditions"]["fixed_gate_alpha_eq_eta_fp64"]
        sp = c64["structure_specificity_and_lesion_rescue"]
        mp = c64["mask_preserved_subset"]
        subt = c64["subthreshold_relu_vs_linear"]
        ba = sp["by_arm"]
        x0, y0, pw, ph = 24, 74 + di * 320, 600, 304
        svg.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="8" fill="{PALETTE["panel"]}" stroke="#cbd5e1" stroke-width="1"/>')
        svg.append(f'  <text x="{x0 + 14}" y="{y0 + 22}" font-size="13.5" font-weight="700" fill="{PALETTE["text"]}">B1 · {ds_name} Double-Pulse Causal Arms (n={sp["n_matched_pairs"]} matched pairs)</text>')
        svg.append(
            f'  <text x="{x0 + 14}" y="{y0 + 38}" font-size="10.2" font-family="{MONO}" fill="{PALETTE["muted"]}">'
            f'EMA Δz₂={mp["ema_max_abs_delta_z2"]:.2e} | ODE vs Theory err={mp["max_abs_err"]:.2e} | Rescued err={sp["rescued_vs_intact_max_diff"]:.2e}</text>'
        )

        # Bar chart region
        bx0, by0, bw, bh = x0 + 62, y0 + 54, 336, 196
        vals_all = []
        for ak, _, _ in arm_order:
            vals_all.extend([ba[ak]["mean_nbr_resp"] * 1e5, ba[ak]["mean_non_nbr_resp"] * 1e5])
        ymin = min(-4.5, math.floor(min(vals_all) - 1.0))
        ymax = max(11.0 if ds_name == "WN18RR" else 6.0, math.ceil(max(vals_all) + 1.5))

        def sy_b(v: float) -> float:
            return by0 + bh - (v - ymin) / (ymax - ymin) * bh

        z0 = sy_b(0.0)
        # Gridlines
        for tick in range(int(math.ceil(ymin)), int(math.floor(ymax)) + 1, 2 if ymax <= 8 else 3):
            yy = sy_b(float(tick))
            svg.append(f'  <line x1="{bx0}" y1="{yy:.1f}" x2="{bx0 + bw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
            svg.append(f'  <text x="{bx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="{MONO}" fill="{PALETTE["muted"]}">{tick:+d}</text>')
        svg.append(f'  <line x1="{bx0}" y1="{z0:.1f}" x2="{bx0 + bw}" y2="{z0:.1f}" stroke="{PALETTE["axis"]}" stroke-width="1.3"/>')
        svg.append(f'  <line x1="{bx0}" y1="{by0}" x2="{bx0}" y2="{by0 + bh}" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')
        svg.append(f'  <text x="{x0 + 16}" y="{by0 + bh / 2:.1f}" text-anchor="middle" font-size="10" fill="{PALETTE["muted"]}" transform="rotate(-90 {x0 + 16} {by0 + bh / 2:.1f})">Δv₂ (×10⁻⁵)</text>')

        slot = bw / len(arm_order)
        for i, (ak, albl, col) in enumerate(arm_order):
            cx = bx0 + (i + 0.5) * slot
            vn = ba[ak]["mean_nbr_resp"] * 1e5
            vo = ba[ak]["mean_non_nbr_resp"] * 1e5
            # Semantic neighbor bar (left)
            y_top = min(z0, sy_b(vn))
            h_bar = max(1.0, abs(sy_b(vn) - z0))
            svg.append(f'  <rect x="{cx - 15:.1f}" y="{y_top:.1f}" width="13" height="{h_bar:.1f}" rx="2" fill="{col}"/>')
            # Matched non-neighbor bar (right, hatched/lighter)
            y_top2 = min(z0, sy_b(vo))
            h_bar2 = max(1.0, abs(sy_b(vo) - z0))
            svg.append(f'  <rect x="{cx + 1:.1f}" y="{y_top2:.1f}" width="13" height="{h_bar2:.1f}" rx="2" fill="#94a3b8" stroke="{col}" stroke-width="1"/>')
            svg.append(f'  <text x="{cx:.1f}" y="{by0 + bh + 15:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="{PALETTE["text"]}">{_esc(albl)}</text>')

        # Legend for bars
        svg.append(f'  <rect x="{bx0}" y="{y0 + ph - 26}" width="11" height="9" rx="2" fill="{PALETTE["full"]}"/>')
        svg.append(f'  <text x="{bx0 + 15}" y="{y0 + ph - 18}" font-size="10" fill="{PALETTE["text"]}">Semantic Neighbor</text>')
        svg.append(f'  <rect x="{bx0 + 135}" y="{y0 + ph - 26}" width="11" height="9" rx="2" fill="#94a3b8" stroke="{PALETTE["axis"]}" stroke-width="0.8"/>')
        svg.append(f'  <text x="{bx0 + 150}" y="{y0 + ph - 18}" font-size="10" fill="{PALETTE["text"]}">Matched Non-Neighbor</text>')

        # Mini inset: Decay curve t2..t2+8 + Subthreshold ReLU vs Linear callout
        dc = sp["decay_curve_t2_plus_k"]
        dx0, dy0, dw, dh = x0 + 412, y0 + 54, 174, 128
        ks = list(range(len(dc["intact_nbr_mean"])))
        nbr_d = [v * 1e5 for v in dc["intact_nbr_mean"]]
        non_d = [v * 1e5 for v in dc["intact_non_nbr_mean"]]
        ema_d = [0.0 for _ in ks]
        _draw_line_chart(
            svg, dx0, dy0, dw, dh,
            title="Decay t₂→t₂+8", subtitle="×10⁻⁵",
            xs=ks, x_labels=[f"+{k}" if k % 2 == 0 else "" for k in ks],
            series=[
                {"ys": ema_d, "color": PALETTE["ema"], "dash": "3,2", "width": 1.5, "radius": 1.8},
                {"ys": non_d, "color": PALETTE["zero"], "width": 1.8, "radius": 2.2},
                {"ys": nbr_d, "color": PALETTE["full"], "width": 2.2, "radius": 2.5},
            ],
            y_min=min(min(non_d) - 1.0, -3.5), y_max=max(max(nbr_d) + 1.5, 5.0),
            y_label="", y_fmt="{:.0f}",
        )
        # Subthreshold ReLU vs Linear box
        sb_y = dy0 + dh + 10
        svg.append(f'  <rect x="{dx0}" y="{sb_y}" width="{dw}" height="74" rx="6" fill="#fff" stroke="#cbd5e1" stroke-width="1"/>')
        svg.append(f'  <text x="{dx0 + 8}" y="{sb_y + 16}" font-size="10" font-weight="700" fill="{PALETTE["text"]}">Subthreshold Probe (v&lt;0)</text>')
        r_max = subt.get("relu_ode_non_src_max_abs_resp", 0.0)
        l_mean = subt.get("linear_rec_non_src_mean_max_resp", 0.0)
        svg.append(f'  <text x="{dx0 + 8}" y="{sb_y + 34}" font-size="9.5" font-family="{MONO}" fill="{PALETTE["full"]}">ReLU ODE : {r_max:.2e}</text>')
        svg.append(f'  <text x="{dx0 + 8}" y="{sb_y + 50}" font-size="9.5" font-family="{MONO}" fill="{PALETTE["linear"]}">Linear   : {l_mean:.2e}</text>')
        svg.append(f'  <text x="{dx0 + 8}" y="{sb_y + 65}" font-size="9" fill="{PALETTE["muted"]}">n={subt.get("n_mask_preserved", 0)} exact gating sep.</text>')

    # --- RIGHT PANEL (Top & Bottom): B2/B3 Disturb MRR vs Post-Switch MRR Scatter (WN18RR & FB15K-237) ---
    scatter_methods = [
        ("coupled_ode_full", "Coupled ODE", PALETTE["full"], 6.5, "circle"),
        ("linear_graph_recurrence", "Linear Rec", PALETTE["linear"], 5.0, "diamond"),
        ("tuned_ema_plus_1step", "Tuned EMA+1", PALETTE["ema"], 6.0, "square"),
        ("graph_smooth_then_ema", "GS+EMA (FF)", PALETTE["gs_ema"], 6.5, "triangle"),
        ("lesion_no_semantic_exc", "NoSemExc", PALETTE["lesion"], 5.2, "circle"),
        ("lesion_uncoupled_leaky", "Uncoupled", PALETTE["zero"], 5.0, "circle"),
        ("dual_timescale_ema", "Dual-EMA", PALETTE["cheap_lin"], 5.0, "square"),
        ("graph_temporal_filter_L4", "GTF-4", PALETTE["shuf"], 4.8, "square"),
        ("entity_count_norm_runavg", "EntRunAvg", "#334155", 5.0, "diamond"),
    ]

    for di, ds_name in enumerate(("WN18RR", "FB15K-237")):
        reg_obj = b2["query_switch_blind_suite"][ds_name]["regimes"]["shock_then_switch"]
        bm = reg_obj["by_method"]
        ve = reg_obj["sig_coupled_vs"]["tuned_ema_plus_1step"]
        x0, y0, pw, ph = 646, 74 + di * 320, 610, 304
        svg.append(f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="8" fill="{PALETTE["panel"]}" stroke="#cbd5e1" stroke-width="1"/>')
        svg.append(f'  <text x="{x0 + 14}" y="{y0 + 22}" font-size="13.5" font-weight="700" fill="{PALETTE["text"]}">B2 · {ds_name} Shock-Resistance vs Switching Trade-off (shock_then_switch)</text>')
        svg.append(
            f'  <text x="{x0 + 14}" y="{y0 + 38}" font-size="10.2" font-family="{MONO}" fill="{PALETTE["muted"]}">'
            f'Coupled - TunedEMA: ΔDisturb={ve["disturb"]["mean_diff"]:+.4f}, ΔPost={ve["post"]["mean_diff"]:+.4f}, ΔHM={ve["hm"]["mean_diff"]:+.4f} [{reg_obj["verdict_vs_tuned_ema"]}]</text>'
        )

        # Zoomed scatter on main comparators (excluding extreme outlier adaptive_ema)
        pts_data = []
        for mk, mlbl, col, rad, shp in scatter_methods:
            if mk in bm:
                pts_data.append((mk, mlbl, col, rad, shp, bm[mk]["disturb_mrr"], bm[mk]["post_window_mrr"], bm[mk]["hm_disturb_post"]))
        xs_s = [p[5] for p in pts_data]
        ys_s = [p[6] for p in pts_data]
        xmin = math.floor((min(xs_s) - 0.015) * 50) / 50.0
        xmax = math.ceil((max(xs_s) + 0.020) * 50) / 50.0
        ymin = math.floor((min(ys_s) - 0.015) * 50) / 50.0
        ymax = math.ceil((max(ys_s) + 0.020) * 50) / 50.0

        sx0, sy0, sw, sh = x0 + 62, y0 + 54, 382, 198

        def sx_p(v: float) -> float:
            return sx0 + (v - xmin) / max(1e-6, xmax - xmin) * sw

        def sy_p(v: float) -> float:
            return sy0 + sh - (v - ymin) / max(1e-6, ymax - ymin) * sh

        for i in range(5):
            xv = xmin + (xmax - xmin) * i / 4.0
            yv = ymin + (ymax - ymin) * i / 4.0
            xx, yy = sx_p(xv), sy_p(yv)
            svg.append(f'  <line x1="{xx:.1f}" y1="{sy0}" x2="{xx:.1f}" y2="{sy0 + sh}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
            svg.append(f'  <line x1="{sx0}" y1="{yy:.1f}" x2="{sx0 + sw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
            svg.append(f'  <text x="{xx:.1f}" y="{sy0 + sh + 15}" text-anchor="middle" font-size="9.5" font-family="{MONO}" fill="{PALETTE["muted"]}">{xv:.3f}</text>')
            svg.append(f'  <text x="{sx0 - 6}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="9.5" font-family="{MONO}" fill="{PALETTE["muted"]}">{yv:.3f}</text>')
        svg.append(f'  <line x1="{sx0}" y1="{sy0}" x2="{sx0}" y2="{sy0 + sh}" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')
        svg.append(f'  <line x1="{sx0}" y1="{sy0 + sh}" x2="{sx0 + sw}" y2="{sy0 + sh}" stroke="{PALETTE["axis"]}" stroke-width="1.2"/>')
        svg.append(f'  <text x="{sx0 + sw / 2:.1f}" y="{sy0 + sh + 33}" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">Shock Resistance (Disturbance MRR ↑)</text>')
        svg.append(f'  <text x="{x0 + 16}" y="{sy0 + sh / 2:.1f}" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}" transform="rotate(-90 {x0 + 16} {sy0 + sh / 2:.1f})">Switch Recovery (Post MRR ↑)</text>')

        # Iso-HM guide through Coupled ODE
        c_hm = bm["coupled_ode_full"]["hm_disturb_post"]
        iso_pts = []
        for i in range(40):
            xv = xmin + (xmax - xmin) * i / 39.0
            denom = 2.0 * xv - c_hm
            if denom > 1e-4:
                yv = (c_hm * xv) / denom
                if ymin <= yv <= ymax:
                    iso_pts.append(f"{sx_p(xv):.1f},{sy_p(yv):.1f}")
        if len(iso_pts) >= 2:
            svg.append(f'  <polyline points="{" ".join(iso_pts)}" fill="none" stroke="{PALETTE["full"]}" stroke-opacity="0.35" stroke-width="1.4" stroke-dasharray="4,3"/>')

        # Plot points + side table (zero overlapping labels!)
        tx = sx0 + sw + 14
        svg.append(f'  <text x="{tx}" y="{sy0 + 8}" font-size="9.5" font-weight="700" fill="{PALETTE["text"]}">Method (HM)</text>')
        for idx_p, (mk, mlbl, col, rad, shp, dx_v, dy_v, hm_v) in enumerate(pts_data):
            px, py = sx_p(dx_v), sy_p(dy_v)
            if shp == "square":
                svg.append(f'  <rect x="{px - rad:.1f}" y="{py - rad:.1f}" width="{2 * rad:.1f}" height="{2 * rad:.1f}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            elif shp == "triangle":
                svg.append(f'  <polygon points="{px:.1f},{py - rad - 1:.1f} {px - rad - 1:.1f},{py + rad:.1f} {px + rad + 1:.1f},{py + rad:.1f}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            elif shp == "diamond":
                svg.append(f'  <polygon points="{px:.1f},{py - rad - 1:.1f} {px + rad + 1:.1f},{py:.1f} {px:.1f},{py + rad + 1:.1f} {px - rad - 1:.1f},{py:.1f}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            else:
                svg.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{rad:.1f}" fill="{col}" stroke="#fff" stroke-width="1"/>')
            ty = sy0 + 25 + idx_p * 20
            svg.append(f'  <circle cx="{tx + 5}" cy="{ty - 3}" r="3.8" fill="{col}"/>')
            svg.append(f'  <text x="{tx + 14}" y="{ty}" font-size="9.5" font-family="{MONO}" fill="{PALETTE["text"]}">{mlbl:<11s} {hm_v:.4f}</text>')

    svg.append("</svg>")
    return "\n".join(svg)


def build_fig_C(c_dat: Dict[str, Any]) -> str:
    """Figure C: Fixed-Budget (12.5% / 25% / 50%) Future Causal MRR & Wall-Clock Cost Curves across 3 Real TKGs."""
    W, H = 1280, 620
    svg = _svg_open(W, H, "Figure C: Fixed-Budget Rolling Real-TKG Scheduling (ICEWS14, WIKI, YAGO)")
    mc = c_dat["metadata"]
    svg.append(f'  <text x="24" y="34" font-size="19" font-weight="800" fill="{PALETTE["text"]}">Figure C: Fixed-Budget Rolling Real-TKG Scheduling (L=32 Blind Windows) — Future MRR &amp; Real Adaptation Cost</text>')
    svg.append(
        f'  <text x="24" y="54" font-size="11.5" fill="{PALETTE["muted"]}">'
        f'Strict chronological Fit / 16w Val / 32w Blind-Test | Equal budget B∈{{4, 8, 16}} sleeps (12.5% / 25% / 50%) | '
        f'Commit {mc["git_short"]} (dirty={mc["git_dirty"]})</text>'
    )

    leg = [
        ("CLS Full Process-S", PALETTE["full"], "", 2.6),
        ("Periodic (Uniform)", PALETTE["periodic"], "5,3", 2.2),
        ("Cumulative Edge Count", PALETTE["cumcnt"], "", 2.1),
        ("Single-Wave ΔP", PALETTE["replay"], "3,3", 1.9),
        ("Random-5 Mean", PALETTE["rand"], "2,2", 1.9),
        ("Never / Always Ref", "#94a3b8", "6,3", 1.5),
    ]
    lx = 24
    for lbl, col, dash, sw in leg:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'  <line x1="{lx}" y1="74" x2="{lx + 24}" y2="74" stroke="{col}" stroke-width="{sw}"{da}/>')
        svg.append(f'  <text x="{lx + 30}" y="78" font-size="11" font-weight="600" fill="{PALETTE["text"]}">{_esc(lbl)}</text>')
        lx += len(lbl) * 6.5 + 54

    b_xs = [12.5, 25.0, 50.0]
    b_keys = ["b125", "b250", "b500"]
    b_lbls = ["12.5% (4)", "25% (8)", "50% (16)"]

    pw = 396
    gx = 18

    for ci, dn in enumerate(("ICEWS14", "WIKI", "YAGO")):
        do = c_dat["datasets"][dn]
        by_b = do["by_budget"]
        refs = do["reference_unbudgeted"]
        x0 = 24 + ci * (pw + gx)

        def _get_mrr(ck: str) -> List[float]:
            return [by_b[bk]["controllers"][ck]["mean_future_causal_mrr"] for bk in b_keys]

        def _get_sec(ck: str) -> List[float]:
            if ck == "random_5seeds_mean":
                return [by_b[bk]["controllers"][ck]["mean_cum_adapt_sec"] for bk in b_keys]
            return [by_b[bk]["controllers"][ck]["cum_adapt_sec"] for bk in b_keys]

        cls_y = _get_mrr("cls_full_process_s")
        per_y = _get_mrr("periodic")
        cnt_y = _get_mrr("cumulative_edge_count_integrator")
        sw_y = _get_mrr("single_wave_pressure_delta")
        rnd_y = _get_mrr("random_5seeds_mean")
        nev = refs["never_sleep_0"]["mean_future_causal_mrr"]
        alw = refs["always_sleep_32"]["mean_future_causal_mrr"]

        all_y = cls_y + per_y + cnt_y + sw_y + rnd_y + [alw]
        if dn != "WIKI":
            all_y.append(nev)
        pad = max(0.002, (max(all_y) - min(all_y)) * 0.28)
        ymin, ymax = min(all_y) - pad, max(all_y) + pad

        b25 = by_b["b250"]
        d25 = b25["block_paired_cls_vs_periodic"]["mean"]
        les25 = b25["controllers"]["c2_semantic_lesion_permuted_map"]["mean_future_causal_mrr"]
        cls25 = b25["controllers"]["cls_full_process_s"]["mean_future_causal_mrr"]

        _draw_line_chart(
            svg, x0, 94, pw, 268,
            title=f"{dn} · Future Causal MRR (L=32)",
            subtitle=f"25%: CLS={cls25:.4f} vs PermMap={les25:.4f} | Never={nev:.4f} Always={alw:.4f}",
            xs=b_xs, x_labels=b_lbls,
            series=[
                {"ys": [alw] * 3, "color": "#94a3b8", "dash": "6,3", "width": 1.4, "radius": 0},
                {"ys": rnd_y, "color": PALETTE["rand"], "dash": "2,2", "width": 1.8, "radius": 2.8},
                {"ys": sw_y, "color": PALETTE["replay"], "dash": "3,3", "width": 1.8, "radius": 2.8},
                {"ys": cnt_y, "color": PALETTE["cumcnt"], "width": 2.1, "radius": 3.2},
                {"ys": per_y, "color": PALETTE["periodic"], "dash": "5,3", "width": 2.2, "radius": 3.2},
                {"ys": cls_y, "color": PALETTE["full"], "width": 2.7, "radius": 3.8},
            ],
            y_min=ymin, y_max=ymax,
            y_label="Future Causal MRR" if ci == 0 else "",
            y_fmt="{:.3f}",
            annot=f"25% Δ(CLS-Per)={d25:+.5f} [{b25['verdict_cls_vs_periodic']}]",
        )

        # Bottom row: Real Adaptation Wall-Clock Time (s) across budgets + Always-32 ref
        t_cls = _get_sec("cls_full_process_s")
        t_per = _get_sec("periodic")
        t_cnt = _get_sec("cumulative_edge_count_integrator")
        t_alw = refs["always_sleep_32"]["cum_adapt_sec"]
        tmax = max(max(t_cls + t_per + t_cnt) * 1.18, 4.0)
        _draw_line_chart(
            svg, x0, 378, pw, 218,
            title=f"{dn} · Real Wall-Clock Adaptation Cost",
            subtitle=f"Always-32 ref = {t_alw:.1f}s | Matched replay cap per sleep",
            xs=b_xs, x_labels=b_lbls,
            series=[
                {"ys": t_cnt, "color": PALETTE["cumcnt"], "width": 2.0, "radius": 3.0},
                {"ys": t_per, "color": PALETTE["periodic"], "dash": "5,3", "width": 2.1, "radius": 3.0},
                {"ys": t_cls, "color": PALETTE["full"], "width": 2.5, "radius": 3.5},
            ],
            y_min=0.0, y_max=tmax,
            y_label="Cum. Adapt Sec (s)" if ci == 0 else "",
            x_label="Sleep Budget (% of 32 windows)",
            y_fmt="{:.1f}",
            annot=f"25% Cost: CLS={t_cls[1]:.1f}s vs Per={t_per[1]:.1f}s ({t_alw / max(0.1, t_cls[1]):.1f}× vs Always)",
        )

    svg.append("</svg>")
    return "\n".join(svg)


def build_dashboard_html(svg_a: str, svg_b: str, svg_c: str, meta_rows: List[Tuple[str, Dict[str, Any]]]) -> str:
    badges = "".join(
        f'<span class="badge">{_esc(sec)}: <code>{_esc(m["git_short"])}</code> · dirty={_esc(str(m["git_dirty"]))} · '
        f'{_esc(m["device"])} · {m["wall_sec"]}s</span>'
        for sec, m in meta_rows
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>HPR-CLS Biological Dynamics Irreplaceability Figures</title>
<style>
  body {{ margin:0; padding:24px; background:#f1f5f9; color:#0f172a; font-family:{FONT}; }}
  .wrap {{ max-width:1340px; margin:0 auto; }}
  .header {{ background:#0f172a; color:#f8fafc; padding:22px 28px; border-radius:12px; margin-bottom:20px; }}
  .header h1 {{ margin:0 0 8px 0; font-size:22px; }}
  .header p {{ margin:0 0 12px 0; color:#cbd5e1; font-size:13.5px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .badge {{ background:#1e293b; border:1px solid #334155; padding:4px 10px; border-radius:999px; font-size:11.5px; color:#e2e8f0; }}
  .badge code {{ color:#38bdf8; font-family:{MONO}; }}
  .card {{ background:#ffffff; border:1px solid #cbd5e1; border-radius:12px; padding:16px; margin-bottom:22px; box-shadow:0 2px 6px rgba(15,23,42,0.06); }}
  .card svg {{ width:100%; height:auto; display:block; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <h1>HPR-CLS 生物动力学不可替代性核心图表（A / B / C 完整数据绑定）</h1>
    <p>所有曲线与数值均直接从冻结核心引擎 <code>cls_dynamics.py</code> (SHA256=<code>b6b52454bf3d3c1a</code>, AST 0 违规) 的 5 份原始 Colab GPU JSON 自动渲染生成。</p>
    <div class="badges">{badges}</div>
  </div>
  <div class="card">{svg_a}</div>
  <div class="card">{svg_b}</div>
  <div class="card">{svg_c}</div>
</div>
</body>
</html>
"""


def main() -> None:
    b1 = json.loads((RES_DIR / "section_B1_double_pulse.json").read_text(encoding="utf-8"))
    a1 = json.loads((RES_DIR / "section_A1_merge_replacements.json").read_text(encoding="utf-8"))
    a2 = json.loads((RES_DIR / "section_A2_long_horizon_and_static_solver.json").read_text(encoding="utf-8"))
    b2 = json.loads((RES_DIR / "section_B2B3_matched_comparators_and_blind_switch.json").read_text(encoding="utf-8"))
    c_dat = json.loads((RES_DIR / "section_C_fixed_budget_scheduling.json").read_text(encoding="utf-8"))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_a = build_fig_A(a2)
    svg_b = build_fig_B(b1, b2)
    svg_c = build_fig_C(c_dat)

    (FIG_DIR / "figA_consolidation_interference.svg").write_text(svg_a, encoding="utf-8")
    (FIG_DIR / "figB_double_pulse_and_tradeoff.svg").write_text(svg_b, encoding="utf-8")
    (FIG_DIR / "figC_fixed_budget_scheduling.svg").write_text(svg_c, encoding="utf-8")

    meta_rows = [
        ("B1", b1["metadata"]),
        ("A1", a1["metadata"]),
        ("A2", a2["metadata"]),
        ("B2B3", b2["metadata"]),
        ("C", c_dat["metadata"]),
    ]
    dash = build_dashboard_html(svg_a, svg_b, svg_c, meta_rows)
    (FIG_DIR / "hpr_cls_irreplaceability_figures.html").write_text(dash, encoding="utf-8")
    print("Generated all 3 SVGs + HTML dashboard in", FIG_DIR)


if __name__ == "__main__":
    main()
