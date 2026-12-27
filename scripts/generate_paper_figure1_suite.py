#!/usr/bin/env python3
"""
Publication-Grade Methodological Figure 1 Generator Suite (3-Paper Portfolio)
=============================================================================
Generates high-resolution PNG (350 DPI) + editable Vector PDF & SVG Figure 1
schematics for the 3-Paper Mindfulness Smoking Cessation RCT Portfolio:

  - Paper 1: Longitudinal RCT, Two-Choice Smoking Cue Oddball & ERP Cascade
  - Paper 2: 3-Stage State-Trait rsEEG, 1/f E/I SpecParam, MSE/LZC & Microstates
  - Paper 3: Computational Psychiatry — Single-Trial EEG-Informed HDDM

Usage:
  python scripts/generate_paper_figure1_suite.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
import numpy as np


# ------------------------------------------------------------------------------
# Unified Journal Palette (Nature / Biological Psychiatry / NeuroImage style)
# ------------------------------------------------------------------------------
PAL = {
    "ink": "#0F172A",
    "sub": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "card_bg": "#FFFFFF",
    "header_bg": "#F8FAFC",
    "bmt": "#0D9488",          # Deep Teal (Mindfulness + STOP)
    "bmt_dark": "#0F766E",
    "bmt_light": "#CCFBF1",
    "bmt_soft": "#F0FDFA",
    "con": "#3B82F6",          # Royal/Slate Blue (Active Relaxation Control)
    "con_dark": "#1D4ED8",
    "con_light": "#DBEAFE",
    "smk": "#DC2626",          # Crimson (Smoking Cue / Craving Hyperexcitability)
    "smk_light": "#FEE2E2",
    "neu": "#64748B",          # Cool Slate (Neutral Cue)
    "neu_light": "#F1F5F9",
    "stop": "#D97706",         # Warm Amber (5-min Guided STOP Audio)
    "stop_light": "#FEF3C7",
    "purple": "#7C3AED",       # Computational / Latent Parameter Accent
    "purple_light": "#EDE9FE",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "pdf.fonttype": 42,        # Editable TrueType text in Adobe Illustrator
    "ps.fonttype": 42,
    "svg.fonttype": "none",    # Editable <text> elements in Inkscape/Illustrator
})


# ------------------------------------------------------------------------------
# Shared Vector Drawing Helpers
# ------------------------------------------------------------------------------
def add_panel_card(
    fig: plt.Figure,
    bbox: Tuple[float, float, float, float],
    letter: str,
    title: str,
    subtitle: str = "",
    accent_color: str = PAL["bmt_dark"],
) -> plt.Axes:
    """
    Create a crisp journal panel container in figure coordinates (x0, y0, w, h)
    with a bold letter badge, header bar, and return an inner [0,1]x[0,1] canvas Axes.
    """
    x0, y0, w, h = bbox
    bg = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor=PAL["card_bg"],
        edgecolor=PAL["border"],
        linewidth=1.0,
        zorder=1,
    )
    fig.patches.append(bg)

    hdr_h = 0.040
    hdr = FancyBboxPatch(
        (x0, y0 + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor=PAL["header_bg"],
        edgecolor=PAL["border"],
        linewidth=0.8,
        zorder=2,
    )
    fig.patches.append(hdr)

    badge_w = 0.020
    badge_h = 0.028
    badge = FancyBboxPatch(
        (x0 + 0.008, y0 + h - hdr_h + 0.006), badge_w, badge_h,
        boxstyle="round,pad=0.0,rounding_size=0.005",
        transform=fig.transFigure,
        facecolor=accent_color,
        edgecolor="none",
        zorder=3,
    )
    fig.patches.append(badge)
    fig.text(
        x0 + 0.008 + badge_w / 2,
        y0 + h - hdr_h + 0.006 + badge_h / 2,
        letter,
        ha="center", va="center",
        fontsize=11, fontweight="bold", color="white", zorder=4,
    )

    fig.text(
        x0 + 0.034, y0 + h - hdr_h / 2 + (0.0045 if subtitle else 0.0),
        title,
        ha="left", va="center",
        fontsize=10.1, fontweight="bold", color=PAL["ink"], zorder=4,
    )
    if subtitle:
        fig.text(
            x0 + 0.034, y0 + h - hdr_h / 2 - 0.011,
            subtitle,
            ha="left", va="center",
            fontsize=7.7, color=PAL["muted"], zorder=4,
        )

    pad_x = 0.010
    pad_bot = 0.010
    ax = fig.add_axes([x0 + pad_x, y0 + pad_bot, w - 2 * pad_x, h - hdr_h - pad_bot - 0.004], zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def rbox(
    ax: plt.Axes,
    x: float, y: float, w: float, h: float,
    fc: str = "#FFFFFF",
    ec: str = "#94A3B8",
    lw: float = 1.0,
    r: float = 0.02,
    ls: str = "-",
    alpha: float = 1.0,
    zorder: int = 3,
) -> FancyBboxPatch:
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: str = "#475569",
    lw: float = 1.3,
    rad: float = 0.0,
    style: str = "-|>,head_length=5,head_width=3",
    ls: str = "-",
    zorder: int = 4,
) -> FancyArrowPatch:
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_scalp_topomap(
    fig: plt.Figure,
    rect: Tuple[float, float, float, float],
    pattern_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    label: str = "",
    sublabel: str = "",
    cmap: str = "RdBu_r",
) -> plt.Axes:
    """Render an authentic 64-ch EEG scalp topography inset with nose, ears, contours, and sensors."""
    tax = fig.add_axes(rect, zorder=8)
    tax.set_aspect("equal")
    tax.axis("off")

    grid_n = 90
    gx = np.linspace(-1.0, 1.0, grid_n)
    gy = np.linspace(-1.0, 1.0, grid_n)
    XX, YY = np.meshgrid(gx, gy)
    RR = np.sqrt(XX**2 + YY**2)
    ZZ = pattern_fn(XX, YY)
    ZZ_masked = np.ma.masked_where(RR > 0.98, ZZ)

    vmax = max(np.max(np.abs(ZZ[RR <= 0.98])), 1e-6)
    tax.imshow(
        ZZ_masked,
        extent=(-1, 1, -1, 1),
        origin="lower",
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        interpolation="bicubic",
        zorder=2,
    )
    tax.contour(XX, YY, ZZ_masked, levels=5, colors="#1E293B", linewidths=0.45, alpha=0.45, zorder=3)

    nose = Polygon([(-0.16, 0.96), (0.0, 1.18), (0.16, 0.96)], closed=True,
                   facecolor="#F8FAFC", edgecolor="#1E293B", linewidth=1.0, zorder=1)
    ear_l = mpatches.Ellipse((-1.03, 0.0), 0.14, 0.36, facecolor="#F8FAFC", edgecolor="#1E293B", linewidth=0.9, zorder=1)
    ear_r = mpatches.Ellipse((1.03, 0.0), 0.14, 0.36, facecolor="#F8FAFC", edgecolor="#1E293B", linewidth=0.9, zorder=1)
    head = Circle((0, 0), 0.98, facecolor="none", edgecolor="#1E293B", linewidth=1.15, zorder=5)
    tax.add_patch(nose)
    tax.add_patch(ear_l)
    tax.add_patch(ear_r)
    tax.add_patch(head)

    pts = [
        (0, 0.68), (-0.35, 0.60), (0.35, 0.60),
        (-0.55, 0.25), (0, 0.32), (0.55, 0.25),
        (-0.65, -0.05), (0, 0.0), (0.65, -0.05),
        (-0.52, -0.38), (0, -0.36), (0.52, -0.38),
        (-0.32, -0.68), (0, -0.70), (0.32, -0.68),
    ]
    px, py = zip(*pts)
    tax.scatter(px, py, s=3.2, color="#0F172A", alpha=0.55, zorder=6)

    tax.set_xlim(-1.22, 1.22)
    tax.set_ylim(-1.18, 1.28)
    if label:
        tax.text(0, -1.26, label, ha="center", va="top", fontsize=7.6, fontweight="bold", color=PAL["ink"])
    if sublabel:
        tax.text(0, -1.53, sublabel, ha="center", va="top", fontsize=6.8, color=PAL["muted"])
    return tax


def save_all_formats(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==============================================================================
# PAPER 1: Clinical RCT + Smoking Cue-Reactivity Oddball ERP Cascade
# ==============================================================================
def build_paper1_figure1(out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.2, 10.2), facecolor="white")

    fig.text(
        0.02, 0.972,
        "Figure 1 | Randomized Active-Controlled Longitudinal Design, Dual-Stage Smoking Cue Oddball, and Spatiotemporal ERP Analysis",
        fontsize=12.4, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.text(
        0.02, 0.950,
        "Paper 1 Methodological Overview  •  Brief Mindfulness Training (BMT + 'STOP') vs. Active Relaxation Control (CON)  •  6 Clinical Waves / 5 EEG Waves",
        fontsize=8.8, color=PAL["muted"], ha="left", va="center",
    )

    # Panel A: Top full-width (6 Clinical Waves / 5 EEG Waves over 24 Weeks; Week 4 Scales-Only, No Week 8)
    axA = add_panel_card(
        fig, (0.02, 0.675, 0.96, 0.258), "A",
        "Randomized Active-Controlled Longitudinal Trial Architecture (N = 90 Smokers, 6 Clinical Waves / 5 EEG Waves, 24 Weeks)",
        "Pre-registered parallel-group RCT: Week 4 (1M) assesses clinical scales only (no EEG); Week 8 has no clinical or EEG assessment",
        accent_color=PAL["bmt_dark"],
    )

    rbox(axA, 0.012, 0.20, 0.125, 0.62, fc="#F8FAFC", ec=PAL["border"], lw=1.1, r=0.025)
    axA.text(0.0745, 0.67, "Adult Smokers", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAL["ink"])
    axA.text(0.0745, 0.51, "N = 90\n1:1 Stratified\nRandomization", ha="center", va="center", fontsize=7.8, color=PAL["sub"])
    axA.text(0.0745, 0.30, "FTND • QSU-Brief\nCPD • 64-ch EEG", ha="center", va="center", fontsize=7.2, color=PAL["muted"])

    rbox(axA, 0.168, 0.54, 0.155, 0.32, fc=PAL["bmt_soft"], ec=PAL["bmt"], lw=1.4, r=0.025)
    axA.text(0.2455, 0.75, "Experimental Arm: BMT", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["bmt_dark"])
    axA.text(0.2455, 0.62, "Brief Mindfulness + 'STOP'\n(n = 45; Decentering & Urge Surfing)", ha="center", va="center", fontsize=7.2, color=PAL["sub"])

    rbox(axA, 0.168, 0.14, 0.155, 0.32, fc="#EFF6FF", ec=PAL["con"], lw=1.4, r=0.025)
    axA.text(0.2455, 0.35, "Active Control Arm: CON", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PAL["con_dark"])
    axA.text(0.2455, 0.22, "Progressive Muscle Relaxation\n(n = 45; Time- & Attention-Matched)", ha="center", va="center", fontsize=7.2, color=PAL["sub"])

    arrow(axA, (0.138, 0.58), (0.166, 0.69), color=PAL["bmt_dark"], lw=1.4)
    arrow(axA, (0.138, 0.42), (0.166, 0.31), color=PAL["con_dark"], lw=1.4)

    tx0, tx1 = 0.365, 0.965
    ty = 0.48
    rbox(axA, 0.348, 0.12, 0.212, 0.78, fc="#F0FDFA", ec="#99F6E4", lw=0.9, r=0.02, zorder=1)
    axA.text(0.454, 0.84, "Acute Intervention Phase (0–2 Weeks)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["bmt_dark"])

    rbox(axA, 0.570, 0.12, 0.414, 0.78, fc="#F8FAFC", ec="#E2E8F0", lw=0.9, r=0.02, zorder=1)
    axA.text(0.777, 0.84, "Longitudinal Maintenance & Relapse Surveillance Phase (4–24 Weeks)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["sub"])

    # Solid timeline segments + dashed unassessed interval across Week 8 (between Week 4 and Week 12)
    axA.plot([tx0, 0.630], [ty, ty], color="#475569", lw=2.2, zorder=3)
    axA.plot([0.630, 0.805], [ty, ty], color="#94A3B8", lw=1.8, ls="--", zorder=3)
    axA.plot([0.805, tx1], [ty, ty], color="#475569", lw=2.2, zorder=3)
    arrow(axA, (tx1 - 0.01, ty), (tx1 + 0.016, ty), color="#475569", lw=2.0)

    # Explicit visual note at Week 8 gap so reviewers see zero hidden missingness
    axA.text(0.718, ty + 0.09, "Unassessed Interval\n(No Scales / No EEG at Wk 8)",
             ha="center", va="center", fontsize=6.6, color="#64748B", style="italic")

    waves = [
        ("W0", "Baseline", "Week 0", "eeg_key"),
        ("W1", "Training", "Week 1", "eeg_std"),
        ("W2", "Post-Tx", "Week 2", "eeg_key"),
        ("W3", "1M Follow-Up", "Week 4", "scales_only"),
        ("W4", "3M Follow-Up", "Week 12", "eeg_key"),
        ("W5", "6M Follow-Up", "Week 24", "eeg_key"),
    ]
    xs = [0.382, 0.458, 0.534, 0.625, 0.815, 0.932]
    for (wcode, wname, wwk, wmode), xw in zip(waves, xs):
        if wmode == "eeg_key":
            col, fc_dot, badge_fc, ls_b = PAL["bmt_dark"], PAL["bmt_dark"], "white", "-"
            badge_txt = "EEG + Craving\n+ CPD"
            rad_pt = 0.014
        elif wmode == "eeg_std":
            col, fc_dot, badge_fc, ls_b = PAL["con"], "white", "white", "-"
            badge_txt = "EEG +\nScales"
            rad_pt = 0.011
        else:
            # Week 4 (1M): Scales Only (No EEG)
            col, fc_dot, badge_fc, ls_b = PAL["stop"], PAL["stop_light"], PAL["stop_light"], "--"
            badge_txt = "Scales Only\n(No EEG)"
            rad_pt = 0.012

        circ = Circle((xw, ty), rad_pt, facecolor=fc_dot, edgecolor=col, linewidth=2.0, zorder=5)
        axA.add_patch(circ)
        axA.text(xw, ty + 0.15, f"{wcode}: {wname}", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["ink"])
        axA.text(xw, ty + 0.07, wwk, ha="center", va="center", fontsize=7.1, color=PAL["muted"])
        bw = 0.084 if wmode == "scales_only" else 0.070
        rbox(axA, xw - bw / 2, ty - 0.28, bw, 0.18, fc=badge_fc, ec=col, lw=1.1, ls=ls_b, r=0.015, zorder=4)
        axA.text(xw, ty - 0.19, badge_txt, ha="center", va="center", fontsize=6.7,
                 fontweight="bold" if wmode == "scales_only" else "normal",
                 color=col if wmode == "scales_only" else PAL["sub"], zorder=5)

    arrow(axA, (0.325, 0.69), (0.348, 0.56), color=PAL["bmt_dark"], lw=1.3)
    arrow(axA, (0.325, 0.31), (0.348, 0.41), color=PAL["con_dark"], lw=1.3)

    # --------------------------------------------------------------------------
    # Panel B: Bottom-Left (Two-Choice Smoking Cue Oddball & STOP Session Flow)
    # --------------------------------------------------------------------------
    axB = add_panel_card(
        fig, (0.02, 0.035, 0.315, 0.618), "B",
        "Dual-Stage Two-Choice Oddball & 'STOP'",
        "800 trials/visit bracketing 5-min guided mindfulness audio",
        accent_color=PAL["stop"],
    )

    axB.text(0.50, 0.945, "Within-Visit Continuous BioSemi .bdf Structure (~45 min)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PAL["ink"])
    stages_b = [
        (0.03, 0.14, "rs1\n5m", "#E2E8F0", PAL["sub"]),
        (0.185, 0.26, "Pre-STOP Oddball\n2 Blocks (400 trials)", "#FEE2E2", PAL["smk"]),
        (0.46, 0.16, "'STOP'\nAudio 5m", PAL["stop_light"], PAL["stop"]),
        (0.635, 0.26, "Post-STOP Oddball\n2 Blocks (400 trials)", PAL["bmt_light"], PAL["bmt_dark"]),
        (0.91, 0.065, "rs2", "#E2E8F0", PAL["sub"]),
    ]
    for sx, sw, stxt, sfc, sec in stages_b:
        rbox(axB, sx, 0.79, sw, 0.115, fc=sfc, ec=sec, lw=1.2, r=0.018)
        axB.text(sx + sw / 2, 0.847, stxt, ha="center", va="center", fontsize=6.9, fontweight="bold", color=sec)

    arrow(axB, (0.315, 0.78), (0.765, 0.78), color=PAL["stop"], lw=1.3, rad=0.18)
    axB.text(0.54, 0.702, "Acute State Buffering:  ΔSTOP = Post − Pre", ha="center", va="center",
             fontsize=7.5, fontweight="bold", color=PAL["stop"], zorder=8,
             bbox=dict(boxstyle="round,pad=0.22", facecolor=PAL["stop_light"], edgecolor=PAL["stop"], lw=0.8))

    axB.plot([0.04, 0.96], [0.645, 0.645], color="#E2E8F0", lw=1.0, ls="--")
    axB.text(0.50, 0.608, "Single-Trial Two-Choice Cue-Reactivity Sequence (4:1 Ratio)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PAL["ink"])

    rbox(axB, 0.05, 0.42, 0.24, 0.14, fc="#1E293B", ec="#0F172A", lw=1.2, r=0.018)
    axB.text(0.17, 0.49, "+", ha="center", va="center", fontsize=16, fontweight="bold", color="white")
    axB.text(0.17, 0.385, "Fixation\n(500 ms)", ha="center", va="top", fontsize=7.2, color=PAL["sub"])

    rbox(axB, 0.36, 0.43, 0.28, 0.145, fc="#334155", ec=PAL["neu"], lw=1.5, r=0.018)
    rbox(axB, 0.40, 0.455, 0.20, 0.095, fc="#E2E8F0", ec="#94A3B8", lw=0.9, r=0.012)
    axB.text(0.50, 0.502, "Neutral Object\n(Standard 80%)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["ink"])
    axB.text(0.50, 0.415, "Trigger 50 (n=320/stage)", ha="center", va="top", fontsize=6.9, color=PAL["muted"])

    rbox(axB, 0.36, 0.20, 0.28, 0.155, fc="#450A0A", ec=PAL["smk"], lw=1.8, r=0.018)
    rbox(axB, 0.40, 0.228, 0.20, 0.10, fc=PAL["smk_light"], ec=PAL["smk"], lw=1.0, r=0.012)
    axB.text(0.50, 0.278, "Smoking Cue\n(Deviant 20%)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=PAL["smk"])
    axB.text(0.50, 0.185, "Trigger 49 (n=80/stage)", ha="center", va="top", fontsize=6.9, fontweight="bold", color=PAL["smk"])

    arrow(axB, (0.295, 0.50), (0.355, 0.50), color=PAL["neu"], lw=1.3)
    arrow(axB, (0.295, 0.47), (0.355, 0.29), color=PAL["smk"], lw=1.4)

    rbox(axB, 0.70, 0.28, 0.26, 0.23, fc="#F8FAFC", ec="#64748B", lw=1.2, r=0.02)
    axB.text(0.83, 0.465, "Two-Choice Key", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    axB.text(0.83, 0.395, "Key 1: Neutral\nKey 2: Smoking\n(≤1000 ms + ITI)", ha="center", va="center", fontsize=7.0, color=PAL["sub"])
    axB.text(0.83, 0.308, "51: Correct | 52: Error", ha="center", va="center", fontsize=6.7, fontweight="bold", color=PAL["bmt_dark"])

    arrow(axB, (0.645, 0.49), (0.695, 0.42), color=PAL["neu"], lw=1.2)
    arrow(axB, (0.645, 0.28), (0.695, 0.36), color=PAL["smk"], lw=1.3)

    rbox(axB, 0.04, 0.025, 0.92, 0.115, fc="#F0FDFA", ec=PAL["bmt"], lw=1.0, r=0.018)
    axB.text(
        0.50, 0.082,
        "Forensic QC & Equal-Trial Calibration:\n"
        "• Dual-Stream Picard ICA (1.0 Hz fit ➔ 0.1–30 Hz ERP slow-wave lock)\n"
        "• 4:1 Equal-Trial Subsampling Bootstrap prevents oddball SNR bias",
        ha="center", va="center", fontsize=6.9, color=PAL["ink"],
    )

    # --------------------------------------------------------------------------
    # Panel C: Bottom-Center (ERP 4-Component Waveform + Scalp Topographies)
    # --------------------------------------------------------------------------
    add_panel_card(
        fig, (0.350, 0.035, 0.345, 0.618), "C",
        "Cue-Evoked ERP Cascade & Scalp Topographies",
        "P200/N200 frontocentral control ➔ P300/LPP centroparietal craving salience",
        accent_color=PAL["smk"],
    )

    w_ax = fig.add_axes([0.392, 0.095, 0.285, 0.345], zorder=6)
    t_ms = np.linspace(-200, 1000, 600)

    def _gauss(t: np.ndarray, mu: float, sig: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((t - mu) / sig) ** 2)

    neu_erp = (
        _gauss(t_ms, 105, 22, 1.4)
        - _gauss(t_ms, 145, 20, 1.1)
        + _gauss(t_ms, 200, 32, 2.3)
        - _gauss(t_ms, 265, 28, 1.8)
        + _gauss(t_ms, 385, 58, 3.6)
        + _gauss(t_ms, 590, 150, 2.1)
        + _gauss(t_ms, 830, 140, 1.2)
    )
    smk_erp = (
        _gauss(t_ms, 105, 22, 1.6)
        - _gauss(t_ms, 145, 20, 1.2)
        + _gauss(t_ms, 198, 32, 3.5)
        - _gauss(t_ms, 262, 26, 3.1)
        + _gauss(t_ms, 395, 62, 6.8)
        + _gauss(t_ms, 600, 155, 5.4)
        + _gauss(t_ms, 845, 150, 3.7)
    )
    diff_erp = smk_erp - neu_erp

    w_ax.axvspan(150, 250, color="#FEF3C7", alpha=0.45, zorder=1)
    w_ax.axvspan(250, 320, color="#DBEAFE", alpha=0.40, zorder=1)
    w_ax.axvspan(320, 500, color="#FEE2E2", alpha=0.42, zorder=1)
    w_ax.axvspan(500, 1000, color="#FCE7F3", alpha=0.38, zorder=1)

    w_ax.axhline(0, color="#64748B", lw=0.8, zorder=2)
    w_ax.axvline(0, color="#0F172A", lw=1.0, ls="--", zorder=2)

    w_ax.fill_between(t_ms, neu_erp, smk_erp, where=(t_ms >= 300), color=PAL["smk"], alpha=0.14, label="ΔCue Salience (Smk − Neu)")
    w_ax.fill_between(t_ms, smk_erp - 0.42, smk_erp + 0.42, color=PAL["smk"], alpha=0.15)
    w_ax.fill_between(t_ms, neu_erp - 0.35, neu_erp + 0.35, color=PAL["neu"], alpha=0.15)

    w_ax.plot(t_ms, smk_erp, color=PAL["smk"], lw=2.2, label="Smoking Cue (Deviant)", zorder=5)
    w_ax.plot(t_ms, neu_erp, color=PAL["neu"], lw=1.9, label="Neutral Cue (Standard)", zorder=4)
    w_ax.plot(t_ms, diff_erp, color=PAL["bmt_dark"], lw=1.6, ls="-.", label="ΔCue Difference Wave", zorder=4)

    # Non-overlapping component labels placed directly above/below their true peaks
    w_ax.text(198, 4.25, "P200", fontsize=7.6, fontweight="bold", color="#B45309", ha="center")
    w_ax.text(266, -2.55, "N200", fontsize=7.6, fontweight="bold", color=PAL["con_dark"], ha="center")
    w_ax.text(418, 9.65, "P300", fontsize=8.0, fontweight="bold", color=PAL["smk"], ha="center")
    w_ax.text(745, 7.55, "Sustained LPP (400–1000 ms)", fontsize=7.6, fontweight="bold", color="#9D174D", ha="center")

    w_ax.set_xlim(-200, 1000)
    w_ax.set_ylim(-3.4, 10.6)
    w_ax.set_xlabel("Time Relative to Cue Onset (ms)", fontsize=8.2, fontweight="bold", color=PAL["ink"])
    w_ax.set_ylabel("Amplitude (μV)", fontsize=8.2, fontweight="bold", color=PAL["ink"])
    w_ax.tick_params(labelsize=7.5)
    w_ax.spines["top"].set_visible(False)
    w_ax.spines["right"].set_visible(False)
    w_ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    draw_scalp_topomap(
        fig, (0.372, 0.485, 0.085, 0.098),
        lambda x, y: 1.0 * np.exp(-((x) ** 2 + (y - 0.35) ** 2) / 0.32) - 0.35 * np.exp(-((x) ** 2 + (y + 0.55) ** 2) / 0.45),
        label="P200 (Fz/FCz)", sublabel="150–250 ms",
    )
    draw_scalp_topomap(
        fig, (0.480, 0.485, 0.085, 0.098),
        lambda x, y: -1.1 * np.exp(-((x) ** 2 + (y - 0.30) ** 2) / 0.26) + 0.4 * np.exp(-((x) ** 2 + (y + 0.45) ** 2) / 0.45),
        label="N200 (FCz)", sublabel="200–320 ms",
    )
    draw_scalp_topomap(
        fig, (0.588, 0.485, 0.085, 0.098),
        lambda x, y: 1.2 * np.exp(-((x) ** 2 + (y + 0.28) ** 2) / 0.36) - 0.3 * np.exp(-((x) ** 2 + (y - 0.65) ** 2) / 0.40),
        label="P300 / LPP (CPz/Pz)", sublabel="300–1000 ms",
    )

    # --------------------------------------------------------------------------
    # Panel D: Bottom-Right (5-EEG-Wave / 6-Scale-Wave MMRM & Longitudinal Mediation)
    # --------------------------------------------------------------------------
    axD = add_panel_card(
        fig, (0.710, 0.035, 0.270, 0.618), "D",
        "Longitudinal MMRM & Causal Mediation",
        "5-wave EEG trajectory & 1M/3M/6M lagged mediation",
        accent_color=PAL["con_dark"],
    )

    m_ax = fig.add_axes([0.752, 0.365, 0.210, 0.215], zorder=6)
    pos_x = np.array([0.0, 1.0, 2.0, 3.6, 5.2])
    con_traj = np.array([3.20, 2.85, 2.55, 2.82, 2.88])
    bmt_traj = np.array([3.18, 2.35, 1.52, 1.38, 1.35])

    m_ax.axvspan(-0.2, 2.18, color=PAL["bmt_soft"], alpha=0.8, zorder=1)
    m_ax.fill_between(pos_x, con_traj - 0.22, con_traj + 0.22, color=PAL["con"], alpha=0.16)
    m_ax.fill_between(pos_x, bmt_traj - 0.20, bmt_traj + 0.20, color=PAL["bmt"], alpha=0.20)
    m_ax.plot(pos_x, con_traj, "-o", color=PAL["con"], lw=2.0, ms=4.8, label="CON (Relaxation)")
    m_ax.plot(pos_x, bmt_traj, "-s", color=PAL["bmt_dark"], lw=2.2, ms=5.0, label="BMT (Mindfulness)")

    m_ax.annotate(
        "Group × Wave\nMMRM Effect",
        xy=(3.6, 1.40), xytext=(2.35, 2.12),
        fontsize=6.8, fontweight="bold", color=PAL["bmt_dark"],
        arrowprops=dict(arrowstyle="->", color=PAL["bmt_dark"], lw=1.0),
    )
    m_ax.set_xticks(pos_x)
    m_ax.set_xticklabels(["W0\n(0w)", "W1\n(1w)", "W2\n(2w)", "3M\n(12w)", "6M\n(24w)"], fontsize=6.8)
    m_ax.set_ylabel("ΔCue LPP (μV)", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    m_ax.set_title("5-Wave EEG Unstructured MMRM", fontsize=8.0, fontweight="bold", color=PAL["ink"], pad=5)
    m_ax.set_ylim(0.8, 3.7)
    m_ax.tick_params(axis="y", labelsize=7.0)
    m_ax.spines["top"].set_visible(False)
    m_ax.spines["right"].set_visible(False)
    m_ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    axD.plot([0.04, 0.96], [0.46, 0.46], color="#E2E8F0", lw=1.0, ls="--")
    axD.text(0.50, 0.422, "Time-Anchored Longitudinal Mediation (1000× Bootstrap)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ink"])

    rbox(axD, 0.23, 0.255, 0.54, 0.12, fc="#FEF2F2", ec=PAL["smk"], lw=1.3, r=0.02)
    axD.text(0.50, 0.315, "Mediator (W2 Post-Tx)\nNeural Salience Reduction (ΔCue LPP)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=PAL["smk"])

    rbox(axD, 0.03, 0.055, 0.38, 0.12, fc=PAL["bmt_soft"], ec=PAL["bmt_dark"], lw=1.3, r=0.02)
    axD.text(0.22, 0.115, "Group (W0)\nBMT vs. CON", ha="center", va="center", fontsize=7.1, fontweight="bold", color=PAL["bmt_dark"])

    rbox(axD, 0.59, 0.055, 0.38, 0.12, fc="#EFF6FF", ec=PAL["con_dark"], lw=1.3, r=0.02)
    axD.text(0.78, 0.115, "Clinical Outcome\n1M / 3M / 6M QSU & CPD", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["con_dark"])

    arrow(axD, (0.23, 0.18), (0.37, 0.25), color=PAL["bmt_dark"], lw=1.5)
    axD.text(0.18, 0.228, "Path a", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["bmt_dark"])

    arrow(axD, (0.63, 0.25), (0.77, 0.18), color=PAL["smk"], lw=1.5)
    axD.text(0.82, 0.228, "Path b", ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["smk"])

    arrow(axD, (0.42, 0.115), (0.58, 0.115), color="#475569", lw=1.2, ls="--")
    axD.text(0.50, 0.145, "Direct c'", ha="center", va="center", fontsize=6.9, color=PAL["sub"])
    axD.text(0.50, 0.018, "Indirect Mediation Effect:  ab = a × b  (95% BCa CI)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["ink"])

    save_all_formats(fig, out_dir, "Paper1_Figure1_Clinical_ERP_RCT")


# ==============================================================================
# PAPER 2: 3-Stage rsEEG, 1/f E/I SpecParam, Multiscale Entropy & Microstates
# ==============================================================================
def build_paper2_figure1(out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.2, 10.2), facecolor="white")

    fig.text(
        0.02, 0.972,
        "Figure 1 | State-Trait Resting Dynamics: 1/f Aperiodic E/I Balance, Multiscale Entropy (MSE), and Sub-Second Microstate Syntax",
        fontsize=12.3, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.text(
        0.02, 0.950,
        "Paper 2 Methodological Overview  •  Controlling Narrowband & 1/f Confounds to Isolate True Neural Complexity & Network Reconfiguration",
        fontsize=8.8, color=PAL["muted"], ha="left", va="center",
    )

    # --------------------------------------------------------------------------
    # Panel A: Top-Left (3-Stage rs1 -> mt -> rs2 State-Trait Decomposition)
    # --------------------------------------------------------------------------
    axA = add_panel_card(
        fig, (0.02, 0.525, 0.465, 0.408), "A",
        "Three-Stage State-Trait Paradigm (rs1 ➔ mt ➔ rs2 Across Waves)",
        "Simultaneously disentangling immediate mindfulness state entry, post-audio aftereffect, and longitudinal trait plasticity",
        accent_color=PAL["bmt_dark"],
    )

    rbox(axA, 0.04, 0.51, 0.25, 0.27, fc="#F8FAFC", ec="#64748B", lw=1.4, r=0.025)
    axA.text(0.165, 0.71, "Stage 1: Pre-Rest (rs1)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PAL["ink"])
    axA.text(0.165, 0.59, "Spontaneous Baseline\n(5 min Resting EEG\nTrigger 54)", ha="center", va="center", fontsize=7.1, color=PAL["sub"])

    rbox(axA, 0.375, 0.51, 0.25, 0.27, fc=PAL["stop_light"], ec=PAL["stop"], lw=1.6, r=0.025)
    axA.text(0.50, 0.71, "Stage 2: Guided 'STOP' (mt)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PAL["stop"])
    axA.text(0.50, 0.59, "Active Mindful Decentering\n(5 min Standardized Audio\nTrigger 48)", ha="center", va="center", fontsize=7.1, color=PAL["sub"])

    rbox(axA, 0.71, 0.51, 0.25, 0.27, fc=PAL["bmt_soft"], ec=PAL["bmt_dark"], lw=1.6, r=0.025)
    axA.text(0.835, 0.71, "Stage 3: Post-Rest (rs2)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=PAL["bmt_dark"])
    axA.text(0.835, 0.59, "Reverberating Aftereffect\n(5 min Post-Audio Rest\nTrigger 54)", ha="center", va="center", fontsize=7.1, color=PAL["sub"])

    arrow(axA, (0.295, 0.645), (0.370, 0.645), color=PAL["stop"], lw=1.8)
    arrow(axA, (0.630, 0.645), (0.705, 0.645), color=PAL["bmt_dark"], lw=1.8)

    # Lower arc & badge (zorder=8 keeps badge cleanly above arc!)
    arrow(axA, (0.165, 0.495), (0.50, 0.495), color=PAL["stop"], lw=1.4, rad=0.22, zorder=4)
    axA.text(0.332, 0.415, "ΔState Engagement (mt − rs1)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=PAL["stop"], zorder=8,
             bbox=dict(boxstyle="round,pad=0.24", fc=PAL["stop_light"], ec=PAL["stop"], lw=0.9))

    # Upper arc & badge cleanly separated above boxes
    arrow(axA, (0.165, 0.795), (0.835, 0.795), color=PAL["bmt_dark"], lw=1.4, rad=-0.16, zorder=4)
    axA.text(0.50, 0.905, "ΔAftereffect Carryover (rs2 − rs1)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["bmt_dark"], zorder=8,
             bbox=dict(boxstyle="round,pad=0.24", fc=PAL["bmt_light"], ec=PAL["bmt_dark"], lw=0.9))

    rbox(axA, 0.04, 0.05, 0.92, 0.27, fc="#F8FAFC", ec=PAL["border"], lw=1.1, r=0.022)
    axA.text(0.50, 0.25, "Orthogonal Trait × State Decomposition Across 5 EEG Waves (W0 [0w] ➔ W1 [1w] ➔ W2 [2w] ➔ 3M [12w] ➔ 6M [24w])",
             ha="center", va="center", fontsize=7.7, fontweight="bold", color=PAL["ink"])
    axA.text(
        0.50, 0.13,
        "• Baseline Trait Shift: Δrs1 across waves tests whether resting cortical dynamics normalize without audio prompting\n"
        "• Bootstrap K=30 Equal-Epoch Calibration (60 s exact draws × 50 iterations) eliminates segment-length bias in PSD, Entropy & dwPLI",
        ha="center", va="center", fontsize=7.0, color=PAL["sub"],
    )

    # --------------------------------------------------------------------------
    # Panel B: Top-Right (SpecParam 1/f E/I Slope vs Periodic IAF Peak)
    # --------------------------------------------------------------------------
    axB_card = add_panel_card(
        fig, (0.505, 0.525, 0.475, 0.408), "B",
        "Spectral Parameterization (SpecParam): 1/f E/I Slope & Periodic Peaks",
        "Overcoming relative-power denominator confounds & controlling spectral slope in complexity analysis",
        accent_color=PAL["purple"],
    )

    s_ax = fig.add_axes([0.555, 0.580, 0.255, 0.285], zorder=6)
    freqs = np.linspace(2.0, 38.0, 300)
    logf = np.log10(freqs)

    ap_pre = 1.45 - 1.02 * logf
    per_pre = 0.26 * np.exp(-0.5 * ((freqs - 9.8) / 1.35) ** 2) + 0.10 * np.exp(-0.5 * ((freqs - 5.8) / 1.1) ** 2)
    psd_pre = ap_pre + per_pre

    ap_bmt = 1.62 - 1.42 * logf
    per_bmt = 0.54 * np.exp(-0.5 * ((freqs - 10.3) / 1.25) ** 2) + 0.26 * np.exp(-0.5 * ((freqs - 6.0) / 1.05) ** 2)
    psd_bmt = ap_bmt + per_bmt

    s_ax.plot(freqs, ap_pre, ls="--", lw=1.5, color=PAL["smk"], alpha=0.85, label="Pre/Craving 1/f Fit (Flatter χ: High E/I Noise)")
    s_ax.plot(freqs, psd_pre, lw=2.0, color=PAL["smk"], label="Pre/Craving Total Spectrum")

    s_ax.plot(freqs, ap_bmt, ls="--", lw=1.5, color=PAL["bmt_dark"], alpha=0.90, label="Mindful BMT 1/f Fit (Steeper χ: Restored E/I)")
    s_ax.plot(freqs, psd_bmt, lw=2.3, color=PAL["bmt_dark"], label="Mindful BMT Total Spectrum")

    s_ax.fill_between(freqs, ap_bmt, psd_bmt, where=(freqs >= 7.8) & (freqs <= 13.2), color=PAL["bmt"], alpha=0.22)
    s_ax.fill_between(freqs, ap_bmt, psd_bmt, where=(freqs >= 4.0) & (freqs <= 7.8), color=PAL["stop"], alpha=0.22)

    s_ax.axvline(10.3, color=PAL["bmt_dark"], lw=1.0, ls=":")
    s_ax.text(10.9, 0.72, "IAF-CoG\nPeriodic α", fontsize=7.2, fontweight="bold", color=PAL["bmt_dark"])
    s_ax.text(5.2, 0.94, "FMT θ", fontsize=7.2, fontweight="bold", color=PAL["stop"], ha="center")
    s_ax.annotate("High-freq E > I\nneural noise", xy=(25, 0.03), xytext=(18, 0.45),
                  fontsize=6.9, color=PAL["smk"], fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=PAL["smk"], lw=1.0))

    s_ax.set_xscale("log")
    s_ax.set_xticks([2, 4, 8, 13, 20, 35])
    s_ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    s_ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    s_ax.set_xlim(2, 38)
    s_ax.set_ylim(-0.72, 1.55)
    s_ax.set_xlabel("Frequency (Hz, log scale)", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    s_ax.set_ylabel(r"$\log_{10}$ Power ($\mu\mathrm{V}^2/\mathrm{Hz}$)", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    s_ax.tick_params(labelsize=7.3)
    s_ax.spines["top"].set_visible(False)
    s_ax.spines["right"].set_visible(False)
    s_ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.2)

    rbox(axB_card, 0.65, 0.53, 0.33, 0.39, fc="#F5F3FF", ec=PAL["purple"], lw=1.2, r=0.025)
    axB_card.text(0.815, 0.84, "SpecParam Generative Model", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["purple"])
    axB_card.text(0.815, 0.70, r"$L(f) = b - \chi\log_{10}(f) + \sum G_k(f)$", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    axB_card.text(0.815, 0.585, "• Exponent χ: Cortical Inhibition/Excitation\n• $G_k(f)$: Pure Periodic Narrowband Power",
                  ha="center", va="center", fontsize=6.7, color=PAL["sub"])

    rbox(axB_card, 0.65, 0.08, 0.33, 0.39, fc=PAL["bmt_soft"], ec=PAL["bmt_dark"], lw=1.2, r=0.025)
    axB_card.text(0.815, 0.39, "Reference-Free CSD-FAA", ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["bmt_dark"])
    axB_card.text(0.815, 0.23, "Surface Laplacian (64-ch)\n$\\ln(\\mathrm{CSD}_{F4}) - \\ln(\\mathrm{CSD}_{F3})$\nApproach-Avoidance Asymmetry",
                  ha="center", va="center", fontsize=6.9, color=PAL["sub"])

    # --------------------------------------------------------------------------
    # Panel C: Bottom-Left (Multiscale Entropy MSE/RCMSE & Lempel-Ziv Complexity)
    # --------------------------------------------------------------------------
    axC = add_panel_card(
        fig, (0.02, 0.035, 0.465, 0.465), "C",
        "Multiscale Sample Entropy (MSE) & Lempel-Ziv Complexity (LZC)",
        "Coarse-graining separates local high-frequency noise (fine scales) from distributed adaptability (coarse scales)",
        accent_color=PAL["bmt"],
    )

    # Left top area strictly in x in [0.03, 0.51] so zero overlap with LZC card
    axC.text(0.265, 0.925, r"Coarse-Graining:  $y_j^{(\tau)} = \frac{1}{\tau}\sum x_i$  ➔  RCMSE",
             ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["ink"])

    dot_xs = np.linspace(0.055, 0.475, 9)
    for idx_d, dx in enumerate(dot_xs):
        grp = idx_d // 3
        col_g = [PAL["bmt_dark"], PAL["stop"], PAL["con_dark"]][grp]
        axC.add_patch(Circle((dx, 0.815), 0.010, fc=col_g, ec="white", lw=0.8, zorder=5))
        axC.text(dx, 0.855, f"$x_{{{idx_d+1}}}$", ha="center", va="center", fontsize=6.5, color=PAL["muted"])

    coarse_xs = [dot_xs[1], dot_xs[4], dot_xs[7]]
    for grp, cx in enumerate(coarse_xs):
        col_g = [PAL["bmt_dark"], PAL["stop"], PAL["con_dark"]][grp]
        for k_sub in range(3):
            arrow(axC, (dot_xs[grp * 3 + k_sub], 0.798), (cx, 0.715), color=col_g, lw=0.9, style="-")
        axC.add_patch(Circle((cx, 0.702), 0.013, fc=col_g, ec="white", lw=1.0, zorder=6))
        axC.text(cx, 0.652, f"$y_{{{grp+1}}}^{{(3)}}$", ha="center", va="center", fontsize=6.9, fontweight="bold", color=col_g)

    # Right top card: LZC
    rbox(axC, 0.54, 0.64, 0.43, 0.31, fc="#F8FAFC", ec=PAL["border"], lw=1.0, r=0.02)
    axC.text(0.755, 0.885, "Lempel-Ziv Complexity (LZC)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    axC.text(0.755, 0.775, "Hilbert Envelope Median Thresholding:\n0 │ 10 │ 011 │ 101 │ 0010 …", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["purple"])
    axC.text(0.755, 0.680, "Quantifies algorithmic repertoire richness", ha="center", va="center", fontsize=6.7, color=PAL["muted"])

    # Bottom plot inside Panel C: MSE Curve across Scale Factor tau = 1..20
    mse_ax = fig.add_axes([0.072, 0.082, 0.390, 0.195], zorder=6)
    taus = np.arange(1, 21)
    mse_craving = 1.48 * (1 - 0.55 * np.exp(-taus / 2.2)) * np.exp(-0.028 * taus) + 0.16 * np.exp(-taus / 2.5)
    mse_mindful = 1.72 * (1 - 0.62 * np.exp(-taus / 3.4)) * np.exp(-0.008 * taus)

    mse_ax.axvspan(1, 5.2, color=PAL["smk_light"], alpha=0.42)
    mse_ax.axvspan(10, 20, color=PAL["bmt_light"], alpha=0.45)
    mse_ax.fill_between(taus, mse_craving - 0.045, mse_craving + 0.045, color=PAL["smk"], alpha=0.16)
    mse_ax.fill_between(taus, mse_mindful - 0.045, mse_mindful + 0.045, color=PAL["bmt_dark"], alpha=0.18)

    mse_ax.plot(taus, mse_craving, "-o", color=PAL["smk"], lw=1.9, ms=3.6, label="Pre-Tx / Craving Rigidity")
    mse_ax.plot(taus, mse_mindful, "-s", color=PAL["bmt_dark"], lw=2.1, ms=3.8, label="Post-BMT / Mindful Flexibility")

    mse_ax.text(3.1, 1.66, "Fine Scales (τ=1–5)\nLocal Neural Noise", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["smk"])
    mse_ax.text(15.0, 1.69, "Coarse Scales (τ=10–20)\nLong-Range Flexibility ↑", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["bmt_dark"])

    mse_ax.set_xlim(0.8, 20.4)
    mse_ax.set_ylim(0.68, 1.83)
    mse_ax.set_xticks([1, 5, 10, 15, 20])
    mse_ax.set_xlabel("Temporal Scale Factor τ (Coarse-Graining Window)", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    mse_ax.set_ylabel("Sample Entropy (RCMSE)", fontsize=7.8, fontweight="bold", color=PAL["ink"])
    mse_ax.tick_params(labelsize=7.1)
    mse_ax.spines["top"].set_visible(False)
    mse_ax.spines["right"].set_visible(False)
    mse_ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.6)

    # --------------------------------------------------------------------------
    # Panel D: Bottom-Right (Canonical Microstates A-D + Markov Transition + dwPLI)
    # --------------------------------------------------------------------------
    axD = add_panel_card(
        fig, (0.505, 0.035, 0.475, 0.465), "D",
        "Sub-Second Microstate Topographies (A–D) & Network Syntax",
        "Polarity-invariant GFP clustering (~80–120 ms quasi-stable states) & debiased frontoparietal dwPLI",
        accent_color=PAL["con_dark"],
    )

    draw_scalp_topomap(
        fig, (0.522, 0.320, 0.092, 0.105),
        lambda x, y: 0.9 * (x + y),
        label="Class A", sublabel="Auditory/Phon.",
    )
    draw_scalp_topomap(
        fig, (0.635, 0.320, 0.092, 0.105),
        lambda x, y: 0.9 * (-x + y),
        label="Class B", sublabel="Visual Imagery",
    )
    draw_scalp_topomap(
        fig, (0.748, 0.320, 0.092, 0.105),
        lambda x, y: 1.15 * y - 0.25 * (x ** 2),
        label="Class C (SN/DMN)", sublabel="Craving Rumination",
    )
    draw_scalp_topomap(
        fig, (0.861, 0.320, 0.092, 0.105),
        lambda x, y: 1.2 * np.exp(-((x) ** 2 + (y - 0.28) ** 2) / 0.32) - 0.45,
        label="Class D (FPN/DAN)", sublabel="Executive Attention",
    )

    # GFP sequence strip
    axD.text(0.275, 0.485, "Quasi-Stable GFP Microstate Sequence (~60–120 ms)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=PAL["ink"])
    seg_cols = ["#94A3B8", PAL["smk"], "#60A5FA", PAL["bmt"], PAL["smk"], PAL["bmt"], "#94A3B8", PAL["bmt"]]
    seg_lbls = ["A", "C", "B", "D", "C", "D", "A", "D"]
    seg_w = [0.05, 0.085, 0.05, 0.08, 0.055, 0.085, 0.04, 0.055]
    cur_x = 0.025
    for sc, sl, sw in zip(seg_cols, seg_lbls, seg_w):
        rbox(axD, cur_x, 0.355, sw - 0.004, 0.090, fc=sc, ec="white", lw=0.8, r=0.008)
        axD.text(cur_x + (sw - 0.004) / 2, 0.400, sl, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")
        cur_x += sw

    # Dedicated equal-aspect inset for Markov Transition Graph so circles are 100% round & spacious
    mk_ax = fig.add_axes([0.520, 0.050, 0.220, 0.155], zorder=7)
    mk_ax.set_aspect("equal")
    mk_ax.set_xlim(-1.45, 1.85)
    mk_ax.set_ylim(-1.05, 1.05)
    mk_ax.axis("off")

    mk_nodes = {
        "A": (-1.05, 0.0, "#64748B"),
        "B": (1.05, 0.0, PAL["con"]),
        "C": (0.0, 0.68, PAL["smk"]),
        "D": (0.0, -0.68, PAL["bmt_dark"]),
    }
    for nk, (nx, ny, nc) in mk_nodes.items():
        mk_ax.add_patch(Circle((nx, ny), 0.25, fc=nc, ec="white", lw=1.4, zorder=6))
        mk_ax.text(nx, ny, nk, ha="center", va="center", fontsize=8.4, fontweight="bold", color="white", zorder=7)

    arrow(mk_ax, (-0.82, 0.14), (-0.24, 0.54), color="#94A3B8", lw=1.0)
    arrow(mk_ax, (0.24, 0.54), (0.82, 0.14), color="#94A3B8", lw=1.0)
    arrow(mk_ax, (-0.82, -0.14), (-0.24, -0.54), color="#94A3B8", lw=1.0)
    arrow(mk_ax, (0.82, -0.14), (0.24, -0.54), color="#94A3B8", lw=1.0)
    arrow(mk_ax, (0.0, 0.40), (0.0, -0.40), color=PAL["bmt_dark"], lw=2.3)
    mk_ax.text(0.14, 0.0, "P(C➔D) ↑\nMindful\nShift", ha="left", va="center", fontsize=6.8, fontweight="bold", color=PAL["bmt_dark"])

    # Right box inside Panel D: Debiased dwPLI Network with true circular head inset
    rbox(axD, 0.555, 0.04, 0.415, 0.46, fc="#F8FAFC", ec=PAL["border"], lw=1.1, r=0.022)
    axD.text(0.762, 0.45, "Debiased Phase-Lag Network (dwPLI)", ha="center", va="center", fontsize=7.7, fontweight="bold", color=PAL["ink"])
    axD.text(
        0.762, 0.082,
        "Zero-lag volume conduction removed\n"
        r"Frontoparietal $\theta/\alpha$ dwPLI • $E_{\mathrm{glob}}$ • $C_w$",
        ha="center", va="center", fontsize=6.8, color=PAL["sub"],
    )

    net_ax = fig.add_axes([0.808, 0.098, 0.115, 0.115], zorder=8)
    net_ax.set_aspect("equal")
    net_ax.set_xlim(-1.25, 1.25)
    net_ax.set_ylim(-1.20, 1.32)
    net_ax.axis("off")
    net_ax.add_patch(Circle((0, 0), 0.98, fc="white", ec="#334155", lw=1.25, zorder=2))
    net_ax.add_patch(Polygon([(-0.16, 0.96), (0.0, 1.18), (0.16, 0.96)], closed=True, fc="white", ec="#334155", lw=1.0, zorder=2))
    f_pts = [(-0.42, 0.48), (0.0, 0.56), (0.42, 0.48)]
    p_pts = [(-0.48, -0.44), (0.0, -0.54), (0.48, -0.44)]
    for fx, fy in f_pts:
        for px, py in p_pts:
            net_ax.plot([fx, px], [fy, py], color=PAL["bmt"], lw=1.25, alpha=0.70, zorder=3)
    for fx, fy in f_pts:
        net_ax.add_patch(Circle((fx, fy), 0.11, fc=PAL["stop"], ec="white", lw=0.8, zorder=5))
    for px, py in p_pts:
        net_ax.add_patch(Circle((px, py), 0.11, fc=PAL["con_dark"], ec="white", lw=0.8, zorder=5))

    save_all_formats(fig, out_dir, "Paper2_Figure1_Entropy_1f_Dynamics")


# ==============================================================================
# PAPER 3: Computational Psychiatry — Single-Trial EEG-Informed HDDM
# ==============================================================================
def build_paper3_figure1(out_dir: Path) -> None:
    fig = plt.figure(figsize=(16.2, 10.2), facecolor="white")

    fig.text(
        0.02, 0.972,
        "Figure 1 | Computational Psychiatry Framework: Single-Trial EEG-Informed Hierarchical Drift-Diffusion Modeling (EEG-HDDM)",
        fontsize=12.3, fontweight="bold", color=PAL["ink"], ha="left", va="center",
    )
    fig.text(
        0.02, 0.950,
        "Paper 3 Methodological Overview  •  Mechanistic Dissociation of Mindful Impulse Restraint (Boundary a) vs. Cue Salience Capture (Drift v)",
        fontsize=8.8, color=PAL["muted"], ha="left", va="center",
    )

    # --------------------------------------------------------------------------
    # Panel A: Top-Left (Single-Trial Multi-Feature Extraction on 800-Trial Pool)
    # --------------------------------------------------------------------------
    axA = add_panel_card(
        fig, (0.02, 0.515, 0.425, 0.418), "A",
        "Single-Trial Neural Feature Extraction (~72,000 Baseline Trials)",
        "Simultaneous trial-by-trial conflict power, phase resetting (ITPC), transient connectivity & motor Beta",
        accent_color=PAL["stop"],
    )

    # Box 1: Stimulus-Locked FMT & ITPC
    rbox(axA, 0.03, 0.67, 0.94, 0.26, fc="#FFFBEB", ec=PAL["stop"], lw=1.2, r=0.022)
    axA.text(0.055, 0.875, "1. Stimulus-Locked Frontal Midline Theta (FMT: 4–8 Hz, FCz, 200–500 ms)",
             ha="left", va="center", fontsize=7.7, fontweight="bold", color=PAL["stop"])

    # Vivid Morlet Theta wavelet packet + analytic Hilbert envelope
    tt = np.linspace(0, 1, 300)
    env = 0.068 * np.exp(-0.5 * ((tt - 0.42) / 0.13) ** 2)
    wavelet = env * np.cos(2 * np.pi * 9.5 * (tt - 0.42))
    axA.plot(0.06 + 0.55 * tt, 0.775 + wavelet, color=PAL["stop"], lw=1.7, zorder=5)
    axA.plot(0.06 + 0.55 * tt, 0.775 + env, color=PAL["smk"], lw=1.2, ls="--", zorder=5)
    axA.plot(0.06 + 0.55 * tt, 0.775 - env, color=PAL["smk"], lw=0.9, ls=":", alpha=0.6, zorder=4)
    axA.text(0.335, 0.692, r"Single-trial $\mathrm{FMT}_{i,t}$ Envelope + Phase Reset (ITPC)",
             ha="center", va="center", fontsize=6.8, color=PAL["sub"])

    # True circular equal-aspect inset for ITPC Phase Rose Plot inside Box 1
    itpc_ax = fig.add_axes([0.335, 0.768, 0.072, 0.080], zorder=8)
    itpc_ax.set_aspect("equal")
    itpc_ax.set_xlim(-1.25, 1.25)
    itpc_ax.set_ylim(-1.42, 1.15)
    itpc_ax.axis("off")
    itpc_ax.add_patch(Circle((0, 0), 0.96, fc="white", ec="#94A3B8", lw=0.95, zorder=2))
    itpc_ax.axhline(0, color="#E2E8F0", lw=0.6, zorder=2)
    itpc_ax.axvline(0, color="#E2E8F0", lw=0.6, zorder=2)
    angles = [0.22, 0.36, 0.48, 0.58, 0.68, 0.41, 0.52, 0.76]
    for ang in angles:
        itpc_ax.plot([0, 0.86 * np.cos(ang)], [0, 0.86 * np.sin(ang)], color=PAL["stop"], lw=1.15, alpha=0.75, zorder=4)
    arrow(itpc_ax, (0, 0), (0.95 * np.cos(0.49), 0.95 * np.sin(0.49)), color=PAL["smk"], lw=1.8, zorder=6)
    itpc_ax.text(0, -1.24, "ITPC Phase Lock", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PAL["ink"])

    # Box 2: Transient Task-Evoked Frontoparietal ISPC
    rbox(axA, 0.03, 0.36, 0.94, 0.26, fc=PAL["bmt_soft"], ec=PAL["bmt_dark"], lw=1.2, r=0.022)
    axA.text(0.055, 0.56, "2. Cue-Evoked Transient Frontoparietal Sync (Task ISPC: FCz ↔ F3/F4/Pz)",
             ha="left", va="center", fontsize=7.7, fontweight="bold", color=PAL["bmt_dark"])
    axA.text(
        0.055, 0.445,
        r"$\mathrm{ISPC}_{i,t} = |\langle \exp(i[\phi_{\mathrm{FCz}}(t) - \phi_{\mathrm{dlPFC}}(t)]) \rangle|$  ➔  Millisecond control recruitment"
        "\n100% of subjects retained (uses all clean Smoking n≈160 & Neutral n≈640 trials/visit)",
        ha="left", va="center", fontsize=6.8, color=PAL["sub"],
    )

    # Box 3: Response-Locked Motor Beta ERD & Post-Movement Rebound (PMBR)
    rbox(axA, 0.03, 0.05, 0.94, 0.26, fc="#EFF6FF", ec=PAL["con_dark"], lw=1.2, r=0.022)
    axA.text(0.055, 0.25, "3. Response-Locked Motor Cortex Beta (C3/C4, 13–30 Hz): ERD & PMBR",
             ha="left", va="center", fontsize=7.7, fontweight="bold", color=PAL["con_dark"])
    axA.text(
        0.055, 0.135,
        "Avoids rare-error ERN attrition (<6 errors/subject) by quantifying motor braking & post-response\n"
        "inhibitory Beta rebound directly on correct key presses (Trigger 51) + Trial RT",
        ha="left", va="center", fontsize=6.8, color=PAL["sub"],
    )

    # --------------------------------------------------------------------------
    # Panel B: Top-Right (Wiener Drift-Diffusion Model Diagram — The Centerpiece!)
    # --------------------------------------------------------------------------
    add_panel_card(
        fig, (0.465, 0.515, 0.515, 0.418), "B",
        "Wiener Drift-Diffusion Process: Boundary Elevation (↑a) vs. Drift Attenuation (↓v)",
        "Decomposing Reaction Time (RT) & Accuracy distributions into latent cognitive decision parameters",
        accent_color=PAL["bmt_dark"],
    )

    d_ax = fig.add_axes([0.508, 0.565, 0.442, 0.305], zorder=6)
    t_ddm = np.linspace(0, 1.0, 400)
    t0 = 0.18
    a_pre = 0.95
    a_bmt = 1.30
    z_start = 0.46

    d_ax.axvspan(0, t0, color="#F1F5F9", alpha=0.9, zorder=1)
    d_ax.axvline(t0, color="#64748B", lw=1.1, ls=":", zorder=2)
    d_ax.text(t0 / 2, 0.62, "Non-Decision\nTime ($t_0$)\nSensory +\nMotor", ha="center", va="center", fontsize=6.8, color=PAL["muted"])

    d_ax.axhline(0.0, color=PAL["smk"], lw=2.0, zorder=3)
    d_ax.axhline(a_pre, color="#64748B", lw=1.5, ls="--", zorder=3)
    d_ax.axhline(a_bmt, color=PAL["bmt_dark"], lw=2.3, zorder=4)

    d_ax.axhspan(a_pre, a_bmt, xmin=0.18, xmax=0.98, color=PAL["bmt_light"], alpha=0.45, zorder=1)

    # Clean double-headed bracket on right showing Boundary Elevation Delta a
    d_ax.annotate(
        "", xy=(0.88, a_bmt), xytext=(0.88, a_pre),
        arrowprops=dict(arrowstyle="<->", color=PAL["bmt_dark"], lw=1.6, mutation_scale=11),
    )
    d_ax.text(0.865, 0.5 * (a_pre + a_bmt), "Mindful Impulse Restraint\n(Elevated Threshold $\\uparrow a$)",
              ha="right", va="center", fontsize=7.1, fontweight="bold", color=PAL["bmt_dark"],
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["bmt"], lw=0.7, alpha=0.92))

    # Starting point z
    d_ax.plot(t0, z_start, "o", color=PAL["purple"], ms=6.5, zorder=7)
    d_ax.text(t0 + 0.012, z_start - 0.12, "Start Bias $z$", fontsize=7.1, fontweight="bold", color=PAL["purple"])

    # Stochastic Brownian trajectories
    rng_d = np.random.default_rng(2026)
    dt = t_ddm[1] - t_ddm[0]
    acc_times = t_ddm[t_ddm >= t0]
    for v_val, bound_top, col_p, al_p in [
        (1.75, a_bmt, PAL["bmt"], 0.55),
        (1.50, a_bmt, PAL["bmt"], 0.45),
        (2.05, a_bmt, PAL["bmt_dark"], 0.78),
        (1.25, a_pre, "#94A3B8", 0.55),
        (-1.35, a_pre, PAL["smk"], 0.65),
    ]:
        path = [z_start]
        hit_idx = len(acc_times) - 1
        for s_i in range(1, len(acc_times)):
            nxt = path[-1] + v_val * dt + 0.44 * np.sqrt(dt) * rng_d.normal()
            if nxt >= bound_top:
                path.append(bound_top)
                hit_idx = s_i
                break
            if nxt <= 0.0:
                path.append(0.0)
                hit_idx = s_i
                break
            path.append(nxt)
        d_ax.plot(acc_times[: hit_idx + 1], path, color=col_p, lw=1.15, alpha=al_p, zorder=5)

    # Sleek, proportional Mean Drift Vector arrow!
    d_ax.annotate(
        "", xy=(0.53, 1.15), xytext=(t0, z_start),
        arrowprops=dict(arrowstyle="-|>", color=PAL["bmt_dark"], lw=2.2, mutation_scale=14),
        zorder=7,
    )
    d_ax.text(0.42, 0.68, "Mean Drift Rate $v$", fontsize=7.2, fontweight="bold", color=PAL["bmt_dark"], rotation=24,
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=8)

    # Prominent First-Passage RT Distributions above a_BMT and below 0
    rt_grid = np.linspace(0.20, 0.96, 250)
    dt_pre = np.maximum(rt_grid - 0.21, 0.0)
    dt_bmt = np.maximum(rt_grid - 0.25, 0.0)
    raw_pre = (dt_pre / 0.12) ** 1.8 * np.exp(-dt_pre / 0.075)
    raw_bmt = (dt_bmt / 0.14) ** 2.0 * np.exp(-dt_bmt / 0.085)
    rt_pre_pdf = 0.28 * raw_pre / max(np.max(raw_pre), 1e-9)
    rt_bmt_pdf = 0.28 * raw_bmt / max(np.max(raw_bmt), 1e-9)

    d_ax.plot(rt_grid, a_bmt + rt_bmt_pdf, color=PAL["bmt_dark"], lw=1.8)
    d_ax.fill_between(rt_grid, a_bmt, a_bmt + rt_bmt_pdf, color=PAL["bmt"], alpha=0.25)
    d_ax.plot(rt_grid, a_bmt + rt_pre_pdf, color="#64748B", lw=1.3, ls="--")
    d_ax.text(0.55, a_bmt + 0.37, "Correct Inhibitory RT Density  $f(\\mathrm{RT} \\mid \\mathrm{Correct})$",
              ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["bmt_dark"])

    dt_err = np.maximum(rt_grid - 0.19, 0.0)
    raw_err = (dt_err / 0.10) ** 1.6 * np.exp(-dt_err / 0.065)
    err_pdf = 0.22 * raw_err / max(np.max(raw_err), 1e-9)
    d_ax.plot(rt_grid, -err_pdf, color=PAL["smk"], lw=1.6)
    d_ax.fill_between(rt_grid, -err_pdf, 0.0, color=PAL["smk"], alpha=0.22)
    d_ax.text(0.52, -0.31, "Fast Impulsive Slip RT Density (Trigger 52)", ha="center", va="center", fontsize=7.0, fontweight="bold", color=PAL["smk"])

    d_ax.set_xlim(0.0, 1.0)
    d_ax.set_ylim(-0.40, 1.78)
    d_ax.set_yticks([0.0, a_pre, a_bmt])
    d_ax.set_yticklabels(["0 (Slip)", r"$a_{\mathrm{pre}}$", r"$a_{\mathrm{BMT}}$"], fontsize=7.6, fontweight="bold")
    d_ax.set_xlabel("Time Within Trial (s)", fontsize=8.0, fontweight="bold", color=PAL["ink"])
    d_ax.tick_params(axis="x", labelsize=7.3)
    d_ax.spines["top"].set_visible(False)
    d_ax.spines["right"].set_visible(False)

    # --------------------------------------------------------------------------
    # Panel C: Bottom-Left (Hierarchical Bayesian Trial-Level Neural Regression)
    # --------------------------------------------------------------------------
    axC = add_panel_card(
        fig, (0.02, 0.035, 0.485, 0.455), "C",
        "Hierarchical Bayesian Neural-DDM Regression Plate Architecture",
        "Pooling information across N = 90 subjects × 800 trials/visit via MCMC posterior shrinkage",
        accent_color=PAL["purple"],
    )

    rbox(axC, 0.03, 0.73, 0.94, 0.20, fc=PAL["purple_light"], ec=PAL["purple"], lw=1.3, r=0.022)
    axC.text(0.50, 0.865, r"Group-Level Hyperparameters  $\mu_g, \sigma_g$   [BMT vs. CON  ×  Pre-STOP vs. Post-STOP]",
             ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["purple"])
    axC.text(0.50, 0.78, "Hierarchical shrinkage prevents overfitting & stabilizes subject estimates even under follow-up attrition",
             ha="center", va="center", fontsize=6.9, color=PAL["sub"])

    rbox(axC, 0.05, 0.06, 0.90, 0.61, fc="#FCFDFE", ec="#64748B", lw=1.2, ls="--", r=0.025)
    axC.text(0.92, 0.635, r"Subject Plate  $i = 1 \dots 90$", ha="right", va="center", fontsize=7.4, fontweight="bold", color=PAL["sub"])

    rbox(axC, 0.09, 0.10, 0.82, 0.49, fc="#F8FAFC", ec="#94A3B8", lw=1.1, r=0.022)
    axC.text(0.88, 0.555, r"Single-Trial Plate  $t = 1 \dots 800$", ha="right", va="center", fontsize=7.3, fontweight="bold", color=PAL["ink"])

    rbox(axC, 0.115, 0.15, 0.49, 0.36, fc="white", ec=PAL["bmt_dark"], lw=1.3, r=0.02)
    axC.text(0.36, 0.455, "Trial-by-Trial Neural Link Equations", ha="center", va="center", fontsize=7.7, fontweight="bold", color=PAL["bmt_dark"])
    axC.text(
        0.135, 0.34,
        r"• Threshold:  $a_{i,t} = \alpha_{0,i} + \beta_1\,\mathrm{FMT}_{i,t} + \beta_2\,\mathrm{ISPC}_{i,t}$",
        ha="left", va="center", fontsize=7.3, fontweight="bold", color=PAL["ink"],
    )
    axC.text(
        0.135, 0.25,
        r"• Drift Rate: $v_{i,t} = \nu_{0,i} + \gamma_1\,\mathrm{Cue}_{t} + \gamma_2\,\mathrm{LPP}_{i,t}$",
        ha="left", va="center", fontsize=7.3, fontweight="bold", color=PAL["ink"],
    )
    axC.text(
        0.135, 0.175,
        r"• Motor Non-Decision:  $t_{0,i,t} \sim \mathrm{PMBR}_{i,t}$",
        ha="left", va="center", fontsize=7.1, color=PAL["sub"],
    )

    rbox(axC, 0.65, 0.17, 0.23, 0.32, fc=PAL["stop_light"], ec=PAL["stop"], lw=1.4, r=0.02)
    axC.text(0.765, 0.425, "Observed Data", ha="center", va="center", fontsize=7.6, fontweight="bold", color=PAL["stop"])
    axC.text(0.765, 0.295, "$(\\mathrm{RT}_{i,t}, \\mathrm{Choice}_{i,t})$\n$\\sim$\n$\\mathrm{Wiener}(a, v, z, t_0)$",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color=PAL["ink"])

    arrow(axC, (0.61, 0.33), (0.645, 0.33), color=PAL["ink"], lw=1.5)
    arrow(axC, (0.36, 0.725), (0.36, 0.52), color=PAL["purple"], lw=1.5)

    # --------------------------------------------------------------------------
    # Panel D: Bottom-Right (Posterior Hypothesis Testing & Relapse Survival)
    # --------------------------------------------------------------------------
    add_panel_card(
        fig, (0.525, 0.035, 0.455, 0.455), "D",
        "Bayesian Posterior Inference & 6-Month Relapse Prediction",
        "Acute neural-computational boundary gain (Δa) predicts long-term clinical smoking abstinence",
        accent_color=PAL["smk"],
    )

    p_ax = fig.add_axes([0.562, 0.100, 0.175, 0.295], zorder=6)
    bx = np.linspace(-0.08, 0.38, 250)
    post_con = np.exp(-0.5 * ((bx - 0.04) / 0.045) ** 2)
    post_bmt = np.exp(-0.5 * ((bx - 0.21) / 0.048) ** 2)
    p_ax.axvline(0.0, color="#64748B", lw=1.1, ls="--")
    p_ax.fill_between(bx, 0, post_con, color=PAL["con"], alpha=0.25)
    p_ax.plot(bx, post_con, color=PAL["con"], lw=1.8, label=r"CON: $\Delta\beta_1$")
    p_ax.fill_between(bx, 0, post_bmt, color=PAL["bmt"], alpha=0.30)
    p_ax.plot(bx, post_bmt, color=PAL["bmt_dark"], lw=2.1, label=r"BMT: $\Delta\beta_1$")
    p_ax.text(0.21, 1.05, "$P(\\Delta\\beta_1 > 0)$\n$> 0.99$", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PAL["bmt_dark"])
    p_ax.set_xlim(-0.08, 0.38)
    p_ax.set_ylim(0, 1.28)
    p_ax.set_yticks([])
    p_ax.set_xlabel(r"Posterior FMT$\rightarrow a$ Coupling ($\beta_1$)", fontsize=7.3, fontweight="bold", color=PAL["ink"])
    p_ax.set_title("MCMC Posterior Shift", fontsize=7.9, fontweight="bold", color=PAL["ink"], pad=5)
    p_ax.tick_params(labelsize=6.9)
    p_ax.spines["top"].set_visible(False)
    p_ax.spines["right"].set_visible(False)
    p_ax.spines["left"].set_visible(False)
    p_ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.4)

    k_ax = fig.add_axes([0.782, 0.100, 0.178, 0.295], zorder=6)
    wk_surv = np.array([0, 1, 2, 4, 12, 24])
    surv_hi = np.array([1.00, 0.97, 0.94, 0.86, 0.73, 0.66])
    surv_lo = np.array([1.00, 0.93, 0.84, 0.66, 0.39, 0.28])

    k_ax.step(wk_surv, surv_hi, where="post", color=PAL["bmt_dark"], lw=2.2, label=r"High Post-Tx $\Delta a$")
    k_ax.step(wk_surv, surv_lo, where="post", color=PAL["smk"], lw=2.0, ls="--", label=r"Low Post-Tx $\Delta a$")
    k_ax.fill_between(wk_surv, surv_hi - 0.06, np.minimum(1.0, surv_hi + 0.06), step="post", color=PAL["bmt"], alpha=0.16)
    k_ax.fill_between(wk_surv, surv_lo - 0.07, surv_lo + 0.07, step="post", color=PAL["smk"], alpha=0.14)

    k_ax.text(16.2, 0.54, "Cox HR < 1\n(Relapse\nProtection)", ha="center", va="center", fontsize=6.8, fontweight="bold", color=PAL["bmt_dark"],
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.80))
    k_ax.set_xlim(0, 24.5)
    k_ax.set_ylim(0.15, 1.05)
    k_ax.set_xticks([0, 4, 12, 24])
    k_ax.set_xlabel("Follow-Up Time (Weeks)", fontsize=7.4, fontweight="bold", color=PAL["ink"])
    k_ax.set_ylabel("Abstinence Prob.", fontsize=7.4, fontweight="bold", color=PAL["ink"])
    k_ax.set_title("6-Month Relapse Survival", fontsize=7.9, fontweight="bold", color=PAL["ink"], pad=5)
    k_ax.tick_params(labelsize=6.9)
    k_ax.spines["top"].set_visible(False)
    k_ax.spines["right"].set_visible(False)
    k_ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.3)

    save_all_formats(fig, out_dir, "Paper3_Figure1_Computational_EEG_HDDM")


def main() -> None:
    out_dir = PROJECT_ROOT / "reports" / "publication_figures"
    print(f"🎨 Generating 3-Paper Methodological Figure 1 Suite into: {out_dir}")
    build_paper1_figure1(out_dir)
    print("  ✅ Paper 1 Figure 1 saved (.png, .pdf, .svg)")
    build_paper2_figure1(out_dir)
    print("  ✅ Paper 2 Figure 1 saved (.png, .pdf, .svg)")
    build_paper3_figure1(out_dir)
    print("  ✅ Paper 3 Figure 1 saved (.png, .pdf, .svg)")


if __name__ == "__main__":
    main()
