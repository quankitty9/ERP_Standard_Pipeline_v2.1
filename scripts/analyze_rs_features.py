#!/usr/bin/env python3
"""
Post-Preprocessing Automated rsEEG Feature, Microstate & Brain Network Pipeline
===============================================================================
Reads cleaned `*_desc-preproc_raw.fif` files from `preprocessed/<batch_name>/`
and outputs lightweight, publication-ready tables, dashboards, and HTML reports
into `reports/<batch_name>/features/` (plus heavy 64x64 connectivity matrices in
`preprocessed/<batch_name>/<project>/features/`).

Core Modules Included:
  1. Spectral Parameterization (`specparam` / FOOOF): 1/f Aperiodic Exponent & Offset
     decoupled from Periodic Oscillatory Power over [2, 38] Hz.
  2. Individual Alpha Frequency (`IAF`: CoG & PAF) + IAF-Anchored Individualized Bands.
  3. Canonical Mindfulness & Addiction Biomarkers: Frontal Alpha Asymmetry (`FAA` in CAR
     and 64-ch Surface Laplacian `CSD`), `FMT`, `TBR`, `ATR`, Permutation Entropy & Hjorth.
  4. Bootstrap Equal-Duration Calibration (`K=30` 2s epochs = 60s, `B=50` draws) to eliminate
     recording-length / clean-epoch-count bias in spectral & connectivity metrics.
  5. 64-ch Canonical Microstates (`A, B, C, D` group templates + backfitting + syntax transitions)
     — automatically gated OFF on 16-ch sparse MBSR data to prevent spatial aliasing.
  6. Zero-Lag-Safe `dwPLI` Brain Connectivity (Coarse ROI for 16ch & 64ch + Weighted Graph
     Efficiency & Clustering exclusively for 64ch).
  7. Automatic Filename Metadata Parser + Within-Subject State-Shift (`mt - rs`) Contrast Table
     + Wide-format (SPSS/JASP/Excel) & Long-format (R/Python) Master Exports.
"""

import os
import re
import sys
import json
import time
import logging
import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import bootstrap_runtime, match_canonical_wave_token

PROJECT_ROOT = bootstrap_runtime(__file__)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mne

from config_profiles import detect_project_profile
from spectral_fooof_engine import extract_spectral_and_complexity_features
from dynamics_network_engine import (
    MICROSTATE_LABELS,
    prepare_microstate_epochs,
    fit_batch_group_microstates,
    backfit_subject_microstates,
    extract_dwpli_and_network_features,
)

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def parse_eeg_recording_metadata(stem_raw: str) -> Dict[str, str]:
    """
    Cleanly parse `subject_id`, `timepoint_tag` (e.g., BS, PT1, POST1, FU1),
    and `state_tag` (`mt` = mindfulness meditation, `rs` = resting state) from filename stem.
    """
    clean = re.sub(r"_desc-preproc_raw$", "", stem_raw, flags=re.IGNORECASE)
    # Strip legacy EEGLAB processing chains if present
    clean = re.sub(r"_fil_res_asr.*$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"_(reref|con|clean|ica|preproc)$", "", clean, flags=re.IGNORECASE)

    tokens = [t for t in re.split(r"[_\-]+", clean) if t]
    subject_id = tokens[0] if tokens else clean

    timepoint = "T0"
    state = "rs"

    tp_patterns = [
        (r"^(?:RS|CR|PT|FU)?(12M|M12)$", "12M"),
        (r"^(?:RS|CR|PT|FU)?(6M|M6)$", "6M"),
        (r"^(?:RS|CR|PT|FU)?(3M|M3)$", "3M"),
        (r"^(?:RS|CR|PT|FU)?(1M|M1)$", "1M"),
        (r"^(?:RS|CR)?(BS|BASE|BASELINE|PRE\d*)$", None),
        (r"^(?:RS|CR)?(TR\d*|TRAIN\w*|INT\d*|MID\d*)$", None),
        (r"^(?:RS|CR)?(PT\d*|POST\d*)$", None),
        (r"^(?:RS|CR)?(FU\d+|FOLLOW\d*|F[1-6])$", None),
        (r"^(T[0-7]|S[0-7]|W[0-7])$", None),
    ]
    for tok in tokens[1:]:
        up = tok.upper()
        # Check state indicators ('mt' / 'STOP' brief mindfulness vs 'rs1' pre-rest vs 'rs2' post-rest)
        if re.match(r"^(MT\d*|MED\d*|MIND.*|STOP\d*)$", up):
            state = "mt"
            continue
        if up == "RS1":
            state = "rs1"
            continue
        if up == "RS2":
            state = "rs2"
            continue
        if re.match(r"^(RS|REST\d*|EC|EO)$", up):
            state = "rs"
            continue
        for pat, norm_lbl in tp_patterns:
            m = re.match(pat, up, flags=re.IGNORECASE)
            if m:
                timepoint = norm_lbl if norm_lbl else m.group(1).upper()
                break
        else:
            cn_wave = match_canonical_wave_token(tok)
            if cn_wave:
                timepoint = cn_wave

    return {
        "clean_recording_id": clean,
        "subject_id": subject_id,
        "timepoint_tag": timepoint,
        "state_tag": state,
    }


def _wrap_cjk(text: str, max_units: int = 156) -> str:
    lines, cur, units = [], [], 0
    for ch in text:
        w = 2 if ord(ch) > 127 else 1
        if units + w > max_units:
            lines.append("".join(cur))
            cur, units = [ch], w
        else:
            cur.append(ch)
            units += w
    if cur:
        lines.append("".join(cur))
    return "\n".join(lines)


def plot_group_microstates_figure(
    templates_abcd: np.ndarray,
    info: mne.Info,
    peak_gev: float,
    proto_corrs: Dict[str, float],
    out_png: Path,
    batch_name: str,
) -> None:
    """Plot canonical 4-class (A, B, C, D) group microstate scalp topomaps for 64-ch batches."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=150)
    desc_map = {
        "A": "Class A (Left-Occip. to Right-Frontal\nAuditory / Phonological Network)",
        "B": "Class B (Right-Occip. to Left-Frontal\nVisual Imagery Network)",
        "C": "Class C (Anterior–Posterior Axis\nSalience / Default Mode Network)",
        "D": "Class D (Frontocentral Focus\nDorsal Attention / Executive Network)",
    }
    vmax = float(np.max(np.abs(templates_abcd)))
    for k, cls_lbl in enumerate(MICROSTATE_LABELS):
        ax = axes[k]
        mne.viz.plot_topomap(
            templates_abcd[k],
            info,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            vlim=(-vmax, vmax),
            contours=6,
            sensors=True,
        )
        r_proto = proto_corrs.get(cls_lbl, 0.0)
        ax.set_title(f"{desc_map[cls_lbl]}\n(Canonical Match |r| = {r_proto:.2f})", fontsize=9.3, fontweight="bold")

    fig.suptitle(
        f"64-Channel Group Canonical EEG Microstate Topographies (Classes A–D) | Batch: {batch_name} | GFP Peak GEV = {peak_gev*100:.1f}%",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def plot_subject_feature_dashboard(
    rec_meta: Dict[str, str],
    filename_fif: str,
    project_zh: str,
    is_64ch: bool,
    ep_info: mne.Info,
    spec_res: Dict[str, Any],
    net_res: Dict[str, Any],
    ms_res: Optional[Dict[str, Any]],
    out_png: Path,
) -> None:
    """Generate a 4-panel publication-grade rsEEG Feature, Scalp Topomap, Microstate & Network Dashboard."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sc = spec_res["scalars"]
    nsc = net_res["scalars"]
    proj_en = "64-Ch Smoking Cessation rsEEG" if is_64ch else "16-Ch MBSR Sparse rsEEG"
    boot_en = f"Enabled (K={sc['bootstrap_k_epochs']} epochs)" if sc["bootstrap_calibrated"] else "Full Segment"

    fig = plt.figure(figsize=(16.5, 11.0), dpi=150)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25, left=0.055, right=0.965, top=0.90, bottom=0.135)

    fig.suptitle(
        f"Resting-State EEG Spectral Parameterization (1/f), Multiscale Complexity & Brain Network Dashboard | {rec_meta['clean_recording_id']}\n"
        f"[{proj_en}]  Subject={rec_meta['subject_id']} | Wave={rec_meta['timepoint_tag']} | State={rec_meta['state_tag']} | "
        f"Clean={sc['n_clean_epochs_2s']}×2 s ({sc['clean_duration_sec']:.0f} s) | Bootstrap Calibration: {boot_en}",
        fontsize=12.0,
        fontweight="bold",
        color="#0f172a",
        y=0.975,
    )

    # Panel 1 (Top-Left): Posterior specparam (1/f Aperiodic + Periodic Peak Fit) & IAF Window
    ax1 = fig.add_subplot(gs[0, 0])
    freqs = spec_res["freqs"]
    post_sp = spec_res["post_specparam"]
    m_plot = (freqs >= 2.0) & (freqs <= 38.0)
    f_p = freqs[m_plot]
    y_actual = np.log10(np.maximum(spec_res["post_psd"][m_plot], 1e-16))
    y_ap = post_sp.aperiodic_log10[m_plot]
    y_mod = post_sp.modeled_log10[m_plot]
    iaf_lo, iaf_hi = spec_res["ind_alpha_rng"]

    ax1.axvspan(iaf_lo, iaf_hi, color="#bfdbfe", alpha=0.42, label=f"Individualized Alpha ({iaf_lo:.1f}–{iaf_hi:.1f} Hz)")
    ax1.axvline(sc["iaf_cog_hz"], color="#1d4ed8", linestyle=":", linewidth=1.6, label=f"IAF-CoG = {sc['iaf_cog_hz']:.2f} Hz")
    ax1.plot(f_p, y_actual, color="#334155", linewidth=1.8, label="Empirical Posterior log10(PSD)")
    ax1.plot(f_p, y_ap, color="#dc2626", linestyle="--", linewidth=2.0, label=f"1/f Aperiodic Fit (χ = {post_sp.exponent:.2f})")
    ax1.plot(f_p, y_mod, color="#0d9488", linewidth=2.0, alpha=0.9, label=f"Full SpecParam Model (R² = {post_sp.r_squared:.3f})")
    ax1.fill_between(f_p, y_ap, np.maximum(y_actual, y_ap), color="#14b8a6", alpha=0.18, label="Periodic Oscillatory Power")
    ax1.set_title("A. Posterior 1/f Aperiodic Decomposition (SpecParam) & IAF Estimation", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Log10 Power (µV²/Hz)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.25)

    # Panel 2 (Top-Right): Dual Scalp Topomaps (Periodic Ind-Alpha Excess & 1/f Aperiodic Exponent)
    gs_topo = gs[0, 1].subgridspec(1, 2, wspace=0.32)
    ax2a = fig.add_subplot(gs_topo[0, 0])
    ax2b = fig.add_subplot(gs_topo[0, 1])

    try:
        im_a, _ = mne.viz.plot_topomap(
            spec_res["ch_per_ind_alpha"],
            ep_info,
            axes=ax2a,
            show=False,
            cmap="YlGnBu",
            contours=5,
            sensors=True,
        )
        cb_a = plt.colorbar(im_a, ax=ax2a, fraction=0.044, pad=0.03)
        cb_a.ax.tick_params(labelsize=8)
        ax2a.set_title(f"B1. Periodic Individual Alpha (log10)\n[{iaf_lo:.1f}–{iaf_hi:.1f} Hz, 1/f-Removed]", fontsize=9.6, fontweight="bold")

        im_b, _ = mne.viz.plot_topomap(
            spec_res["ch_exponents"],
            ep_info,
            axes=ax2b,
            show=False,
            cmap="magma",
            contours=5,
            sensors=True,
        )
        cb_b = plt.colorbar(im_b, ax=ax2b, fraction=0.044, pad=0.03)
        cb_b.ax.tick_params(labelsize=8)
        ax2b.set_title(f"B2. Whole-Scalp 1/f Exponent χ\n(Global Median χ = {sc['aperiodic_exponent_global']:.2f})", fontsize=9.6, fontweight="bold")
    except Exception:
        ax2a.text(0.5, 0.5, "Topomap Unavailable", ha="center", va="center")
        ax2b.text(0.5, 0.5, "Topomap Unavailable", ha="center", va="center")

    # Panel 3 (Bottom-Left): Asymmetry (FAA CAR/CSD) & Canonical/Periodic ROI Biomarker Bar Chart
    ax3 = fig.add_subplot(gs[1, 0])
    raw_pairs = [
        ("FAA (F4−F3)\n[Fixed 8–13 Hz]", sc["faa_f4_f3_fixed"]),
        ("FAA (F4−F3)\n[IAF-Adapted]", sc["faa_f4_f3_iaf"]),
    ]
    if is_64ch and np.isfinite(sc["faa_csd_f4_f3_iaf"]):
        raw_pairs.append(("FAA-CSD (F4−F3)\n[Surface Laplacian]", sc["faa_csd_f4_f3_iaf"]))
    if np.isfinite(sc["faa_f8_f7_fixed"]):
        raw_pairs.append(("FAA (F8−F7)\n[Lateral Frontal]", sc["faa_f8_f7_fixed"]))
    if np.isfinite(sc["paa_p4_p3_fixed"]):
        raw_pairs.append(("PAA (P4−P3)\n[Parietal Ref.]", sc["paa_p4_p3_fixed"]))

    metric_names = [p[0] for p in raw_pairs]
    clean_vals = [float(p[1]) for p in raw_pairs]
    bar_cols = ["#2563eb" if v >= 0 else "#f59e0b" for v in clean_vals]
    x_pos = np.arange(len(metric_names))
    bars = ax3.bar(x_pos, clean_vals, color=bar_cols, width=0.55, alpha=0.88)
    ax3.axhline(0.0, color="#334155", linewidth=1.1)
    for b_rect, v_num in zip(bars, clean_vals):
        y_txt = v_num + (0.015 if v_num >= 0 else -0.03)
        ax3.text(b_rect.get_x() + b_rect.get_width() / 2.0, y_txt, f"{v_num:+.3f}", ha="center", fontsize=8.5, fontweight="bold")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(metric_names, fontsize=8.5)
    ax3.set_ylabel("ln(Right Alpha) − ln(Left Alpha)")
    ymin, ymax = min(-0.35, min(clean_vals) - 0.12), max(0.35, max(clean_vals) + 0.12)
    ax3.set_ylim(ymin, ymax)
    ax3.set_title(
        f"C. Frontal Alpha Asymmetry (FAA) & Complexity  [FMT={sc['fmt_theta_uv2']:.2f} µV² | TBR={sc['tbr_frontal_theta_beta']:.2f} | PE={sc['perm_entropy_norm']:.3f}]",
        fontsize=9.9,
        fontweight="bold",
    )
    ax3.grid(axis="y", alpha=0.25)

    # Panel 4 (Bottom-Right): Stratified 64-ch Microstate + Graph Network vs 16-ch Coarse ROI dwPLI
    if is_64ch and ms_res is not None and ms_res["scalars"].get("ms_enabled"):
        gs_p4 = gs[1, 1].subgridspec(1, 2, wspace=0.28)
        ax4a = fig.add_subplot(gs_p4[0, 0])
        ax4b = fig.add_subplot(gs_p4[0, 1])

        ms_sc = ms_res["scalars"]
        covs = [ms_sc[f"ms_{c}_coverage_pct"] for c in MICROSTATE_LABELS]
        durs = [ms_sc[f"ms_{c}_duration_ms"] for c in MICROSTATE_LABELS]
        xc = np.arange(4)
        b_ms = ax4a.bar(xc, covs, color=["#3b82f6", "#10b981", "#ef4444", "#8b5cf6"], width=0.58, alpha=0.88)
        for rect, cv, du in zip(b_ms, covs, durs):
            ax4a.text(rect.get_x() + rect.get_width() / 2.0, cv + 0.8, f"{cv:.1f}%\n({du:.0f} ms)", ha="center", fontsize=7.8)
        ax4a.set_xticks(xc)
        ax4a.set_xticklabels([f"Class {c}" for c in MICROSTATE_LABELS], fontsize=8.5)
        ax4a.set_ylim(0, max(48.0, max(covs) + 10.0))
        ax4a.set_ylabel("Time Coverage (%)")
        ax4a.set_title(f"D1. Microstate Coverage & Lifespan\n(GEV={ms_sc['ms_total_gev']*100:.1f}% | C↔D={ms_sc['ms_switch_C_D_bidir']:.2f})", fontsize=9.5, fontweight="bold")
        ax4a.grid(axis="y", alpha=0.25)

        # Plot 64x64 Ind-Alpha dwPLI matrix
        mat_ia = net_res["matrices"]["ind_alpha"]
        im_n = ax4b.imshow(mat_ia, cmap="viridis", vmin=0.0, vmax=max(0.15, float(np.percentile(mat_ia, 99))))
        plt.colorbar(im_n, ax=ax4b, fraction=0.046, pad=0.04, label="dwPLI")
        ax4b.set_title(
            f"D2. 64×64 Ind-Alpha dwPLI Network\n(E_glob={nsc['graph_ind_alpha_efficiency']:.3f} | C_w={nsc['graph_ind_alpha_clustering']:.3f})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax4b.set_xlabel("64 Scalp Channels")
        ax4b.set_ylabel("64 Scalp Channels")
    else:
        ax4 = fig.add_subplot(gs[1, 1])
        bands_lbl = ["Theta\n(4–8 Hz)", "Alpha\n(8–13 Hz)", "Ind-Alpha\n(IAF±2 Hz)", "Beta\n(13–30 Hz)"]
        b_keys = ["theta", "alpha", "ind_alpha", "beta"]
        fp_vals = [nsc.get(f"dwpli_{k}_frontoparietal", 0.0) or 0.0 for k in b_keys]
        fo_vals = [nsc.get(f"dwpli_{k}_frontooccipital", 0.0) or 0.0 for k in b_keys]
        ih_vals = [nsc.get(f"dwpli_{k}_interhemi_frontal", 0.0) or 0.0 for k in b_keys]

        xb = np.arange(len(bands_lbl))
        w = 0.25
        ax4.bar(xb - w, fp_vals, width=w, color="#2563eb", label="Frontoparietal")
        ax4.bar(xb, fo_vals, width=w, color="#0d9488", label="Fronto-Occipital")
        ax4.bar(xb + w, ih_vals, width=w, color="#8b5cf6", label="Inter-Hemispheric Frontal")
        ax4.set_xticks(xb)
        ax4.set_xticklabels(bands_lbl, fontsize=8.8)
        ax4.set_ylabel("Debiased wPLI (Zero-Lag-Free)")
        ax4.set_title("D. 16-Channel Coarse Inter-Regional dwPLI Connectivity (Microstates/Graph Safely Gated Off)", fontsize=9.6, fontweight="bold")
        ax4.legend(loc="upper right", fontsize=8)
        ax4.grid(axis="y", alpha=0.25)

    foot_line1 = (
        f"[Spectral & Complexity Summary]  1/f Exponent χ={sc['aperiodic_exponent_global']:.3f} (R²={sc['specparam_r2_global']:.3f})  |  "
        f"IAF-CoG={sc['iaf_cog_hz']:.2f} Hz ({sc['ind_alpha_band_hz']} Hz)  |  "
        f"Periodic Alpha={sc['posterior_alpha_periodic_log10']:+.3f} log10  |  "
        f"RCMSE (Fine τ1–5={sc.get('mse_fine_1_5', np.nan):.3f}, Coarse τ11–20={sc.get('mse_coarse_11_20', np.nan):.3f})  |  "
        f"LZC={sc.get('lzc_norm_global', np.nan):.3f}"
    )
    if is_64ch and ms_res is not None and ms_res["scalars"].get("ms_enabled"):
        ms_s = ms_res["scalars"]
        foot_line2 = (
            f"[Microstates & 64-Ch Network]  Coverage: A={ms_s['ms_A_coverage_pct']:.1f}%, B={ms_s['ms_B_coverage_pct']:.1f}%, "
            f"C (SN/DMN)={ms_s['ms_C_coverage_pct']:.1f}%, D (FPN/DAN)={ms_s['ms_D_coverage_pct']:.1f}%  |  "
            f"Frontoparietal Ind-Alpha dwPLI={nsc['dwpli_ind_alpha_frontoparietal']:.3f}  |  Global Efficiency E_glob={nsc['graph_ind_alpha_efficiency']:.3f}"
        )
    else:
        foot_line2 = (
            f"[Sparse-Montage Connectivity]  Frontoparietal Ind-Alpha dwPLI={nsc['dwpli_ind_alpha_frontoparietal']:.3f}  |  "
            f"Fronto-Occipital dwPLI={nsc['dwpli_ind_alpha_frontooccipital']:.3f}  |  Inter-Hemispheric Frontal dwPLI={nsc['dwpli_ind_alpha_interhemi_frontal']:.3f} "
            f"(Microstates & Whole-Brain Graph Metrics Gated Off for <32 Channels)"
        )

    fig.text(
        0.02, 0.015,
        f"{foot_line1}\n{foot_line2}",
        fontsize=8.3,
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#f8fafc", edgecolor="#0f766e", linewidth=1.2),
    )
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def compute_within_subject_contrasts(df_wide: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically detect repeated recordings of the same `subject_id` within a batch
    (e.g., same-timepoint `mt - rs` mindfulness state shift, or `PT1 - BS` within-subject pair)
    and compute exact delta (`Condition_B - Condition_A`) across core biomarkers.
    """
    if df_wide.empty or "subject_id" not in df_wide.columns:
        return pd.DataFrame()

    delta_cols = [
        "aperiodic_exponent_global",
        "aperiodic_exponent_posterior",
        "iaf_cog_hz",
        "fmt_theta_uv2",
        "fmt_theta_periodic_log10",
        "posterior_ind_alpha_uv2",
        "posterior_alpha_periodic_log10",
        "tbr_frontal_theta_beta",
        "atr_posterior_alpha_fmt",
        "faa_f4_f3_iaf",
        "faa_csd_f4_f3_iaf",
        "perm_entropy_norm",
        "spectral_entropy_norm",
        "lzc_norm_global",
        "mse_fine_1_5",
        "mse_coarse_11_20",
        "mse_slope_coarse_minus_fine",
        "dwpli_ind_alpha_frontoparietal",
        "dwpli_theta_frontoparietal",
        "graph_ind_alpha_efficiency",
        "ms_C_coverage_pct",
        "ms_D_coverage_pct",
        "ms_switch_C_D_bidir",
    ]
    avail_cols = [c for c in delta_cols if c in df_wide.columns]

    contrast_rows: List[Dict[str, Any]] = []
    tp_rank = {
        "BS": 0, "PRE": 0, "T0": 1, "TR": 2, "MID": 2,
        "PT": 3, "PT1": 3, "POST": 3, "POST1": 3, "PT2": 4,
        "FU1": 5, "1M": 6, "FU2": 6, "3M": 7, "FU3": 7, "6M": 8, "FU4": 8, "12M": 9
    }
    st_rank = {"rs": 0, "rs1": 0, "mt": 1, "rs2": 2}

    def _emit_pair(row_a: pd.Series, row_b: pd.Series, ctype: str, subj_id: str) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "batch_folder": row_a["batch_folder"],
            "subject_id": subj_id,
            "contrast_type": ctype,
            "ref_recording_A": row_a["clean_recording_id"],
            "target_recording_B": row_b["clean_recording_id"],
            "timepoint_A": row_a["timepoint_tag"],
            "state_A": row_a["state_tag"],
            "timepoint_B": row_b["timepoint_tag"],
            "state_B": row_b["state_tag"],
        }
        for col in avail_cols:
            va, vb = row_a[col], row_b[col]
            rec[f"delta_{col}"] = round(float(vb) - float(va), 4) if (pd.notna(va) and pd.notna(vb)) else np.nan
        return rec

    for subj, grp in df_wide.groupby("subject_id"):
        if len(grp) < 2:
            continue
        grp_sorted = grp.assign(
            _tpr=grp["timepoint_tag"].map(lambda x: tp_rank.get(str(x).upper(), 2)),
            _str=grp["state_tag"].map(lambda x: st_rank.get(str(x).lower(), 0)),
        ).sort_values(["_tpr", "_str", "clean_recording_id"]).reset_index(drop=True)

        added_any = False
        # 1. Within-wave state contrasts: STOP engagement (mt - rs1/rs) & After-effect (rs2 - rs1/rs)
        for tp_val, wgrp in grp_sorted.groupby("timepoint_tag", sort=False):
            ref_rs = wgrp[wgrp["state_tag"].isin(["rs1", "rs"])]
            mt_rows = wgrp[wgrp["state_tag"] == "mt"]
            rs2_rows = wgrp[wgrp["state_tag"] == "rs2"]
            if not ref_rs.empty and not mt_rows.empty:
                contrast_rows.append(_emit_pair(ref_rs.iloc[0], mt_rows.iloc[0], f"SAME_WAVE_STOP_SHIFT [{tp_val}: mt - {ref_rs.iloc[0]['state_tag']}]", str(subj)))
                added_any = True
            if not ref_rs.empty and not rs2_rows.empty:
                contrast_rows.append(_emit_pair(ref_rs.iloc[0], rs2_rows.iloc[0], f"SAME_WAVE_AFTEREFFECT [{tp_val}: rs2 - {ref_rs.iloc[0]['state_tag']}]", str(subj)))
                added_any = True

        # 2. Longitudinal change vs earliest wave within each matched state (rs1, mt, rs2)
        for st_val, sgrp in grp_sorted.groupby("state_tag", sort=False):
            if len(sgrp) >= 2:
                base_row = sgrp.iloc[0]
                for k in range(1, len(sgrp)):
                    nxt_row = sgrp.iloc[k]
                    if str(nxt_row["timepoint_tag"]) != str(base_row["timepoint_tag"]):
                        contrast_rows.append(_emit_pair(
                            base_row, nxt_row,
                            f"LONGITUDINAL_VS_BASE [{st_val}: {nxt_row['timepoint_tag']} - {base_row['timepoint_tag']}]",
                            str(subj)
                        ))
                        added_any = True

        # 3. Fallback when only 2 recordings exist across unmatched wave & state (e.g. BS_rs1 vs PT1_mt)
        if not added_any and len(grp_sorted) == 2:
            ra, rb = grp_sorted.iloc[0], grp_sorted.iloc[1]
            contrast_rows.append(_emit_pair(
                ra, rb,
                f"WITHIN_SUBJECT_PAIR ({rb['timepoint_tag']}_{rb['state_tag']} - {ra['timepoint_tag']}_{ra['state_tag']})",
                str(subj)
            ))

    return pd.DataFrame(contrast_rows)


def generate_batch_feature_html(
    batch_name: str,
    df_wide: pd.DataFrame,
    df_contrasts: pd.DataFrame,
    dash_paths: Dict[str, Path],
    group_ms_png: Optional[Path],
    feat_report_dir: Path,
) -> Path:
    """Create self-contained `FEATURE_ANALYSIS_REPORT.html` inside `reports/<batch>/features/`."""
    html_path = feat_report_dir / "FEATURE_ANALYSIS_REPORT.html"

    ms_block = ""
    if group_ms_png and group_ms_png.exists():
        rel_ms = quote(str(group_ms_png.relative_to(feat_report_dir)))
        ms_block = f"""
        <div style="background:#ffffff; border:2px solid #6366f1; border-radius:10px; padding:18px; margin-bottom:26px;">
          <h2 style="margin-top:0; color:#4338ca;">🧩 64导批次级标准脑电微状态空间模板 (Group Canonical Microstates A–D)</h2>
          <p style="color:#475569; font-size:14px;">本批次全部 64 导数据共享以下统一极性无关聚类并经三维头皮原型对齐的 4 类标准微状态模板，确保所有被试之间的持续时间、覆盖率与 <code>C↔D</code> 转换概率完全同尺度可比：</p>
          <img src="{rel_ms}" style="max-width:100%; border-radius:6px; border:1px solid #e2e8f0;" alt="Group Microstates"/>
        </div>
        """

    contrast_block = ""
    if not df_contrasts.empty:
        c_rows = []
        for _, crow in df_contrasts.iterrows():
            d_exp = crow.get("delta_aperiodic_exponent_global", np.nan)
            d_alp = crow.get("delta_posterior_alpha_periodic_log10", np.nan)
            d_mse = crow.get("delta_mse_coarse_11_20", np.nan)
            d_lzc = crow.get("delta_lzc_norm_global", np.nan)
            d_faa = crow.get("delta_faa_f4_f3_iaf", np.nan)
            d_fp = crow.get("delta_dwpli_ind_alpha_frontoparietal", np.nan)
            c_rows.append(f"""
            <tr>
              <td style="padding:8px;font-weight:bold;">{crow['subject_id']}</td>
              <td style="padding:8px;"><code>{crow['contrast_type']}</code></td>
              <td style="padding:8px;">{crow['target_recording_B']} vs {crow['ref_recording_A']}</td>
              <td style="padding:8px;text-align:center;">{d_exp:+.3f}</td>
              <td style="padding:8px;text-align:center;">{d_alp:+.3f}</td>
              <td style="padding:8px;text-align:center;">{d_mse:+.3f}</td>
              <td style="padding:8px;text-align:center;">{d_lzc:+.3f}</td>
              <td style="padding:8px;text-align:center;">{d_faa:+.3f}</td>
              <td style="padding:8px;text-align:center;">{d_fp:+.3f}</td>
            </tr>
            """)
        contrast_block = f"""
        <div style="background:#ffffff; border:2px solid #0d9488; border-radius:10px; padding:18px; margin-bottom:26px;">
          <h2 style="margin-top:0; color:#0f766e;">🔄 同被试状态差值 / 前后对比自动提取表 (<code>within_subject_contrasts.csv</code>)</h2>
          <table style="width:100%; border-collapse:collapse; font-size:14px;">
            <thead>
              <tr style="background:#f1f5f9;">
                <th style="padding:8px;text-align:left;">被试</th>
                <th style="padding:8px;text-align:left;">差值类型</th>
                <th style="padding:8px;text-align:left;">对比配对 (B - A)</th>
                <th style="padding:8px;">Δ 1/f斜率</th>
                <th style="padding:8px;">Δ 周期Alpha</th>
                <th style="padding:8px;">Δ 粗尺度熵(MSE)</th>
                <th style="padding:8px;">Δ LZC复杂度</th>
                <th style="padding:8px;">Δ FAA(F4-F3)</th>
                <th style="padding:8px;">Δ 额顶dwPLI</th>
              </tr>
            </thead>
            <tbody>{''.join(c_rows)}</tbody>
          </table>
        </div>
        """

    cards = []
    for _, row in df_wide.iterrows():
        rec_id = str(row["clean_recording_id"])
        png_p = dash_paths.get(rec_id)
        img_tag = ""
        if png_p and png_p.exists():
            rel_p = quote(str(png_p.relative_to(feat_report_dir)))
            img_tag = f'<img src="{rel_p}" style="max-width:100%; border:1px solid #e2e8f0; border-radius:6px; margin-top:10px;" alt="Feature Dashboard"/>'

        ms_summary = (
            f"<b>微状态 GEV:</b> <code>{row['ms_total_gev']*100:.1f}%</code> | "
            f"<b>C↔D转换率:</b> <code>{row['ms_switch_C_D_bidir']:.3f}</code> | "
            f"<b>图论效率 E:</b> <code>{row['graph_ind_alpha_efficiency']:.3f}</code>"
            if bool(row.get("ms_enabled", False))
            else "<b>稀疏导联保护:</b> <code>16导仅启用跨区粗颗粒dwPLI，自动禁用微状态与图论</code>"
        )
        cards.append(f"""
        <div style="background:#ffffff; border:1px solid #cbd5e1; border-left:6px solid #2563eb; border-radius:10px; padding:18px; margin-bottom:24px; box-shadow:0 2px 6px rgba(0,0,0,0.04);">
          <h2 style="margin:0 0 8px 0; color:#1e293b;">🧠 {rec_id} &nbsp;<span style="font-size:14px; color:#64748b;">[{row['project']} | QC={row['qc_triage_status']}]</span></h2>
          <p style="font-size:14px; color:#334155; margin:4px 0;">
            <b>被试:</b> <code>{row['subject_id']}</code> |
            <b>时间点:</b> <code>{row['timepoint_tag']}</code> |
            <b>状态:</b> <code>{row['state_tag']}</code> |
            <b>1/f 斜率 χ:</b> <code>{row['aperiodic_exponent_global']:.3f}</code> (R²={row['specparam_r2_global']:.3f}) |
            <b>个体 IAF:</b> <code>{row['iaf_cog_hz']:.2f} Hz</code> |
            <b>FAA(F4-F3):</b> <code>{row['faa_f4_f3_iaf']:+.3f}</code> |
            <b>RCMSE(粗τ11-20):</b> <code>{row.get('mse_coarse_11_20', np.nan):.3f}</code> |
            <b>LZC:</b> <code>{row.get('lzc_norm_global', np.nan):.3f}</code>
          </p>
          <p style="font-size:14px; color:#334155; margin:4px 0;">{ms_summary}</p>
          {img_tag}
        </div>
        """)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>批次 [{batch_name}] — rsEEG 自动化频谱解耦、微状态与脑网络报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; max-width:1280px; margin:0 auto; padding:24px; line-height:1.6; }}
    code {{ background:#e2e8f0; padding:2px 6px; border-radius:4px; font-size:13px; }}
  </style>
</head>
<body>
  <div style="margin-bottom:12px;">
    <a href="../../INDEX_ALL_BATCHES.html" style="color:#2563eb; text-decoration:none; font-weight:600; margin-right:18px;">← 返回全部批次报告总导航中心</a>
    <a href="../QC_OVERVIEW_REPORT.html" style="color:#0f766e; text-decoration:none; font-weight:600;">🔍 查看本批次原始 QC 质检报告</a>
  </div>
  <h1>📊 批次 <code>{batch_name}</code> — 预处理后 rsEEG 自动化特征、微状态与脑网络报告</h1>
  <p style="color:#475569;">
    已自动生成 SPSS/Excel 宽表 <code>features_wide_all.csv</code>、R/LMM 长表 <code>features_long_roi.csv</code>
    及同被试状态差值表 <code>within_subject_contrasts.csv</code>。所有连接与功率指标均经 Bootstrap 等长抽样校准。
  </p>
  {ms_block}
  {contrast_block}
  {''.join(cards)}
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return html_path


def discover_preprocessed_batches(preproc_root: Path, batch_filter: str = "") -> List[Tuple[str, List[Path]]]:
    """Find all `*_desc-preproc_raw.fif` files grouped by `preprocessed/<batch_name>/`."""
    if not preproc_root.exists():
        return []
    out: List[Tuple[str, List[Path]]] = []
    for bdir in sorted(preproc_root.iterdir()):
        if not bdir.is_dir() or bdir.name.startswith("."):
            continue
        if batch_filter and batch_filter.lower() not in bdir.name.lower():
            continue
        fifs = sorted(bdir.rglob("*_desc-preproc_raw.fif"))
        if fifs:
            out.append((bdir.name, fifs))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="rsEEG 预处理后自动化特征提取、微状态与 dwPLI 脑网络管线")
    parser.add_argument("--preproc-dir", type=str, default=str(PROJECT_ROOT / "preprocessed"), help="预处理 .fif 根目录")
    parser.add_argument("--report-dir", type=str, default=str(PROJECT_ROOT / "reports"), help="报告输出根目录")
    parser.add_argument("--batch", type=str, default="", help="仅分析指定批次文件夹")
    parser.add_argument("--bootstrap-epochs", type=int, default=30, help="Bootstrap 等长校准每次抽取的 2s 分段数 (默认 30段=60s)")
    parser.add_argument("--n-boot", type=int, default=40, help="Bootstrap 抽样重复次数 (默认 40)")
    parser.add_argument("--include-rejected", action="store_true", help="强制分析已被人工标记为 REJECT 的被试")
    args = parser.parse_args()

    preproc_root = Path(args.preproc_dir).resolve()
    report_root = Path(args.report_dir).resolve()
    sidecar_dir = report_root / "manual_decisions"

    batches = discover_preprocessed_batches(preproc_root, batch_filter=args.batch)
    if not batches:
        print(f"[提示] 未在 {preproc_root} 下找到 `*_desc-preproc_raw.fif` 文件，请先执行预处理！")
        return 1

    t_all = time.time()
    all_batch_wide_dfs: List[pd.DataFrame] = []

    for b_idx, (batch_name, fif_files) in enumerate(batches, 1):
        batch_report_dir = report_root / batch_name
        feat_report_dir = batch_report_dir / "features"
        feat_dash_dir = feat_report_dir / "dashboards"
        feat_log_dir = feat_report_dir / "logs"
        feat_log_dir.mkdir(parents=True, exist_ok=True)

        log_path = feat_log_dir / "feature_analysis.log"
        logger = logging.getLogger(f"rs_features.{batch_name}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False
        fh = logging.FileHandler(log_path, encoding="utf-8", mode="w")
        fh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(fh)
        logger.addHandler(sh)

        # Load QC summary table for metadata enrichment if available
        qc_lookup: Dict[str, Dict[str, Any]] = {}
        qc_csv = batch_report_dir / "qc_summary.csv"
        if qc_csv.exists():
            try:
                qdf = pd.read_csv(qc_csv)
                for _, qrow in qdf.iterrows():
                    qstem = Path(str(qrow["filename"])).stem
                    qc_lookup[qstem] = dict(qrow)
                    if "recording_stem" in qrow and pd.notna(qrow["recording_stem"]):
                        qc_lookup[str(qrow["recording_stem"])] = dict(qrow)
            except Exception:
                pass

        logger.info("=" * 88)
        logger.info(f"🔬 特征与脑网络分析 [{b_idx}/{len(batches)}]: 批次 [{batch_name}] (共 {len(fif_files)} 份清洗后脑电)")
        logger.info("=" * 88)

        # Pre-load clean recordings & fit group-consistent 64-ch microstates first
        loaded_items: List[Tuple[Path, str, mne.io.BaseRaw, mne.Epochs, Optional[mne.Epochs], bool, Any]] = []
        ms_pool_64ch: List[mne.Epochs] = []

        for fif_p in fif_files:
            orig_stem = re.sub(r"_desc-preproc_raw$", "", fif_p.stem)
            manual_f = sidecar_dir / f"{orig_stem}_manual.json"
            if manual_f.exists() and not args.include_rejected:
                try:
                    mdata = json.loads(manual_f.read_text(encoding="utf-8"))
                    if mdata.get("subject_decision") == "REJECT":
                        logger.info(f"  ⏭️ 跳过人工已剔除被试 (REJECT): {orig_stem}")
                        continue
                except Exception:
                    pass

            raw_clean = mne.io.read_raw_fif(str(fif_p), preload=True, verbose="ERROR")
            n_eeg = len(mne.pick_types(raw_clean.info, eeg=True, exclude=[]))
            profile = detect_project_profile(n_eeg)
            is_64ch = n_eeg >= 32

            epochs = mne.make_fixed_length_epochs(
                raw_clean, duration=2.0, preload=True, reject_by_annotation=True, verbose="ERROR"
            )
            if len(epochs) > 0:
                ep_uv = epochs.get_data(picks="eeg", units="uV")
                ep_ptp = np.max(np.ptp(ep_uv, axis=2), axis=1)
                epochs = epochs[ep_ptp <= 200.0]

            if len(epochs) < 3:
                logger.warning(f"  ⚠️ [{orig_stem}] 有效 2s 干净分段不足 3 段 ({len(epochs)}段)，跳过特征提取。")
                continue

            ep_ms = prepare_microstate_epochs(raw_clean, epoch_sec=2.0) if is_64ch else None
            if is_64ch and ep_ms is not None and len(ep_ms) >= 3:
                ms_pool_64ch.append(ep_ms)

            loaded_items.append((fif_p, orig_stem, raw_clean, epochs, ep_ms, is_64ch, profile))

        # Fit Group-level Canonical Microstates A/B/C/D for 64-ch recordings in this batch
        group_ms_fit = fit_batch_group_microstates(ms_pool_64ch, seed=42) if ms_pool_64ch else None
        group_ms_png: Optional[Path] = None
        if group_ms_fit is not None:
            templates_abcd, ref_ms_info, peak_gev, proto_corrs = group_ms_fit
            group_ms_png = feat_report_dir / "group_microstates_64ch.png"
            plot_group_microstates_figure(templates_abcd, ref_ms_info, peak_gev, proto_corrs, group_ms_png, batch_name)
            # Save numpy templates in preprocessed/<batch>/project_64ch_smoking/features/
            ms_npz_dir = preproc_root / batch_name / "project_64ch_smoking" / "features"
            ms_npz_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                ms_npz_dir / "group_microstates_64ch_templates.npz",
                templates_abcd=templates_abcd,
                ch_names=np.array(ref_ms_info["ch_names"]),
                labels=np.array(MICROSTATE_LABELS),
                peak_gev=peak_gev,
            )
            logger.info(
                f"  🧩 已完成 64 导批次级微状态模板聚类 (A/B/C/D): GFP峰值 GEV={peak_gev*100:.1f}%, 原型匹配={proto_corrs}"
            )

        wide_rows: List[Dict[str, Any]] = []
        long_rows_all: List[Dict[str, Any]] = []
        dash_paths: Dict[str, Path] = {}

        for idx_item, (fif_p, orig_stem, raw_clean, epochs, ep_ms, is_64ch, profile) in enumerate(loaded_items, 1):
            t_s = time.time()
            rec_meta = parse_eeg_recording_metadata(orig_stem)
            qc_info = qc_lookup.get(orig_stem, {})

            # 1. Spectral Parameterization (1/f FOOOF) + IAF + FAA (CAR & CSD) + Complexity
            spec_res = extract_spectral_and_complexity_features(
                epochs=epochs,
                is_high_density_64ch=is_64ch,
                bootstrap_epochs_k=args.bootstrap_epochs,
                n_boot=args.n_boot,
                rng_seed=42,
            )

            # 2. Bootstrap-calibrated dwPLI Connectivity + 64-ch Weighted Graph Metrics
            net_res = extract_dwpli_and_network_features(
                epochs=epochs,
                ind_alpha_rng=spec_res["ind_alpha_rng"],
                is_high_density_64ch=is_64ch,
                bootstrap_epochs_k=args.bootstrap_epochs,
                n_boot=min(30, args.n_boot),
                rng_seed=42,
            )

            # Save full dwPLI matrices in preprocessed/<batch>/<project>/features/
            mat_out_dir = fif_p.parent / "features"
            mat_out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                mat_out_dir / f"{orig_stem}_dwpli_matrices.npz",
                ch_names=np.array(net_res["ch_names"]),
                theta=net_res["matrices"]["theta"],
                alpha=net_res["matrices"]["alpha"],
                ind_alpha=net_res["matrices"]["ind_alpha"],
                beta=net_res["matrices"]["beta"],
            )

            # 3. Backfit 64-ch Microstates (strictly skipped for 16-ch sparse montage)
            ms_res: Optional[Dict[str, Any]] = None
            ms_scalars: Dict[str, Any] = {"ms_enabled": False, "ms_total_gev": np.nan}
            for c_lbl in MICROSTATE_LABELS:
                ms_scalars[f"ms_{c_lbl}_gev"] = np.nan
                ms_scalars[f"ms_{c_lbl}_duration_ms"] = np.nan
                ms_scalars[f"ms_{c_lbl}_occurrence_hz"] = np.nan
                ms_scalars[f"ms_{c_lbl}_coverage_pct"] = np.nan
            for ci in MICROSTATE_LABELS:
                for cj in MICROSTATE_LABELS:
                    if ci != cj:
                        ms_scalars[f"ms_trans_{ci}_to_{cj}"] = np.nan
            ms_scalars["ms_switch_C_D_bidir"] = np.nan

            if is_64ch and group_ms_fit is not None and ep_ms is not None and len(ep_ms) >= 3:
                templates_abcd, ref_ms_info, _, _ = group_ms_fit
                if list(ep_ms.copy().pick("eeg").ch_names) == list(ref_ms_info["ch_names"]):
                    ms_res = backfit_subject_microstates(
                        ep_ms, templates_abcd, min_segment_ms=30.0, bootstrap_epochs_k=args.bootstrap_epochs
                    )
                    ms_scalars.update(ms_res["scalars"])

            # 4. Plot 4-panel visual feature dashboard
            dash_png = feat_dash_dir / f"{orig_stem}_feature_dashboard.png"
            ep_eeg_info = epochs.copy().pick("eeg").info
            plot_subject_feature_dashboard(
                rec_meta=rec_meta,
                filename_fif=fif_p.name,
                project_zh=profile.project_name_zh,
                is_64ch=is_64ch,
                ep_info=ep_eeg_info,
                spec_res=spec_res,
                net_res=net_res,
                ms_res=ms_res,
                out_png=dash_png,
            )
            dash_paths[rec_meta["clean_recording_id"]] = dash_png

            base_meta = {
                "batch_folder": batch_name,
                "orig_stem": orig_stem,
                "clean_recording_id": rec_meta["clean_recording_id"],
                "subject_id": rec_meta["subject_id"],
                "timepoint_tag": rec_meta["timepoint_tag"],
                "state_tag": rec_meta["state_tag"],
                "project": profile.project_name_zh,
                "n_channels": len(ep_eeg_info["ch_names"]),
                "qc_triage_status": qc_info.get("triage_status", "UNKNOWN"),
                "qc_input_stage": qc_info.get("input_stage", "UNKNOWN"),
                "qc_effective_rank": qc_info.get("effective_rank", "N/A"),
            }

            wide_row = {**base_meta, **spec_res["scalars"], **net_res["scalars"], **ms_scalars}
            wide_rows.append(wide_row)

            for lr in (spec_res["long_rows"] + net_res["long_rows"]):
                long_rows_all.append({
                    "batch_folder": batch_name,
                    "subject_id": rec_meta["subject_id"],
                    "timepoint_tag": rec_meta["timepoint_tag"],
                    "state_tag": rec_meta["state_tag"],
                    "clean_recording_id": rec_meta["clean_recording_id"],
                    "qc_triage_status": base_meta["qc_triage_status"],
                    **lr,
                })

            sc = spec_res["scalars"]
            nsc = net_res["scalars"]
            dt = time.time() - t_s
            ms_log = (
                f"MS_GEV={ms_scalars['ms_total_gev']*100:.1f}%, C↔D={ms_scalars['ms_switch_C_D_bidir']:.3f}, Graph_E={nsc['graph_ind_alpha_efficiency']:.3f}"
                if ms_scalars["ms_enabled"]
                else f"16ch粗颗粒额顶dwPLI={nsc['dwpli_ind_alpha_frontoparietal']:.3f} (微状态/图论已安全拦截)"
            )
            logger.info(
                f"  [{idx_item}/{len(loaded_items)}] {rec_meta['clean_recording_id']} ({dt:.1f}s) -> "
                f"1/f斜率={sc['aperiodic_exponent_global']:.2f}(R²={sc['specparam_r2_global']:.3f}) | "
                f"IAF={sc['iaf_cog_hz']:.2f}Hz | FAA={sc['faa_f4_f3_iaf']:+.3f} | {ms_log}"
            )

        df_wide = pd.DataFrame(wide_rows)
        df_long = pd.DataFrame(long_rows_all)
        df_contrasts = compute_within_subject_contrasts(df_wide)

        feat_report_dir.mkdir(parents=True, exist_ok=True)
        wide_csv = feat_report_dir / "features_wide_all.csv"
        long_csv = feat_report_dir / "features_long_roi.csv"
        contrast_csv = feat_report_dir / "within_subject_contrasts.csv"

        df_wide.to_csv(wide_csv, index=False, encoding="utf-8-sig")
        df_long.to_csv(long_csv, index=False, encoding="utf-8-sig")
        if not df_contrasts.empty:
            df_contrasts.to_csv(contrast_csv, index=False, encoding="utf-8-sig")
            logger.info(f"  🔄 检出 {len(df_contrasts)} 组同被试配对数据，已自动导出差值表: {contrast_csv}")

        html_out = generate_batch_feature_html(
            batch_name=batch_name,
            df_wide=df_wide,
            df_contrasts=df_contrasts,
            dash_paths=dash_paths,
            group_ms_png=group_ms_png,
            feat_report_dir=feat_report_dir,
        )
        logger.info(f"✅ 批次 [{batch_name}] 特征与脑网络分析完成 -> 图文报告: {html_out}\n")

        if not df_wide.empty:
            all_batch_wide_dfs.append(df_wide)

    # Save cross-batch master wide table & refresh global portal INDEX_ALL_BATCHES.html
    all_existing_wides = []
    for sub in sorted(report_root.iterdir()):
        w_f = sub / "features" / "features_wide_all.csv"
        if sub.is_dir() and w_f.exists():
            try:
                all_existing_wides.append(pd.read_csv(w_f))
            except Exception:
                pass
    if all_existing_wides:
        master_feat_csv = report_root / "features_wide_all_batches.csv"
        pd.concat(all_existing_wides, ignore_index=True).to_csv(master_feat_csv, index=False, encoding="utf-8-sig")

    try:
        from preprocess_pipeline import update_global_reports_portal
        update_global_reports_portal(report_root)
    except Exception:
        pass

    print("=" * 88)
    print(f"🎉 rsEEG 深度特征、微状态与 dwPLI 脑网络自动化管线运行完毕！(总耗时 {time.time() - t_all:.1f}s)")
    print(f"  📊 跨批次 SPSS/Excel 特征总宽表: {report_root / 'features_wide_all_batches.csv'}")
    print(f"  🌟 全局总导航页 (含特征报告入口): {report_root / 'INDEX_ALL_BATCHES.html'}")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
