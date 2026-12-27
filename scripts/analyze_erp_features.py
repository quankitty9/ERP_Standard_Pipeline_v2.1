#!/usr/bin/env python3
"""
Post-Preprocessing ERP 4-Stage Component, Dual-Track Bootstrap & Morlet ERSP Analyzer
=====================================================================================
Reads cleaned `*_desc-erp-epo.fif` + `*_erp_meta.json` from `preprocessed/<batch>/`
and exports lightweight publication-ready CSV tables, 6-panel subject dashboards,
batch grand-average waveform/topomap figures, and HTML portals into `reports/<batch>/features/`:
  - `erp_stage_long_all.csv`:           Stage-level (`cr_pre`, `cr_post`, `cr_all`) biomarkers
  - `erp_visit_wide_all.csv`:           Visit-level wide table (`_pre`, `_post`, `dSTOP_`, `_allresp`)
  - `reports/erp_visit_wide_all_batches.csv`: Global visit-level master table for R `7-Wave MMRM`
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import bootstrap_runtime

PROJECT_ROOT = bootstrap_runtime(__file__)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mne

from erp_component_engine import (
    ERP_COMPONENT_SPECS,
    resolve_roi_channels,
    quantify_stage_erp_components,
    quantify_stage_ersp_tfr,
    quantify_stage_itpc_and_task_ispc,
    extract_response_locked_beta_and_single_trials,
)
from ddm_computational_engine import (
    fit_stage_wiener_ddm,
    fit_single_trial_neural_ddm_links,
)

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def discover_erp_preprocessed_batches(
    preproc_root: Path,
    batch_filter: str = "",
) -> List[Tuple[str, List[Path]]]:
    """Find all `*_desc-erp-epo.fif` files grouped by batch folder."""
    if not preproc_root.exists():
        return []
    out: List[Tuple[str, List[Path]]] = []
    for entry in sorted(preproc_root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if batch_filter and batch_filter.lower() not in entry.name.lower():
            continue
        fif_files = sorted(entry.rglob("*_desc-erp-epo.fif"))
        if fif_files:
            out.append((entry.name, fif_files))
    return out


def plot_subject_erp_dashboard(
    uid: str,
    meta_json: Dict[str, Any],
    ep_info: mne.Info,
    res_pre: Dict[str, Any],
    res_post: Dict[str, Any],
    res_all: Dict[str, Any],
    tfr_all: Dict[str, Any],
    track_used_label: str,
    out_png: Path,
) -> None:
    """Render a 6-panel publication-grade Individual ERP, Difference Wave, Topomap & ERSP Dashboard."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 10), dpi=145)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)

    ax_fc = fig.add_subplot(gs[0, 0])
    ax_pz = fig.add_subplot(gs[0, 1])
    ax_diff = fig.add_subplot(gs[0, 2])
    ax_topo_p3 = fig.add_subplot(gs[1, 0])
    ax_topo_lpp = fig.add_subplot(gs[1, 1])
    ax_tfr = fig.add_subplot(gs[1, 2])

    times_s = res_all["times_s"]
    times_ms = times_s * 1000.0
    eeg_picks = mne.pick_types(ep_info, eeg=True, exclude=[])
    eeg_info = mne.pick_info(ep_info, sel=eeg_picks, copy=True)
    eeg_names = eeg_info["ch_names"]

    fc_chs = resolve_roi_channels(eeg_names, ("Fz", "FCz", "Cz"), ("Fz", "Cz"))
    pz_chs = resolve_roi_channels(eeg_names, ("CPz", "Pz", "Cz", "CP1", "CP2"), ("Pz", "Cz"))
    fc_idx = [eeg_names.index(c) for c in fc_chs]
    pz_idx = [eeg_names.index(c) for c in pz_chs]

    # Panel 1: Frontal-Central (Fz/FCz/Cz) P200 & N200 Conflict Waveform (Full Session)
    if res_all["evoked_uv"]["smoking"] is not None:
        w_neu_fc = np.mean(res_all["evoked_uv"]["neutral"][fc_idx, :], axis=0)
        w_smk_fc = np.mean(res_all["evoked_uv"]["smoking"][fc_idx, :], axis=0)
        ax_fc.plot(times_ms, w_neu_fc, "--", color="#475569", lw=1.8, label="Neutral Cue (50)")
        ax_fc.plot(times_ms, w_smk_fc, "-", color="#dc2626", lw=2.3, label="Smoking Cue (49)")
        ax_fc.axvspan(150, 250, color="#3b82f6", alpha=0.10, label="P200 Capture")
        ax_fc.axvspan(200, 320, color="#9333ea", alpha=0.12, label="N200 Conflict")
    ax_fc.axvline(0, color="#334155", ls=":", lw=1.1)
    ax_fc.axhline(0, color="#334155", lw=0.8, alpha=0.6)
    sc_all = res_all["scalars"]
    ax_fc.set_title(
        f"A. Frontocentral ROI ({'+'.join(fc_chs)})\nΔP200={sc_all.get('dCue_P200_uv', np.nan):+.2f} μV | ΔN200={sc_all.get('dCue_N200_uv', np.nan):+.2f} μV",
        fontweight="bold", fontsize=10
    )
    ax_fc.set_xlabel("Time Relative to Cue Onset (ms)")
    ax_fc.set_ylabel("Amplitude (μV)")
    ax_fc.legend(loc="upper right", fontsize=7.8)
    ax_fc.grid(alpha=0.25)

    # Panel 2: Centro-Parietal (CPz/Pz) P300 & LPP Waveform (Full Session)
    if res_all["evoked_uv"]["smoking"] is not None:
        w_neu_pz = np.mean(res_all["evoked_uv"]["neutral"][pz_idx, :], axis=0)
        w_smk_pz = np.mean(res_all["evoked_uv"]["smoking"][pz_idx, :], axis=0)
        ax_pz.plot(times_ms, w_neu_pz, "--", color="#475569", lw=1.8, label=f"Neutral (n={sc_all['n_clean_neutral']})")
        ax_pz.plot(times_ms, w_smk_pz, "-", color="#dc2626", lw=2.3, label=f"Smoking (n={sc_all['n_clean_smoking']})")
        ax_pz.axvspan(300, 500, color="#f59e0b", alpha=0.13, label="P300 (300–500 ms)")
        ax_pz.axvspan(500, 1000, color="#ef4444", alpha=0.09, label="LPP (400–1000 ms)")
    ax_pz.axvline(0, color="#334155", ls=":", lw=1.1)
    ax_pz.axhline(0, color="#334155", lw=0.8, alpha=0.6)
    ax_pz.set_title(
        f"B. Centroparietal ROI ({'+'.join(pz_chs[:3])})\nΔP300={sc_all.get('dCue_P300_uv', np.nan):+.2f} μV | ΔLPP={sc_all.get('dCue_LPP_total_uv', np.nan):+.2f} μV",
        fontweight="bold", fontsize=10
    )
    ax_pz.set_xlabel("Time Relative to Cue Onset (ms)")
    ax_pz.set_ylabel("Amplitude (μV)")
    ax_pz.legend(loc="upper right", fontsize=7.8)
    ax_pz.grid(alpha=0.25)

    # Panel 3: Acute STOP Mindfulness Effect on Cue Difference Wave (CR_pre vs CR_post at Pz/CPz)
    if res_pre["evoked_uv"]["diff"] is not None:
        d_pre = np.mean(res_pre["evoked_uv"]["diff"][pz_idx, :], axis=0)
        lpp_pre = res_pre["scalars"].get("dCue_LPP_total_uv", np.nan)
        ax_diff.plot(times_ms, d_pre, "-", color="#dc2626", lw=2.2, label=f"Pre-STOP ΔERP (ΔLPP={lpp_pre:+.2f} μV)")
        ax_diff.fill_between(times_ms, 0, d_pre, color="#dc2626", alpha=0.12)
    if res_post["evoked_uv"]["diff"] is not None:
        d_post = np.mean(res_post["evoked_uv"]["diff"][pz_idx, :], axis=0)
        lpp_post = res_post["scalars"].get("dCue_LPP_total_uv", np.nan)
        ax_diff.plot(times_ms, d_post, "-", color="#059669", lw=2.2, label=f"Post-STOP ΔERP (ΔLPP={lpp_post:+.2f} μV)")
        ax_diff.fill_between(times_ms, 0, d_post, color="#10b981", alpha=0.14)
    ax_diff.axvspan(400, 1000, color="#94a3b8", alpha=0.10)
    ax_diff.axvline(0, color="#334155", ls=":", lw=1.1)
    ax_diff.axhline(0, color="#334155", lw=0.8, alpha=0.6)
    dstop_lpp = (
        res_post["scalars"].get("dCue_LPP_total_uv", np.nan) - res_pre["scalars"].get("dCue_LPP_total_uv", np.nan)
    )
    ax_diff.set_title(
        f"C. Pre- vs. Post-STOP Cue Difference Wave (Smoking − Neutral)\ndSTOP ΔLPP (Post − Pre) = {dstop_lpp:+.2f} μV",
        fontweight="bold", fontsize=10
    )
    ax_diff.set_xlabel("Time Relative to Cue Onset (ms)")
    ax_diff.set_ylabel("ΔCue Amplitude (μV)")
    ax_diff.legend(loc="upper right", fontsize=7.8)
    ax_diff.grid(alpha=0.25)

    # Panel 4 & 5: Scalp Topomaps of ΔP300 (300-500ms) & ΔLPP (400-1000ms)
    if res_all["evoked_uv"]["diff"] is not None:
        diff_mat = res_all["evoked_uv"]["diff"]
        m_p3 = (times_s >= 0.300) & (times_s <= 0.500)
        m_lpp = (times_s >= 0.400) & (times_s <= 1.000)
        topo_p3 = np.mean(diff_mat[:, m_p3], axis=1)
        topo_lpp = np.mean(diff_mat[:, m_lpp], axis=1)
        vmax_p3 = max(1.5, float(np.percentile(np.abs(topo_p3), 98)))
        vmax_lpp = max(1.5, float(np.percentile(np.abs(topo_lpp), 98)))

        im1, _ = mne.viz.plot_topomap(topo_p3, eeg_info, axes=ax_topo_p3, show=False, cmap="RdBu_r", vlim=(-vmax_p3, vmax_p3), contours=5)
        plt.colorbar(im1, ax=ax_topo_p3, fraction=0.046, pad=0.04, label="μV")
        ax_topo_p3.set_title(f"D. ΔP300 Scalp Topography (300–500 ms)\nSmoking − Neutral (±{vmax_p3:.1f} μV)", fontweight="bold", fontsize=10)

        im2, _ = mne.viz.plot_topomap(topo_lpp, eeg_info, axes=ax_topo_lpp, show=False, cmap="RdBu_r", vlim=(-vmax_lpp, vmax_lpp), contours=5)
        plt.colorbar(im2, ax=ax_topo_lpp, fraction=0.046, pad=0.04, label="μV")
        ax_topo_lpp.set_title(f"E. ΔLPP Scalp Topography (400–1000 ms)\nSmoking − Neutral (±{vmax_lpp:.1f} μV)", fontweight="bold", fontsize=10)
    else:
        ax_topo_p3.text(0.5, 0.5, "Insufficient Clean Trials", ha="center", va="center")
        ax_topo_lpp.text(0.5, 0.5, "Insufficient Clean Trials", ha="center", va="center")

    # Panel 6: Morlet Time-Frequency ΔERSP (Frontal Midline Theta & Beta, Smoking - Neutral)
    if tfr_all["frontal_diff_db"] is not None:
        f_arr = tfr_all["freqs"]
        mat_db = tfr_all["frontal_diff_db"]
        vlim_db = max(1.2, float(np.percentile(np.abs(mat_db), 97)))
        pcm = ax_tfr.pcolormesh(times_ms, f_arr, mat_db, cmap="RdBu_r", vmin=-vlim_db, vmax=vlim_db, shading="auto")
        plt.colorbar(pcm, ax=ax_tfr, fraction=0.046, pad=0.04, label="ΔERSP (dB)")
        ax_tfr.axvline(0, color="#0f172a", ls=":", lw=1.2)
        ax_tfr.axhspan(4.0, 8.0, xmin=(200 + 200) / 1200.0, xmax=(500 + 200) / 1200.0, fill=False, ec="#0f172a", ls="--", lw=1.3)
        fmt_val = tfr_all["scalars"].get("dCue_fmt_theta_db", np.nan)
        ax_tfr.set_title(f"F. Frontocentral Time-Frequency ΔERSP (Smoking − Neutral)\nConflict ΔFMT (4–8 Hz) = {fmt_val:+.2f} dB", fontweight="bold", fontsize=10)
        ax_tfr.set_xlabel("Time Relative to Cue Onset (ms)")
        ax_tfr.set_ylabel("Frequency (Hz)")
    else:
        ax_tfr.text(0.5, 0.5, "Insufficient Trials for TFR", ha="center", va="center")

    triage = meta_json.get("qc_triage_status", "PASS")
    fig.suptitle(
        f"Two-Choice Smoking Cue-Reactivity Oddball ERP & Time-Frequency Dashboard | {uid} | QC: {triage} | Track: {track_used_label}",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(str(out_png), dpi=145)
    plt.close(fig)


def plot_batch_grand_average_erp(
    batch_name: str,
    ep_info: mne.Info,
    times_s: np.ndarray,
    subj_evokeds_pre: List[Dict[str, np.ndarray]],
    subj_evokeds_post: List[Dict[str, np.ndarray]],
    subj_evokeds_all: List[Dict[str, np.ndarray]],
    out_png: Path,
) -> None:
    """Plot Batch Grand-Average Waveforms (Fz/FCz & CPz/Pz, SEM ribbons) and ΔP300/ΔLPP Topomaps."""
    if not subj_evokeds_all:
        return
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), dpi=150)

    eeg_picks = mne.pick_types(ep_info, eeg=True, exclude=[])
    eeg_info = mne.pick_info(ep_info, sel=eeg_picks, copy=True)
    eeg_names = eeg_info["ch_names"]
    fc_idx = [eeg_names.index(c) for c in resolve_roi_channels(eeg_names, ("Fz", "FCz", "Cz"), ("Fz", "Cz"))]
    pz_idx = [eeg_names.index(c) for c in resolve_roi_channels(eeg_names, ("CPz", "Pz", "Cz", "CP1", "CP2"), ("Pz", "Cz"))]
    t_ms = times_s * 1000.0
    n_sub = len(subj_evokeds_all)

    neu_stack = np.stack([d["neutral"] for d in subj_evokeds_all], axis=0)
    smk_stack = np.stack([d["smoking"] for d in subj_evokeds_all], axis=0)
    diff_stack = smk_stack - neu_stack

    # Subplot 1: Grand Average Frontal-Central
    fc_neu = np.mean(neu_stack[:, fc_idx, :], axis=1)
    fc_smk = np.mean(smk_stack[:, fc_idx, :], axis=1)
    axes[0].plot(t_ms, np.mean(fc_neu, axis=0), "--", color="#475569", lw=2, label="Neutral (50)")
    axes[0].plot(t_ms, np.mean(fc_smk, axis=0), "-", color="#dc2626", lw=2.4, label="Smoking (49)")
    if n_sub >= 2:
        sem_s = np.std(fc_smk, axis=0, ddof=1) / np.sqrt(n_sub)
        axes[0].fill_between(t_ms, np.mean(fc_smk, axis=0) - sem_s, np.mean(fc_smk, axis=0) + sem_s, color="#dc2626", alpha=0.16)
    axes[0].axvspan(200, 320, color="#9333ea", alpha=0.11, label="N200 Window")
    axes[0].axvline(0, color="#334155", ls=":")
    axes[0].axhline(0, color="#334155", lw=0.8)
    axes[0].set_title(f"A. Frontocentral Grand Average (N={n_sub})\nP200 Capture & N200 Conflict Control", fontweight="bold", fontsize=10)
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude (μV)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Subplot 2: Grand Average Centro-Parietal + Pre vs Post ΔERP
    pz_neu = np.mean(neu_stack[:, pz_idx, :], axis=1)
    pz_smk = np.mean(smk_stack[:, pz_idx, :], axis=1)
    axes[1].plot(t_ms, np.mean(pz_neu, axis=0), "--", color="#475569", lw=2, label="Neutral (50)")
    axes[1].plot(t_ms, np.mean(pz_smk, axis=0), "-", color="#dc2626", lw=2.4, label="Smoking (49)")
    if subj_evokeds_pre and subj_evokeds_post:
        d_pre_g = np.mean([np.mean(x["diff"][pz_idx, :], axis=0) for x in subj_evokeds_pre], axis=0)
        d_post_g = np.mean([np.mean(x["diff"][pz_idx, :], axis=0) for x in subj_evokeds_post], axis=0)
        axes[1].plot(t_ms, d_pre_g, ":", color="#b45309", lw=1.8, label="ΔERP (Pre-STOP)")
        axes[1].plot(t_ms, d_post_g, "-.", color="#059669", lw=1.9, label="ΔERP (Post-STOP)")
    axes[1].axvspan(300, 500, color="#f59e0b", alpha=0.11)
    axes[1].axvspan(500, 1000, color="#ef4444", alpha=0.08)
    axes[1].axvline(0, color="#334155", ls=":")
    axes[1].axhline(0, color="#334155", lw=0.8)
    axes[1].set_title(f"B. Centroparietal Grand Average (N={n_sub})\nP300 Salience & Sustained LPP", fontweight="bold", fontsize=10)
    axes[1].set_xlabel("Time (ms)")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(alpha=0.25)

    # Subplot 3 & 4: Group ΔP300 & ΔLPP Topomaps
    g_diff = np.mean(diff_stack, axis=0)
    m_p3 = (times_s >= 0.300) & (times_s <= 0.500)
    m_lpp = (times_s >= 0.400) & (times_s <= 1.000)
    tp3 = np.mean(g_diff[:, m_p3], axis=1)
    tlpp = np.mean(g_diff[:, m_lpp], axis=1)
    vp3 = max(1.2, float(np.percentile(np.abs(tp3), 98)))
    vlpp = max(1.2, float(np.percentile(np.abs(tlpp), 98)))
    im_a, _ = mne.viz.plot_topomap(tp3, eeg_info, axes=axes[2], show=False, cmap="RdBu_r", vlim=(-vp3, vp3), contours=5)
    plt.colorbar(im_a, ax=axes[2], fraction=0.046, pad=0.04, label="μV")
    axes[2].set_title("C. Grand-Average ΔP300 Topography\n(300–500 ms, Smoking − Neutral)", fontweight="bold", fontsize=10)

    im_b, _ = mne.viz.plot_topomap(tlpp, eeg_info, axes=axes[3], show=False, cmap="RdBu_r", vlim=(-vlpp, vlpp), contours=5)
    plt.colorbar(im_b, ax=axes[3], fraction=0.046, pad=0.04, label="μV")
    axes[3].set_title("D. Grand-Average ΔLPP Topography\n(400–1000 ms, Smoking − Neutral)", fontweight="bold", fontsize=10)

    fig.suptitle(f"Cohort Grand-Average Smoking Cue-Reactivity ERP Waveforms & Difference Topographies | Batch: {batch_name} (N={n_sub})", fontsize=12.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.01, 1, 0.91])
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def write_erp_feature_html(
    feat_dir: Path,
    batch_name: str,
    df_visit: pd.DataFrame,
    has_group_fig: bool,
) -> Path:
    out_html = feat_dir / "ERP_FEATURE_ANALYSIS_REPORT.html"
    rows_html = []
    for _, r in df_visit.iterrows():
        uid = str(r["clean_recording_id"])
        fig_rel = f"figures/{quote(uid)}_erp_feature_dashboard.png"
        st = str(r["qc_triage_status"])
        b_cls = "background:#d1fae5;color:#065f46" if st == "PASS" else ("background:#fef3c7;color:#92400e" if st == "MANUAL_REVIEW" else "background:#ffe4e6;color:#9f1239")
        rows_html.append(f"""
        <tr>
          <td><b>{uid}</b><br><small style="color:#64748b">被试: {r['subject_id']} | 波次: {r['timepoint_tag']}</small></td>
          <td><span style="padding:3px 8px;border-radius:999px;font-size:12px;font-weight:600;{b_cls}">{st}</span></td>
          <td>pre: {r.get('erp_dCue_N200_pre', np.nan):+.2f} μV<br>post: {r.get('erp_dCue_N200_post', np.nan):+.2f} μV</td>
          <td>pre: <b>{r.get('erp_dCue_P300_pre', np.nan):+.2f} μV</b><br>post: <b>{r.get('erp_dCue_P300_post', np.nan):+.2f} μV</b></td>
          <td>pre: <b>{r.get('erp_dCue_LPP_early_pre', np.nan):+.2f}</b> / {r.get('erp_dCue_LPP_late_pre', np.nan):+.2f} μV<br>
              post: <b>{r.get('erp_dCue_LPP_early_post', np.nan):+.2f}</b> / {r.get('erp_dCue_LPP_late_post', np.nan):+.2f} μV</td>
          <td><b>{r.get('dSTOP_erp_dCue_LPP_total', np.nan):+.2f} μV</b><br><small style="color:#64748b">全键轨: {r.get('dSTOP_erp_dCue_LPP_total_allresp', np.nan):+.2f} μV</small></td>
          <td>{r.get('erp_dCue_fmt_theta_db_pre', np.nan):+.2f} dB (pre)<br>{r.get('erp_dCue_fmt_theta_db_post', np.nan):+.2f} dB (post)<br><small style="color:#64748b">ΔITPC(pre): {r.get('erp_dCue_fmt_theta_itpc_pre', np.nan):+.3f}</small></td>
          <td>pre: <b>a={r.get('ddm_a_pre', np.nan):.2f}</b> | Δv={r.get('ddm_dCue_v_pre', np.nan):+.2f}<br>post: <b>a={r.get('ddm_a_post', np.nan):.2f}</b> | β(FMT➔a)={r.get('ddm_beta_FMT_to_boundary_all', np.nan):+.3f}</td>
          <td>pre: {r.get('beh_dRT_ms_pre', np.nan):+.1f} ms<br>post: {r.get('beh_dRT_ms_post', np.nan):+.1f} ms</td>
          <td><a href="{fig_rel}" target="_blank">📈 六宫格ERP看板</a></td>
        </tr>""")

    grp_img_html = (
        '<div style="margin:16px 0"><img src="figures/GROUP_GRAND_AVERAGE_ERP.png" style="width:100%;border-radius:10px;border:1px solid #cbd5e1"></div>'
        if has_group_fig else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>ERP 四幕剧、时频相位与 EEG-DDM 计算模型报告 - {batch_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; margin:24px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; margin-bottom:20px; box-shadow:0 1px 3px rgba(0,0,0,0.04); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:10px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  a {{ color:#2563eb; text-decoration:none; font-weight:500; }}
</style></head><body>
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <h2 style="margin:0">🧬 吸烟线索双选择 Oddball ERP、相位同步与 EEG-DDM 计算精神病学报告 — <code>{batch_name}</code></h2>
      <a href="../ERP_QC_OVERVIEW_REPORT.html">&larr; 返回第 1 阶段 QC 报告</a>
    </div>
    <p style="color:#475569;font-size:13.5px">所有 <code>ΔCue</code> 均为同阶段内 <b>吸烟图片 (49) − 中性图片 (50)</b>（ERP、ITPC 与 Task-ISPC 均经 4:1 等试次 Bootstrap / PPC 无偏校准）；同时内置精确 Navarro-Fuss <b>Wiener 漂移扩散模型 (EEG-DDM)</b> 提取冲动抑制边界 <code>a</code>、证据漂移率 <code>v</code> 及单试次 <code>FMT➔a</code> 耦合斜率（完整单试次 <code>HDDM/brms</code> 数据集已存至 <code>preprocessed/{batch_name}/features/erp_single_trials_ddm_all.csv.gz</code>）。</p>
    {grp_img_html}
    <p style="font-size:13px">📥 导出表格：<a href="erp_visit_wide_all.csv">波次级总宽表 (erp_visit_wide_all.csv, 含 ERP+ITPC+ISPC+PMBR+DDM 对接 R MMRM)</a> | <a href="erp_stage_long_all.csv">分阶段长宽表 (erp_stage_long_all.csv)</a></p>
    <table>
      <thead><tr>
        <th>被试_波次</th><th>状态</th><th>前额冲突 ΔN200<br>(200-320ms)</th><th>动机显著性 ΔP300<br>(300-500ms)</th>
        <th>持续渴求 ΔLPP<br>早(400-700) / 晚(700-1000)</th><th>即时正念效应<br>dSTOP_ΔLPP</th>
        <th>前中 Theta<br>ΔERSP & ΔITPC</th><th>EEG-DDM 计算参数<br>阈值 a / 漂移 Δv / β(FMT➔a)</th><th>行为抑制代价<br>ΔRT</th><th>个体看板</th>
      </tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html


def write_global_erp_portal(report_root: Path, batch_summaries: List[Dict[str, Any]]) -> Path:
    portal_path = report_root / "ERP_INDEX_ALL_BATCHES.html"
    cards = []
    for b in batch_summaries:
        bn = b["batch_name"]
        cards.append(f"""
        <tr>
          <td><b><code>{bn}</code></b></td>
          <td>{b['n_recordings']}</td>
          <td>🟢 {b['n_pass']} / 🟡 {b['n_warn']} / 🔴 {b['n_rej']}</td>
          <td><a href="{quote(bn)}/ERP_QC_OVERVIEW_REPORT.html">📋 第1阶段: QC与行为法医总览</a></td>
          <td><a href="{quote(bn)}/features/ERP_FEATURE_ANALYSIS_REPORT.html">🧬 第2阶段: P200/N200/P300/LPP 特征看板</a></td>
        </tr>""")
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>ERP 全局批次报告总导航</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; margin:32px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:24px; max-width:1100px; margin:0 auto; box-shadow:0 1px 3px rgba(0,0,0,0.05); }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; margin-top:16px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:12px 10px; text-align:left; }}
  th {{ background:#f1f5f9; }}
  a {{ color:#2563eb; text-decoration:none; font-weight:600; }}
</style></head><body>
  <div class="card">
    <h2 style="margin-top:0">⚡ 正念戒烟双选择 Oddball ERP — 全局批次报告导航中心</h2>
    <p style="color:#475569">全局合并宽表（可直接喂入 R 7-Wave MMRM 管线）：<a href="erp_visit_wide_all_batches.csv"><code>reports/erp_visit_wide_all_batches.csv</code></a> | rsEEG 总导航：<a href="INDEX_ALL_BATCHES.html"><code>INDEX_ALL_BATCHES.html</code></a></p>
    <table>
      <thead><tr><th>批次文件夹</th><th>有效 ERP 份数</th><th>红黄绿灯统计</th><th>质检与打标审计</th><th>ERP 四幕剧与时频特征</th></tr></thead>
      <tbody>{''.join(cards)}</tbody>
    </table>
  </div>
</body></html>"""
    with open(portal_path, "w", encoding="utf-8") as f:
        f.write(html)
    return portal_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ERP 4-Stage Component & Time-Frequency Feature Analyzer")
    parser.add_argument("--preproc-dir", type=str, default=str(PROJECT_ROOT / "preprocessed"))
    parser.add_argument("--report-dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--batch", type=str, default="", help="Filter by batch name")
    parser.add_argument("--n-boot", type=int, default=200, help="Bootstrap iterations for 4:1 trial-matched dCue")
    args = parser.parse_args()

    preproc_root = Path(args.preproc_dir).resolve()
    report_root = Path(args.report_dir).resolve()
    batches = discover_erp_preprocessed_batches(preproc_root, batch_filter=args.batch)
    if not batches:
        print(f"⚠️ 未在 {preproc_root} 下找到清洗后的 `*_desc-erp-epo.fif` 文件。")
        return

    global_visit_dfs: List[pd.DataFrame] = []
    batch_portal_rows: List[Dict[str, Any]] = []

    for batch_name, epo_files in batches:
        print(f"\n🧬 正在提取批次 [{batch_name}] 的 ERP 四幕剧成分 (P200/N200/P300/LPP) 与时频特征 (共 {len(epo_files)} 份) ...")
        feat_dir = report_root / batch_name / "features"
        fig_dir = feat_dir / "figures"
        feat_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

        stage_rows: List[Dict[str, Any]] = []
        visit_rows: List[Dict[str, Any]] = []
        batch_trial_dfs: List[pd.DataFrame] = []

        grp_evk_pre: List[Dict[str, np.ndarray]] = []
        grp_evk_post: List[Dict[str, np.ndarray]] = []
        grp_evk_all: List[Dict[str, np.ndarray]] = []
        ref_info: Optional[mne.Info] = None
        ref_times: Optional[np.ndarray] = None

        for epo_path in epo_files:
            uid = epo_path.name.replace("_desc-erp-epo.fif", "")
            meta_p = epo_path.parent / f"{uid}_erp_meta.json"
            meta_json: Dict[str, Any] = {}
            if meta_p.exists():
                with open(meta_p, "r", encoding="utf-8") as f:
                    meta_json = json.load(f)

            rec_meta = meta_json.get("recording_metadata", {"recording_uid": uid, "subject_id": uid.split("_")[0], "timepoint_tag": "BS"})
            subj_id = rec_meta["subject_id"]
            tp_tag = rec_meta["timepoint_tag"]
            triage_st = meta_json.get("qc_triage_status", "PASS")
            manual_sidecar_p = report_root / "manual_decisions" / f"{uid}_manual.json"
            if manual_sidecar_p.exists():
                try:
                    m_dec = json.loads(manual_sidecar_p.read_text(encoding="utf-8")).get("subject_decision", "")
                    if m_dec == "PASS":
                        triage_st = "PASS"
                    elif m_dec == "REJECT":
                        triage_st = "REJECT_OR_HEAVY_CLEAN"
                except Exception:
                    pass
            beh_dict = meta_json.get("behavioral_by_stage", {})
            key_rev_blks = meta_json.get("key_reversal_blocks", [])

            epochs = mne.read_epochs(str(epo_path), preload=True, verbose="ERROR")
            ref_info = epochs.info
            ref_times = epochs.times

            # Extract response-locked motor Beta (ERD & PMBR) + full single-trial table for Paper 3 EEG-HDDM
            st_pack = extract_response_locked_beta_and_single_trials(
                epochs=epochs,
                batch_name=batch_name,
                recording_uid=uid,
                subject_id=subj_id,
                timepoint_tag=tp_tag,
            )
            df_trials_uid = st_pack["df_trials"]
            stage_beta_map = st_pack["stage_beta_scalars"]
            if not df_trials_uid.empty:
                batch_trial_dfs.append(df_trials_uid)

            # Quantify across stages (`cr_pre`, `cr_post`, `cr_all`) x Dual Tracks + Paper 3 ITPC/ISPC & Wiener DDM
            comp_corr: Dict[str, Dict[str, Any]] = {}
            comp_allr: Dict[str, Dict[str, Any]] = {}
            tfr_corr: Dict[str, Dict[str, Any]] = {}
            phase_corr: Dict[str, Dict[str, Any]] = {}
            ddm_stage_map: Dict[str, Dict[str, float]] = {}

            for st_name in ("cr_pre", "cr_post", "cr_all"):
                comp_corr[st_name] = quantify_stage_erp_components(epochs, stage=st_name, track="corr", n_boot=args.n_boot)
                comp_allr[st_name] = quantify_stage_erp_components(epochs, stage=st_name, track="allresp", n_boot=args.n_boot)
                tfr_corr[st_name] = quantify_stage_ersp_tfr(epochs, stage=st_name, track="corr")
                phase_corr[st_name] = quantify_stage_itpc_and_task_ispc(epochs, stage=st_name, track="corr", n_boot=min(50, args.n_boot))

                if not df_trials_uid.empty:
                    sub_tr = df_trials_uid if st_name == "cr_all" else df_trials_uid[df_trials_uid["stage"] == st_name]
                    ddm_stage_map[st_name] = fit_stage_wiener_ddm(sub_tr)
                else:
                    ddm_stage_map[st_name] = fit_stage_wiener_ddm(pd.DataFrame())

                # Build stage-level row obeying the 6-column Primary Key Contract
                st_beh = beh_dict.get(st_name, {})
                row_s: Dict[str, Any] = {
                    "batch_folder": batch_name,
                    "clean_recording_id": f"{uid}_{st_name}",
                    "subject_id": subj_id,
                    "timepoint_tag": tp_tag,
                    "state_tag": st_name,
                    "qc_triage_status": triage_st,
                    "key_reversal_blocks": ",".join(map(str, key_rev_blks)),
                }
                row_s.update(st_beh)
                for k, v in comp_corr[st_name]["scalars"].items():
                    row_s[f"erp_{k}"] = v
                for k, v in comp_allr[st_name]["scalars"].items():
                    row_s[f"erp_{k}_allresp"] = v
                for k, v in tfr_corr[st_name]["scalars"].items():
                    row_s[f"tfr_{k}"] = v
                for k, v in phase_corr[st_name]["scalars"].items():
                    row_s[f"phase_{k}"] = v
                for k, v in stage_beta_map.get(st_name, {}).items():
                    row_s[f"motor_{k}"] = v
                row_s.update(ddm_stage_map[st_name])
                stage_rows.append(row_s)

            # Fit Single-Trial Neural-Wiener Regression Links (`Paper 3 Figure 1 Panel C`) across full visit
            ddm_links = fit_single_trial_neural_ddm_links(df_trials_uid, base_ddm_all=ddm_stage_map.get("cr_all"))

            # Build visit-level wide row (`_pre`, `_post`, `dSTOP_ = post - pre`, `_all`, plus `_allresp` sensitivity)
            v_row: Dict[str, Any] = {
                "batch_folder": batch_name,
                "clean_recording_id": uid,
                "subject_id": subj_id,
                "timepoint_tag": tp_tag,
                "state_tag": "erp_visit",
                "qc_triage_status": triage_st,
                "key_reversal_blocks": ",".join(map(str, key_rev_blks)),
            }

            stage_map = [("pre", "cr_pre"), ("post", "cr_post"), ("all", "cr_all")]
            for short_s, full_s in stage_map:
                sc_c = comp_corr[full_s]["scalars"]
                sc_a = comp_allr[full_s]["scalars"]
                tf_c = tfr_corr[full_s]["scalars"]
                ph_c = phase_corr[full_s]["scalars"]
                mb_c = stage_beta_map.get(full_s, {})
                ddm_c = ddm_stage_map[full_s]
                bh = beh_dict.get(full_s, {})

                v_row[f"n_clean_smk_{short_s}"] = sc_c["n_clean_smoking"]
                v_row[f"n_clean_neu_{short_s}"] = sc_c["n_clean_neutral"]
                v_row[f"n_clean_smk_{short_s}_allresp"] = sc_a["n_clean_smoking"]

                # Behavioral biomarkers
                v_row[f"beh_rt_smk_ms_{short_s}"] = bh.get("beh_rt_smoking_mean_ms", np.nan)
                v_row[f"beh_rt_neu_ms_{short_s}"] = bh.get("beh_rt_neutral_mean_ms", np.nan)
                v_row[f"beh_dRT_ms_{short_s}"] = bh.get("beh_dRT_mean_ms", np.nan)
                v_row[f"beh_acc_pct_{short_s}"] = bh.get("beh_acc_overall_pct", np.nan)
                v_row[f"beh_err_smoking_pct_{short_s}"] = bh.get("beh_commission_err_smoking_pct", np.nan)
                v_row[f"beh_dErr_pct_{short_s}"] = bh.get("beh_dErr_smoking_minus_neutral_pct", np.nan)

                # Primary Track (`_corr`) & Sensitivity Track (`_allresp`) ERP biomarkers
                for spec in ERP_COMPONENT_SPECS:
                    cn = spec.name
                    v_row[f"erp_{cn}_smk_{short_s}"] = sc_c.get(f"{cn}_smk_uv", np.nan)
                    v_row[f"erp_{cn}_neu_{short_s}"] = sc_c.get(f"{cn}_neu_uv", np.nan)
                    v_row[f"erp_dCue_{cn}_{short_s}"] = sc_c.get(f"dCue_{cn}_uv", np.nan)
                    v_row[f"erp_dCue_{cn}_boot_{short_s}"] = sc_c.get(f"dCue_{cn}_boot_uv", np.nan)
                    v_row[f"erp_sme_dCue_{cn}_{short_s}"] = sc_c.get(f"sme_dCue_{cn}_uv", np.nan)
                    v_row[f"erp_dCue_{cn}_{short_s}_allresp"] = sc_a.get(f"dCue_{cn}_uv", np.nan)
                    if spec.compute_latency:
                        v_row[f"erp_{cn}_smk_lat50_ms_{short_s}"] = sc_c.get(f"{cn}_smk_lat50_ms", np.nan)

                # Time-frequency ERSP, ITPC Phase Resetting, Transient Task ISPC & Response-Locked Motor Beta
                v_row[f"erp_dCue_fmt_theta_db_{short_s}"] = tf_c.get("dCue_fmt_theta_db", np.nan)
                v_row[f"erp_dCue_post_alpha_db_{short_s}"] = tf_c.get("dCue_post_alpha_db", np.nan)
                v_row[f"erp_fmt_theta_itpc_smk_{short_s}"] = ph_c.get("fmt_theta_itpc_smk", np.nan)
                v_row[f"erp_dCue_fmt_theta_itpc_{short_s}"] = ph_c.get("dCue_fmt_theta_itpc", np.nan)
                v_row[f"erp_dCue_fmt_theta_ppc_{short_s}"] = ph_c.get("dCue_fmt_theta_ppc", np.nan)
                v_row[f"erp_dCue_post_alpha_itpc_{short_s}"] = ph_c.get("dCue_post_alpha_itpc", np.nan)
                v_row[f"erp_dCue_task_ispc_theta_fc_dlpfc_{short_s}"] = ph_c.get("dCue_task_ispc_theta_fc_dlpfc", np.nan)
                v_row[f"erp_dCue_task_ispc_theta_fp_{short_s}"] = ph_c.get("dCue_task_ispc_theta_fp", np.nan)
                v_row[f"erp_motor_pmbr_smk_db_{short_s}"] = mb_c.get("motor_pmbr_smk_db", np.nan)
                v_row[f"erp_dCue_motor_pmbr_db_{short_s}"] = mb_c.get("dCue_motor_pmbr_db", np.nan)
                v_row[f"erp_dCue_motor_beta_erd_db_{short_s}"] = mb_c.get("dCue_motor_beta_erd_db", np.nan)

                # Paper 3 Wiener Drift-Diffusion Model (DDM) Stage Parameters
                v_row[f"ddm_a_{short_s}"] = ddm_c.get("ddm_a", np.nan)
                v_row[f"ddm_v_neu_{short_s}"] = ddm_c.get("ddm_v_neu", np.nan)
                v_row[f"ddm_v_smk_{short_s}"] = ddm_c.get("ddm_v_smk", np.nan)
                v_row[f"ddm_dCue_v_{short_s}"] = ddm_c.get("ddm_dCue_v", np.nan)
                v_row[f"ddm_t0_sec_{short_s}"] = ddm_c.get("ddm_t0_sec", np.nan)

            # Visit-wide Single-Trial Neural-DDM Link Slopes (`Paper 3 Figure 1 Panel C`)
            v_row["ddm_beta_FMT_to_boundary_all"] = ddm_links.get("ddm_beta_FMT_to_boundary", np.nan)
            v_row["ddm_beta_ISPC_to_boundary_all"] = ddm_links.get("ddm_beta_ISPC_to_boundary", np.nan)
            v_row["ddm_gamma_LPP_to_drift_all"] = ddm_links.get("ddm_gamma_LPP_to_drift", np.nan)
            v_row["ddm_beta_PMBR_rt_ms_all"] = ddm_links.get("ddm_beta_PMBR_rt_ms", np.nan)

            # Acute Within-Session 5-min STOP Modulation Deltas (`dSTOP_ = post - pre`)
            for cn in [s.name for s in ERP_COMPONENT_SPECS]:
                pre_v = v_row.get(f"erp_dCue_{cn}_pre", np.nan)
                post_v = v_row.get(f"erp_dCue_{cn}_post", np.nan)
                v_row[f"dSTOP_erp_dCue_{cn}"] = round(post_v - pre_v, 4) if (np.isfinite(pre_v) and np.isfinite(post_v)) else np.nan

                pre_a = v_row.get(f"erp_dCue_{cn}_pre_allresp", np.nan)
                post_a = v_row.get(f"erp_dCue_{cn}_post_allresp", np.nan)
                v_row[f"dSTOP_erp_dCue_{cn}_allresp"] = round(post_a - pre_a, 4) if (np.isfinite(pre_a) and np.isfinite(post_a)) else np.nan

            for extra_m in (
                "erp_dCue_fmt_theta_db",
                "erp_dCue_post_alpha_db",
                "erp_dCue_fmt_theta_itpc",
                "erp_dCue_task_ispc_theta_fc_dlpfc",
                "erp_dCue_task_ispc_theta_fp",
                "erp_dCue_motor_pmbr_db",
                "ddm_a",
                "ddm_v_smk",
                "ddm_dCue_v",
                "beh_dRT_ms",
                "beh_err_smoking_pct",
            ):
                p0 = v_row.get(f"{extra_m}_pre", np.nan)
                p1 = v_row.get(f"{extra_m}_post", np.nan)
                v_row[f"dSTOP_{extra_m}"] = round(p1 - p0, 4) if (np.isfinite(p0) and np.isfinite(p1)) else np.nan

            visit_rows.append(v_row)

            # For subject dashboard: if key_reversal happened and _corr had <15 trials in a half, plot _allresp with clear note; else _corr
            use_allresp_plot = bool(key_rev_blks) and (
                comp_corr["cr_pre"]["scalars"]["n_clean_smoking"] < 15
                or comp_corr["cr_post"]["scalars"]["n_clean_smoking"] < 15
            )
            plot_src = comp_allr if use_allresp_plot else comp_corr
            lbl_track = "All-Response Sensitivity Track (_allresp, Key-Reversal Rescue)" if use_allresp_plot else "Strict Correct-Response Primary Track (_corr, Trigger 51)"

            plot_subject_erp_dashboard(
                uid=uid,
                meta_json=meta_json,
                ep_info=epochs.info,
                res_pre=plot_src["cr_pre"],
                res_post=plot_src["cr_post"],
                res_all=plot_src["cr_all"],
                tfr_all=tfr_corr["cr_all"],
                track_used_label=lbl_track,
                out_png=fig_dir / f"{uid}_erp_feature_dashboard.png",
            )

            # Include non-REJECT subjects in batch grand average
            if triage_st != "REJECT_OR_HEAVY_CLEAN" and plot_src["cr_all"]["evoked_uv"]["smoking"] is not None:
                grp_evk_all.append(plot_src["cr_all"]["evoked_uv"])
                if plot_src["cr_pre"]["evoked_uv"]["diff"] is not None and plot_src["cr_post"]["evoked_uv"]["diff"] is not None:
                    grp_evk_pre.append(plot_src["cr_pre"]["evoked_uv"])
                    grp_evk_post.append(plot_src["cr_post"]["evoked_uv"])

            print(
                f"  ✅ [{uid}] ΔP300(pre/post)={v_row['erp_dCue_P300_pre']:+.2f}/{v_row['erp_dCue_P300_post']:+.2f} μV | "
                f"ΔLPP(pre/post)={v_row['erp_dCue_LPP_total_pre']:+.2f}/{v_row['erp_dCue_LPP_total_post']:+.2f} μV | "
                f"DDM a(pre/post)={v_row['ddm_a_pre']:.2f}/{v_row['ddm_a_post']:.2f} | "
                f"β(FMT➔a)={v_row['ddm_beta_FMT_to_boundary_all']:+.3f}"
            )

        df_stage = pd.DataFrame(stage_rows)
        df_visit = pd.DataFrame(visit_rows)
        df_stage.to_csv(feat_dir / "erp_stage_long_all.csv", index=False, encoding="utf-8-sig")
        df_visit.to_csv(feat_dir / "erp_visit_wide_all.csv", index=False, encoding="utf-8-sig")
        global_visit_dfs.append(df_visit)

        # Save heavy Single-Trial Neuro-Behavioral DDM table in `preprocessed/<batch>/features/` (Three-Tier Storage Contract!)
        if batch_trial_dfs:
            preproc_feat_dir = preproc_root / batch_name / "features"
            preproc_feat_dir.mkdir(parents=True, exist_ok=True)
            df_trials_batch = pd.concat(batch_trial_dfs, ignore_index=True)
            st_gz_path = preproc_feat_dir / "erp_single_trials_ddm_all.csv.gz"
            df_trials_batch.to_csv(st_gz_path, index=False, compression="gzip", encoding="utf-8")
            print(f"  💾 已导出单试次 EEG-HDDM 建模表 ({len(df_trials_batch)} 试次): {st_gz_path}")

        has_grp_fig = False
        if grp_evk_all and ref_info is not None and ref_times is not None:
            plot_batch_grand_average_erp(
                batch_name, ref_info, ref_times, grp_evk_pre, grp_evk_post, grp_evk_all,
                out_png=fig_dir / "GROUP_GRAND_AVERAGE_ERP.png"
            )
            has_grp_fig = True

        feat_html = write_erp_feature_html(feat_dir, batch_name, df_visit, has_grp_fig)
        print(f"📄 批次 [{batch_name}] ERP 特征报告已生成: {feat_html}")

        batch_portal_rows.append({
            "batch_name": batch_name,
            "n_recordings": len(df_visit),
            "n_pass": int((df_visit["qc_triage_status"] == "PASS").sum()),
            "n_warn": int((df_visit["qc_triage_status"] == "MANUAL_REVIEW").sum()),
            "n_rej": int((df_visit["qc_triage_status"] == "REJECT_OR_HEAVY_CLEAN").sum()),
        })

    if global_visit_dfs:
        # Also aggregate ALL existing batch `erp_visit_wide_all.csv` files across `reports/` so single-batch runs keep global master complete!
        all_csvs = sorted(report_root.glob("*/features/erp_visit_wide_all.csv"))
        merged_all = pd.concat([pd.read_csv(p) for p in all_csvs], ignore_index=True) if all_csvs else pd.concat(global_visit_dfs, ignore_index=True)
        merged_all.to_csv(report_root / "erp_visit_wide_all_batches.csv", index=False, encoding="utf-8-sig")

        # Rebuild portal across all batches that have ERP reports
        all_portal = []
        for csv_p in all_csvs:
            bn = csv_p.parent.parent.name
            dfb = pd.read_csv(csv_p)
            all_portal.append({
                "batch_name": bn,
                "n_recordings": len(dfb),
                "n_pass": int((dfb["qc_triage_status"] == "PASS").sum()),
                "n_warn": int((dfb["qc_triage_status"] == "MANUAL_REVIEW").sum()),
                "n_rej": int((dfb["qc_triage_status"] == "REJECT_OR_HEAVY_CLEAN").sum()),
            })
        portal_p = write_global_erp_portal(report_root, all_portal or batch_portal_rows)
        print(f"🌟 全局 ERP 批次报告总导航已更新: {portal_p}")


if __name__ == "__main__":
    main()
