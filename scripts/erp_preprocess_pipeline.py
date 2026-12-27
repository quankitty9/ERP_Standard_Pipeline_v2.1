#!/usr/bin/env python3
"""
Standardized Two-Choice Oddball ERP QC, Dual-Stream ICA Preprocessing & BDF Splitter
====================================================================================
Architecture (Zero-Destruction Extension of `pure/` Platform):
  - Input:        `data/<batch_folder>/**/*.bdf` (or continuous unepoched `.set/.edf/.vhdr/.cnt`)
  - Heavy Output: `preprocessed/<batch_folder>/project_64ch_smoking_erp/*_desc-erp-epo.fif` + `*_ica.fif`
  - Reports/Logs: `reports/<batch_folder>/ERP_QC_OVERVIEW_REPORT.html`, `erp_qc_summary.csv`, `logs/*`
  - Bonus ("一鱼两吃" `--extract-rs`):
                  Automatically slices lossless `rs1 (54)`, `mt (48)`, `rs2 (54)` 64-ch segments into
                  `data/<batch_folder>_rs_from_bdf/<wave>/` for seamless `rsEEG` processing!
"""

import os
import sys
import json
import time
import shutil
import logging
import argparse
import warnings
from datetime import datetime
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
import mne
from mne.preprocessing import ICA

try:
    from mne_icalabel import label_components
    HAS_ICALABEL = True
except Exception:
    HAS_ICALABEL = False

from config_profiles import detect_project_profile, ProjectProfile
from qc_engine import load_eeg_any_format, QCMetrics
from preprocess_pipeline import auto_ingest_root_drops, discover_batches, load_manual_sidecar
from erp_qc_trigger_engine import (
    parse_erp_recording_metadata,
    strip_unattached_exg_channels,
    extract_and_audit_oddball_events,
    extract_resting_segments_from_bdf,
    prepare_task_cropped_raw_and_qc,
    OddballEventAudit,
)

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False


def setup_erp_logger(log_dir: Path, batch_name: str) -> Tuple[logging.Logger, Path, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = log_dir / f"erp_pipeline_run_{ts}.log"
    latest_log = log_dir / "erp_latest_run.log"

    logger = logging.getLogger(f"erp_pipeline.{batch_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fh = logging.FileHandler(run_log, encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger, run_log, latest_log


def run_erp_dual_stream_preprocessing(
    raw_task_orig: mne.io.BaseRaw,
    qc: QCMetrics,
    audit: OddballEventAudit,
    profile: ProjectProfile,
    manual: Dict[str, Any],
    preproc_out_dir: Path,
    recording_uid: str,
) -> Tuple[mne.Epochs, Dict[str, Any]]:
    """
    Execute slow-wave-preserving Dual-Stream ERP Preprocessing:
      1. Synchronous resampling (`512 Hz -> 256 Hz`) of continuous task EEG + trigger sample indices.
      2. Notch (`50/100 Hz`) + Dual-Stream Zero-Phase FIR:
         - Stream A (ICA Training): `1.0 - 100.0 Hz` high-pass copy (respecting `BAD_break_interval` & `BAD_EMG`).
         - Stream B (Main ERP):     `0.1 - 30.0 Hz` slow-wave-safe stream (protects P300/LPP plateau!).
      3. Full-rank `Picard Extended Infomax ICA` + `ICLabel` (eye/heart/muscle/channel_noise) projected onto Stream B.
      4. Single Spherical Spline Interpolation of bad channels + 64-ch Common Average Reference (`CAR`).
      5. Epoching `[-200, +1000] ms` with `[-200, 0] ms` baseline correction, trial metadata attachment,
         and objective post-ICA residual extreme artifact rejection (`PTP > 150 uV` or `step > 65 uV`).
    """
    preproc_out_dir.mkdir(parents=True, exist_ok=True)
    raw_main = raw_task_orig.copy()
    events_cur = audit.events_encoded.copy()
    trial_meta = audit.trial_metadata.copy()

    info_log: Dict[str, Any] = {
        "mode_executed": f"DUAL_STREAM_ERP_PICARD_ICA ({profile.project_id})",
        "erp_passband_hz": [profile.erp_l_freq, profile.erp_h_freq],
        "ica_highpass_hz": profile.erp_ica_l_freq,
        "target_sfreq_hz": profile.erp_target_sfreq,
        "reference_scheme": "64-ch Common Average Reference (CAR, unattached EXG stripped)",
        "bads_interpolated": [],
        "ica_run": False,
        "ica_n_components": 0,
        "ica_excluded": [],
        "ica_labels_summary": {},
        "ica_component_details": [],
        "n_epochs_total": int(len(events_cur)),
        "n_epochs_dropped_artifact": 0,
        "n_epochs_clean_total": 0,
        "epoch_retention_pct": 0.0,
        "clean_counts_by_key": {},
    }

    if "bad_channels" in manual:
        bads = [ch for ch in manual["bad_channels"] if ch in raw_main.ch_names]
    else:
        bads = [ch for ch in qc.bad_channels if ch in raw_main.ch_names]

    # Attach any collaborator manual red-box annotations (`BAD_manual_*`)
    if manual.get("manual_annotations"):
        ann_off = float(raw_main.first_time) if raw_main.info["meas_date"] is not None else 0.0
        cur_on = list(raw_main.annotations.onset)
        cur_du = list(raw_main.annotations.duration)
        cur_de = list(raw_main.annotations.description)
        for mann in manual["manual_annotations"]:
            cur_on.append(float(mann["onset"]) + ann_off)
            cur_du.append(float(mann["duration"]))
            desc = str(mann["description"])
            if not desc.upper().startswith("BAD_MANUAL"):
                desc = f"BAD_manual_{desc}"
            cur_de.append(desc)
        raw_main.set_annotations(mne.Annotations(
            onset=cur_on, duration=cur_du, description=cur_de, orig_time=raw_main.info["meas_date"]
        ))

    # 1. Synchronous Resampling (updates raw_main.first_samp AND events_cur[:, 0] identically)
    if abs(float(raw_main.info["sfreq"]) - profile.erp_target_sfreq) > 0.5:
        raw_main, events_cur = raw_main.resample(
            profile.erp_target_sfreq, events=events_cur, verbose="ERROR"
        )

    # 2. Mark bad channels prior to reference & ICA
    if len(bads) <= int(0.35 * len(raw_main.ch_names)):
        raw_main.info["bads"] = list(bads)
    else:
        raw_main.info["bads"] = []

    # 3. Line-noise Notch + Dual-Stream Bandpass Filtering
    nyq = float(raw_main.info["sfreq"]) / 2.0
    notches = [f for f in profile.notch_freqs if f < nyq - 1.0]
    if notches:
        raw_main.notch_filter(freqs=notches, picks="eeg", verbose="ERROR")

    raw_ica = raw_main.copy()
    ica_h = min(100.0, nyq - 1.0)
    raw_ica.filter(l_freq=profile.erp_ica_l_freq, h_freq=ica_h, picks="eeg", verbose="ERROR")
    raw_main.filter(l_freq=profile.erp_l_freq, h_freq=profile.erp_h_freq, picks="eeg", verbose="ERROR")

    # 4. Initial Common Average Reference (excluding bad channels)
    raw_main.set_eeg_reference("average", projection=False, verbose="ERROR")
    raw_ica.set_eeg_reference("average", projection=False, verbose="ERROR")

    # 5. Full-Rank Picard Extended Infomax ICA on 1.0 Hz stream (ignoring break & severe EMG windows)
    good_eeg_picks = mne.pick_types(raw_ica.info, eeg=True, exclude="bads")
    rank_est = mne.compute_rank(raw_ica, tol=1e-6, tol_kind="relative")
    n_comp = max(2, min(int(rank_est.get("eeg", len(good_eeg_picks) - 1)), len(good_eeg_picks) - 1))

    if n_comp >= 6:
        ica = ICA(
            n_components=n_comp,
            method="picard",
            fit_params=dict(ortho=False, extended=True),
            max_iter="auto",
            random_state=42,
        )
        try:
            ica.fit(raw_ica, picks=good_eeg_picks, reject_by_annotation=True, verbose="ERROR")
            info_log["ica_run"] = True
            info_log["ica_n_components"] = n_comp

            frontal_chs = [
                c for c in ("Fp1", "Fp2", "AF7", "AF8", "Fpz")
                if c in raw_ica.ch_names and c not in raw_ica.info["bads"]
            ]
            eog_corrs = np.zeros(n_comp)
            if frontal_chs:
                src_data = ica.get_sources(raw_ica).get_data()
                fr_data = raw_ica.get_data(picks=frontal_chs)
                for ic_i in range(n_comp):
                    c_vals = [abs(np.corrcoef(src_data[ic_i], fr_data[fi])[0, 1]) for fi in range(len(frontal_chs))]
                    eog_corrs[ic_i] = max(c_vals)

            ic_labels = ["unknown"] * n_comp
            ic_probs = np.zeros(n_comp)
            if HAS_ICALABEL:
                try:
                    res = label_components(raw_ica, ica, method="iclabel")
                    ic_labels = list(res["labels"])
                    ic_probs = np.array(res["y_pred_proba"], dtype=float)
                except Exception:
                    pass

            auto_exclude: List[int] = []
            lbl_summary: Dict[str, int] = {}
            for idx, lbl in enumerate(ic_labels):
                lbl_summary[lbl] = lbl_summary.get(lbl, 0) + 1
                prob = float(ic_probs[idx])
                f_corr = float(eog_corrs[idx])

                if profile.ica_mode == "full_iclabel":
                    if lbl == "eye blink" and (prob >= profile.iclabel_eye_thresh or (prob >= 0.55 and f_corr >= 0.68)):
                        auto_exclude.append(idx)
                    elif lbl == "channel noise" and prob >= 0.88:
                        auto_exclude.append(idx)
                    elif lbl == "heart beat" and prob >= profile.iclabel_heart_thresh:
                        auto_exclude.append(idx)
                    elif lbl == "muscle artifact" and prob >= profile.iclabel_muscle_thresh:
                        auto_exclude.append(idx)
                else:
                    if (lbl == "eye blink" and prob >= 0.75) or (f_corr >= 0.75 and lbl != "brain"):
                        auto_exclude.append(idx)

            auto_exclude = auto_exclude[: profile.max_auto_ica_exclude]
            if "ica_exclude" in manual:
                ica.exclude = [int(x) for x in manual["ica_exclude"] if 0 <= int(x) < n_comp]
            else:
                ica.exclude = auto_exclude

            ic_details = [
                {
                    "ic_index": idx,
                    "label": lbl,
                    "probability": round(float(ic_probs[idx]), 4),
                    "frontal_eog_corr": round(float(eog_corrs[idx]), 4),
                    "excluded": idx in ica.exclude,
                }
                for idx, lbl in enumerate(ic_labels)
            ]
            info_log["ica_excluded"] = list(ica.exclude)
            info_log["ica_labels_summary"] = lbl_summary
            info_log["ica_component_details"] = ic_details

            ica_path = preproc_out_dir / f"{recording_uid}_desc-erp_ica.fif"
            ica.save(str(ica_path), overwrite=True, verbose="ERROR")
            # Project unmixing weights onto 0.1-30.0 Hz slow-wave-protected main ERP stream!
            ica.apply(raw_main, verbose="ERROR")
        except Exception as e:
            info_log["ica_error"] = str(e)

    # 6. Single Spherical Spline Interpolation + Final Full-Cap CAR
    if raw_main.info["bads"]:
        info_log["bads_interpolated"] = list(raw_main.info["bads"])
        raw_main.interpolate_bads(reset_bads=True, verbose="ERROR")
        raw_main.set_eeg_reference("average", projection=False, verbose="ERROR")

    # 7. Keep only explicit human `BAD_manual_*` annotations before epoching so pre-ICA blink
    #    flags never discard trials whose blinks were already cleanly removed by Picard ICA!
    man_on, man_du, man_de = [], [], []
    for ann in raw_main.annotations:
        if str(ann["description"]).upper().startswith("BAD_MANUAL"):
            man_on.append(float(ann["onset"]))
            man_du.append(float(ann["duration"]))
            man_de.append(str(ann["description"]))
    if man_on:
        raw_main.set_annotations(mne.Annotations(
            onset=man_on, duration=man_du, description=man_de, orig_time=raw_main.info["meas_date"]
        ))
    else:
        raw_main.set_annotations(mne.Annotations([], [], [], orig_time=raw_main.info["meas_date"]))

    # 8. Construct [-200, +1000] ms Baseline-Corrected Epochs with Trial Metadata
    # Ensure every event sample has full [-0.2, +1.0]s window inside raw_main
    s_min_valid = raw_main.first_samp + int(np.ceil(abs(profile.erp_tmin) * raw_main.info["sfreq"])) + 1
    s_max_valid = raw_main.first_samp + raw_main.n_times - int(np.ceil(profile.erp_tmax * raw_main.info["sfreq"])) - 2
    in_bounds = (events_cur[:, 0] >= s_min_valid) & (events_cur[:, 0] <= s_max_valid)
    events_valid = events_cur[in_bounds]
    meta_valid = trial_meta.iloc[np.where(in_bounds)[0]].reset_index(drop=True)
    meta_valid["sample_resampled"] = events_valid[:, 0]

    present_event_id = {
        k: v for k, v in audit.active_event_id.items()
        if v in set(events_valid[:, 2].tolist())
    }

    epochs = mne.Epochs(
        raw_main,
        events_valid,
        event_id=present_event_id,
        tmin=profile.erp_tmin,
        tmax=profile.erp_tmax,
        baseline=(profile.erp_baseline_start, profile.erp_baseline_end),
        metadata=meta_valid,
        preload=True,
        reject_by_annotation=True,
        on_missing="ignore",
        verbose="ERROR",
    )

    # Objective Post-ICA Residual Extreme Artifact Rejection (PTP > 150 uV or Step > 65 uV)
    n_before_art = len(epochs)
    if n_before_art > 0:
        ep_uv = epochs.get_data(picks="eeg", units="uV")
        max_ptp = np.max(np.ptp(ep_uv, axis=2), axis=1)
        max_step = np.max(np.abs(np.diff(ep_uv, axis=2)), axis=(1, 2))
        keep_mask = (max_ptp <= profile.erp_ptp_reject_uv) & (max_step <= profile.erp_step_reject_uv)
        n_dropped_art = int(np.sum(~keep_mask))
        epochs = epochs[keep_mask]
    else:
        n_dropped_art = 0

    n_clean = len(epochs)
    info_log["n_epochs_dropped_artifact"] = int(info_log["n_epochs_total"] - n_clean)
    info_log["n_epochs_clean_total"] = int(n_clean)
    info_log["epoch_retention_pct"] = round(100.0 * n_clean / max(1, info_log["n_epochs_total"]), 2)

    clean_counts: Dict[str, int] = {}
    for k in present_event_id:
        clean_counts[k] = int(len(epochs[k])) if k in epochs.event_id else 0
    info_log["clean_counts_by_key"] = clean_counts

    epo_path = preproc_out_dir / f"{recording_uid}_desc-erp-epo.fif"
    epochs.save(str(epo_path), overwrite=True, verbose="ERROR")
    info_log["saved_epochs_fif"] = str(epo_path)

    return epochs, info_log


def evaluate_erp_triage_status(
    qc: QCMetrics,
    audit: OddballEventAudit,
    preproc_log: Dict[str, Any],
    profile: ProjectProfile,
    manual: Dict[str, Any],
) -> Tuple[str, List[str], Dict[str, int]]:
    """
    Combine scalp channel QC + behavioral forensics + clean post-ICA Smoking trial counts
    into `PASS` (🟢), `MANUAL_REVIEW` (🟡), or `REJECT_OR_HEAVY_CLEAN` (🔴).
    """
    reasons: List[str] = []
    cc = preproc_log.get("clean_counts_by_key", {})

    smk_pre_corr = cc.get("cr_pre/smoking/correct", 0)
    smk_post_corr = cc.get("cr_post/smoking/correct", 0)
    smk_pre_all = smk_pre_corr + cc.get("cr_pre/smoking/incorrect", 0)
    smk_post_all = smk_post_corr + cc.get("cr_post/smoking/incorrect", 0)
    neu_pre_corr = cc.get("cr_pre/neutral/correct", 0)
    neu_post_corr = cc.get("cr_post/neutral/correct", 0)

    trial_summary = {
        "clean_smk_pre_corr": smk_pre_corr,
        "clean_smk_post_corr": smk_post_corr,
        "clean_smk_pre_allresp": smk_pre_all,
        "clean_smk_post_allresp": smk_post_all,
        "clean_neu_pre_corr": neu_pre_corr,
        "clean_neu_post_corr": neu_post_corr,
    }

    if manual.get("subject_decision") in ("PASS", "REJECT"):
        dec = "PASS" if manual["subject_decision"] == "PASS" else "REJECT_OR_HEAVY_CLEAN"
        reasons.append(f"人工复核锁定决策: {manual['subject_decision']} ({manual.get('reviewer_note', '')})")
        return dec, reasons, trial_summary

    status = "PASS"

    # 1. Channel-level limits
    n_bads = len(qc.bad_channels)
    if n_bads > profile.max_bad_ch_reject:
        status = "REJECT_OR_HEAVY_CLEAN"
        reasons.append(f"坏导数量过多 ({n_bads} > {profile.max_bad_ch_reject})，超出安全球面插值上限")
    elif n_bads > profile.max_bad_ch_warn:
        status = "MANUAL_REVIEW"
        reasons.append(f"坏导数量偏多 ({n_bads} 根: {','.join(qc.bad_channels)})，建议核查插值质量")

    if len(qc.bridged_pairs) >= 3 and status == "PASS":
        status = "MANUAL_REVIEW"
        reasons.append(f"检测到 {len(qc.bridged_pairs)} 对导电膏桥接导联")

    # 2. Behavioral Key-Reversal & Engagement Forensics
    if audit.key_reversal_blocks:
        if status == "PASS":
            status = "MANUAL_REVIEW"
        reasons.append(
            f"检测到 Block {audit.key_reversal_blocks} 疑似左右键记反（已自动生成 _corr 严格主轨与 _allresp 全按键敏感性双轨）"
        )
    if audit.low_engagement_blocks:
        if status == "PASS":
            status = "MANUAL_REVIEW"
        reasons.append(f"Block {audit.low_engagement_blocks} 正确率偏低或漏按偏多")

    beh_all = audit.behavioral_by_stage.get("cr_all", {})
    if beh_all.get("beh_omission_pct", 0.0) > 25.0:
        status = "REJECT_OR_HEAVY_CLEAN"
        reasons.append(f"全任务超时漏按率过高 ({beh_all['beh_omission_pct']:.1f}% > 25%)")

    # 3. Clean Post-ICA Smoking Trial Count Thresholds
    stages_to_check = [("cr_pre", smk_pre_corr, smk_pre_all)]
    if audit.has_pre_and_post_blocks:
        stages_to_check.append(("cr_post", smk_post_corr, smk_post_all))

    for st_lbl, n_c, n_all in stages_to_check:
        if n_c < profile.erp_min_smoking_trials_reject:
            # If key reversal caused low _corr count but _allresp has >=30 clean trials, keep as MANUAL_REVIEW!
            if audit.key_reversal_blocks and n_all >= profile.erp_min_smoking_trials_pass:
                if status == "PASS":
                    status = "MANUAL_REVIEW"
                reasons.append(
                    f"{st_lbl} 严格正确吸烟试次仅 {n_c} 次（因按键记反），但 _allresp 有效试次达 {n_all} 次可挽救"
                )
            else:
                status = "REJECT_OR_HEAVY_CLEAN"
                reasons.append(f"{st_lbl} 干净正确吸烟试次不足 ({n_c} < {profile.erp_min_smoking_trials_reject})，信噪比过低")
        elif n_c < profile.erp_min_smoking_trials_pass:
            if status == "PASS":
                status = "MANUAL_REVIEW"
            reasons.append(f"{st_lbl} 干净正确吸烟试次偏少 ({n_c} < {profile.erp_min_smoking_trials_pass})")

    if not reasons:
        reasons.append(
            f"信号、打标与行为学全部达标（干净吸烟试次: pre={smk_pre_corr}, post={smk_post_corr}；"
            f"总保留率 {preproc_log.get('epoch_retention_pct', 0.0):.1f}%）"
        )

    return status, reasons, trial_summary


def plot_erp_qc_dashboard(
    rec_meta: Dict[str, str],
    qc: QCMetrics,
    audit: OddballEventAudit,
    epochs: mne.Epochs,
    preproc_log: Dict[str, Any],
    triage_status: str,
    reasons_zh: List[str],
    out_png: Path,
) -> None:
    """Render a 4-panel ERP Forensic QC & Waveform Preview Dashboard."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    ax_blk, ax_rt = axes[0, 0], axes[0, 1]
    ax_ch, ax_wav = axes[1, 0], axes[1, 1]

    # Panel 1: Per-Block Stimulus & Response Forensic Breakdown
    b_labels = [f"B{b.block_num}\n({b.stage.replace('cr_', '').upper()})" for b in audit.blocks]
    x = np.arange(len(audit.blocks))
    corr_cnt = [b.n_smoking_corr + b.n_neutral_corr for b in audit.blocks]
    err_cnt = [b.n_smoking_err + b.n_neutral_err for b in audit.blocks]
    omit_cnt = [b.n_smoking_omit + b.n_neutral_omit for b in audit.blocks]

    ax_blk.bar(x, corr_cnt, color="#10b981", label="Correct Response (51)")
    ax_blk.bar(x, err_cnt, bottom=corr_cnt, color="#f59e0b", label="Commission / Reversed (52)")
    ax_blk.bar(x, omit_cnt, bottom=np.array(corr_cnt) + np.array(err_cnt), color="#ef4444", label="Timeout Omission (53)")
    for i, b in enumerate(audit.blocks):
        tag_txt = f"{b.acc_overall_pct:.0f}%"
        if b.flag == "KEY_REVERSAL_SUSPECTED":
            tag_txt += "\n[Key-Rev]"
        ax_blk.text(i, b.n_trials + 4, tag_txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_blk.set_xticks(x)
    ax_blk.set_xticklabels(b_labels)
    ax_blk.set_ylim(0, max([b.n_trials for b in audit.blocks] + [200]) * 1.18)
    ax_blk.set_ylabel("Trial Count")
    ax_blk.set_title("A. Block-Wise Behavioral & Trigger Forensics (Key-Reversal / Omission Audit)", fontweight="bold")
    ax_blk.legend(loc="lower right", fontsize=8.5)
    ax_blk.grid(axis="y", alpha=0.25)

    # Panel 2: Behavioral RT Comparison (Pre-STOP vs Post-STOP, Neutral vs Smoking)
    stages_plot = ["cr_pre", "cr_post"] if audit.has_pre_and_post_blocks else ["cr_pre"]
    st_x = np.arange(len(stages_plot))
    w = 0.34
    neu_rts = [audit.behavioral_by_stage[s]["beh_rt_neutral_mean_ms"] for s in stages_plot]
    smk_rts = [audit.behavioral_by_stage[s]["beh_rt_smoking_mean_ms"] for s in stages_plot]
    ax_rt.bar(st_x - w / 2, np.nan_to_num(neu_rts, nan=0.0), width=w, color="#64748b", label="Neutral Standard (50)")
    ax_rt.bar(st_x + w / 2, np.nan_to_num(smk_rts, nan=0.0), width=w, color="#dc2626", label="Smoking Deviant (49)")
    for i, s in enumerate(stages_plot):
        drt = audit.behavioral_by_stage[s]["beh_dRT_mean_ms"]
        if np.isfinite(drt):
            ymax_i = max(neu_rts[i], smk_rts[i])
            ax_rt.text(i, ymax_i + 12, f"ΔRT = {drt:+.1f} ms", ha="center", fontweight="bold", color="#b91c1c")
    ax_rt.set_xticks(st_x)
    ax_rt.set_xticklabels(["Pre-STOP Oddball\n(Blocks 1+2)" if s == "cr_pre" else "Post-STOP Oddball\n(Blocks 3+4)" for s in stages_plot])
    ax_rt.set_ylabel("Mean Correct RT (ms)")
    ax_rt.set_ylim(0, max([v for v in (neu_rts + smk_rts) if np.isfinite(v)] + [600.0]) * 1.22)
    ax_rt.set_title("B. Cue Attentional Capture & Response Inhibition RT Cost (ΔRT)", fontweight="bold")
    ax_rt.legend(loc="lower right", fontsize=8.5)
    ax_rt.grid(axis="y", alpha=0.25)

    # Panel 3: 64-Channel RMS & ICA Exclusion Summary
    ch_stds = np.array(qc.ch_std_uv, dtype=float)
    ch_idx = np.arange(len(ch_stds))
    colors_ch = [
        "#ef4444" if ch in qc.bad_channels else ("#f59e0b" if ch in qc.warn_channels else "#3b82f6")
        for ch in qc.ch_names
    ]
    ax_ch.bar(ch_idx, ch_stds, color=colors_ch, width=0.8)
    ax_ch.set_xlabel("64 Scalp Channels (Unattached EXG1–8 Stripped)")
    ax_ch.set_ylabel("Task Voltage SD (μV)")
    ica_excl_str = ",".join(f"IC{i}" for i in preproc_log.get("ica_excluded", [])) or "None"
    bads_str = ",".join(preproc_log.get("bads_interpolated", [])) or "0 (All Intact)"
    ax_ch.set_title(f"C. Channel Quality & Dual-Stream Picard ICA (Interpolated: {bads_str} | Excluded ICs: {ica_excl_str})", fontweight="bold", fontsize=9.8)
    ax_ch.grid(axis="y", alpha=0.25)

    # Panel 4: Post-ICA Clean ERP Waveform Preview at Pz/CPz (0.1-30 Hz)
    if len(epochs) >= 5:
        pz_cands = [c for c in ("Pz", "CPz", "Cz") if c in epochs.ch_names]
        t_ms = epochs.times * 1000.0
        smk_keys = [k for k in epochs.event_id if "/smoking/" in k and not k.endswith("/omission")]
        neu_keys = [k for k in epochs.event_id if "/neutral/" in k and not k.endswith("/omission")]
        if pz_cands and smk_keys and neu_keys:
            w_neu = np.mean(epochs[neu_keys].get_data(picks=pz_cands, units="uV"), axis=(0, 1))
            w_smk = np.mean(epochs[smk_keys].get_data(picks=pz_cands, units="uV"), axis=(0, 1))
            ax_wav.plot(t_ms, w_neu, "--", color="#475569", lw=1.8, label=f"Neutral Cue (n={len(epochs[neu_keys])})")
            ax_wav.plot(t_ms, w_smk, "-", color="#dc2626", lw=2.3, label=f"Smoking Cue (n={len(epochs[smk_keys])})")
            ax_wav.axvspan(300, 500, color="#f59e0b", alpha=0.12, label="P300 (300–500 ms)")
            ax_wav.axvspan(500, 1000, color="#ef4444", alpha=0.09, label="LPP Slow-Wave (400–1000 ms)")
            ax_wav.axvline(0, color="#334155", ls=":", lw=1.2)
            ax_wav.axhline(0, color="#334155", ls="-", lw=0.8, alpha=0.6)
    ax_wav.set_xlabel("Time Relative to Cue Onset (ms)")
    ax_wav.set_ylabel("Centroparietal Potential (μV, CAR)")
    ax_wav.set_title(
        f"D. Post-ICA Centroparietal (Pz/CPz) Slow-Wave Preview (0.1–30 Hz | Epoch Retention {preproc_log.get('epoch_retention_pct', 0):.1f}%)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax_wav.legend(loc="upper right", fontsize=8)
    ax_wav.grid(alpha=0.25)

    badge = {"PASS": "[PASS]", "MANUAL_REVIEW": "[MANUAL_REVIEW]", "REJECT_OR_HEAVY_CLEAN": "[REJECT / HEAVY_CLEAN]"}.get(triage_status, triage_status)
    cc_sum = preproc_log.get("clean_counts_by_key", {})
    smk_pre_n = cc_sum.get("cr_pre/smoking/correct", 0)
    smk_post_n = cc_sum.get("cr_post/smoking/correct", 0)
    rev_note = f" | Key-Reversal Blocks: {audit.key_reversal_blocks}" if audit.key_reversal_blocks else ""
    fig.suptitle(
        f"Two-Choice Smoking Cue-Reactivity Oddball ERP Quality Control Dashboard | {rec_meta['recording_uid']} ({rec_meta['wave_source']}) | {badge}\n"
        f"Clean Correct Smoking Trials: Pre-STOP={smk_pre_n}, Post-STOP={smk_post_n} | Bad Channels={len(qc.bad_channels)}/{len(qc.ch_names)}{rev_note}",
        fontsize=11.6,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(str(out_png), dpi=140)
    plt.close(fig)


def write_erp_subject_audit_log(
    log_dir: Path,
    rec_meta: Dict[str, str],
    filepath: Path,
    qc: QCMetrics,
    audit: OddballEventAudit,
    preproc_log: Dict[str, Any],
    triage_status: str,
    reasons_zh: List[str],
    extracted_rs: List[Dict[str, Any]],
) -> None:
    """Write reproducible JSON + human-readable 6-step ERP clinical audit trail."""
    log_dir.mkdir(parents=True, exist_ok=True)
    uid = rec_meta["recording_uid"]
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "recording_metadata": rec_meta,
        "source_filepath": str(filepath),
        "triage_status": triage_status,
        "triage_reasons_zh": reasons_zh,
        "raw_trigger_counts": audit.raw_trigger_counts,
        "stage_markers_sec": {
            "rs1_54": audit.rs1_onset_sec,
            "mt_48": audit.mt_onset_sec,
            "rs2_54": audit.rs2_onset_sec,
            "split_method": audit.split_method,
        },
        "blocks_forensics": [b.__dict__ for b in audit.blocks],
        "behavioral_by_stage": audit.behavioral_by_stage,
        "scalp_qc": {
            "n_channels": qc.n_channels,
            "raw_sfreq": qc.sfreq,
            "bad_channels": qc.bad_channels,
            "bad_channel_reasons": qc.bad_channel_reasons,
            "bridged_pairs": qc.bridged_pairs,
        },
        "preprocessing": preproc_log,
        "extracted_resting_files": extracted_rs,
    }
    with open(log_dir / f"{uid}_erp_audit.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        f"================================================================================",
        f"ERP 六步临床法医审计日志 | {uid} | 判定: {triage_status}",
        f"================================================================================",
        f"[Step 1] 源文件与波次溯源: {filepath.name} -> 被试={rec_meta['subject_id']}, 波次={rec_meta['timepoint_tag']} (解析自: {rec_meta['wave_source']})",
        f"[Step 2] Trigger 与阶段切分: 原始打标={audit.raw_trigger_counts} | 分界方式={audit.split_method} (rs1={audit.rs1_onset_sec}s, STOP音频48={audit.mt_onset_sec}s, rs2={audit.rs2_onset_sec}s)",
        f"[Step 3] 分 Block 行为法医: 共 {audit.n_blocks} 个 Block | 疑似记反 Block={audit.key_reversal_blocks or '无'} | 低投入 Block={audit.low_engagement_blocks or '无'}",
        f"[Step 4] 导联质检与外电剥离: 已剥离未贴 EXG 通道 | 任务段坏导={qc.bad_channels or '无'} | 桥接对={len(qc.bridged_pairs)}",
        f"[Step 5] 慢波保护双流 ICA: 1.0Hz 训练满秩 Picard ICA ({preproc_log.get('ica_n_components', 0)} 成分, 剔除 {preproc_log.get('ica_excluded', [])}) -> 回投 0.1-30.0Hz 主信号 + 单次球面插值 + 64导 CAR",
        f"[Step 6] 分段与双轨保留: 总刺激 {preproc_log.get('n_epochs_total', 0)} -> 清洗后保留 {preproc_log.get('n_epochs_clean_total', 0)} ({preproc_log.get('epoch_retention_pct', 0):.1f}%) | 明细={preproc_log.get('clean_counts_by_key', {})}",
        f"结论摘要: {'；'.join(reasons_zh)}",
    ]
    if extracted_rs:
        lines.append(f"[Bonus 一鱼两吃] 已无损导出 {len(extracted_rs)} 段静息态文件: {[x['filename'] for x in extracted_rs]}")
    with open(log_dir / f"{uid}_erp_audit.log", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_erp_batch_qc_html(
    batch_report_dir: Path,
    batch_name: str,
    df_qc: pd.DataFrame,
    skipped_files: List[Tuple[str, str]],
    extracted_rs_total: int,
) -> Path:
    """Write lightweight interactive HTML QC report for an ERP batch."""
    out_html = batch_report_dir / "ERP_QC_OVERVIEW_REPORT.html"
    n_pass = int((df_qc["qc_triage_status"] == "PASS").sum()) if len(df_qc) else 0
    n_warn = int((df_qc["qc_triage_status"] == "MANUAL_REVIEW").sum()) if len(df_qc) else 0
    n_rej = int((df_qc["qc_triage_status"] == "REJECT_OR_HEAVY_CLEAN").sum()) if len(df_qc) else 0

    rows_html = []
    for _, r in df_qc.iterrows():
        st = str(r["qc_triage_status"])
        badge_cls = "bg-emerald-100 text-emerald-800" if st == "PASS" else ("bg-amber-100 text-amber-800" if st == "MANUAL_REVIEW" else "bg-rose-100 text-rose-800")
        badge_lbl = "🟢 PASS" if st == "PASS" else ("🟡 MANUAL_REVIEW" if st == "MANUAL_REVIEW" else "🔴 REJECT")
        fig_rel = f"erp_qc_figures/{quote(str(r['recording_uid']))}_erp_qc_dashboard.png"
        log_rel = f"logs/{quote(str(r['recording_uid']))}_erp_audit.log"
        rows_html.append(f"""
        <tr>
          <td><b>{r['recording_uid']}</b><br><small style="color:#64748b">{r['filename']} ({r['wave_source']})</small></td>
          <td><span class="badge {badge_cls}">{badge_lbl}</span></td>
          <td>pre: <b>{r['clean_smk_pre_corr']}</b> ({r['clean_smk_pre_allresp']})<br>post: <b>{r['clean_smk_post_corr']}</b> ({r['clean_smk_post_allresp']})</td>
          <td>{r['epoch_retention_pct']:.1f}%</td>
          <td>pre: {r['beh_dRT_pre_ms']:+.1f} ms<br>post: {r['beh_dRT_post_ms']:+.1f} ms</td>
          <td>{r['key_reversal_blocks'] or '无'}</td>
          <td>{r['bads_interpolated'] or '0'} (IC剔除: {r['n_ica_excluded']})</td>
          <td style="max-width:300px;font-size:12px">{r['reasons_zh']}</td>
          <td><a href="{fig_rel}" target="_blank">📊 四宫格看板</a> | <a href="{log_rel}" target="_blank">📜 审计Log</a></td>
        </tr>""")

    skip_html = ""
    if skipped_files:
        li = "".join(f"<li><code>{fn}</code>：{rsn}</li>" for fn, rsn in skipped_files)
        skip_html = f"<div style='background:#fffbeb;border:1px solid #fcd34d;padding:12px 16px;border-radius:8px;margin-bottom:16px'><b>ℹ️ 自动拦截的非 ERP 文件 ({len(skipped_files)} 份)：</b><ul>{li}</ul></div>"

    rs_banner = ""
    if extracted_rs_total > 0:
        rs_banner = f"<div style='background:#ecfdf5;border:1px solid #6ee7b7;padding:12px 16px;border-radius:8px;margin-bottom:16px'><b>🐟 一鱼两吃已完成：</b>已从原始 .bdf 无损切出 <b>{extracted_rs_total}</b> 份 64 导静息态分段 (<code>rs1 / mt / rs2</code>) 存入 <code>data/{batch_name}_rs_from_bdf/</code>！</div>"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>ERP 质检与双流预处理报告 - {batch_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; margin:24px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; margin-bottom:20px; box-shadow:0 1px 3px rgba(0,0,0,0.04); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:10px 8px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  .badge {{ padding:3px 8px; border-radius:999px; font-weight:600; font-size:12px; display:inline-block; }}
  .bg-emerald-100 {{ background:#d1fae5; color:#065f46; }}
  .bg-amber-100 {{ background:#fef3c7; color:#92400e; }}
  .bg-rose-100 {{ background:#ffe4e6; color:#9f1239; }}
  a {{ color:#2563eb; text-decoration:none; font-weight:500; }}
</style></head><body>
  <div class="card">
    <h2 style="margin-top:0">⚡ 正念戒烟双选择 Oddball ERP 质检与预处理总览 — 批次: <code>{batch_name}</code></h2>
    <p style="color:#475569;font-size:14px">标准参数锁定：剥离未贴 <code>EXG1-8</code> ➔ 任务窗口连续保护裁切 ➔ <code>1.0 Hz</code> 满秩 Picard ICA 回投 <code>0.1–30.0 Hz</code> 慢波保护流 ➔ 单次球面插值 + <code>64导 CAR</code> ➔ <code>[-200, +1000] ms</code> 双轨分段（括号内为 <code>_allresp</code> 全按键敏感性试次数）。</p>
    <div style="display:flex;gap:16px;margin:14px 0">
      <div class="badge bg-emerald-100">🟢 PASS 放行: {n_pass}</div>
      <div class="badge bg-amber-100">🟡 MANUAL_REVIEW 待复核: {n_warn}</div>
      <div class="badge bg-rose-100">🔴 REJECT 建议剔除: {n_rej}</div>
      <a href="features/ERP_FEATURE_ANALYSIS_REPORT.html" style="margin-left:auto">👉 查看第 2 阶段：P200/N200/P300/LPP 与时频特征报告 &rarr;</a>
    </div>
    {rs_banner}
    {skip_html}
    <table>
      <thead><tr>
        <th>被试_波次 ID</th><th>分流状态</th><th>干净吸烟试次<br>主轨(全键轨)</th><th>总保留率</th>
        <th>行为 ΔRT<br>(烟图−中性)</th><th>疑似键记反<br>Block</th><th>坏导插值与ICA</th><th>诊断原因与建议</th><th>图表与审计</th>
      </tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardized Two-Choice Oddball ERP QC & Preprocessing Pipeline")
    parser.add_argument("--input-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--report-dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--preproc-dir", type=str, default=str(PROJECT_ROOT / "preprocessed"))
    parser.add_argument("--batch", type=str, default="", help="Only process matching batch folder")
    parser.add_argument("--project", type=str, default="auto")
    parser.add_argument("--qc-only", action="store_true", help="Fast trigger & channel QC without ICA/epoching")
    parser.add_argument("--extract-rs", action="store_true", help="'一鱼两吃': Also slice lossless rs1/mt/rs2 from .bdf for rsEEG!")
    parser.add_argument("--extract-rs-only", action="store_true", help="Only slice rs1/mt/rs2 from .bdf without running ERP ICA")
    parser.add_argument("--rs-duration-sec", type=float, default=300.0, help="Target duration (sec) for extracted rs1/mt/rs2 segments (default 300s)")
    args = parser.parse_args()

    input_root = Path(args.input_dir).resolve()
    report_root = Path(args.report_dir).resolve()
    preproc_root = Path(args.preproc_dir).resolve()
    sidecar_dir = report_root / "manual_decisions"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    moved = auto_ingest_root_drops(PROJECT_ROOT, input_root)
    for m in moved:
        print(f"📦 [自动归档] {m}")

    all_batches = discover_batches(input_root, batch_filter=args.batch)
    # Never run ERP discovery on auto-extracted `*_rs_from_bdf` resting folders
    batches = [(bn, fps) for bn, fps in all_batches if not bn.endswith("_rs_from_bdf")]

    if not batches:
        print(f"⚠️ 未在 {input_root} 下找到待处理的批次文件夹。")
        return

    all_qc_dfs: List[pd.DataFrame] = []

    for batch_name, filepaths in batches:
        # Pre-screen whether this batch has any potential ERP files (e.g. skip legacy_asr2_test / mbsr_16ch_sample if no 49/50)
        batch_report_dir = report_root / batch_name
        log_dir = batch_report_dir / "logs"
        fig_dir = batch_report_dir / "erp_qc_figures"

        qc_rows: List[Dict[str, Any]] = []
        skipped_files: List[Tuple[str, str]] = []
        extracted_rs_count = 0
        logger: Optional[logging.Logger] = None
        run_log_p: Optional[Path] = None
        latest_log_p: Optional[Path] = None

        for fp in filepaths:
            t0_file = time.time()
            try:
                raw_orig, meta = load_eeg_any_format(str(fp))
            except Exception as e:
                skipped_files.append((fp.name, f"读取失败: {e}"))
                continue

            rec_meta = parse_erp_recording_metadata(fp, input_root=input_root)
            eeg_ch_count = len(mne.pick_types(raw_orig.info, eeg=True, exclude=[]))
            profile = detect_project_profile(eeg_ch_count, forced_project=args.project)
            strip_unattached_exg_channels(raw_orig, drop_exg=profile.drop_unattached_exg)

            audit = extract_and_audit_oddball_events(raw_orig, fp)
            if not audit.is_valid_erp_file:
                skipped_files.append((fp.name, audit.skip_reason_zh))
                continue

            # Lazily initialize logger only for batches that actually contain >=1 valid ERP recording!
            if logger is None:
                logger, run_log_p, latest_log_p = setup_erp_logger(log_dir, batch_name)
                logger.info("================================================================================")
                logger.info(f"⚡ 启动正念戒烟双选择 Oddball ERP 预处理管线 | 批次: {batch_name}")
                logger.info("================================================================================")

            uid = rec_meta["recording_uid"]
            logger.info(f"\n▶ 正在处理 [{uid}] (源文件: {fp.name}, 波次来源: {rec_meta['wave_source']}) ...")

            extracted_rs_info: List[Dict[str, Any]] = []
            if args.extract_rs or args.extract_rs_only:
                rs_out_batch = input_root / f"{batch_name}_rs_from_bdf"
                extracted_rs_info = extract_resting_segments_from_bdf(
                    raw_orig,
                    audit,
                    rs_batch_dir=rs_out_batch,
                    subject_id=rec_meta["subject_id"],
                    timepoint_tag=rec_meta["timepoint_tag"],
                    rs_duration_sec=args.rs_duration_sec,
                )
                extracted_rs_count += len(extracted_rs_info)
                if extracted_rs_info:
                    logger.info(
                        f"  🐟 [一鱼两吃] 已无损切出 {len(extracted_rs_info)} 段静息脑电 -> "
                        f"{[x['filename'] for x in extracted_rs_info]}"
                    )
                if args.extract_rs_only:
                    continue

            raw_task, qc = prepare_task_cropped_raw_and_qc(raw_orig, str(fp), profile, audit, meta=meta)
            manual = load_manual_sidecar(sidecar_dir, uid) or load_manual_sidecar(sidecar_dir, fp.stem)

            preproc_subdir = preproc_root / batch_name / profile.erp_output_subdir
            preproc_subdir.mkdir(parents=True, exist_ok=True)

            if args.qc_only:
                epochs = mne.EpochsArray(
                    np.zeros((1, len(raw_task.ch_names), 10)),
                    raw_task.info.copy(),
                    verbose="ERROR",
                )
                raw_ev_counts = {
                    k: int(np.sum(audit.events_encoded[:, 2] == code))
                    for k, code in audit.active_event_id.items()
                }
                preproc_log = {
                    "mode_executed": "QC_ONLY",
                    "bads_interpolated": qc.bad_channels,
                    "ica_excluded": [],
                    "n_epochs_total": len(audit.events_encoded),
                    "n_epochs_clean_total": len(audit.events_encoded),
                    "epoch_retention_pct": 100.0,
                    "clean_counts_by_key": raw_ev_counts,
                }
            else:
                epochs, preproc_log = run_erp_dual_stream_preprocessing(
                    raw_task, qc, audit, profile, manual, preproc_subdir, uid
                )

            triage_status, reasons_zh, trial_sum = evaluate_erp_triage_status(
                qc, audit, preproc_log, profile, manual
            )

            # Save behavioral + event audit sidecar next to `-epo.fif` for downstream feature analyzer
            # (In `--qc-only` mode, do not overwrite an existing full-ICA sidecar!)
            sidecar_audit_path = preproc_subdir / f"{uid}_erp_meta.json"
            epo_fif_exists = (preproc_subdir / f"{uid}_desc-erp-epo.fif").exists()
            if (not args.qc_only) or (not sidecar_audit_path.exists() and not epo_fif_exists):
                with open(sidecar_audit_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "batch_folder": batch_name,
                            "recording_metadata": rec_meta,
                            "source_filename": fp.name,
                            "qc_triage_status": triage_status,
                            "triage_reasons_zh": reasons_zh,
                            "has_pre_and_post_blocks": audit.has_pre_and_post_blocks,
                            "split_method": audit.split_method,
                            "key_reversal_blocks": audit.key_reversal_blocks,
                            "low_engagement_blocks": audit.low_engagement_blocks,
                            "behavioral_by_stage": audit.behavioral_by_stage,
                            "trial_summary": trial_sum,
                            "preproc_summary": {
                                "bads_interpolated": preproc_log.get("bads_interpolated", []),
                                "ica_excluded": preproc_log.get("ica_excluded", []),
                                "epoch_retention_pct": preproc_log.get("epoch_retention_pct", 0.0),
                            },
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

            out_fig = fig_dir / f"{uid}_erp_qc_dashboard.png"
            if not args.qc_only:
                plot_erp_qc_dashboard(rec_meta, qc, audit, epochs, preproc_log, triage_status, reasons_zh, out_fig)

            write_erp_subject_audit_log(
                log_dir, rec_meta, fp, qc, audit, preproc_log, triage_status, reasons_zh, extracted_rs_info
            )

            beh_pre = audit.behavioral_by_stage.get("cr_pre", {})
            beh_post = audit.behavioral_by_stage.get("cr_post", {})
            elapsed = time.time() - t0_file
            logger.info(
                f"  ✅ [{uid}] 完成 ({elapsed:.1f}s) | 状态: {triage_status} | "
                f"干净吸烟试次 pre={trial_sum['clean_smk_pre_corr']}(全键{trial_sum['clean_smk_pre_allresp']}), "
                f"post={trial_sum['clean_smk_post_corr']}(全键{trial_sum['clean_smk_post_allresp']})"
            )

            qc_rows.append({
                "batch_folder": batch_name,
                "recording_uid": uid,
                "subject_id": rec_meta["subject_id"],
                "timepoint_tag": rec_meta["timepoint_tag"],
                "wave_source": rec_meta["wave_source"],
                "filename": fp.name,
                "source_filepath": str(fp),
                "qc_triage_status": triage_status,
                "n_blocks": audit.n_blocks,
                "split_method": audit.split_method,
                "key_reversal_blocks": ",".join(map(str, audit.key_reversal_blocks)),
                "clean_smk_pre_corr": trial_sum["clean_smk_pre_corr"],
                "clean_smk_post_corr": trial_sum["clean_smk_post_corr"],
                "clean_smk_pre_allresp": trial_sum["clean_smk_pre_allresp"],
                "clean_smk_post_allresp": trial_sum["clean_smk_post_allresp"],
                "clean_neu_pre_corr": trial_sum["clean_neu_pre_corr"],
                "clean_neu_post_corr": trial_sum["clean_neu_post_corr"],
                "epoch_retention_pct": preproc_log.get("epoch_retention_pct", 0.0),
                "beh_acc_pre_pct": beh_pre.get("beh_acc_overall_pct", np.nan),
                "beh_acc_post_pct": beh_post.get("beh_acc_overall_pct", np.nan),
                "beh_dRT_pre_ms": beh_pre.get("beh_dRT_mean_ms", np.nan),
                "beh_dRT_post_ms": beh_post.get("beh_dRT_mean_ms", np.nan),
                "bads_interpolated": ",".join(preproc_log.get("bads_interpolated", [])),
                "n_ica_excluded": len(preproc_log.get("ica_excluded", [])),
                "extracted_rs_segments": len(extracted_rs_info),
                "reasons_zh": "；".join(reasons_zh),
            })

        if qc_rows:
            batch_report_dir.mkdir(parents=True, exist_ok=True)
            df_batch_qc = pd.DataFrame(qc_rows)
            df_batch_qc.to_csv(batch_report_dir / "erp_qc_summary.csv", index=False, encoding="utf-8-sig")
            all_qc_dfs.append(df_batch_qc)
            html_p = write_erp_batch_qc_html(batch_report_dir, batch_name, df_batch_qc, skipped_files, extracted_rs_count)
            if logger and run_log_p and latest_log_p:
                logger.info(f"\n📄 批次 ERP QC 报告已生成: {html_p}")
                shutil.copyfile(str(run_log_p), str(latest_log_p))
        elif skipped_files and args.batch:
            print(f"ℹ️ 批次 [{batch_name}] 中未发现包含 49/50 刺激的 ERP 文件（共跳过 {len(skipped_files)} 份纯静息态或非任务文件）：")
            for fn, rsn in skipped_files[:5]:
                print(f"   - {fn}: {rsn}")

    # Aggregate ALL batch `erp_qc_summary.csv` files on disk so single-batch (`--batch`) runs never wipe other batches!
    existing_qc_csvs = [
        p for p in sorted(report_root.glob("*/erp_qc_summary.csv"))
        if not p.parent.name.endswith("_rs_from_bdf")
    ]
    if existing_qc_csvs:
        df_all = pd.concat([pd.read_csv(p) for p in existing_qc_csvs], ignore_index=True)
        df_all.to_csv(report_root / "erp_qc_summary_all_batches.csv", index=False, encoding="utf-8-sig")
        # Also ensure ERP_INDEX_ALL_BATCHES.html exists even when running `--qc-only` or `--skip-analysis`
        try:
            from analyze_erp_features import write_global_erp_portal
            portal_rows = []
            for p in existing_qc_csvs:
                bdf = pd.read_csv(p)
                portal_rows.append({
                    "batch_name": p.parent.name,
                    "n_recordings": len(bdf),
                    "n_pass": int((bdf["qc_triage_status"] == "PASS").sum()),
                    "n_warn": int((bdf["qc_triage_status"] == "MANUAL_REVIEW").sum()),
                    "n_rej": int((bdf["qc_triage_status"] == "REJECT_OR_HEAVY_CLEAN").sum()),
                })
            write_global_erp_portal(report_root, portal_rows)
        except Exception:
            pass
    elif all_qc_dfs:
        df_all = pd.concat(all_qc_dfs, ignore_index=True)
        df_all.to_csv(report_root / "erp_qc_summary_all_batches.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
