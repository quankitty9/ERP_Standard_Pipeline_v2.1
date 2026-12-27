#!/usr/bin/env python3
"""
Standardized Dual-Project rsEEG QC & Preprocessing Pipeline (MNE-Python)
========================================================================
Directory Architecture (Scheme A - Centralized Hub by Dropped Batch Folder):
  - data/<batch_folder>/          : Drop-zone for raw/input EEG folders
  - reports/<batch_folder>/       : Lightweight HTML/MD/CSV QC reports, PNG dashboards & Audit Logs
  - reports/INDEX_ALL_BATCHES.html: Global portal across all processed batches
  - reports/manual_decisions/     : Reproducible human-screening JSON sidecars
  - preprocessed/<batch_folder>/  : Cleaned .fif, ICA weights & clean bandpower CSVs
"""

import os
import sys
import json
import time
import shutil
import logging
import platform
import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime_paths import bootstrap_runtime, resolve_rs_recording_stem

# Set writable local Matplotlib cache directory & UTF-8 console BEFORE importing matplotlib
PROJECT_ROOT = bootstrap_runtime(__file__)

import numpy as np
import pandas as pd
import scipy.signal as signal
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
from qc_engine import load_eeg_any_format, evaluate_raw_qc, QCMetrics

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.unicode_minus"] = False

SUPPORTED_EXTENSIONS = (".set", ".fif", ".vhdr", ".edf", ".bdf", ".cnt")
COMPANION_EXTENSIONS = (".fdt", ".vmrk", ".eeg")
SYSTEM_DIRS = {
    "_internal",
    "tools",
    "build",
    "dist",
    "data",
    "reports",
    "preprocessed",
    "scripts",
    "r_rct_pipeline",
    "outputs",
    "docs",
    "__pycache__",
}


def auto_ingest_root_drops(project_root: Path, data_root: Path) -> List[str]:
    """
    If collaborators drag-and-drop a folder or EEG files directly into workspace root
    instead of `data/`, automatically move them cleanly into `data/<folder_name>/`.
    Never touches PyInstaller `_internal/` (`sys._MEIPASS`) or system/toolkit directories!
    """
    data_root.mkdir(parents=True, exist_ok=True)
    moved_notices: List[str] = []
    meipass_dir = Path(getattr(sys, "_MEIPASS")).resolve() if getattr(sys, "_MEIPASS", None) else None

    for entry in sorted(project_root.iterdir()):
        if entry.name.startswith((".", "_")) or entry.name in SYSTEM_DIRS:
            continue
        if meipass_dir is not None and entry.resolve() == meipass_dir:
            continue
        if entry.is_dir():
            # Check if directory contains any EEG file
            has_eeg = any(
                Path(f).suffix.lower() in SUPPORTED_EXTENSIONS
                for _, _, files in os.walk(entry)
                for f in files
                if not f.startswith(".")
            )
            if has_eeg:
                dest = data_root / entry.name
                if dest.exists():
                    ts_suffix = datetime.now().strftime("%H%M%S")
                    dest = data_root / f"{entry.name}_{ts_suffix}"
                shutil.move(str(entry), str(dest))
                moved_notices.append(f"文件夹 '{entry.name}' -> data/{dest.name}/")
        elif entry.is_file() and entry.suffix.lower() in (SUPPORTED_EXTENSIONS + COMPANION_EXTENSIONS):
            loose_dir = data_root / "inbox_loose_files"
            loose_dir.mkdir(parents=True, exist_ok=True)
            dest = loose_dir / entry.name
            shutil.move(str(entry), str(dest))
            moved_notices.append(f"散落文件 '{entry.name}' -> data/inbox_loose_files/{entry.name}")

    return moved_notices


def discover_batches(
    input_dir: Path,
    batch_filter: str = "",
) -> List[Tuple[str, List[Path]]]:
    """
    Group discovered EEG files by top-level subfolder name (`batch_name`).
    - If `input_dir` is `data/` containing `raw_resting_test/` and `mbsr_16ch_sample/`,
      returns [("mbsr_16ch_sample", [...]), ("raw_resting_test", [...])].
    - If `input_dir` itself directly contains EEG files (or is a single batch folder),
      uses `input_dir.name` for those direct files.
    """
    skip_dirs = {
        "_internal",
        "tools",
        "build",
        "dist",
        ".venv",
        ".mplconfig",
        ".vscode",
        ".git",
        "scripts",
        "reports",
        "preprocessed",
        "outputs",
        "__pycache__",
    }
    batches_map: Dict[str, List[Path]] = {}

    if not input_dir.exists():
        return []

    # Direct files in input_dir
    direct_files: List[Path] = []
    for entry in sorted(input_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            if "_desc-preproc_raw" not in entry.name and not entry.name.endswith("_ica.fif"):
                direct_files.append(entry)
        elif entry.is_dir() and entry.name not in skip_dirs:
            bname = entry.name
            if batch_filter and batch_filter.lower() not in bname.lower():
                continue
            sub_files: List[Path] = []
            for root, dirs, files in os.walk(entry):
                dirs[:] = sorted([d for d in dirs if d not in skip_dirs and not d.startswith(".")])
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    fp = Path(root) / fn
                    if fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                        if "_desc-preproc_raw" not in fn and not fn.endswith("_ica.fif"):
                            sub_files.append(fp)
            if sub_files:
                batches_map[bname] = sub_files

    if direct_files:
        default_bname = input_dir.name if input_dir.name != "data" else "inbox_loose_files"
        if not batch_filter or batch_filter.lower() in default_bname.lower():
            batches_map.setdefault(default_bname, []).extend(direct_files)

    return sorted(batches_map.items(), key=lambda x: x[0])


def setup_batch_logger(log_dir: Path, batch_name: str) -> Tuple[logging.Logger, Path, Path]:
    """Configure dual Console + File logger inside `reports/<batch_name>/logs/`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log_path = log_dir / f"pipeline_run_{ts}.log"
    latest_log_path = log_dir / "latest_run.log"

    logger = logging.getLogger(f"eeg_pipeline.{batch_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    file_fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(run_log_path, encoding="utf-8")
    fh.setFormatter(file_fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)

    return logger, run_log_path, latest_log_path


def load_manual_sidecar(sidecar_dir: Path, stem: str) -> Dict[str, Any]:
    """Load collaborator's saved manual screening decisions if available."""
    p = sidecar_dir / f"{stem}_manual.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def apply_qc_and_manual_annotations(
    raw: mne.io.BaseRaw,
    qc: QCMetrics,
    manual: Dict[str, Any],
) -> None:
    """Attach automatic QC artifact annotations + any manual Positron review annotations."""
    onsets: List[float] = []
    durations: List[float] = []
    descriptions: List[str] = []

    for ann in raw.annotations:
        onsets.append(float(ann["onset"]))
        durations.append(float(ann["duration"]))
        descriptions.append(str(ann["description"]))

    dur_total = raw.n_times / raw.info["sfreq"]
    for seg in qc.flagged_segments:
        if seg.label == "BAD_SPLICE":
            center = seg.onset_sec + seg.duration_sec / 2.0
            on = max(0.0, center - 0.35)
            du = min(dur_total - on, 0.70)
        else:
            on = seg.onset_sec
            du = seg.duration_sec
        onsets.append(on)
        durations.append(du)
        descriptions.append(seg.label)

    for mann in manual.get("manual_annotations", []):
        onsets.append(float(mann["onset"]))
        durations.append(float(mann["duration"]))
        desc = str(mann["description"])
        if not desc.upper().startswith("BAD"):
            desc = f"BAD_manual_{desc}"
        descriptions.append(desc)

    if onsets:
        new_annot = mne.Annotations(
            onset=onsets,
            duration=durations,
            description=descriptions,
            orig_time=raw.annotations.orig_time,
        )
        raw.set_annotations(new_annot)


def run_standardized_preprocessing(
    raw_orig: mne.io.BaseRaw,
    qc: QCMetrics,
    profile: ProjectProfile,
    manual: Dict[str, Any],
    preproc_out_dir: Path,
    stem: str,
    force_full_preproc: bool = False,
) -> Tuple[mne.io.BaseRaw, Dict[str, Any]]:
    """Execute standardized project-specific preprocessing or legacy harmonization."""
    preproc_out_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_orig.copy()
    info_log: Dict[str, Any] = {
        "mode_executed": "",
        "cz_restored": False,
        "bads_interpolated": [],
        "ica_run": False,
        "ica_n_components": 0,
        "ica_excluded": [],
        "ica_labels_summary": {},
        "ica_borderline_review": [],
        "ica_component_details": [],
        "clean_epochs_2s": 0,
        "total_epochs_2s": 0,
        "final_clean_duration_sec": 0.0,
        "frontal_alpha_asymmetry_f4_f3": np.nan,
    }

    if "bad_channels" in manual:
        bads = [ch for ch in manual["bad_channels"] if ch in raw.ch_names]
    else:
        bads = [ch for ch in qc.bad_channels if ch in raw.ch_names]

    apply_qc_and_manual_annotations(raw, qc, manual)
    is_legacy = (qc.input_stage == "LEGACY_PREPROCESSED") and (not force_full_preproc)

    if is_legacy:
        info_log["mode_executed"] = "LEGACY_HARMONIZATION (统一滤波与残余伪迹隔离，避免二次ICA秩崩溃)"
        if raw.info["sfreq"] != profile.target_sfreq:
            raw.resample(profile.target_sfreq, verbose="ERROR")

        nyq = raw.info["sfreq"] / 2.0
        notches = [f for f in profile.notch_freqs if f < nyq - 1.0]
        if notches:
            raw.notch_filter(freqs=notches, picks="eeg", verbose="ERROR")

        raw.filter(l_freq=profile.l_freq, h_freq=profile.h_freq, picks="eeg", verbose="ERROR")

        if "bad_channels" in manual and bads:
            raw.info["bads"] = list(bads)
            raw.interpolate_bads(reset_bads=True, verbose="ERROR")
            info_log["bads_interpolated"] = list(bads)

        raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    else:
        info_log["mode_executed"] = f"STANDARD_MNE_PREPROC ({profile.project_id})"

        # 1. Restore online reference Cz for 16-ch MBSR if missing (15 -> 16 channels)
        n_eeg_cur = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
        if (
            profile.restore_cz_if_15ch
            and n_eeg_cur == 15
            and "Cz" not in raw.ch_names
            and qc.online_ref.lower() == "cz"
        ):
            raw = mne.add_reference_channels(raw, ref_channels=["Cz"], copy=True)
            montage = mne.channels.make_standard_montage(profile.montage_name)
            raw.set_montage(montage, match_case=False, on_missing="ignore")
            info_log["cz_restored"] = True

        # 2. Resample to standardized project sfreq
        if raw.info["sfreq"] != profile.target_sfreq:
            raw.resample(profile.target_sfreq, verbose="ERROR")

        # 3. Mark bad channels BEFORE average reference and ICA
        if len(bads) <= int(0.4 * len(raw.ch_names)):
            raw.info["bads"] = list(bads)
        else:
            raw.info["bads"] = []

        # 4. Notch + Bandpass
        nyq = raw.info["sfreq"] / 2.0
        notches = [f for f in profile.notch_freqs if f < nyq - 1.0]
        if notches:
            raw.notch_filter(freqs=notches, picks="eeg", verbose="ERROR")

        raw_ica = raw.copy()
        ica_h_freq = min(100.0, nyq - 1.0)
        raw_ica.filter(l_freq=profile.ica_l_freq, h_freq=ica_h_freq, picks="eeg", verbose="ERROR")
        raw.filter(l_freq=profile.l_freq, h_freq=profile.h_freq, picks="eeg", verbose="ERROR")

        # 5. Common Average Reference (excluding bads)
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        raw_ica.set_eeg_reference("average", projection=False, verbose="ERROR")

        # 6. Rank-aware Extended Infomax ICA (Picard extended=True)
        good_eeg_picks = mne.pick_types(raw_ica.info, eeg=True, exclude="bads")
        try:
            rank_est = mne.compute_rank(raw_ica, tol=1e-6, tol_kind="relative")
            n_comp = max(2, min(int(rank_est.get("eeg", len(good_eeg_picks) - 1)), len(good_eeg_picks) - 1))
        except ValueError:
            # Fallback if >95% of recording was annotated BAD
            raw_ica_unann = raw_ica.copy().set_annotations(mne.Annotations([], [], []))
            rank_est = mne.compute_rank(raw_ica_unann, tol=1e-6, tol_kind="relative")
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

                frontal_chs = [c for c in ("Fp1", "Fp2", "AF7", "AF8", "Fpz") if c in raw_ica.ch_names and c not in raw_ica.info["bads"]]
                eog_corrs = np.zeros(n_comp)
                if frontal_chs:
                    src_data = ica.get_sources(raw_ica).get_data()
                    fr_data = raw_ica.get_data(picks=frontal_chs)
                    for ic_idx in range(n_comp):
                        c_vals = [abs(np.corrcoef(src_data[ic_idx], fr_data[fi])[0, 1]) for fi in range(len(frontal_chs))]
                        eog_corrs[ic_idx] = max(c_vals)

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
                borderline: List[str] = []
                lbl_summary: Dict[str, int] = {}
                for idx, lbl in enumerate(ic_labels):
                    lbl_summary[lbl] = lbl_summary.get(lbl, 0) + 1
                    prob = float(ic_probs[idx])
                    f_corr = float(eog_corrs[idx])

                    if profile.ica_mode == "full_iclabel":
                        if lbl == "eye blink" and (prob >= profile.iclabel_eye_thresh or (prob >= 0.60 and f_corr >= 0.70)):
                            auto_exclude.append(idx)
                        elif lbl == "heart beat" and prob >= profile.iclabel_heart_thresh:
                            auto_exclude.append(idx)
                        elif lbl == "muscle artifact" and prob >= profile.iclabel_muscle_thresh:
                            auto_exclude.append(idx)
                        elif lbl == "channel noise" and prob >= 0.90:
                            auto_exclude.append(idx)
                        elif lbl in ("eye blink", "muscle artifact", "heart beat") and prob >= 0.55:
                            borderline.append(f"IC{idx:02d}({lbl}, p={prob:.2f}, r_Fp={f_corr:.2f})")
                    else:
                        if (lbl == "eye blink" and prob >= 0.78) or (f_corr >= 0.75 and lbl != "brain"):
                            auto_exclude.append(idx)
                        elif lbl in ("eye blink", "muscle artifact") and (prob >= 0.55 or f_corr >= 0.60):
                            borderline.append(f"IC{idx:02d}({lbl}, p={prob:.2f}, r_Fp={f_corr:.2f})")

                auto_exclude = auto_exclude[: profile.max_auto_ica_exclude]
                if "ica_exclude" in manual:
                    ica.exclude = [int(x) for x in manual["ica_exclude"] if 0 <= int(x) < n_comp]
                else:
                    ica.exclude = auto_exclude

                ic_details: List[Dict[str, Any]] = []
                for idx, lbl in enumerate(ic_labels):
                    ic_details.append({
                        "ic_index": idx,
                        "label": lbl,
                        "probability": round(float(ic_probs[idx]), 4),
                        "frontal_eog_corr": round(float(eog_corrs[idx]), 4),
                        "excluded": idx in ica.exclude,
                    })

                info_log["ica_excluded"] = list(ica.exclude)
                info_log["ica_labels_summary"] = lbl_summary
                info_log["ica_borderline_review"] = borderline
                info_log["ica_component_details"] = ic_details

                ica_path = preproc_out_dir / f"{stem}_ica.fif"
                ica.save(str(ica_path), overwrite=True, verbose="ERROR")
                ica.apply(raw, verbose="ERROR")
            except Exception as e:
                info_log["ica_error"] = str(e)

        # 7. Spherical Spline Interpolation (ONCE!) + Final CAR
        if raw.info["bads"]:
            info_log["bads_interpolated"] = list(raw.info["bads"])
            raw.interpolate_bads(reset_bads=True, verbose="ERROR")
            raw.set_eeg_reference("average", projection=False, verbose="ERROR")

    # 8. Standardized 2.0s Clean Epoch Verification & Bandpower Export
    total_possible_epochs = int((raw.n_times / raw.info["sfreq"]) // 2.0)
    info_log["total_epochs_2s"] = total_possible_epochs

    try:
        epochs = mne.make_fixed_length_epochs(
            raw, duration=2.0, preload=True, reject_by_annotation=True, verbose="ERROR"
        )
        if len(epochs) > 0:
            ep_data_uv = epochs.get_data(picks="eeg", units="uV")
            ep_ptp = np.max(np.ptp(ep_data_uv, axis=2), axis=1)
            epochs = epochs[ep_ptp <= 200.0]

        n_clean_ep = len(epochs)
        info_log["clean_epochs_2s"] = n_clean_ep
        info_log["final_clean_duration_sec"] = round(n_clean_ep * 2.0, 2)

        if n_clean_ep >= 3:
            ep_uv = epochs.get_data(picks="eeg", units="uV")
            sf = epochs.info["sfreq"]
            freqs, psd_ep = signal.welch(ep_uv, fs=sf, nperseg=int(sf * 2.0), axis=-1)
            mean_psd = np.mean(psd_ep, axis=0)

            def band_int(f1: float, f2: float) -> np.ndarray:
                m = (freqs >= f1) & (freqs <= f2)
                return np.trapezoid(mean_psd[:, m], freqs[m], axis=1)

            tot_p = band_int(1.0, 40.0) + 1e-12
            delta_p = band_int(1.0, 4.0)
            theta_p = band_int(4.0, 8.0)
            alpha_p = band_int(8.0, 13.0)
            lbeta_p = band_int(13.0, 20.0)
            hbeta_p = band_int(20.0, 30.0)

            m_iaf = (freqs >= 7.5) & (freqs <= 13.5)
            iaf_hz = freqs[m_iaf][np.argmax(mean_psd[:, m_iaf], axis=1)]

            eeg_ch_names = [epochs.ch_names[i] for i in mne.pick_types(epochs.info, eeg=True)]
            bp_df = pd.DataFrame({
                "channel": eeg_ch_names,
                "delta_1_4_uv2": np.round(delta_p, 4),
                "theta_4_8_uv2": np.round(theta_p, 4),
                "alpha_8_13_uv2": np.round(alpha_p, 4),
                "low_beta_13_20_uv2": np.round(lbeta_p, 4),
                "high_beta_20_30_uv2": np.round(hbeta_p, 4),
                "rel_delta": np.round(delta_p / tot_p, 4),
                "rel_theta": np.round(theta_p / tot_p, 4),
                "rel_alpha": np.round(alpha_p / tot_p, 4),
                "rel_beta": np.round((lbeta_p + hbeta_p) / tot_p, 4),
                "iaf_hz": np.round(iaf_hz, 2),
            })
            bp_df.to_csv(preproc_out_dir / f"{stem}_clean_bandpower.csv", index=False, encoding="utf-8-sig")

            if "F4" in eeg_ch_names and "F3" in eeg_ch_names:
                i_f4 = eeg_ch_names.index("F4")
                i_f3 = eeg_ch_names.index("F3")
                info_log["frontal_alpha_asymmetry_f4_f3"] = round(
                    float(np.log(alpha_p[i_f4] + 1e-12) - np.log(alpha_p[i_f3] + 1e-12)), 4
                )
    except Exception as e:
        info_log["epoch_error"] = str(e)

    fif_path = preproc_out_dir / f"{stem}_desc-preproc_raw.fif"
    raw.save(str(fif_path), overwrite=True, verbose="ERROR")
    info_log["saved_fif_path"] = str(fif_path)

    return raw, info_log


def plot_qc_dashboard(
    raw_before: mne.io.BaseRaw,
    raw_after: mne.io.BaseRaw,
    qc: QCMetrics,
    preproc_info: Dict[str, Any],
    out_png: Path,
) -> None:
    """Generate a clear 4-panel visual QC & EMG-Masking Screening Dashboard PNG."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=150)
    status_colors = {
        "PASS": "#1b8a5a",
        "MANUAL_REVIEW": "#d97706",
        "REJECT_OR_HEAVY_CLEAN": "#dc2626",
    }
    status_labels_en = {
        "PASS": "PASS (Automated QC Approved)",
        "MANUAL_REVIEW": "MANUAL_REVIEW (Visual Inspection Advised)",
        "REJECT_OR_HEAVY_CLEAN": "REJECT / HEAVY_CLEAN (Severe Contamination)",
    }
    banner_color = status_colors.get(qc.status, "#334155")
    proj_en = f"{len(qc.ch_names)}-Ch EEG Recording"

    fig.suptitle(
        f"EEG Signal Quality Control & EMG-Masking Screening Dashboard | {qc.filename}\n"
        f"[{proj_en}]  Status: {status_labels_en.get(qc.status, qc.status)}  |  "
        f"Effective Rank={qc.effective_rank}/{qc.expected_full_rank}  |  "
        f"Usable Clean Duration={preproc_info.get('final_clean_duration_sec', qc.usable_clean_sec):.1f} s / {qc.duration_sec:.1f} s",
        fontsize=12.4,
        fontweight="bold",
        color=banner_color,
        y=0.98,
    )

    ch_names = qc.ch_names
    x_idx = np.arange(len(ch_names))

    ax1 = axes[0, 0]
    bar_colors = []
    for ch in ch_names:
        if ch in qc.bad_channels:
            bar_colors.append("#dc2626")
        elif ch in qc.warn_channels:
            bar_colors.append("#f59e0b")
        elif ch in qc.alpha_protected_channels:
            bar_colors.append("#2563eb")
        else:
            bar_colors.append("#10b981")

    ax1.bar(x_idx, qc.ch_std_uv, color=bar_colors, alpha=0.88, width=0.78)
    ax1.axhline(np.median(qc.ch_std_uv), color="#334155", linestyle="--", linewidth=1.1, label="Global Median SD")
    ax1.set_title("A. Channel Voltage SD (µV) [Red=Bad | Amber=Warn | Blue=High-Alpha Protected | Green=OK]", fontsize=10.0, fontweight="bold")
    ax1.set_ylabel("Voltage SD (µV)")
    step_lbl = 1 if len(ch_names) <= 24 else 2
    ax1.set_xticks(x_idx[::step_lbl])
    ax1.set_xticklabels(ch_names[::step_lbl], rotation=65, fontsize=7.5)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = axes[0, 1]
    emg_colors = [
        "#dc2626" if r >= 0.65 else ("#f59e0b" if r >= 0.35 else "#0ea5e9")
        for r in qc.ch_emg_ratio
    ]
    ax2.bar(x_idx, qc.ch_emg_ratio, color=emg_colors, alpha=0.88, width=0.78)
    ax2.axhline(0.35, color="#f59e0b", linestyle="--", linewidth=1.2, label="Elevated EMG Warn (0.35)")
    ax2.axhline(0.65, color="#dc2626", linestyle="--", linewidth=1.2, label="Severe EMG Reject (0.65)")
    ax2.set_title("B. Channel Muscle-to-Brain Power Ratio [EMG (20–45 Hz) / Brain (1–15 Hz)]", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("EMG / Brain Ratio")
    ax2.set_xticks(x_idx[::step_lbl])
    ax2.set_xticklabels(ch_names[::step_lbl], rotation=65, fontsize=7.5)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    ax3 = axes[1, 0]
    sf_b = raw_before.info["sfreq"]
    d_b = raw_before.get_data(picks="eeg", units="uV")
    f_b, psd_b = signal.welch(d_b, fs=sf_b, nperseg=min(int(sf_b * 4), d_b.shape[1]))
    max_plot_f = min(65.0, sf_b / 2.0 - 0.5)
    mb = (f_b >= 0.5) & (f_b <= max_plot_f)

    sf_a = raw_after.info["sfreq"]
    d_a = raw_after.get_data(picks="eeg", units="uV")
    f_a, psd_a = signal.welch(d_a, fs=sf_a, nperseg=min(int(sf_a * 4), d_a.shape[1]))
    ma = (f_a >= 0.5) & (f_a <= min(65.0, sf_a / 2.0 - 0.5))

    ax3.axvspan(8.0, 13.0, color="#bfdbfe", alpha=0.35, label="Alpha Band (8–13 Hz)")
    ax3.axvspan(20.0, 45.0, color="#fecaca", alpha=0.22, label="EMG Band (20–45 Hz)")
    for ch_i in range(psd_b.shape[0]):
        ax3.plot(f_b[mb], 10 * np.log10(psd_b[ch_i, mb] + 1e-12), color="#94a3b8", alpha=0.18, linewidth=0.7)
    ax3.plot(f_b[mb], 10 * np.log10(np.median(psd_b[:, mb], axis=0) + 1e-12),
             color="#64748b", linestyle="--", linewidth=2.0, label="Raw Median PSD")
    ax3.plot(f_a[ma], 10 * np.log10(np.median(psd_a[:, ma], axis=0) + 1e-12),
             color="#0f766e", linewidth=2.3, label="Cleaned Post-ICA Median PSD")
    ax3.set_title("C. Pre- vs. Post-Preprocessing Power Spectral Density (dB µV²/Hz)", fontsize=10.2, fontweight="bold")
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("Power Spectral Density (dB)")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.25)

    ax4 = axes[1, 1]
    t_arr = np.array(qc.win_times_sec)
    ptp_arr = np.array(qc.win_p95_ptp_uv)
    emg_pct_arr = np.array(qc.win_emg_mask_frac) * 100.0

    ax4.plot(t_arr, ptp_arr, color="#334155", linewidth=1.3, label="P95 Peak-to-Peak (µV)")
    ax4.axhline(130.0, color="#94a3b8", linestyle=":", linewidth=1.0, label="130 µV Reference")
    ax4.set_xlabel("Recording Time (s) — Shaded Spans Mark Flagged Artifact Windows")
    ax4.set_ylabel("P95 Peak-to-Peak (µV)", color="#334155")

    ax4_r = ax4.twinx()
    ax4_r.fill_between(t_arr, 0, emg_pct_arr, color="#ef4444", alpha=0.25, label="EMG-Masked Channels (%)")
    ax4_r.set_ylabel("EMG-Masked Channels (%)", color="#dc2626")
    ax4_r.set_ylim(0, max(35.0, float(np.max(emg_pct_arr)) * 1.25 if len(emg_pct_arr) else 35.0))

    for seg in qc.flagged_segments:
        c_span = "#ef4444" if seg.label == "BAD_EMG_MASKING" else (
            "#f59e0b" if seg.label == "BAD_EXTREME_AMP" else "#8b5cf6"
        )
        ax4.axvspan(seg.onset_sec, seg.onset_sec + seg.duration_sec, color=c_span, alpha=0.28)

    ax4.set_title("D. Continuous Artifact & EMG-Masking Timeline [Red=EMG | Amber=Extreme Amp | Purple=Splice]", fontsize=9.9, fontweight="bold")
    ax4.grid(True, alpha=0.25)

    bads_en = ", ".join(qc.bad_channels) if qc.bad_channels else "None"
    ica_en = (
        f"Excluded ICs: {preproc_info['ica_excluded']}"
        if preproc_info.get("ica_run")
        else f"Mode: {preproc_info.get('mode_executed', 'Standard')}"
    )
    foot_en_1 = (
        f"[QC Diagnostics]  Bad Channels ({len(qc.bad_channels)}): {bads_en}  |  "
        f"Bridged Pairs: {len(qc.bridged_pairs)}  |  50Hz Line Power: {qc.line_50hz_uv2:.2f} µV²  |  "
        f"EMG Masked: {qc.emg_masked_pct:.1f}% ({len(qc.flagged_segments)} Windows)"
    )
    foot_en_2 = (
        f"[Preprocessing Audit]  {ica_en}  |  "
        f"Single-Pass Spherical Spline Interpolation + Common Average Reference (CAR)"
    )
    fig.text(
        0.02, 0.015,
        f"{foot_en_1}\n{foot_en_2}",
        fontsize=8.4,
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor=banner_color, linewidth=1.2),
    )

    plt.tight_layout(rect=[0, 0.095, 1, 0.93])
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)


def write_subject_audit_log(
    qc: QCMetrics,
    meta: Dict[str, Any],
    profile: ProjectProfile,
    pinfo: Dict[str, Any],
    manual: Dict[str, Any],
    elapsed_sec: float,
    log_dir: Path,
    batch_name: str,
    stem: str,
) -> Tuple[Path, Path]:
    """Write human-readable step-by-step audit .log + BIDS-style provenance .json inside `reports/<batch>/logs/`."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{stem}_preproc.log"
    json_file = log_dir / f"{stem}_provenance.json"
    now_iso = datetime.now().isoformat(timespec="seconds")
    fsize_mb = round(os.path.getsize(qc.filepath) / (1024 * 1024), 2) if os.path.exists(qc.filepath) else 0.0

    reclass = meta.get("reclassified_channels", {})
    dc_max = meta.get("max_dc_offset_uv", 0.0)

    lines = [
        "=" * 88,
        f"EEG STANDARDIZED QC & PREPROCESSING AUDIT LOG | {qc.filename}",
        "=" * 88,
        f"Timestamp          : {now_iso}",
        f"Batch Folder       : {batch_name}",
        f"Elapsed Time       : {elapsed_sec:.2f} sec",
        f"MNE-Python Version : {mne.__version__} (Python {platform.python_version()} on {platform.system()})",
        f"Assigned Project   : {profile.project_name_zh} [{profile.project_id}]",
        f"Final Triage Status: {qc.status}",
        f"Preprocessed Output: {pinfo.get('saved_fif_path', 'QC_ONLY')}",
        "",
        "[STEP 1: 输入文件与采集元数据审计 (Input & Hardware Audit)]",
        f"  - Source Filepath      : {qc.filepath} ({fsize_mb} MB)",
        f"  - Detected Input Stage : {qc.input_stage}",
        f"  - Scalp EEG Channels   : {qc.n_channels} channels (3D Montage Coords Valid: {qc.has_montage_coords})",
        f"  - Reclassified Aux Chs : {reclass if reclass else 'None'}",
        f"  - Original Sampling Hz : {qc.sfreq} Hz | Total Duration: {qc.duration_sec:.2f}s ({qc.duration_sec/60:.2f} min)",
        f"  - Online Reference     : {qc.online_ref}",
        f"  - Max Raw DC Offset    : {dc_max:.2f} uV",
        f"  - Numerical Data Rank  : {qc.effective_rank} / {qc.expected_full_rank} (Rank Deficit = {qc.rank_deficit})",
        f"  - Effective Passband   : {qc.eff_passband_hz[0]} - {qc.eff_passband_hz[1]} Hz",
        "",
        "[STEP 2: 导联级信号质量与桥接检验 (Channel-Level QC)]",
        f"  - Alpha-Protected Chs  : {', '.join(qc.alpha_protected_channels) if qc.alpha_protected_channels else 'None'}",
        f"  - Flagged Bad Channels : {', '.join(qc.bad_channels) if qc.bad_channels else 'None'}",
    ]
    for bch, br in qc.bad_channel_reasons.items():
        lines.append(f"      * {bch}: {br}")
    lines.append(f"  - Warning Channels     : {', '.join(qc.warn_channels) if qc.warn_channels else 'None'}")
    for wch, wr in qc.warn_channel_reasons.items():
        lines.append(f"      * {wch}: {wr}")
    if qc.bridged_pairs:
        bp_str = ", ".join(f"{a}-{b}(r={r:.4f})" for a, b, r in qc.bridged_pairs[:10])
        lines.append(f"  - Bridged/Near-Id Pairs: {len(qc.bridged_pairs)} pairs -> {bp_str}")
    else:
        lines.append("  - Bridged/Near-Id Pairs: None (0 pairs > 0.996)")

    lines.extend([
        "",
        "[STEP 3: 滑窗肌电遮盖与瞬态伪迹秒级定位 (Time-Segment & EMG Masking Audit)]",
        f"  - Unmarked Splice Jumps: {qc.n_splice_jumps} jumps (max step = {qc.max_splice_jump_uv:.1f} uV)",
        f"  - EMG Masking Duration : {qc.emg_masked_pct:.2f}% of recording (Median Ch EMG/Brain Ratio = {qc.median_emg_brain_ratio:.3f})",
        f"  - Non-Alpha Extreme Amp: {qc.extreme_amp_pct:.2f}% of recording",
        f"  - Total Flagged Windows: {len(qc.flagged_segments)} merged intervals",
    ])
    for seg in qc.flagged_segments:
        lines.append(
            f"      * [{seg.onset_sec:6.1f}s - {seg.onset_sec+seg.duration_sec:6.1f}s] "
            f"({seg.label}, severity={seg.severity}) chs={seg.channels} | {seg.detail_zh}"
        )

    lines.extend([
        "",
        "[STEP 4: 滤波、重采样与重参考执行记录 (Filtering & Reference)]",
        f"  - Execution Mode       : {pinfo.get('mode_executed', 'N/A')}",
        f"  - Target Sampling Rate : {profile.target_sfreq} Hz",
        f"  - Notch Filter Applied : {profile.notch_freqs} Hz (below Nyquist)",
        f"  - Zero-Phase Bandpass  : {profile.l_freq} - {profile.h_freq} Hz (ICA High-Pass Copy: {profile.ica_l_freq} Hz)",
        f"  - Online Cz Restored   : {pinfo.get('cz_restored', False)}",
        "  - Reference Applied    : Common Average Reference (excluding bad channels prior to ICA)",
        "",
        "[STEP 5: ICA 独立成分分解与 ICLabel 自动鉴别明细 (ICA & ICLabel Audit)]",
        f"  - ICA Executed         : {pinfo.get('ica_run', False)} (Strategy: {profile.ica_mode})",
    ])
    if pinfo.get("ica_run"):
        lines.append(f"  - Fitted Components    : {pinfo.get('ica_n_components', 0)} (Picard Extended Infomax)")
        lines.append(f"  - ICLabel Class Counts : {pinfo.get('ica_labels_summary', {})}")
        lines.append(f"  - Excluded IC Indices  : {pinfo.get('ica_excluded', [])}")
        for icd in pinfo.get("ica_component_details", []):
            is_artifact_lbl = icd["label"] not in ("brain", "other")
            if icd["excluded"] or is_artifact_lbl or icd["ic_index"] < 3:
                tag = "[EXCLUDED]" if icd["excluded"] else "[KEPT]"
                lines.append(
                    f"      * IC{icd['ic_index']:02d} {tag:10s} | label={icd['label']:16s} "
                    f"| p={icd['probability']:.3f} | r_FrontalEOG={icd['frontal_eog_corr']:.3f}"
                )
        if pinfo.get("ica_borderline_review"):
            lines.append(f"  - Borderline ICs Note  : {', '.join(pinfo['ica_borderline_review'])}")
    else:
        lines.append("  - ICA Note             : Skipped (Input already contained legacy ICA pruning or QC-only mode)")

    lines.extend([
        "",
        "[STEP 6: 坏导球面插值、干净分段统计与人工复核指引 (Final Summary & Prescriptions)]",
        f"  - Manual Sidecar Loaded: {bool(manual)} ({manual.get('reviewer_note', 'None') if manual else 'None'})",
        f"  - Interpolated Bads    : {pinfo.get('bads_interpolated', [])}",
        f"  - Clean 2.0s Epochs    : {pinfo.get('clean_epochs_2s', 0)} / {pinfo.get('total_epochs_2s', 0)} epochs retained",
        f"  - Final Clean Duration : {pinfo.get('final_clean_duration_sec', qc.usable_clean_sec):.1f}s / {qc.duration_sec:.1f}s",
        f"  - Frontal Alpha Asym   : {pinfo.get('frontal_alpha_asymmetry_f4_f3', 'N/A')} [ln(F4) - ln(F3)]",
        "  - Diagnostic Reasons   :",
    ])
    for r in qc.reasons_zh:
        lines.append(f"      * {r}")
    for n in qc.legacy_notes_zh:
        lines.append(f"      * [NOTE] {n}")
    lines.append("  - Recommended Actions  :")
    for a in qc.actions_zh:
        lines.append(f"      -> {a}")
    lines.append("=" * 88 + "\n")

    with open(log_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    prov_payload = {
        "batch_folder": batch_name,
        "filename": qc.filename,
        "source_filepath": qc.filepath,
        "timestamp": now_iso,
        "elapsed_sec": round(elapsed_sec, 3),
        "mne_version": mne.__version__,
        "project_id": profile.project_id,
        "triage_status": qc.status,
        "input_stage": qc.input_stage,
        "n_channels": qc.n_channels,
        "sfreq_orig": qc.sfreq,
        "duration_sec": qc.duration_sec,
        "effective_rank": qc.effective_rank,
        "expected_full_rank": qc.expected_full_rank,
        "rank_deficit": qc.rank_deficit,
        "reclassified_aux_channels": reclass,
        "max_dc_offset_uv": dc_max,
        "bad_channels": qc.bad_channel_reasons,
        "warn_channels": qc.warn_channel_reasons,
        "alpha_protected_channels": qc.alpha_protected_channels,
        "emg_masked_pct": qc.emg_masked_pct,
        "extreme_amp_pct": qc.extreme_amp_pct,
        "n_splice_jumps": qc.n_splice_jumps,
        "flagged_segments": [
            {
                "onset_sec": s.onset_sec,
                "duration_sec": s.duration_sec,
                "label": s.label,
                "severity": s.severity,
                "channels": s.channels,
                "detail_zh": s.detail_zh,
            }
            for s in qc.flagged_segments
        ],
        "preprocessing": pinfo,
        "reasons_zh": qc.reasons_zh,
        "actions_zh": qc.actions_zh,
    }
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(prov_payload, f, ensure_ascii=False, indent=2)

    return log_file, json_file


def generate_batch_reports(
    batch_name: str,
    records: List[Tuple[QCMetrics, Dict[str, Any], Path, Path]],
    batch_report_dir: Path,
) -> Tuple[Path, Path, Path]:
    """Generate self-contained CSV, Markdown Checklist, and HTML Overview inside `reports/<batch_name>/`."""
    batch_report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for qc, pinfo, dash_png, subj_log in records:
        emg_segs = [s for s in qc.flagged_segments if s.label == "BAD_EMG_MASKING"]
        amp_segs = [s for s in qc.flagged_segments if s.label == "BAD_EXTREME_AMP"]
        emg_ts = "; ".join(f"{s.onset_sec:.0f}-{s.onset_sec+s.duration_sec:.0f}s({','.join(s.channels[:3])})" for s in emg_segs[:8])
        amp_ts = "; ".join(f"{s.onset_sec:.0f}-{s.onset_sec+s.duration_sec:.0f}s" for s in amp_segs[:8])

        rows.append({
            "batch_folder": batch_name,
            "recording_stem": dash_png.name.replace("_qc_dashboard.png", ""),
            "filename": qc.filename,
            "source_filepath": qc.filepath,
            "project": qc.project_name_zh,
            "triage_status": qc.status,
            "input_stage": qc.input_stage,
            "n_channels": qc.n_channels,
            "sfreq_hz": qc.sfreq,
            "duration_sec": qc.duration_sec,
            "effective_rank": f"{qc.effective_rank}/{qc.expected_full_rank}",
            "rank_deficit": qc.rank_deficit,
            "bad_channels": ", ".join(qc.bad_channels) if qc.bad_channels else "None",
            "warn_channels": ", ".join(qc.warn_channels) if qc.warn_channels else "None",
            "alpha_protected_chs": ", ".join(qc.alpha_protected_channels[:6]) if qc.alpha_protected_channels else "None",
            "splice_jumps": qc.n_splice_jumps,
            "emg_masked_pct": qc.emg_masked_pct,
            "extreme_amp_pct": qc.extreme_amp_pct,
            "median_emg_brain_ratio": qc.median_emg_brain_ratio,
            "alpha_median_uv2": qc.alpha_uv2,
            "hf_above45_uv2": qc.hf_above45_uv2,
            "ica_excluded_ics": ",".join(map(str, pinfo.get("ica_excluded", []))) if pinfo.get("ica_run") else "Skipped(Legacy/QC)",
            "final_clean_sec": pinfo.get("final_clean_duration_sec", qc.usable_clean_sec),
            "faa_lnF4_lnF3": pinfo.get("frontal_alpha_asymmetry_f4_f3", np.nan),
            "emg_burst_timestamps": emg_ts or "None",
            "amp_burst_timestamps": amp_ts or "None",
            "qc_reasons_zh": " | ".join(qc.reasons_zh),
            "recommended_action_zh": " | ".join(qc.actions_zh),
            "dashboard_png": str(dash_png.relative_to(batch_report_dir)),
            "audit_log": str(subj_log.relative_to(batch_report_dir)),
        })

    csv_path = batch_report_dir / "qc_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    md_path = batch_report_dir / "MANUAL_REVIEW_CHECKLIST.md"
    n_pass = sum(1 for q, _, _, _ in records if q.status == "PASS")
    n_rev = sum(1 for q, _, _, _ in records if q.status == "MANUAL_REVIEW")
    n_rej = sum(1 for q, _, _, _ in records if q.status == "REJECT_OR_HEAVY_CLEAN")

    md_lines = [
        f"# EEG 自动化质检与人工筛查清单 — 批次：`{batch_name}`",
        "",
        f"- **数据批次文件夹**: `{batch_name}` （共 `{len(records)}` 个数据集）",
        f"- **🟢 自动通过 (`PASS`)**: `{n_pass}` 个",
        f"- **🟡 需人工复核筛查 (`MANUAL_REVIEW`)**: `{n_rev}` 个",
        f"- **🔴 严重污染/建议重点筛查或剔除 (`REJECT_OR_HEAVY_CLEAN`)**: `{n_rej}` 个",
        "",
        f"> **交互式波形复核命令**：运行 `bash run_eeg_pipeline.sh --review`（或指定 `--batch \"{batch_name}\"`）即可打开类 EEGLAB 滚动波形窗口！",
        "",
        "---",
        "",
        "## 一、 总体质检分流汇总表",
        "",
        "| 状态 | 文件名 | 所属项目 | 数据阶段 | 有效秩(Rank) | 异常/预警导联 | 肌电遮盖占比 | 拼接跳变 | 干净可用时长 |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]

    badge_map = {
        "PASS": "🟢 PASS",
        "MANUAL_REVIEW": "🟡 需人工复核",
        "REJECT_OR_HEAVY_CLEAN": "🔴 严重警示",
    }
    for qc, pinfo, _, _ in records:
        ch_flag = ", ".join(qc.bad_channels + [f"{c}(警)" for c in qc.warn_channels]) or "无"
        clean_s = pinfo.get("final_clean_duration_sec", qc.usable_clean_sec)
        md_lines.append(
            f"| {badge_map.get(qc.status, qc.status)} | `{qc.filename}` | {qc.project_name_zh} | "
            f"`{qc.input_stage}` | `{qc.effective_rank}/{qc.expected_full_rank}` | {ch_flag} | "
            f"`{qc.emg_masked_pct:.1f}%` | `{qc.n_splice_jumps}` | `{clean_s:.1f}s / {qc.duration_sec:.0f}s` |"
        )

    md_lines.extend(["", "---", "", "## 二、 逐文件详细诊断与人工筛查定位指南", ""])

    for qc, pinfo, dash_png, subj_log in records:
        md_lines.append(f"### {badge_map.get(qc.status, qc.status)} — `{qc.filename}`")
        md_lines.append(f"- **所属项目**: {qc.project_name_zh} (`sfreq={qc.sfreq:.0f}Hz`, `时长={qc.duration_sec:.1f}s`, `在线参考={qc.online_ref}`)")
        md_lines.append(f"- **单被试审计 Log**: `{subj_log.relative_to(batch_report_dir)}` | **质检看板图**: `{dash_png.relative_to(batch_report_dir)}`")
        md_lines.append("- **核心诊断结论**:")
        for r in qc.reasons_zh:
            md_lines.append(f"  - {r}")
        for note in qc.legacy_notes_zh:
            md_lines.append(f"  - 💡 *{note}*")
        if qc.bad_channels:
            md_lines.append("- **自动标记坏导 (建议核实后插值)**:")
            for bch, breason in qc.bad_channel_reasons.items():
                md_lines.append(f"  - `{bch}`: {breason}")
        if qc.warn_channels:
            md_lines.append("- **预警关注导联 (请人工浏览确认)**:")
            for wch, wreason in qc.warn_channel_reasons.items():
                md_lines.append(f"  - `{wch}`: {wreason}")
        if qc.flagged_segments:
            md_lines.append("- **需人工核查的具体时间窗定位 (秒)**:")
            for seg in qc.flagged_segments[:15]:
                end_s = seg.onset_sec + seg.duration_sec
                ch_s = ", ".join(seg.channels) if seg.channels else "多导联"
                md_lines.append(
                    f"  - **`{seg.onset_sec:.1f}s – {end_s:.1f}s`** [`{seg.label}`] (涉及 `{ch_s}`): {seg.detail_zh}"
                )
        md_lines.append("- **给协作者的人工操作建议**:")
        for act in qc.actions_zh:
            md_lines.append(f"  - 👉 **{act}**")
        md_lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    html_path = batch_report_dir / "QC_OVERVIEW_REPORT.html"
    cards_html = []
    for qc, pinfo, dash_png, subj_log in records:
        rel_img = quote(str(dash_png.relative_to(batch_report_dir)))
        rel_log = quote(str(subj_log.relative_to(batch_report_dir)))
        color_hex = {"PASS": "#16a34a", "MANUAL_REVIEW": "#d97706", "REJECT_OR_HEAVY_CLEAN": "#dc2626"}.get(qc.status, "#334155")
        reasons_li = "".join(f"<li>{r}</li>" for r in qc.reasons_zh)
        notes_li = "".join(f"<li style='color:#1d4ed8;'>💡 {n}</li>" for n in qc.legacy_notes_zh)
        actions_li = "".join(f"<li><strong>{a}</strong></li>" for a in qc.actions_zh)
        segs_li = "".join(
            f"<li><code>{s.onset_sec:.1f}s - {s.onset_sec+s.duration_sec:.1f}s</code> "
            f"[<b>{s.label}</b> | {', '.join(s.channels)}]: {s.detail_zh}</li>"
            for s in qc.flagged_segments[:10]
        )
        segs_block = f"<h4>⏱️ 重点时间窗定位 (秒):</h4><ul>{segs_li}</ul>" if segs_li else ""
        cards_html.append(f"""
        <div style="border:2px solid {color_hex}; border-radius:10px; padding:18px; margin-bottom:26px; background:#ffffff; box-shadow:0 2px 6px rgba(0,0,0,0.05);">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <h2 style="margin:0; color:{color_hex};">{badge_map.get(qc.status, qc.status)} — {qc.filename}</h2>
            <a href="{rel_log}" target="_blank" style="background:#0f172a; color:#fff; text-decoration:none; padding:6px 12px; border-radius:6px; font-size:13px;">📄 查看六步审计 Log</a>
          </div>
          <p style="color:#475569; font-size:14px;">
            <b>所属项目:</b> {qc.project_name_zh} &nbsp;|&nbsp;
            <b>输入状态:</b> <code>{qc.input_stage}</code> &nbsp;|&nbsp;
            <b>有效秩 Rank:</b> <code>{qc.effective_rank}/{qc.expected_full_rank}</code> &nbsp;|&nbsp;
            <b>肌电遮盖占比:</b> <code>{qc.emg_masked_pct:.1f}%</code> &nbsp;|&nbsp;
            <b>干净可用时长:</b> <code>{pinfo.get('final_clean_duration_sec', qc.usable_clean_sec):.1f}s / {qc.duration_sec:.1f}s</code>
          </p>
          <h4>🔍 质检诊断结论:</h4>
          <ul>{reasons_li}{notes_li}</ul>
          {segs_block}
          <h4>🛠️ 人工复核操作建议:</h4>
          <ul>{actions_li}</ul>
          <div style="margin-top:12px;">
            <img src="{rel_img}" style="max-width:100%; border:1px solid #e2e8f0; border-radius:6px;" alt="QC Dashboard"/>
          </div>
        </div>
        """)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>批次 [{batch_name}] — rsEEG 标准化质检总览报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f1f5f9; color:#1e293b; max-width:1280px; margin:0 auto; padding:24px; line-height:1.6; }}
    code {{ background:#e2e8f0; padding:2px 6px; border-radius:4px; font-size:13px; }}
    .summary-bar {{ display:flex; gap:16px; margin-bottom:24px; }}
    .stat-box {{ flex:1; background:#fff; padding:16px; border-radius:8px; text-align:center; box-shadow:0 1px 4px rgba(0,0,0,0.06); }}
  </style>
</head>
<body>
  <div style="margin-bottom:12px;"><a href="../INDEX_ALL_BATCHES.html" style="color:#2563eb; text-decoration:none; font-weight:600;">← 返回全部批次报告总导航中心</a></div>
  <h1>🧠 批次 <code>{batch_name}</code> — rsEEG 标准化质检与预处理报告</h1>
  <div class="summary-bar">
    <div class="stat-box"><h3>本批次数据集</h3><div style="font-size:28px;font-weight:bold;">{len(records)}</div></div>
    <div class="stat-box" style="border-bottom:4px solid #16a34a;"><h3>🟢 自动通过 (PASS)</h3><div style="font-size:28px;font-weight:bold;color:#16a34a;">{n_pass}</div></div>
    <div class="stat-box" style="border-bottom:4px solid #d97706;"><h3>🟡 需人工复核</h3><div style="font-size:28px;font-weight:bold;color:#d97706;">{n_rev}</div></div>
    <div class="stat-box" style="border-bottom:4px solid #dc2626;"><h3>🔴 严重污染警示</h3><div style="font-size:28px;font-weight:bold;color:#dc2626;">{n_rej}</div></div>
  </div>
  {''.join(cards_html)}
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

    return csv_path, md_path, html_path


def update_global_reports_portal(report_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Scan all `reports/<batch>/qc_summary.csv` on disk to build:
      1. `reports/qc_summary_all_batches.csv`
      2. `reports/INDEX_ALL_BATCHES.html` (Global clickable portal across all batches)
    """
    dfs: List[pd.DataFrame] = []
    batch_rows_html: List[str] = []

    for sub in sorted(report_root.iterdir()):
        if not sub.is_dir() or sub.name == "manual_decisions" or sub.name.startswith("."):
            continue
        csv_f = sub / "qc_summary.csv"
        if not csv_f.exists():
            continue
        try:
            bdf = pd.read_csv(csv_f)
        except Exception:
            continue
        dfs.append(bdf)
        n_tot = len(bdf)
        n_p = int((bdf["triage_status"] == "PASS").sum())
        n_m = int((bdf["triage_status"] == "MANUAL_REVIEW").sum())
        n_r = int((bdf["triage_status"] == "REJECT_OR_HEAVY_CLEAN").sum())
        projs = ", ".join(sorted(set(bdf["project"].astype(str))))
        rel_html = quote(f"{sub.name}/QC_OVERVIEW_REPORT.html")
        rel_log = quote(f"{sub.name}/logs/latest_run.log")
        feat_html_file = sub / "features" / "FEATURE_ANALYSIS_REPORT.html"
        feat_btn = ""
        if feat_html_file.exists():
            rel_feat = quote(f"{sub.name}/features/FEATURE_ANALYSIS_REPORT.html")
            feat_btn = f'<a href="{rel_feat}" style="background:#0d9488; color:#fff; padding:6px 12px; border-radius:6px; text-decoration:none; margin-right:6px;">📊 特征与脑网络</a>'

        batch_rows_html.append(f"""
        <tr>
          <td style="padding:12px; font-weight:bold;">📁 {sub.name}</td>
          <td style="padding:12px;">{projs}</td>
          <td style="padding:12px; text-align:center;">{n_tot}</td>
          <td style="padding:12px; text-align:center; color:#16a34a; font-weight:bold;">{n_p}</td>
          <td style="padding:12px; text-align:center; color:#d97706; font-weight:bold;">{n_m}</td>
          <td style="padding:12px; text-align:center; color:#dc2626; font-weight:bold;">{n_r}</td>
          <td style="padding:12px; text-align:center;">
            <a href="{rel_html}" style="background:#2563eb; color:#fff; padding:6px 12px; border-radius:6px; text-decoration:none; margin-right:6px;">🔍 QC报告</a>
            {feat_btn}
            <a href="{rel_log}" style="background:#475569; color:#fff; padding:6px 10px; border-radius:6px; text-decoration:none;">运行Log</a>
          </td>
        </tr>
        """)

    if not dfs:
        return None, None

    all_df = pd.concat(dfs, ignore_index=True)
    master_csv = report_root / "qc_summary_all_batches.csv"
    all_df.to_csv(master_csv, index=False, encoding="utf-8-sig")

    index_html = report_root / "INDEX_ALL_BATCHES.html"
    portal_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8"/>
  <title>EEG 质检报告总导航中心 (All Batches)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background:#f8fafc; color:#0f172a; max-width:1180px; margin:0 auto; padding:32px; }}
    table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:10px; overflow:hidden; box-shadow:0 2px 8px rgba(0,0,0,0.06); }}
    th {{ background:#1e293b; color:#fff; padding:14px 12px; text-align:left; }}
    tr:nth-child(even) {{ background:#f1f5f9; }}
  </style>
</head>
<body>
  <h1>🧠 双项目脑电 (rsEEG) 质检、频谱解耦与脑网络报告总导航中心</h1>
  <p style="color:#475569;">每个丢入 <code>data/</code> 的文件夹均已自动生成独立报告仓。全批次汇总表：<code>qc_summary_all_batches.csv</code> | 深度特征宽表：<code>features_wide_all_batches.csv</code></p>
  <table>
    <thead>
      <tr>
        <th>数据批次文件夹</th>
        <th>识别项目类型</th>
        <th style="text-align:center;">总文件数</th>
        <th style="text-align:center;">🟢 PASS</th>
        <th style="text-align:center;">🟡 需人工复核</th>
        <th style="text-align:center;">🔴 严重警示</th>
        <th style="text-align:center;">快捷入口</th>
      </tr>
    </thead>
    <tbody>
      {''.join(batch_rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    with open(index_html, "w", encoding="utf-8") as f:
        f.write(portal_doc)

    return master_csv, index_html


def main() -> int:
    parser = argparse.ArgumentParser(
        description="双项目 rsEEG (64导正念戒烟 / 16导正念减压) 标准化 QC 与 MNE 预处理流水线"
    )
    parser.add_argument("--input-dir", type=str, default="", help="指定输入目录 (默认自动扫描 ./data 投递区)")
    parser.add_argument("--batch", type=str, default="", help="仅运行 ./data 下指定名称的子文件夹批次")
    parser.add_argument("--report-dir", type=str, default="", help="指定轻量报告与Log输出目录 (默认 ./reports)")
    parser.add_argument("--preproc-dir", type=str, default="", help="指定清洗后脑电数据输出目录 (默认 ./preprocessed)")
    parser.add_argument(
        "--project",
        type=str,
        default="auto",
        choices=["auto", "smoking64", "mbsr16"],
        help="项目配置: auto(按导联数自动分流64导与16导), smoking64, mbsr16",
    )
    parser.add_argument("--qc-only", action="store_true", help="仅执行快速数据扫描与QC质检，不导出预处理后文件")
    parser.add_argument(
        "--force-full-preproc",
        action="store_true",
        help="对已经过旧版EEGLAB处理的文件强制重跑完整ICA与插值（默认智能和谐化以避免二次秩亏损）",
    )
    args = parser.parse_args()

    default_data_root = PROJECT_ROOT / "data"
    custom_input = bool(args.input_dir)
    custom_report = bool(args.report_dir)

    input_dir = Path(args.input_dir).resolve() if custom_input else default_data_root
    report_root = Path(args.report_dir).resolve() if custom_report else (PROJECT_ROOT / "reports")
    preproc_root = Path(args.preproc_dir).resolve() if args.preproc_dir else (PROJECT_ROOT / "preprocessed")

    report_root.mkdir(parents=True, exist_ok=True)
    preproc_root.mkdir(parents=True, exist_ok=True)
    sidecar_dir = report_root / "manual_decisions"
    sidecar_dir.mkdir(parents=True, exist_ok=True)

    # Auto-ingest folders accidentally dropped into PROJECT_ROOT when running default data/ mode
    moved_msgs: List[str] = []
    if not custom_input:
        moved_msgs = auto_ingest_root_drops(PROJECT_ROOT, default_data_root)
        for msg in moved_msgs:
            print(f"📦 [自动归整] 检测到根目录新投递数据，已移入标准投递区: {msg}")

    batches = discover_batches(input_dir, batch_filter=args.batch)
    if not batches:
        print(f"[提示] 在目录 {input_dir} 中未找到匹配的脑电数据文件夹或文件 ({SUPPORTED_EXTENSIONS})。")
        print("👉 请将待处理的脑电文件夹直接拖入 `data/` 目录后再运行！")
        return 1

    t_global_start = time.time()
    last_html_report: Optional[Path] = None

    for b_idx, (batch_name, eeg_files) in enumerate(batches, 1):
        batch_report_dir = report_root / batch_name
        batch_dash_dir = batch_report_dir / "dashboards"
        batch_log_dir = batch_report_dir / "logs"
        batch_preproc_dir = preproc_root / batch_name

        logger, run_log_path, latest_log_path = setup_batch_logger(batch_log_dir, batch_name)
        t_batch_start = time.time()

        logger.info("=" * 88)
        logger.info(f"🧠 批次 [{b_idx}/{len(batches)}]: {batch_name} | 共发现 {len(eeg_files)} 个脑电数据集")
        logger.info(f"📊 报告与Log输出仓: {batch_report_dir}")
        logger.info(f"💾 预处理数据输出仓: {batch_preproc_dir}")
        logger.info("=" * 88)

        records: List[Tuple[QCMetrics, Dict[str, Any], Path, Path]] = []
        batch_source_dir = (input_dir / batch_name) if (input_dir / batch_name).is_dir() else input_dir
        used_stems: set = set()

        for idx, fpath in enumerate(eeg_files, 1):
            t0 = time.time()
            stem = resolve_rs_recording_stem(fpath, batch_source_dir, used_stems=used_stems)
            rel_label = str(fpath.relative_to(batch_source_dir)) if fpath.is_relative_to(batch_source_dir) else fpath.name
            logger.info(f"\n  [{idx}/{len(eeg_files)}] 正在扫描与质检: {rel_label} (ID: {stem}) ...")

            try:
                raw, meta = load_eeg_any_format(str(fpath))
            except Exception as exc:
                logger.error(f"      ❌ [读取失败] {fpath.name}: {exc}")
                continue

            # Smart routing guard: skip un-sliced ~45min Oddball ERP .bdf files in rsEEG pipeline
            stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
            if len(stim_picks) > 0 and (raw.n_times / raw.info["sfreq"]) > 600.0:
                try:
                    ev_chk = mne.find_events(raw, shortest_event=1, uint_cast=True, verbose="ERROR")
                    if len(ev_chk) > 0:
                        ev_codes = ev_chk[:, 2] & 0xFF if np.any(ev_chk[:, 2] > 255) else ev_chk[:, 2]
                        if int(np.sum(np.isin(ev_codes, [49, 50]))) >= 50:
                            logger.info(
                                f"      ℹ️ [智能分流保护] {fpath.name} 为含 Oddball 任务刺激(49/50)的完整会话原件，"
                                f"rsEEG 管线自动跳过（请使用 `bash run_erp_pipeline.sh --with-rseeg` 一鱼两吃切出 rs1/mt/rs2）！"
                            )
                            continue
                except Exception:
                    pass

            n_eeg = len(mne.pick_types(raw.info, eeg=True, exclude=[]))
            profile = detect_project_profile(n_eeg, forced_project=args.project)
            proj_preproc_dir = batch_preproc_dir / profile.output_subdir

            qc = evaluate_raw_qc(raw, str(fpath), profile, meta=meta)
            if stem != fpath.stem:
                qc.filename = f"{stem}{fpath.suffix}"
            manual = load_manual_sidecar(sidecar_dir, stem) or load_manual_sidecar(sidecar_dir, fpath.stem)
            if manual.get("subject_decision") == "REJECT":
                qc.status = "REJECT_OR_HEAVY_CLEAN"
                qc.reasons_zh.insert(0, "[人工复核已标记剔除该被试]")

            if args.qc_only:
                raw_after = raw.copy()
                pinfo: Dict[str, Any] = {
                    "mode_executed": "QC_ONLY",
                    "final_clean_duration_sec": qc.usable_clean_sec,
                    "saved_fif_path": "Skipped (--qc-only)",
                }
            else:
                raw_after, pinfo = run_standardized_preprocessing(
                    raw_orig=raw,
                    qc=qc,
                    profile=profile,
                    manual=manual,
                    preproc_out_dir=proj_preproc_dir,
                    stem=stem,
                    force_full_preproc=args.force_full_preproc,
                )

            dash_png = batch_dash_dir / f"{stem}_qc_dashboard.png"
            plot_qc_dashboard(raw, raw_after, qc, pinfo, dash_png)
            elapsed_f = time.time() - t0
            subj_log_path, _ = write_subject_audit_log(
                qc=qc,
                meta=meta,
                profile=profile,
                pinfo=pinfo,
                manual=manual,
                elapsed_sec=elapsed_f,
                log_dir=batch_log_dir,
                batch_name=batch_name,
                stem=stem,
            )
            records.append((qc, pinfo, dash_png, subj_log_path))

            icon = {"PASS": "🟢 [PASS]", "MANUAL_REVIEW": "🟡 [需人工复核]", "REJECT_OR_HEAVY_CLEAN": "🔴 [严重污染警示]"}[qc.status]
            logger.info(f"      ├── 归属项目: {profile.project_name_zh} | 状态: {qc.input_stage} | 耗时: {elapsed_f:.1f}s")
            logger.info(f"      ├── 质检结论: {icon} | 有效秩 Rank={qc.effective_rank}/{qc.expected_full_rank} | 肌电遮盖={qc.emg_masked_pct:.1f}%")
            if pinfo.get("ica_run"):
                logger.info(
                    f"      ├── ICA 去伪迹: 拟合 {pinfo['ica_n_components']} 成分 -> 自动剔除 {pinfo['ica_excluded']} "
                    f"(分类: {pinfo['ica_labels_summary']})"
                )
            for r in qc.reasons_zh:
                logger.info(f"      ├── 诊断详情: {r}")
            logger.info(f"      └── 报告与审计Log: {subj_log_path.relative_to(batch_report_dir)}")

        if not records:
            logger.info(f"\nℹ️ 批次 [{batch_name}] 无待处理的纯静息态文件（已跳过全流程任务 .bdf 原件）。\n")
            for h in logger.handlers:
                h.flush()
            shutil.copyfile(run_log_path, latest_log_path)
            continue

        csv_p, md_p, html_p = generate_batch_reports(batch_name, records, batch_report_dir)
        last_html_report = html_p
        b_elapsed = time.time() - t_batch_start
        logger.info(f"\n✅ 批次 [{batch_name}] 处理完毕 (耗时 {b_elapsed:.1f}s) -> 报告已存入: {html_p}\n")

        for h in logger.handlers:
            h.flush()
        shutil.copyfile(run_log_path, latest_log_path)

    # Update global portal across all batches in report_root
    master_csv, portal_html = update_global_reports_portal(report_root)
    if portal_html is None:
        portal_html = last_html_report

    tot_sec = time.time() - t_global_start
    print("=" * 88)
    print(f"🎉 全部批次处理完成！(总耗时 {tot_sec:.1f}s)")
    if portal_html:
        print(f"  🌟 全局批次报告总导航页 (浏览器双击打开): {portal_html}")
    if master_csv:
        print(f"  📊 跨批次全量 QC 汇总表 (Excel/CSV):     {master_csv}")
    print(f"  📁 各批次独立轻量报告仓位于:              {report_root}/<批次文件夹名>/")
    print(f"  💾 各批次清洗后脑电数据位于:              {preproc_root}/<批次文件夹名>/")
    print("  👉 若存在 🟡/🔴 警示数据，请运行 `bash run_eeg_pipeline.sh --review` 启动交互式人工筛查！")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
