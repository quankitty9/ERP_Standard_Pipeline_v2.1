"""
Quantitative EEG Quality Control (QC) & Forensic Diagnostic Engine
==================================================================
Detects:
  1. Severe EMG contamination & cortical EEG masking (肌电污染遮盖脑电)
  2. Physiological Mindfulness Alpha protection (防止正念高幅值 Alpha 被误判为伪迹)
  3. Flat, attenuated/ref-bridged, noisy, low-correlation, and gel-bridged channels
  4. Unmarked epoch-concatenation splice jumps (旧版 EEGLAB pop_rejepoch 拼接断层)
  5. Rank deficiency / double-interpolation ghost channels & filter inconsistencies
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.signal as signal
import pymatreader
import mne

from config_profiles import ProjectProfile


@dataclass
class FlaggedSegment:
    onset_sec: float
    duration_sec: float
    label: str                  # e.g. "BAD_EMG_MASKING", "BAD_EXTREME_AMP", "BAD_SPLICE"
    severity: str               # "HIGH" or "MODERATE"
    channels: List[str]
    detail_zh: str


@dataclass
class QCMetrics:
    filename: str
    filepath: str
    project_id: str
    project_name_zh: str
    input_stage: str            # "RAW", "SPLICED_CON_UNFILTERED", "LEGACY_PREPROCESSED"

    # Basic dimensions
    n_channels: int
    sfreq: float
    duration_sec: float
    online_ref: str
    has_montage_coords: bool
    effective_rank: int
    expected_full_rank: int
    rank_deficit: int

    # Channel diagnostics
    bad_channels: List[str] = field(default_factory=list)
    bad_channel_reasons: Dict[str, str] = field(default_factory=dict)
    warn_channels: List[str] = field(default_factory=list)
    warn_channel_reasons: Dict[str, str] = field(default_factory=dict)
    alpha_protected_channels: List[str] = field(default_factory=list)
    bridged_pairs: List[Tuple[str, str, float]] = field(default_factory=list)

    # Spectral summary (median across channels, uV^2)
    drift_sub1_uv2: float = 0.0
    delta_uv2: float = 0.0
    theta_uv2: float = 0.0
    alpha_uv2: float = 0.0
    beta_uv2: float = 0.0
    emg_20_45_uv2: float = 0.0
    hf_above45_uv2: float = 0.0
    line_50hz_uv2: float = 0.0
    median_emg_brain_ratio: float = 0.0
    max_emg_brain_ratio: float = 0.0
    eff_passband_hz: Tuple[float, float] = (0.0, 0.0)

    # Time-segment & discontinuity diagnostics
    n_splice_jumps: int = 0
    max_splice_jump_uv: float = 0.0
    emg_masked_pct: float = 0.0
    extreme_amp_pct: float = 0.0
    total_bad_seg_pct: float = 0.0
    usable_clean_sec: float = 0.0
    flagged_segments: List[FlaggedSegment] = field(default_factory=list)

    # Per-channel arrays for plotting
    ch_names: List[str] = field(default_factory=list)
    ch_std_uv: List[float] = field(default_factory=list)
    ch_emg_ratio: List[float] = field(default_factory=list)
    ch_alpha_frac: List[float] = field(default_factory=list)
    ch_max_corr: List[float] = field(default_factory=list)
    win_times_sec: List[float] = field(default_factory=list)
    win_emg_mask_frac: List[float] = field(default_factory=list)
    win_p95_ptp_uv: List[float] = field(default_factory=list)

    # Final Triage Decision
    status: str = "PASS"        # "PASS", "MANUAL_REVIEW", "REJECT_OR_HEAVY_CLEAN"
    reasons_zh: List[str] = field(default_factory=list)
    actions_zh: List[str] = field(default_factory=list)
    legacy_notes_zh: List[str] = field(default_factory=list)


def load_eeg_any_format(filepath: str) -> Tuple[mne.io.BaseRaw, Dict[str, Any]]:
    """Load EEG file (.set, .fif, .vhdr, .edf, .bdf, .cnt) + inspect EEGLAB struct metadata."""
    ext = os.path.splitext(filepath)[1].lower()
    meta: Dict[str, Any] = {
        "ref": "unknown",
        "history": "",
        "etc_keys": [],
        "clean_rawdata_log": None,
        "has_legacy_ica": False,
        "setname": "",
    }

    if ext == ".set":
        try:
            mat = pymatreader.read_mat(filepath, ignore_fields=["data", "icaact"])
            eeg = mat.get("EEG", mat)
            meta["ref"] = str(eeg.get("ref", "unknown"))
            meta["setname"] = str(eeg.get("setname", ""))
            etc = eeg.get("etc", {})
            if isinstance(etc, dict):
                meta["etc_keys"] = list(etc.keys())
                meta["clean_rawdata_log"] = etc.get("clean_rawdata_log", None)
            icaw = eeg.get("icaweights", None)
            meta["has_legacy_ica"] = icaw is not None and np.size(icaw) > 0
            hist = eeg.get("history", "")
            if isinstance(hist, (list, np.ndarray)):
                hist = "\n".join(str(x) for x in hist)
            meta["history"] = str(hist)
        except Exception:
            pass
        raw = mne.io.read_raw_eeglab(filepath, preload=True, verbose="ERROR")
    elif ext == ".fif":
        raw = mne.io.read_raw_fif(filepath, preload=True, verbose="ERROR")
    elif ext == ".vhdr":
        raw = mne.io.read_raw_brainvision(filepath, preload=True, verbose="ERROR")
    elif ext == ".edf":
        raw = mne.io.read_raw_edf(filepath, preload=True, verbose="ERROR")
    elif ext == ".bdf":
        raw = mne.io.read_raw_bdf(filepath, preload=True, verbose="ERROR")
    elif ext == ".cnt":
        raw = mne.io.read_raw_cnt(filepath, preload=True, verbose="ERROR")
    else:
        raise ValueError(f"Unsupported EEG file extension: {ext}")

    # Auto-reclassify non-scalp auxiliary channels (common in raw BioSemi .bdf / Neuroscan .cnt)
    reclassified: Dict[str, str] = {}
    eog_set = {"VEOG", "HEOG", "VEO", "HEO", "EOG", "EOG1", "EOG2", "IO1", "IO2", "SO1", "SO2"}
    ecg_set = {"ECG", "EKG", "ECG1", "ECG2"}
    emg_set = {"EMG", "EMG1", "EMG2", "CHIN"}
    stim_set = {"STATUS", "TRIGGER", "TRIG", "STI 014", "STI014", "DIN1"}
    misc_prefixes = ("EXG", "AUX", "GSR", "RESP", "TEMP", "ERG", "PLET")
    misc_exact = {"M1", "M2", "A1", "A2", "TP9_REF", "TP10_REF", "CB1", "CB2"}

    ch_types_cur = dict(zip(raw.ch_names, raw.get_channel_types()))
    type_updates: Dict[str, str] = {}
    for ch in raw.ch_names:
        if ch_types_cur.get(ch) != "eeg":
            continue
        cu = ch.strip().upper()
        if cu in eog_set or "EOG" in cu:
            type_updates[ch] = "eog"
        elif cu in ecg_set or "ECG" in cu or "EKG" in cu:
            type_updates[ch] = "ecg"
        elif cu in emg_set:
            type_updates[ch] = "emg"
        elif cu in stim_set:
            type_updates[ch] = "stim"
        elif cu in misc_exact or cu.startswith(misc_prefixes):
            type_updates[ch] = "misc"

    if type_updates:
        raw.set_channel_types(type_updates, verbose="ERROR")
        reclassified.update(type_updates)
    meta["reclassified_channels"] = reclassified

    # Ensure standard_1020 coordinates if missing on EEG channels
    eeg_picks_init = mne.pick_types(raw.info, eeg=True, exclude=[])
    valid_pos = sum(
        1 for i in eeg_picks_init
        if not np.all(np.isnan(raw.info["chs"][i]["loc"][:3]))
        and np.linalg.norm(raw.info["chs"][i]["loc"][:3]) > 0
    )
    if valid_pos < len(eeg_picks_init):
        montage = mne.channels.make_standard_montage("standard_1020")
        raw.set_montage(montage, match_case=False, on_missing="ignore")

    return raw, meta


def _merge_overlapping_windows(
    raw_flags: List[Tuple[float, float, str, str, List[str], str]]
) -> List[FlaggedSegment]:
    """Merge adjacent/overlapping sliding-window alerts of the same label."""
    if not raw_flags:
        return []
    by_label: Dict[str, List[Tuple[float, float, str, List[str], str]]] = {}
    for onset, end, label, sev, chs, detail in raw_flags:
        by_label.setdefault(label, []).append((onset, end, sev, chs, detail))

    merged: List[FlaggedSegment] = []
    for label, items in by_label.items():
        items.sort(key=lambda x: x[0])
        cur_on, cur_end, cur_sev, cur_chs, cur_det = items[0]
        ch_set = set(cur_chs)
        for nxt_on, nxt_end, nxt_sev, nxt_chs, nxt_det in items[1:]:
            if nxt_on <= cur_end + 0.5:
                cur_end = max(cur_end, nxt_end)
                if nxt_sev == "HIGH":
                    cur_sev = "HIGH"
                ch_set.update(nxt_chs)
            else:
                ch_list = sorted(ch_set)[:8]
                merged.append(FlaggedSegment(
                    onset_sec=round(cur_on, 2),
                    duration_sec=round(cur_end - cur_on, 2),
                    label=label,
                    severity=cur_sev,
                    channels=ch_list,
                    detail_zh=cur_det,
                ))
                cur_on, cur_end, cur_sev, cur_chs, cur_det = nxt_on, nxt_end, nxt_sev, nxt_chs, nxt_det
                ch_set = set(nxt_chs)
        merged.append(FlaggedSegment(
            onset_sec=round(cur_on, 2),
            duration_sec=round(cur_end - cur_on, 2),
            label=label,
            severity=cur_sev,
            channels=sorted(ch_set)[:8],
            detail_zh=cur_det,
        ))
    merged.sort(key=lambda s: s.onset_sec)
    return merged


def evaluate_raw_qc(
    raw: mne.io.BaseRaw,
    filepath: str,
    profile: ProjectProfile,
    meta: Optional[Dict[str, Any]] = None,
) -> QCMetrics:
    """Run full quantitative QC, EMG-masking detection, and forensic audit on a Raw object."""
    meta = meta or {}
    fname = os.path.basename(filepath)
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    ch_names = [raw.ch_names[i] for i in eeg_picks]
    n_chan = len(ch_names)
    sfreq = float(raw.info["sfreq"])
    dur_sec = float(raw.n_times / sfreq)
    online_ref = str(meta.get("ref", "unknown"))

    valid_pos = sum(
        1 for i in eeg_picks
        if not np.all(np.isnan(raw.info["chs"][i]["loc"][:3]))
        and np.linalg.norm(raw.info["chs"][i]["loc"][:3]) > 0
    )
    has_coords = valid_pos == n_chan

    data_uv = raw.get_data(picks=eeg_picks, units="uV")
    dc_means = np.mean(data_uv, axis=1, keepdims=True)
    meta["max_dc_offset_uv"] = round(float(np.max(np.abs(dc_means))), 2)
    data_centered = data_uv - dc_means

    # 1. Spectral computation (Welch PSD) & High-pass 0.5Hz baseline removal
    nperseg = min(int(sfreq * 4.0), data_centered.shape[1])
    freqs, psd = signal.welch(data_centered, fs=sfreq, nperseg=nperseg)
    nyq = sfreq / 2.0

    sos_hp = signal.butter(4, 0.5, btype="highpass", fs=sfreq, output="sos")
    data_hp = signal.sosfiltfilt(sos_hp, data_centered, axis=1)
    # Remove 50/100 Hz powerline hum AND BioSemi unreferenced CMS/DRL common-mode voltage from data_hp
    # (note: raw 50Hz power `p_line50` is still measured from unfiltered `psd` above!)
    for f_notch in profile.notch_freqs:
        if f_notch < nyq - 2.0:
            sos_bs = signal.butter(2, [f_notch - 1.5, f_notch + 1.5], btype="bandstop", fs=sfreq, output="sos")
            data_hp = signal.sosfiltfilt(sos_bs, data_hp, axis=1)
    if os.path.splitext(fname)[1].lower() in (".bdf", ".fif") and online_ref.lower() not in ("average", "averef", "cz") and n_chan >= 16:
        # Subtract robust median reference across channels to cancel raw BioSemi CMS/DRL common-mode drift
        data_hp = data_hp - np.median(data_hp, axis=0, keepdims=True)
    ch_std = np.std(data_hp, axis=1)

    # Scale-invariant numerical rank on non-flat channels (immune to huge BioSemi DC or 1 noisy lead)
    nonflat_idx = np.where(ch_std >= 1e-3)[0]
    if len(nonflat_idx) >= 2:
        c_nf = np.corrcoef(data_hp[nonflat_idx])
        eigvals = np.linalg.eigvalsh(np.nan_to_num(c_nf, nan=0.0))
        eff_rank = int(np.sum(eigvals > 1e-5 * max(float(np.max(eigvals)), 1e-12)))
    else:
        eff_rank = len(nonflat_idx)

    is_avg_ref = online_ref.lower() in ("average", "averef") or bool(raw.info.get("custom_ref_applied"))
    expected_rank = n_chan - (1 if is_avg_ref else 0)
    rank_deficit = max(0, expected_rank - eff_rank)

    # Determine input processing stage
    ext_lower = os.path.splitext(fname)[1].lower()
    fname_lower = fname.lower()
    hist_lower = str(meta.get("history", "")).lower()
    setname_lower = str(meta.get("setname", "")).lower()
    if ext_lower == ".set" and (
        meta.get("has_legacy_ica")
        or meta.get("clean_rawdata_log") is not None
        or "_reref" in fname_lower
        or "_ic_rej" in fname_lower
        or "_asr" in fname_lower
        or "pruned with ica" in setname_lower
    ):
        input_stage = "LEGACY_PREPROCESSED"
    elif "pop_rejepoch" in hist_lower or fname_lower.endswith("_con.set") or "merged datasets" in setname_lower:
        input_stage = "SPLICED_CON_UNFILTERED"
    else:
        input_stage = "RAW"

    def bp_ch(f1: float, f2: float) -> np.ndarray:
        hi = min(f2, nyq - 0.25)
        if hi <= f1:
            return np.zeros(n_chan)
        mask = (freqs >= f1) & (freqs <= hi)
        if not np.any(mask):
            return np.zeros(n_chan)
        return np.trapezoid(psd[:, mask], freqs[mask], axis=1)

    p_sub1 = bp_ch(0.1, 0.8)
    p_delta = bp_ch(1.0, 4.0)
    p_theta = bp_ch(4.0, 8.0)
    p_alpha = bp_ch(8.0, 13.0)
    p_beta = bp_ch(13.0, 30.0)
    p_emg_20_45 = bp_ch(20.0, 45.0)
    p_emg_broad = bp_ch(20.0, min(95.0, nyq - 1.0)) if nyq > 50 else p_emg_20_45
    p_hf_45 = bp_ch(45.0, nyq - 0.5) if nyq > 47 else np.zeros(n_chan)
    p_line50 = bp_ch(48.5, 51.5) if nyq > 52 else np.zeros(n_chan)
    p_brain = bp_ch(1.0, 15.0) + 1e-12
    p_total_1_45 = bp_ch(1.0, 45.0) + 1e-12

    emg_ratio_ch = p_emg_20_45 / p_brain
    alpha_frac_ch = p_alpha / p_total_1_45

    med_psd = np.median(psd, axis=0)
    active_freqs = freqs[med_psd > 1e-3]
    eff_passband = (
        round(float(active_freqs[0]), 2) if len(active_freqs) else 0.0,
        round(float(active_freqs[-1]), 2) if len(active_freqs) else round(nyq, 2),
    )

    # 2. Channel-level QC (using DC-centered & 0.5Hz high-passed signal)
    med_std = float(np.median(ch_std))
    mad_std = float(np.median(np.abs(ch_std - med_std)) * 1.4826) + 1e-9
    robust_z = (ch_std - med_std) / mad_std

    corr_mat = np.corrcoef(data_hp)
    np.fill_diagonal(corr_mat, np.nan)
    max_abs_corr = np.nanmax(np.abs(corr_mat), axis=1)

    bad_chs: List[str] = []
    bad_reasons: Dict[str, str] = {}
    warn_chs: List[str] = []
    warn_reasons: Dict[str, str] = {}
    alpha_protected: List[str] = []

    emg_hi_cut = min(45.0, nyq - 1.0)
    sos_emg = signal.butter(4, [20.0, emg_hi_cut], btype="bandpass", fs=sfreq, output="sos")
    data_emg_band = signal.sosfiltfilt(sos_emg, data_hp, axis=1)
    ch_emg_rms = np.std(data_emg_band, axis=1)

    for i, ch in enumerate(ch_names):
        is_alpha_dom = alpha_frac_ch[i] >= profile.alpha_protect_frac
        if is_alpha_dom and ch_std[i] > med_std * 1.5:
            alpha_protected.append(ch)

        if ch_std[i] < profile.flat_std_uv:
            bad_chs.append(ch)
            bad_reasons[ch] = f"通道平坦/断路 (STD={ch_std[i]:.2f}µV)"
        elif ch_std[i] < med_std * profile.attenuated_ratio_median and max_abs_corr[i] < profile.min_neighbor_corr:
            bad_chs.append(ch)
            bad_reasons[ch] = (
                f"信号异常衰减/疑似与参考电极桥接 (STD={ch_std[i]:.2f}µV vs 中位{med_std:.1f}µV, "
                f"最高邻近相关={max_abs_corr[i]:.2f})"
            )
        elif max_abs_corr[i] < 0.25:
            bad_chs.append(ch)
            bad_reasons[ch] = f"与全脑通道极低相关 (max|r|={max_abs_corr[i]:.2f})"
        elif emg_ratio_ch[i] > profile.ch_emg_ratio_bad and ch_emg_rms[i] > 4.0:
            bad_chs.append(ch)
            bad_reasons[ch] = f"持续性严重肌电污染通道 (EMG/Brain比={emg_ratio_ch[i]:.2f}, HF_RMS={ch_emg_rms[i]:.1f}µV)"
        elif robust_z[i] > profile.noisy_robust_z and ch_std[i] > 30.0 and not is_alpha_dom:
            bad_chs.append(ch)
            bad_reasons[ch] = f"全时段高幅值噪声异常 (STD={ch_std[i]:.1f}µV, Z={robust_z[i]:.1f})"
        else:
            # Check warning level
            w_notes = []
            if max_abs_corr[i] < profile.min_neighbor_corr:
                w_notes.append(f"邻近相关偏低(r={max_abs_corr[i]:.2f})")
            if emg_ratio_ch[i] >= profile.ch_emg_ratio_warn and ch_emg_rms[i] > 2.8:
                w_notes.append(f"肌电偏高(EMG/Brain={emg_ratio_ch[i]:.2f})")
            if robust_z[i] > 3.5 and not is_alpha_dom:
                w_notes.append(f"幅值偏高(STD={ch_std[i]:.1f}µV, Z={robust_z[i]:.1f})")
            if w_notes:
                warn_chs.append(ch)
                warn_reasons[ch] = "；".join(w_notes)

    bridged_pairs: List[Tuple[str, str, float]] = []
    for i in range(n_chan):
        for j in range(i + 1, n_chan):
            if corr_mat[i, j] > profile.bridge_corr_thresh:
                bridged_pairs.append((ch_names[i], ch_names[j], round(float(corr_mat[i, j]), 4)))

    # 3. Unmarked Epoch-Splice Discontinuity Check
    diffs = np.abs(np.diff(data_uv, axis=1))
    max_ch_diffs = np.max(diffs, axis=0)
    p95_interior = float(np.percentile(max_ch_diffs, 95))
    n_splice_jumps = 0
    max_splice_jump_uv = 0.0
    raw_seg_flags: List[Tuple[float, float, str, str, List[str], str]] = []

    if profile.splice_epoch_sec is not None or input_stage == "SPLICED_CON_UNFILTERED":
        ep_sec = profile.splice_epoch_sec or 2.0
        step_samp = int(round(ep_sec * sfreq))
        b_idx = np.arange(step_samp - 1, diffs.shape[1], step_samp)
        if len(b_idx) > 0:
            jump_thresh = max(25.0, p95_interior * 3.0)
            for idx in b_idx:
                j_val = float(max_ch_diffs[idx])
                if j_val > jump_thresh:
                    n_splice_jumps += 1
                    max_splice_jump_uv = max(max_splice_jump_uv, j_val)
                    t_sec = (idx + 1) / sfreq
                    j_chs = [ch_names[c] for c in range(n_chan) if diffs[c, idx] > jump_thresh]
                    raw_seg_flags.append((
                        max(0.0, t_sec - 0.15),
                        min(dur_sec, t_sec + 0.15),
                        "BAD_SPLICE",
                        "MODERATE",
                        j_chs[:5],
                        f"旧版EEGLAB删段拼接硬跳变 ({j_val:.1f}µV 阶跃)",
                    ))

    # 4. Sliding-Window Time-Resolved EMG Masking & Non-Alpha Artifact Scan
    win_samp = int(round(profile.win_sec * sfreq))
    step_samp = int(round(profile.step_sec * sfreq))
    starts = list(range(0, max(1, data_uv.shape[1] - win_samp + 1), step_samp))
    f_w = np.fft.rfftfreq(win_samp, d=1.0 / sfreq)
    m_brain = (f_w >= 1.0) & (f_w <= 15.0)
    m_alpha = (f_w >= 8.0) & (f_w <= 13.0)
    m_emg = (f_w >= 20.0) & (f_w <= min(45.0, nyq - 1.0))
    hann = np.hanning(win_samp)

    win_times: List[float] = []
    win_emg_fracs: List[float] = []
    win_p95_ptp: List[float] = []

    sample_emg_mask = np.zeros(data_uv.shape[1], dtype=bool)
    sample_amp_mask = np.zeros(data_uv.shape[1], dtype=bool)
    sample_any_bad = np.zeros(data_uv.shape[1], dtype=bool)

    for st in starts:
        en = st + win_samp
        t0 = st / sfreq
        t1 = en / sfreq
        win_times.append(round((t0 + t1) / 2.0, 2))

        seg_hp = data_hp[:, st:en]
        seg_emg = data_emg_band[:, st:en]
        ptp = np.ptp(seg_hp, axis=1)
        emg_rms_w = np.std(seg_emg, axis=1)

        spec = np.abs(np.fft.rfft(seg_hp * hann, axis=1)) ** 2
        pb = np.mean(spec[:, m_brain], axis=1) + 1e-12
        pa = np.mean(spec[:, m_alpha], axis=1)
        pe = np.mean(spec[:, m_emg], axis=1)
        ratio_w = pe / pb
        alpha_share_w = pa / (pb + pe)

        masked_ch_idx = [
            c for c in range(n_chan)
            if ratio_w[c] >= profile.emg_ratio_win_thresh and emg_rms_w[c] >= profile.emg_hf_rms_uv_thresh
        ]
        severe_focal_idx = [
            c for c in range(n_chan)
            if ratio_w[c] >= 0.90 and emg_rms_w[c] >= 4.2
        ]
        mask_frac = len(masked_ch_idx) / max(1, n_chan)
        win_emg_fracs.append(round(float(mask_frac), 4))
        win_p95_ptp.append(round(float(np.percentile(ptp, 95)), 2))

        # Check Widespread or Focal EMG Masking
        if mask_frac >= profile.emg_widespread_ch_frac or len(severe_focal_idx) >= profile.emg_focal_min_chs:
            sample_emg_mask[st:en] = True
            sample_any_bad[st:en] = True
            inv_chs = [ch_names[c] for c in (masked_ch_idx if len(masked_ch_idx) >= len(severe_focal_idx) else severe_focal_idx)]
            sev = "HIGH" if mask_frac >= profile.emg_widespread_ch_frac else "MODERATE"
            kind_str = "全脑广泛肌电遮盖脑电" if sev == "HIGH" else "局部肌电爆发遮盖脑电"
            raw_seg_flags.append((
                t0, t1, "BAD_EMG_MASKING", sev, inv_chs,
                f"{kind_str} (受染通道={len(inv_chs)}个, 最高EMG/Brain比={np.max(ratio_w):.2f})",
            ))

        # Check Non-Alpha Extreme Amplitude Burst (protect pure frontal ocular blinks on pre-ICA data so ICA learns them!)
        ocular_front_set = {"FP1", "FP2", "FPZ", "AF7", "AF8", "AF3", "AF4", "F7", "F8"}
        ext_ch_idx = [
            c for c in range(n_chan)
            if (ptp[c] > profile.extreme_ptp_uv and alpha_share_w[c] < 0.48)
            or (ptp[c] > profile.unconditional_ptp_uv)
        ]
        if ext_ch_idx:
            max_ext_ptp = float(np.max(ptp[ext_ch_idx]))
            only_frontal_blink = (
                input_stage != "LEGACY_PREPROCESSED"
                and max_ext_ptp <= 320.0
                and all(ch_names[c].upper() in ocular_front_set for c in ext_ch_idx)
            )
            if only_frontal_blink:
                meta["n_frontal_blink_wins"] = meta.get("n_frontal_blink_wins", 0) + 1
            else:
                sample_amp_mask[st:en] = True
                sample_any_bad[st:en] = True
                raw_seg_flags.append((
                    t0, t1, "BAD_EXTREME_AMP", "MODERATE",
                    [ch_names[c] for c in ext_ch_idx],
                    f"非Alpha/非单纯眨眼大幅值体动伪迹 (峰峰值={max_ext_ptp:.1f}µV)",
                ))

    # Also mark splice regions in sample_any_bad
    for onset, end, lbl, _, _, _ in raw_seg_flags:
        if lbl == "BAD_SPLICE":
            s0 = max(0, int(onset * sfreq))
            s1 = min(data_uv.shape[1], int(end * sfreq))
            sample_any_bad[s0:s1] = True

    merged_segments = _merge_overlapping_windows(raw_seg_flags)
    emg_masked_pct = round(100.0 * float(np.mean(sample_emg_mask)), 2)
    extreme_amp_pct = round(100.0 * float(np.mean(sample_amp_mask)), 2)
    total_bad_pct = round(100.0 * float(np.mean(sample_any_bad)), 2)
    usable_clean_sec = round(dur_sec * (1.0 - float(np.mean(sample_any_bad))), 2)

    # 5. Traffic-Light Triage & Actionable Prescriptions
    status = "PASS"
    reasons_zh: List[str] = []
    actions_zh: List[str] = []
    legacy_notes_zh: List[str] = []

    def escalate(new_level: str) -> None:
        nonlocal status
        order = {"PASS": 0, "MANUAL_REVIEW": 1, "REJECT_OR_HEAVY_CLEAN": 2}
        if order[new_level] > order[status]:
            status = new_level

    # Check Legacy Preprocessed / Rank Deficiency
    if input_stage == "LEGACY_PREPROCESSED":
        legacy_notes_zh.append(
            f"检测到该文件已经过旧版 EEGLAB 多重处理（有效秩 Rank={eff_rank}/{expected_rank}，丢失 {rank_deficit} 个独立维度）。"
        )
        if rank_deficit >= 10:
            escalate("MANUAL_REVIEW")
            reasons_zh.append(
                f"严重秩亏缺警示：名义 {n_chan} 导联，实际独立有效秩仅 {eff_rank}（丢失 {rank_deficit} 维，含重复插值/ASR近似桥接通道 {len(bridged_pairs)} 对）"
            )
            actions_zh.append(
                "强烈建议找回原始未处理数据（.bdf/.cnt/.vhdr 或原始 .set）重新跑本标准流程；若只能使用当前文件，切勿再次盲目重跑满维 ICA 或二次插值。"
            )
        if float(np.median(p_hf_45)) > 0.5 or float(np.median(p_line50)) > 0.05:
            escalate("MANUAL_REVIEW")
            reasons_zh.append(
                f"旧版批处理滤波不一致：45Hz以上高频残余能量={np.median(p_hf_45):.2f}µV²（50Hz工频={np.median(p_line50):.3f}µV²），与其他被试低通截止频率不统一"
            )
            actions_zh.append(
                "本流程已在和谐化（Harmonization）步骤中自动补做统一 0.5–45Hz 带通与 50Hz 陷波滤波以消除组间偏差。"
            )
    elif len(bridged_pairs) >= 2:
        escalate("MANUAL_REVIEW")
        bp_preview = ", ".join(f"{a}-{b}(r={r:.4f})" for a, b, r in bridged_pairs[:4])
        reasons_zh.append(
            f"原始数据导电膏桥接警示：检出 {len(bridged_pairs)} 对高度同源导联 ({bp_preview})，实际独立秩 Rank={eff_rank}/{expected_rank}"
        )
        actions_zh.append(
            "请在交互式波形窗口核实桥接电极对；ICA 已自动按降秩后的真实独立维度安全拟合。"
        )

    # Check 15ch + Cz reference note for 16ch MBSR
    if profile.restore_cz_if_15ch and n_chan == 15 and "Cz" not in ch_names:
        legacy_notes_zh.append(
            "检测到 16 导联系统以 Cz 作为在线参考，文件内仅存 15 导联；预处理流程已自动重建 Cz 导联并转为全脑平均参考（有效秩保持 15）。"
        )

    # Check Unmarked Splice Jumps
    if n_splice_jumps > 0:
        escalate("MANUAL_REVIEW")
        reasons_zh.append(
            f"检测到 {n_splice_jumps} 处未标记的分段删减硬拼接跳变（最大单采样点阶跃 {max_splice_jump_uv:.1f}µV，源自旧版 EEGLAB pop_rejepoch 后直接拼接为连续数据）"
        )
        actions_zh.append(
            "本流程已自动在跳变处补打 BAD_SPLICE 边界标记以防止滤波振铃；建议在 Positron 波形窗口核查跳变前后片段，后续建议直接输入删段前的原始连续数据。"
        )

    # Check Bad & Warn Channels
    if len(bad_chs) > profile.max_bad_ch_reject:
        escalate("REJECT_OR_HEAVY_CLEAN")
        reasons_zh.append(f"坏导数量过多：{len(bad_chs)}/{n_chan} 导联异常 ({', '.join(bad_chs)})，超出安全球面插值上限")
        actions_zh.append("请在交互式浏览器核实是否为参考电极脱落；若确认超过 20% 导联损坏，建议剔除该被试。")
    elif len(bad_chs) >= profile.max_bad_ch_warn and len(bad_chs) > 0:
        escalate("MANUAL_REVIEW")
        detail_str = "；".join(f"{k}: {v}" for k, v in bad_reasons.items())
        reasons_zh.append(f"检测到需插值/人工确认的异常导联 ({len(bad_chs)}个): {detail_str}")
        actions_zh.append(
            f"请在 Positron 交互窗口核实导联 {', '.join(bad_chs)} 波形；若确认为接触不良或桥接衰减，保留坏导标记由流程自动球面插值。"
        )

    if warn_chs:
        w_detail = "；".join(f"{k}({v})" for k, v in list(warn_reasons.items())[:4])
        if any("肌电偏高" in v for v in warn_reasons.values()):
            escalate("MANUAL_REVIEW")
            reasons_zh.append(f"局部导联肌电活动偏高：{w_detail}")
            actions_zh.append(f"重点关注颞叶/枕颈部导联 ({', '.join(warn_chs)}) 是否存在咬肌或颈部肌肉持续紧张。")

    # Check EMG Masking of Cortical Signal
    emg_segs = [s for s in merged_segments if s.label == "BAD_EMG_MASKING"]
    if emg_masked_pct >= profile.emg_masked_reject_pct or float(np.median(emg_ratio_ch)) > 0.50:
        escalate("REJECT_OR_HEAVY_CLEAN")
        reasons_zh.append(
            f"严重肌电污染遮盖脑电：全记录 {emg_masked_pct:.1f}% 时段高频肌电能量压倒脑电节律（全脑中位 EMG/Brain 比={np.median(emg_ratio_ch):.2f}）"
        )
        actions_zh.append(
            "【重点人工筛查警示】脑电信号被肌电大面积遮盖！请运行 `./run_eeg_pipeline.sh --review` 打开波形核查：若肌电贯穿全程且枕叶 Alpha 峰完全淹没，建议直接剔除该被试；若集中在局部时段，请手动框选剔除。"
        )
    elif emg_masked_pct >= profile.emg_masked_warn_pct or len(emg_segs) >= 3:
        escalate("MANUAL_REVIEW")
        ts_str = ", ".join(f"{s.onset_sec:.0f}-{s.onset_sec+s.duration_sec:.0f}s" for s in emg_segs[:6])
        reasons_zh.append(
            f"局部时段肌电爆发遮盖脑电：共 {len(emg_segs)} 处肌电污染区段（占总时长 {emg_masked_pct:.1f}%，定位：{ts_str}）"
        )
        actions_zh.append(
            f"流程已自动将肌电爆发段 ({ts_str}) 标记为 BAD_EMG_MASKING；请人工快速浏览上述秒数确认是否需要扩大剔除范围。"
        )

    # Check Non-Alpha Extreme Amplitude Artifacts
    amp_segs = [s for s in merged_segments if s.label == "BAD_EXTREME_AMP"]
    if extreme_amp_pct >= 20.0:
        escalate("REJECT_OR_HEAVY_CLEAN")
        reasons_zh.append(f"大幅值非脑电伪迹占比过高 ({extreme_amp_pct:.1f}%)")
        actions_zh.append("请人工检查是否存在频繁体动或电极松动。")
    elif len(amp_segs) >= 3 or extreme_amp_pct >= 5.0:
        escalate("MANUAL_REVIEW")
        ts_amp = ", ".join(f"{s.onset_sec:.0f}-{s.onset_sec+s.duration_sec:.0f}s" for s in amp_segs[:6])
        reasons_zh.append(
            f"检测到 {len(amp_segs)} 处非 Alpha 大幅值瞬态伪迹/眼动体动爆发（占比 {extreme_amp_pct:.1f}%，定位：{ts_amp}）"
        )
        actions_zh.append(f"请人工核查 {ts_amp} 时段的眼动/体动波形，确认 ICA 去眼电后残余体动段已被准确标记剔除。")

    # Check Physiological Alpha Protection & Ocular Blink ICA Note
    if meta.get("n_frontal_blink_wins", 0) > 0:
        legacy_notes_zh.append(
            f"前额生理眨眼智能识别：共检出 {meta['n_frontal_blink_wins']} 个局限于额极导联(Fp/AF)的眨眼波动窗口，已完整保留供 ICA 精准分离眼电成分，避免误删有效脑电分段。"
        )
    if alpha_protected:
        legacy_notes_zh.append(
            f"正念高幅值生理 Alpha 保护机制已生效：导联 {', '.join(alpha_protected[:6])} 幅值较高但 8–13Hz Alpha 能量占比 >=42%，已识别为健康闭眼/冥想脑电节律并免除误删！"
        )

    # Check Usable Clean Duration
    if usable_clean_sec < profile.min_clean_duration_reject_sec:
        escalate("REJECT_OR_HEAVY_CLEAN")
        reasons_zh.append(f"剔除伪迹后剩余干净静息态时长不足：{usable_clean_sec:.1f}s (< {profile.min_clean_duration_reject_sec:.0f}s 最低标准)")
        actions_zh.append("有效静息态脑电过短，频谱估计信噪比不足，建议剔除或人工检查是否存在过度标记。")
    elif usable_clean_sec < profile.min_clean_duration_warn_sec:
        escalate("MANUAL_REVIEW")
        reasons_zh.append(f"剔除伪迹后剩余干净时长偏边缘：{usable_clean_sec:.1f}s (建议 >= {profile.min_clean_duration_warn_sec:.0f}s)")
        actions_zh.append("建议人工复核伪迹区段边界，尽量保留干净的 2 秒分段。")

    if not reasons_zh:
        reasons_zh.append("各项信号质量指标（导联相关性、肌电遮盖比、幅值稳定性与有效干净时长）均达标")
        actions_zh.append("可直接纳入下游静息态频谱 / 功能连接统计分析，无需额外手工干预。")

    return QCMetrics(
        filename=fname,
        filepath=filepath,
        project_id=profile.project_id,
        project_name_zh=profile.project_name_zh,
        input_stage=input_stage,
        n_channels=n_chan,
        sfreq=sfreq,
        duration_sec=round(dur_sec, 2),
        online_ref=online_ref,
        has_montage_coords=has_coords,
        effective_rank=eff_rank,
        expected_full_rank=expected_rank,
        rank_deficit=rank_deficit,
        bad_channels=bad_chs,
        bad_channel_reasons=bad_reasons,
        warn_channels=warn_chs,
        warn_channel_reasons=warn_reasons,
        alpha_protected_channels=alpha_protected,
        bridged_pairs=bridged_pairs,
        drift_sub1_uv2=round(float(np.median(p_sub1)), 3),
        delta_uv2=round(float(np.median(p_delta)), 3),
        theta_uv2=round(float(np.median(p_theta)), 3),
        alpha_uv2=round(float(np.median(p_alpha)), 3),
        beta_uv2=round(float(np.median(p_beta)), 3),
        emg_20_45_uv2=round(float(np.median(p_emg_20_45)), 3),
        hf_above45_uv2=round(float(np.median(p_hf_45)), 4),
        line_50hz_uv2=round(float(np.median(p_line50)), 4),
        median_emg_brain_ratio=round(float(np.median(emg_ratio_ch)), 3),
        max_emg_brain_ratio=round(float(np.max(emg_ratio_ch)), 3),
        eff_passband_hz=eff_passband,
        n_splice_jumps=n_splice_jumps,
        max_splice_jump_uv=round(max_splice_jump_uv, 2),
        emg_masked_pct=emg_masked_pct,
        extreme_amp_pct=extreme_amp_pct,
        total_bad_seg_pct=total_bad_pct,
        usable_clean_sec=usable_clean_sec,
        flagged_segments=merged_segments,
        ch_names=ch_names,
        ch_std_uv=[round(float(x), 2) for x in ch_std],
        ch_emg_ratio=[round(float(x), 3) for x in emg_ratio_ch],
        ch_alpha_frac=[round(float(x), 3) for x in alpha_frac_ch],
        ch_max_corr=[round(float(x), 3) for x in max_abs_corr],
        win_times_sec=win_times,
        win_emg_mask_frac=win_emg_fracs,
        win_p95_ptp_uv=win_p95_ptp,
        status=status,
        reasons_zh=reasons_zh,
        actions_zh=actions_zh,
        legacy_notes_zh=legacy_notes_zh,
    )
