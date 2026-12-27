"""
ERP Trigger Forensic Audit, Dual-Track Behavioral Engine & BDF Dual-Use Splitter
================================================================================
Designed for: Mindfulness Smoking Cessation RCT (Cheng et al., 2024, PLOS ONE)
Paradigm:     5-Stage Full Session (.bdf ~47 min, 512 Hz, 64 scalp EEG + Status)
              1. Trigger 54 (#1): Pre-task Resting State (`rs1`, 5 min)
              2. Blocks 1–2:      Pre-STOP Two-Choice Oddball (`cr_pre`, 400 trials: 80 Smoking[49] vs 320 Neutral[50])
              3. Trigger 48:      5-min Audio Intervention (`mt`: Brief Mindfulness STOP vs Control Relaxation)
              4. Blocks 3–4:      Post-STOP Two-Choice Oddball (`cr_post`, 400 trials: 80 Smoking[49] vs 320 Neutral[50])
              5. Trigger 54 (#2): Post-task Resting State (`rs2`, 5 min)
Responses:    51 = Correct response, 52 = Incorrect/Commission error, 53 = Timeout omission (~1030 ms)
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import mne

from config_profiles import ProjectProfile
from qc_engine import evaluate_raw_qc, QCMetrics, FlaggedSegment


# Canonical MNE hierarchical event_id encoding (Stage / Stimulus / Behavioral Outcome)
ERP_EVENT_ID_MAP: Dict[str, int] = {
    "cr_pre/smoking/correct": 111,
    "cr_pre/smoking/incorrect": 112,
    "cr_pre/smoking/omission": 113,
    "cr_pre/neutral/correct": 121,
    "cr_pre/neutral/incorrect": 122,
    "cr_pre/neutral/omission": 123,
    "cr_post/smoking/correct": 211,
    "cr_post/smoking/incorrect": 212,
    "cr_post/smoking/omission": 213,
    "cr_post/neutral/correct": 221,
    "cr_post/neutral/incorrect": 222,
    "cr_post/neutral/omission": 223,
}


@dataclass
class BlockForensics:
    block_num: int
    stage: str                      # "cr_pre" or "cr_post"
    t_start_sec: float
    t_end_sec: float
    n_trials: int
    n_smoking: int
    n_neutral: int
    n_smoking_corr: int
    n_smoking_err: int
    n_smoking_omit: int
    n_neutral_corr: int
    n_neutral_err: int
    n_neutral_omit: int
    acc_overall_pct: float
    acc_smoking_pct: float
    acc_neutral_pct: float
    resp_rate_pct: float
    median_soa_sec: float
    flag: str = "OK"                # "OK", "KEY_REVERSAL_SUSPECTED", "LOW_ENGAGEMENT"
    note_zh: str = ""


@dataclass
class OddballEventAudit:
    is_valid_erp_file: bool
    skip_reason_zh: str = ""

    # Raw trigger summary
    raw_trigger_counts: Dict[int, int] = field(default_factory=dict)
    rs1_onset_sec: Optional[float] = None
    mt_onset_sec: Optional[float] = None
    rs2_onset_sec: Optional[float] = None
    has_pre_and_post_blocks: bool = False
    split_method: str = "trigger_48"

    # Block-level & Stage-level behavioral diagnostics
    n_blocks: int = 0
    blocks: List[BlockForensics] = field(default_factory=list)
    key_reversal_blocks: List[int] = field(default_factory=list)
    low_engagement_blocks: List[int] = field(default_factory=list)

    # Encoded MNE events & trial-level metadata DataFrame
    events_encoded: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=int))
    active_event_id: Dict[str, int] = field(default_factory=dict)
    trial_metadata: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Behavioral metrics by stage ("cr_pre", "cr_post", "cr_all")
    behavioral_by_stage: Dict[str, Dict[str, float]] = field(default_factory=dict)
    warnings_zh: List[str] = field(default_factory=list)


def _match_wave_token(token: str) -> Optional[str]:
    """Match an English or Chinese token from filename or folder name to canonical wave tag."""
    u = token.strip().upper()
    if not u:
        return None
    u_stripped = re.sub(r"^(RS|CR|ERP|EEG|WAVE|SESSION|BATCH|DATA|ORIGIN|RAW)[_\-]*", "", u)

    # Check specific follow-up month/wave tags BEFORE generic POST/PT so 'post_3m' -> '3M'
    exact_or_sub = [
        (r"(?:^|[_\-])(12M|M12|FU5|12个月|一年)(?:$|[_\-])", "12M"),
        (r"(?:^|[_\-])(6M|M6|PT6M|FU6M|FU4|F4|FOLLOW4|W6|T6|6个月|六个月|半年|随访4)(?:$|[_\-])", "6M"),
        (r"(?:^|[_\-])(3M|M3|PT3M|FU3M|FU3|F3|FOLLOW3|W5|T5|3个月|三个月|随访3)(?:$|[_\-])", "3M"),
        (r"(?:^|[_\-])(1M|M1|PT1M|FU1M|FU2|F2|FOLLOW2|W4|T4|1个月|一个月|随访2)(?:$|[_\-])", "1M"),
        (r"(?:^|[_\-])(FU1|F1|FOLLOW1|1W|2W|W3|T3|随访1|一周|两周)(?:$|[_\-])", "FU1"),
        (r"(?:^|[_\-])(BS|BASE|BASELINE|PRE\d*|W0|T0|基线|前测)(?:$|[_\-])", "BS"),
        (r"(?:^|[_\-])(TR\d*|TRAIN\w*|INT\d*|MID\d*|W1|T1|培训|干预中)(?:$|[_\-])", "TR"),
        (r"(?:^|[_\-])(PT\d*|POST\d*|W2|T2|干预后|后测|结课)(?:$|[_\-])", "POST"),
    ]
    for cand in (u, u_stripped):
        for pat, norm_code in exact_or_sub:
            if re.search(pat, cand):
                return norm_code
    return None


def parse_erp_recording_metadata(filepath: Path, input_root: Optional[Path] = None) -> Dict[str, str]:
    """
    Dual-insurance metadata parser for ERP files:
      1. Priority 1: Extract `subject_id` and `timepoint_tag` from filename tokens (e.g. `16jyt_BS.bdf`, `16jyt_PT1.bdf`).
      2. Priority 2: If filename only has subject ID (`16jyt.bdf`), walk up parent folders up to `input_root`
         (e.g., `data/erp_batch/baseline/16jyt.bdf`, `data/erp_3m/16jyt.bdf`, `data/post/BDF/16jyt.bdf`).
      3. Fallback: Default `timepoint_tag = "BS"` and record `wave_source = "default_BS"` so QC report reminds user.
    """
    stem = filepath.stem
    clean = re.sub(r"_desc-(?:preproc_raw|erp-epo|erp)$", "", stem, flags=re.IGNORECASE)
    clean = re.sub(r"_(reref|con|clean|ica|preproc|chan|elist|hpfilt|bins|epochs)$", "", clean, flags=re.IGNORECASE)

    tokens = [t for t in re.split(r"[_\-\s]+", clean) if t]
    subject_id = tokens[0] if tokens else clean

    timepoint: Optional[str] = None
    wave_source = "default_BS"

    # 1. Check filename tokens after subject_id
    for tok in tokens[1:]:
        matched = _match_wave_token(tok)
        if matched:
            timepoint = matched
            wave_source = "filename"
            break

    # 2. Walk up parent directories if filename had no wave tag
    if timepoint is None:
        cur_dir = filepath.parent.resolve()
        stop_dir = input_root.resolve() if input_root is not None and input_root.exists() else None
        visited = 0
        while cur_dir is not None and visited < 6:
            if stop_dir is not None and cur_dir == stop_dir.parent:
                break
            dir_name = cur_dir.name
            if dir_name.lower() not in ("data", "pure", "downloads", "users", ""):
                # Split folder name on underscores/hyphens/spaces and check
                matched = _match_wave_token(dir_name)
                if not matched:
                    for sub_tok in re.split(r"[_\-\s]+", dir_name):
                        matched = _match_wave_token(sub_tok)
                        if matched:
                            break
                if matched:
                    timepoint = matched
                    wave_source = f"folder({dir_name})"
                    break
            if stop_dir is not None and cur_dir == stop_dir:
                break
            if cur_dir.parent == cur_dir:
                break
            cur_dir = cur_dir.parent
            visited += 1

    if timepoint is None:
        timepoint = "BS"
        wave_source = "default_BS"

    recording_uid = f"{subject_id}_{timepoint}"
    return {
        "recording_uid": recording_uid,
        "clean_recording_id": recording_uid,
        "subject_id": subject_id,
        "timepoint_tag": timepoint,
        "wave_source": wave_source,
    }


def strip_unattached_exg_channels(raw: mne.io.BaseRaw, drop_exg: bool = True) -> List[str]:
    """
    Drop unattached floating BioSemi EXG1..EXG8 channels (confirmed unattached in lab SOP)
    so floating open-circuit leads never contaminate visualization or covariance calculations.
    """
    if not drop_exg:
        return []
    to_drop = [
        ch for ch in raw.ch_names
        if ch.strip().upper().startswith(("EXG", "AUX", "GSR", "RESP", "PLET", "TEMP", "ERG"))
    ]
    if to_drop:
        raw.drop_channels(to_drop)
    return to_drop


def _extract_raw_events_any(raw: mne.io.BaseRaw) -> np.ndarray:
    """Extract sample-accurate integer trigger events from BioSemi Status channel or annotations."""
    stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
    if len(stim_picks) > 0:
        try:
            ev = mne.find_events(
                raw,
                shortest_event=1,
                initial_event=True,
                uint_cast=True,
                verbose="ERROR",
            )
            if len(ev) > 0:
                codes = ev[:, 2].copy()
                # BioSemi 24-bit Status word sometimes sets bits 8..23 (CM-in-range / battery);
                # mask low 8 bits if trigger values exceed 255
                if np.any(codes > 255):
                    codes = codes & 0xFF
                    ev = ev.copy()
                    ev[:, 2] = codes
                    ev = ev[ev[:, 2] > 0]
                if len(ev) > 0:
                    return ev
        except Exception:
            pass

    # Fallback: read from MNE annotations (e.g. .set / .vhdr / .edf)
    if len(raw.annotations) > 0:
        rows: List[Tuple[int, int, int]] = []
        sfreq = raw.info["sfreq"]
        for ann in raw.annotations:
            desc = str(ann["description"]).strip()
            m = re.search(r"(\d+)", desc)
            if m:
                code = int(m.group(1))
                # Annotation onset relative to raw.first_time
                rel_sec = float(ann["onset"]) - (raw.first_time if raw.info["meas_date"] is not None else 0.0)
                samp = int(round(rel_sec * sfreq)) + raw.first_samp
                rows.append((samp, 0, code))
        if rows:
            arr = np.array(sorted(rows, key=lambda x: x[0]), dtype=int)
            return arr

    return np.zeros((0, 3), dtype=int)


def _compute_stage_behavioral_metrics(df_sub: pd.DataFrame) -> Dict[str, float]:
    """Compute RT, ΔRT, accuracy, commission error, and omission biomarkers on a trial subset."""
    if df_sub is None or len(df_sub) == 0:
        return {
            "n_stim_total": 0,
            "n_smoking_stim": 0,
            "n_neutral_stim": 0,
            "n_smoking_corr": 0,
            "n_neutral_corr": 0,
            "beh_acc_overall_pct": np.nan,
            "beh_acc_smoking_pct": np.nan,
            "beh_acc_neutral_pct": np.nan,
            "beh_commission_err_smoking_pct": np.nan,
            "beh_commission_err_neutral_pct": np.nan,
            "beh_dErr_smoking_minus_neutral_pct": np.nan,
            "beh_omission_pct": np.nan,
            "beh_rt_smoking_mean_ms": np.nan,
            "beh_rt_neutral_mean_ms": np.nan,
            "beh_rt_smoking_median_ms": np.nan,
            "beh_rt_neutral_median_ms": np.nan,
            "beh_dRT_mean_ms": np.nan,
            "beh_dRT_median_ms": np.nan,
        }

    smk = df_sub[df_sub["condition"] == "smoking"]
    neu = df_sub[df_sub["condition"] == "neutral"]

    n_tot = len(df_sub)
    n_smk = len(smk)
    n_neu = len(neu)

    smk_corr = smk[smk["resp_outcome"] == "correct"]
    neu_corr = neu[neu["resp_outcome"] == "correct"]
    smk_err = smk[smk["resp_outcome"] == "incorrect"]
    neu_err = neu[neu["resp_outcome"] == "incorrect"]
    omits = df_sub[df_sub["resp_outcome"] == "omission"]

    acc_all = 100.0 * (len(smk_corr) + len(neu_corr)) / max(1, n_tot)
    acc_smk = 100.0 * len(smk_corr) / max(1, n_smk) if n_smk > 0 else np.nan
    acc_neu = 100.0 * len(neu_corr) / max(1, n_neu) if n_neu > 0 else np.nan
    err_smk = 100.0 * len(smk_err) / max(1, n_smk) if n_smk > 0 else np.nan
    err_neu = 100.0 * len(neu_err) / max(1, n_neu) if n_neu > 0 else np.nan
    omit_pct = 100.0 * len(omits) / max(1, n_tot)

    rt_smk_mean = float(smk_corr["rt_ms"].mean()) if len(smk_corr) >= 3 else np.nan
    rt_neu_mean = float(neu_corr["rt_ms"].mean()) if len(neu_corr) >= 3 else np.nan
    rt_smk_med = float(smk_corr["rt_ms"].median()) if len(smk_corr) >= 3 else np.nan
    rt_neu_med = float(neu_corr["rt_ms"].median()) if len(neu_corr) >= 3 else np.nan

    drt_mean = (rt_smk_mean - rt_neu_mean) if (np.isfinite(rt_smk_mean) and np.isfinite(rt_neu_mean)) else np.nan
    drt_med = (rt_smk_med - rt_neu_med) if (np.isfinite(rt_smk_med) and np.isfinite(rt_neu_med)) else np.nan
    derr = (err_smk - err_neu) if (np.isfinite(err_smk) and np.isfinite(err_neu)) else np.nan

    return {
        "n_stim_total": int(n_tot),
        "n_smoking_stim": int(n_smk),
        "n_neutral_stim": int(n_neu),
        "n_smoking_corr": int(len(smk_corr)),
        "n_neutral_corr": int(len(neu_corr)),
        "beh_acc_overall_pct": round(float(acc_all), 2),
        "beh_acc_smoking_pct": round(float(acc_smk), 2) if np.isfinite(acc_smk) else np.nan,
        "beh_acc_neutral_pct": round(float(acc_neu), 2) if np.isfinite(acc_neu) else np.nan,
        "beh_commission_err_smoking_pct": round(float(err_smk), 2) if np.isfinite(err_smk) else np.nan,
        "beh_commission_err_neutral_pct": round(float(err_neu), 2) if np.isfinite(err_neu) else np.nan,
        "beh_dErr_smoking_minus_neutral_pct": round(float(derr), 2) if np.isfinite(derr) else np.nan,
        "beh_omission_pct": round(float(omit_pct), 2),
        "beh_rt_smoking_mean_ms": round(rt_smk_mean, 2) if np.isfinite(rt_smk_mean) else np.nan,
        "beh_rt_neutral_mean_ms": round(rt_neu_mean, 2) if np.isfinite(rt_neu_mean) else np.nan,
        "beh_rt_smoking_median_ms": round(rt_smk_med, 2) if np.isfinite(rt_smk_med) else np.nan,
        "beh_rt_neutral_median_ms": round(rt_neu_med, 2) if np.isfinite(rt_neu_med) else np.nan,
        "beh_dRT_mean_ms": round(drt_mean, 2) if np.isfinite(drt_mean) else np.nan,
        "beh_dRT_median_ms": round(drt_med, 2) if np.isfinite(drt_med) else np.nan,
    }


def extract_and_audit_oddball_events(raw: mne.io.BaseRaw, filepath: Path) -> OddballEventAudit:
    """
    Parse BioSemi Status / EEG triggers for the 5-stage Mindfulness Smoking Oddball protocol,
    reconstruct Pre-STOP (`cr_pre`) vs Post-STOP (`cr_post`) blocks, detect per-block key reversals,
    and build hierarchical MNE events + trial metadata.
    """
    sfreq = float(raw.info["sfreq"])
    ev = _extract_raw_events_any(raw)

    if len(ev) == 0:
        return OddballEventAudit(
            is_valid_erp_file=False,
            skip_reason_zh="未检测到任何 Trigger 事件通道或标签（可能是纯静息无打标文件），已跳过。",
        )

    vals, counts = np.unique(ev[:, 2], return_counts=True)
    trig_counts = {int(k): int(v) for k, v in zip(vals, counts)}

    n_49 = trig_counts.get(49, 0)
    n_50 = trig_counts.get(50, 0)
    if n_49 == 0 or n_50 == 0:
        has_rs_markers = (48 in trig_counts) or (54 in trig_counts)
        if has_rs_markers:
            reason = (
                f"检测到纯静息态切片文件（仅含静息标记 {trig_counts}，不含吸烟[49]/中性[50]试次），"
                f"已自动跳过！请投递原始完整 .bdf 文件运行 ERP。"
            )
        else:
            reason = f"未检测到双选择 Oddball 刺激码 49/50（当前事件码: {trig_counts}），已自动跳过。"
        return OddballEventAudit(
            is_valid_erp_file=False,
            skip_reason_zh=reason,
            raw_trigger_counts=trig_counts,
        )

    stim_mask = np.isin(ev[:, 2], [49, 50])
    stim_indices = np.where(stim_mask)[0]
    stim_samps = ev[stim_indices, 0]
    first_stim_sec = (stim_samps[0] - raw.first_samp) / sfreq
    last_stim_sec = (stim_samps[-1] - raw.first_samp) / sfreq

    # Locate resting & audio triggers (54 = rs1 / rs2, 48 = 5-min STOP / relaxation audio)
    t_54_all = [(s - raw.first_samp) / sfreq for s, _, c in ev if c == 54]
    t_48_all = [(s - raw.first_samp) / sfreq for s, _, c in ev if c == 48]

    rs1_sec = min([t for t in t_54_all if t < first_stim_sec], default=None)
    rs2_sec = max([t for t in t_54_all if t > last_stim_sec], default=None)
    mt_candidates = [t for t in t_48_all if first_stim_sec < t < last_stim_sec]
    mt_sec = mt_candidates[0] if mt_candidates else (t_48_all[0] if t_48_all else None)

    # Segment contiguous Oddball stimulus blocks (inter-block break > 10s)
    stim_times_sec = (stim_samps - raw.first_samp) / sfreq
    gap_locs = np.where(np.diff(stim_times_sec) > 10.0)[0]
    blk_starts = np.r_[0, gap_locs + 1]
    blk_ends = np.r_[gap_locs, len(stim_indices) - 1]
    n_blocks = len(blk_starts)

    warnings_zh: List[str] = []
    split_method = "trigger_48"
    split_time_sec: Optional[float] = None

    if mt_sec is not None and first_stim_sec < mt_sec < last_stim_sec:
        split_time_sec = mt_sec
    elif n_blocks >= 2:
        # Check if there is a >= 180s audio break between two blocks (fallback if Trigger 48 was dropped)
        inter_gaps = [
            (stim_times_sec[blk_starts[b + 1]] - stim_times_sec[blk_ends[b]], b)
            for b in range(n_blocks - 1)
        ]
        max_gap_sec, gap_blk_idx = max(inter_gaps, key=lambda x: x[0])
        if max_gap_sec >= 180.0:
            split_time_sec = 0.5 * (
                stim_times_sec[blk_ends[gap_blk_idx]] + stim_times_sec[blk_starts[gap_blk_idx + 1]]
            )
            split_method = f"audio_gap_fallback({max_gap_sec:.0f}s)"
            warnings_zh.append(
                f"未检测到中间音频打标 Trigger 48，已根据 Block {gap_blk_idx+1} 与 Block {gap_blk_idx+2} "
                f"之间的长间隔 ({max_gap_sec:.0f}s) 自动恢复音频前后分界。"
            )
        else:
            split_method = "single_stage_pre_only"
            warnings_zh.append("仅检测到单一连续阶段（无 Trigger 48 及长音频间隔），全部试次归入 cr_pre。")
    else:
        split_method = "single_stage_pre_only"

    # Pair each stimulus with its behavioral response & build block-level forensics
    trial_rows: List[Dict[str, Any]] = []
    block_list: List[BlockForensics] = []
    key_rev_blocks: List[int] = []
    low_eng_blocks: List[int] = []

    for bi, (i0, i1) in enumerate(zip(blk_starts, blk_ends)):
        b_num = bi + 1
        b_ev_idxs = stim_indices[i0 : i1 + 1]
        b_t0 = float((ev[b_ev_idxs[0], 0] - raw.first_samp) / sfreq)
        b_t1 = float((ev[b_ev_idxs[-1], 0] - raw.first_samp) / sfreq)
        b_stage = "cr_post" if (split_time_sec is not None and b_t0 > split_time_sec) else "cr_pre"
        soas = np.diff((ev[b_ev_idxs, 0] - raw.first_samp) / sfreq)
        med_soa = float(np.median(soas)) if len(soas) > 0 else 1.5

        b_trials_temp: List[Dict[str, Any]] = []
        for k_pos, ev_idx in enumerate(b_ev_idxs):
            s_samp = int(ev[ev_idx, 0])
            s_code = int(ev[ev_idx, 2])
            s_sec = float((s_samp - raw.first_samp) / sfreq)
            cond = "smoking" if s_code == 49 else "neutral"

            # Next stimulus boundary so we never steal next trial's button press
            next_stim_samp = int(ev[b_ev_idxs[k_pos + 1], 0]) if (k_pos + 1 < len(b_ev_idxs)) else int(s_samp + round(1.35 * sfreq))

            resp_code = 0
            resp_outcome = "omission"
            rt_ms = np.nan

            j = ev_idx + 1
            while j < len(ev) and int(ev[j, 0]) < next_stim_samp:
                rc = int(ev[j, 2])
                dt_ms = (int(ev[j, 0]) - s_samp) / sfreq * 1000.0
                if rc in (51, 52):
                    if 150.0 <= dt_ms <= 1080.0:
                        resp_code = rc
                        rt_ms = round(float(dt_ms), 2)
                        resp_outcome = "correct" if rc == 51 else "incorrect"
                        break
                    elif dt_ms < 150.0:
                        # Premature anticipatory button press
                        resp_code = rc
                        rt_ms = round(float(dt_ms), 2)
                        resp_outcome = "omission"
                elif rc == 53 and resp_code == 0:
                    resp_code = 53
                    resp_outcome = "omission"
                j += 1

            b_trials_temp.append({
                "sample": s_samp,
                "onset_sec": round(s_sec, 4),
                "block_num": b_num,
                "stage": b_stage,
                "condition": cond,
                "stim_code": s_code,
                "resp_code": resp_code,
                "resp_outcome": resp_outcome,
                "rt_ms": rt_ms,
            })

        b_df = pd.DataFrame(b_trials_temp)
        n_b = len(b_df)
        smk_b = b_df[b_df["condition"] == "smoking"]
        neu_b = b_df[b_df["condition"] == "neutral"]

        n_smk_c = int((smk_b["resp_outcome"] == "correct").sum())
        n_smk_e = int((smk_b["resp_outcome"] == "incorrect").sum())
        n_smk_o = int((smk_b["resp_outcome"] == "omission").sum())
        n_neu_c = int((neu_b["resp_outcome"] == "correct").sum())
        n_neu_e = int((neu_b["resp_outcome"] == "incorrect").sum())
        n_neu_o = int((neu_b["resp_outcome"] == "omission").sum())

        resp_rate = 100.0 * (n_smk_c + n_smk_e + n_neu_c + n_neu_e) / max(1, n_b)
        acc_all = 100.0 * (n_smk_c + n_neu_c) / max(1, n_b)
        acc_smk = 100.0 * n_smk_c / max(1, len(smk_b))
        acc_neu = 100.0 * n_neu_c / max(1, len(neu_b))

        flag = "OK"
        note = ""
        if resp_rate >= 80.0 and acc_neu <= 25.0:
            flag = "KEY_REVERSAL_SUSPECTED"
            key_rev_blocks.append(b_num)
            note = (
                f"Block {b_num} ({b_stage}) 疑似左右键记反：总按键响应率高达 {resp_rate:.1f}%，"
                f"但中性刺激正确码(51)仅 {acc_neu:.1f}%（反向按键码52占 {100.0*n_neu_e/max(1,len(neu_b)):.1f}%）！"
                f"已保留 _corr 严格主轨与 _allresp 全按键敏感性双轨。"
            )
            warnings_zh.append(note)
        elif acc_all < 60.0 or (100.0 - resp_rate) > 25.0:
            flag = "LOW_ENGAGEMENT"
            low_eng_blocks.append(b_num)
            note = (
                f"Block {b_num} ({b_stage}) 行为准确度偏低或漏按偏多："
                f"总正确率 {acc_all:.1f}%，按键响应率 {resp_rate:.1f}%。"
            )
            warnings_zh.append(note)

        block_list.append(BlockForensics(
            block_num=b_num,
            stage=b_stage,
            t_start_sec=round(b_t0, 2),
            t_end_sec=round(b_t1, 2),
            n_trials=n_b,
            n_smoking=int(len(smk_b)),
            n_neutral=int(len(neu_b)),
            n_smoking_corr=n_smk_c,
            n_smoking_err=n_smk_e,
            n_smoking_omit=n_smk_o,
            n_neutral_corr=n_neu_c,
            n_neutral_err=n_neu_e,
            n_neutral_omit=n_neu_o,
            acc_overall_pct=round(acc_all, 2),
            acc_smoking_pct=round(acc_smk, 2),
            acc_neutral_pct=round(acc_neu, 2),
            resp_rate_pct=round(resp_rate, 2),
            median_soa_sec=round(med_soa, 3),
            flag=flag,
            note_zh=note,
        ))

        is_rev = (flag == "KEY_REVERSAL_SUSPECTED")
        for r in b_trials_temp:
            r["block_key_reversed"] = is_rev
            trial_rows.append(r)

    meta_df = pd.DataFrame(trial_rows)
    meta_df.insert(0, "trial_idx", np.arange(1, len(meta_df) + 1))

    # Build hierarchical MNE events array
    encoded_list: List[List[int]] = []
    present_codes: Dict[str, int] = {}
    for _, row in meta_df.iterrows():
        key = f"{row['stage']}/{row['condition']}/{row['resp_outcome']}"
        code = ERP_EVENT_ID_MAP[key]
        encoded_list.append([int(row["sample"]), 0, code])
        present_codes[key] = code

    events_encoded = np.array(encoded_list, dtype=int)
    has_both = ("cr_pre" in meta_df["stage"].values) and ("cr_post" in meta_df["stage"].values)

    beh_by_stage = {
        "cr_pre": _compute_stage_behavioral_metrics(meta_df[meta_df["stage"] == "cr_pre"]),
        "cr_post": _compute_stage_behavioral_metrics(meta_df[meta_df["stage"] == "cr_post"]),
        "cr_all": _compute_stage_behavioral_metrics(meta_df),
    }

    return OddballEventAudit(
        is_valid_erp_file=True,
        raw_trigger_counts=trig_counts,
        rs1_onset_sec=round(rs1_sec, 2) if rs1_sec is not None else None,
        mt_onset_sec=round(mt_sec, 2) if mt_sec is not None else None,
        rs2_onset_sec=round(rs2_sec, 2) if rs2_sec is not None else None,
        has_pre_and_post_blocks=bool(has_both),
        split_method=split_method,
        n_blocks=n_blocks,
        blocks=block_list,
        key_reversal_blocks=key_rev_blocks,
        low_engagement_blocks=low_eng_blocks,
        events_encoded=events_encoded,
        active_event_id=present_codes,
        trial_metadata=meta_df,
        behavioral_by_stage=beh_by_stage,
        warnings_zh=warnings_zh,
    )


def extract_resting_segments_from_bdf(
    raw_orig: mne.io.BaseRaw,
    event_audit: OddballEventAudit,
    rs_batch_dir: Path,
    subject_id: str,
    timepoint_tag: str,
    rs_duration_sec: float = 300.0,
) -> List[Dict[str, Any]]:
    """
    '一鱼两吃' Lossless BDF Resting-State Splitter:
    Extracts 64-channel scalp EEG segments for:
      - `rs1` (Trigger 54 #1, pre-task rest)
      - `mt`  (Trigger 48, 5-min STOP mindfulness / relaxation audio)
      - `rs2` (Trigger 54 #2, post-task rest)
    Resets `first_samp = 0` cleanly and writes `<subj>_<wave>_<stage>.fif` into
    `rs_batch_dir/<timepoint_tag>/` so `preprocess_pipeline.py` & `analyze_rs_features.py`
    can process them with 100% compatibility and zero manual EEGLAB slicing!
    """
    exported: List[Dict[str, Any]] = []
    sfreq = float(raw_orig.info["sfreq"])
    total_dur = float(raw_orig.n_times - 1) / sfreq

    first_blk_t0 = event_audit.blocks[0].t_start_sec if event_audit.blocks else total_dur
    post_blks = [b.t_start_sec for b in event_audit.blocks if b.stage == "cr_post"]
    first_post_blk_t0 = min(post_blks) if post_blks else total_dur

    specs = [
        ("rs1", event_audit.rs1_onset_sec, first_blk_t0 - 2.0),
        ("mt", event_audit.mt_onset_sec, first_post_blk_t0 - 2.0),
        ("rs2", event_audit.rs2_onset_sec, total_dur),
    ]

    eeg_picks = mne.pick_types(raw_orig.info, eeg=True, exclude=[])
    if len(eeg_picks) == 0:
        return exported

    wave_subdir = rs_batch_dir / timepoint_tag
    wave_subdir.mkdir(parents=True, exist_ok=True)

    for stage_lbl, t_on, t_upper in specs:
        if t_on is None:
            continue
        t_start = max(0.0, float(t_on))
        t_end = min(t_start + float(rs_duration_sec), float(t_upper), total_dur)
        seg_dur = t_end - t_start
        if seg_dur < 60.0:
            continue

        s0 = int(round(t_start * sfreq))
        s1 = min(raw_orig.n_times, int(round(t_end * sfreq)))
        seg_data = raw_orig.get_data(picks=eeg_picks, start=s0, stop=s1)
        seg_info = mne.pick_info(raw_orig.info, sel=eeg_picks, copy=True)

        # Build clean zero-origin RawArray so downstream rsEEG annotations start cleanly at 0.0s
        with seg_info._unlock():
            seg_info["meas_date"] = None
        raw_seg = mne.io.RawArray(seg_data, seg_info, first_samp=0, verbose="ERROR")
        montage = mne.channels.make_standard_montage("standard_1020")
        raw_seg.set_montage(montage, match_case=False, on_missing="ignore")

        out_fname = f"{subject_id}_{timepoint_tag}_{stage_lbl}.fif"
        out_path = wave_subdir / out_fname
        raw_seg.save(str(out_path), overwrite=True, verbose="ERROR")

        exported.append({
            "stage": stage_lbl,
            "filename": out_fname,
            "filepath": str(out_path),
            "onset_in_bdf_sec": round(t_start, 2),
            "duration_sec": round(float((s1 - s0) / sfreq), 2),
        })

    return exported


def prepare_task_cropped_raw_and_qc(
    raw_orig: mne.io.BaseRaw,
    filepath: str,
    profile: ProjectProfile,
    event_audit: OddballEventAudit,
    meta: Optional[Dict[str, Any]] = None,
    buffer_sec: float = 18.0,
) -> Tuple[mne.io.BaseRaw, QCMetrics]:
    """
    1. Crops continuous recording to `[first_block_start - buffer_sec, last_block_end + buffer_sec]`
       (preserving physical signal continuity so 0.1 Hz FIR filter has ZERO splice ringing!).
    2. Evaluates channel & EMG quality strictly across the active Oddball blocks (so inter-block
       water/stretching breaks never cause false bad-channel or EMG rejection!).
    3. Attaches `BAD_break_interval` annotations over non-task breaks so Picard ICA trains
       exclusively on clean task-active brain + blink signals!
    """
    meta = meta or {}
    sfreq = float(raw_orig.info["sfreq"])
    total_dur = float(raw_orig.n_times - 1) / sfreq

    t_first = event_audit.blocks[0].t_start_sec
    t_last = event_audit.blocks[-1].t_end_sec
    crop_t0 = max(0.0, t_first - buffer_sec)
    crop_t1 = min(total_dur, t_last + buffer_sec)

    # Keep only EEG scalp channels for ERP cleaning (events are already extracted in event_audit!)
    eeg_picks = mne.pick_types(raw_orig.info, eeg=True, exclude=[])
    raw_task = raw_orig.copy().pick(eeg_picks).crop(tmin=crop_t0, tmax=crop_t1)

    # Build a temporary task-only concatenated Raw strictly for QC evaluation (excluding break intervals)
    blk_crops: List[mne.io.BaseRaw] = []
    blk_offsets: List[Tuple[float, float, float]] = []  # (concat_on, concat_end, orig_bdf_on)
    cum_dur = 0.0
    for blk in event_audit.blocks:
        bt0 = max(0.0, blk.t_start_sec - 2.0)
        bt1 = min(total_dur, blk.t_end_sec + 2.5)
        sub_r = raw_orig.copy().pick(eeg_picks).crop(tmin=bt0, tmax=bt1)
        with sub_r.info._unlock():
            sub_r.info["meas_date"] = None
        sub_clean = mne.io.RawArray(sub_r.get_data(), sub_r.info, first_samp=0, verbose="ERROR")
        montage = mne.channels.make_standard_montage(profile.montage_name)
        sub_clean.set_montage(montage, match_case=False, on_missing="ignore")
        d = sub_clean.n_times / sfreq
        blk_offsets.append((cum_dur, cum_dur + d, bt0))
        cum_dur += d
        blk_crops.append(sub_clean)

    raw_qc_only = mne.concatenate_raws(blk_crops, verbose="ERROR") if len(blk_crops) > 1 else blk_crops[0]
    qc = evaluate_raw_qc(raw_qc_only, filepath, profile, meta=meta)
    # Remove synthetic concatenation splice flags created only on the temporary QC object
    qc.flagged_segments = [s for s in qc.flagged_segments if s.label != "BAD_SPLICE"]
    qc.n_splice_jumps = 0
    qc.max_splice_jump_uv = 0.0

    # Eyes-Open Visual Oddball Protection:
    # Forehead peri-ocular leads (Fp1, Fp2, Fpz, AF7, AF8) naturally exhibit STD ~ 35-85 uV due to
    # normal eye blinks across a 25-min visual task. Keep them in the cap so Picard ICA + ICLabel
    # can accurately separate eye blinks, unless they are flat, disconnected, or >110 uV noisy!
    eog_forehead_leads = {"FP1", "FP2", "FPZ", "AF7", "AF8", "AF3", "AF4"}
    kept_bads: List[str] = []
    for bch in qc.bad_channels:
        rsn = qc.bad_channel_reasons.get(bch, "")
        idx_c = qc.ch_names.index(bch) if bch in qc.ch_names else -1
        if (
            bch.upper() in eog_forehead_leads
            and "全时段高幅值噪声异常" in rsn
            and idx_c >= 0
            and qc.ch_std_uv[idx_c] <= 110.0
            and qc.ch_max_corr[idx_c] >= 0.50
        ):
            qc.bad_channel_reasons.pop(bch, None)
            qc.warn_channels.append(bch)
            qc.warn_channel_reasons[bch] = f"前额眨眼高幅值保护 (STD={qc.ch_std_uv[idx_c]:.1f}µV，交由 Picard ICA 剥离眼电)"
        else:
            kept_bads.append(bch)
    qc.bad_channels = kept_bads

    # Map flagged task EMG/extreme segments back to uncropped BDF seconds -> cropped raw_task annotations
    mapped_segments: List[FlaggedSegment] = []
    for seg in qc.flagged_segments:
        seg_mid = seg.onset_sec + 0.5 * seg.duration_sec
        for c_on, c_end, orig_bt0 in blk_offsets:
            if c_on <= seg_mid <= c_end:
                bdf_onset = orig_bt0 + (seg.onset_sec - c_on)
                rel_to_crop = max(0.0, bdf_onset - crop_t0)
                mapped_segments.append(FlaggedSegment(
                    onset_sec=round(rel_to_crop, 2),
                    duration_sec=seg.duration_sec,
                    label=seg.label,
                    severity=seg.severity,
                    channels=seg.channels,
                    detail_zh=seg.detail_zh,
                ))
                break
    qc.flagged_segments = mapped_segments

    # Construct BAD_break_interval annotations in raw_task coordinate system
    # Note: if raw_task.info["meas_date"] is set, MNE Annotations with orig_time=meas_date expect
    # onset in uncropped BDF seconds (`crop_t0 + rel_sec`).
    ann_time_offset = float(raw_task.first_time) if raw_task.info["meas_date"] is not None else 0.0
    ann_onsets: List[float] = []
    ann_durs: List[float] = []
    ann_descs: List[str] = []

    # Pre-Block 1 buffer (leave 3.0s clean margin before first stimulus)
    pre_break_end = event_audit.blocks[0].t_start_sec - 3.0
    if pre_break_end > crop_t0 + 1.0:
        ann_onsets.append((crop_t0 - crop_t0) + ann_time_offset)
        ann_durs.append(pre_break_end - crop_t0)
        ann_descs.append("BAD_break_interval")

    # Inter-block breaks (leave 2.5s after last trial and 3.0s before next block's first trial)
    for bi in range(len(event_audit.blocks) - 1):
        brk_start = event_audit.blocks[bi].t_end_sec + 2.5
        brk_end = event_audit.blocks[bi + 1].t_start_sec - 3.0
        if brk_end > brk_start + 1.0:
            ann_onsets.append((brk_start - crop_t0) + ann_time_offset)
            ann_durs.append(brk_end - brk_start)
            ann_descs.append("BAD_break_interval")

    # Post-Block K buffer
    post_break_start = event_audit.blocks[-1].t_end_sec + 2.5
    if crop_t1 > post_break_start + 1.0:
        ann_onsets.append((post_break_start - crop_t0) + ann_time_offset)
        ann_durs.append(crop_t1 - post_break_start)
        ann_descs.append("BAD_break_interval")

    # Also attach mapped task EMG/extreme segments
    for seg in mapped_segments:
        ann_onsets.append(seg.onset_sec + ann_time_offset)
        ann_durs.append(seg.duration_sec)
        ann_descs.append(seg.label)

    if ann_onsets:
        raw_task.set_annotations(mne.Annotations(
            onset=ann_onsets,
            duration=ann_durs,
            description=ann_descs,
            orig_time=raw_task.info["meas_date"],
        ))

    return raw_task, qc
