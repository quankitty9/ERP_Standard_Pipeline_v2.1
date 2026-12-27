"""
ERP 4-Stage Component Quantification, Equal-Trial Bootstrap & Morlet ERSP Engine
================================================================================
Pure stateless mathematical operators for the Two-Choice Smoking Cue-Reactivity Oddball:
  - Stage 1 (`P200`, 150–250 ms, Fz/FCz/Cz):      Early automatic attentional capture
  - Stage 2 (`N200`, 200–320 ms, Fz/FCz/Cz):      dACC response conflict & inhibitory control
  - Stage 3 (`P300`, 300–500 ms, Pz/CPz/P1/P2):   Incentive salience allocation
  - Stage 4 (`LPP_early` 400–700 ms & `LPP_late` 700–1000 ms, CPz/Pz/Cz/CP1/CP2):
            Sustained craving engagement vs Mindfulness decentering/acceptance
  - Time-Frequency (`ERSP` via Morlet wavelets):
            Frontal Midline Theta (4–8 Hz, 200–500 ms) & Posterior Alpha ERD (8–13 Hz, 300–800 ms)
  - Psychometric Reliability:
            Standardized Measurement Error (`SME`, Luck et al., 2021) + 4:1 Equal-Trial Bootstrap
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import mne


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    tmin_s: float
    tmax_s: float
    primary_roi: Tuple[str, ...]
    fallback_roi: Tuple[str, ...]
    polarity: str               # "pos" or "neg"
    compute_latency: bool = True


ERP_COMPONENT_SPECS: Tuple[ComponentSpec, ...] = (
    ComponentSpec(
        name="P200",
        tmin_s=0.150,
        tmax_s=0.250,
        primary_roi=("Fz", "FCz", "Cz"),
        fallback_roi=("Fz", "Cz", "F3", "F4"),
        polarity="pos",
        compute_latency=True,
    ),
    ComponentSpec(
        name="N200",
        tmin_s=0.200,
        tmax_s=0.320,
        primary_roi=("Fz", "FCz", "Cz"),
        fallback_roi=("Fz", "Cz", "F3", "F4"),
        polarity="neg",
        compute_latency=True,
    ),
    ComponentSpec(
        name="P300",
        tmin_s=0.300,
        tmax_s=0.500,
        primary_roi=("Pz", "CPz", "P1", "P2"),
        fallback_roi=("Pz", "Cz", "P3", "P4"),
        polarity="pos",
        compute_latency=True,
    ),
    ComponentSpec(
        name="LPP_early",
        tmin_s=0.400,
        tmax_s=0.700,
        primary_roi=("CPz", "Pz", "Cz", "CP1", "CP2"),
        fallback_roi=("Pz", "Cz", "P3", "P4"),
        polarity="pos",
        compute_latency=False,
    ),
    ComponentSpec(
        name="LPP_late",
        tmin_s=0.700,
        tmax_s=1.000,
        primary_roi=("CPz", "Pz", "Cz", "CP1", "CP2"),
        fallback_roi=("Pz", "Cz", "P3", "P4"),
        polarity="pos",
        compute_latency=False,
    ),
    ComponentSpec(
        name="LPP_total",
        tmin_s=0.400,
        tmax_s=1.000,
        primary_roi=("CPz", "Pz", "Cz", "CP1", "CP2"),
        fallback_roi=("Pz", "Cz", "P3", "P4"),
        polarity="pos",
        compute_latency=True,
    ),
)


def resolve_roi_channels(ch_names: List[str], primary: Tuple[str, ...], fallback: Tuple[str, ...]) -> List[str]:
    """Resolve ROI electrode names case-insensitively with graceful sparse-cap fallback."""
    lookup = {c.upper(): c for c in ch_names}
    picked = [lookup[p.upper()] for p in primary if p.upper() in lookup]
    if picked:
        return picked
    return [lookup[f.upper()] for f in fallback if f.upper() in lookup]


def fractional_area_latency_ms(
    times_s: np.ndarray,
    wave_uv: np.ndarray,
    tmin_s: float,
    tmax_s: float,
    polarity: str = "pos",
    fraction: float = 0.50,
) -> float:
    """
    Compute noise-robust 50% Fractional Area Latency (Luck, 2014) in milliseconds.
    Rectifies waveform according to component polarity; falls back to unweighted extremum if flat.
    """
    mask = (times_s >= tmin_s) & (times_s <= tmax_s)
    if np.sum(mask) < 3:
        return np.nan
    t_win = times_s[mask] * 1000.0
    w_win = wave_uv[mask]

    rect = np.maximum(0.0, w_win) if polarity == "pos" else np.maximum(0.0, -w_win)
    tot_area = float(np.sum(rect))
    if tot_area <= 1e-9:
        idx = int(np.argmax(w_win) if polarity == "pos" else np.argmin(w_win))
        return round(float(t_win[idx]), 2)

    cum = np.cumsum(rect)
    target = fraction * tot_area
    idx_hi = int(np.searchsorted(cum, target))
    if idx_hi <= 0:
        return round(float(t_win[0]), 2)
    if idx_hi >= len(t_win):
        return round(float(t_win[-1]), 2)

    c0, c1 = float(cum[idx_hi - 1]), float(cum[idx_hi])
    w_interp = (target - c0) / max(1e-12, c1 - c0)
    lat_ms = float(t_win[idx_hi - 1] + w_interp * (t_win[idx_hi] - t_win[idx_hi - 1]))
    return round(lat_ms, 2)


def select_stage_track_epochs(
    epochs: mne.Epochs,
    stage: str,
    condition: str,
    track: str = "corr",
) -> Optional[mne.Epochs]:
    """
    Select clean epochs for `(stage, condition, track)`:
      - `stage`: "cr_pre", "cr_post", or "cr_all"
      - `condition`: "smoking" or "neutral"
      - `track`:
          * "corr"    -> strictly Trigger 51 (`correct` response only)
          * "allresp" -> Trigger 51 + Trigger 52 (`correct` + `incorrect`, rescues key-reversal blocks!)
    """
    if len(epochs) == 0:
        return None

    allowed_outcomes = ("correct",) if track == "corr" else ("correct", "incorrect")
    stages = ("cr_pre", "cr_post") if stage == "cr_all" else (stage,)

    wanted_keys = [
        f"{st}/{condition}/{outc}"
        for st in stages
        for outc in allowed_outcomes
        if f"{st}/{condition}/{outc}" in epochs.event_id
    ]
    if not wanted_keys:
        return None
    sub = epochs[wanted_keys]
    return sub if len(sub) > 0 else None


def quantify_stage_erp_components(
    epochs: mne.Epochs,
    stage: str,
    track: str = "corr",
    n_boot: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Quantify all 6 ERP component windows (`P200, N200, P300, LPP_early, LPP_late, LPP_total`),
    Standardized Measurement Error (`SME`), 50% Fractional Area Latency, and 4:1 Equal-Trial
    Bootstrap `ΔCue` calibration for a given stage (`cr_pre` / `cr_post` / `cr_all`) and track.
    """
    ep_smk = select_stage_track_epochs(epochs, stage=stage, condition="smoking", track=track)
    ep_neu = select_stage_track_epochs(epochs, stage=stage, condition="neutral", track=track)

    n_smk = len(ep_smk) if ep_smk is not None else 0
    n_neu = len(ep_neu) if ep_neu is not None else 0

    scalars: Dict[str, float] = {
        "n_clean_smoking": int(n_smk),
        "n_clean_neutral": int(n_neu),
    }
    long_rows: List[Dict[str, Any]] = []
    evoked_dict: Dict[str, Optional[np.ndarray]] = {"smoking": None, "neutral": None, "diff": None}

    if n_smk < 3 or n_neu < 3:
        for spec in ERP_COMPONENT_SPECS:
            cn = spec.name
            scalars[f"{cn}_smk_uv"] = np.nan
            scalars[f"{cn}_neu_uv"] = np.nan
            scalars[f"dCue_{cn}_uv"] = np.nan
            scalars[f"dCue_{cn}_boot_uv"] = np.nan
            scalars[f"sme_dCue_{cn}_uv"] = np.nan
            if spec.compute_latency:
                scalars[f"{cn}_smk_lat50_ms"] = np.nan
                scalars[f"{cn}_neu_lat50_ms"] = np.nan
                scalars[f"dCue_{cn}_lat50_ms"] = np.nan
        return {"scalars": scalars, "long_rows": long_rows, "evoked_uv": evoked_dict, "times_s": epochs.times}

    eeg_picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    eeg_names = [epochs.ch_names[i] for i in eeg_picks]
    times_s = epochs.times

    # Shape: (n_trials, n_eeg, n_times) in microvolts (uV)
    data_smk_uv = ep_smk.get_data(picks=eeg_picks, units="uV")
    data_neu_uv = ep_neu.get_data(picks=eeg_picks, units="uV")

    evk_smk = np.mean(data_smk_uv, axis=0)
    evk_neu = np.mean(data_neu_uv, axis=0)
    evk_diff = evk_smk - evk_neu
    evoked_dict = {"smoking": evk_smk, "neutral": evk_neu, "diff": evk_diff}

    rng = np.random.default_rng(seed)
    k_match = min(n_smk, n_neu)

    for spec in ERP_COMPONENT_SPECS:
        cn = spec.name
        roi_chs = resolve_roi_channels(eeg_names, spec.primary_roi, spec.fallback_roi)
        if not roi_chs:
            continue
        ch_idxs = [eeg_names.index(c) for c in roi_chs]
        t_mask = (times_s >= spec.tmin_s) & (times_s <= spec.tmax_s)

        # Single-trial ROI mean amplitudes: shape (n_trials,)
        trial_smk_amp = np.mean(data_smk_uv[:, ch_idxs, :][:, :, t_mask], axis=(1, 2))
        trial_neu_amp = np.mean(data_neu_uv[:, ch_idxs, :][:, :, t_mask], axis=(1, 2))

        smk_mean = float(np.mean(trial_smk_amp))
        neu_mean = float(np.mean(trial_neu_amp))
        dcue = smk_mean - neu_mean

        # Analytical Standardized Measurement Error (SME, Luck et al., 2021)
        sme_smk = float(np.std(trial_smk_amp, ddof=1) / np.sqrt(n_smk)) if n_smk >= 2 else np.nan
        sme_neu = float(np.std(trial_neu_amp, ddof=1) / np.sqrt(n_neu)) if n_neu >= 2 else np.nan
        sme_dcue = float(np.sqrt(sme_smk**2 + sme_neu**2)) if (np.isfinite(sme_smk) and np.isfinite(sme_neu)) else np.nan

        # Within-session trial-level Hedges' g (Smoking vs Neutral)
        s_pool = np.sqrt(
            ((n_smk - 1) * np.var(trial_smk_amp, ddof=1) + (n_neu - 1) * np.var(trial_neu_amp, ddof=1))
            / max(1, n_smk + n_neu - 2)
        )
        j_corr = 1.0 - (3.0 / max(4.0, 4.0 * (n_smk + n_neu) - 9.0))
        g_cue = float(j_corr * dcue / s_pool) if s_pool > 1e-9 else np.nan

        # 4:1 Equal-Trial Subsampling Bootstrap (`k_match` trials from both pools)
        boot_diffs = np.empty(n_boot, dtype=float)
        for bi in range(n_boot):
            sub_s = trial_smk_amp if n_smk == k_match else rng.choice(trial_smk_amp, size=k_match, replace=False)
            sub_n = trial_neu_amp if n_neu == k_match else rng.choice(trial_neu_amp, size=k_match, replace=False)
            boot_diffs[bi] = np.mean(sub_s) - np.mean(sub_n)
        dcue_boot = float(np.mean(boot_diffs))

        # ROI averaged waveforms for 50% fractional area latency
        roi_wave_smk = np.mean(evk_smk[ch_idxs, :], axis=0)
        roi_wave_neu = np.mean(evk_neu[ch_idxs, :], axis=0)
        roi_wave_diff = roi_wave_smk - roi_wave_neu

        scalars[f"{cn}_smk_uv"] = round(smk_mean, 4)
        scalars[f"{cn}_neu_uv"] = round(neu_mean, 4)
        scalars[f"dCue_{cn}_uv"] = round(dcue, 4)
        scalars[f"dCue_{cn}_boot_uv"] = round(dcue_boot, 4)
        scalars[f"sme_dCue_{cn}_uv"] = round(sme_dcue, 4) if np.isfinite(sme_dcue) else np.nan
        scalars[f"hedges_g_cue_{cn}"] = round(g_cue, 4) if np.isfinite(g_cue) else np.nan

        lat_s = np.nan
        lat_n = np.nan
        lat_diff = np.nan
        if spec.compute_latency:
            lat_s = fractional_area_latency_ms(times_s, roi_wave_smk, spec.tmin_s, spec.tmax_s, spec.polarity)
            lat_n = fractional_area_latency_ms(times_s, roi_wave_neu, spec.tmin_s, spec.tmax_s, spec.polarity)
            lat_diff = fractional_area_latency_ms(times_s, roi_wave_diff, spec.tmin_s, spec.tmax_s, spec.polarity)
            scalars[f"{cn}_smk_lat50_ms"] = lat_s
            scalars[f"{cn}_neu_lat50_ms"] = lat_n
            scalars[f"dCue_{cn}_lat50_ms"] = lat_diff

        long_rows.append({
            "stage": stage,
            "track": track,
            "component": cn,
            "window_ms": f"{int(spec.tmin_s*1000)}-{int(spec.tmax_s*1000)}",
            "roi_channels": "+".join(roi_chs),
            "n_smoking": n_smk,
            "n_neutral": n_neu,
            "smoking_mean_uv": round(smk_mean, 4),
            "neutral_mean_uv": round(neu_mean, 4),
            "dCue_mean_uv": round(dcue, 4),
            "dCue_boot_matched_uv": round(dcue_boot, 4),
            "sme_dCue_uv": round(sme_dcue, 4) if np.isfinite(sme_dcue) else np.nan,
            "hedges_g_cue": round(g_cue, 4) if np.isfinite(g_cue) else np.nan,
            "smoking_lat50_ms": lat_s,
            "neutral_lat50_ms": lat_n,
        })

    return {
        "scalars": scalars,
        "long_rows": long_rows,
        "evoked_uv": evoked_dict,
        "eeg_names": eeg_names,
        "times_s": times_s,
    }


def quantify_stage_ersp_tfr(
    epochs: mne.Epochs,
    stage: str,
    track: str = "corr",
) -> Dict[str, Any]:
    """
    Compute single-trial Induced + Evoked Morlet Wavelet Time-Frequency Power (`ERSP` in dB
    relative to `[-180, -30] ms` pre-stimulus baseline):
      1. `fmt_theta_ersp_db` (`4–8 Hz`, `200–500 ms`, `Fz/FCz/Cz`): Frontal Midline Theta conflict control
      2. `post_alpha_erd_db` (`8–13 Hz`, `300–800 ms`, `Pz/POz/Oz/PO3/PO4`): Posterior Alpha suppression
    Also returns the 2D frontal `ΔERSP (Smoking - Neutral)` matrix for visualization!
    """
    ep_smk = select_stage_track_epochs(epochs, stage=stage, condition="smoking", track=track)
    ep_neu = select_stage_track_epochs(epochs, stage=stage, condition="neutral", track=track)

    nan_scalars = {
        "fmt_theta_smk_db": np.nan,
        "fmt_theta_neu_db": np.nan,
        "dCue_fmt_theta_db": np.nan,
        "post_alpha_smk_db": np.nan,
        "post_alpha_neu_db": np.nan,
        "dCue_post_alpha_db": np.nan,
    }
    if ep_smk is None or ep_neu is None or len(ep_smk) < 5 or len(ep_neu) < 5:
        return {"scalars": nan_scalars, "freqs": None, "times_s": epochs.times, "frontal_diff_db": None}

    eeg_picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    eeg_names = [epochs.ch_names[i] for i in eeg_picks]

    frontal_chs = resolve_roi_channels(eeg_names, ("Fz", "FCz", "Cz"), ("Fz", "Cz", "F3", "F4"))
    post_chs = resolve_roi_channels(eeg_names, ("Pz", "POz", "Oz", "PO3", "PO4"), ("Pz", "O1", "O2"))
    union_chs = sorted(set(frontal_chs + post_chs))
    if not union_chs:
        return {"scalars": nan_scalars, "freqs": None, "times_s": epochs.times, "frontal_diff_db": None}

    ch_picks = [epochs.ch_names.index(c) for c in union_chs]
    freqs = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.5, 11.0, 12.5, 15.0, 18.0, 22.0, 26.0], dtype=float)
    n_cycles = np.clip(freqs / 2.0, 2.0, 7.0)
    sfreq = float(epochs.info["sfreq"])
    times_s = epochs.times

    # Compute average induced power across trials: shape (n_union_chs, n_freqs, n_times)
    pow_smk = mne.time_frequency.tfr_array_morlet(
        ep_smk.get_data(picks=ch_picks),
        sfreq=sfreq,
        freqs=freqs,
        n_cycles=n_cycles,
        output="avg_power",
        verbose="ERROR",
    )
    pow_neu = mne.time_frequency.tfr_array_morlet(
        ep_neu.get_data(picks=ch_picks),
        sfreq=sfreq,
        freqs=freqs,
        n_cycles=n_cycles,
        output="avg_power",
        verbose="ERROR",
    )

    b_mask = (times_s >= -0.180) & (times_s <= -0.030)
    if np.sum(b_mask) < 3:
        b_mask = times_s < 0.0

    base_smk = np.mean(pow_smk[:, :, b_mask], axis=-1, keepdims=True) + 1e-30
    base_neu = np.mean(pow_neu[:, :, b_mask], axis=-1, keepdims=True) + 1e-30

    db_smk = 10.0 * np.log10(np.maximum(pow_smk, 1e-30) / base_smk)
    db_neu = 10.0 * np.log10(np.maximum(pow_neu, 1e-30) / base_neu)

    f_idxs = [union_chs.index(c) for c in frontal_chs]
    p_idxs = [union_chs.index(c) for c in post_chs]

    theta_fmask = (freqs >= 4.0) & (freqs <= 8.0)
    theta_tmask = (times_s >= 0.200) & (times_s <= 0.500)

    alpha_fmask = (freqs >= 8.0) & (freqs <= 13.0)
    alpha_tmask = (times_s >= 0.300) & (times_s <= 0.800)

    fmt_s = float(np.mean(db_smk[f_idxs][:, theta_fmask][:, :, theta_tmask])) if f_idxs else np.nan
    fmt_n = float(np.mean(db_neu[f_idxs][:, theta_fmask][:, :, theta_tmask])) if f_idxs else np.nan
    dcue_fmt = (fmt_s - fmt_n) if (np.isfinite(fmt_s) and np.isfinite(fmt_n)) else np.nan

    alp_s = float(np.mean(db_smk[p_idxs][:, alpha_fmask][:, :, alpha_tmask])) if p_idxs else np.nan
    alp_n = float(np.mean(db_neu[p_idxs][:, alpha_fmask][:, :, alpha_tmask])) if p_idxs else np.nan
    dcue_alp = (alp_s - alp_n) if (np.isfinite(alp_s) and np.isfinite(alp_n)) else np.nan

    frontal_diff_2d = np.mean(db_smk[f_idxs] - db_neu[f_idxs], axis=0) if f_idxs else None

    return {
        "scalars": {
            "fmt_theta_smk_db": round(fmt_s, 4) if np.isfinite(fmt_s) else np.nan,
            "fmt_theta_neu_db": round(fmt_n, 4) if np.isfinite(fmt_n) else np.nan,
            "dCue_fmt_theta_db": round(dcue_fmt, 4) if np.isfinite(dcue_fmt) else np.nan,
            "post_alpha_smk_db": round(alp_s, 4) if np.isfinite(alp_s) else np.nan,
            "post_alpha_neu_db": round(alp_n, 4) if np.isfinite(alp_n) else np.nan,
            "dCue_post_alpha_db": round(dcue_alp, 4) if np.isfinite(dcue_alp) else np.nan,
        },
        "freqs": freqs,
        "times_s": times_s,
        "frontal_diff_db": frontal_diff_2d,
    }


def quantify_stage_itpc_and_task_ispc(
    epochs: mne.Epochs,
    stage: str,
    track: str = "corr",
    n_boot: int = 40,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Quantify Paper 3 Phase-Resetting & Transient Task Connectivity metrics with strict
    4:1 Equal-Trial Subsampling & Vinck (2010) Pairwise Phase Consistency (PPC) debiasing:
      1. Stimulus-locked Frontal Midline Theta (`4–8 Hz`, `150–450 ms`, `Fz/FCz/Cz`) ITPC & PPC
      2. Stimulus-locked Posterior Alpha (`8–13 Hz`, `100–350 ms`) ITPC
      3. Cue-evoked Transient Conflict-to-Control Phase Sync (`Task ISPC`, baseline-corrected
         relative to `[-180, -30] ms`, `4–8 Hz`, `200–550 ms`):
           - `FCz/Fz <-> dlPFC (F3/F4)` (`task_ispc_theta_fc_dlpfc`)
           - `FCz/Fz <-> Parietal (Pz/CPz/P3/P4)` (`task_ispc_theta_fp`)
    """
    nan_scalars = {
        "fmt_theta_itpc_smk": np.nan,
        "fmt_theta_itpc_neu": np.nan,
        "dCue_fmt_theta_itpc": np.nan,
        "dCue_fmt_theta_ppc": np.nan,
        "post_alpha_itpc_smk": np.nan,
        "post_alpha_itpc_neu": np.nan,
        "dCue_post_alpha_itpc": np.nan,
        "task_ispc_theta_fc_dlpfc_smk": np.nan,
        "task_ispc_theta_fc_dlpfc_neu": np.nan,
        "dCue_task_ispc_theta_fc_dlpfc": np.nan,
        "task_ispc_theta_fp_smk": np.nan,
        "task_ispc_theta_fp_neu": np.nan,
        "dCue_task_ispc_theta_fp": np.nan,
    }
    ep_smk = select_stage_track_epochs(epochs, stage=stage, condition="smoking", track=track)
    ep_neu = select_stage_track_epochs(epochs, stage=stage, condition="neutral", track=track)
    if ep_smk is None or ep_neu is None or len(ep_smk) < 6 or len(ep_neu) < 6:
        return {"scalars": nan_scalars}

    eeg_picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    eeg_names = [epochs.ch_names[i] for i in eeg_picks]

    fc_chs = resolve_roi_channels(eeg_names, ("FCz", "Fz", "Cz"), ("Fz", "Cz"))
    seed_chs = resolve_roi_channels(eeg_names, ("FCz",), ("Fz", "Cz"))
    dlpfc_chs = resolve_roi_channels(eeg_names, ("F3", "F4", "AF3", "AF4"), ("F3", "F4"))
    par_chs = resolve_roi_channels(eeg_names, ("Pz", "CPz", "P3", "P4"), ("Pz", "P3", "P4"))
    post_chs = resolve_roi_channels(eeg_names, ("Pz", "POz", "Oz", "PO3", "PO4"), ("Pz", "O1", "O2"))

    union_chs = sorted(set(fc_chs + seed_chs + dlpfc_chs + par_chs + post_chs))
    if not union_chs:
        return {"scalars": nan_scalars}

    ch_picks = [epochs.ch_names.index(c) for c in union_chs]
    freqs = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.5, 11.0, 12.5], dtype=float)
    n_cycles = np.clip(freqs / 2.0, 2.0, 6.0)
    sfreq = float(epochs.info["sfreq"])
    times_s = epochs.times

    c_smk = mne.time_frequency.tfr_array_morlet(
        ep_smk.get_data(picks=ch_picks), sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose="ERROR"
    )
    c_neu = mne.time_frequency.tfr_array_morlet(
        ep_neu.get_data(picks=ch_picks), sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose="ERROR"
    )

    # Unit phase phasors: shape (n_trials, n_chs, n_freqs, n_times)
    u_smk = c_smk / (np.abs(c_smk) + 1e-30)
    u_neu = c_neu / (np.abs(c_neu) + 1e-30)

    n_s, n_n = u_smk.shape[0], u_neu.shape[0]
    k_match = min(n_s, n_n)
    rng = np.random.default_rng(seed)

    th_f = (freqs >= 4.0) & (freqs <= 8.0)
    al_f = (freqs >= 8.0) & (freqs <= 13.0)
    itpc_th_t = (times_s >= 0.150) & (times_s <= 0.450)
    itpc_al_t = (times_s >= 0.100) & (times_s <= 0.350)
    ispc_t = (times_s >= 0.200) & (times_s <= 0.550)
    base_t = (times_s >= -0.180) & (times_s <= -0.030)
    if np.sum(base_t) < 3:
        base_t = times_s < 0.0

    fc_idx = [union_chs.index(c) for c in fc_chs]
    post_idx = [union_chs.index(c) for c in post_chs]
    seed_idx = union_chs.index(seed_chs[0]) if seed_chs else fc_idx[0]
    dlpfc_idx = [union_chs.index(c) for c in dlpfc_chs if union_chs.index(c) != seed_idx]
    par_idx = [union_chs.index(c) for c in par_chs if union_chs.index(c) != seed_idx]

    # Exact unbiased Pairwise Phase Consistency (PPC) on full trial pools
    itpc2_full_s = np.abs(np.mean(u_smk[:, fc_idx][:, :, th_f][:, :, :, itpc_th_t], axis=0)) ** 2
    itpc2_full_n = np.abs(np.mean(u_neu[:, fc_idx][:, :, th_f][:, :, :, itpc_th_t], axis=0)) ** 2
    ppc_s = float(np.mean((n_s * itpc2_full_s - 1.0) / max(1, n_s - 1)))
    ppc_n = float(np.mean((n_n * itpc2_full_n - 1.0) / max(1, n_n - 1)))

    # Equal-trial subsampling (`k_match` from both conditions) for bias-free ITPC & Task ISPC
    def _single_pool_metrics(u_pool: np.ndarray) -> Tuple[float, float, float, float]:
        # u_pool: (k_match, n_chs, n_freqs, n_times)
        itpc_mat = np.abs(np.mean(u_pool, axis=0))
        v_fmt_itpc = float(np.mean(itpc_mat[fc_idx][:, th_f][:, :, itpc_th_t])) if fc_idx else np.nan
        v_alp_itpc = float(np.mean(itpc_mat[post_idx][:, al_f][:, :, itpc_al_t])) if post_idx else np.nan

        u_seed = u_pool[:, seed_idx : seed_idx + 1, th_f, :]  # (k, 1, F_th, T)
        if dlpfc_idx:
            du_dl = u_seed * np.conj(u_pool[:, dlpfc_idx][:, :, th_f, :])
            ispc_dl = np.abs(np.mean(du_dl, axis=0))  # (n_dl, F_th, T)
            v_ispc_dl = float(np.mean(ispc_dl[:, :, ispc_t]) - np.mean(ispc_dl[:, :, base_t]))
        else:
            v_ispc_dl = np.nan

        if par_idx:
            du_fp = u_seed * np.conj(u_pool[:, par_idx][:, :, th_f, :])
            ispc_fp = np.abs(np.mean(du_fp, axis=0))
            v_ispc_fp = float(np.mean(ispc_fp[:, :, ispc_t]) - np.mean(ispc_fp[:, :, base_t]))
        else:
            v_ispc_fp = np.nan

        return v_fmt_itpc, v_alp_itpc, v_ispc_dl, v_ispc_fp

    n_draws_s = 1 if n_s == k_match else n_boot
    n_draws_n = 1 if n_n == k_match else n_boot

    s_draws = [
        _single_pool_metrics(u_smk if n_s == k_match else u_smk[rng.choice(n_s, size=k_match, replace=False)])
        for _ in range(n_draws_s)
    ]
    n_draws = [
        _single_pool_metrics(u_neu if n_n == k_match else u_neu[rng.choice(n_n, size=k_match, replace=False)])
        for _ in range(n_draws_n)
    ]

    s_mean = np.nanmean(np.asarray(s_draws, dtype=float), axis=0)
    n_mean = np.nanmean(np.asarray(n_draws, dtype=float), axis=0)
    diff_m = s_mean - n_mean

    return {
        "scalars": {
            "fmt_theta_itpc_smk": round(float(s_mean[0]), 4) if np.isfinite(s_mean[0]) else np.nan,
            "fmt_theta_itpc_neu": round(float(n_mean[0]), 4) if np.isfinite(n_mean[0]) else np.nan,
            "dCue_fmt_theta_itpc": round(float(diff_m[0]), 4) if np.isfinite(diff_m[0]) else np.nan,
            "dCue_fmt_theta_ppc": round(ppc_s - ppc_n, 4),
            "post_alpha_itpc_smk": round(float(s_mean[1]), 4) if np.isfinite(s_mean[1]) else np.nan,
            "post_alpha_itpc_neu": round(float(n_mean[1]), 4) if np.isfinite(n_mean[1]) else np.nan,
            "dCue_post_alpha_itpc": round(float(diff_m[1]), 4) if np.isfinite(diff_m[1]) else np.nan,
            "task_ispc_theta_fc_dlpfc_smk": round(float(s_mean[2]), 4) if np.isfinite(s_mean[2]) else np.nan,
            "task_ispc_theta_fc_dlpfc_neu": round(float(n_mean[2]), 4) if np.isfinite(n_mean[2]) else np.nan,
            "dCue_task_ispc_theta_fc_dlpfc": round(float(diff_m[2]), 4) if np.isfinite(diff_m[2]) else np.nan,
            "task_ispc_theta_fp_smk": round(float(s_mean[3]), 4) if np.isfinite(s_mean[3]) else np.nan,
            "task_ispc_theta_fp_neu": round(float(n_mean[3]), 4) if np.isfinite(n_mean[3]) else np.nan,
            "dCue_task_ispc_theta_fp": round(float(diff_m[3]), 4) if np.isfinite(diff_m[3]) else np.nan,
        }
    }


def extract_response_locked_beta_and_single_trials(
    epochs: mne.Epochs,
    batch_name: str,
    recording_uid: str,
    subject_id: str,
    timepoint_tag: str,
) -> Dict[str, Any]:
    """
    Simultaneously extract:
      1. Response-locked Motor Cortex (`C3/C4/Cz`, `13–30 Hz`) Beta ERD (`[RT-150, RT+50] ms`)
         and Post-Movement Beta Rebound (`PMBR`, `[RT+120, min(RT+480, 980)] ms`) across
         `cr_pre`, `cr_post`, and `cr_all` on correct key-press trials (`Trigger 51`) —
         avoiding rare-error `ERN` attrition!
      2. Complete Single-Trial Neuro-Behavioral DataFrame (`df_trials`) for Paper 3 (`EEG-HDDM`
         / `brms::wiener` / `HSSM`), with both raw and within-visit z-scored neural regressors.
    """
    empty_stage_beta = {
        st: {
            "motor_beta_erd_smk_db": np.nan,
            "motor_beta_erd_neu_db": np.nan,
            "dCue_motor_beta_erd_db": np.nan,
            "motor_pmbr_smk_db": np.nan,
            "motor_pmbr_neu_db": np.nan,
            "dCue_motor_pmbr_db": np.nan,
        }
        for st in ("cr_pre", "cr_post", "cr_all")
    }
    if len(epochs) == 0 or epochs.metadata is None or len(epochs.metadata) != len(epochs):
        return {"stage_beta_scalars": empty_stage_beta, "df_trials": pd.DataFrame()}

    meta = epochs.metadata.reset_index(drop=True).copy()
    eeg_picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    eeg_names = [epochs.ch_names[i] for i in eeg_picks]
    times_s = epochs.times
    sfreq = float(epochs.info["sfreq"])
    n_ep = len(epochs)

    fc_chs = resolve_roi_channels(eeg_names, ("Fz", "FCz", "Cz"), ("Fz", "Cz"))
    seed_chs = resolve_roi_channels(eeg_names, ("FCz",), ("Fz", "Cz"))
    dlpfc_chs = resolve_roi_channels(eeg_names, ("F3", "F4"), ("AF3", "AF4", "F3", "F4"))
    pz_chs = resolve_roi_channels(eeg_names, ("CPz", "Pz", "Cz", "CP1", "CP2"), ("Pz", "Cz"))
    post_chs = resolve_roi_channels(eeg_names, ("Pz", "POz", "Oz", "PO3", "PO4"), ("Pz", "O1", "O2"))
    motor_chs = resolve_roi_channels(eeg_names, ("C3", "C4", "Cz"), ("Cz", "FCz", "CPz"))

    union_chs = sorted(set(fc_chs + seed_chs + dlpfc_chs + pz_chs + post_chs + motor_chs))
    if not union_chs:
        return {"stage_beta_scalars": empty_stage_beta, "df_trials": pd.DataFrame()}

    ch_picks = [epochs.ch_names.index(c) for c in union_chs]
    data_uv = epochs.get_data(picks=ch_picks, units="uV")  # (n_ep, n_union, n_times)

    # 1. Single-trial time-domain ERP amplitudes (uV)
    fc_i = [union_chs.index(c) for c in fc_chs]
    pz_i = [union_chs.index(c) for c in pz_chs]
    n2_t = (times_s >= 0.200) & (times_s <= 0.320)
    p3_t = (times_s >= 0.300) & (times_s <= 0.500)
    lpp_t = (times_s >= 0.400) & (times_s <= 1.000)

    st_n200 = np.mean(data_uv[:, fc_i, :][:, :, n2_t], axis=(1, 2)) if fc_i else np.full(n_ep, np.nan)
    st_p300 = np.mean(data_uv[:, pz_i, :][:, :, p3_t], axis=(1, 2)) if pz_i else np.full(n_ep, np.nan)
    st_lpp = np.mean(data_uv[:, pz_i, :][:, :, lpp_t], axis=(1, 2)) if pz_i else np.full(n_ep, np.nan)

    # 2. Single vectorized Morlet TFR pass across compact ROI union
    freqs = np.array([4.5, 6.0, 7.5, 9.5, 11.5, 15.0, 18.5, 22.5, 26.5], dtype=float)
    n_cycles = np.clip(freqs / 2.0, 2.0, 6.5)
    tfr_c = mne.time_frequency.tfr_array_morlet(
        data_uv, sfreq=sfreq, freqs=freqs, n_cycles=n_cycles, output="complex", verbose="ERROR"
    )
    pow_tr = np.abs(tfr_c) ** 2  # (n_ep, n_union, n_freqs, n_times)
    u_tr = tfr_c / (np.abs(tfr_c) + 1e-30)

    # Condition-mean pre-stimulus [-180, -30] ms baseline avoids single-trial ratio skew (Cohen, 2014)
    base_t = (times_s >= -0.180) & (times_s <= -0.030)
    if np.sum(base_t) < 3:
        base_t = times_s < 0.0
    mean_base = np.mean(pow_tr[:, :, :, base_t], axis=(0, 3), keepdims=True) + 1e-24  # (1, n_union, n_freqs, 1)
    db_tr = 10.0 * np.log10(np.maximum(pow_tr, 1e-24) / mean_base)

    th_f = (freqs >= 4.0) & (freqs <= 8.0)
    al_f = (freqs >= 8.0) & (freqs <= 13.0)
    be_f = (freqs >= 13.0) & (freqs <= 30.0)

    fmt_t = (times_s >= 0.200) & (times_s <= 0.500)
    pre_al_t = (times_s >= -0.190) & (times_s <= -0.020)

    post_i = [union_chs.index(c) for c in post_chs]
    mot_i = [union_chs.index(c) for c in motor_chs]
    seed_i = union_chs.index(seed_chs[0]) if seed_chs else fc_i[0]
    dlpfc_i = [union_chs.index(c) for c in dlpfc_chs if union_chs.index(c) != seed_i]

    st_fmt_db = np.mean(db_tr[:, fc_i][:, :, th_f][:, :, :, fmt_t], axis=(1, 2, 3)) if fc_i else np.full(n_ep, np.nan)
    st_pre_alp_db = np.mean(db_tr[:, post_i][:, :, al_f][:, :, :, pre_al_t], axis=(1, 2, 3)) if post_i else np.full(n_ep, np.nan)

    if dlpfc_i:
        # Single-trial instantaneous phase alignment cos(phi_seed - phi_dlpfc) over [200, 500] ms
        phase_prod = np.real(u_tr[:, seed_i : seed_i + 1, th_f, :][:, :, :, fmt_t] * np.conj(u_tr[:, dlpfc_i][:, :, th_f, :][:, :, :, fmt_t]))
        st_ispc_dl = np.mean(phase_prod, axis=(1, 2, 3))
    else:
        st_ispc_dl = np.zeros(n_ep, dtype=float)

    # 3. Dynamic Response-Aligned Motor Beta ERD & Post-Movement Beta Rebound (PMBR)
    rt_ms_arr = pd.to_numeric(meta.get("rt_ms", pd.Series(np.nan, index=meta.index)), errors="coerce").to_numpy(dtype=float)
    st_erd_beta = np.full(n_ep, np.nan, dtype=float)
    st_pmbr_beta = np.full(n_ep, np.nan, dtype=float)

    if mot_i:
        mot_beta_ts = np.mean(db_tr[:, mot_i][:, :, be_f, :], axis=(1, 2))  # (n_ep, n_times)
        for idx_e in range(n_ep):
            rt_m = rt_ms_arr[idx_e]
            if not np.isfinite(rt_m) or rt_m < 140.0 or rt_m > 880.0:
                continue
            rt_s = rt_m / 1000.0
            erd_m = (times_s >= max(0.04, rt_s - 0.150)) & (times_s <= min(0.98, rt_s + 0.050))
            pmbr_m = (times_s >= rt_s + 0.120) & (times_s <= min(0.99, rt_s + 0.480))
            if np.sum(erd_m) >= 3:
                st_erd_beta[idx_e] = float(np.mean(mot_beta_ts[idx_e, erd_m]))
            if np.sum(pmbr_m) >= 5:
                st_pmbr_beta[idx_e] = float(np.mean(mot_beta_ts[idx_e, pmbr_m]))

    # Build standardized Single-Trial DataFrame
    resp_out = meta.get("resp_outcome", pd.Series("correct", index=meta.index)).astype(str).str.lower()
    choice_acc = np.where(resp_out == "correct", 1.0, np.where(resp_out == "incorrect", 0.0, np.nan))
    cond_ser = meta.get("condition", pd.Series("", index=meta.index)).astype(str).str.lower()
    stage_ser = meta.get("stage", pd.Series("cr_pre", index=meta.index)).astype(str).str.lower()
    key_rev_ser = meta.get("block_key_reversed", pd.Series(False, index=meta.index)).astype(bool)

    df_trials = pd.DataFrame({
        "batch_folder": batch_name,
        "clean_recording_id": recording_uid,
        "subject_id": subject_id,
        "timepoint_tag": timepoint_tag,
        "trial_idx": meta.get("trial_idx", np.arange(1, n_ep + 1)),
        "block_num": meta.get("block_num", 1),
        "stage": stage_ser,
        "condition": cond_ser,
        "cue_is_smoking": (cond_ser == "smoking").astype(int),
        "resp_outcome": resp_out,
        "choice_acc": choice_acc,
        "rt_ms": np.round(rt_ms_arr, 2),
        "rt_sec": np.round(rt_ms_arr / 1000.0, 5),
        "block_key_reversed": key_rev_ser,
        "st_N200_uv": np.round(st_n200, 4),
        "st_P300_uv": np.round(st_p300, 4),
        "st_LPP_uv": np.round(st_lpp, 4),
        "st_FMT_theta_db": np.round(st_fmt_db, 4),
        "st_ISPC_theta_fc_dlpfc": np.round(st_ispc_dl, 4),
        "st_motor_ERD_beta_db": np.round(st_erd_beta, 4),
        "st_PMBR_beta_db": np.round(st_pmbr_beta, 4),
        "st_prestim_alpha_db": np.round(st_pre_alp_db, 4),
    })

    # Within-visit z-scoring for direct hierarchical regression (`HDDMRegressor` / `brms` / `ddm_computational_engine`)
    for zcol in ("st_N200_uv", "st_P300_uv", "st_LPP_uv", "st_FMT_theta_db", "st_ISPC_theta_fc_dlpfc", "st_PMBR_beta_db", "st_prestim_alpha_db"):
        vals = df_trials[zcol].to_numpy(dtype=float)
        mu = float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else 0.0
        sd = float(np.nanstd(vals)) if np.sum(np.isfinite(vals)) >= 3 else 1.0
        df_trials[f"{zcol}_z"] = np.round((vals - mu) / max(sd, 1e-9), 4)

    # Stage-level Motor Beta ERD & PMBR summaries on clean Correct responses (`Trigger 51`)
    stage_beta_scalars: Dict[str, Dict[str, float]] = {}
    for st_key in ("cr_pre", "cr_post", "cr_all"):
        m_st = np.ones(len(df_trials), dtype=bool) if st_key == "cr_all" else (df_trials["stage"] == st_key).to_numpy()
        m_corr = (df_trials["choice_acc"] == 1.0).to_numpy() & (~df_trials["block_key_reversed"].to_numpy())
        smk_rows = df_trials[m_st & m_corr & (df_trials["cue_is_smoking"] == 1)]
        neu_rows = df_trials[m_st & m_corr & (df_trials["cue_is_smoking"] == 0)]

        erd_s = float(smk_rows["st_motor_ERD_beta_db"].mean()) if len(smk_rows) >= 5 else np.nan
        erd_n = float(neu_rows["st_motor_ERD_beta_db"].mean()) if len(neu_rows) >= 5 else np.nan
        pmbr_s = float(smk_rows["st_PMBR_beta_db"].mean()) if len(smk_rows) >= 5 else np.nan
        pmbr_n = float(neu_rows["st_PMBR_beta_db"].mean()) if len(neu_rows) >= 5 else np.nan

        stage_beta_scalars[st_key] = {
            "motor_beta_erd_smk_db": round(erd_s, 4) if np.isfinite(erd_s) else np.nan,
            "motor_beta_erd_neu_db": round(erd_n, 4) if np.isfinite(erd_n) else np.nan,
            "dCue_motor_beta_erd_db": round(erd_s - erd_n, 4) if (np.isfinite(erd_s) and np.isfinite(erd_n)) else np.nan,
            "motor_pmbr_smk_db": round(pmbr_s, 4) if np.isfinite(pmbr_s) else np.nan,
            "motor_pmbr_neu_db": round(pmbr_n, 4) if np.isfinite(pmbr_n) else np.nan,
            "dCue_motor_pmbr_db": round(pmbr_s - pmbr_n, 4) if (np.isfinite(pmbr_s) and np.isfinite(pmbr_n)) else np.nan,
        }

    return {
        "stage_beta_scalars": stage_beta_scalars,
        "df_trials": df_trials,
    }
