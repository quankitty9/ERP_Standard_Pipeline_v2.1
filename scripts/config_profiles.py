"""
Standardized QC & Preprocessing Profiles for Dual-Project rsEEG Pipeline
========================================================================
Project 1 (`smoking_64ch`): 正念戒烟项目 (Mindfulness Smoking Cessation, 64-ch rsEEG)
Project 2 (`mbsr_16ch`):    正念减压训练项目 (Mindfulness-Based Stress Reduction, 16-ch rsEEG)
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ProjectProfile:
    project_id: str
    project_name_zh: str
    project_name_en: str
    output_subdir: str

    # Channel & Montage expectations
    expected_ch_min: int
    expected_ch_max: int
    nominal_channels: int
    restore_cz_if_15ch: bool = False
    montage_name: str = "standard_1020"

    # Sampling & Filtering
    target_sfreq: float = 256.0
    l_freq: float = 0.5
    h_freq: float = 45.0
    ica_l_freq: float = 1.0
    notch_freqs: List[float] = field(default_factory=lambda: [50.0, 100.0])

    # Channel-level QC thresholds
    flat_std_uv: float = 0.5
    attenuated_ratio_median: float = 0.25   # std < 0.25 * median_std (catches partial ref bridge)
    min_neighbor_corr: float = 0.40
    noisy_robust_z: float = 4.0
    alpha_protect_frac: float = 0.42        # Protect high-amplitude channels if >=42% power is 8-13Hz Alpha
    ch_emg_ratio_warn: float = 0.35         # 20-45Hz / 1-15Hz ratio warning
    ch_emg_ratio_bad: float = 0.65          # Persistent severe muscle channel
    bridge_corr_thresh: float = 0.996       # Near-identical / interpolated / gel-bridged pair

    # Interpolation safety limits
    max_bad_ch_warn: int = 5
    max_bad_ch_reject: int = 12

    # Sliding-window (time-segment) EMG & Artifact masking thresholds
    win_sec: float = 2.0
    step_sec: float = 1.0
    emg_band_low: float = 20.0
    emg_band_high: float = 45.0             # Broadband 20-95Hz also checked when raw sfreq >= 200Hz
    emg_ratio_win_thresh: float = 0.80      # Window EMG(20-45Hz) / Brain(1-15Hz) ratio
    emg_hf_rms_uv_thresh: float = 3.8       # Minimum 20-45Hz RMS (uV) to avoid flagging low-power quiet windows
    emg_widespread_ch_frac: float = 0.20    # >=20% channels masked simultaneously
    emg_focal_min_chs: int = 2              # Focal neck/jaw/temporal burst min channels
    extreme_ptp_uv: float = 140.0           # Non-alpha peak-to-peak artifact threshold (uV)
    unconditional_ptp_uv: float = 220.0     # Extreme paroxysm threshold regardless of alpha (uV)
    splice_epoch_sec: Optional[float] = None  # Check unmarked epoch concatenation jumps (e.g. 2.0s)

    # Triage thresholds (% of total recording duration)
    emg_masked_warn_pct: float = 5.0        # >=5% duration masked -> MANUAL_REVIEW
    emg_masked_reject_pct: float = 25.0     # >=25% duration masked -> REJECT_OR_HEAVY_CLEAN
    bad_seg_warn_pct: float = 12.0
    bad_seg_reject_pct: float = 35.0
    min_clean_duration_warn_sec: float = 120.0
    min_clean_duration_reject_sec: float = 90.0

    # ICA strategy
    ica_mode: str = "full_iclabel"          # "full_iclabel" (64ch) vs "conservative_eog_only" (16ch)
    iclabel_eye_thresh: float = 0.80
    iclabel_muscle_thresh: float = 0.80
    iclabel_heart_thresh: float = 0.80
    max_auto_ica_exclude: int = 8

    # ERP (Two-Choice Smoking Cue-Reactivity Oddball) & BDF Dual-Use Parameters
    drop_unattached_exg: bool = True        # EXG1..EXG8 were unattached in BioSemi 64-ch recordings
    erp_output_subdir: str = "project_64ch_smoking_erp"
    erp_target_sfreq: float = 256.0
    erp_l_freq: float = 0.1                 # 0.1 Hz high-pass preserves slow P300/LPP plateau without distortion
    erp_h_freq: float = 30.0                # 30.0 Hz zero-phase FIR low-pass for clean ERP components & Theta/Alpha ERSP
    erp_ica_l_freq: float = 1.0             # 1.0 Hz high-pass copy exclusively for Picard ICA + ICLabel training
    erp_tmin: float = -0.2
    erp_tmax: float = 1.0                   # Covers P200, N200, P300, LPP_early (400-700ms) & LPP_late (700-1000ms)
    erp_baseline_start: float = -0.2
    erp_baseline_end: float = 0.0
    erp_ptp_reject_uv: float = 150.0        # Post-ICA peak-to-peak extreme residual rejection threshold (uV)
    erp_step_reject_uv: float = 65.0        # Sample-to-sample amplifier glitch step threshold (uV)
    erp_min_smoking_trials_pass: int = 30   # Per half-session (out of 80 Smoking trials): >=30 -> PASS
    erp_min_smoking_trials_reject: int = 15 # <15 clean Smoking trials -> REJECT_OR_HEAVY_CLEAN
    rs_extract_duration_sec: float = 300.0  # 5-min (300s) lossless resting-state slice for Triggers 54/48/54


SMOKING_64CH_PROFILE = ProjectProfile(
    project_id="smoking_64ch",
    project_name_zh="正念戒烟项目 (64导联 rsEEG)",
    project_name_en="Mindfulness Smoking Cessation (64-ch rsEEG)",
    output_subdir="project_64ch_smoking",
    expected_ch_min=58,
    expected_ch_max=72,
    nominal_channels=64,
    restore_cz_if_15ch=False,
    target_sfreq=256.0,
    l_freq=0.5,
    h_freq=45.0,
    ica_l_freq=1.0,
    max_bad_ch_warn=6,
    max_bad_ch_reject=12,
    emg_focal_min_chs=3,
    extreme_ptp_uv=145.0,
    ica_mode="full_iclabel",
    max_auto_ica_exclude=8,
)

MBSR_16CH_PROFILE = ProjectProfile(
    project_id="mbsr_16ch",
    project_name_zh="正念减压训练项目 MBSR (16导联 rsEEG)",
    project_name_en="Mindfulness-Based Stress Reduction (16-ch rsEEG)",
    output_subdir="project_16ch_mbsr",
    expected_ch_min=14,
    expected_ch_max=20,
    nominal_channels=16,
    restore_cz_if_15ch=True,
    target_sfreq=256.0,
    l_freq=0.5,
    h_freq=45.0,
    ica_l_freq=1.0,
    max_bad_ch_warn=1,       # Sparse 16-ch cap: >=1 bad channel triggers human check
    max_bad_ch_reject=3,     # >3 bad channels (>20%) is unsafe to interpolate on 16-ch
    emg_focal_min_chs=1,     # Even 1-2 electrodes on 16-ch cover a whole lobe/region
    extreme_ptp_uv=130.0,
    splice_epoch_sec=2.0,    # Detect unmarked 2.0s pop_rejepoch stitches in *_con.set
    ica_mode="conservative_eog_only",
    max_auto_ica_exclude=2,
)


def detect_project_profile(n_channels: int, forced_project: str = "auto") -> ProjectProfile:
    """Automatically route dataset to 64-ch Smoking Cessation vs 16-ch MBSR profile."""
    if forced_project in ("smoking64", "smoking_64ch", "64"):
        return SMOKING_64CH_PROFILE
    if forced_project in ("mbsr16", "mbsr_16ch", "16"):
        return MBSR_16CH_PROFILE
    if n_channels >= 32:
        return SMOKING_64CH_PROFILE
    return MBSR_16CH_PROFILE
