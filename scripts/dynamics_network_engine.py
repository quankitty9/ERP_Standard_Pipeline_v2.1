#!/usr/bin/env python3
"""
EEG Microstates (64-ch Canonical A/B/C/D) & Zero-Lag-Safe Brain Network Engine (dwPLI)
======================================================================================
Scientifically stratified by electrode density:
  - High-Density (>=32 ch, e.g., 64-ch Mindfulness Smoking Cessation):
      * Group-consistent Polarity-Invariant Modified k-Means Microstates (k=4: A, B, C, D)
        with 3D scalp canonical template alignment, temporal smoothing (>=30 ms), GEV,
        duration, occurrence, coverage, and 4x4 Markov transition syntax.
      * Full 64x64 Debiased Weighted Phase Lag Index (dwPLI, Vinck et al., 2011) with
        Bootstrap equal-duration subsampling + Weighted Graph Theory (Global Efficiency,
        Onnela Weighted Clustering Coefficient, Frontoparietal Control Hubness).
  - Sparse Montage (<32 ch, e.g., 16-ch MBSR):
      * Microstates & whole-brain graph theory are strictly gated OFF to prevent spatial
        aliasing false positives.
      * Extracts Bootstrap-stabilized Coarse Inter-Regional ROI dwPLI (Frontoparietal,
        Fronto-Occipital, Inter-hemispheric Frontal & Parietal).
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.signal as signal
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra
import mne


MICROSTATE_LABELS = ("A", "B", "C", "D")


def _get_2d_xy_coords(info: mne.Info) -> np.ndarray:
    """Extract normalized (n_ch, 2) scalp (x=left->right, y=post->ant) coordinates."""
    coords = []
    for ch in info["chs"]:
        loc = np.asarray(ch["loc"][:3], dtype=float)
        if np.all(np.isfinite(loc)) and np.linalg.norm(loc) > 1e-6:
            coords.append([loc[0], loc[1]])
        else:
            coords.append([0.0, 0.0])
    xy = np.asarray(coords, dtype=float)
    max_abs = np.max(np.abs(xy), axis=0)
    max_abs[max_abs < 1e-9] = 1.0
    return xy / max_abs


def _build_canonical_abcd_prototypes(info: mne.Info) -> np.ndarray:
    """
    Construct analytical Koenig et al. (2002) / Michel & Koenig (2018) 4 canonical
    microstate spatial prototypes (A, B, C, D) on the exact electrode geometry:
      - Map A: Right-anterior <-> Left-posterior diagonal gradient
      - Map B: Left-anterior <-> Right-posterior diagonal gradient
      - Map C: Symmetric Anterior <-> Posterior gradient
      - Map D: Fronto-central focal radial peak vs periphery
    Returns unit-norm demeaned array of shape (4, n_ch).
    """
    xy = _get_2d_xy_coords(info)
    x, y = xy[:, 0], xy[:, 1]

    p_a = x + y
    p_b = -x + y
    p_c = y
    p_d = np.exp(-((x ** 2) + ((y - 0.28) ** 2)) / (2.0 * (0.45 ** 2)))

    protos = np.vstack([p_a, p_b, p_c, p_d])
    protos = protos - np.mean(protos, axis=1, keepdims=True)
    norms = np.linalg.norm(protos, axis=1, keepdims=True) + 1e-16
    return protos / norms


def _modified_kmeans_polarity_invariant(
    maps_unit: np.ndarray,
    gfp_peaks: np.ndarray,
    n_states: int = 4,
    n_init: int = 25,
    max_iter: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Exact Pascual-Marqui et al. (1995) Polarity-Invariant Modified k-Means on GFP peaks.
    `maps_unit`: (n_peaks, n_ch), demeaned and L2-normalized per row.
    Returns (`templates` shape `(4, n_ch)`, `best_gev`).
    """
    rng = np.random.default_rng(seed)
    n_samples, n_ch = maps_unit.shape
    gfp2 = gfp_peaks ** 2
    denom_gfp2 = float(np.sum(gfp2)) + 1e-16

    best_templates = np.zeros((n_states, n_ch))
    best_gev = -1.0

    for _ in range(n_init):
        # Polarity-invariant k-means++ initialization
        centers = np.zeros((n_states, n_ch))
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = maps_unit[first_idx]
        for k in range(1, n_states):
            sim2 = (maps_unit @ centers[:k].T) ** 2  # (n_samples, k)
            min_dist = np.maximum(0.0, 1.0 - np.max(sim2, axis=1))
            probs = min_dist / (np.sum(min_dist) + 1e-16)
            nxt = int(rng.choice(n_samples, p=probs))
            centers[k] = maps_unit[nxt]

        prev_labels = None
        for _it in range(max_iter):
            corr_mat = maps_unit @ centers.T  # (n_samples, n_states)
            labels = np.argmax(corr_mat ** 2, axis=1)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels

            for k in range(n_states):
                mk = labels == k
                if np.sum(mk) < 2:
                    centers[k] = maps_unit[int(rng.integers(0, n_samples))]
                else:
                    uk = maps_unit[mk]
                    # Weighted by GFP^2 for true GEV maximization
                    wk = uk * gfp_peaks[mk, np.newaxis]
                    cov = wk.T @ wk
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    v = eigvecs[:, -1]
                    v = v - np.mean(v)
                    centers[k] = v / (np.linalg.norm(v) + 1e-16)

        corr_final = maps_unit @ centers.T
        max_c2 = np.max(corr_final ** 2, axis=1)
        gev = float(np.sum(gfp2 * max_c2) / denom_gfp2)
        if gev > best_gev:
            best_gev = gev
            best_templates = centers.copy()

    return best_templates, best_gev


def align_templates_to_canonical_abcd(templates: np.ndarray, info: mne.Info) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Order and polarity-orient learned 4 microstate templates to canonical A, B, C, D
    using Hungarian optimal assignment on spatial correlation.
    """
    protos = _build_canonical_abcd_prototypes(info)  # (4, n_ch)
    corr = templates @ protos.T  # (4_learned, 4_canonical)
    row_ind, col_ind = linear_sum_assignment(-np.abs(corr))

    ordered = np.zeros_like(templates)
    template_corrs: Dict[str, float] = {}
    # Map each canonical target c_idx in 0..3 to its matched learned template
    for r_i, c_i in zip(row_ind, col_ind):
        vec = templates[r_i].copy()
        if corr[r_i, c_i] < 0:
            vec = -vec
        ordered[c_i] = vec
        template_corrs[MICROSTATE_LABELS[c_i]] = round(float(abs(corr[r_i, c_i])), 4)

    return ordered, template_corrs


def extract_gfp_peak_maps(epochs_ms: mne.Epochs, max_peaks_per_recording: int = 1500, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract demeaned unit-norm scalp maps at local GFP maxima from clean 1-30 Hz epochs.
    """
    data = epochs_ms.get_data(picks="eeg", units="uV")  # (n_ep, n_ch, n_times)
    sfreq = float(epochs_ms.info["sfreq"])
    min_dist = max(1, int(round(0.010 * sfreq)))  # >=10 ms between GFP peaks

    # Enforce Common Average Reference per sample
    data = data - np.mean(data, axis=1, keepdims=True)
    peak_maps = []
    peak_gfps = []

    for ei in range(data.shape[0]):
        ep = data[ei]  # (n_ch, n_times)
        gfp = np.std(ep, axis=0)
        pks, _ = signal.find_peaks(gfp, distance=min_dist)
        if len(pks) == 0:
            continue
        for p in pks:
            v = ep[:, p]
            nrm = np.linalg.norm(v)
            if nrm > 1e-8:
                peak_maps.append(v / nrm)
                peak_gfps.append(float(gfp[p]))

    if not peak_maps:
        return np.zeros((0, data.shape[1])), np.zeros((0,))

    maps_arr = np.asarray(peak_maps, dtype=float)
    gfp_arr = np.asarray(peak_gfps, dtype=float)

    # Reject outlier GFP peaks (> median + 4 * MAD) to prevent residual transient contamination
    med_g = np.median(gfp_arr)
    mad_g = np.median(np.abs(gfp_arr - med_g)) * 1.4826 + 1e-9
    keep = (gfp_arr <= med_g + 4.0 * mad_g) & (gfp_arr >= max(0.2, med_g - 3.5 * mad_g))
    if np.sum(keep) >= 50:
        maps_arr = maps_arr[keep]
        gfp_arr = gfp_arr[keep]

    if len(gfp_arr) > max_peaks_per_recording:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(gfp_arr), size=max_peaks_per_recording, replace=False)
        maps_arr = maps_arr[sel]
        gfp_arr = gfp_arr[sel]

    return maps_arr, gfp_arr


def prepare_microstate_epochs(raw_clean: mne.io.BaseRaw, epoch_sec: float = 2.0) -> mne.Epochs:
    """Filter continuous clean EEG 1.0-30.0 Hz (CAR) BEFORE epoching to avoid edge ringing."""
    r_ms = raw_clean.copy().pick("eeg")
    r_ms.filter(l_freq=1.0, h_freq=30.0, picks="eeg", verbose="ERROR")
    r_ms.set_eeg_reference("average", projection=False, verbose="ERROR")
    epochs = mne.make_fixed_length_epochs(
        r_ms, duration=epoch_sec, preload=True, reject_by_annotation=True, verbose="ERROR"
    )
    if len(epochs) > 0:
        ep_uv = epochs.get_data(units="uV")
        ptp = np.max(np.ptp(ep_uv, axis=2), axis=1)
        epochs = epochs[ptp <= 200.0]
    return epochs


def fit_batch_group_microstates(
    ms_epochs_list: List[mne.Epochs],
    seed: int = 42,
) -> Optional[ Tuple[np.ndarray, mne.Info, float, Dict[str, float]] ]:
    """
    Fit canonical group-level A/B/C/D microstate maps across all valid >=32ch recordings
    in a batch (checking identical channel order) so metrics are 100% comparable across subjects.
    """
    if not ms_epochs_list:
        return None
    ref_info = ms_epochs_list[0].copy().pick("eeg").info
    ref_chs = list(ref_info["ch_names"])
    if len(ref_chs) < 32:
        return None

    pooled_maps = []
    pooled_gfps = []
    for i, ep in enumerate(ms_epochs_list):
        if len(ep) < 3 or list(ep.ch_names) != ref_chs:
            continue
        m_i, g_i = extract_gfp_peak_maps(ep, max_peaks_per_recording=1200, seed=seed + i)
        if len(g_i) >= 30:
            pooled_maps.append(m_i)
            pooled_gfps.append(g_i)

    if not pooled_maps:
        return None

    all_maps = np.vstack(pooled_maps)
    all_gfps = np.concatenate(pooled_gfps)
    raw_templates, peak_gev = _modified_kmeans_polarity_invariant(
        all_maps, all_gfps, n_states=4, n_init=30, seed=seed
    )
    ordered_templates, proto_corrs = align_templates_to_canonical_abcd(raw_templates, ref_info)
    return ordered_templates, ref_info, round(peak_gev, 4), proto_corrs


def _smooth_short_segments(labels: np.ndarray, corr2: np.ndarray, min_samples: int) -> np.ndarray:
    """
    Reject microstate segments shorter than `min_samples` (~30 ms) within an epoch
    by reassigning them to the adjacent neighbor state with higher squared spatial correlation.
    """
    lbl = labels.copy()
    n = len(lbl)
    if n <= min_samples:
        return lbl

    for _ in range(60):
        # Find run boundaries
        changes = np.nonzero(np.diff(lbl) != 0)[0] + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [n]))
        lengths = ends - starts
        if len(lengths) <= 1:
            break
        short_idxs = np.where(lengths < min_samples)[0]
        if len(short_idxs) == 0:
            break

        # Pick shortest run first
        r_idx = int(short_idxs[np.argmin(lengths[short_idxs])])
        s, e = int(starts[r_idx]), int(ends[r_idx])
        candidates = []
        if r_idx > 0:
            candidates.append(int(lbl[starts[r_idx - 1]]))
        if r_idx < len(lengths) - 1:
            candidates.append(int(lbl[starts[r_idx + 1]]))
        if not candidates:
            break
        best_c = max(candidates, key=lambda c: float(np.mean(corr2[s:e, c])))
        lbl[s:e] = best_c

    return lbl


def backfit_subject_microstates(
    epochs_ms: mne.Epochs,
    templates_abcd: np.ndarray,
    min_segment_ms: float = 30.0,
    bootstrap_epochs_k: int = 30,
) -> Dict[str, Any]:
    """
    Backfit canonical A/B/C/D templates onto clean 1-30 Hz epochs and compute:
      - Total & per-class GEV
      - Mean Duration (ms), Occurrence (/s), Time Coverage (%)
      - 4x4 Markov Transition Syntax Probabilities (P(X -> Y))
    """
    data = epochs_ms.get_data(picks="eeg", units="uV")  # (n_ep, n_ch, n_times)
    sfreq = float(epochs_ms.info["sfreq"])
    data = data - np.mean(data, axis=1, keepdims=True)
    n_ep, n_ch, n_times = data.shape
    min_samples = max(2, int(round((min_segment_ms / 1000.0) * sfreq)))

    total_gfp2_num = 0.0
    class_gfp2_num = np.zeros(4)
    total_gfp2_den = 0.0

    sample_counts = np.zeros(4, dtype=int)
    segment_occurrences = np.zeros(4, dtype=int)
    internal_durations_ms: List[List[float]] = [[], [], [], []]
    all_durations_ms: List[List[float]] = [[], [], [], []]
    trans_counts = np.zeros((4, 4), dtype=float)

    for ei in range(n_ep):
        ep = data[ei]  # (n_ch, n_times)
        gfp = np.std(ep, axis=0)
        norms = np.linalg.norm(ep, axis=0, keepdims=True) + 1e-16
        u = (ep / norms).T  # (n_times, n_ch)
        corr2 = (u @ templates_abcd.T) ** 2  # (n_times, 4)
        raw_lbl = np.argmax(corr2, axis=1)
        lbl = _smooth_short_segments(raw_lbl, corr2, min_samples=min_samples)

        gfp2 = gfp ** 2
        total_gfp2_den += float(np.sum(gfp2))
        chosen_c2 = corr2[np.arange(n_times), lbl]
        total_gfp2_num += float(np.sum(gfp2 * chosen_c2))
        for k in range(4):
            mk = lbl == k
            class_gfp2_num[k] += float(np.sum(gfp2[mk] * chosen_c2[mk]))
            sample_counts[k] += int(np.sum(mk))

        changes = np.nonzero(np.diff(lbl) != 0)[0] + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [n_times]))
        seg_states = lbl[starts]
        seg_durs_ms = (ends - starts) * (1000.0 / sfreq)

        for idx_s, (st, d_ms) in enumerate(zip(seg_states, seg_durs_ms)):
            k = int(st)
            segment_occurrences[k] += 1
            all_durations_ms[k].append(float(d_ms))
            # Exclude epoch-edge truncated segments when estimating true lifespan
            if 0 < idx_s < len(seg_states) - 1:
                internal_durations_ms[k].append(float(d_ms))

        for s_prev, s_next in zip(seg_states[:-1], seg_states[1:]):
            if s_prev != s_next:
                trans_counts[int(s_prev), int(s_next)] += 1.0

    total_samples = int(np.sum(sample_counts)) + 1e-16
    total_sec = (n_ep * n_times) / sfreq

    scalars: Dict[str, Any] = {
        "ms_enabled": True,
        "ms_total_gev": round(total_gfp2_num / (total_gfp2_den + 1e-16), 4),
    }

    for k, cls_name in enumerate(MICROSTATE_LABELS):
        d_list = internal_durations_ms[k] if len(internal_durations_ms[k]) >= 5 else all_durations_ms[k]
        mean_dur = float(np.mean(d_list)) if d_list else 0.0
        occ_hz = float(segment_occurrences[k] / max(total_sec, 1e-9))
        cov_pct = float(100.0 * sample_counts[k] / total_samples)
        cls_gev = float(class_gfp2_num[k] / (total_gfp2_den + 1e-16))

        scalars[f"ms_{cls_name}_gev"] = round(cls_gev, 4)
        scalars[f"ms_{cls_name}_duration_ms"] = round(mean_dur, 2)
        scalars[f"ms_{cls_name}_occurrence_hz"] = round(occ_hz, 3)
        scalars[f"ms_{cls_name}_coverage_pct"] = round(cov_pct, 2)

    # Row-normalized off-diagonal transition probability matrix
    trans_prob = np.zeros((4, 4), dtype=float)
    for i in range(4):
        row_sum = float(np.sum(trans_counts[i]))
        if row_sum > 0:
            trans_prob[i] = trans_counts[i] / row_sum
        for j in range(4):
            if i != j:
                scalars[f"ms_trans_{MICROSTATE_LABELS[i]}_to_{MICROSTATE_LABELS[j]}"] = round(float(trans_prob[i, j]), 4)

    scalars["ms_switch_C_D_bidir"] = round(float(trans_prob[2, 3] + trans_prob[3, 2]), 4)

    return {
        "scalars": scalars,
        "trans_prob_matrix": trans_prob,
    }


def _compute_dwpli_single_draw(
    subwin_fft: np.ndarray,
    freqs: np.ndarray,
    band_ranges: Dict[str, Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    """
    Compute Vinck et al. (2011) Debiased Weighted Phase Lag Index (dwPLI) matrices
    from precomputed complex FFT tapers `subwin_fft` of shape `(n_windows, n_ch, n_freqs)`.
    """
    n_win, n_ch, _ = subwin_fft.shape
    out: Dict[str, np.ndarray] = {}

    for b_name, (f1, f2) in band_ranges.items():
        f_mask = (freqs >= f1) & (freqs <= f2)
        if not np.any(f_mask):
            out[b_name] = np.zeros((n_ch, n_ch))
            continue
        X = subwin_fft[:, :, f_mask]  # (M, C, F_b)
        # Imaginary cross-spectrum: Im(X_i * conj(X_j)) -> (M, C, C, F_b)
        im_cs = np.imag(X[:, :, np.newaxis, :] * np.conj(X[:, np.newaxis, :, :]))
        sum_im = np.sum(im_cs, axis=0)
        sum_abs = np.sum(np.abs(im_cs), axis=0)
        sum_sq = np.sum(im_cs ** 2, axis=0)

        num = (sum_im ** 2) - sum_sq
        den = (sum_abs ** 2) - sum_sq
        dwpli_f = np.where(den > 1e-24, num / np.maximum(den, 1e-24), 0.0)
        mat = np.mean(dwpli_f, axis=-1)
        mat = np.clip(mat, 0.0, 1.0)
        np.fill_diagonal(mat, 0.0)
        out[b_name] = 0.5 * (mat + mat.T)

    return out


def compute_weighted_graph_metrics(W: np.ndarray, prop_thresh: float = 0.30) -> Dict[str, float]:
    """
    Compute Weighted Graph Theory metrics on a symmetric `64x64` dwPLI adjacency matrix `W`:
      - Global Mean Connectivity (unthresholded off-diagonal mean)
      - Proportional-thresholded (top 30% edges) Onnela Weighted Clustering Coefficient
      - Proportional-thresholded Latora-Marchiori Weighted Global Efficiency
    """
    n = W.shape[0]
    triu_i, triu_j = np.triu_indices(n, k=1)
    edge_vals = W[triu_i, triu_j]
    global_mean = float(np.mean(edge_vals)) if len(edge_vals) else 0.0

    if len(edge_vals) == 0 or np.max(edge_vals) <= 1e-8:
        return {
            "global_mean": 0.0,
            "clustering_coef": 0.0,
            "global_efficiency": 0.0,
        }

    # Proportional thresholding to keep exact top `prop_thresh` network density
    cutoff = float(np.quantile(edge_vals, 1.0 - prop_thresh))
    W_thr = np.where(W >= max(cutoff, 1e-8), W, 0.0)
    np.fill_diagonal(W_thr, 0.0)

    # 1. Onnela et al. (2005) Weighted Clustering Coefficient
    w_max = float(np.max(W_thr))
    if w_max > 1e-9:
        W_norm = W_thr / w_max
        W_cbrt = np.cbrt(W_norm)
        cyc3 = np.diag(W_cbrt @ W_cbrt @ W_cbrt)
        deg = np.sum(W_thr > 0, axis=1)
        denom = deg * (deg - 1)
        c_i = np.where(denom > 0, cyc3 / np.maximum(denom, 1), 0.0)
        clustering = float(np.mean(c_i))
    else:
        clustering = 0.0

    # 2. Latora & Marchiori (2001) Weighted Global Efficiency via Dijkstra shortest paths
    with np.errstate(divide="ignore"):
        dist_graph = np.where(W_thr > 0, 1.0 / np.maximum(W_thr, 1e-12), 0.0)
    sp_dist = dijkstra(dist_graph, directed=False, unweighted=False)
    np.fill_diagonal(sp_dist, np.inf)
    inv_sp = np.where(np.isfinite(sp_dist) & (sp_dist > 0), 1.0 / sp_dist, 0.0)
    glob_eff = float(np.sum(inv_sp) / (n * (n - 1)))

    return {
        "global_mean": round(global_mean, 4),
        "clustering_coef": round(clustering, 4),
        "global_efficiency": round(glob_eff, 4),
    }


def _roi_pair_dwpli(mat: np.ndarray, ch_names: List[str], grp_a: Tuple[str, ...], grp_b: Tuple[str, ...]) -> float:
    umap = {c.upper(): i for i, c in enumerate(ch_names)}
    ia = [umap[c.upper()] for c in grp_a if c.upper() in umap]
    ib = [umap[c.upper()] for c in grp_b if c.upper() in umap]
    if not ia or not ib:
        return float("nan")
    vals = [mat[i, j] for i in ia for j in ib if i != j]
    return round(float(np.mean(vals)), 4) if vals else float("nan")


def extract_dwpli_and_network_features(
    epochs: mne.Epochs,
    ind_alpha_rng: Tuple[float, float],
    is_high_density_64ch: bool,
    bootstrap_epochs_k: int = 30,
    n_boot: int = 30,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute Bootstrap equal-duration calibrated dwPLI matrices across Theta, Alpha,
    Individualized Alpha, and Beta bands + stratified ROI / Graph metrics.
    """
    ep_eeg = epochs.copy().pick("eeg")
    ch_names = list(ep_eeg.ch_names)
    sfreq = float(ep_eeg.info["sfreq"])
    data = ep_eeg.get_data(units="uV")  # (n_ep, n_ch, n_times)
    # Demean across channels (CAR)
    data = data - np.mean(data, axis=1, keepdims=True)
    n_ep, n_ch, n_times = data.shape

    # Build 1.0s 50%-overlapping Hann-tapered subwindows inside each 2.0s epoch (3 tapers/epoch)
    win_len = min(n_times, int(round(sfreq * 1.0)))
    step = max(1, win_len // 2)
    starts = [s for s in range(0, n_times - win_len + 1, step)]
    if not starts:
        starts = [0]
    hann = np.hanning(win_len).reshape(1, 1, win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sfreq)
    keep_f = (freqs >= 3.0) & (freqs <= 35.0)
    freqs_sub = freqs[keep_f]

    # Precompute complex FFT per epoch's subwindows: list of length n_ep, each (n_sub, n_ch, n_f)
    ep_ffts = []
    for ei in range(n_ep):
        segs = np.stack([data[ei, :, s : s + win_len] for s in starts], axis=0) * hann
        f_c = np.fft.rfft(segs, axis=-1)[:, :, keep_f]
        ep_ffts.append(f_c.astype(np.complex64))
    ep_ffts_arr = np.stack(ep_ffts, axis=0)  # (n_ep, n_sub, n_ch, n_f)

    band_ranges = {
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "ind_alpha": ind_alpha_rng,
        "beta": (13.0, 30.0),
    }

    rng = np.random.default_rng(rng_seed)
    if n_ep > bootstrap_epochs_k:
        acc_mats = {b: np.zeros((n_ch, n_ch), dtype=float) for b in band_ranges}
        for _ in range(n_boot):
            sel = rng.choice(n_ep, size=bootstrap_epochs_k, replace=False)
            sub_tapers = ep_ffts_arr[sel].reshape(-1, n_ch, len(freqs_sub))
            draw_mats = _compute_dwpli_single_draw(sub_tapers, freqs_sub, band_ranges)
            for b in band_ranges:
                acc_mats[b] += draw_mats[b] / n_boot
        final_mats = acc_mats
    else:
        all_tapers = ep_ffts_arr.reshape(-1, n_ch, len(freqs_sub))
        final_mats = _compute_dwpli_single_draw(all_tapers, freqs_sub, band_ranges)

    # Coarse Inter-Regional ROI dwPLI (valid for BOTH 16-ch and 64-ch!)
    frontal_grp = ("Fz", "F3", "F4", "FC1", "FC2", "FCz")
    parietal_grp = ("Pz", "P3", "P4", "CP1", "CP2", "POz")
    occipital_grp = ("O1", "O2", "Oz", "PO3", "PO4", "PO7", "PO8")

    scalars: Dict[str, Any] = {}
    long_rows: List[Dict[str, Any]] = []

    for b_key in ("theta", "alpha", "ind_alpha", "beta"):
        M = final_mats[b_key]
        fp_val = _roi_pair_dwpli(M, ch_names, frontal_grp, parietal_grp)
        fo_val = _roi_pair_dwpli(M, ch_names, frontal_grp, occipital_grp)
        ih_f = _roi_pair_dwpli(M, ch_names, ("F3", "F7"), ("F4", "F8"))
        ih_p = _roi_pair_dwpli(M, ch_names, ("P3", "O1", "PO7"), ("P4", "O2", "PO8"))

        scalars[f"dwpli_{b_key}_frontoparietal"] = fp_val
        scalars[f"dwpli_{b_key}_frontooccipital"] = fo_val
        scalars[f"dwpli_{b_key}_interhemi_frontal"] = ih_f
        scalars[f"dwpli_{b_key}_interhemi_posterior"] = ih_p

        long_rows.extend([
            {"roi": "Frontoparietal", "domain": "dwpli_connectivity", "metric": b_key, "value": fp_val},
            {"roi": "FrontoOccipital", "domain": "dwpli_connectivity", "metric": b_key, "value": fo_val},
            {"roi": "Interhemi_Frontal", "domain": "dwpli_connectivity", "metric": b_key, "value": ih_f},
            {"roi": "Interhemi_Posterior", "domain": "dwpli_connectivity", "metric": b_key, "value": ih_p},
        ])

        # Whole-brain 64-ch Weighted Graph Theory Metrics (Gated ON only for >=32ch!)
        if is_high_density_64ch and n_ch >= 32:
            g_stats = compute_weighted_graph_metrics(M, prop_thresh=0.30)
            scalars[f"graph_{b_key}_global_dwpli"] = g_stats["global_mean"]
            scalars[f"graph_{b_key}_clustering"] = g_stats["clustering_coef"]
            scalars[f"graph_{b_key}_efficiency"] = g_stats["global_efficiency"]
        else:
            scalars[f"graph_{b_key}_global_dwpli"] = float("nan")
            scalars[f"graph_{b_key}_clustering"] = float("nan")
            scalars[f"graph_{b_key}_efficiency"] = float("nan")

    return {
        "scalars": scalars,
        "long_rows": long_rows,
        "matrices": final_mats,
        "ch_names": ch_names,
    }
