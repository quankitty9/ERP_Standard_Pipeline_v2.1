#!/usr/bin/env python3
"""
Spectral Parameterization (1/f FOOOF/specparam), IAF Individualized Bands,
Asymmetry (CAR & CSD), and Non-linear Complexity Engine for rsEEG
==========================================================================
Implements:
  1. Iterative Aperiodic (1/f Offset & Exponent) + Multi-Gaussian Periodic Peak
     Parameterization (Donoghue et al., 2020, Nature Neuroscience) over [2, 38] Hz
     (safe from both <1 Hz high-pass and >=40 Hz hardware low-pass roll-offs).
  2. Individual Alpha Frequency (IAF): Peak Alpha Frequency (PAF) & Center of
     Gravity (CoG, Corcoran et al., 2018) + IAF-anchored Individualized Bands.
  3. Canonical Mindfulness & Addiction Biomarkers:
     - Frontal Alpha Asymmetry (FAA: ln(F4)-ln(F3), ln(F8)-ln(F7)) in both CAR
       and reference-free Surface Laplacian CSD (for >=32ch high-density EEG).
     - Frontal Midline Theta (FMT), Posterior Alpha, Theta/Beta Ratio (TBR),
       Alpha/Theta Ratio (ATR).
  4. Non-linear Temporal Complexity: Normalized Permutation Entropy (Bandt & Pompe, 2002)
     & Hjorth Mobility / Complexity.
  5. Bootstrap Equal-Duration Subsampling Calibration to eliminate epoch-count bias.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.signal as signal
from scipy.optimize import least_squares
import mne


@dataclass
class SpecParamFit:
    offset: float
    exponent: float
    r_squared: float
    mae_error: float
    aperiodic_log10: np.ndarray      # shape (n_freqs,)
    periodic_log10: np.ndarray       # flattened log10 PSD above 1/f background
    modeled_log10: np.ndarray        # full fit log10 PSD
    peaks: List[Tuple[float, float, float]]  # [(center_hz, amp_log10, bw_hz), ...]


def _multi_gaussian(freqs: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate sum of Gaussians: params = [c0, a0, w0, c1, a1, w1, ...]."""
    if len(params) == 0:
        return np.zeros_like(freqs, dtype=float)
    y = np.zeros_like(freqs, dtype=float)
    for i in range(0, len(params), 3):
        c, a, w = params[i], params[i + 1], params[i + 2]
        y += a * np.exp(-0.5 * ((freqs - c) / max(w, 1e-4)) ** 2)
    return y


def fit_specparam_1f(
    freqs: np.ndarray,
    psd_uv2_hz: np.ndarray,
    fmin: float = 2.0,
    fmax: float = 38.0,
    max_n_peaks: int = 5,
    min_peak_height: float = 0.08,
    peak_threshold_sd: float = 1.6,
) -> SpecParamFit:
    """
    Parameterize neural power spectra into 1/f aperiodic component L_ap(f) = b - chi * log10(f)
    plus up to `max_n_peaks` Gaussian oscillatory peaks (Donoghue et al., 2020).
    Note: Upper bound defaults to 38.0 Hz so recordings with a 40 Hz hardware low-pass
    filter (e.g., 17hj) never bias the 1/f slope downward at the high-frequency edge.
    """
    mask = (freqs >= fmin) & (freqs <= fmax)
    f = np.asarray(freqs[mask], dtype=float)
    log_f = np.log10(f)
    y = np.log10(np.maximum(np.asarray(psd_uv2_hz[mask], dtype=float), 1e-16))

    # Step 1: Robust initial aperiodic fit excluding oscillatory bumps (e.g., 6-30 Hz)
    anchor_mask = (f <= 5.5) | (f >= 30.0)
    if np.sum(anchor_mask) >= 6:
        A_init = np.column_stack([np.ones(np.sum(anchor_mask)), -log_f[anchor_mask]])
        b0, chi0 = np.linalg.lstsq(A_init, y[anchor_mask], rcond=None)[0]
    else:
        A_init = np.column_stack([np.ones_like(log_f), -log_f])
        b0, chi0 = np.linalg.lstsq(A_init, y, rcond=None)[0]

    # Refine initial baseline using lower-half residuals so tall Alpha peaks don't pull up offset
    ap_init = b0 - chi0 * log_f
    res0 = y - ap_init
    low_mask = res0 <= np.percentile(res0, 65)
    if np.sum(low_mask) >= 8:
        A_low = np.column_stack([np.ones(np.sum(low_mask)), -log_f[low_mask]])
        b0, chi0 = np.linalg.lstsq(A_low, y[low_mask], rcond=None)[0]
        ap_init = b0 - chi0 * log_f

    # Step 2: Iterative Gaussian peak detection on flattened spectrum
    flat_iter = y - ap_init
    df = float(f[1] - f[0]) if len(f) > 1 else 0.5
    guess_params: List[float] = []

    for _ in range(max_n_peaks):
        noise_sd = float(np.median(np.abs(flat_iter - np.median(flat_iter))) * 1.4826)
        thresh = max(min_peak_height, peak_threshold_sd * noise_sd)
        idx_max = int(np.argmax(flat_iter))
        pk_val = float(flat_iter[idx_max])
        if pk_val < thresh:
            break
        pk_cf = float(f[idx_max])
        # Avoid edge-artifact pseudo-peaks right at fmin/fmax boundaries
        if pk_cf <= fmin + df or pk_cf >= fmax - df:
            flat_iter[idx_max] = 0.0
            continue

        # Estimate half-maximum width
        half_h = 0.5 * pk_val
        left_i = idx_max
        while left_i > 0 and flat_iter[left_i] > half_h:
            left_i -= 1
        right_i = idx_max
        while right_i < len(f) - 1 and flat_iter[right_i] > half_h:
            right_i += 1
        fwhm = max(1.0, min(10.0, float(f[right_i] - f[left_i])))
        sigma_guess = np.clip(fwhm / 2.3548, 0.5, 5.0)

        guess_params.extend([pk_cf, pk_val, float(sigma_guess)])
        flat_iter = flat_iter - pk_val * np.exp(-0.5 * ((f - pk_cf) / sigma_guess) ** 2)

    # Step 3: Joint bounded nonlinear least-squares optimization of (b, chi, Gaussians)
    n_pk = len(guess_params) // 3
    p0 = np.array([b0, np.clip(chi0, -0.5, 4.5)] + guess_params, dtype=float)
    lb = [-10.0, -1.0]
    ub = [15.0, 5.0]
    for i in range(n_pk):
        c_g = guess_params[3 * i]
        lb.extend([max(fmin, c_g - 2.5), 0.01, 0.40])
        ub.extend([min(fmax, c_g + 2.5), 4.00, 6.00])

    def _residuals(params: np.ndarray) -> np.ndarray:
        b_cur, chi_cur = params[0], params[1]
        ap_cur = b_cur - chi_cur * log_f
        pe_cur = _multi_gaussian(f, params[2:])
        return (ap_cur + pe_cur) - y

    try:
        opt = least_squares(_residuals, p0, bounds=(lb, ub), max_nfev=600)
        p_opt = opt.x
    except Exception:
        p_opt = p0

    b_fin, chi_fin = float(p_opt[0]), float(p_opt[1])
    g_fin = p_opt[2:]

    # Evaluate across full input `freqs` array for plotting convenience, metrics on [fmin, fmax]
    safe_all_f = np.maximum(freqs, 0.25)
    ap_full = b_fin - chi_fin * np.log10(safe_all_f)
    mod_gauss_full = _multi_gaussian(freqs, g_fin)
    y_full = np.log10(np.maximum(psd_uv2_hz, 1e-16))
    periodic_actual_full = y_full - ap_full
    modeled_full = ap_full + mod_gauss_full

    y_hat_fit = modeled_full[mask]
    ss_res = float(np.sum((y - y_hat_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-16
    r2 = max(0.0, 1.0 - ss_res / ss_tot)
    mae = float(np.mean(np.abs(y - y_hat_fit)))

    peaks_list: List[Tuple[float, float, float]] = []
    for i in range(0, len(g_fin), 3):
        c, a, w = float(g_fin[i]), float(g_fin[i + 1]), float(2.0 * g_fin[i + 2])
        if a >= min_peak_height:
            peaks_list.append((round(c, 3), round(a, 4), round(w, 3)))
    peaks_list.sort(key=lambda x: x[0])

    return SpecParamFit(
        offset=round(b_fin, 4),
        exponent=round(chi_fin, 4),
        r_squared=round(r2, 4),
        mae_error=round(mae, 4),
        aperiodic_log10=ap_full,
        periodic_log10=periodic_actual_full,
        modeled_log10=modeled_full,
        peaks=peaks_list,
    )


def permutation_entropy_fast(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    """
    Vectorized normalized Permutation Entropy (Bandt & Pompe, 2002) for 1D or 2D (n_ch, n_times) array.
    Returns mean normalized entropy in [0, 1].
    """
    if x.ndim == 1:
        x = x[np.newaxis, :]
    n_ch, n_t = x.shape
    n_embed = n_t - (order - 1) * delay
    if n_embed <= 10:
        return float("nan")

    # Build delay-embedded tensor: (n_ch, order, n_embed)
    embedded = np.stack([x[:, i * delay : i * delay + n_embed] for i in range(order)], axis=1)
    ranks = np.argsort(embedded, axis=1)
    multipliers = (order ** np.arange(order)).reshape(1, order, 1)
    codes = np.sum(ranks * multipliers, axis=1)  # (n_ch, n_embed)

    import math
    norm_factor = np.log2(math.factorial(order))
    entropies = []
    for ch_i in range(n_ch):
        _, counts = np.unique(codes[ch_i], return_counts=True)
        probs = counts / counts.sum()
        h = -np.sum(probs * np.log2(probs + 1e-16)) / norm_factor
        entropies.append(float(h))
    return float(np.mean(entropies))


def hjorth_mobility_complexity(x: np.ndarray, sfreq: float) -> Tuple[float, float]:
    """Compute mean Hjorth Mobility (Hz-scaled) and Complexity across channels."""
    if x.ndim == 1:
        x = x[np.newaxis, :]
    dx = np.diff(x, axis=-1) * sfreq
    ddx = np.diff(dx, axis=-1) * sfreq
    var0 = np.var(x, axis=-1) + 1e-16
    var1 = np.var(dx, axis=-1) + 1e-16
    var2 = np.var(ddx, axis=-1) + 1e-16
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / (mob + 1e-16)
    return float(np.mean(mob)), float(np.mean(comp))


def spectral_entropy_norm(
    freqs: np.ndarray,
    psd_2d: np.ndarray,
    fmin: float = 1.0,
    fmax: float = 40.0,
) -> np.ndarray:
    """
    Compute channel-wise normalized Shannon Spectral Entropy in [0, 1] over [fmin, fmax] Hz.
    High values (~1.0) reflect broadband desynchronized/flat spectra; low values reflect narrowband dominance.
    """
    m = (freqs >= fmin) & (freqs <= fmax)
    n_bins = int(np.sum(m))
    if n_bins < 3:
        return np.full(psd_2d.shape[0], np.nan, dtype=float)
    sub = np.maximum(psd_2d[:, m], 1e-20)
    probs = sub / np.sum(sub, axis=1, keepdims=True)
    h = -np.sum(probs * np.log2(probs), axis=1) / np.log2(n_bins)
    return h


def _lz76_word_count_binary_str(s: str) -> int:
    """
    Exact Kaspar & Schuster (1987) LZ76 dictionary complexity count c(N)
    accelerated via C-level Python substring search (`sub in prefix`).
    """
    n = len(s)
    if n == 0:
        return 0
    c = 1
    i = 0
    k = 1
    l_idx = 1
    while True:
        if l_idx + k > n:
            c += 1
            break
        # Check if s[l_idx : l_idx + k] appears inside s[0 : l_idx + k - 1]
        if s[l_idx : l_idx + k] in s[: l_idx + k - 1]:
            k += 1
        else:
            c += 1
            l_idx += k
            k = 1
            if l_idx >= n:
                break
    return c


def lempel_ziv_complexity_channels(x: np.ndarray) -> np.ndarray:
    """
    Compute channel-wise Hilbert-Envelope Median-Thresholded Lempel-Ziv Complexity (LZC),
    normalized by asymptotic Bernoulli-0.5 random expectation `N / log2(N)` (Schartner et al., 2015).
    `x` has shape `(n_ch, n_times)`. Returns 1D array of shape `(n_ch,)`.
    """
    if x.ndim == 1:
        x = x[np.newaxis, :]
    n_ch, n_t = x.shape
    if n_t < 32:
        return np.full(n_ch, np.nan, dtype=float)

    # Demean and compute instantaneous Hilbert amplitude envelope
    x_zero = x - np.mean(x, axis=-1, keepdims=True)
    analytic = signal.hilbert(x_zero, axis=-1)
    env = np.abs(analytic)
    med = np.median(env, axis=-1, keepdims=True)
    bits = (env > med).astype(np.uint8)

    b_norm = n_t / np.log2(n_t)
    out = np.empty(n_ch, dtype=float)
    for ci in range(n_ch):
        # Adjust normalization for any slight deviation from p=0.5 entropy rate
        p1 = float(np.mean(bits[ci]))
        if p1 <= 0.02 or p1 >= 0.98:
            out[ci] = 0.0
            continue
        h_shannon = -p1 * np.log2(p1) - (1.0 - p1) * np.log2(1.0 - p1)
        s_bin = "".join("1" if b else "0" for b in bits[ci])
        c_val = _lz76_word_count_binary_str(s_bin)
        out[ci] = float(c_val / max(1e-9, b_norm * h_shannon))
    return out


def rcmse_multiscale_entropy_epochs(
    epochs_sub_uv: np.ndarray,
    max_scale: int = 20,
    m: int = 2,
    r_factor: float = 0.15,
) -> np.ndarray:
    """
    Compute Epoch-Pooled Refined Composite Multiscale Sample Entropy (RCMSE; Wu et al., 2014;
    Kosciessa et al., 2020) across scales `tau = 1 .. max_scale` without splicing across epoch boundaries.

    Parameters
    ----------
    epochs_sub_uv : np.ndarray
        Clean EEG epochs of shape `(n_ep, n_ch_sel, n_times)`.
    Returns
    -------
    mse_mat : np.ndarray
        Array of shape `(n_ch_sel, max_scale)` with RCMSE at each temporal scale `tau = 1..max_scale`.
    """
    n_ep, n_sel, n_t = epochs_sub_uv.shape
    mse_mat = np.full((n_sel, max_scale), np.nan, dtype=float)
    if n_ep == 0 or n_sel == 0 or n_t < 40:
        return mse_mat

    # Fixed similarity tolerance r = 0.15 * global SD per channel across clean epochs (Costa et al., 2002)
    ch_sd = np.std(epochs_sub_uv, axis=(0, 2)) + 1e-12
    r_tol = (r_factor * ch_sd).reshape(1, n_sel, 1, 1)  # broadcastable over (n_ep, n_sel, M, M)

    for tau in range(1, max_scale + 1):
        # Up to 4 evenly spaced composite coarse-graining offsets k in [0, tau-1]
        n_comp_k = min(tau, 4)
        k_offsets = np.linspace(0, tau - 1, num=n_comp_k, dtype=int) if tau > 1 else [0]

        sum_nm = np.zeros(n_sel, dtype=np.float64)
        sum_nm1 = np.zeros(n_sel, dtype=np.float64)

        for k_off in k_offsets:
            avail = n_t - int(k_off)
            L = avail // tau
            M = L - m
            if M < 6:
                continue

            if tau == 1:
                cg = epochs_sub_uv[:, :, :L]
            else:
                trimmed = epochs_sub_uv[:, :, k_off : k_off + L * tau]
                cg = np.mean(trimmed.reshape(n_ep, n_sel, L, tau), axis=-1)

            # Process in small epoch chunks at tau=1 to cap peak boolean memory < 15 MB
            ep_step = 6 if M > 260 else n_ep
            for e0 in range(0, n_ep, ep_step):
                sub_cg = cg[e0 : e0 + ep_step]  # (E_b, C, L)
                z0 = sub_cg[:, :, 0:M]
                z1 = sub_cg[:, :, 1 : M + 1]
                z2 = sub_cg[:, :, 2 : M + 2]

                # Symmetric Chebyshev match matrix on m=2: (E_b, C, M, M)
                match_m = (np.abs(z0[:, :, :, None] - z0[:, :, None, :]) <= r_tol) & (
                    np.abs(z1[:, :, :, None] - z1[:, :, None, :]) <= r_tol
                )
                # Off-diagonal unordered pair counts = (total_true - diagonal_M) / 2
                cnt_m = (np.sum(match_m, axis=(0, 2, 3), dtype=np.int64) - (sub_cg.shape[0] * M)) // 2

                match_m1 = match_m & (np.abs(z2[:, :, :, None] - z2[:, :, None, :]) <= r_tol)
                cnt_m1 = (np.sum(match_m1, axis=(0, 2, 3), dtype=np.int64) - (sub_cg.shape[0] * M)) // 2

                sum_nm += cnt_m
                sum_nm1 += cnt_m1

        valid_ratio = (sum_nm > 0) & (sum_nm1 > 0)
        mse_mat[valid_ratio, tau - 1] = -np.log(sum_nm1[valid_ratio] / sum_nm[valid_ratio])

    return mse_mat


def _pick_roi_indices(ch_names: List[str], candidates: Tuple[str, ...]) -> List[int]:
    upper_map = {c.upper(): i for i, c in enumerate(ch_names)}
    return [upper_map[c.upper()] for c in candidates if c.upper() in upper_map]


def _band_trapz(freqs: np.ndarray, psd_2d: np.ndarray, f1: float, f2: float) -> np.ndarray:
    m = (freqs >= f1) & (freqs <= f2)
    if np.sum(m) < 2:
        idx = np.argmin(np.abs(freqs - 0.5 * (f1 + f2)))
        return psd_2d[:, idx] * max(0.5, f2 - f1)
    return np.trapezoid(psd_2d[:, m], freqs[m], axis=1)


def extract_spectral_and_complexity_features(
    epochs: mne.Epochs,
    is_high_density_64ch: bool,
    bootstrap_epochs_k: int = 30,
    n_boot: int = 50,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """
    Extract full spectral parameterization (1/f + periodic), IAF-individualized bands,
    CAR & CSD Frontal Alpha Asymmetry, ROI ratios, complexity, and Bootstrap-calibrated estimates.
    """
    ep_eeg = epochs.copy().pick("eeg")
    ch_names = list(ep_eeg.ch_names)
    sfreq = float(ep_eeg.info["sfreq"])
    data_uv = ep_eeg.get_data(units="uV")  # (n_ep, n_ch, n_times)
    n_ep, n_ch, n_times = data_uv.shape

    # Welch PSD per epoch -> (n_ep, n_ch, n_freqs) with 0.5 Hz resolution
    nperseg = min(n_times, int(round(sfreq * 2.0)))
    freqs, psd_epochs = signal.welch(data_uv, fs=sfreq, nperseg=nperseg, axis=-1)

    # Bootstrap equal-length calibration across epochs
    rng = np.random.default_rng(rng_seed)
    boot_calibrated = n_ep >= bootstrap_epochs_k
    if boot_calibrated and n_ep > bootstrap_epochs_k:
        boot_psds = []
        for _ in range(n_boot):
            idx_sub = rng.choice(n_ep, size=bootstrap_epochs_k, replace=False)
            boot_psds.append(np.mean(psd_epochs[idx_sub], axis=0))
        mean_psd = np.mean(boot_psds, axis=0)  # Bootstrap-stabilized PSD (n_ch, n_freqs)
        boot_psd_stack = np.stack(boot_psds, axis=0)  # (n_boot, n_ch, n_freqs)
    else:
        mean_psd = np.mean(psd_epochs, axis=0)
        boot_psd_stack = mean_psd[np.newaxis, :, :]

    # Fit channel-wise 1/f specparam + Global/ROI specparam
    ch_exponents = np.zeros(n_ch)
    ch_offsets = np.zeros(n_ch)
    ch_r2 = np.zeros(n_ch)
    ch_periodic_log10 = np.zeros_like(mean_psd)

    for ci in range(n_ch):
        sp = fit_specparam_1f(freqs, mean_psd[ci], fmin=2.0, fmax=38.0)
        ch_exponents[ci] = sp.exponent
        ch_offsets[ci] = sp.offset
        ch_r2[ci] = sp.r_squared
        ch_periodic_log10[ci] = sp.periodic_log10

    global_psd = np.median(mean_psd, axis=0)
    global_sp = fit_specparam_1f(freqs, global_psd, fmin=2.0, fmax=38.0)

    # ROI definitions adaptable to both 16-ch and 64-ch montages
    post_idx = _pick_roi_indices(ch_names, ("O1", "O2", "Oz", "PO7", "PO8", "PO3", "PO4", "P3", "P4", "Pz"))
    if not post_idx:
        post_idx = list(range(n_ch))
    fmt_idx = _pick_roi_indices(ch_names, ("Fz", "FCz", "FC1", "FC2", "F3", "F4", "Cz"))
    if not fmt_idx:
        fmt_idx = list(range(n_ch))
    frontal_idx = _pick_roi_indices(ch_names, ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "AF3", "AF4"))

    post_psd = np.mean(mean_psd[post_idx], axis=0)
    post_sp = fit_specparam_1f(freqs, post_psd, fmin=2.0, fmax=38.0)

    # Individual Alpha Frequency (IAF): Center of Gravity (CoG) & Peak (PAF) on posterior periodic spectrum
    alpha_win = (freqs >= 7.5) & (freqs <= 13.5)
    f_alpha = freqs[alpha_win]
    pos_periodic_alpha = np.maximum(post_sp.periodic_log10[alpha_win], 0.0)

    if np.max(pos_periodic_alpha) >= 0.05 and np.sum(pos_periodic_alpha) > 0:
        iaf_cog = float(np.sum(f_alpha * pos_periodic_alpha) / np.sum(pos_periodic_alpha))
        iaf_paf = float(f_alpha[int(np.argmax(pos_periodic_alpha))])
        iaf_valid = True
    else:
        # Fallback to smoothed raw posterior PSD in [7.5, 13.5] Hz
        raw_a = post_psd[alpha_win]
        iaf_paf = float(f_alpha[int(np.argmax(raw_a))])
        iaf_cog = 10.0
        iaf_valid = False

    # Individualized bands anchored at IAF_CoG (Klimesch, 1999)
    iaf_ref = iaf_cog if iaf_valid else 10.0
    ind_theta_rng = (max(2.0, round(iaf_ref - 6.0, 2)), max(3.5, round(iaf_ref - 2.0, 2)))
    ind_lalpha_rng = (round(iaf_ref - 2.0, 2), round(iaf_ref, 2))
    ind_halpha_rng = (round(iaf_ref, 2), round(iaf_ref + 2.0, 2))
    ind_alpha_rng = (round(iaf_ref - 2.0, 2), round(iaf_ref + 2.0, 2))

    # Channel-wise Fixed & Individualized Bandpowers (Absolute uV^2, Relative 1-40Hz, & 1/f Periodic Excess)
    tot_1_40 = _band_trapz(freqs, mean_psd, 1.0, 40.0) + 1e-12
    ch_delta = _band_trapz(freqs, mean_psd, 1.0, 4.0)
    ch_theta = _band_trapz(freqs, mean_psd, 4.0, 8.0)
    ch_alpha = _band_trapz(freqs, mean_psd, 8.0, 13.0)
    ch_lbeta = _band_trapz(freqs, mean_psd, 13.0, 20.0)
    ch_hbeta = _band_trapz(freqs, mean_psd, 20.0, 30.0)
    ch_beta = _band_trapz(freqs, mean_psd, 13.0, 30.0)

    ch_ind_theta = _band_trapz(freqs, mean_psd, *ind_theta_rng)
    ch_ind_lalpha = _band_trapz(freqs, mean_psd, *ind_lalpha_rng)
    ch_ind_halpha = _band_trapz(freqs, mean_psd, *ind_halpha_rng)
    ch_ind_alpha = _band_trapz(freqs, mean_psd, *ind_alpha_rng)

    def _mean_periodic_band(f1: float, f2: float) -> np.ndarray:
        m = (freqs >= f1) & (freqs <= f2)
        return np.mean(ch_periodic_log10[:, m], axis=1) if np.any(m) else np.zeros(n_ch)

    ch_per_theta = _mean_periodic_band(4.0, 8.0)
    ch_per_alpha = _mean_periodic_band(8.0, 13.0)
    ch_per_ind_alpha = _mean_periodic_band(*ind_alpha_rng)
    ch_per_beta = _mean_periodic_band(13.0, 30.0)

    # Frontal Alpha Asymmetry (FAA) helper: ln(Right) - ln(Left) + Bootstrap SD
    def _pair_asymmetry(right_ch: str, left_ch: str, band_vals: np.ndarray, f_rng: Tuple[float, float]) -> Tuple[float, float]:
        ir = _pick_roi_indices(ch_names, (right_ch,))
        il = _pick_roi_indices(ch_names, (left_ch,))
        if not ir or not il:
            return float("nan"), float("nan")
        val = float(np.log(band_vals[ir[0]] + 1e-12) - np.log(band_vals[il[0]] + 1e-12))
        if boot_psd_stack.shape[0] > 1:
            b_vals = []
            for b_i in range(boot_psd_stack.shape[0]):
                pr = _band_trapz(freqs, boot_psd_stack[b_i, [ir[0]], :], *f_rng)[0]
                pl = _band_trapz(freqs, boot_psd_stack[b_i, [il[0]], :], *f_rng)[0]
                b_vals.append(float(np.log(pr + 1e-12) - np.log(pl + 1e-12)))
            return round(val, 4), round(float(np.std(b_vals)), 4)
        return round(val, 4), 0.0

    faa_f4_f3_fixed, faa_f4_f3_boot_sd = _pair_asymmetry("F4", "F3", ch_alpha, (8.0, 13.0))
    faa_f4_f3_ind, _ = _pair_asymmetry("F4", "F3", ch_ind_alpha, ind_alpha_rng)
    faa_f8_f7_fixed, _ = _pair_asymmetry("F8", "F7", ch_alpha, (8.0, 13.0))
    paa_p4_p3_fixed, _ = _pair_asymmetry("P4", "P3", ch_alpha, (8.0, 13.0))

    # Reference-free Surface Laplacian (CSD) FAA for 64-ch high-density EEG (Stewart et al., 2014)
    faa_csd_f4_f3 = float("nan")
    faa_csd_f8_f7 = float("nan")
    if is_high_density_64ch and n_ch >= 32:
        try:
            ep_csd = mne.preprocessing.compute_current_source_density(ep_eeg.copy(), verbose="ERROR")
            csd_data = ep_csd.get_data() * 1e6  # scale for numerical stability (ratio cancels units)
            f_c, psd_csd = signal.welch(csd_data, fs=sfreq, nperseg=nperseg, axis=-1)
            mean_csd_psd = np.mean(psd_csd, axis=0)
            csd_ind_alpha = _band_trapz(f_c, mean_csd_psd, *ind_alpha_rng)
            ir4, il3 = _pick_roi_indices(ch_names, ("F4",)), _pick_roi_indices(ch_names, ("F3",))
            if ir4 and il3:
                faa_csd_f4_f3 = round(float(np.log(csd_ind_alpha[ir4[0]] + 1e-16) - np.log(csd_ind_alpha[il3[0]] + 1e-16)), 4)
            ir8, il7 = _pick_roi_indices(ch_names, ("F8",)), _pick_roi_indices(ch_names, ("F7",))
            if ir8 and il7:
                faa_csd_f8_f7 = round(float(np.log(csd_ind_alpha[ir8[0]] + 1e-16) - np.log(csd_ind_alpha[il7[0]] + 1e-16)), 4)
        except Exception:
            pass

    # Non-linear Complexity: Permutation Entropy, Hjorth, Lempel-Ziv (LZC), Spectral Entropy & Multiscale RCMSE (tau=1..20)
    sub_ep_indices = (
        rng.choice(n_ep, size=min(n_ep, bootstrap_epochs_k), replace=False)
        if n_ep > bootstrap_epochs_k
        else np.arange(n_ep)
    )
    ep_cap = sub_ep_indices[:20]
    pe_vals, mob_vals, comp_vals, lzc_ch_list = [], [], [], []
    for ei in ep_cap:
        pe_vals.append(permutation_entropy_fast(data_uv[ei], order=3, delay=1))
        m_v, c_v = hjorth_mobility_complexity(data_uv[ei], sfreq=sfreq)
        mob_vals.append(m_v)
        comp_vals.append(c_v)
        lzc_ch_list.append(lempel_ziv_complexity_channels(data_uv[ei]))

    ch_lzc_mean = np.nanmean(np.stack(lzc_ch_list, axis=0), axis=0) if lzc_ch_list else np.full(n_ch, np.nan)
    ch_spec_ent = spectral_entropy_norm(freqs, mean_psd, fmin=1.0, fmax=40.0)

    # Representative 10-20 channel grid for fast, zero-boundary-splice Epoch-Pooled RCMSE (tau=1..20)
    if n_ch <= 28:
        mse_ch_sel = list(range(n_ch))
    else:
        anchor_1020 = (
            "Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8",
            "FC1", "FCz", "FC2", "C3", "Cz", "C4", "CPz",
            "P3", "Pz", "P4", "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
        )
        mse_ch_sel = _pick_roi_indices(ch_names, anchor_1020)
        if len(mse_ch_sel) < 8:
            mse_ch_sel = list(range(0, n_ch, max(1, n_ch // 24)))

    mse_mat = rcmse_multiscale_entropy_epochs(data_uv[ep_cap][:, mse_ch_sel, :], max_scale=20, m=2, r_factor=0.15)
    mse_curve_global = np.nanmean(mse_mat, axis=0)  # shape (20,) for tau=1..20

    sel_frontal_pos = [i for i, ch_i in enumerate(mse_ch_sel) if ch_i in set(frontal_idx or fmt_idx)]
    sel_post_pos = [i for i, ch_i in enumerate(mse_ch_sel) if ch_i in set(post_idx)]
    mse_curve_frontal = np.nanmean(mse_mat[sel_frontal_pos], axis=0) if sel_frontal_pos else mse_curve_global
    mse_curve_post = np.nanmean(mse_mat[sel_post_pos], axis=0) if sel_post_pos else mse_curve_global

    mse_fine_global = float(np.nanmean(mse_curve_global[0:5]))
    mse_mid_global = float(np.nanmean(mse_curve_global[5:10]))
    mse_coarse_global = float(np.nanmean(mse_curve_global[10:20]))
    mse_diff_cf = mse_coarse_global - mse_fine_global
    mse_auc_global = float(np.trapezoid(np.nan_to_num(mse_curve_global, nan=0.0), dx=1.0))

    mse_coarse_frontal = float(np.nanmean(mse_curve_frontal[10:20]))
    mse_coarse_posterior = float(np.nanmean(mse_curve_post[10:20]))
    lzc_global = float(np.nanmean(ch_lzc_mean))
    lzc_frontal = float(np.nanmean(ch_lzc_mean[frontal_idx])) if frontal_idx else lzc_global
    lzc_posterior = float(np.nanmean(ch_lzc_mean[post_idx]))
    spec_ent_global = float(np.nanmean(ch_spec_ent))

    fmt_uv2 = float(np.mean(ch_theta[fmt_idx]))
    fmt_rel = float(np.mean(ch_theta[fmt_idx] / tot_1_40[fmt_idx]))
    fmt_per = float(np.mean(ch_per_theta[fmt_idx]))
    post_alpha_uv2 = float(np.mean(ch_alpha[post_idx]))
    post_ind_alpha_uv2 = float(np.mean(ch_ind_alpha[post_idx]))
    post_alpha_rel = float(np.mean(ch_alpha[post_idx] / tot_1_40[post_idx]))
    post_alpha_per = float(np.mean(ch_per_ind_alpha[post_idx]))
    frontal_beta_uv2 = float(np.mean(ch_beta[frontal_idx])) if frontal_idx else float(np.mean(ch_beta))
    tbr_frontal = round(fmt_uv2 / (frontal_beta_uv2 + 1e-12), 4)
    atr_mindfulness = round(post_ind_alpha_uv2 / (fmt_uv2 + 1e-12), 4)

    summary_scalars: Dict[str, Any] = {
        "n_clean_epochs_2s": int(n_ep),
        "clean_duration_sec": round(n_ep * 2.0, 2),
        "bootstrap_calibrated": bool(boot_calibrated),
        "bootstrap_k_epochs": int(min(n_ep, bootstrap_epochs_k)),
        # 1/f Aperiodic (specparam)
        "aperiodic_exponent_global": global_sp.exponent,
        "aperiodic_offset_global": global_sp.offset,
        "specparam_r2_global": global_sp.r_squared,
        "specparam_mae_global": global_sp.mae_error,
        "aperiodic_exponent_frontal": round(float(np.mean(ch_exponents[frontal_idx])), 4) if frontal_idx else global_sp.exponent,
        "aperiodic_exponent_posterior": round(float(np.mean(ch_exponents[post_idx])), 4),
        # IAF & Individualized Bands
        "iaf_cog_hz": round(iaf_cog, 3),
        "iaf_paf_hz": round(iaf_paf, 3),
        "iaf_valid_peak": bool(iaf_valid),
        "ind_alpha_band_hz": f"{ind_alpha_rng[0]:.2f}-{ind_alpha_rng[1]:.2f}",
        # Canonical Mindfulness & Addiction ROIs
        "fmt_theta_uv2": round(fmt_uv2, 4),
        "fmt_theta_rel": round(fmt_rel, 4),
        "fmt_theta_periodic_log10": round(fmt_per, 4),
        "posterior_alpha_uv2": round(post_alpha_uv2, 4),
        "posterior_ind_alpha_uv2": round(post_ind_alpha_uv2, 4),
        "posterior_alpha_rel": round(post_alpha_rel, 4),
        "posterior_alpha_periodic_log10": round(post_alpha_per, 4),
        "ind_low_alpha1_post_uv2": round(float(np.mean(ch_ind_lalpha[post_idx])), 4),
        "ind_high_alpha2_post_uv2": round(float(np.mean(ch_ind_halpha[post_idx])), 4),
        "tbr_frontal_theta_beta": tbr_frontal,
        "atr_posterior_alpha_fmt": atr_mindfulness,
        # Asymmetry (CAR & 64-ch CSD)
        "faa_f4_f3_fixed": faa_f4_f3_fixed,
        "faa_f4_f3_boot_sd": faa_f4_f3_boot_sd,
        "faa_f4_f3_iaf": faa_f4_f3_ind,
        "faa_f8_f7_fixed": faa_f8_f7_fixed,
        "paa_p4_p3_fixed": paa_p4_p3_fixed,
        "faa_csd_f4_f3_iaf": faa_csd_f4_f3,
        "faa_csd_f8_f7_iaf": faa_csd_f8_f7,
        # Complexity & Entropy Family (Paper 2 Core Endpoints)
        "perm_entropy_norm": round(float(np.nanmean(pe_vals)), 4),
        "spectral_entropy_norm": round(spec_ent_global, 4) if np.isfinite(spec_ent_global) else np.nan,
        "lzc_norm_global": round(lzc_global, 4) if np.isfinite(lzc_global) else np.nan,
        "lzc_norm_frontal": round(lzc_frontal, 4) if np.isfinite(lzc_frontal) else np.nan,
        "lzc_norm_posterior": round(lzc_posterior, 4) if np.isfinite(lzc_posterior) else np.nan,
        "mse_fine_1_5": round(mse_fine_global, 4) if np.isfinite(mse_fine_global) else np.nan,
        "mse_mid_6_10": round(mse_mid_global, 4) if np.isfinite(mse_mid_global) else np.nan,
        "mse_coarse_11_20": round(mse_coarse_global, 4) if np.isfinite(mse_coarse_global) else np.nan,
        "mse_slope_coarse_minus_fine": round(mse_diff_cf, 4) if np.isfinite(mse_diff_cf) else np.nan,
        "mse_auc_1_20": round(mse_auc_global, 4) if np.isfinite(mse_auc_global) else np.nan,
        "mse_frontal_coarse_11_20": round(mse_coarse_frontal, 4) if np.isfinite(mse_coarse_frontal) else np.nan,
        "mse_posterior_coarse_11_20": round(mse_coarse_posterior, 4) if np.isfinite(mse_coarse_posterior) else np.nan,
        "hjorth_mobility_hz": round(float(np.nanmean(mob_vals)), 4),
        "hjorth_complexity": round(float(np.nanmean(comp_vals)), 4),
    }

    # Region-level Long-format rows for R / LMM / Seaborn
    roi_defs = {
        "Frontal_Midline": fmt_idx,
        "Frontal_All": frontal_idx if frontal_idx else fmt_idx,
        "Posterior_OccipitoParietal": post_idx,
        "Whole_Scalp": list(range(n_ch)),
    }
    long_rows: List[Dict[str, Any]] = []
    for r_name, r_idx in roi_defs.items():
        if not r_idx:
            continue
        long_rows.extend([
            {"roi": r_name, "domain": "aperiodic", "metric": "exponent_1f", "value": round(float(np.mean(ch_exponents[r_idx])), 4)},
            {"roi": r_name, "domain": "aperiodic", "metric": "offset_1f", "value": round(float(np.mean(ch_offsets[r_idx])), 4)},
            {"roi": r_name, "domain": "periodic_log10", "metric": "theta_4_8", "value": round(float(np.mean(ch_per_theta[r_idx])), 4)},
            {"roi": r_name, "domain": "periodic_log10", "metric": "alpha_iaf", "value": round(float(np.mean(ch_per_ind_alpha[r_idx])), 4)},
            {"roi": r_name, "domain": "periodic_log10", "metric": "beta_13_30", "value": round(float(np.mean(ch_per_beta[r_idx])), 4)},
            {"roi": r_name, "domain": "rel_power", "metric": "delta_1_4", "value": round(float(np.mean(ch_delta[r_idx] / tot_1_40[r_idx])), 4)},
            {"roi": r_name, "domain": "rel_power", "metric": "theta_4_8", "value": round(float(np.mean(ch_theta[r_idx] / tot_1_40[r_idx])), 4)},
            {"roi": r_name, "domain": "rel_power", "metric": "ind_alpha", "value": round(float(np.mean(ch_ind_alpha[r_idx] / tot_1_40[r_idx])), 4)},
            {"roi": r_name, "domain": "rel_power", "metric": "beta_13_30", "value": round(float(np.mean(ch_beta[r_idx] / tot_1_40[r_idx])), 4)},
            {"roi": r_name, "domain": "complexity", "metric": "lzc_norm", "value": round(float(np.nanmean(ch_lzc_mean[r_idx])), 4)},
            {"roi": r_name, "domain": "complexity", "metric": "spectral_entropy_norm", "value": round(float(np.nanmean(ch_spec_ent[r_idx])), 4)},
        ])

    return {
        "scalars": summary_scalars,
        "long_rows": long_rows,
        "freqs": freqs,
        "mean_psd": mean_psd,
        "post_psd": post_psd,
        "post_specparam": post_sp,
        "global_specparam": global_sp,
        "ch_names": ch_names,
        "ch_exponents": ch_exponents,
        "ch_per_ind_alpha": ch_per_ind_alpha,
        "ch_per_theta": ch_per_theta,
        "ind_alpha_rng": ind_alpha_rng,
        "mse_scales": np.arange(1, 21),
        "mse_curve_global": mse_curve_global,
        "mse_curve_frontal": mse_curve_frontal,
        "mse_curve_posterior": mse_curve_post,
    }
