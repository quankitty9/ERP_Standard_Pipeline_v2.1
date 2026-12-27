#!/usr/bin/env python3
"""
Computational Psychiatry Engine: Wiener Drift-Diffusion & Single-Trial Neural-DDM
=================================================================================
Pure, stateless mathematical engine for Paper 3 (`EEG-HDDM` Computational Psychiatry):

  1. Exact Navarro & Fuss (2009, J. Math. Psychol.) analytical series expansion
     for the Wiener First-Passage Time (FPT) density f(RT, Choice | a, v, z, t0)
     with Ratcliff & Tuerlinckx (2002) 5% contaminant-lapse robustness (`p_outlier=0.05`)
     and Empirical-Bayes MAP shrinkage priors (Wiecki et al., 2013 `HDDM` standard).
  2. Stage-specific (`cr_pre`, `cr_post`, `cr_all`) cue-conditioned DDM parameter
     estimation (`ddm_a`, `ddm_v_smk`, `ddm_v_neu`, `ddm_dCue_v`, `ddm_t0_sec`).
  3. Trial-by-Trial Neural-Wiener Regression (`Paper 3 Figure 1 Panel C`):
       a_{i,t} = softplus(alpha_0 + beta_FMT * FMT_{i,t} + beta_ISPC * ISPC_{i,t})
       v_{i,t} = v_{cond(t)} + gamma_LPP * LPP_{i,t}
     plus response-time coupling with Post-Movement Motor Beta Rebound (`PMBR`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
from scipy.optimize import minimize


# Precompute series index vectors for vectorized Navarro-Fuss evaluation
_K_SMALL = np.arange(-6, 7, dtype=np.float64).reshape(1, -1)   # 13 terms for tau < 0.22
_K_LARGE = np.arange(1, 10, dtype=np.float64).reshape(1, -1)   # 9 terms for tau >= 0.22


def _fpt_zero_drift_lower(tau: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Exact standard Wiener first-passage density f_0(tau | w) at lower boundary 0
    for unit boundary separation (a=1) and zero drift (v=0), switching smoothly
    between Navarro & Fuss (2009) small-time and large-time expansions at tau = 0.22.
    """
    tau_arr = np.asarray(tau, dtype=np.float64)
    w_arr = np.broadcast_to(np.asarray(w, dtype=np.float64), tau_arr.shape)
    out = np.zeros_like(tau_arr, dtype=np.float64)

    valid = tau_arr > 1e-7
    if not np.any(valid):
        return out

    small_mask = valid & (tau_arr < 0.22)
    large_mask = valid & (tau_arr >= 0.22)

    if np.any(small_mask):
        ts = tau_arr[small_mask].reshape(-1, 1)
        ws = w_arr[small_mask].reshape(-1, 1)
        terms = (ws + 2.0 * _K_SMALL) * np.exp(-((ws + 2.0 * _K_SMALL) ** 2) / (2.0 * ts))
        out[small_mask] = np.sum(terms, axis=1) / np.sqrt(2.0 * np.pi * (ts[:, 0] ** 3))

    if np.any(large_mask):
        tl = tau_arr[large_mask].reshape(-1, 1)
        wl = w_arr[large_mask].reshape(-1, 1)
        terms = _K_LARGE * np.exp(-0.5 * (_K_LARGE ** 2) * (np.pi ** 2) * tl) * np.sin(_K_LARGE * np.pi * wl)
        out[large_mask] = np.pi * np.sum(terms, axis=1)

    return np.maximum(out, 0.0)


def wiener_first_passage_density(
    rt_sec: np.ndarray,
    choice_upper: np.ndarray,
    a: np.ndarray | float,
    v: np.ndarray | float,
    t0: np.ndarray | float,
    w: float = 0.5,
    p_outlier: float = 0.05,
    rt_max_span: float = 1.35,
) -> np.ndarray:
    """
    Vectorized Wiener First-Passage Time (FPT) likelihood for joint (RT, Choice):
      - `choice_upper == 1`: Correct stimulus-mapped response (hits upper boundary `a`)
      - `choice_upper == 0`: Impulsive commission slip (hits lower boundary `0`)
    Includes Ratcliff-Tuerlinckx contaminant mixture (`p_outlier`) for outlier robustness.
    """
    rt = np.asarray(rt_sec, dtype=np.float64)
    ch = np.asarray(choice_upper, dtype=np.int8)
    a_v = np.broadcast_to(np.asarray(a, dtype=np.float64), rt.shape)
    v_v = np.broadcast_to(np.asarray(v, dtype=np.float64), rt.shape)
    t0_v = np.broadcast_to(np.asarray(t0, dtype=np.float64), rt.shape)

    dt = rt - t0_v
    dens = np.zeros_like(rt, dtype=np.float64)
    pos = (dt > 1e-4) & (a_v > 0.15)

    if np.any(pos):
        a_p = a_v[pos]
        v_p = v_v[pos]
        dt_p = dt[pos]
        ch_p = ch[pos]

        # Symmetry mapping: upper boundary (choice=1) uses v_eff = -v, w_eff = 1 - w
        v_eff = np.where(ch_p == 1, -v_p, v_p)
        w_eff = np.where(ch_p == 1, 1.0 - w, w)

        tau_p = dt_p / (a_p ** 2)
        f0 = _fpt_zero_drift_lower(tau_p, w_eff)
        exp_arg = np.clip(-v_eff * a_p * w_eff - 0.5 * (v_eff ** 2) * dt_p, -60.0, 60.0)
        dens[pos] = (1.0 / (a_p ** 2)) * np.exp(exp_arg) * f0

    # Contaminant mixture model (5% uniform random choice x uniform RT in [0.1, 1.45]s)
    unif_dens = 0.5 / max(0.5, rt_max_span)
    mix_dens = (1.0 - p_outlier) * dens + p_outlier * unif_dens
    return np.maximum(mix_dens, 1e-14)


def fit_stage_wiener_ddm(
    df_stage_trials: pd.DataFrame,
    include_reversed_blocks: bool = False,
) -> Dict[str, float]:
    """
    Fit Empirical-Bayes MAP Wiener Drift-Diffusion Model on a single stage (`cr_pre`, `cr_post`, `cr_all`):
      - Boundary separation `ddm_a` (impulse restraint / cautionary response threshold)
      - Neutral drift rate `ddm_v_neu` & Smoking cue drift rate `ddm_v_smk`
      - Cue drift difference `ddm_dCue_v = v_smk - v_neu`
      - Non-decision time `ddm_t0_sec`
    """
    nan_res = {
        "ddm_n_trials": 0,
        "ddm_a": np.nan,
        "ddm_v_neu": np.nan,
        "ddm_v_smk": np.nan,
        "ddm_dCue_v": np.nan,
        "ddm_t0_sec": np.nan,
        "ddm_bic": np.nan,
    }
    if df_stage_trials is None or df_stage_trials.empty:
        return nan_res

    sub = df_stage_trials.copy()
    if not include_reversed_blocks and "block_key_reversed" in sub.columns:
        sub = sub[~sub["block_key_reversed"].astype(bool)]

    sub = sub[
        sub["choice_acc"].isin([0, 1])
        & sub["rt_sec"].notna()
        & (sub["rt_sec"] >= 0.15)
        & (sub["rt_sec"] <= 1.20)
    ]
    n_smk = int((sub["cue_is_smoking"] == 1).sum())
    n_neu = int((sub["cue_is_smoking"] == 0).sum())
    if n_smk < 8 or n_neu < 15:
        return nan_res

    rt = sub["rt_sec"].to_numpy(dtype=np.float64)
    ch = sub["choice_acc"].to_numpy(dtype=np.int8)
    is_smk = sub["cue_is_smoking"].to_numpy(dtype=np.int8)

    min_rt_q05 = float(np.quantile(rt, 0.03))
    t0_max = max(0.11, min(0.42, 0.90 * min_rt_q05))
    t0_init = max(0.09, min(t0_max - 0.02, 0.72 * min_rt_q05))

    # EZ-inspired moment warm-start
    p_corr = np.clip(float(np.mean(ch)), 0.55, 0.985)
    var_rt = max(1e-4, float(np.var(rt[ch == 1])) if np.sum(ch == 1) > 3 else float(np.var(rt)))
    logit_p = np.log(p_corr / (1.0 - p_corr))
    v_init = float(np.clip(np.sign(p_corr - 0.5) * ((logit_p * (p_corr**2 * logit_p - p_corr * logit_p + p_corr - 0.5) / var_rt) ** 0.25), 0.8, 3.8))
    a_init = float(np.clip(logit_p / max(0.5, v_init), 0.75, 2.20))

    def _neg_log_post(theta: np.ndarray) -> float:
        a_p, v_n, v_s, t0_p = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3])
        v_trial = np.where(is_smk == 1, v_s, v_n)
        lik = wiener_first_passage_density(rt, ch, a=a_p, v=v_trial, t0=t0_p, w=0.5, p_outlier=0.05)
        nll = -float(np.sum(np.log(lik)))

        # Weakly-informative Empirical-Bayes HDDM priors (Wiecki et al., 2013)
        prior_pen = (
            0.5 * ((a_p - 1.30) / 0.55) ** 2
            + 0.5 * ((v_n - 2.40) / 1.50) ** 2
            + 0.5 * ((v_s - 2.00) / 1.50) ** 2
            + 0.5 * ((t0_p - 0.21) / 0.08) ** 2
        )
        return nll + prior_pen

    x0 = np.array([a_init, v_init, max(0.5, v_init - 0.3), t0_init], dtype=np.float64)
    bounds = [(0.45, 3.20), (-1.50, 6.00), (-1.50, 6.00), (0.08, t0_max)]

    try:
        opt = minimize(_neg_log_post, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180})
        a_hat, vn_hat, vs_hat, t0_hat = [float(v) for v in opt.x]
        v_tr = np.where(is_smk == 1, vs_hat, vn_hat)
        ll_pure = float(np.sum(np.log(wiener_first_passage_density(rt, ch, a=a_hat, v=v_tr, t0=t0_hat))))
        bic = 4.0 * np.log(len(rt)) - 2.0 * ll_pure
    except Exception:
        return nan_res

    return {
        "ddm_n_trials": int(len(rt)),
        "ddm_a": round(a_hat, 4),
        "ddm_v_neu": round(vn_hat, 4),
        "ddm_v_smk": round(vs_hat, 4),
        "ddm_dCue_v": round(vs_hat - vn_hat, 4),
        "ddm_t0_sec": round(t0_hat, 4),
        "ddm_bic": round(bic, 2),
    }


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def fit_single_trial_neural_ddm_links(
    df_visit_trials: pd.DataFrame,
    base_ddm_all: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Fit Trial-by-Trial Neural-Informed Wiener Drift-Diffusion Regression (`Paper 3 Figure 1 Panel C`):
      - Boundary link: a_t = softplus(alpha_0 + beta_FMT * FMT_z + beta_ISPC * ISPC_z)
      - Drift link:    v_t = v_{cond(t)} + gamma_LPP * LPP_z
      - Motor Beta PMBR coupling with trial RT (`beta_PMBR_rt_ms`)
    Returns regularized Empirical-Bayes MAP slopes for longitudinal RCT analysis.
    """
    nan_links = {
        "ddm_beta_FMT_to_boundary": np.nan,
        "ddm_beta_ISPC_to_boundary": np.nan,
        "ddm_gamma_LPP_to_drift": np.nan,
        "ddm_beta_PMBR_rt_ms": np.nan,
    }
    if df_visit_trials is None or df_visit_trials.empty:
        return nan_links

    sub = df_visit_trials.copy()
    if "block_key_reversed" in sub.columns:
        sub = sub[~sub["block_key_reversed"].astype(bool)]

    req_cols = ["rt_sec", "choice_acc", "cue_is_smoking", "st_FMT_theta_db_z", "st_ISPC_theta_fc_dlpfc_z", "st_LPP_uv_z"]
    if not all(c in sub.columns for c in req_cols):
        return nan_links

    sub_valid = sub[
        sub["choice_acc"].isin([0, 1])
        & sub["rt_sec"].between(0.15, 1.20)
        & sub["st_FMT_theta_db_z"].notna()
        & sub["st_ISPC_theta_fc_dlpfc_z"].notna()
        & sub["st_LPP_uv_z"].notna()
    ]
    if len(sub_valid) < 40:
        return nan_links

    if base_ddm_all is None or not np.isfinite(base_ddm_all.get("ddm_a", np.nan)):
        base_ddm_all = fit_stage_wiener_ddm(sub_valid)
    if not np.isfinite(base_ddm_all.get("ddm_a", np.nan)):
        return nan_links

    a0 = float(base_ddm_all["ddm_a"])
    vn0 = float(base_ddm_all["ddm_v_neu"])
    vs0 = float(base_ddm_all["ddm_v_smk"])
    t0_fixed = float(base_ddm_all["ddm_t0_sec"])
    # Inverse softplus of a0
    alpha0_init = float(np.log(np.expm1(max(0.35, a0))))

    rt = sub_valid["rt_sec"].to_numpy(dtype=np.float64)
    ch = sub_valid["choice_acc"].to_numpy(dtype=np.int8)
    is_smk = sub_valid["cue_is_smoking"].to_numpy(dtype=np.int8)
    fmt_z = np.clip(sub_valid["st_FMT_theta_db_z"].to_numpy(dtype=np.float64), -3.5, 3.5)
    ispc_z = np.clip(sub_valid["st_ISPC_theta_fc_dlpfc_z"].to_numpy(dtype=np.float64), -3.5, 3.5)
    lpp_z = np.clip(sub_valid["st_LPP_uv_z"].to_numpy(dtype=np.float64), -3.5, 3.5)

    def _neg_log_neural_ddm(params: np.ndarray) -> float:
        alp0, b_fmt, b_ispc, v_n, v_s, g_lpp = [float(p) for p in params]
        a_t = np.clip(_softplus(alp0 + b_fmt * fmt_z + b_ispc * ispc_z), 0.35, 3.50)
        v_t = np.where(is_smk == 1, v_s, v_n) + g_lpp * lpp_z
        lik = wiener_first_passage_density(rt, ch, a=a_t, v=v_t, t0=t0_fixed, w=0.5, p_outlier=0.05)
        nll = -float(np.sum(np.log(lik)))
        # Shrinkage prior N(0, 0.25^2) on standardized neural link slopes (matches HDDMRegressor prior)
        reg = (
            0.5 * ((alp0 - alpha0_init) / 0.50) ** 2
            + 0.5 * (b_fmt / 0.25) ** 2
            + 0.5 * (b_ispc / 0.25) ** 2
            + 0.5 * (g_lpp / 0.35) ** 2
        )
        return nll + reg

    p0 = np.array([alpha0_init, 0.0, 0.0, vn0, vs0, 0.0], dtype=np.float64)
    bnds = [(-1.5, 3.2), (-0.8, 0.8), (-0.8, 0.8), (-1.5, 6.0), (-1.5, 6.0), (-1.2, 1.2)]

    b_fmt_hat, b_ispc_hat, g_lpp_hat = np.nan, np.nan, np.nan
    try:
        opt = minimize(_neg_log_neural_ddm, p0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 140})
        _, b_fmt_hat, b_ispc_hat, _, _, g_lpp_hat = [float(x) for x in opt.x]
    except Exception:
        pass

    # Trial-wise Motor Beta Rebound (PMBR) -> RT linear slope (ms per SD of PMBR, controlling condition)
    pmbr_slope_ms = np.nan
    if "st_PMBR_beta_db_z" in sub_valid.columns:
        sub_m = sub_valid[sub_valid["st_PMBR_beta_db_z"].notna() & (sub_valid["choice_acc"] == 1)]
        if len(sub_m) >= 25:
            X = np.column_stack([
                np.ones(len(sub_m)),
                sub_m["cue_is_smoking"].to_numpy(dtype=float),
                sub_m["st_PMBR_beta_db_z"].to_numpy(dtype=float),
            ])
            y_ms = sub_m["rt_sec"].to_numpy(dtype=float) * 1000.0
            try:
                coef, _, _, _ = np.linalg.lstsq(X, y_ms, rcond=None)
                pmbr_slope_ms = float(coef[2])
            except Exception:
                pass

    return {
        "ddm_beta_FMT_to_boundary": round(b_fmt_hat, 4) if np.isfinite(b_fmt_hat) else np.nan,
        "ddm_beta_ISPC_to_boundary": round(b_ispc_hat, 4) if np.isfinite(b_ispc_hat) else np.nan,
        "ddm_gamma_LPP_to_drift": round(g_lpp_hat, 4) if np.isfinite(g_lpp_hat) else np.nan,
        "ddm_beta_PMBR_rt_ms": round(pmbr_slope_ms, 3) if np.isfinite(pmbr_slope_ms) else np.nan,
    }
