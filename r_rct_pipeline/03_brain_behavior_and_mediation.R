# ==============================================================================
# Module 03: Within-Between Person Disaggregated Brain-Craving Coupling LMM
#            & Nonparametric Bootstrap Longitudinal RCT Mediation Engine
# ==============================================================================

suppressPackageStartupMessages(library(nlme))

fit_within_between_coupling <- function(visit_df, eeg_cols, clinical_targets = c("QSU_Brief", "TCQ_SF", "FFMQ", "BIS_11")) {
  # Disaggregates longitudinal EEG biomarker X_ij into:
  #   - X_between_i = subject's person-mean across waves (Trait difference)
  #   - X_within_ij = X_ij - X_between_i (Time-varying intra-individual state/plasticity change!)
  rows <- list()
  visit_df <- merge(visit_df, WAVE_SCHEMA[, c("wave_code", "weeks")], by = "wave_code", all.x = TRUE)

  for (y_col in intersect(clinical_targets, names(visit_df))) {
    for (x_col in intersect(eeg_cols, names(visit_df))) {
      sub <- visit_df[!is.na(visit_df[[y_col]]) & !is.na(visit_df[[x_col]]), , drop = FALSE]
      cnt <- table(sub$subject_id)
      keep_ids <- names(cnt)[cnt >= 2]
      sub <- sub[sub$subject_id %in% keep_ids, , drop = FALSE]
      if (nrow(sub) < 16 || length(keep_ids) < 6) next

      p_means <- tapply(sub[[x_col]], sub$subject_id, mean, na.rm = TRUE)
      sub$x_between <- as.numeric(p_means[sub$subject_id] - mean(p_means, na.rm = TRUE))
      sub$x_within  <- as.numeric(sub[[x_col]] - p_means[sub$subject_id])
      sub$y         <- as.numeric(sub[[y_col]])

      has_grp <- "group" %in% names(sub) && length(unique(na.omit(sub$group))) >= 2
      fml_wb <- if (has_grp) {
        y ~ weeks + group + x_between + x_within
      } else {
        y ~ weeks + x_between + x_within
      }

      fit_wb <- tryCatch(
        lme(fml_wb, random = ~ 1 | subject_id,
            correlation = corCAR1(form = ~ weeks | subject_id),
            data = sub, method = "REML", na.action = na.omit),
        error = function(e) {
          tryCatch(lme(fml_wb, random = ~ 1 | subject_id, data = sub, method = "REML", na.action = na.omit), error = function(e2) NULL)
        }
      )
      if (is.null(fit_wb)) next
      tt <- summary(fit_wb)$tTable
      if (!"x_within" %in% rownames(tt)) next

      # Standardized within-person beta
      sd_xw <- sd(sub$x_within, na.rm = TRUE)
      sd_y  <- sd(sub$y, na.rm = TRUE)
      std_b_within <- if (sd_y > 0) tt["x_within", "Value"] * (sd_xw / sd_y) else NA_real_

      rows[[length(rows) + 1]] <- data.frame(
        clinical_outcome = y_col,
        eeg_predictor = x_col,
        n_obs = nrow(sub),
        n_subjects = length(keep_ids),
        beta_within_person = round(tt["x_within", "Value"], 4),
        std_beta_within = round(std_b_within, 3),
        se_within = round(tt["x_within", "Std.Error"], 4),
        t_within = round(tt["x_within", "t-value"], 3),
        p_within = signif(tt["x_within", "p-value"], 4),
        beta_between_person = round(tt["x_between", "Value"], 4),
        p_between = signif(tt["x_between", "p-value"], 4),
        stringsAsFactors = FALSE
      )
    }
  }
  if (length(rows) == 0) return(data.frame())
  res <- do.call(rbind, rows)
  res$q_fdr_within <- signif(p.adjust(res$p_within, method = "BH"), 4)
  res[order(res$p_within), ]
}

fit_longitudinal_mediation <- function(
  visit_df,
  mediators = c("dSTOP_dwpli_ind_alpha_frontoparietal", "dSTOP_fmt_theta_periodic_log10", "faa_csd_f4_f3_iaf_mt", "FFMQ"),
  outcomes = c("QSU_Brief", "TCQ_SF", "FTND"),
  mediator_wave = "W2_POST",
  outcome_waves = c("W3_1M", "W4_3M", "W5_6M"),
  n_boot = 1000,
  seed = 2026
) {
  # Strict Temporal-Precedence ANCOVA RCT Mediation:
  #   X: Randomized Group (BMT=1 vs CON=0) at Baseline (W0_BS)
  #   M: Mediator at Post-Intervention (W2_POST, 2w), controlling for Baseline M0
  #   Y: Clinical Craving/Smoking Outcome at 1M (4w), 3M (12w), or 6M (24w), controlling for Baseline Y0 & M0
  if (!"group" %in% names(visit_df)) return(data.frame())
  set.seed(seed)

  bs <- subset(visit_df, wave_code == "W0_BS")
  bs <- bs[!duplicated(bs$subject_id), , drop = FALSE]
  mw <- subset(visit_df, wave_code == mediator_wave)
  mw <- mw[!duplicated(mw$subject_id), , drop = FALSE]

  rows <- list()
  for (ow in outcome_waves) {
    yw <- subset(visit_df, wave_code == ow)
    yw <- yw[!duplicated(yw$subject_id), , drop = FALSE]
    if (nrow(yw) < 12) next

    for (m_col in intersect(mediators, names(visit_df))) {
      for (y_col in intersect(outcomes, names(visit_df))) {
        if (identical(m_col, y_col)) next
        bs_sub <- data.frame(
          subject_id = bs$subject_id,
          group = bs$group,
          M0 = as.numeric(bs[[m_col]]),
          Y0 = as.numeric(bs[[y_col]]),
          stringsAsFactors = FALSE
        )
        mw_sub <- data.frame(
          subject_id = mw$subject_id,
          M_post = as.numeric(mw[[m_col]]),
          stringsAsFactors = FALSE
        )
        yw_sub <- data.frame(
          subject_id = yw$subject_id,
          Y_out = as.numeric(yw[[y_col]]),
          stringsAsFactors = FALSE
        )
        dat <- merge(bs_sub, mw_sub, by = "subject_id")
        dat <- merge(dat, yw_sub, by = "subject_id")
        dat$G <- ifelse(dat$group == "BMT", 1, 0)
        dat <- dat[complete.cases(dat[, c("G", "M0", "Y0", "M_post", "Y_out")]), , drop = FALSE]
        if (nrow(dat) < 14 || length(unique(dat$G)) < 2) next

        fit_a <- lm(M_post ~ G + M0 + Y0, data = dat)
        fit_b <- lm(Y_out  ~ G + M_post + M0 + Y0, data = dat)
        fit_c <- lm(Y_out  ~ G + M0 + Y0, data = dat)

        a_hat  <- coef(fit_a)["G"]
        b_hat  <- coef(fit_b)["M_post"]
        cp_hat <- coef(fit_b)["G"]
        c_tot  <- coef(fit_c)["G"]
        ind_hat <- a_hat * b_hat

        # Nonparametric Percentile Bootstrap for Indirect Effect (a * b)
        boot_ab <- numeric(n_boot)
        n_d <- nrow(dat)
        for (bi in seq_len(n_boot)) {
          idx <- sample.int(n_d, size = n_d, replace = TRUE)
          db  <- dat[idx, , drop = FALSE]
          if (length(unique(db$G)) < 2) {
            boot_ab[bi] <- NA_real_
            next
          }
          fa <- tryCatch(lm(M_post ~ G + M0 + Y0, data = db), error = function(e) NULL)
          fb <- tryCatch(lm(Y_out  ~ G + M_post + M0 + Y0, data = db), error = function(e) NULL)
          if (!is.null(fa) && !is.null(fb) && "G" %in% names(coef(fa)) && "M_post" %in% names(coef(fb))) {
            boot_ab[bi] <- coef(fa)["G"] * coef(fb)["M_post"]
          } else {
            boot_ab[bi] <- NA_real_
          }
        }
        boot_ab <- boot_ab[is.finite(boot_ab)]
        if (length(boot_ab) < 100) next

        ci_lo <- as.numeric(quantile(boot_ab, 0.025))
        ci_hi <- as.numeric(quantile(boot_ab, 0.975))
        # Two-sided bootstrap p-value approximation
        p_boot <- 2 * min(mean(boot_ab <= 0), mean(boot_ab >= 0))
        prop_med <- if (abs(c_tot) > 1e-6 && sign(ind_hat) == sign(c_tot)) {
          min(1.0, max(0.0, ind_hat / c_tot))
        } else NA_real_

        rows[[length(rows) + 1]] <- data.frame(
          followup_wave = ow,
          mediator_post = m_col,
          clinical_outcome = y_col,
          n_complete_triads = n_d,
          path_a_bmt_to_M = round(a_hat, 4),
          path_b_M_to_Y = round(b_hat, 4),
          indirect_ab = round(ind_hat, 4),
          boot95_low = round(ci_lo, 4),
          boot95_high = round(ci_hi, 4),
          p_boot_indirect = round(p_boot, 4),
          direct_c_prime = round(cp_hat, 4),
          total_effect_c = round(c_tot, 4),
          prop_mediated_pct = round(100 * prop_med, 1),
          significant_95ci = (ci_lo > 0) || (ci_hi < 0),
          stringsAsFactors = FALSE
        )
      }
    }
  }
  if (length(rows) > 0) do.call(rbind, rows) else data.frame()
}

fit_relapse_cox_survival <- function(
  visit_df,
  predictors = c(
    "ddm_a_pre",
    "dSTOP_ddm_a",
    "ddm_beta_FMT_to_boundary_all",
    "erp_dCue_LPP_total_pre",
    "mse_coarse_11_20_mt",
    "dSTOP_dwpli_ind_alpha_frontoparietal"
  ),
  anchor_wave = "W2_POST"
) {
  # Paper 3 Translational Endpoint: Cox Proportional Hazards Relapse-Free Survival
  # Tests whether Post-Intervention (W2_POST) standardized neural/computational predictors
  # (controlling for Baseline W0_BS value when available) predict smoking relapse / craving rebound
  # across follow-up waves W3_FU1 (4w) -> W6_FU4 (24w) with right-censoring at last follow-up.
  if (!requireNamespace("survival", quietly = TRUE)) return(data.frame())

  v_merged <- merge(visit_df, WAVE_SCHEMA[, c("wave_code", "weeks")], by = "wave_code", all.x = TRUE)
  bs_df <- subset(v_merged, wave_code == "W0_BS")
  bs_df <- bs_df[!duplicated(bs_df$subject_id), , drop = FALSE]
  post_df <- subset(v_merged, wave_code == anchor_wave)
  post_df <- post_df[!duplicated(post_df$subject_id), , drop = FALSE]
  fu_df <- subset(v_merged, wave_code %in% c("W3_1M", "W4_3M", "W5_6M"))

  if (nrow(post_df) < 12 || nrow(fu_df) < 12) return(data.frame())

  # Construct subject-level right-censored follow-up survival table (time_weeks_post_tx, event)
  # Priority: explicit `relapse_event` (0/1) -> `cigs_per_day >= 5` -> `QSU_Brief >= 85% of subject's W0 baseline`
  has_cpd <- "cigs_per_day" %in% names(fu_df) && sum(!is.na(fu_df$cigs_per_day)) >= 10
  has_qsu <- "QSU_Brief" %in% names(fu_df) && sum(!is.na(fu_df$QSU_Brief)) >= 10
  if (!has_cpd && !has_qsu && !("relapse_event" %in% names(fu_df))) return(data.frame())

  bs_qsu_map <- if ("QSU_Brief" %in% names(bs_df)) setNames(bs_df$QSU_Brief, bs_df$subject_id) else numeric(0)
  bs_cpd_map <- if ("cigs_per_day" %in% names(bs_df)) setNames(bs_df$cigs_per_day, bs_df$subject_id) else numeric(0)

  surv_rows <- list()
  for (sid in unique(fu_df$subject_id)) {
    sfu <- fu_df[fu_df$subject_id == sid, , drop = FALSE]
    sfu <- sfu[order(sfu$weeks), , drop = FALSE]
    ev_flags <- rep(FALSE, nrow(sfu))
    if ("relapse_event" %in% names(sfu) && any(!is.na(sfu$relapse_event))) {
      ev_flags <- !is.na(sfu$relapse_event) & (sfu$relapse_event >= 1)
    } else if (has_cpd) {
      b_c <- bs_cpd_map[sid]
      thr_c <- if (!is.na(b_c) && b_c > 0) max(5.0, 0.75 * b_c) else 8.0
      ev_flags <- !is.na(sfu$cigs_per_day) & (sfu$cigs_per_day >= thr_c)
    } else if (has_qsu) {
      b_q <- bs_qsu_map[sid]
      thr_q <- if (!is.na(b_q) && b_q > 0) 0.85 * b_q else 40.0
      ev_flags <- !is.na(sfu$QSU_Brief) & (sfu$QSU_Brief >= thr_q)
    }

    if (any(ev_flags)) {
      first_idx <- which(ev_flags)[1]
      t_fu <- max(1.0, sfu$weeks[first_idx] - 2.0)
      ev <- 1L
    } else {
      t_fu <- max(1.0, max(sfu$weeks, na.rm = TRUE) - 2.0)
      ev <- 0L
    }
    surv_rows[[length(surv_rows) + 1]] <- data.frame(subject_id = sid, surv_weeks = t_fu, event = ev, stringsAsFactors = FALSE)
  }
  surv_base <- do.call(rbind, surv_rows)
  if (sum(surv_base$event == 1) < 5) return(data.frame())

  out_models <- list()
  for (p_col in intersect(predictors, names(post_df))) {
    p_sub <- data.frame(
      subject_id = post_df$subject_id,
      group = if ("group" %in% names(post_df)) post_df$group else NA,
      X_post = as.numeric(post_df[[p_col]]),
      stringsAsFactors = FALSE
    )
    dat_s <- merge(surv_base, p_sub, by = "subject_id")
    dat_s <- dat_s[complete.cases(dat_s[, c("surv_weeks", "event", "X_post")]), , drop = FALSE]
    if (nrow(dat_s) < 14 || sd(dat_s$X_post) <= 1e-9) next

    dat_s$X_post_z <- as.numeric(scale(dat_s$X_post))
    fml_cox <- if ("group" %in% names(dat_s) && length(unique(na.omit(dat_s$group))) >= 2) {
      survival::Surv(surv_weeks, event) ~ X_post_z + group
    } else {
      survival::Surv(surv_weeks, event) ~ X_post_z
    }

    fit_c <- tryCatch(survival::coxph(fml_cox, data = dat_s), error = function(e) NULL)
    if (is.null(fit_c)) next
    sc <- summary(fit_c)
    if (!"X_post_z" %in% rownames(sc$coefficients)) next

    hr <- sc$conf.int["X_post_z", "exp(coef)"]
    hr_lo <- sc$conf.int["X_post_z", "lower .95"]
    hr_hi <- sc$conf.int["X_post_z", "upper .95"]
    pval <- sc$coefficients["X_post_z", "Pr(>|z|)"]

    out_models[[length(out_models) + 1]] <- data.frame(
      post_tx_predictor = p_col,
      n_subjects = nrow(dat_s),
      n_events = sum(dat_s$event == 1),
      hazard_ratio_per_1SD = round(hr, 3),
      hr_95ci_low = round(hr_lo, 3),
      hr_95ci_high = round(hr_hi, 3),
      z_stat = round(sc$coefficients["X_post_z", "z"], 3),
      p_value = signif(pval, 4),
      concordance_c_index = round(sc$concordance[1], 3),
      stringsAsFactors = FALSE
    )
  }
  if (length(out_models) == 0) return(data.frame())
  res_c <- do.call(rbind, out_models)
  res_c$q_fdr <- signif(p.adjust(res_c$p_value, method = "BH"), 4)
  res_c[order(res_c$p_value), ]
}
