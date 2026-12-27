# ==============================================================================
# Module 02: ICH-E9 Baseline-Adjusted MMRM, 3-Way "STOP" State LME,
#            Piecewise 2-Slope Growth Curve LMM & 7-Wave Test-Retest ICC Engine
# ==============================================================================

suppressPackageStartupMessages(library(nlme))

fit_mmrm_endpoint <- function(visit_df, outcome_col, domain_label = "Outcome") {
  if (!outcome_col %in% names(visit_df) || !"group" %in% names(visit_df)) return(NULL)

  df <- visit_df[!is.na(visit_df[[outcome_col]]) & !is.na(visit_df$group), , drop = FALSE]
  if (nrow(df) < 12 || length(unique(df$group)) < 2) return(NULL)

  # Baseline values (W0_BS)
  bs_sub <- df[df$wave_code == "W0_BS", c("subject_id", "group", outcome_col), drop = FALSE]
  bs_sub <- bs_sub[!duplicated(bs_sub$subject_id), , drop = FALSE]
  if (nrow(bs_sub) < 8) return(NULL)

  y0_mean <- mean(bs_sub[[outcome_col]], na.rm = TRUE)
  y0_sd   <- sd(bs_sub[[outcome_col]], na.rm = TRUE)
  if (!is.finite(y0_sd) || y0_sd < 1e-8) y0_sd <- 1.0
  y0_map  <- setNames(bs_sub[[outcome_col]], bs_sub$subject_id)

  post_df <- df[df$wave_code != "W0_BS" & df$subject_id %in% names(y0_map), , drop = FALSE]
  if (nrow(post_df) < 10) return(NULL)

  # Keep post-baseline waves where both CON and BMT have >=2 observations
  tab_gw <- table(post_df$wave_code, post_df$group)
  valid_waves <- rownames(tab_gw)[apply(tab_gw >= 2, 1, all)]
  ordered_valid <- intersect(WAVE_SCHEMA$wave_code[-1], valid_waves)
  if (length(ordered_valid) < 1) return(NULL)

  post_df <- post_df[post_df$wave_code %in% ordered_valid, , drop = FALSE]
  post_df <- post_df[!duplicated(post_df[, c("subject_id", "wave_code")]), , drop = FALSE]
  post_df$y     <- as.numeric(post_df[[outcome_col]])
  post_df$y0_c  <- as.numeric(y0_map[post_df$subject_id] - y0_mean)
  post_df$group <- factor(post_df$group, levels = c("CON", "BMT"))
  post_df$wave_post <- factor(post_df$wave_code, levels = ordered_valid)
  post_df$t_idx <- as.integer(post_df$wave_post)
  post_df <- merge(post_df, WAVE_SCHEMA[, c("wave_code", "weeks", "wave_zh")], by = "wave_code", all.x = TRUE)
  post_df <- post_df[order(post_df$subject_id, post_df$t_idx), ]

  fml <- if (length(ordered_valid) >= 2) {
    y ~ y0_c + group * wave_post
  } else {
    y ~ y0_c + group
  }

  # FDA / ICH-E9 Covariance Fallback Cascade: Unstructured -> Heterogeneous CAR(1) -> Compound Symmetry
  cov_used <- "Unstructured (US: corSymm + varIdent)"
  ctrl_gls <- glsControl(maxIter = 200, msMaxIter = 200, tolerance = 1e-6, returnObject = FALSE)

  fit <- NULL
  if (length(ordered_valid) >= 2) {
    fit <- tryCatch(
      gls(fml, data = post_df,
          correlation = corSymm(form = ~ t_idx | subject_id),
          weights = varIdent(form = ~ 1 | wave_post),
          method = "REML", na.action = na.omit, control = ctrl_gls),
      error = function(e) NULL
    )
    if (is.null(fit)) {
      cov_used <- "Heterogeneous Continuous AR(1) (CARH1: corCAR1 + varIdent)"
      fit <- tryCatch(
        gls(fml, data = post_df,
            correlation = corCAR1(form = ~ weeks | subject_id),
            weights = varIdent(form = ~ 1 | wave_post),
            method = "REML", na.action = na.omit, control = ctrl_gls),
        error = function(e) NULL
      )
    }
    if (is.null(fit)) {
      cov_used <- "Compound Symmetry (CS: corCompSymm)"
      fit <- tryCatch(
        gls(fml, data = post_df,
            correlation = corCompSymm(form = ~ 1 | subject_id),
            method = "REML", na.action = na.omit, control = ctrl_gls),
        error = function(e) NULL
      )
    }
  } else {
    cov_used <- "ANCOVA (Single Post-Baseline Wave)"
    fit <- tryCatch(gls(fml, data = post_df, method = "REML", na.action = na.omit), error = function(e) NULL)
  }

  if (is.null(fit)) return(NULL)

  beta <- coef(fit)
  V    <- vcov(fit)
  n_subj_itt <- length(unique(post_df$subject_id))
  df_denom   <- max(5, n_subj_itt - length(beta))

  # Marginal Omnibus ANOVA (Type III / Marginal)
  a_tab <- tryCatch(anova(fit, type = "marginal"), error = function(e) NULL)
  p_grp_main <- NA_real_
  p_grp_wave <- NA_real_
  if (!is.null(a_tab)) {
    if ("group" %in% rownames(a_tab)) p_grp_main <- as.numeric(a_tab["group", "p-value"])
    if ("group:wave_post" %in% rownames(a_tab)) p_grp_wave <- as.numeric(a_tab["group:wave_post", "p-value"])
  }
  # Joint omnibus Wald F-test for overall treatment effect across all post-baseline waves (H0: BMT == CON at all waves)
  grp_terms <- grep("^groupBMT", names(beta))
  p_omnibus_bmt <- NA_real_
  if (length(grp_terms) >= 1) {
    b_sub <- beta[grp_terms]
    V_sub <- V[grp_terms, grp_terms, drop = FALSE]
    wald_f <- tryCatch(as.numeric(t(b_sub) %*% solve(V_sub, b_sub)) / length(grp_terms), error = function(e) NA_real_)
    if (is.finite(wald_f)) p_omnibus_bmt <- pf(wald_f, df1 = length(grp_terms), df2 = df_denom, lower.tail = FALSE)
  }

  # Compute Baseline Raw Means + Post-Baseline Marginal LS-Means & Wave-Specific Contrasts (BMT - CON)
  lsmeans_list <- list()
  for (g_lvl in c("CON", "BMT")) {
    yb <- bs_sub[[outcome_col]][bs_sub$group == g_lvl]
    m_b <- mean(yb, na.rm = TRUE)
    se_b <- sd(yb, na.rm = TRUE) / sqrt(max(1, length(yb)))
    lsmeans_list[[length(lsmeans_list) + 1]] <- data.frame(
      outcome = outcome_col, domain = domain_label, group = g_lvl,
      wave_code = "W0_BS", wave_zh = "基线(BS)", weeks = 0,
      n_obs = length(yb), lsmean = round(m_b, 4), se = round(se_b, 4),
      ci_low = round(m_b - 1.96 * se_b, 4), ci_high = round(m_b + 1.96 * se_b, 4),
      stringsAsFactors = FALSE
    )
  }

  contrasts_list <- list()
  rhs_terms <- delete.response(terms(fml))
  t_crit <- qt(0.975, df = df_denom)

  for (wc in ordered_valid) {
    w_info <- WAVE_SCHEMA[WAVE_SCHEMA$wave_code == wc, ]
    nd_con <- data.frame(
      y0_c = 0.0,
      group = factor("CON", levels = c("CON", "BMT")),
      wave_post = factor(wc, levels = ordered_valid)
    )
    nd_bmt <- data.frame(
      y0_c = 0.0,
      group = factor("BMT", levels = c("CON", "BMT")),
      wave_post = factor(wc, levels = ordered_valid)
    )
    X_con <- as.numeric(model.matrix(rhs_terms, data = nd_con))
    X_bmt <- as.numeric(model.matrix(rhs_terms, data = nd_bmt))

    m_con  <- sum(X_con * beta)
    se_con <- sqrt(max(0, as.numeric(t(X_con) %*% V %*% X_con)))
    m_bmt  <- sum(X_bmt * beta)
    se_bmt <- sqrt(max(0, as.numeric(t(X_bmt) %*% V %*% X_bmt)))

    n_con_w <- sum(post_df$wave_code == wc & post_df$group == "CON")
    n_bmt_w <- sum(post_df$wave_code == wc & post_df$group == "BMT")

    lsmeans_list[[length(lsmeans_list) + 1]] <- data.frame(
      outcome = outcome_col, domain = domain_label, group = "CON",
      wave_code = wc, wave_zh = w_info$wave_zh, weeks = w_info$weeks,
      n_obs = n_con_w, lsmean = round(m_con, 4), se = round(se_con, 4),
      ci_low = round(m_con - t_crit * se_con, 4), ci_high = round(m_con + t_crit * se_con, 4),
      stringsAsFactors = FALSE
    )
    lsmeans_list[[length(lsmeans_list) + 1]] <- data.frame(
      outcome = outcome_col, domain = domain_label, group = "BMT",
      wave_code = wc, wave_zh = w_info$wave_zh, weeks = w_info$weeks,
      n_obs = n_bmt_w, lsmean = round(m_bmt, 4), se = round(se_bmt, 4),
      ci_low = round(m_bmt - t_crit * se_bmt, 4), ci_high = round(m_bmt + t_crit * se_bmt, 4),
      stringsAsFactors = FALSE
    )

    L_diff <- X_bmt - X_con
    est_d  <- sum(L_diff * beta)
    se_d   <- sqrt(max(1e-16, as.numeric(t(L_diff) %*% V %*% L_diff)))
    t_val  <- est_d / se_d
    p_val  <- 2 * pt(abs(t_val), df = df_denom, lower.tail = FALSE)
    j_corr <- 1 - (3 / (4 * df_denom - 1))
    hedges_g <- j_corr * (est_d / y0_sd)

    contrasts_list[[length(contrasts_list) + 1]] <- data.frame(
      outcome = outcome_col,
      domain = domain_label,
      covariance_model = cov_used,
      n_itt_subjects = n_subj_itt,
      wave_code = wc,
      wave_zh = w_info$wave_zh,
      weeks = w_info$weeks,
      n_con = n_con_w,
      n_bmt = n_bmt_w,
      lsmean_con = round(m_con, 4),
      lsmean_bmt = round(m_bmt, 4),
      diff_bmt_minus_con = round(est_d, 4),
      se_diff = round(se_d, 4),
      ci95_low = round(est_d - t_crit * se_d, 4),
      ci95_high = round(est_d + t_crit * se_d, 4),
      t_stat = round(t_val, 3),
      df = df_denom,
      p_value = signif(p_val, 4),
      hedges_g = round(hedges_g, 3),
      p_omnibus_bmt_any_wave = signif(p_omnibus_bmt, 4),
      p_group_x_wave = signif(p_grp_wave, 4),
      aic_reml = round(AIC(fit), 2),
      stringsAsFactors = FALSE
    )
  }

  list(
    outcome = outcome_col,
    domain = domain_label,
    covariance_model = cov_used,
    lsmeans = do.call(rbind, lsmeans_list),
    contrasts = do.call(rbind, contrasts_list)
  )
}

fit_piecewise_lmm <- function(visit_df, outcome_col, knot_week = 2.0) {
  # Two-Slope Piecewise LMM:
  #   - slope_acute_per_wk : Weeks 0 -> 2 (BS -> Training -> Post-Intervention)
  #   - slope_maint_per_mo : Weeks 2 -> 24 (Post -> 6-Month Follow-up, per 4 weeks)
  if (!outcome_col %in% names(visit_df) || !"group" %in% names(visit_df)) return(NULL)
  df <- visit_df[!is.na(visit_df[[outcome_col]]) & !is.na(visit_df$group), , drop = FALSE]
  if (nrow(df) < 18 || length(unique(df$wave_code)) < 3) return(NULL)

  df <- merge(df, WAVE_SCHEMA[, c("wave_code", "weeks")], by = "wave_code", all.x = TRUE)
  df$y <- as.numeric(df[[outcome_col]])
  df$group <- factor(df$group, levels = c("CON", "BMT"))
  df$s_acute <- pmin(df$weeks, knot_week)
  df$s_maint <- pmax(0.0, df$weeks - knot_week) / 4.0

  fit_pw <- tryCatch(
    lme(y ~ group * (s_acute + s_maint),
        random = ~ 1 + s_acute | subject_id,
        data = df, method = "REML", na.action = na.omit,
        control = lmeControl(opt = "optim", maxIter = 200)),
    error = function(e) {
      tryCatch(
        lme(y ~ group * (s_acute + s_maint),
            random = ~ 1 | subject_id,
            data = df, method = "REML", na.action = na.omit),
        error = function(e2) NULL
      )
    }
  )
  if (is.null(fit_pw)) return(NULL)

  tt <- summary(fit_pw)$tTable
  grab <- function(term, col) if (term %in% rownames(tt)) tt[term, col] else NA_real_

  data.frame(
    outcome = outcome_col,
    acute_diff_bmt_per_wk = round(grab("groupBMT:s_acute", "Value"), 4),
    acute_p_value         = signif(grab("groupBMT:s_acute", "p-value"), 4),
    maint_diff_bmt_per_mo = round(grab("groupBMT:s_maint", "Value"), 4),
    maint_p_value         = signif(grab("groupBMT:s_maint", "p-value"), 4),
    stringsAsFactors = FALSE
  )
}

fit_stop_state_3way_lme <- function(long_state_df, group_lookup, metric_col) {
  # 3-Way Mixed Model: EEG ~ Group * Wave * State(mt vs rs) + (1 | subject_id/wave_code)
  if (!metric_col %in% names(long_state_df)) return(NULL)
  df <- merge(long_state_df, group_lookup, by = "subject_id", all.x = TRUE)
  df <- df[!is.na(df[[metric_col]]) & !is.na(df$group), , drop = FALSE]
  if (nrow(df) < 24 || length(unique(df$state_tag)) < 2 || length(unique(df$group)) < 2) return(NULL)

  df$y <- as.numeric(df[[metric_col]])
  df$group <- factor(df$group, levels = c("CON", "BMT"))
  df$state_f <- factor(df$state_tag, levels = c("rs", "mt"))
  df$wave_f  <- droplevels(factor(df$wave_code, levels = WAVE_SCHEMA$wave_code))

  fml_3w <- if (length(levels(df$wave_f)) >= 2) {
    y ~ group * wave_f * state_f
  } else {
    y ~ group * state_f
  }

  fit3 <- tryCatch(
    lme(fml_3w, random = ~ 1 | subject_id/wave_f, data = df, method = "REML", na.action = na.omit),
    error = function(e) {
      tryCatch(lme(fml_3w, random = ~ 1 | subject_id, data = df, method = "REML", na.action = na.omit), error = function(e2) NULL)
    }
  )
  if (is.null(fit3)) return(NULL)
  an <- anova(fit3, type = "marginal")
  get_p <- function(rn) if (rn %in% rownames(an)) signif(an[rn, "p-value"], 4) else NA_real_

  data.frame(
    eeg_metric = metric_col,
    n_obs = nrow(df),
    n_subjects = length(unique(df$subject_id)),
    p_state_main = get_p("state_f"),
    p_group_x_state = get_p("group:state_f"),
    p_group_x_wave_x_state = get_p("group:wave_f:state_f"),
    stringsAsFactors = FALSE
  )
}

compute_longitudinal_stability_icc <- function(visit_df, metric_cols) {
  # Computes within-subject SD, min/max span, and Random-Intercept ICC across waves
  rows <- list()
  for (mc in intersect(metric_cols, names(visit_df))) {
    sub <- visit_df[!is.na(visit_df[[mc]]), c("subject_id", "wave_code", mc), drop = FALSE]
    if (nrow(sub) < 4) next
    cnts <- table(sub$subject_id)
    multi_ids <- names(cnts)[cnts >= 2]
    if (length(multi_ids) == 0) next

    sub_m <- sub[sub$subject_id %in% multi_ids, , drop = FALSE]
    ws_sds <- tapply(sub_m[[mc]], sub_m$subject_id, sd)
    mean_within_sd <- mean(ws_sds, na.rm = TRUE)

    icc_val <- NA_real_
    if (length(multi_ids) >= 3) {
      fit_null <- tryCatch(lme(as.formula(paste(mc, "~ 1")), random = ~ 1 | subject_id, data = sub_m, method = "REML"), error = function(e) NULL)
      if (!is.null(fit_null)) {
        vc <- VarCorr(fit_null)
        v_b <- as.numeric(vc[1, "Variance"])
        v_w <- as.numeric(vc[2, "Variance"])
        if (is.finite(v_b) && is.finite(v_w) && (v_b + v_w) > 0) {
          icc_val <- v_b / (v_b + v_w)
        }
      }
    }

    rows[[length(rows) + 1]] <- data.frame(
      metric = mc,
      n_subjects_multiwave = length(multi_ids),
      total_observations = nrow(sub_m),
      grand_mean = round(mean(sub_m[[mc]], na.rm = TRUE), 4),
      mean_within_subject_sd = round(mean_within_sd, 4),
      icc_test_retest = round(icc_val, 3),
      stringsAsFactors = FALSE
    )
  }
  if (length(rows) > 0) do.call(rbind, rows) else data.frame()
}
