# ==============================================================================
# Module 01: Multi-Wave RCT Schema Alignment, MNE-EEG + Clinical Scale Merger,
#            CONSORT Retention Matrix & MAR Missingness Diagnostics
# ------------------------------------------------------------------------------
# Designed for: Brief Mindfulness Training (BMT + "STOP") vs Relaxation Control (CON)
# Protocol Ref: Cheng et al. (2024), PLOS ONE (doi:10.1371/journal.pone.0299797)
#               6 Clinical Waves (0w, 1w, 2w, 4w[1M Scales-Only], 12w[3M], 24w[6M])
#               5 EEG/ERP Waves  (0w, 1w, 2w, 12w[3M], 24w[6M]; No assessment at Week 8)
# ==============================================================================

WAVE_SCHEMA <- data.frame(
  wave_idx   = 1:6,
  wave_code  = c("W0_BS", "W1_TR", "W2_POST", "W3_1M", "W4_3M", "W5_6M"),
  wave_zh    = c("基线(BS,0w)", "干预培训(TR,1w)", "干预后(POST,2w)", "1月随访(1M,4w仅量表)", "3月随访(3M,12w)", "6月随访(6M,24w)"),
  weeks      = c(0, 1, 2, 4, 12, 24),
  has_scales = c(TRUE, TRUE, TRUE, TRUE, TRUE, TRUE),
  has_eeg    = c(TRUE, TRUE, TRUE, FALSE, TRUE, TRUE),
  stringsAsFactors = FALSE
)

normalize_wave_code <- function(x) {
  u <- toupper(trimws(as.character(x)))
  u <- gsub("^(RS|CR)", "", u)
  out <- rep(NA_character_, length(u))

  out[u %in% c("BS", "BASE", "BASELINE", "PRE", "PRE1", "T0", "W0", "W0_BS", "基线", "1")] <- "W0_BS"
  out[u %in% c("TR", "TR1", "TRAIN", "TRAINING", "INT", "INT1", "MID", "T1", "W1", "W1_TR", "干预培训", "培训", "2")] <- "W1_TR"
  out[u %in% c("PT", "PT1", "POST", "POST1", "T2", "W2", "W2_POST", "干预后", "结课", "3")] <- "W2_POST"
  out[u %in% c("1M", "M1", "PT1M", "FU1M", "FU1", "F1", "FOLLOW1", "4W", "T3", "W3", "W3_1M", "W3_FU1", "1个月", "一个月随访", "随访1", "4")] <- "W3_1M"
  out[u %in% c("3M", "M3", "PT3M", "FU3M", "FU2", "FU3", "F2", "F3", "FOLLOW2", "FOLLOW3", "12W", "T4", "T5", "W4", "W4_3M", "W5", "W5_FU3", "3个月", "三个月随访", "随访2", "随访3", "5")] <- "W4_3M"
  out[u %in% c("6M", "M6", "PT6M", "FU6M", "FU4", "F4", "FOLLOW4", "24W", "T6", "W5_6M", "W6", "W6_FU4", "6个月", "六个月随访", "半年", "随访4", "6")] <- "W5_6M"

  # Check 6M / 3M / 1M BEFORE generic PT|POST so tokens like PT3M / PT6M never collide with W2_POST!
  out[is.na(out) & grepl("FU4|F4|6M|M6|24W", u)]     <- "W5_6M"
  out[is.na(out) & grepl("FU3|F3|3M|M3|12W", u)]     <- "W4_3M"
  out[is.na(out) & grepl("1M|M1|FU1|F1|4W", u)]      <- "W3_1M"
  out[is.na(out) & grepl("BS|BASE|PRE", u)]          <- "W0_BS"
  out[is.na(out) & grepl("TR|TRAIN|MID", u)]         <- "W1_TR"
  out[is.na(out) & grepl("PT|POST", u)]              <- "W2_POST"
  out[is.na(out)] <- "W0_BS"
  out
}

standardize_clinical_columns <- function(df) {
  nms <- names(df)
  clean_nms <- gsub("[-.\\s]+", "_", nms, perl = TRUE)
  map_alias <- list(
    subject_id   = c("subject_id", "subject", "subj", "id", "participant_id", "被试", "被试编号", "编号"),
    group        = c("group", "arm", "condition_group", "分组", "组别"),
    timepoint_tag= c("timepoint_tag", "timepoint", "wave", "session", "time", "时间点", "阶段"),
    QSU_Brief    = c("QSU_Brief", "QSU", "qsu_brief", "qsu"),
    TCQ_SF       = c("TCQ_SF", "TCQ", "tcq_sf", "tcq"),
    FTND         = c("FTND", "ftnd"),
    cigs_per_day = c("cigs_per_day", "CPD", "cpd", "daily_cigs", "日吸烟量"),
    FFMQ         = c("FFMQ", "ffmq"),
    BIS_11       = c("BIS_11", "Barratt", "barratt", "BIS", "bis_11"),
    GAD_7        = c("GAD_7", "GAD7", "gad_7", "gad7"),
    PHQ_9        = c("PHQ_9", "PHQ9", "phq_9", "phq9"),
    PANAS_PA     = c("PANAS_PA", "PANAS_P", "panas_pa", "正性情绪"),
    PANAS_NA     = c("PANAS_NA", "PANAS_N", "panas_na", "负性情绪")
  )
  for (std_col in names(map_alias)) {
    hits <- which(tolower(clean_nms) %in% tolower(map_alias[[std_col]]))
    if (length(hits) >= 1) {
      clean_nms[hits[1]] <- std_col
    }
  }
  names(df) <- clean_nms
  if ("group" %in% names(df)) {
    g <- toupper(trimws(as.character(df$group)))
    g[g %in% c("实验组", "正念组", "BMT", "EXP", "MINDFULNESS", "1")] <- "BMT"
    g[g %in% c("对照组", "放松组", "CON", "CTRL", "CONTROL", "0", "2")] <- "CON"
    df$group <- factor(g, levels = c("CON", "BMT"))
  }
  if ("timepoint_tag" %in% names(df)) {
    df$wave_code <- normalize_wave_code(df$timepoint_tag)
  }
  df
}

pivot_eeg_rs_mt_and_stop_delta <- function(eeg_df) {
  # Filter out legacy duplicate ASR test batch if raw batch exists for same subject
  if ("batch_folder" %in% names(eeg_df)) {
    non_legacy <- eeg_df[!grepl("legacy", eeg_df$batch_folder, ignore.case = TRUE), , drop = FALSE]
    if (nrow(non_legacy) > 0) eeg_df <- non_legacy
  }

  eeg_df$subject_id <- trimws(as.character(eeg_df$subject_id))
  eeg_df$wave_code  <- normalize_wave_code(eeg_df$timepoint_tag)
  eeg_df$state_tag  <- tolower(trimws(as.character(eeg_df$state_tag)))
  eeg_df$state_tag[!eeg_df$state_tag %in% c("rs", "rs1", "mt", "rs2")] <- "rs1"

  core_eeg_metrics <- intersect(c(
    "aperiodic_exponent_global",
    "aperiodic_exponent_posterior",
    "iaf_cog_hz",
    "fmt_theta_periodic_log10",
    "posterior_alpha_periodic_log10",
    "faa_f4_f3_iaf",
    "faa_csd_f4_f3_iaf",
    "tbr_frontal_theta_beta",
    "perm_entropy_norm",
    "spectral_entropy_norm",
    "lzc_norm_global",
    "mse_fine_1_5",
    "mse_coarse_11_20",
    "mse_slope_coarse_minus_fine",
    "dwpli_ind_alpha_frontoparietal",
    "dwpli_theta_frontoparietal",
    "graph_ind_alpha_efficiency",
    "ms_total_gev",
    "ms_A_coverage_pct",
    "ms_C_coverage_pct",
    "ms_D_coverage_pct",
    "ms_switch_C_D_bidir",
    "n_clean_epochs_2s"
  ), names(eeg_df))

  # Keep long state-level dataset (supports 3-block rs1 / mt / rs2 trajectories!)
  long_state <- eeg_df[, unique(c("subject_id", "wave_code", "state_tag", "project", "n_channels", "qc_triage_status", core_eeg_metrics)), drop = FALSE]
  long_state <- merge(long_state, WAVE_SCHEMA, by = "wave_code", all.x = TRUE)
  long_state$wave_factor <- factor(long_state$wave_code, levels = WAVE_SCHEMA$wave_code)

  # Pivot to visit-level wide (`_rs` from rs1/rs, `_mt` audio-guided quasi-rest, `_rs2` post-guidance rest,
  # plus `dSTOP_` = mt - rs1 and `dAFTER_` = rs2 - rs1!)
  rs_sub  <- long_state[long_state$state_tag %in% c("rs1", "rs"), c("subject_id", "wave_code", core_eeg_metrics), drop = FALSE]
  mt_sub  <- long_state[long_state$state_tag == "mt",             c("subject_id", "wave_code", core_eeg_metrics), drop = FALSE]
  rs2_sub <- long_state[long_state$state_tag == "rs2",            c("subject_id", "wave_code", core_eeg_metrics), drop = FALSE]

  if (nrow(rs_sub) > 0) {
    rs_sub <- rs_sub[!duplicated(rs_sub[, c("subject_id", "wave_code")]), , drop = FALSE]
    names(rs_sub)[-(1:2)] <- paste0(core_eeg_metrics, "_rs")
  }
  if (nrow(mt_sub) > 0) {
    mt_sub <- mt_sub[!duplicated(mt_sub[, c("subject_id", "wave_code")]), , drop = FALSE]
    names(mt_sub)[-(1:2)] <- paste0(core_eeg_metrics, "_mt")
  }
  if (nrow(rs2_sub) > 0) {
    rs2_sub <- rs2_sub[!duplicated(rs2_sub[, c("subject_id", "wave_code")]), , drop = FALSE]
    names(rs2_sub)[-(1:2)] <- paste0(core_eeg_metrics, "_rs2")
  }

  visit_eeg <- merge(rs_sub, mt_sub, by = c("subject_id", "wave_code"), all = TRUE)
  if (nrow(rs2_sub) > 0) {
    visit_eeg <- merge(visit_eeg, rs2_sub, by = c("subject_id", "wave_code"), all = TRUE)
  }

  for (m in setdiff(core_eeg_metrics, "n_clean_epochs_2s")) {
    c_rs  <- paste0(m, "_rs")
    c_mt  <- paste0(m, "_mt")
    c_rs2 <- paste0(m, "_rs2")
    if (c_rs %in% names(visit_eeg) && c_mt %in% names(visit_eeg)) {
      visit_eeg[[paste0("dSTOP_", m)]] <- visit_eeg[[c_mt]] - visit_eeg[[c_rs]]
    }
    if (c_rs %in% names(visit_eeg) && c_rs2 %in% names(visit_eeg)) {
      visit_eeg[[paste0("dAFTER_", m)]] <- visit_eeg[[c_rs2]] - visit_eeg[[c_rs]]
    }
  }

  list(
    long_state = long_state[order(long_state$subject_id, long_state$wave_idx, long_state$state_tag), ],
    visit_wide = visit_eeg,
    core_metrics = core_eeg_metrics
  )
}

standardize_erp_visit_df <- function(erp_df) {
  if (is.null(erp_df) || nrow(erp_df) == 0) return(data.frame())
  erp_df$subject_id <- trimws(as.character(erp_df$subject_id))
  erp_df$wave_code  <- normalize_wave_code(erp_df$timepoint_tag)
  # Filter out REJECT_OR_HEAVY_CLEAN recordings from statistical modeling
  if ("qc_triage_status" %in% names(erp_df)) {
    erp_df <- erp_df[erp_df$qc_triage_status != "REJECT_OR_HEAVY_CLEAN", , drop = FALSE]
  }
  if (nrow(erp_df) == 0) return(data.frame())
  erp_df <- erp_df[!duplicated(erp_df[, c("subject_id", "wave_code")]), , drop = FALSE]
  keep_cols <- c(
    "subject_id", "wave_code",
    grep("^(erp_|dSTOP_erp_|beh_|dSTOP_beh_|ddm_|dSTOP_ddm_|n_clean_smk_)", names(erp_df), value = TRUE)
  )
  erp_df[, unique(keep_cols), drop = FALSE]
}

compute_consort_and_mar_audit <- function(merged_visit_df) {
  # 1. Retention count & percentage by Group x Wave (reproduces & audits Table 2.3!)
  groups <- if ("group" %in% names(merged_visit_df) && any(!is.na(merged_visit_df$group))) {
    levels(factor(merged_visit_df$group))
  } else {
    "ALL_COHORT"
  }

  ret_rows <- list()
  for (g in groups) {
    sub_g <- if (g == "ALL_COHORT") merged_visit_df else subset(merged_visit_df, group == g)
    n_base_ids <- length(unique(sub_g$subject_id[sub_g$wave_code == "W0_BS"]))
    if (n_base_ids == 0) n_base_ids <- length(unique(sub_g$subject_id))

    for (wi in seq_len(nrow(WAVE_SCHEMA))) {
      wc <- WAVE_SCHEMA$wave_code[wi]
      sub_w <- sub_g[sub_g$wave_code == wc, , drop = FALSE]
      n_any <- length(unique(sub_w$subject_id))
      n_eeg <- if ("aperiodic_exponent_global_rs" %in% names(sub_w)) {
        sum(!is.na(sub_w$aperiodic_exponent_global_rs) | !is.na(sub_w$aperiodic_exponent_global_mt))
      } else 0L
      n_erp <- if ("erp_dCue_LPP_total_pre" %in% names(sub_w)) {
        sum(!is.na(sub_w$erp_dCue_LPP_total_pre) | !is.na(sub_w$erp_dCue_LPP_total_pre_allresp))
      } else 0L
      n_scale <- if ("QSU_Brief" %in% names(sub_w)) sum(!is.na(sub_w$QSU_Brief)) else NA_integer_

      ret_rows[[length(ret_rows) + 1]] <- data.frame(
        group = g,
        wave_idx = wi,
        wave_code = wc,
        wave_zh = WAVE_SCHEMA$wave_zh[wi],
        weeks = WAVE_SCHEMA$weeks[wi],
        modality_plan = ifelse(WAVE_SCHEMA$has_eeg[wi], "EEG + Scales", "Scales Only (No EEG)"),
        n_enrolled_base = n_base_ids,
        n_observed = n_any,
        retention_pct = round(100 * n_any / max(1, n_base_ids), 1),
        n_valid_eeg = if (WAVE_SCHEMA$has_eeg[wi]) n_eeg else NA_integer_,
        n_valid_erp = if (WAVE_SCHEMA$has_eeg[wi]) n_erp else NA_integer_,
        n_valid_scales = n_scale,
        stringsAsFactors = FALSE
      )
    }
  }
  consort_df <- do.call(rbind, ret_rows)

  # 2. Missing-At-Random (MAR) Logistic Attrition Audit at Follow-up Waves (W3_1M, W4_3M, W5_6M)
  mar_rows <- list()
  if ("group" %in% names(merged_visit_df) && length(unique(na.omit(merged_visit_df$subject_id))) >= 15) {
    bs_df <- subset(merged_visit_df, wave_code == "W0_BS")
    bs_df <- bs_df[!duplicated(bs_df$subject_id), , drop = FALSE]
    if (nrow(bs_df) >= 15) {
      for (fu_wc in c("W3_1M", "W4_3M", "W5_6M")) {
        obs_ids <- unique(merged_visit_df$subject_id[merged_visit_df$wave_code == fu_wc])
        bs_df$is_missing_fu <- as.integer(!bs_df$subject_id %in% obs_ids)
        if (length(unique(bs_df$is_missing_fu)) == 2) {
          preds <- intersect(c("group", "QSU_Brief", "FTND", "FFMQ", "GAD_7"), names(bs_df))
          preds <- preds[sapply(preds, function(p) sum(!is.na(bs_df[[p]])) >= 15)]
          if (length(preds) >= 1) {
            fml <- as.formula(paste("is_missing_fu ~", paste(preds, collapse = " + ")))
            fit_glm <- tryCatch(glm(fml, data = bs_df, family = binomial()), error = function(e) NULL)
            if (!is.null(fit_glm)) {
              sm <- summary(fit_glm)$coefficients
              for (rn in setdiff(rownames(sm), "(Intercept)")) {
                mar_rows[[length(mar_rows) + 1]] <- data.frame(
                  followup_wave = fu_wc,
                  predictor = rn,
                  log_odds = round(sm[rn, 1], 4),
                  odds_ratio = round(exp(sm[rn, 1]), 3),
                  p_value = round(sm[rn, 4], 4),
                  mar_interpretation = ifelse(sm[rn, 4] >= 0.05, "与失访无显著偏差 (支持MAR随机缺失)", "与失访相关 (已作为MMRM基线协变量校正)"),
                  stringsAsFactors = FALSE
                )
              }
            }
          }
        }
      }
    }
  }
  mar_df <- if (length(mar_rows) > 0) do.call(rbind, mar_rows) else data.frame()

  list(consort = consort_df, mar_audit = mar_df)
}

generate_demo_rct_dataset <- function(seed = 2026) {
  # Reproduces exact 6 Clinical Waves (0w, 1w, 2w, 4w[1M Scales-Only], 12w[3M], 24w[6M])
  # and 5 EEG/ERP Waves (0w, 1w, 2w, 12w[3M], 24w[6M]; no EEG at Week 4, no assessment at Week 8)!
  set.seed(seed)
  n_per_arm <- 45
  subj_ids <- sprintf("SUBJ_%03d", 1:(2 * n_per_arm))
  grp_vec  <- factor(c(rep("CON", n_per_arm), rep("BMT", n_per_arm)), levels = c("CON", "BMT"))

  n_keep_con <- c(45, 38, 38, 24, 21, 16)
  n_keep_bmt <- c(45, 41, 37, 25, 20, 18)

  completers_con <- 1:8
  completers_bmt <- 46:53

  active_mask <- matrix(FALSE, nrow = 90, ncol = 6)
  active_mask[, 1] <- TRUE
  for (w in 2:6) {
    active_mask[completers_con, w] <- TRUE
    rem_con <- sample(setdiff(1:45, completers_con), size = max(0, n_keep_con[w] - length(completers_con)))
    active_mask[rem_con, w] <- TRUE

    active_mask[completers_bmt, w] <- TRUE
    rem_bmt <- sample(setdiff(46:90, completers_bmt), size = max(0, n_keep_bmt[w] - length(completers_bmt)))
    active_mask[rem_bmt, w] <- TRUE
  }

  # Subject-level latent traits
  u_craving <- rnorm(90, 0, 6.5)
  u_mind    <- rnorm(90, 0, 8.0)
  u_iaf     <- rnorm(90, 10.45, 0.55)
  u_slope1f <- rnorm(90, 1.38, 0.16)
  u_faa     <- rnorm(90, -0.05, 0.14)
  u_dwpli   <- rnorm(90, 0.18, 0.045)

  # True BMT vs CON trajectories across the 6 clinical waves (W0_BS, W1_TR, W2_POST, W3_1M, W4_3M, W5_6M)
  bmt_qsu_shift  <- c(0, -6.5, -14.8, -13.2, -11.4, -10.5)
  con_qsu_shift  <- c(0, -2.0,  -4.2,  -3.1,  -1.8,  -1.2)
  bmt_ffmq_shift <- c(0, +5.5, +14.5, +13.8, +12.0, +11.2)
  con_ffmq_shift <- c(0, +1.2,  +2.8,  +2.0,  +1.2,  +1.0)
  bmt_stop_boost <- c(0.01, 0.045, 0.095, 0.088, 0.076, 0.070)
  con_stop_boost <- c(0.01, 0.012, 0.015, 0.012, 0.010, 0.008)

  clin_rows <- list()
  eeg_rows  <- list()
  erp_rows  <- list()

  u_lpp     <- rnorm(90, 4.2, 1.35)
  bmt_lpp_shift <- c(0, -0.95, -2.35, -2.15, -1.85, -1.75)
  con_lpp_shift <- c(0, -0.15, -0.35, -0.25, -0.12, -0.10)

  for (i in 1:90) {
    is_bmt <- grp_vec[i] == "BMT"
    for (w in 1:6) {
      if (!active_mask[i, w]) next
      wc <- WAVE_SCHEMA$wave_code[w]
      wave_has_eeg <- WAVE_SCHEMA$has_eeg[w]

      # Underlying neural state-shift skill learned in BMT
      stop_skill <- (if (is_bmt) bmt_stop_boost[w] else con_stop_boost[w]) + rnorm(1, 0, 0.022)
      trait_1f   <- u_slope1f[i] + (if (is_bmt) 0.035 * min(w - 1, 3) else 0.005 * (w - 1)) + rnorm(1, 0, 0.05)
      faa_rs     <- u_faa[i] + (if (is_bmt) 0.04 * min(w - 1, 3) else 0.0) + rnorm(1, 0, 0.06)
      faa_mt     <- faa_rs + (if (is_bmt && w >= 2) 0.14 else 0.02) + rnorm(1, 0, 0.05)
      fp_rs      <- pmax(0.02, u_dwpli[i] + (if (is_bmt) 0.015 * min(w - 1, 3) else 0.0) + rnorm(1, 0, 0.025))
      fp_mt      <- pmax(0.02, fp_rs + stop_skill)

      # Smoking Cue-Reactivity Oddball ERP (ΔLPP, ΔP300, ΔN200, ΔRT)
      lpp_pre    <- u_lpp[i] + (if (is_bmt) bmt_lpp_shift[w] else con_lpp_shift[w]) + rnorm(1, 0, 0.85)
      dstop_lpp  <- (if (is_bmt) -0.55 - 0.85 * (w >= 2) else -0.12) + rnorm(1, 0, 0.55)
      lpp_post   <- lpp_pre + dstop_lpp
      p300_pre   <- 0.92 * lpp_pre + 0.45 + rnorm(1, 0, 0.70)
      p300_post  <- p300_pre + 0.80 * dstop_lpp + rnorm(1, 0, 0.55)
      n200_pre   <- -2.85 + (if (is_bmt && w >= 2) 0.95 else 0.10) + rnorm(1, 0, 0.65)
      drt_pre    <- 72.0 + 6.8 * lpp_pre + rnorm(1, 0, 18.0)

      # Craving coupled dynamically to BOTH rsEEG regulation AND ERP ΔLPP attenuation!
      qsu_val <- 46 + u_craving[i] + (if (is_bmt) bmt_qsu_shift[w] else con_qsu_shift[w]) - 28 * (fp_mt - fp_rs) + 2.4 * lpp_pre + rnorm(1, 0, 3.9)
      tcq_val <- 58 + 0.95 * u_craving[i] + 1.05 * (if (is_bmt) bmt_qsu_shift[w] else con_qsu_shift[w]) - 32 * (fp_mt - fp_rs) + rnorm(1, 0, 4.8)
      ffmq_val<- 112 + u_mind[i] + (if (is_bmt) bmt_ffmq_shift[w] else con_ffmq_shift[w]) + 35 * (fp_mt - fp_rs) + rnorm(1, 0, 5.0)
      ftnd_val<- pmax(0, round(5.4 + 0.12 * u_craving[i] + (if (is_bmt) -0.38 * min(w - 1, 4) else -0.08 * min(w - 1, 4)) + rnorm(1, 0, 0.8), 1))
      bis_val <- 69 - 0.18 * (ffmq_val - 112) + rnorm(1, 0, 3.8)
      gad_val <- pmax(0, 8.2 + (if (is_bmt) -0.55 * min(w - 1, 3) else -0.15 * min(w - 1, 3)) + rnorm(1, 0, 1.8))
      phq_val <- pmax(0, 7.5 + (if (is_bmt) -0.48 * min(w - 1, 3) else -0.12 * min(w - 1, 3)) + rnorm(1, 0, 1.8))

      # Paper 3 Computational DDM & Phase/Motor Biomarkers
      ddm_a_pre_val  <- 1.08 + (if (is_bmt) 0.12 * min(w - 1, 3) else 0.02 * min(w - 1, 2)) - 0.03 * lpp_pre + rnorm(1, 0, 0.11)
      dstop_ddm_a    <- (if (is_bmt) 0.11 + 0.09 * (w >= 2) else 0.02) + rnorm(1, 0, 0.07)
      ddm_a_post_val <- ddm_a_pre_val + dstop_ddm_a
      ddm_dv_pre     <- -0.45 - 0.08 * lpp_pre + rnorm(1, 0, 0.18)
      cpd_val        <- pmax(0, round(15.0 + 0.25 * (qsu_val - 46.0) - 3.8 * (ddm_a_pre_val - 1.0) + rnorm(1, 0, 2.2), 1))

      clin_rows[[length(clin_rows) + 1]] <- data.frame(
        subject_id = subj_ids[i],
        group = grp_vec[i],
        timepoint_tag = wc,
        QSU_Brief = round(qsu_val, 2),
        TCQ_SF = round(tcq_val, 2),
        FTND = round(ftnd_val, 2),
        cigs_per_day = cpd_val,
        FFMQ = round(ffmq_val, 2),
        BIS_11 = round(bis_val, 2),
        GAD_7 = round(gad_val, 2),
        PHQ_9 = round(phq_val, 2),
        PANAS_PA = round(26 + 0.15 * (ffmq_val - 112) + rnorm(1, 0, 2.5), 2),
        PANAS_NA = round(pmax(10, 22 - 0.14 * (ffmq_val - 112) + rnorm(1, 0, 2.5)), 2),
        stringsAsFactors = FALSE
      )

      # Week 4 (W3_1M) is Clinical Scales Only — skip EEG & ERP generation when wave_has_eeg == FALSE!
      if (!wave_has_eeg) next

      erp_rows[[length(erp_rows) + 1]] <- data.frame(
        batch_folder = "demo_rct_6wave",
        clean_recording_id = paste0(subj_ids[i], "_", wc),
        subject_id = subj_ids[i],
        timepoint_tag = wc,
        state_tag = "erp_visit",
        qc_triage_status = "PASS",
        erp_dCue_LPP_total_pre = round(lpp_pre, 4),
        erp_dCue_LPP_late_pre = round(0.95 * lpp_pre + rnorm(1, 0, 0.25), 4),
        erp_dCue_LPP_early_pre = round(1.05 * lpp_pre + rnorm(1, 0, 0.25), 4),
        erp_dCue_P300_pre = round(p300_pre, 4),
        erp_dCue_N200_pre = round(n200_pre, 4),
        erp_dCue_LPP_total_post = round(lpp_post, 4),
        erp_dCue_P300_post = round(p300_post, 4),
        dSTOP_erp_dCue_LPP_total = round(dstop_lpp, 4),
        dSTOP_erp_dCue_P300 = round(p300_post - p300_pre, 4),
        erp_dCue_LPP_total_pre_allresp = round(lpp_pre + rnorm(1, 0, 0.08), 4),
        dSTOP_erp_dCue_LPP_total_allresp = round(dstop_lpp + rnorm(1, 0, 0.08), 4),
        beh_dRT_ms_pre = round(drt_pre, 2),
        erp_dCue_fmt_theta_db_pre = round(0.65 - 0.12 * n200_pre + rnorm(1, 0, 0.35), 4),
        erp_dCue_fmt_theta_itpc_pre = round(0.055 + 0.008 * lpp_pre + rnorm(1, 0, 0.025), 4),
        erp_dCue_task_ispc_theta_fc_dlpfc_pre = round(0.035 + (if (is_bmt && w >= 2) 0.055 else 0.005) + rnorm(1, 0, 0.022), 4),
        erp_dCue_motor_pmbr_db_pre = round(0.42 + (if (is_bmt && w >= 2) 0.55 else 0.05) + rnorm(1, 0, 0.28), 4),
        ddm_a_pre = round(ddm_a_pre_val, 4),
        ddm_a_post = round(ddm_a_post_val, 4),
        dSTOP_ddm_a = round(dstop_ddm_a, 4),
        ddm_dCue_v_pre = round(ddm_dv_pre, 4),
        ddm_beta_FMT_to_boundary_all = round(0.05 + (if (is_bmt && w >= 2) 0.14 else 0.01) + rnorm(1, 0, 0.045), 4),
        stringsAsFactors = FALSE
      )

      for (st in c("rs", "mt")) {
        is_mt <- st == "mt"
        mse_f <- 1.18 + (if (is_bmt && w >= 2) -0.05 else 0.0) + rnorm(1, 0, 0.04)
        mse_c <- 1.24 + (if (is_bmt && w >= 2) 0.15 else 0.01) + (if (is_mt && is_bmt) 0.08 else 0.01) + rnorm(1, 0, 0.05)
        eeg_rows[[length(eeg_rows) + 1]] <- data.frame(
          batch_folder = "demo_rct_7wave",
          subject_id = subj_ids[i],
          timepoint_tag = wc,
          state_tag = st,
          project = "正念戒烟项目 (64导联 rsEEG)",
          n_channels = 64,
          qc_triage_status = "PASS",
          n_clean_epochs_2s = sample(42:95, 1),
          aperiodic_exponent_global = round(trait_1f + (if (is_mt && is_bmt && w >= 2) 0.04 else 0.0) + rnorm(1, 0, 0.03), 4),
          aperiodic_exponent_posterior = round(trait_1f - 0.08 + rnorm(1, 0, 0.04), 4),
          iaf_cog_hz = round(u_iaf[i] + rnorm(1, 0, 0.11), 3),
          fmt_theta_periodic_log10 = round(0.24 + (if (is_mt && is_bmt && w >= 2) 0.16 else if (is_mt) 0.03 else 0.0) + rnorm(1, 0, 0.06), 4),
          posterior_alpha_periodic_log10 = round(0.85 + (if (is_mt) 0.12 else 0.0) + (if (is_bmt && w >= 2) 0.10 else 0.0) + rnorm(1, 0, 0.09), 4),
          faa_f4_f3_iaf = round(if (is_mt) faa_mt else faa_rs, 4),
          faa_csd_f4_f3_iaf = round((if (is_mt) faa_mt else faa_rs) * 1.25 + rnorm(1, 0, 0.03), 4),
          tbr_frontal_theta_beta = round(1.15 + (if (is_mt && is_bmt && w >= 2) 0.22 else 0.0) + rnorm(1, 0, 0.12), 4),
          perm_entropy_norm = round(0.71 + (if (is_bmt && w >= 2) 0.018 else 0.0) + rnorm(1, 0, 0.015), 4),
          spectral_entropy_norm = round(0.78 + (if (is_mt && is_bmt) -0.025 else 0.0) + rnorm(1, 0, 0.02), 4),
          lzc_norm_global = round(0.82 + (if (is_bmt && w >= 2) 0.045 else 0.005) + (if (is_mt && is_bmt) 0.025 else 0.0) + rnorm(1, 0, 0.022), 4),
          mse_fine_1_5 = round(mse_f, 4),
          mse_coarse_11_20 = round(mse_c, 4),
          mse_slope_coarse_minus_fine = round(mse_c - mse_f, 4),
          dwpli_ind_alpha_frontoparietal = round(if (is_mt) fp_mt else fp_rs, 4),
          dwpli_theta_frontoparietal = round(0.14 + (if (is_mt && is_bmt && w >= 2) 0.065 else 0.01) + rnorm(1, 0, 0.025), 4),
          graph_ind_alpha_efficiency = round(0.24 + 0.45 * (if (is_mt) fp_mt else fp_rs) + rnorm(1, 0, 0.02), 4),
          ms_total_gev = round(0.76 + rnorm(1, 0, 0.03), 4),
          ms_C_coverage_pct = round(31.5 + (if (is_bmt && w >= 2) -3.8 else -0.4) + (if (is_mt && is_bmt) -2.2 else 0.0) + rnorm(1, 0, 2.4), 2),
          ms_D_coverage_pct = round(25.0 + (if (is_bmt && w >= 2) +3.5 else +0.3) + (if (is_mt && is_bmt) +2.8 else 0.0) + rnorm(1, 0, 2.3), 2),
          ms_switch_C_D_bidir = round(0.68 + (if (is_mt && is_bmt && w >= 2) 0.11 else 0.01) + rnorm(1, 0, 0.045), 4),
          stringsAsFactors = FALSE
        )
      }
    }
  }

  list(
    clinical = do.call(rbind, clin_rows),
    eeg = do.call(rbind, eeg_rows),
    erp = do.call(rbind, erp_rows)
  )
}
