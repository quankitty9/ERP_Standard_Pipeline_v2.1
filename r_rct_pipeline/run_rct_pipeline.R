#!/usr/bin/env Rscript
# ==============================================================================
# Master Orchestrator: 7-Wave RCT Longitudinal MMRM & Brain-Behavior Pipeline
# ==============================================================================
# Usage:
#   Rscript r_rct_pipeline/run_rct_pipeline.R --demo-rct
#   Rscript r_rct_pipeline/run_rct_pipeline.R --eeg-csv reports/features_wide_all_batches.csv --clinical-csv data/clinical_scales.csv --out-dir reports/rct_stats
# ==============================================================================

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
proj_root  <- normalizePath(file.path(script_dir, ".."))
local_lib  <- file.path(proj_root, ".r_libs")
if (dir.exists(local_lib)) .libPaths(c(local_lib, .libPaths()))

source(file.path(script_dir, "01_schema_and_merge.R"))
source(file.path(script_dir, "02_mmrm_and_piecewise_engine.R"))
source(file.path(script_dir, "03_brain_behavior_and_mediation.R"))
source(file.path(script_dir, "04_7wave_plots_and_html_report.R"))

cli_args <- commandArgs(trailingOnly = TRUE)
is_demo  <- "--demo-rct" %in% cli_args

get_arg_val <- function(flag, default_val) {
  idx <- match(flag, cli_args)
  if (!is.na(idx) && idx < length(cli_args)) cli_args[idx + 1] else default_val
}

batch_filter  <- get_arg_val("--batch", "")
default_eeg   <- if (nzchar(batch_filter)) {
  file.path(proj_root, "reports", batch_filter, "features", "features_wide_all.csv")
} else {
  file.path(proj_root, "reports", "features_wide_all_batches.csv")
}
default_erp   <- if (nzchar(batch_filter)) {
  file.path(proj_root, "reports", batch_filter, "features", "erp_visit_wide_all.csv")
} else {
  file.path(proj_root, "reports", "erp_visit_wide_all_batches.csv")
}
eeg_csv_path  <- get_arg_val("--eeg-csv", default_eeg)
erp_csv_path  <- get_arg_val("--erp-csv", default_erp)
clin_csv_path <- get_arg_val("--clinical-csv", file.path(proj_root, "data", "clinical_scales.csv"))
default_out   <- if (is_demo) {
  file.path(proj_root, "reports", "rct_mmrm_demo")
} else if (nzchar(batch_filter)) {
  file.path(proj_root, "reports", batch_filter, "longitudinal_rct")
} else {
  file.path(proj_root, "reports", "rct_stats")
}
out_dir       <- get_arg_val("--out-dir", default_out)

dir.create(file.path(out_dir, "tables"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(out_dir, "figures"), recursive = TRUE, showWarnings = FALSE)

cat("========================================================================================\n")
cat("🧬 R 7-Wave RCT Longitudinal MMRM & Brain-Behavior Statistical Pipeline\n")
cat("========================================================================================\n")

if (is_demo) {
  cat("🧪 [DEMO-RCT 模式] 正在按研究方案生成 N=90 [6波次临床量表(0/1/2/4/12/24w) + 5波次脑电(4w仅量表，无8w)] 完整基准数据...\n")
  sim <- generate_demo_rct_dataset(seed = 2026)
  clin_df <- standardize_clinical_columns(sim$clinical)
  eeg_raw <- sim$eeg
  erp_raw <- sim$erp
  mode_label <- "DEMO-RCT 全流程多模态基准验证 (N=90, 6波次量表 + 5波次脑电 [4w仅量表, 无8w])"
} else {
  has_eeg <- file.exists(eeg_csv_path)
  has_erp <- file.exists(erp_csv_path)
  if (!has_eeg && !has_erp) {
    stop(paste("未找到 rsEEG 宽表 (", eeg_csv_path, ") 或 ERP 宽表 (", erp_csv_path, ")，请先运行管线！"))
  }
  eeg_raw <- if (has_eeg) read.csv(eeg_csv_path, stringsAsFactors = FALSE, check.names = FALSE) else data.frame()
  erp_raw <- if (has_erp) {
    cat("⚡ 已加载吸烟线索 Oddball ERP 特征宽表:", erp_csv_path, "\n")
    read.csv(erp_csv_path, stringsAsFactors = FALSE, check.names = FALSE)
  } else data.frame()

  if (file.exists(clin_csv_path)) {
    cat("📥 已加载真实临床量表文件:", clin_csv_path, "\n")
    clin_df <- standardize_clinical_columns(read.csv(clin_csv_path, stringsAsFactors = FALSE, check.names = FALSE))
    mode_label <- "实测多模态脑电 (rsEEG/ERP) + 临床量表联合纵向分析"
  } else {
    cat("ℹ️ 暂未检测到 data/clinical_scales.csv，自动进入【纯脑电/ERP纵向轨迹与多波次稳定性检验模式】\n")
    clin_df <- data.frame()
    mode_label <- "纯脑电/ERP 多波次纵向轨迹与稳定性检验模式 (待导入 clinical_scales.csv 自动解锁双组MMRM)"
  }
}

if (nrow(eeg_raw) > 0) {
  piv <- pivot_eeg_rs_mt_and_stop_delta(eeg_raw)
  long_state_df <- piv$long_state
  visit_eeg_df  <- piv$visit_wide
} else {
  long_state_df <- data.frame()
  visit_eeg_df  <- data.frame(subject_id = character(0), wave_code = character(0), stringsAsFactors = FALSE)
}

visit_erp_df <- standardize_erp_visit_df(erp_raw)
if (nrow(visit_erp_df) > 0) {
  visit_eeg_df <- if (nrow(visit_eeg_df) > 0) {
    merge(visit_eeg_df, visit_erp_df, by = c("subject_id", "wave_code"), all = TRUE)
  } else {
    visit_erp_df
  }
}

if (nrow(clin_df) > 0) {
  clin_keep_cols <- intersect(c("subject_id", "group", "wave_code", "QSU_Brief", "TCQ_SF", "FTND", "cigs_per_day", "FFMQ", "BIS_11", "GAD_7", "PHQ_9", "PANAS_PA", "PANAS_NA"), names(clin_df))
  clin_clean <- clin_df[, clin_keep_cols, drop = FALSE]
  clin_clean <- clin_clean[!duplicated(clin_clean[, c("subject_id", "wave_code")]), , drop = FALSE]
  merged_visit <- merge(clin_clean, visit_eeg_df, by = c("subject_id", "wave_code"), all = TRUE)
  # Propagate subject's randomized group across any EEG-only wave
  grp_map <- clin_clean[!is.na(clin_clean$group) & !duplicated(clin_clean$subject_id), c("subject_id", "group")]
  if (nrow(grp_map) > 0) {
    g_lkp <- setNames(as.character(grp_map$group), grp_map$subject_id)
    merged_visit$group <- factor(ifelse(is.na(merged_visit$group), g_lkp[merged_visit$subject_id], as.character(merged_visit$group)), levels = c("CON", "BMT"))
  }
} else {
  merged_visit <- visit_eeg_df
  grp_map <- data.frame(subject_id = character(0), group = factor(character(0), levels = c("CON", "BMT")))
}

write.csv(merged_visit, file.path(out_dir, "tables", "merged_7wave_visit_master.csv"), row.names = FALSE)

# 1. CONSORT Retention & MAR Audit
aud <- compute_consort_and_mar_audit(merged_visit)
write.csv(aud$consort, file.path(out_dir, "tables", "consort_retention_by_wave.csv"), row.names = FALSE)
if (nrow(aud$mar_audit) > 0) {
  write.csv(aud$mar_audit, file.path(out_dir, "tables", "attrition_mar_audit.csv"), row.names = FALSE)
}

# 2. Longitudinal Test-Retest ICC & Within-Subject Stability
icc_candidates <- c(
  "iaf_cog_hz_rs", "iaf_cog_hz_mt",
  "aperiodic_exponent_global_rs", "aperiodic_exponent_global_mt",
  "mse_coarse_11_20_rs", "mse_coarse_11_20_mt",
  "lzc_norm_global_rs", "lzc_norm_global_mt",
  "faa_f4_f3_iaf_rs", "faa_csd_f4_f3_iaf_mt",
  "dwpli_ind_alpha_frontoparietal_rs", "dSTOP_dwpli_ind_alpha_frontoparietal",
  "ms_C_coverage_pct_rs", "ms_switch_C_D_bidir_mt",
  "erp_dCue_LPP_total_pre", "ddm_a_pre"
)
icc_df <- compute_longitudinal_stability_icc(merged_visit, icc_candidates)
if (nrow(icc_df) > 0) {
  write.csv(icc_df, file.path(out_dir, "tables", "longitudinal_stability_icc.csv"), row.names = FALSE)
}

# 3. Primary Baseline-Adjusted MMRM + Piecewise LMM + 3-Way STOP State LME
clinical_outcomes <- intersect(c("QSU_Brief", "TCQ_SF", "FTND", "cigs_per_day", "FFMQ", "BIS_11", "GAD_7", "PHQ_9", "PANAS_PA", "PANAS_NA"), names(merged_visit))
erp_visit_outcomes <- intersect(c(
  # Paper 1: Canonical Spatiotemporal ERP Cascade
  "erp_dCue_LPP_total_pre",
  "erp_dCue_LPP_late_pre",
  "erp_dCue_LPP_early_pre",
  "erp_dCue_P300_pre",
  "erp_dCue_N200_pre",
  "dSTOP_erp_dCue_LPP_total",
  "dSTOP_erp_dCue_P300",
  "erp_dCue_LPP_total_pre_allresp",
  "beh_dRT_ms_pre",
  "erp_dCue_fmt_theta_db_pre",
  # Paper 3: Phase Resetting (ITPC), Transient Task-ISPC, Motor Beta PMBR & Wiener EEG-DDM
  "erp_dCue_fmt_theta_itpc_pre",
  "erp_dCue_task_ispc_theta_fc_dlpfc_pre",
  "erp_dCue_motor_pmbr_db_pre",
  "ddm_a_pre",
  "ddm_a_post",
  "dSTOP_ddm_a",
  "ddm_dCue_v_pre",
  "ddm_beta_FMT_to_boundary_all"
), names(merged_visit))
eeg_visit_outcomes <- intersect(c(
  # Paper 2: 1/f E/I Slope, Multiscale Entropy (RCMSE), Lempel-Ziv Complexity (LZC), Microstates & dwPLI
  "mse_coarse_11_20_rs",
  "mse_coarse_11_20_mt",
  "dSTOP_mse_coarse_11_20",
  "mse_fine_1_5_rs",
  "mse_slope_coarse_minus_fine_mt",
  "lzc_norm_global_rs",
  "lzc_norm_global_mt",
  "spectral_entropy_norm_mt",
  "dSTOP_dwpli_ind_alpha_frontoparietal",
  "dSTOP_fmt_theta_periodic_log10",
  "faa_csd_f4_f3_iaf_mt",
  "faa_f4_f3_iaf_mt",
  "aperiodic_exponent_global_rs",
  "posterior_alpha_periodic_log10_mt",
  "dwpli_ind_alpha_frontoparietal_mt",
  "graph_ind_alpha_efficiency_mt",
  "ms_C_coverage_pct_rs",
  "ms_D_coverage_pct_mt",
  "ms_switch_C_D_bidir_mt"
), names(merged_visit))

mmrm_results <- list()
contrast_Collector <- list()
pw_collector <- list()

for (oc in c(clinical_outcomes, erp_visit_outcomes, eeg_visit_outcomes)) {
  dom <- if (oc %in% clinical_outcomes) {
    "Clinical_Scale"
  } else if (oc %in% erp_visit_outcomes) {
    "ERP_Biomarker"
  } else {
    "EEG_Biomarker"
  }
  res_m <- fit_mmrm_endpoint(merged_visit, oc, domain_label = dom)
  if (!is.null(res_m)) {
    mmrm_results[[oc]] <- res_m
    contrast_Collector[[oc]] <- res_m$contrasts
  }
  res_pw <- fit_piecewise_lmm(merged_visit, oc, knot_week = 2.0)
  if (!is.null(res_pw)) pw_collector[[oc]] <- res_pw
}

all_contrasts_df <- if (length(contrast_Collector) > 0) do.call(rbind, contrast_Collector) else data.frame()
if (nrow(all_contrasts_df) > 0) {
  # Apply Benjamini-Hochberg FDR within each domain x wave family
  all_contrasts_df$q_fdr <- ave(all_contrasts_df$p_value,
                                interaction(all_contrasts_df$domain, all_contrasts_df$wave_code, drop = TRUE),
                                FUN = function(p) signif(p.adjust(p, method = "BH"), 4))
  rownames(all_contrasts_df) <- NULL
  write.csv(all_contrasts_df, file.path(out_dir, "tables", "mmrm_contrasts_all_waves.csv"), row.names = FALSE)
  cat(sprintf("✅ 已完成 %d 个临床/脑电终点的基线校正 MMRM 建模 (输出至 mmrm_contrasts_all_waves.csv)\n", length(mmrm_results)))
}

pw_df <- if (length(pw_collector) > 0) do.call(rbind, pw_collector) else data.frame()
if (nrow(pw_df) > 0) {
  rownames(pw_df) <- NULL
  write.csv(pw_df, file.path(out_dir, "tables", "piecewise_lmm_slopes.csv"), row.names = FALSE)
}

stop3_list <- list()
if (nrow(grp_map) >= 10) {
  for (mc in intersect(c(
    "mse_coarse_11_20", "lzc_norm_global", "aperiodic_exponent_global",
    "dwpli_ind_alpha_frontoparietal", "fmt_theta_periodic_log10",
    "faa_csd_f4_f3_iaf", "ms_switch_C_D_bidir", "ms_C_coverage_pct"
  ), names(long_state_df))) {
    s3 <- fit_stop_state_3way_lme(long_state_df, grp_map, mc)
    if (!is.null(s3)) stop3_list[[mc]] <- s3
  }
}
stop3_df <- if (length(stop3_list) > 0) do.call(rbind, stop3_list) else data.frame()
if (nrow(stop3_df) > 0) {
  rownames(stop3_df) <- NULL
  write.csv(stop3_df, file.path(out_dir, "tables", "stop_state_3way_lme.csv"), row.names = FALSE)
}

# 4. Within-Between Brain-Craving Coupling, Longitudinal Mediation & Paper 3 Cox Relapse Survival
wb_df  <- fit_within_between_coupling(merged_visit, c(erp_visit_outcomes, eeg_visit_outcomes))
med_candidates <- c(
  "erp_dCue_LPP_total_pre",
  "dSTOP_erp_dCue_LPP_total",
  "erp_dCue_P300_pre",
  "ddm_a_pre",
  "dSTOP_ddm_a",
  "mse_coarse_11_20_mt",
  "lzc_norm_global_mt",
  "dSTOP_dwpli_ind_alpha_frontoparietal",
  "dSTOP_fmt_theta_periodic_log10",
  "faa_csd_f4_f3_iaf_mt",
  "FFMQ"
)
med_df <- fit_longitudinal_mediation(merged_visit, mediators = med_candidates, n_boot = 1000, seed = 2026)
cox_df <- fit_relapse_cox_survival(merged_visit)

if (nrow(wb_df) > 0) write.csv(wb_df, file.path(out_dir, "tables", "within_between_brain_craving_coupling.csv"), row.names = FALSE)
if (nrow(med_df) > 0) write.csv(med_df, file.path(out_dir, "tables", "longitudinal_mediation_bootstrap.csv"), row.names = FALSE)
if (nrow(cox_df) > 0) {
  write.csv(cox_df, file.path(out_dir, "tables", "relapse_cox_survival_models.csv"), row.names = FALSE)
  cat(sprintf("✅ 已完成 %d 个神经/计算指标的 6 个月无复吸 Cox 比例风险回归 (输出至 relapse_cox_survival_models.csv)\n", nrow(cox_df)))
}

# 5. Render Figures & HTML Report
fig_rel <- character(0)

if (length(mmrm_results) > 0) {
  f1 <- file.path(out_dir, "figures", "fig1_consort_and_clinical_mmrm.png")
  plot_fig1_consort_and_clinical(aud$consort, mmrm_results, f1)
  fig_rel <- c(fig_rel, "figures/fig1_consort_and_clinical_mmrm.png")

  f2 <- file.path(out_dir, "figures", "fig2_eeg_trait_and_stop_mmrm.png")
  plot_fig2_eeg_trait_and_stop(mmrm_results, f2)
  fig_rel <- c(fig_rel, "figures/fig2_eeg_trait_and_stop_mmrm.png")

  if (length(erp_visit_outcomes) > 0 && any(erp_visit_outcomes %in% names(mmrm_results))) {
    f5 <- file.path(out_dir, "figures", "fig5_erp_cue_reactivity_mmrm.png")
    plot_fig5_erp_cue_reactivity(mmrm_results, f5)
    fig_rel <- c(fig_rel, "figures/fig5_erp_cue_reactivity_mmrm.png")
  }

  f3 <- file.path(out_dir, "figures", "fig3_forest_and_mediation.png")
  plot_fig3_forest_and_mediation(all_contrasts_df, wb_df, med_df, f3)
  fig_rel <- c(fig_rel, "figures/fig3_forest_and_mediation.png")
}

if (nrow(long_state_df) > 0) {
  f4 <- file.path(out_dir, "figures", "fig4_individual_7wave_trajectories_qc.png")
  plot_fig4_individual_7wave_qc(long_state_df, f4)
  fig_rel <- c(fig_rel, "figures/fig4_individual_7wave_trajectories_qc.png")
}

out_html <- file.path(out_dir, "RCT_MMRM_ANALYSIS_REPORT.html")
write_rct_html_report(
  out_html = out_html,
  mode_label = mode_label,
  consort_df = aud$consort,
  mar_df = aud$mar_audit,
  icc_df = icc_df,
  all_contrasts_df = all_contrasts_df,
  pw_df = pw_df,
  stop3_df = stop3_df,
  wb_df = wb_df,
  med_df = med_df,
  fig_rel_paths = fig_rel
)

cat("========================================================================================\n")
cat("🎉 R 纵向统计与制图管线执行完毕！\n")
cat("  📄 HTML 统计总报告 : ", out_html, "\n", sep = "")
cat("  📊 CSV 统计结果表  : ", file.path(out_dir, "tables"), "/\n", sep = "")
cat("  📈 出版级高清配图  : ", file.path(out_dir, "figures"), "/\n", sep = "")
cat("========================================================================================\n")
