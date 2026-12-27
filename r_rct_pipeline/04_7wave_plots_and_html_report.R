# ==============================================================================
# Module 04: Publication-Grade 7-Wave MMRM Trajectory Figures, Forest Plots,
#            7-Wave Individual Completer Sanity Dashboard & HTML Report Builder
# ==============================================================================

open_hd_png <- function(filepath, width_in = 14, height_in = 9, res_dpi = 160) {
  dir.create(dirname(filepath), recursive = TRUE, showWarnings = FALSE)
  sys_name <- Sys.info()[["sysname"]]
  if (identical(sys_name, "Darwin") && capabilities("aqua")) {
    png(filename = filepath, width = width_in, height = height_in, units = "in", res = res_dpi, type = "quartz")
  } else {
    png(filename = filepath, width = width_in, height = height_in, units = "in", res = res_dpi)
  }
  par(family = "sans")
}

plot_single_mmrm_trajectory <- function(lsm_df, con_df, title_txt, ylab_txt) {
  sub_con <- lsm_df[lsm_df$group == "CON", , drop = FALSE]
  sub_bmt <- lsm_df[lsm_df$group == "BMT", , drop = FALSE]
  sub_con <- sub_con[order(sub_con$weeks), ]
  sub_bmt <- sub_bmt[order(sub_bmt$weeks), ]

  y_all <- c(lsm_df$ci_low, lsm_df$ci_high)
  yr <- range(y_all, na.rm = TRUE)
  pad <- max(0.05, 0.16 * diff(yr))
  ylim <- c(yr[1] - pad * 0.5, yr[2] + pad)

  plot(NA, xlim = c(-0.6, 25.0), ylim = ylim, xaxt = "n",
       xlab = "Time from Baseline (Weeks; *1M/4w = Scales Only, No Wk 8)", ylab = ylab_txt,
       main = title_txt, cex.main = 1.02, cex.lab = 0.93, bty = "l")
  grid(nx = NA, ny = NULL, col = "#e2e8f0", lty = 1)
  abline(v = 2.0, lty = 3, col = "#94a3b8", lwd = 1.3)
  axis(1, at = WAVE_SCHEMA$weeks, labels = c("BS\n0w", "TR\n1w", "POST\n2w", "1M*\n4w", "3M\n12w", "6M\n24w"), cex.axis = 0.78, padj = 0.3)

  # Shaded confidence ribbons
  if (nrow(sub_con) >= 2) {
    polygon(c(sub_con$weeks, rev(sub_con$weeks)), c(sub_con$ci_low, rev(sub_con$ci_high)),
            col = rgb(0.39, 0.45, 0.55, 0.16), border = NA)
  }
  if (nrow(sub_bmt) >= 2) {
    polygon(c(sub_bmt$weeks, rev(sub_bmt$weeks)), c(sub_bmt$ci_low, rev(sub_bmt$ci_high)),
            col = rgb(0.08, 0.58, 0.53, 0.18), border = NA)
  }

  # Lines & error bars
  x_off <- 0.22
  arrows(sub_con$weeks - x_off, sub_con$ci_low, sub_con$weeks - x_off, sub_con$ci_high,
         length = 0.03, angle = 90, code = 3, col = "#475569", lwd = 1.4)
  lines(sub_con$weeks - x_off, sub_con$lsmean, type = "o", pch = 16, col = "#475569", lwd = 2.2, cex = 1.1)

  arrows(sub_bmt$weeks + x_off, sub_bmt$ci_low, sub_bmt$weeks + x_off, sub_bmt$ci_high,
         length = 0.03, angle = 90, code = 3, col = "#0d9488", lwd = 1.5)
  lines(sub_bmt$weeks + x_off, sub_bmt$lsmean, type = "o", pch = 17, col = "#0d9488", lwd = 2.5, cex = 1.15)

  # Significance stars from wave-specific MMRM contrasts
  if (!is.null(con_df) && nrow(con_df) > 0) {
    for (i in seq_len(nrow(con_df))) {
      pv <- con_df$p_value[i]
      wk <- con_df$weeks[i]
      st <- if (is.na(pv)) "" else if (pv < 0.001) "***" else if (pv < 0.01) "**" else if (pv < 0.05) "*" else ""
      if (nzchar(st)) {
        top_y <- max(lsm_df$ci_high[lsm_df$weeks == wk], na.rm = TRUE) + 0.04 * diff(ylim)
        text(wk, top_y, labels = st, col = "#dc2626", font = 2, cex = 1.05)
      }
    }
  }

  legend("topright", legend = c("BMT Mindfulness (LS-Mean ± 95% CI)", "CON Relaxation (LS-Mean ± 95% CI)"),
         col = c("#0d9488", "#475569"), pch = c(17, 16), lwd = 2.2, bty = "n", cex = 0.80)
}

plot_fig1_consort_and_clinical <- function(consort_df, mmrm_results, out_png) {
  open_hd_png(out_png, width_in = 14.5, height_in = 9.6)
  par(mfrow = c(2, 2), mar = c(4.3, 4.5, 3.0, 1.5), oma = c(0.5, 0.5, 2.5, 0.5))

  # Panel A: 7-Wave Retention Barplot (CONSORT Audit)
  if ("CON" %in% consort_df$group && "BMT" %in% consort_df$group) {
    c_con <- consort_df[consort_df$group == "CON", ]
    c_bmt <- consort_df[consort_df$group == "BMT", ]
    mat_ret <- rbind(CON = c_con$retention_pct, BMT = c_bmt$retention_pct)
    bp <- barplot(mat_ret, beside = TRUE, col = c("#64748b", "#0d9488"), border = NA,
                  ylim = c(0, 118), names.arg = c("BS(0w)", "TR(1w)", "POST(2w)", "1M*(4w)", "3M(12w)", "6M(24w)"),
                  ylab = "Retention Rate (%)", main = "A. 6-Wave CONSORT Retention (*1M = Scales Only, No Wk 8)", cex.names = 0.84)
    grid(nx = NA, ny = NULL, col = "#e2e8f0", lty = 1)
    text(bp[1, ], c_con$retention_pct + 4.5, labels = paste0(c_con$n_observed, "\n(", round(c_con$retention_pct), "%)"), cex = 0.68, col = "#334155")
    text(bp[2, ], c_bmt$retention_pct + 4.5, labels = paste0(c_bmt$n_observed, "\n(", round(c_bmt$retention_pct), "%)"), cex = 0.68, col = "#0f766e")
    legend("topright", legend = c("CON Active Control", "BMT Mindfulness"), fill = c("#64748b", "#0d9488"), border = NA, bty = "n", cex = 0.85)
  }

  # Panels B, C, D: Top 3 Clinical Outcomes
  clin_targets <- list(
    list(col = "QSU_Brief", title = "B. Smoking Urge Questionnaire (QSU-Brief) 6-Wave MMRM", ylab = "QSU-Brief Score"),
    list(col = "FFMQ",      title = "C. Five Facet Mindfulness (FFMQ) 6-Wave MMRM",          ylab = "FFMQ Total Score"),
    list(col = "BIS_11",    title = "D. Trait Impulsivity (BIS-11) 6-Wave MMRM",              ylab = "BIS-11 Score")
  )
  if (!"BIS_11" %in% names(mmrm_results) && "FTND" %in% names(mmrm_results)) {
    clin_targets[[3]] <- list(col = "FTND", title = "D. Nicotine Dependence (FTND) 6-Wave MMRM", ylab = "FTND Score")
  }

  for (ct in clin_targets) {
    res <- mmrm_results[[ct$col]]
    if (!is.null(res)) {
      plot_single_mmrm_trajectory(res$lsmeans, res$contrasts, ct$title, ct$ylab)
    } else {
      plot.new(); text(0.5, 0.5, paste("Clinical Scale Pending:", ct$col), cex = 1.1)
    }
  }

  mtext("Randomized Active-Controlled Clinical Trajectories & CONSORT Retention (Baseline-Adjusted MMRM)", outer = TRUE, cex = 1.22, font = 2)
  dev.off()
}

plot_fig2_eeg_trait_and_stop <- function(mmrm_results, out_png) {
  open_hd_png(out_png, width_in = 14.5, height_in = 9.6)
  par(mfrow = c(2, 2), mar = c(4.3, 4.5, 3.0, 1.5), oma = c(0.5, 0.5, 2.5, 0.5))

  eeg_panels <- list(
    list(col = "dSTOP_dwpli_ind_alpha_frontoparietal", title = "A. 'STOP' State Shift: Frontoparietal dwPLI Gain (mt - rs)", ylab = "Delta Ind-Alpha dwPLI (mt - rs)"),
    list(col = "mse_coarse_11_20_mt",                  title = "B. Coarse-Scale Multiscale Entropy (RCMSE tau=11-20, mt)",   ylab = "Coarse-Scale Sample Entropy"),
    list(col = "faa_csd_f4_f3_iaf_mt",                 title = "C. Surface Laplacian Frontal Alpha Asymmetry (FAA-CSD, mt)",  ylab = "CSD ln(F4) - ln(F3)"),
    list(col = "ms_C_coverage_pct_rs",                 title = "D. Resting Trait Plasticity: Microstate C (SN/DMN) Coverage", ylab = "Microstate C Coverage (%)")
  )
  if (!"mse_coarse_11_20_mt" %in% names(mmrm_results) && "dSTOP_fmt_theta_periodic_log10" %in% names(mmrm_results)) {
    eeg_panels[[2]] <- list(col = "dSTOP_fmt_theta_periodic_log10", title = "B. 'STOP' State Shift: Periodic Frontal Midline Theta", ylab = "Delta Periodic FMT (log10)")
  }

  for (ep in eeg_panels) {
    res <- mmrm_results[[ep$col]]
    if (!is.null(res)) {
      plot_single_mmrm_trajectory(res$lsmeans, res$contrasts, ep$title, ep$ylab)
    } else {
      plot.new(); text(0.5, 0.5, paste("Insufficient Multi-Wave Data:", ep$col), cex = 1.0)
    }
  }

  mtext("Resting-State & Mindfulness EEG 5-Wave MMRM Trajectories (0w, 1w, 2w, 12w, 24w): Complexity & Microstates", outer = TRUE, cex = 1.18, font = 2)
  dev.off()
}

plot_fig5_erp_cue_reactivity <- function(mmrm_results, out_png) {
  open_hd_png(out_png, width_in = 14.5, height_in = 9.6)
  par(mfrow = c(2, 2), mar = c(4.3, 4.5, 3.0, 1.5), oma = c(0.5, 0.5, 2.5, 0.5))

  erp_panels <- list(
    list(col = "erp_dCue_LPP_total_pre",   title = "A. Pre-STOP Cue-Reactivity Delta LPP (400-1000 ms, Smk - Neu)", ylab = "Delta LPP Mean Amplitude (uV)"),
    list(col = "erp_dCue_P300_pre",        title = "B. Pre-STOP Motivational Salience Delta P300 (300-500 ms)",      ylab = "Delta P300 Mean Amplitude (uV)"),
    list(col = "dSTOP_erp_dCue_LPP_total", title = "C. Acute 5-Min 'STOP' Buffering Effect (Post - Pre Delta LPP)",  ylab = "dSTOP Delta LPP (uV)"),
    list(col = "ddm_a_pre",                title = "D. Wiener EEG-DDM Cautionary Decision Boundary (a, Pre-STOP)",   ylab = "Decision Threshold Separation (a)")
  )
  if (!"ddm_a_pre" %in% names(mmrm_results) && "beh_dRT_ms_pre" %in% names(mmrm_results)) {
    erp_panels[[4]] <- list(col = "beh_dRT_ms_pre", title = "D. Two-Choice Oddball Inhibitory RT Cost (Delta RT, ms)", ylab = "Delta Reaction Time (ms)")
  }

  for (ep in erp_panels) {
    res <- mmrm_results[[ep$col]]
    if (!is.null(res)) {
      plot_single_mmrm_trajectory(res$lsmeans, res$contrasts, ep$title, ep$ylab)
    } else {
      plot.new(); text(0.5, 0.5, paste("Insufficient Multi-Wave Data:", ep$col), cex = 1.0)
    }
  }

  mtext("Smoking Cue-Reactivity Oddball ERP & Wiener DDM 5-Wave MMRM Trajectories (0w, 1w, 2w, 12w, 24w)", outer = TRUE, cex = 1.18, font = 2)
  dev.off()
}

plot_fig3_forest_and_mediation <- function(all_contrasts_df, wb_df, med_df, out_png) {
  open_hd_png(out_png, width_in = 15.2, height_in = 8.6)
  par(mfrow = c(1, 2), mar = c(4.8, 14.2, 3.2, 1.8), oma = c(0.5, 0.5, 2.2, 0.5))

  # Panel A: Forest plot of Hedges' g at Post-Intervention (W2_POST) & 6-Month Follow-up (W5_6M)
  sub_f <- subset(all_contrasts_df, wave_code %in% c("W2_POST", "W5_6M"))
  if (nrow(sub_f) > 0) {
    keep_outs <- unique(sub_f$outcome)[1:min(10, length(unique(sub_f$outcome)))]
    sub_f <- sub_f[sub_f$outcome %in% keep_outs, ]
    y_idx <- seq_along(keep_outs)
    xlim_g <- range(c(-1.8, 1.8, sub_f$hedges_g), na.rm = TRUE) * 1.15

    plot(NA, xlim = xlim_g, ylim = c(0.5, length(keep_outs) + 0.8), yaxt = "n",
         xlab = "Standardized Effect Size Hedges' g (BMT - CON, ±95% CI)", ylab = "",
         main = "A. Post-Treatment (W2) & 6-Month (6M) Effect Size Forest Plot", cex.main = 0.96, bty = "l")
    grid(nx = NULL, ny = NA, col = "#e2e8f0", lty = 1)
    abline(v = 0, lty = 2, col = "#dc2626", lwd = 1.4)
    axis(2, at = y_idx, labels = keep_outs, las = 1, cex.axis = 0.76)

    for (i in seq_along(keep_outs)) {
      oc <- keep_outs[i]
      r_post <- sub_f[sub_f$outcome == oc & sub_f$wave_code == "W2_POST", ]
      r_fu4  <- sub_f[sub_f$outcome == oc & sub_f$wave_code == "W5_6M", ]
      if (nrow(r_post) == 1) {
        se_g <- abs(r_post$hedges_g / ifelse(abs(r_post$t_stat) > 0.05, r_post$t_stat, 1))
        segments(r_post$hedges_g - 1.96 * se_g, i + 0.14, r_post$hedges_g + 1.96 * se_g, i + 0.14, col = "#2563eb", lwd = 2.0)
        points(r_post$hedges_g, i + 0.14, pch = 16, col = "#2563eb", cex = 1.15)
      }
      if (nrow(r_fu4) == 1) {
        se_g2 <- abs(r_fu4$hedges_g / ifelse(abs(r_fu4$t_stat) > 0.05, r_fu4$t_stat, 1))
        segments(r_fu4$hedges_g - 1.96 * se_g2, i - 0.14, r_fu4$hedges_g + 1.96 * se_g2, i - 0.14, col = "#0d9488", lwd = 2.0)
        points(r_fu4$hedges_g, i - 0.14, pch = 17, col = "#0d9488", cex = 1.15)
      }
    }
    legend("bottomright", legend = c("Acute Post-Intervention (W2_POST, 2w)", "6-Month Maintenance (W5_6M, 24w)"),
           col = c("#2563eb", "#0d9488"), pch = c(16, 17), lwd = 2, bty = "n", cex = 0.80)
  } else {
    plot.new(); text(0.5, 0.5, "Two-Arm Multi-Wave Data Required for Hedges' g", cex = 1.0)
  }

  # Panel B: Longitudinal Mediation Indirect Effects (a * b ± 95% Bootstrap CI)
  par(mar = c(4.8, 12.2, 3.2, 1.5))
  if (!is.null(med_df) && nrow(med_df) > 0) {
    top_m <- head(med_df[order(med_df$p_boot_indirect), ], 8)
    lbls <- paste0(top_m$mediator_post, "\n-> ", top_m$clinical_outcome, " (", top_m$followup_wave, ")")
    ym <- seq_len(nrow(top_m))
    xr <- range(c(0, top_m$boot95_low, top_m$boot95_high), na.rm = TRUE)
    pad_x <- max(0.5, 0.15 * diff(xr))

    plot(NA, xlim = c(xr[1] - pad_x, xr[2] + pad_x), ylim = c(0.5, nrow(top_m) + 0.6), yaxt = "n",
         xlab = "Indirect Mediation Effect a*b (1,000x Bootstrap 95% CI)", ylab = "",
         main = "B. Time-Anchored Longitudinal Brain-Behavior Mediation", cex.main = 0.96, bty = "l")
    grid(nx = NULL, ny = NA, col = "#e2e8f0", lty = 1)
    abline(v = 0, lty = 2, col = "#dc2626", lwd = 1.4)
    axis(2, at = ym, labels = lbls, las = 1, cex.axis = 0.72)

    cols_m <- ifelse(top_m$significant_95ci, "#0d9488", "#64748b")
    segments(top_m$boot95_low, ym, top_m$boot95_high, ym, col = cols_m, lwd = 2.4)
    points(top_m$indirect_ab, ym, pch = 18, col = cols_m, cex = 1.4)
    legend("bottomleft", legend = c("Significant Mediation (95% CI Excludes 0)", "Non-Significant"),
           col = c("#0d9488", "#64748b"), pch = 18, lwd = 2.2, bty = "n", cex = 0.80)
  } else {
    plot.new(); text(0.5, 0.5, "W0_BS + W2_POST + Follow-Up Waves Required for Mediation", cex = 0.95)
  }

  mtext("Cross-Modal Hedges' g Forest Plot & Time-Lagged Neural Mediation of Clinical Craving", outer = TRUE, cex = 1.20, font = 2)
  dev.off()
}

plot_fig4_individual_7wave_qc <- function(long_state_df, out_png) {
  open_hd_png(out_png, width_in = 14.5, height_in = 9.2)
  par(mfrow = c(2, 2), mar = c(4.3, 4.5, 3.0, 1.5), oma = c(0.5, 0.5, 2.5, 0.5))

  cnt_waves <- tapply(long_state_df$wave_code, long_state_df$subject_id, function(x) length(unique(x)))
  top_subjs <- names(sort(cnt_waves, decreasing = TRUE))[1:min(6, length(cnt_waves))]
  sub_df <- long_state_df[long_state_df$subject_id %in% top_subjs, , drop = FALSE]
  pal <- c("#2563eb", "#dc2626", "#0d9488", "#d97706", "#7c3aed", "#db2777")

  draw_subj_panel <- function(metric_col, title_txt, ylab_txt, show_band = FALSE) {
    if (!metric_col %in% names(sub_df) || all(is.na(sub_df[[metric_col]]))) {
      plot.new(); text(0.5, 0.5, paste("No Valid Data:", metric_col)); return()
    }
    yr <- range(sub_df[[metric_col]], na.rm = TRUE)
    pad <- max(0.15, 0.20 * diff(yr))
    plot(NA, xlim = c(0, 24.5), ylim = c(yr[1] - pad * 0.4, yr[2] + pad), xaxt = "n",
         xlab = "Follow-Up Weeks (5 EEG Waves: 0w, 1w, 2w, 12w, 24w | Solid=rs1, Dashed=mt, Dotted=rs2)", ylab = ylab_txt,
         main = title_txt, cex.main = 0.98, cex.lab = 0.88, bty = "l")
    grid(nx = NA, ny = NULL, col = "#e2e8f0", lty = 1)
    axis(1, at = c(0, 1, 2, 12, 24), labels = c("BS(0w)", "TR(1w)", "POST(2w)", "3M(12w)", "6M(24w)"), cex.axis = 0.80)

    st_specs <- list(
      rs  = list(lty = 1, pch = 16),
      rs1 = list(lty = 1, pch = 16),
      mt  = list(lty = 2, pch = 17),
      rs2 = list(lty = 3, pch = 15)
    )
    for (si in seq_along(top_subjs)) {
      sid <- top_subjs[si]
      col_s <- pal[(si - 1) %% length(pal) + 1]
      for (st in names(st_specs)) {
        d_ss <- sub_df[sub_df$subject_id == sid & sub_df$state_tag == st & !is.na(sub_df[[metric_col]]), ]
        d_ss <- d_ss[order(d_ss$weeks), ]
        if (nrow(d_ss) >= 1) {
          lines(d_ss$weeks, d_ss[[metric_col]], type = "o",
                lty = st_specs[[st]]$lty, pch = st_specs[[st]]$pch,
                col = col_s, lwd = 1.9, cex = 1.05)
          if (show_band && st %in% c("rs", "rs1") && nrow(d_ss) >= 2) {
            m_iaf <- mean(d_ss[[metric_col]])
            rect(-0.3, m_iaf - 0.4, 24.5, m_iaf + 0.4, col = rgb(0.15, 0.39, 0.92, 0.04), border = NA)
          }
        }
      }
    }
    legend("topright", legend = top_subjs, col = pal[seq_along(top_subjs)], lwd = 2, bty = "n", cex = 0.78, ncol = 2)
  }

  draw_subj_panel("iaf_cog_hz", "A. Individual Alpha Frequency (IAF-CoG) Longitudinal Stability", "IAF Center of Gravity (Hz)", show_band = TRUE)
  draw_subj_panel("aperiodic_exponent_global", "B. Whole-Scalp 1/f Aperiodic Exponent Trajectory", "1/f Aperiodic Exponent")
  draw_subj_panel("mse_coarse_11_20", "C. Coarse-Scale Multiscale Entropy (RCMSE tau=11-20)", "Coarse-Scale Sample Entropy")
  draw_subj_panel("dwpli_ind_alpha_frontoparietal", "D. Frontoparietal Ind-Alpha dwPLI Trajectory", "Frontoparietal dwPLI")

  mtext("Individual Multi-Wave Longitudinal Biomarker Trajectories & Physiological Test-Retest Sanity Check", outer = TRUE, cex = 1.20, font = 2)
  dev.off()
}

write_rct_html_report <- function(
  out_html, mode_label, consort_df, mar_df, icc_df,
  all_contrasts_df, pw_df, stop3_df, wb_df, med_df, fig_rel_paths
) {
  df_to_html_table <- function(df, max_rows = 30) {
    if (is.null(df) || nrow(df) == 0) return("<p style='color:#64748b;'>当前数据集暂无该项统计输出（待导入完整双组或多波次量表后自动激活）。</p>")
    df_show <- head(df, max_rows)
    ths <- paste0("<th>", names(df_show), "</th>", collapse = "")
    trs <- apply(df_show, 1, function(r) {
      paste0("<tr>", paste0("<td>", as.character(r), "</td>", collapse = ""), "</tr>")
    })
    paste0("<table><thead><tr>", ths, "</tr></thead><tbody>", paste(trs, collapse = "\n"), "</tbody></table>")
  }

  imgs_html <- paste(sapply(fig_rel_paths, function(fp) {
    paste0("<div class='fig-card'><img src='", fp, "' style='max-width:100%; border-radius:8px; border:1px solid #cbd5e1;'/></div>")
  }), collapse = "\n")

  html_str <- paste0(
"<!DOCTYPE html>
<html lang='zh-CN'>
<head>
<meta charset='UTF-8'/>
<title>正念戒烟 7时间点 RCT 纵向混合效应模型 (MMRM) 统计报告</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif; background:#f8fafc; color:#0f172a; max-width:1320px; margin:0 auto; padding:28px; line-height:1.6; }
  h1 { color:#0f172a; border-bottom:3px solid #0d9488; padding-bottom:10px; }
  h2 { color:#0f766e; margin-top:32px; }
  .badge { background:#0d9488; color:#fff; padding:4px 10px; border-radius:6px; font-size:14px; }
  table { width:100%; border-collapse:collapse; background:#fff; font-size:13px; margin:12px 0 24px 0; box-shadow:0 1px 5px rgba(0,0,0,0.05); border-radius:8px; overflow:hidden; }
  th { background:#1e293b; color:#fff; padding:10px 8px; text-align:left; }
  td { padding:8px; border-bottom:1px solid #e2e8f0; }
  tr:nth-child(even) { background:#f1f5f9; }
  .fig-card { background:#fff; padding:16px; border-radius:10px; margin-bottom:24px; box-shadow:0 2px 6px rgba(0,0,0,0.05); }
  code { background:#e2e8f0; padding:2px 6px; border-radius:4px; }
</style>
</head>
<body>
  <h1>🧠 正念戒烟 (BMT vs CON) 纵向 RCT 混合模型 (MMRM：6波次量表 / 5波次脑电) 与脑-行为耦合统计报告</h1>
  <p><span class='badge'>运行模式：", mode_label, "</span> &nbsp;|&nbsp; 评估设计：<b>0w/1w/2w/12w/24w 量表+脑电；4w(1M) 仅量表无脑电；8w 无评估</b></p>

  <h2>一、核心可视化面板 (纵向轨迹、森林图、纵向中介与个体全勤质控)</h2>
  ", imgs_html, "

  <h2>二、CONSORT 六波次入组与随访留存矩阵 (含模态计划核对：4w 仅量表)</h2>
  ", df_to_html_table(consort_df, 20), "

  <h2>三、随访缺失机制审计 (MAR Logistic 检验 — 应对审稿人随访脱落质疑)</h2>
  ", df_to_html_table(mar_df, 25), "

  <h2>四、主分析：基线校正 MMRM 各波次组间效应表 (BMT - CON, 含 Hedges' g 与 BH-FDR 校正)</h2>
  ", df_to_html_table(all_contrasts_df, 45), "

  <h2>五、两阶段分段线性混合模型 (Piecewise LMM：0-2周急性斜率 vs 2-24周维持斜率)</h2>
  ", df_to_html_table(pw_df, 25), "

  <h2>六、\"STOP\" 正念指令三阶交互模型 (Group × Wave × State [mt vs rs])</h2>
  ", df_to_html_table(stop3_df, 20), "

  <h2>七、个体内 vs 个体间解耦纵向脑-渴求动态耦合 (Within-Person Coupling)</h2>
  ", df_to_html_table(wb_df, 20), "

  <h2>八、严格时序纵向中介检验 (BMT ➔ 干预后神经/正念改变 ➔ 3月/6月随访渴求缓解)</h2>
  ", df_to_html_table(med_df, 20), "

  <h2>九、跨时间点重测信度与个体内波动审计 (Test-Retest ICC & Within-Subject SD)</h2>
  ", df_to_html_table(icc_df, 20), "
</body>
</html>"
  )
  writeLines(html_str, con = out_html, useBytes = TRUE)
}
