# CCREM 交叉隨機效果 IRT：凍結報表產生器（只讀 results/，輸出 report/）
# 執行方式：Rscript lab/sim_ccrem_irt/R/make_report.R [pilot|full]

args <- commandArgs(trailingOnly = TRUE)
mode <- if (length(args) >= 1L) args[1L] else "pilot"

root_dir <- "/Users/mini25/Documents/ClaudePlay/jaba.torch/lab/sim_ccrem_irt"
rep_dir <- file.path(root_dir, "report")
fig_dir <- file.path(rep_dir, "figdata")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

if (identical(mode, "pilot")) {
  bundle <- readRDS(file.path(root_dir, "results/pilot_v1.rds"))
  res_df <- as.data.frame(bundle$results)
  version_str <- "v1-pilot"
} else {
  res_df <- as.data.frame(readRDS(file.path(root_dir, "results/full_v1_summary.rds")))
  bundle <- NULL
  version_str <- "v1-full"
}

writeLines(version_str, file.path(rep_dir, "VERSION"))

# 清除任何前導列表名稱前綴（例如 tmap_meta.tmap_conv_rate -> tmap_conv_rate）
names(res_df) <- sub("^[^.]+\\.", "", names(res_df))

# 1. 轉成標準長表 report/performance.csv
methods <- c("tmap", "telgm", "rmap", "hmc")
method_labels <- c(tmap = "torch_map", telgm = "torch_elgm", rmap = "rtmb_map", hmc = "tmbstan_hmc")
par_tags <- c("mu", "sp", "si", "iccp", "icci")
par_labels <- c(mu = "mu", sp = "sigma_p", si = "sigma_i", iccp = "ICC_p", icci = "ICC_i")

perf_rows <- list()
for (i in seq_len(nrow(res_df))) {
  cond_id <- sprintf("P%d_I%d_si%.1f_%s", res_df$P[i], res_df$I[i], res_df$sigma_i[i], res_df$design_type[i])
  for (m in methods) {
    mlab <- method_labels[[m]]
    # 收斂率與時間
    perf_rows[[length(perf_rows) + 1L]] <- data.frame(
      condition = cond_id, P = res_df$P[i], I = res_df$I[i],
      sigma_i = res_df$sigma_i[i], design_type = as.character(res_df$design_type[i]),
      method = mlab, estimand = "overall", measure = "conv_rate",
      estimate = res_df[[paste0(m, "_conv_rate")]][i],
      mcse = res_df[[paste0(m, "_mcse_conv")]][i],
      n_valid = res_df[[paste0(m, "_mu_n_valid")]][i],
      stringsAsFactors = FALSE
    )
    perf_rows[[length(perf_rows) + 1L]] <- data.frame(
      condition = cond_id, P = res_df$P[i], I = res_df$I[i],
      sigma_i = res_df$sigma_i[i], design_type = as.character(res_df$design_type[i]),
      method = mlab, estimand = "overall", measure = "sec_mean",
      estimate = res_df[[paste0(m, "_sec_mean")]][i],
      mcse = NA_real_,
      n_valid = res_df[[paste0(m, "_mu_n_valid")]][i],
      stringsAsFactors = FALSE
    )

    for (pt in par_tags) {
      plab <- par_labels[[pt]]
      n_v <- res_df[[paste0(m, "_", pt, "_n_valid")]][i]
      meas_pairs <- list(
        c("bias", "mcse_bias"),
        c("rel_bias", NA_character_),
        c("empse", "mcse_empse"),
        c("rmse", "mcse_rmse")
      )
      if (pt %in% c("mu", "sp", "si")) {
        meas_pairs <- c(meas_pairs, list(
          c("modse", "mcse_modse"),
          c("cov95", "mcse_cov95"),
          c("becov95", NA_character_)
        ))
      }
      for (mp in meas_pairs) {
        est_v <- res_df[[paste0(m, "_", pt, "_", mp[1L])]][i]
        mc_v <- if (!is.na(mp[2L])) res_df[[paste0(m, "_", pt, "_", mp[2L])]][i] else NA_real_
        perf_rows[[length(perf_rows) + 1L]] <- data.frame(
          condition = cond_id, P = res_df$P[i], I = res_df$I[i],
          sigma_i = res_df$sigma_i[i], design_type = as.character(res_df$design_type[i]),
          method = mlab, estimand = plab, measure = mp[1L],
          estimate = est_v, mcse = mc_v, n_valid = n_v,
          stringsAsFactors = FALSE
        )
      }
    }
  }
}

perf_df <- do.call(rbind, perf_rows)
utils::write.csv(perf_df, file.path(rep_dir, "performance.csv"), row.names = FALSE)

# 2. figdata/（供畫圖腳本直接讀取，不做額外彙整）
fig01 <- perf_df[perf_df$measure %in% c("bias", "rmse", "cov95") & perf_df$estimand %in% c("mu", "sigma_p", "sigma_i"), ]
utils::write.csv(fig01, file.path(fig_dir, "fig01_outer_metrics.csv"), row.names = FALSE)

fig02 <- data.frame(
  condition = sprintf("P%d_I%d_si%.1f_%s", res_df$P, res_df$I, res_df$sigma_i, res_df$design_type),
  P = res_df$P, I = res_df$I, sigma_i = res_df$sigma_i, design_type = as.character(res_df$design_type),
  up_mode_rmse = res_df$tmap_up_mode_rmse_mean,
  up_tmc_rmse = res_df$tmap_up_tmc_rmse_mean,
  up_mode_cor = res_df$tmap_up_mode_cor_mean,
  up_tmc_cor = res_df$tmap_up_tmc_cor_mean,
  up_cov95 = res_df$tmap_up_cov95_mean,
  ui_mode_rmse = res_df$tmap_ui_mode_rmse_mean,
  ui_tmc_rmse = res_df$tmap_ui_tmc_rmse_mean,
  ui_cov95 = res_df$tmap_ui_cov95_mean,
  stringsAsFactors = FALSE
)
utils::write.csv(fig02, file.path(fig_dir, "fig02_ranef_tmc.csv"), row.names = FALSE)

fig03 <- perf_df[perf_df$measure == "sec_mean", c("condition", "P", "I", "sigma_i", "design_type", "method", "estimate")]
names(fig03)[names(fig03) == "estimate"] <- "sec_mean"
utils::write.csv(fig03, file.path(fig_dir, "fig03_runtime.csv"), row.names = FALSE)

# 3. derived.csv（n_sim 推算與跨後端最大差異）
max_nll_diff <- max(res_df$cross_diff_nll_max, na.rm = TRUE)
max_par_diff <- max(res_df$cross_diff_par_max, na.rm = TRUE)
derived_df <- data.frame(
  quantity = c("n_sim_target_cov95_mcse1pct", "max_cross_backend_nll_diff", "max_cross_backend_par_diff"),
  value = c(ceiling(0.95 * 0.05 / 0.01^2), max_nll_diff, max_par_diff),
  formula = c(
    "ceiling(0.95 * 0.05 / 0.01^2) = 475 -> rounded to 500",
    "max(|nll(torch_map) - nll(rtmb_map)|)",
    "max(|theta_hat(torch_map) - theta_hat(rtmb_map)|)"
  ),
  stringsAsFactors = FALSE
)
utils::write.csv(derived_df, file.path(rep_dir, "derived.csv"), row.names = FALSE)

# 4. CHECKS.md
chk_lines <- c(
  sprintf("# Simulation Checks (%s)", version_str),
  sprintf("- Generated at: %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")),
  sprintf("- Conditions: %d", nrow(res_df)),
  sprintf("- Max |nll(torch_map) - nll(rtmb_map)|: %.3e", max_nll_diff),
  sprintf("- Max |par(torch_map) - par(rtmb_map)|: %.3e", max_par_diff),
  ""
)
if (!is.null(bundle)) {
  chk_lines <- c(
    chk_lines,
    "## Generator Verification (P = 2000, I = 100)",
    "```",
    utils::capture.output(print(bundle$gen_check, row.names = FALSE)),
    "```",
    "",
    "## RNG Integrity Check",
    "```",
    utils::capture.output(print(bundle$rng_check, row.names = FALSE)),
    "```",
    "",
    sprintf("## Pilot Timing: %.1f sec total across %d conditions x %d reps",
            bundle$elapsed_sec, nrow(res_df), bundle$replications)
  )
}
writeLines(chk_lines, file.path(rep_dir, "CHECKS.md"))

# 5. session_info.txt
writeLines(utils::capture.output(utils::sessionInfo()), file.path(rep_dir, "session_info.txt"))
cat("Frozen report written to", rep_dir, "\n")
