res <- readRDS("lab/sim_smi/results/full.rds")
dir.create("lab/sim_smi/report", recursive = TRUE, showWarnings = FALSE)

methods <- c("cut_det", "smi_025", "smi_050", "smi_075", "smi_100", "joint_elgm")
rows <- list()
for (i in seq_len(nrow(res))) {
  d_val <- res$delta[i]
  for (m in methods) {
    rows[[length(rows) + 1L]] <- data.frame(
      delta = d_val,
      method = m,
      n_ok = res[[paste0(m, "_n_ok")]][i],
      bias = res[[paste0(m, "_bias")]][i],
      bias_mcse = res[[paste0(m, "_bias_mcse")]][i],
      empse = res[[paste0(m, "_empse")]][i],
      empse_mcse = res[[paste0(m, "_empse_mcse")]][i],
      rmse = res[[paste0(m, "_rmse")]][i],
      rmse_mcse = res[[paste0(m, "_rmse_mcse")]][i],
      coverage = res[[paste0(m, "_cov")]][i],
      coverage_mcse = res[[paste0(m, "_cov_mcse")]][i],
      ess_ratio_mean = { col <- paste0(m, "_ess_ratio_mean"); if (col %in% names(res)) res[[col]][i] else NA_real_ },
      stringsAsFactors = FALSE
    )
  }
}
perf <- do.call(rbind, rows)
utils::write.csv(perf, "lab/sim_smi/report/performance.csv", row.names = FALSE)
writeLines("v1", "lab/sim_smi/report/VERSION")

wall_sec <- attr(res, "wall_sec") %||% NA_real_
chk_lines <- c(
  "# Simulation Checks (`sim_smi` v1)",
  "",
  sprintf("- Wall time (15 reps x 3 conditions = 45): %.1f s", wall_sec),
  sprintf("- Minimum n_ok across all cells: %d / 15", min(perf$n_ok)),
  sprintf("- Any non-finite performance metric: %s", any(!is.finite(perf$bias) | !is.finite(perf$rmse))),
  "",
  "## Key Comparison (delta = 0 vs delta = 1.6)",
  paste(utils::capture.output(print(perf[perf$delta %in% c(0, 1.6), c("delta", "method", "bias", "bias_mcse", "rmse", "coverage")], digits = 4, row.names = FALSE)), collapse = "\n")
)
writeLines(chk_lines, "lab/sim_smi/report/CHECKS.md")
writeLines(utils::capture.output(utils::sessionInfo()), "lab/sim_smi/report/session_info.txt")
cat("Frozen report written to lab/sim_smi/report/\n")
