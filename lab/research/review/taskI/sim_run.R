# 用法：Rscript sim_run.R <cond,...> [reps]；每個條件存 sim_<cond>.rds
source("sim_lib.R")
args <- commandArgs(TRUE)
reps <- if (length(args) >= 2) as.integer(args[2]) else 200L
conds <- list(
  F1 = list(gen = \(s) gen_cov(s, mar = TRUE), fit = fit_cov_full_nat),
  A1 = list(gen = \(s) gen_cov(s, mar = TRUE), fit = fit_cov_cut),
  A0 = list(gen = \(s) gen_cov(s, mar = FALSE), fit = fit_cov_cut),
  B0 = list(gen = \(s) gen_mm(s, mar = FALSE), fit = fit_sam),
  B1 = list(gen = \(s) gen_mm(s, mar = TRUE), fit = fit_sam),
  B1F = list(gen = \(s) gen_mm(s, mar = TRUE), fit = fit_sem_full)
)
for (cn in strsplit(args[1], ",")[[1]]) {
  t0 <- proc.time()[["elapsed"]]
  rows <- lapply(seq_len(reps), \(s) {
    r <- tryCatch(conds[[cn]]$fit(conds[[cn]]$gen(s)), error = function(e) NULL)
    if (is.null(r)) return(NULL)
    data.frame(cond = cn, seed = s, t(r), check.names = FALSE)
  })
  out <- do.call(rbind, rows)
  saveRDS(out, sprintf("sim_%s.rds", cn))
  cat(sprintf("%s: %d/%d ok, %.0f s\n", cn, nrow(out), reps, proc.time()[["elapsed"]] - t0))
}
