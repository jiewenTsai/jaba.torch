# A1 與 F1 在 n = 5000：偏誤是否不隨 n 縮小（相對於 SE 變大）
source("sim_lib.R")
run <- function(fit, reps = 100) {
  do.call(rbind, lapply(seq_len(reps), \(s) tryCatch(fit(gen_cov(1000 + s, n = 5000, mar = TRUE)), error = function(e) NULL)))
}
for (cn in c("A1", "F1")) {
  t0 <- proc.time()[["elapsed"]]
  m <- run(if (cn == "A1") fit_cov_cut else fit_cov_full_nat)
  b <- colMeans(m) - c(b0 = 0, b1 = 0.5, s = 1, mx = 0, sx = 1)[colnames(m)]
  se <- apply(m, 2, sd)
  cat(sprintf("%s n=5000 reps=%d (%.0f s)\n", cn, nrow(m), proc.time()[["elapsed"]] - t0))
  print(round(rbind(bias = b, mcse = se / sqrt(nrow(m)), emp_sd = se, bias_over_sd = b / se), 4))
}
