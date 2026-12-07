# 審查 F 題 1：nll、參數、SE 差（完整精度）
r <- readRDS("ml_big_rtmb.rds")
for (f in c("ml_big_torch.rds", "ml_big_torch_diag.rds")) {
  t <- readRDS(f)
  cat(f, sprintf("dnll %.3e  dpar %.3e  dse %.3e  sec_fit %.1f  peak %.3f\n", t$nll - r$nll, max(abs(t$par - r$par)),
    max(abs(t$se - r$se)), t$sec_fit, t$peak_fit_gb))
}
rs <- lapply(c("ml_small_rtmb.rds", "ml_small_rtmb2.rds", "ml_small_rtmb3.rds"), readRDS)
ts <- readRDS("ml_small_torch_diag.rds")
cat(sprintf("small: rtmb nll %.10f %.10f %.10f  torch_diag %.10f  dnll %.3e sec %.1f\n", rs[[1]]$nll, rs[[2]]$nll, rs[[3]]$nll,
  ts$nll, ts$nll - rs[[1]]$nll, ts$sec_fit))
cat("small rtmb sec", sapply(rs, `[[`, "sec_fit"), "\n")
it <- ts$jt_raw[[1]]$itrace
cat("small diag steps", sum(it[, "steps"]), "solves", nrow(it), "\n")
b <- readRDS("ml_big_torch_diag.rds")$jt_raw[[1]]$itrace
cat("big diag steps", sum(b[, "steps"]), "solves", nrow(b), "mean", sum(b[, "steps"]) / nrow(b), "\n")
