# 讀 t1_ml.R（JT_TRACE=1）的 rds：每次內層求解的步數分布、長求解的 |g| 序列
args <- commandArgs(trailingOnly = TRUE)
out <- readRDS(args[1])
for (i in seq_along(out$jt_raw)) {
  r <- out$jt_raw[[i]]
  it <- r$itrace
  cat("obj", i, ": n_inner", r$n_inner, "n_newton", r$n_newton, "n_hess", r$n_hess, "\n")
  if (is.null(it)) next
  print(table(steps = it[, "steps"]))
  cat("tries table:\n")
  print(table(tries = it[, "tries"], ok = it[, "ok"]))
  big <- which(it[, "steps"] > 10)
  if (length(big) > 0) print(round(it[big, , drop = FALSE], 4))
  g <- r$gtrace
  cut <- c(0, which(is.na(g)))
  segs <- lapply(seq_len(length(cut) - 1), \(s) g[(cut[s] + 1):(cut[s + 1] - 1)])
  for (s in head(big, 3)) {
    cat("solve", s, "|g| seq (first 30 / last 5):\n")
    print(signif(head(segs[[s]], 30), 3))
    print(signif(tail(segs[[s]], 5), 3))
  }
  ok <- it[, "steps"] <= 10
  cat("steps in ordinary solves (<=10): mean", mean(it[ok, "steps"]), " n", sum(ok), "\n")
  cat("a sample of ordinary |g| seqs:\n")
  for (s in head(which(ok), 8)) print(signif(segs[[s]], 3))
}
