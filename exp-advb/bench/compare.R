# 新引擎對現有新架構：目標值、估計值（未受限尺度）、標準誤。用法：Rscript bench/compare.R <輸出資料夾> <N...>
args <- commandArgs(TRUE)
for (n in args[-1]) for (mod in c("rasch", "twopl", "grm", "a", "b")) {
  fr <- file.path(args[1], sprintf("ref_%s_N%s.rds", mod, n))
  fn <- file.path(args[1], sprintf("new_%s_N%s_t1.rds", mod, n))
  if (!file.exists(fr) || !file.exists(fn)) {
    cat(sprintf("%-5s N %s | missing %s\n", mod, n, paste(c("ref", "new")[!file.exists(c(fr, fn))], collapse = " ")))
    next
  }
  r <- readRDS(fr)
  w <- readRDS(fn)
  # 手寫版的相關是 r = tanh(R)，jaba.torch 是 r = tanh(R_cpc / 2)：換到 jaba.torch 的尺度再比（估計值與標準誤都乘 2）。對抗審查 C5
  sc <- unlist(lapply(w$th, \(nm) rep(if (nm == "R") 2 else 1, length(w$par[[nm]]))))
  th <- unlist(lapply(w$par[w$th], as.numeric)) * sc
  w$se_th <- w$se_th * sc
  ps <- unlist(lapply(w$par[w$psi], as.numeric))
  rp <- as.numeric(r$par)
  rs <- as.numeric(unlist(r$par_psi))
  same <- length(rp) == length(th)
  d_th <- if (same) max(abs(th - rp) / r$se) else NA
  d_se <- if (same) max(abs(w$se_th / r$se - 1)) else NA
  d_ps <- if (length(rs) == length(ps)) max(abs(ps - rs) / w$se_psi) else NA
  cat(sprintf("%-5s N %s | objective new %.4f, ref %.4f, diff %.4f | outer: max |diff| %.4f SE, max rel SE diff %.4f | psi: max |diff| %.4f SE%s | fit time new %.1f s, ref %.1f s\n",
    mod, n, w$value, r$nll, w$value - r$nll, d_th, d_se, d_ps, if (!same) sprintf(" | lengths %d vs %d", length(th), length(rp)) else "", w$t_fit, r$t_fit))
}
