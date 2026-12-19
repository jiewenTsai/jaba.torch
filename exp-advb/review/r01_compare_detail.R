# per-parameter comparison of stored bench outputs (read-only)
for (n in c(500, 2000)) for (mod in c("a", "b")) {
  r <- readRDS(sprintf("out/ref_%s_N%s.rds", mod, n)); w <- readRDS(sprintf("out/new_%s_N%s_t1.rds", mod, n))
  th <- unlist(lapply(w$par[w$th], as.numeric)); rp <- as.numeric(r$par)
  nm <- unlist(lapply(w$th, \(k) rep(k, length(w$par[[k]]))))
  d <- data.frame(new_name = nm, ref_name = names(r$par), new = th, ref = rp, se_new = w$se_th, se_ref = r$se, diff_se = (th - rp) / r$se, se_ratio = w$se_th / r$se)
  cat("==", mod, n, "\n"); print(d[abs(d$diff_se) > 0.001 | abs(d$se_ratio - 1) > 0.001, ], digits = 5)
  i <- which(nm == "R")
  cat(sprintf("R: new %.5f, ref %.5f, ref/new %.4f | 2*new vs ref in ref SE: %.5f | others max diff %.5f SE, max rel SE diff %.5f\n", th[i], rp[i], rp[i] / th[i], (2 * th[i] - rp[i]) / r$se[i],
    max(abs(th[-i] - rp[-i]) / r$se[-i]), max(abs(w$se_th[-i] / r$se[-i] - 1))))
  cat("ref par_psi is NULL:", is.null(r$par_psi), "| ref evaluations:", paste(names(r$evaluations), r$evaluations, collapse = " "), "\n")
}
