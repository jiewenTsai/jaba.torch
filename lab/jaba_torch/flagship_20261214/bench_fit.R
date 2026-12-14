# TE85：完整擬合的時間與分佈（型 b，N = 300）。用法：Rscript bench_fit.R <jit TRUE|FALSE>
a <- commandArgs(TRUE); jit <- as.logical(a[1])
commandArgs <- function(...) c("b", "ml", "300")
src <- readLines("flagship.R"); eval(parse(text = src[seq_len(grep("^cat\\(sprintf\\(\"== type", src) - 1L)]))
options(jaba.torch.jit = jit)
out <- sprintf("rprof_fit_%s.out", jit)
Rprof(out, interval = 0.02)
t0 <- proc.time()[3]; f <- m |> fit(dat, method = "ml"); tt_ <- proc.time()[3] - t0
Rprof(NULL)
s <- summaryRprof(out)$by.total
keys <- c("outer_qn", "outer_fd_hessian", "scaled_hessian", "find_mode", "eval_louis_fn", "compute_fg", "eval_joint", "refresh_centers")
pct <- sapply(keys, \(k) { kk <- paste0("\"", k, "\""); if (kk %in% rownames(s)) s[kk, "total.pct"] else NA })
cat(sprintf("jit %s: fit %.1f s, conv %d, logLik %.6f\n", jit, tt_, f$convergence, as.numeric(logLik(f))))
print(round(pct, 1))
