
# JAX 上限比較：R 端匯出與計時（centre 固定在 p_hat 的動差中心）
out <- Sys.getenv("OUT")
p_hat <- c(0.01101, 0.28265, -1.02365, 0.02304, 0.66002, 0.36236)
model <- model_or_build(tppcm_random, dat, list(), "dbg", bayes = FALSE)
names(p_hat) <- names(model$obj$par)
model$laplace_engine <- "louis"
model$sr_units <- sr_unit_info(model)
model$quad_tape <- quad_tape_choice(model, 10)$tape
t0 <- proc.time()[[3]]
o10 <- adaptive_obj(model, p_hat, 10)
cat(sprintf("build %.2f s\n", proc.time()[[3]] - t0))
o10$moment_centre(p_hat)
cen <- o10$centre()
ev_env <- environment(o10$fn)
write.csv(data.frame(y = dat$y, person = dat$person, item = dat$item), file.path(out, "data.csv"), row.names = FALSE)
write.csv(data.frame(mode = as.vector(cen$mode), h = as.vector(Matrix::diag(cen$h))), file.path(out, "centre.csv"),
  row.names = FALSE)
gh <- gh_rule(10)
write.csv(data.frame(nodes = gh$nodes, weights = gh$weights), file.path(out, "gh.csv"), row.names = FALSE)
# 確認 u_mat 就是 mode + x / sqrt(h)
u_chk <- outer(cen$mode, rep(1, 10)) + outer(1 / sqrt(as.vector(Matrix::diag(cen$h))), gh$nodes)
cat(sprintf("u_mat check: %.2e\n", max(abs(ev_env$u_mat - u_chk))))
res <- list()
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  f <- as.numeric(o10$fn(p))
  g <- as.vector(o10$gr(p))
  st <- ev_env$memo$st
  pl <- o10$env$parList(p)
  h_psi <- st$h[seq_len(ev_env$k), seq_len(ev_env$k)]
  res[[lab]] <- data.frame(point = lab, par = names(p), p = p, fn = f, gr = g, J = st$ev$j,
    logdet = as.numeric(determinant(h_psi)$modulus), k = ev_env$k, o = as.numeric(ev_env$tp_o(st$ev$x)),
    iters = st$iters)
  write.csv(data.frame(log_a = as.vector(pl$log_a), b = as.vector(pl$b)), file.path(out, sprintf("psi_%s.csv", lab)),
    row.names = FALSE)
}
ref <- do.call(rbind, res)
write.csv(ref, file.path(out, "r_ref.csv"), row.names = FALSE)
print(ref, digits = 12)
cat("x layout (nm_other):", ev_env$nm_other, " len:", ev_env$len, "\n")

# 計時：新點（強迫內層求解），每點 fn + gr
o10$fn(p_hat)
fresh <- numeric(5)
iters <- integer(5)
Rprof(file.path(out, "rprof.out"), interval = 0.005)
for (k in 1:5) {
  p <- p_hat + k * 0.01
  t0 <- proc.time()[[3]]
  o10$fn(p)
  o10$gr(p)
  fresh[k] <- proc.time()[[3]] - t0
  iters[k] <- ev_env$memo$st$iters
}
Rprof(NULL)
same <- numeric(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  o10$fn(p_hat + 0.05)
  o10$gr(p_hat + 0.05)
  same[k] <- proc.time()[[3]] - t0
}
fn_only <- numeric(5)
for (k in 1:5) {
  p <- p_hat - k * 0.01
  t0 <- proc.time()[[3]]
  o10$fn(p)
  fn_only[k] <- proc.time()[[3]] - t0
}
cat(sprintf("R fresh fn+gr: median %.3f s (%s), inner iters %s\n", median(fresh), paste(round(fresh, 3), collapse = " "),
  paste(iters, collapse = " ")))
cat(sprintf("R same-point fn+gr: median %.3f s (%s)\n", median(same), paste(round(same, 3), collapse = " ")))
cat(sprintf("R fresh fn only: median %.3f s (%s)\n", median(fn_only), paste(round(fn_only, 3), collapse = " ")))
sp <- summaryRprof(file.path(out, "rprof.out"))$by.total
print(head(sp[, c("total.time", "total.pct", "self.time")], 25))
write.csv(data.frame(kind = rep(c("fresh", "same", "fn_only"), each = 5), sec = c(fresh, same, fn_only)),
  file.path(out, "r_times.csv"), row.names = FALSE)
