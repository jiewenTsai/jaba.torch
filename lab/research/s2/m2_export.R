# reference values from jaba's own louis engine (RTMB) for the second/third model, same protocol as
# research/jax/r_export.R: centre fixed at the moment centre at p_hat, 10 nodes, p0 = p_hat, p1 = p_hat + 0.05
Sys.setenv(JABA_SRC = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/m2_head.R")
out <- file.path("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2", if (m2_kind == "2pl") "m2" else "m3")
model <- jaba(model_def, dat)
p_hat <- unname(p_true)
names(p_hat) <- names(model$obj$par)
model$laplace_engine <- "louis"
model$sr_units <- sr_unit_info(model)
model$quad_tape <- quad_tape_choice(model, 10)$tape
o10 <- adaptive_obj(model, p_hat, 10)
o10$moment_centre(p_hat)
cen <- o10$centre()
ev_env <- environment(o10$fn)
write.csv(data.frame(y = dat$y, person = dat$person, item = dat$item), file.path(out, "data.csv"), row.names = FALSE)
write.csv(data.frame(mode = as.vector(cen$mode), h = as.vector(Matrix::diag(cen$h))), file.path(out, "centre.csv"),
  row.names = FALSE)
gh <- gh_rule(10)
write.csv(data.frame(nodes = gh$nodes, weights = gh$weights), file.path(out, "gh.csv"), row.names = FALSE)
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
    logdet = as.numeric(determinant(h_psi)$modulus), k = ev_env$k, iters = st$iters)
  psi_df <- as.data.frame(lapply(setNames(model$layers$random, model$layers$random), \(v) as.vector(pl[[v]])))
  write.csv(psi_df, file.path(out, sprintf("psi_%s.csv", lab)), row.names = FALSE)
}
ref <- do.call(rbind, res)
write.csv(ref, file.path(out, "r_ref.csv"), row.names = FALSE)
print(ref, digits = 12)
o10$fn(p_hat)
fresh <- numeric(5)
for (k in 1:5) {
  p <- p_hat + k * 0.01
  t0 <- proc.time()[[3]]
  o10$fn(p)
  o10$gr(p)
  fresh[k] <- proc.time()[[3]] - t0
}
cat(sprintf("R (jaba louis, RTMB) fresh fn+gr: median %.3f s (%s)\n", median(fresh),
  paste(round(fresh, 3), collapse = " ")))
write.csv(data.frame(kind = "fresh", sec = fresh), file.path(out, "r_times.csv"), row.names = FALSE)
