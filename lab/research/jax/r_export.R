# 共用格點 + 相同列合併（options(jaba.louis_shared = Q)）：正確性與時間
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
n_person <- as.integer(Sys.getenv("NP", "400"))
n_item <- as.integer(Sys.getenv("NI", "10"))
mode_run <- Sys.getenv("MODE", "check")
set.seed(2026)
n_step <- 3
log_a0 <- matrix(rnorm(n_item * n_step, 0, 0.3), n_item, n_step)
b0 <- matrix(rnorm(n_item * n_step, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, n_step)
theta0 <- rnorm(n_person)
person <- rep(seq_len(n_person), times = n_item)
item <- rep(seq_len(n_item), each = n_person)
y <- integer(length(person))
for (r in seq_along(y)) {
  eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
  logit <- c(0, cumsum(eta))
  y[r] <- sample.int(n_step + 1, 1, prob = exp(logit - max(logit)))
}
dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
tppcm_random <- jaba_model({
  mu_a ~ normal(0, 1)
  sigma_a ~ half_normal(1)
  mu_b ~ normal(0, 3, dim = 3)
  sigma_b ~ half_normal(2)
  log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
  b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
  theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
  y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
})
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}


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
