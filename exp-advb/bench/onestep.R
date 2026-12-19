# ELBO（或 Laplace）擬合之後，往 MLE 走一步 Newton（Westling & McCormick 2019 的一步修正）
# 步用的是解的 MML 引擎（每個單位各自的 Halton 節點）的梯度與 Hessian。和「同一個 MML 引擎直接擬合」比
# 用法：Rscript bench/onestep.R <lumos library> <N> <每維題數> <K>
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
n <- as.integer(a[2])
per <- as.integer(a[3])
K <- as.integer(a[4])
d <- 4L
set.seed(20261219)
j <- per * d
dim_of <- rep(seq_len(d), each = per)
y <- matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(runif(j, 0.8, 2)), 2, rnorm(j)))), n)
load <- outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k))
load_t <- advb_t(load)
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
})
data <- list(y = advb_t(y))
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
tm <- function(expr) {
  t0 <- proc.time()[[3]]
  v <- expr
  list(v = v, t = proc.time()[[3]] - t0)
}
mml <- advb_engine_cpp(lj, data, d, advb_nodes(d, "iwae", K = K, M = 1L, per_unit = n, kind = "halton"), par0, chunk = 500L)
ref <- tm(advb_optim_cpp(mml, par0))
se <- sqrt(diag(solve(as.matrix(mml$hess(ref$v$par)))))
cat(sprintf("ONESTEP N %d, %d items per dimension, K %d | MML fit: value %.4f, %d evaluations, %.1f s\n", n, per, K, ref$v$value, ref$v$counts[[1]], ref$t))
dist <- function(p) max(abs(advb_pack(p) - advb_pack(ref$v$par)) / se)
step <- function(p) {
  r <- mml$eval(p)
  H <- as.matrix(mml$hess(p))
  list(par = advb_unpack(advb_pack(p) - solve(H, r$g), p), se = sqrt(diag(solve(H))), f = r$f)
}
starts <- list(
  "solved laplace" = function() advb_optim_cpp(advb_engine_cpp(lj, data, d, advb_nodes(d, "laplace"), par0, chunk = 500L), par0)$par,
  "solved elbo M64" = function() advb_optim_cpp(advb_engine_cpp(lj, data, d, advb_nodes(d, "iwae", K = 1L, M = 64L, per_unit = n, kind = "halton"), par0, chunk = 500L), par0)$par,
  "learned elbo M64" = function() suppressWarnings(gen |> advb_setup(embedding = "learned", objective = "iwae", d = d, K = 1L, M = 64L) |> advb_fit(list(y = y), chunk = 500L))$par)
for (nm in names(starts)) {
  s <- tryCatch(tm(starts[[nm]]()), error = \(e) conditionMessage(e))
  if (is.character(s)) {
    cat(sprintf("    %-17s failed: %s\n", nm, substr(s, 1, 120)))
    next
  }
  w <- tm(advb_optim_cpp(mml, s$v))
  cat(sprintf("    %-17s MML fit started from it: %d evaluations, %.1f s, %.4f SE from the MML fit started at zero\n", nm, w$v$counts[[1]], w$t, dist(w$v$par)))
  if (Sys.getenv("WARM_ONLY") == "1") next
  s1 <- tm(step(s$v))
  s2 <- tm(step(s1$v$par))
  s3 <- step(s2$v$par)
  cat(sprintf("    %-17s start %.1f s, %.3f SE from the MML fit | one step (%.1f s): %.4f SE, se max rel diff %.4f | two steps: %.4f SE, se %.4f | three: %.4f SE | total with one step %.1f s\n", nm, s$t, dist(s$v),
    s1$t, dist(s1$v$par), max(abs(s2$v$se / se - 1)), dist(s2$v$par), max(abs(s3$se / se - 1)), dist(s3$par), s$t + s1$t))
}
