# 流程層一條線走完：擬合、標準誤、求積檢查、每個單位的後驗。有 ψ 層，C++ 與 R 兩個後端
# 用法：Rscript tests/check_flow_full.R <有 lumos 副本的 library>
.libPaths(c(commandArgs(TRUE)[1], .libPaths()))
for (f in c("engine", "psi", "cpp", "post", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
n <- 300L
j <- 12L
set.seed(1)
dim_of <- rep(1:2, each = 6)
a <- runif(j, 0.8, 2)
b <- rnorm(j, 0.3, 0.8)
th <- matrix(rnorm(n * 2), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th[, dim_of] %*% diag(a), 2, b))), n)
load <- outer(seq_len(j), 1:2, \(i, k) as.numeric(dim_of[i] == k))
f64 <- torch_float64()

# 寫模式的人只寫這一段
twopl_psi <- nn_module(
  "twopl_psi",
  initialize = function(n_item, load) {
    self$a <- nn_parameter(torch_ones(n_item, dtype = f64))
    self$mu <- nn_parameter(torch_zeros(1, dtype = f64))
    self$ls <- nn_parameter(torch_zeros(1, dtype = f64))
    self$b <- nn_parameter(torch_zeros(n_item, dtype = f64))
    self$load <- nn_buffer(torch_tensor(load, dtype = f64)$clone())
  },
  log_joint = function(u, batch) {
    eta <- torch_matmul(u, self$load$t()) * self$a - self$b
    (batch$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  },
  log_prior = function() (-0.5 * ((self$b - self$mu) / self$ls$exp())$pow(2) - self$ls - 0.5 * log(2 * pi))$sum()
)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
run <- function(be) {
  t0 <- proc.time()[[3]]
  f <- twopl_psi |>
    advb_setup(embedding = "solved", objective = "mml", d = 2L, points = 9L, psi = "b", backend = be) |>
    advb_set_hparams(n_item = j, load = load) |>
    advb_fit(data = list(y = y), chunk = 150L, se = TRUE, units = TRUE, callbacks = list(advb_callback_quad_check(extra = 4L)))
  f$time <- proc.time()[[3]] - t0
  f
}
fc <- run("cpp")
fr <- run("r")
ok("1 the C++ backend was used and converged", fc$backend == "cpp" && fc$convergence == 0L, sprintf("obj %.4f | %.1f s for fit, SE, check and unit posteriors", fc$value, fc$time))
ord <- c("a", "mu", "ls", "b")
dp <- max(abs(advb_pack(fc$par[ord]) - advb_pack(fr$par[ord])) / fr$se)
ok("2 the R backend gives the same estimates (within 0.01 SE)", fr$backend == "r" && dp < 0.01,
  sprintf("obj %.4f | max diff %.5f SE | max rel SE diff %.4f | %.1f s", fr$value, dp, max(abs(fc$se / fr$se - 1)), fr$time))
q <- fc$records$quad_check
ok("3 quadrature check ran with the psi layer", !is.null(q) && q$shift_se < 0.1, sprintf("9 to 13 points: max |shift| %.4f SE (R backend %.4f)", q$shift_se, fr$records$quad_check$shift_se))
ok("4 unit posteriors agree between backends", max(abs(as.matrix(fc$units$mean) - as.matrix(fr$units$mean))) < 1e-3 && max(abs(as.matrix(fc$units$sd) - as.matrix(fr$units$sd))) < 1e-3,
  sprintf("max diff mean %.2e, sd %.2e", max(abs(as.matrix(fc$units$mean) - as.matrix(fr$units$mean))), max(abs(as.matrix(fc$units$sd) - as.matrix(fr$units$sd)))))
ok("5 estimates are written back to the module", max(abs(as.numeric(fc$module$b) - as.numeric(fc$par$b))) < 1e-12)
cat("names of se:", paste(unique(names(fc$se)), collapse = " "), "| mu", round(as.numeric(fc$par$mu), 3), "se", round(fc$se[["mu"]], 3), "\n")

# 目標函數家族經流程層：C++ 與 R 後端要相同
fam <- function(be, emb, obj, ...) twopl_psi |>
  advb_setup(embedding = emb, objective = obj, d = 2L, backend = be, ...) |>
  advb_set_hparams(n_item = j, load = load) |>
  advb_fit(data = list(y = y), chunk = 150L)
for (cs in list(list("solved", "elbo", points = 7L), list("solved", "iwae", K = 16L, M = 8L), list("learned", "elbo", points = 7L))) {
  t0 <- proc.time()[[3]]
  c1 <- do.call(fam, c(list("cpp"), cs))
  t_c <- proc.time()[[3]] - t0
  t0 <- proc.time()[[3]]
  r1 <- do.call(fam, c(list("r"), cs))
  t_r <- proc.time()[[3]] - t0
  ok(sprintf("6 %s %s through the flow layer: C++ equals R", cs[[1]], cs[[2]]), c1$backend == "cpp" && abs(c1$value - r1$value) < 1e-3 && c1$convergence == 0L,
    sprintf("obj %.4f vs %.4f | conv %d, %d | C++ %.1f s, R %.1f s", c1$value, r1$value, c1$convergence, r1$convergence, t_c, t_r))
}
