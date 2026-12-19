# 對抗審查 M3、M5 的修正：每個單位的值、三明治、多峰檢查、ψ 層標準誤的防呆
# 用法（在 exp-advb 資料夾）：Rscript tests/check_m35.R <lumos library>
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
set.seed(11)
n <- 400L
j <- 8L
lj <- function(par, u, dat) {
  eta <- u * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(outer(rnorm(n), rnorm(j), "-"))), n)))
par <- list(a = advb_t(rnorm(j, 0, 0.2)), b = advb_t(rnorm(j, 0, 0.5)))
for (obj in c("mml", "laplace")) {
  eng <- advb_engine(lj, data, n, 1L, advb_nodes(1L, obj, points = 9L), chunk = 150L)
  r <- eng$eval(par)
  v <- eng$unit_values(par)
  s <- advb_sandwich(eng, par, eng$hess(par))
  ok(sprintf("%s: unit values sum to the objective, their differenced gradients sum to the gradient", obj), abs(sum(v) - r$f) < 1e-8 * abs(r$f) && max(abs(s$g_sum - advb_pack(r$g_par))) < 1e-5,
    sprintf("sum %.8f objective %.8f | max gradient diff %.2e", sum(v), r$f, max(abs(s$g_sum - advb_pack(r$g_par)))))
}
# 多峰：y ~ N(u^2 + s u, 0.5^2)，每個單位兩個峰（審查 r03b_modes.R 的 E 段）
ljb <- function(par, u, dat) -2 * (dat$y - u[, , 1L]$pow(2) - par$s * u[, , 1L])$pow(2) - 0.5 * u[, , 1L]$pow(2) - log(2 * pi) - log(0.5)
ctx <- new.env()
ctx$lj <- ljb
ctx$spec <- list(embedding = "solved", d = 1L)
ctx$fit <- list(par = list(s = advb_t(0.1)))
ctx$n_unit <- 50L
ctx$data <- list(y = advb_t(matrix(runif(50, 1, 3), 50L)))
ctx$records <- list()
advb_callback_mode_check()$hooks$on_fit_end(ctx)
mc <- ctx$records$mode_check
ok("mode check: two modes per unit are found", mc$n_flag == 50L, sprintf("flagged %d of 50 | max mass ratio %.3f | failed %d", mc$n_flag, mc$max_ratio, mc$n_fail))
ctx$lj <- lj
ctx$fit <- list(par = par)
ctx$n_unit <- n
ctx$data <- data
advb_callback_mode_check()$hooks$on_fit_end(ctx)
mc <- ctx$records$mode_check
ok("mode check: a log-concave model is not flagged", mc$n_flag == 0L && mc$n_fail == 0L, sprintf("flagged %d of %d | failed %d", mc$n_flag, n, mc$n_fail))
# ψ 層標準誤的防呆
e <- tryCatch(advb_psi_se(list(eval = function(p) stop("not reached")), par, c("b"), "a"), error = conditionMessage)
e2 <- tryCatch(advb_psi_se(list(eval = function(p) stop("not reached")), list(a = par$a, b = par$b, c = par$b), c("c", "a"), "b"), error = conditionMessage)
ok("psi se: outer names in another order are refused", grepl("in that order", e2), e2)
# 流程層：Laplace 目標給三明治，求積檢查多一個數字
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
}, log_joint = function(u, dat) {
  eta <- u * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
})
f1 <- gen |> advb_setup(objective = "laplace", d = 1L) |> advb_fit(data, se = TRUE)
ok("flow: a laplace objective gets sandwich standard errors", identical(f1$records$se_kind, "sandwich") && all(is.finite(f1$se)), sprintf("backend %s | first se %.4f", f1$backend, f1$se[1]))
f2 <- gen |> advb_setup(objective = "mml", d = 1L, points = 5L) |> advb_fit(data, se = TRUE, callbacks = list(advb_callback_quad_check(), advb_callback_mode_check()))
q <- f2$records$quad_check
ok("flow: the quadrature check also reports the length of the whole shift, not smaller than the largest element", q$shift_maha >= q$shift_se - 1e-12 && f2$records$mode_check$n_flag == 0L,
  sprintf("largest element %.5f SE | whole shift %.5f", q$shift_se, q$shift_maha))
