# 第二次審查（review2/review_m6.md）找到的缺陷 1、2、3、5、6 的修正
# 用法（在 exp-advb 資料夾）：Rscript tests/check_review2.R <lumos library>
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
msg <- function(expr) tryCatch({
  expr
  "no error"
}, error = conditionMessage)
set.seed(3)
n <- 60L
j <- 8L
lj <- function(par, u, dat) {
  eta <- u * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
y <- matrix(rbinom(n * j, 1, 0.5), n)
data <- list(y = advb_t(y))
par <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)))
nd <- advb_nodes(1L, "mml", points = 9L)
m1 <- msg(advb_engine(lj, data, n, 1L, nd, chunk = 2.5))
m2 <- msg(advb_engine_cpp(lj, data, 1L, nd, par, chunk = 7.5))
ok("a chunk size that is not a whole number is refused (R and C++ engines)", grepl("whole number", m1) && grepl("whole number", m2), m1)
bad <- list(y = advb_t(y[1:50, ]), w = advb_t(matrix(1, n, 1)))
m3 <- msg(advb_engine_cpp(lj, bad, 1L, nd, par))
m4 <- msg(advb_engine(lj, data, 50L, 1L, nd))
ok("data tensors with different numbers of rows, or a wrong n_unit, are refused", grepl("one row per unit", m3) && grepl("one row per unit", m4), m3)
m5 <- msg(advb_check_data(list(k = torch_tensor(c(1L, NA, 3L), dtype = torch_long()))))
ok("an integer NA in an integer tensor is refused", grepl("integer NA", m5), m5)
# 計數大的 Poisson：R 引擎不再誤拒，值和 C++ 相同
ljp <- function(par, u, dat) {
  eta <- par$m + par$s$exp() * u
  (dat$y$unsqueeze(2L) * eta - eta$exp())$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
dp <- list(y = advb_t(matrix(rpois(n * 4L, exp(8 + rnorm(n, 0, 0.5))), n)))
pp <- list(m = advb_t(8), s = advb_t(log(0.5)))
r <- tryCatch(advb_engine(ljp, dp, n, 1L, nd)$eval(pp, grad = FALSE)$f, error = \(e) conditionMessage(e))
cc <- advb_engine_cpp(ljp, dp, 1L, nd, pp)$eval(pp, grad = FALSE)$f
ok("poisson with large counts: the R engine solves it and equals the C++ engine", is.numeric(r) && abs(r - cc) < 1e-8 * abs(cc), paste(format(r, digits = 12), format(cc, digits = 12)))
# 訊息矩陣不是正定：給警告，不給標準誤，擬合結果還在
gen <- nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(j))
  self$b <- nn_parameter(torch_zeros(j))
}, log_joint = function(u, dat) {
  eta <- u * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
})
set.seed(5)
w <- character()
f <- withCallingHandlers(gen |> advb_setup(d = 1L) |> advb_fit(list(y = matrix(rbinom(7L * j, 1, 0.5), 7L)), se = TRUE, maxit = 30L),
  warning = \(x) {
    w <<- c(w, conditionMessage(x))
    invokeRestart("muffleWarning")
  })
ok("7 units: a fit whose information matrix is not positive definite returns estimates, no standard errors, and says so", is.null(f$se) == any(grepl("not positive definite", w)) && is.finite(f$value) && !anyNA(f$se),
  paste(c(sprintf("se given: %s", !is.null(f$se)), w), collapse = " || "))
