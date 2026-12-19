# 平移的 Halton 節點（只存每個單位的平移），以及流程層在 4 維以上自動改用它
# 用法（在 exp-advb 資料夾）：Rscript tests/check_halton.R <有 shift 引數的 lumos 副本的 library>
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "psi", "post", "cpp", "tape", "iwvi", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
mk <- function(n, d, per, seed) {
  set.seed(seed)
  j <- per * d
  dim_of <- rep(seq_len(d), each = per)
  a <- runif(j, 0.8, 1.8)
  b <- rnorm(j)
  list(y = matrix(rbinom(n * j, 1, plogis(sweep(matrix(rnorm(n * d), n)[, dim_of] %*% diag(a), 2, b))), n), load = outer(seq_len(j), seq_len(d), \(i, k) as.numeric(dim_of[i] == k)))
}
gen_of <- function(load) nn_module(initialize = function() {
  self$a <- nn_parameter(torch_zeros(nrow(load)))
  self$b <- nn_parameter(torch_zeros(nrow(load)))
  self$load <- nn_buffer(advb_t(load))
}, log_joint = function(u, dat) {
  eta <- torch_matmul(u, self$load$t()) * self$a$exp() - self$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * u$shape[3L] * log(2 * pi)
})
# a) 引擎：平移的節點，R 對 C++（每塊自己算節點），以及對整份算好的節點
s <- mk(301L, 2L, 5L, 1L)
load_t <- advb_t(s$load)
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
}
data <- list(y = advb_t(s$y))
par <- list(a = advb_t(rnorm(10L, 0, 0.2)), b = advb_t(rnorm(10L)))
for (km in list(c(64L, 1L), c(8L, 4L))) {
  nd <- advb_nodes(2L, "iwae", K = km[1], M = km[2], seed = 3L, per_unit = 301L, kind = "halton")
  r <- advb_engine(lj, data, 301L, 2L, nd, chunk = 100L)$eval(par)
  cc <- advb_engine_cpp(lj, data, 2L, nd, par, chunk = 100L)$eval(par)
  full <- advb_engine_cpp(lj, data, 2L, advb_nodes_at(nd), par, chunk = 100L)$eval(par)
  ok(sprintf("shifted halton nodes, K %d M %d: R engine, C++ with nodes made per chunk, C++ with all nodes stored", km[1], km[2]),
    max(abs(c(r$f, full$f) - cc$f)) < 1e-7 * abs(cc$f) && max(abs(advb_pack(r$g_par) - cc$g)) < 1e-6 && max(abs(full$g - cc$g)) < 1e-9,
    sprintf("values %.8f %.8f %.8f | gradient diff R %.2e, stored %.2e", r$f, cc$f, full$f, max(abs(advb_pack(r$g_par) - cc$g)), max(abs(full$g - cc$g))))
}
ok("what is kept per unit is the shift only", identical(dim(as.array(nd$shift)), c(301L, 2L)) && is.null(nd$z), sprintf("shift %s | base %s", paste(nd$shift$shape, collapse = " x "), paste(nd$base$shape, collapse = " x ")))
# b) 流程層：2 維預設仍是格點
f2 <- gen_of(s$load) |> advb_setup(d = 2L) |> advb_fit(list(y = s$y), se = TRUE, callbacks = list(advb_callback_quad_check()))
ok("2 dimensions: the default is still the grid", identical(f2$records$quad_check$nodes, "grid") && identical(f2$records$quad_check$points, c(9L, 11L)), paste(f2$records$quad_check$points, collapse = " -> "))
# c) 4 維：自動用 halton，自動加節點。和 7 點格點的 MML 比
#    資料是每維 5 題。每維 4 題、N 400 的困難資料上估計值差 0.04 到 0.07 SE、標準誤差 5% 到 13%，少數單位的後驗標準差差到 30%（實驗記錄 TE285），這裡不當成檢查
s4 <- mk(400L, 4L, 5L, 2L)
t0 <- proc.time()[[3]]
f4 <- gen_of(s4$load) |> advb_setup(d = 4L) |> advb_fit(list(y = s4$y), se = TRUE, units = TRUE, callbacks = list(advb_callback_quad_check()))
t1 <- proc.time()[[3]]
g4 <- gen_of(s4$load) |> advb_setup(d = 4L, points = 7L) |> advb_fit(list(y = s4$y), se = TRUE, units = TRUE)
t2 <- proc.time()[[3]]
dd <- max(abs(advb_pack(f4$par) - advb_pack(g4$par)) / g4$se)
q <- f4$records$quad_check
ok("4 dimensions: halton nodes are chosen and the estimates are within 0.1 SE of the 7 point grid", identical(q$nodes, "halton") && dd < 0.1,
  sprintf("max diff %.4f SE | objective %.4f against %.4f | se max rel diff %.4f | %.1f s against %.1f s | backend %s", dd, f4$value, g4$value, max(abs(f4$se / g4$se - 1)), t1 - t0, t2 - t1, f4$backend))
na <- f4$records$nodes_auto
ok("4 dimensions: K is chosen by doubling, and the node check doubles it once more", identical(q$points, c(na$K, 2L * na$K)) && is.finite(q$shift_se) && utils::tail(na$path$shift, 1L) <= 0.05, sprintf("K %d -> %d | shift %.4f SE (whole shift %.4f)", q$points[1], q$points[2], q$shift_se, q$shift_maha))
um <- max(abs(as.array(f4$units$mean) - as.array(g4$units$mean)))
us <- max(abs(as.array(f4$units$sd) / as.array(g4$units$sd) - 1))
us_med <- stats::median(abs(as.array(f4$units$sd) / as.array(g4$units$sd) - 1))
ok("4 dimensions: unit posteriors agree with the grid", um < 0.1 && us_med < 0.02, sprintf("max diff of means %.4f | rel diff of sds: median %.4f, max %.4f", um, us_med, us))
