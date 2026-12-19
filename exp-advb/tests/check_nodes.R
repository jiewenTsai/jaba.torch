# 每個單位各自的節點：R 引擎對 C++ 引擎（值、梯度），以及「每個單位都給同一組節點」要等於共用節點
# 用法（在 exp-advb 資料夾）：Rscript tests/check_nodes.R <有收 [N, d, Q] 節點的 lumos 副本的 library>
a <- commandArgs(TRUE)
.libPaths(c(if (length(a)) a[1] else Sys.getenv("ADVB_LIB"), .libPaths()))
for (f in c("engine", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
set.seed(7)
n <- 301L
d <- 2L
j <- 10L
load_t <- advb_t(outer(seq_len(j), seq_len(d), \(i, k) as.numeric(rep(1:2, each = 5)[i] == k)))
lj <- function(par, u, dat) {
  eta <- torch_matmul(u, load_t$t()) * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * d * log(2 * pi)
}
data <- list(y = advb_t(matrix(rbinom(n * j, 1, 0.5), n)))
par <- list(a = advb_t(rnorm(j, 0, 0.2)), b = advb_t(rnorm(j)))
for (kind in c("rnorm", "halton")) for (km in list(c(8L, 4L), c(1L, 16L))) {
  nd <- advb_nodes(d, "iwae", K = km[1], M = km[2], seed = 3L, per_unit = n, kind = kind)
  r <- advb_engine(lj, data, n, d, nd, chunk = 100L)$eval(par)
  cc <- advb_engine_cpp(lj, data, d, nd, par, chunk = 100L)$eval(par)
  ok(sprintf("per-unit %s nodes, K %d M %d: R engine equals C++ engine", kind, km[1], km[2]), abs(r$f - cc$f) < 1e-7 * abs(r$f) && max(abs(advb_pack(r$g_par) - cc$g)) < 1e-6,
    sprintf("values %.8f %.8f | max gradient diff %.2e", r$f, cc$f, max(abs(advb_pack(r$g_par) - cc$g))))
}
# 每個單位都放同一組節點 = 共用節點
sh <- advb_nodes(d, "iwae", K = 8L, M = 4L, seed = 5L)
pu <- sh
pu$z <- sh$z$unsqueeze(1L)$expand(c(n, -1L, -1L, -1L))$contiguous()
pu$logw <- sh$logw$unsqueeze(1L)$expand(c(n, -1L, -1L))$contiguous()
pu$per_unit <- TRUE
v <- c(advb_engine_cpp(lj, data, d, sh, par, chunk = 100L)$eval(par, grad = FALSE)$f, advb_engine_cpp(lj, data, d, pu, par, chunk = 100L)$eval(par, grad = FALSE)$f,
  advb_engine(lj, data, n, d, pu, chunk = 100L)$eval(par, grad = FALSE)$f)
ok("the same node set given to every unit equals shared nodes (C++ and R)", max(abs(v - v[1])) < 1e-8 * abs(v[1]), sprintf("%.8f %.8f %.8f", v[1], v[2], v[3]))
# Halton 的節點：每一維的邊際是均勻的（轉成常態後平均接近 0、變異數接近 1）
h <- as.array(advb_nodes_at(advb_nodes(3L, "iwae", K = 64L, M = 1L, seed = 1L, per_unit = 50L, kind = "halton"))$z)
ok("halton nodes: marginal mean near 0 and variance near 1 in every dimension", max(abs(apply(h, 4, mean))) < 0.02 && max(abs(apply(h, 4, var) - 1)) < 0.05,
  sprintf("means %s | variances %s", paste(round(apply(h, 4, mean), 4), collapse = " "), paste(round(apply(h, 4, var), 4), collapse = " ")))
