# ψ 層的標準誤不用差分：整個 Laplace 目標全程帶圖，Hessian 用自動微分（四階）
# 做法和每個單位的眾數相同：ψ 在收斂點上再走 k 步帶圖的 Newton，之後 obj = g(θ, ψ_k) + ½ log|H(θ, ψ_k)| 整個留在圖裡，對 θ 微分兩次
# 每個單位的眾數走 3 步帶圖的 Newton（前 7 階導數正確）。資料一次全部進圖，不分塊
# 用法：Rscript bench/ad4.R <lumos library> <N> <題數> <ψ 的帶圖 Newton 步數>
a <- commandArgs(TRUE)
.libPaths(c(a[1], .libPaths()))
for (f in c("engine", "psi", "post", "cpp")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
n <- as.integer(a[2])
j <- as.integer(a[3])
k_psi <- as.integer(a[4])
rss <- function(key = "VmHWM") as.numeric(sub("\\D+(\\d+).*", "\\1", grep(key, readLines("/proc/self/status"), value = TRUE))) / 1024^2
set.seed(31)
lj <- function(par, u, dat) {
  eta <- u * par$a$exp() - par$b
  (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$lb$exp())$pow(2) - par$lb - 0.5 * log(2 * pi))$sum()
data <- list(y = advb_t(matrix(rbinom(n * j, 1, plogis(outer(rnorm(n), rnorm(j, 0, 0.8), "-"))), n)))
par0 <- list(a = advb_t(rep(0, j)), b = advb_t(rep(0, j)), mu = advb_t(0), lb = advb_t(0))
psi <- "b"
th <- c("a", "mu", "lb")
nodes <- advb_nodes(1L, "mml", points = 9L)
# 擬合與差分的標準誤（C++ 引擎，對照）
eng <- advb_engine_cpp(lj, data, 1L, nodes, par0, psi = psi, chunk = n, prior = prior)
fit <- advb_optim_cpp(eng, par0)
t0 <- proc.time()[[3]]
s_c <- advb_psi_se(eng, fit$par, th, psi, side = "central")
t_c <- proc.time()[[3]] - t0
t0 <- proc.time()[[3]]
s_f <- advb_psi_se(eng, fit$par, th, psi, side = "forward")
t_f <- proc.time()[[3]] - t0
m0 <- rss()
# 全程帶圖
par <- s_c$par
like <- par[th]
obj_of <- function(x) {
  p <- par
  at <- 0L
  for (nm in th) {
    k <- like[[nm]]$numel()
    p[[nm]] <- x$narrow(1L, at + 1L, k)$reshape(like[[nm]]$shape)
    at <- at + k
  }
  g_of <- function(ps) {
    pp <- p
    pp[[psi]] <- ps
    advb_chunk(lj, pp, advb_solve(lj, pp, torch_zeros(c(n, 1L), dtype = advb_dt), data, k = 3L), data, nodes) + prior(pp)
  }
  gH <- function(ps) {
    g <- advb_grad(g_of(ps), list(ps), graph = TRUE)[[1L]]
    list(g = g, H = torch_stack(lapply(seq_len(g$shape[1L]), \(i) advb_grad(g[i], list(ps), graph = TRUE)[[1L]])))
  }
  ps <- par[[psi]]$detach()$clone()$requires_grad_(TRUE)
  for (i in seq_len(k_psi)) {
    s <- gH(ps)
    ps <- ps - linalg_solve(s$H, s$g$unsqueeze(2L))$squeeze(2L)
  }
  s <- gH(ps)
  g_of(ps) + linalg_cholesky(0.5 * (s$H + s$H$t()))$diag()$log()$sum() - 0.5 * ps$shape[1L] * log(2 * pi)
}
t0 <- proc.time()[[3]]
x <- advb_t(advb_pack(like))$requires_grad_(TRUE)
res <- with_enable_grad({
  f <- obj_of(x)
  g <- advb_grad(f, list(x), graph = TRUE)[[1L]]
  H <- torch_stack(lapply(seq_len(g$shape[1L]), \(i) advb_grad(g[i], list(x))[[1L]]))
  list(f = as.numeric(f$item()), g = as.numeric(g$detach()), H = as.matrix(H))
})
t_ad <- proc.time()[[3]] - t0
se_ad <- sqrt(diag(solve(0.5 * (res$H + t(res$H)))))
cat(sprintf("AD4 N %d, %d items, %d outer parameters, %d psi, %d graph Newton steps for psi\n", n, j, length(se_ad), j, k_psi))
cat(sprintf("    objective: graph %.6f, layer %.6f | gradient at the fit: max %.1e\n", res$f, eng$eval(par, grad = FALSE)$f, max(abs(res$g))))
cat(sprintf("    time: central differences %.1f s, forward %.1f s, automatic differentiation %.1f s (R engine, one chunk)\n", t_c, t_f, t_ad))
cat(sprintf("    peak memory: before %.2f GB, after automatic differentiation %.2f GB\n", m0, rss()))
cat(sprintf("    se max rel diff to automatic differentiation: central %.2e, forward %.2e | asymmetry of the AD Hessian %.1e\n", max(abs(s_c$se_th / se_ad - 1)), max(abs(s_f$se_th / se_ad - 1)),
  max(abs(res$H - t(res$H))) / max(abs(res$H))))
