# IS-Laplace 對純 Laplace：在 Laplace 會有偏的短測驗上比較偏誤、時間、峰值記憶體（exp/iwae，2026-12-14，TE79）
#
# 用法：Rscript is_laplace_bias.R <case> <method> <K> <seed> <dataseed> [diag]
#   case   : rasch5（5 題二元、θ ~ N(0, σ²)，σ = 2：變異成分，Kuk 1999 的情境）
#            twopl5（5 題二元 2PL，a 約 1.5–2.5，θ ~ N(0, 1)）
#   method : exact（61 點 GH，寫出參照檔）| laplace | is
#   K      : IS 的樣本數（laplace、exact 時忽略）
#   seed   : 固定 ε 的種子；dataseed：資料的種子
# 輸出：一列 CSV 到 stdout。峰值記憶體由外部的 /usr/bin/time -v 量。
#
# 內層：每人 Newton（no_grad）找眾數，再做「一步可微 Newton」：
#   z* = z_d − g(z_d)/h(z_d)，收斂時對 φ 的導數等於隱函數定理的導數，計算圖只存一步。

suppressMessages(library(torch))
torch_set_num_threads(2L)
dt <- torch_float64()
args <- commandArgs(TRUE)
case <- args[1]; method <- args[2]; Kmc <- as.integer(args[3])
seed <- as.integer(args[4]); dseed <- as.integer(args[5])
diag <- length(args) >= 6 && args[6] == "1"   # 1 = 另算 k̂（會拉高峰值記憶體，量記憶體時關掉）
here <- "."

# ---- 資料 ----
N <- 2000L; J <- 5L
set.seed(1000 + dseed)
if (case == "rasch5") {
  b_true <- seq(-1, 1, length.out = J); s_true <- 2
  th <- rnorm(N, 0, s_true); a_true <- rep(1, J)
} else {
  b_true <- seq(-1, 1, length.out = J); a_true <- seq(1.5, 2.5, length.out = J)
  th <- rnorm(N); s_true <- 1
}
Y <- matrix(rbinom(N * J, 1, plogis(outer(th, a_true) - matrix(b_true, N, J, byrow = TRUE))), N, J)
y_t <- torch_tensor(Y, dtype = dt)

# ---- 參數：rasch5 = (b, log σ)；twopl5 = (log a, b) ----
new_phi <- function() {
  if (case == "rasch5") list(b = torch_zeros(J, dtype = dt, requires_grad = TRUE),
                             ls = torch_zeros(1, dtype = dt, requires_grad = TRUE))
  else list(la = torch_zeros(J, dtype = dt, requires_grad = TRUE),
            b = torch_zeros(J, dtype = dt, requires_grad = TRUE))
}
a_of <- function(phi) if (case == "rasch5") torch_ones(J, dtype = dt) else torch_exp(phi$la)
s_of <- function(phi) if (case == "rasch5") torch_exp(phi$ls) else torch_ones(1, dtype = dt)

# z: [N, S] → log p(y_i | z) + log N(z; 0, σ²)，形狀 [N, S]
log_joint <- function(phi, z) {
  eta <- z$unsqueeze(3) * a_of(phi)$view(c(1, 1, J)) - phi$b$view(c(1, 1, J))   # [N,S,J]
  ll  <- (y_t$unsqueeze(2) * eta - nnf_softplus(eta))$sum(3)
  s <- s_of(phi)
  ll - 0.5 * (z / s)^2 - torch_log(s) - 0.5 * log(2 * pi)
}

# 每人眾數與曲率（一步可微 Newton）
mode_curv <- function(phi, iters = 30L) {
  z <- torch_zeros(N, 1, dtype = dt)
  gh_fun <- function(phi, z) {
    z <- z$detach()$requires_grad_(TRUE)
    lj <- log_joint(phi, z)
    g <- autograd_grad(lj$sum(), z, create_graph = TRUE)[[1]]
    h <- autograd_grad(g$sum(), z, create_graph = TRUE)[[1]]
    list(g = g, h = h)
  }
  phi_d <- lapply(phi, \(p) p$detach())
  for (i in seq_len(iters)) {
    o <- gh_fun(phi_d, z)
    step <- (o$g / o$h)$detach()
    z <- (z - step)$detach()
    if (as.numeric(step$abs()$max()) < 1e-10) break
  }
  o <- gh_fun(phi, z)                    # 對 φ 可微
  zs <- z - o$g / o$h                    # 一步可微 Newton
  o2 <- gh_fun(phi, zs$detach())         # 曲率在眾數（對 φ 可微）
  list(mu = zs, h = o2$h)
}

# ---- 目標函數 ----
gauss_hermite <- function(n) {
  T <- matrix(0, n, n); b <- sqrt(seq_len(n - 1))
  T[cbind(1:(n - 1), 2:n)] <- b; T[cbind(2:n, 1:(n - 1))] <- b
  e <- eigen(T, symmetric = TRUE); list(x = e$values, w = e$vectors[1, ]^2)
}
exact_ll <- function(phi) {               # 61 點 GH，θ = σ x
  gh <- gauss_hermite(61)
  x <- torch_tensor(matrix(gh$x, N, 61, byrow = TRUE), dtype = dt)
  z <- x * s_of(phi)
  lp <- log_joint(phi, z) + 0.5 * (z / s_of(phi))^2 + torch_log(s_of(phi)) + 0.5 * log(2 * pi)  # 只留條件 log-lik
  torch_sum(torch_logsumexp(lp + torch_tensor(log(gh$w), dtype = dt), 2))
}
laplace_ll <- function(phi) {
  q <- mode_curv(phi)
  torch_sum(log_joint(phi, q$mu) + 0.5 * log(2 * pi) - 0.5 * torch_log(-q$h))
}
make_is <- function(K, seed) {
  torch_manual_seed(seed); eps <- torch_randn(N, K, dtype = dt)
  list(eps = eps, f = function(phi, per_unit = FALSE) {
    q <- mode_curv(phi); sg <- torch_sqrt(-1 / q$h)
    z <- q$mu + sg * eps
    lw <- log_joint(phi, z) - (-0.5 * eps^2 - 0.5 * log(2 * pi) - torch_log(sg))
    if (per_unit) return(lw)
    torch_sum(torch_logsumexp(lw, 2) - log(K))
  })
}

fit <- function(phi, f) {
  opt <- optim_lbfgs(phi, lr = 1, max_iter = 500, line_search_fn = "strong_wolfe",
                     tolerance_grad = 1e-8, tolerance_change = 1e-12)
  n <- 0L; t0 <- proc.time()[3]
  opt$step(function() { opt$zero_grad(); l <- -f(phi); l$backward(); n <<- n + 1L; l })
  list(sec = unname(proc.time()[3] - t0), evals = n)
}
vals <- function(phi) c(a = as.numeric(a_of(phi)), b = as.numeric(phi$b), s = as.numeric(s_of(phi)))

ref_file <- file.path(here, sprintf("ref_%s_d%d.rds", case, dseed))
phi <- new_phi()
if (method == "exact") {
  r <- fit(phi, exact_ll); v <- vals(phi); obj <- as.numeric(exact_ll(phi))
  saveRDS(list(v = v, ll = obj), ref_file)
  ref <- list(v = v, ll = obj)
} else {
  ref <- readRDS(ref_file)
  f <- if (method == "laplace") laplace_ll else make_is(Kmc, seed)$f
  r <- fit(phi, f); v <- vals(phi); obj <- as.numeric(f(phi)$detach())
}
ll_hat <- as.numeric(with_no_grad(exact_ll(phi)))

# k̂：在 φ̂ 用 1000 個 Laplace 提議樣本，逐人算 Pareto k
khat_mean <- NA; khat_gt07 <- NA
if (diag && method != "exact" && requireNamespace("loo", quietly = TRUE)) {
  lw <- as.matrix(make_is(1000L, 999L)$f(phi, per_unit = TRUE)$detach())
  k <- suppressWarnings(loo::pareto_k_values(loo::psis(t(lw), r_eff = 1)))
  khat_mean <- mean(k); khat_gt07 <- mean(k > 0.7)
}

d <- v - ref$v
cat(sprintf("%s,%s,%d,%d,%d,%.2f,%d,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f,%.3f,%.4f\n",
  case, method, ifelse(method == "is", Kmc, 0L), seed, dseed, r$sec, r$evals,
  obj, ll_hat, ref$ll - ll_hat,
  v[["s"]] - ref$v[["s"]], max(abs(d[grep("^a", names(d))])), max(abs(d[grep("^b", names(d))])),
  khat_mean, khat_gt07))
