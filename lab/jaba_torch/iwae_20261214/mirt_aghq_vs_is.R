# TE81：多維時 AGHQ（q^d 點）對可微 IS-Laplace（K 點）的精度與成本（exp/iwae，2026-12-14）
#
# 模型：d 維相關 2PL，簡單結構（每維 5 題），θ ~ MVN(0, R)，R 的相關全為 0.5，a 為 1.5–2.5。
# 估 log a、b 與 R（Cholesky 列標準化參數化）。N = 1000。
# 用法：Rscript mirt_aghq_vs_is.R <d> <method> <q_or_K> <seed> <dseed>
#   method: ref（AGHQ，q 點/維，寫參照與 SE）| laplace | aghq | is
# 輸出 CSV 一列：d,method,q_or_K,seed,dseed,sec,evals,nodes,ll_gap,max_z,max_z_a,max_z_b,max_z_r
#   max_z = max |φ̂ − φ̂_ref| / SE_ref；ll_gap = 參照 log-lik 在 φ̂_ref 減在 φ̂
# 內層：每人 d 維 Newton（no_grad）＋一步可微 Newton（同 is_laplace_bias.R）。
# AGHQ 和 IS 都以 Laplace 的眾數與 Cholesky 為中心與尺度：AGHQ 用 GH 節點，IS 用固定 ε（共同隨機數）。

suppressMessages(library(torch))
torch_set_num_threads(2L)
dt <- torch_float64()
args <- commandArgs(TRUE)
D <- as.integer(args[1]); method <- args[2]; qk <- as.integer(args[3])
seed <- as.integer(args[4]); dseed <- as.integer(args[5])

N <- 1000L; per <- 5L; J <- D * per; dim_of <- rep(seq_len(D), each = per)
set.seed(2000 + 10 * D + dseed)
R_true <- matrix(0.5, D, D); diag(R_true) <- 1
a_true <- rep(seq(1.5, 2.5, length.out = per), D); b_true <- rep(seq(-1, 1, length.out = per), D)
th <- matrix(rnorm(N * D), N) %*% chol(R_true)
Y <- matrix(rbinom(N * J, 1, plogis(sweep(th[, dim_of, drop = FALSE] * rep(a_true, each = N), 2, b_true))), N, J)
y_t <- torch_tensor(Y, dtype = dt)
sel <- torch_tensor(outer(seq_len(D), dim_of, `==`) * 1, dtype = dt)   # [D, J]，z %*% sel 取出每題的維度
n_r <- D * (D - 1) / 2

new_phi <- function() list(la = torch_zeros(J, dtype = dt, requires_grad = TRUE),
                           b = torch_zeros(J, dtype = dt, requires_grad = TRUE),
                           r = torch_zeros(n_r, dtype = dt, requires_grad = TRUE))
chol_R <- function(phi) {          # 下三角 L，對角 1，非對角自由，再列標準化 → R = L L^T 的對角為 1
  L <- torch_eye(D, dtype = dt)
  if (n_r > 0) {
    idx <- which(lower.tri(diag(D)), arr.ind = TRUE)
    M <- torch_zeros(D, D, dtype = dt)
    M <- M$index_put(list(torch_tensor(idx[, 1], dtype = torch_long()), torch_tensor(idx[, 2], dtype = torch_long())), phi$r)
    L <- L + M
  }
  L / torch_sqrt((L^2)$sum(2, keepdim = TRUE))
}
R_of <- function(phi) { L <- chol_R(phi); torch_matmul(L, L$t()) }

# z: [N, S, D] → log p(y_i, z)，[N, S]
log_joint <- function(phi, z, cond_only = FALSE) {
  eta <- torch_matmul(z, sel) * torch_exp(phi$la) - phi$b                       # [N,S,J]
  ll <- (y_t$unsqueeze(2) * eta - nnf_softplus(eta))$sum(3)
  if (cond_only) return(ll)
  L <- chol_R(phi)
  x <- linalg_solve_triangular(L, z$unsqueeze(4), upper = FALSE)$squeeze(4)  # L x = z
  ll - 0.5 * (x^2)$sum(3) - torch_log(torch_diagonal(L))$sum() - 0.5 * D * log(2 * pi)
}

gh_of <- function(phi, z, graph = TRUE) {        # z [N,1,D] → g [N,D], H [N,D,D]
  z <- z$detach()$requires_grad_(TRUE)
  lj <- log_joint(phi, z)$sum()
  g <- autograd_grad(lj, z, create_graph = TRUE)[[1]]$squeeze(2)
  H <- torch_stack(lapply(seq_len(D), \(k) autograd_grad(g[, k]$sum(), z, create_graph = graph, retain_graph = TRUE)[[1]]$squeeze(2)), 2)
  list(g = g, H = H)
}
mode_curv <- function(phi, iters = 30L) {
  phi_d <- lapply(phi, \(p) p$detach())
  z <- torch_zeros(N, 1, D, dtype = dt)
  for (i in seq_len(iters)) {
    o <- gh_of(phi_d, z, graph = FALSE)
    step <- linalg_solve(o$H$detach(), o$g$detach()$unsqueeze(3))$squeeze(3)
    z <- (z - step$unsqueeze(2))$detach()
    if (as.numeric(step$abs()$max()) < 1e-10) break
  }
  o <- gh_of(phi, z)
  zs <- z$squeeze(2) - linalg_solve(o$H, o$g$unsqueeze(3))$squeeze(3)   # 一步可微 Newton
  o2 <- gh_of(phi, zs$detach()$unsqueeze(2))
  C <- linalg_cholesky(-o2$H)                                             # −H = C C^T
  list(mu = zs, C = C)
}
# 以 x [N 或 1, S, D]（標準常態尺度）放點：z = mu + C^{-T} x；log |dz/dx| = −Σ log diag C
place <- function(q, x) {
  Ct <- q$C$transpose(2, 3)$unsqueeze(2)                                          # [N,1,D,D]
  xx <- x$expand(c(N, x$size(2), D))$unsqueeze(4)
  dz <- linalg_solve_triangular(Ct, xx, upper = TRUE)$squeeze(4)
  list(z = q$mu$unsqueeze(2) + dz, ldj = -torch_log(torch_diagonal(q$C, dim1 = 2, dim2 = 3))$sum(2, keepdim = TRUE))
}
gh_grid <- function(qn) {
  T <- matrix(0, qn, qn); bb <- sqrt(seq_len(qn - 1))
  if (qn > 1) { T[cbind(1:(qn - 1), 2:qn)] <- bb; T[cbind(2:qn, 1:(qn - 1))] <- bb }
  e <- eigen(T, symmetric = TRUE); x <- e$values; w <- e$vectors[1, ]^2          # 機率學家 GH：N(0,1)，Σw = 1
  G <- as.matrix(expand.grid(rep(list(seq_len(qn)), D)))
  list(x = matrix(x[G], ncol = D), lw = rowSums(matrix(log(w)[G], ncol = D)))
}
laplace_ll <- function(phi) {
  q <- mode_curv(phi)
  p <- place(q, torch_zeros(1, 1, D, dtype = dt))
  torch_sum(log_joint(phi, p$z)$squeeze(2) + 0.5 * D * log(2 * pi) + p$ldj$squeeze(2))
}
make_quad <- function(x, lw) {      # x [S,D]、lw [S]：AGHQ（GH 權重）或 IS（lw = −log S）共用
  xt <- torch_tensor(x, dtype = dt)$unsqueeze(1)
  lphi <- torch_tensor(-0.5 * rowSums(x^2) - 0.5 * D * log(2 * pi), dtype = dt)$unsqueeze(1)
  lwt <- torch_tensor(lw, dtype = dt)$unsqueeze(1)
  function(phi) {
    q <- mode_curv(phi); p <- place(q, xt)
    torch_sum(torch_logsumexp(log_joint(phi, p$z) - lphi + p$ldj + lwt, 2))
  }
}
aghq_ll <- function(qn) { g <- gh_grid(qn); make_quad(g$x, g$lw) }
is_ll <- function(K, s) { set.seed(s); make_quad(matrix(rnorm(K * D), K, D), rep(-log(K), K)) }

fit <- function(phi, f) {
  opt <- optim_lbfgs(phi, lr = 1, max_iter = 500, line_search_fn = "strong_wolfe",
                     tolerance_grad = 1e-7, tolerance_change = 1e-12)
  n <- 0L; t0 <- proc.time()[3]
  opt$step(function() { opt$zero_grad(); l <- -f(phi); l$backward(); n <<- n + 1L; l })
  list(sec = unname(proc.time()[3] - t0), evals = n)
}
flat <- function(phi) unlist(lapply(phi, \(p) as.numeric(p)))
set_flat <- function(phi, v) {
  i <- 0L
  with_no_grad(for (nm in names(phi)) { k <- phi[[nm]]$numel(); phi[[nm]]$copy_(torch_tensor(v[i + seq_len(k)], dtype = dt)); i <- i + k })
  invisible(phi)
}
grad_at <- function(f, v) { phi <- set_flat(new_phi(), v); l <- f(phi); l$backward(); flat(lapply(phi, \(p) p$grad)) }

ref_file <- sprintf("ref_mirt_D%d_d%d.rds", D, dseed)
phi <- new_phi()
f <- switch(method, ref = aghq_ll(qk), laplace = laplace_ll, aghq = aghq_ll(qk), is = is_ll(qk, seed))
r <- fit(phi, f)
v <- flat(phi)
if (method == "ref") {
  # SE：梯度的中央差分 Hessian
  h <- 1e-4
  H <- sapply(seq_along(v), \(j) { e <- numeric(length(v)); e[j] <- h; (grad_at(f, v + e) - grad_at(f, v - e)) / (2 * h) })
  se <- sqrt(diag(solve(-(H + t(H)) / 2)))
  ll <- as.numeric(f(set_flat(new_phi(), v))$detach())
  saveRDS(list(v = v, se = se, ll = ll, q = qk), ref_file)
  cat(sprintf("%d,ref,%d,%d,%d,%.2f,%d,%d,0,0,0,0,0\n", D, qk, seed, dseed, r$sec, r$evals, qk^D))
} else {
  ref <- readRDS(ref_file)
  fr <- aghq_ll(ref$q)
  ll_hat <- as.numeric(fr(set_flat(new_phi(), v))$detach())
  z <- (v - ref$v) / ref$se
  grp <- rep(c("a", "b", "r"), c(J, J, n_r))
  mz <- function(g) if (any(grp == g)) max(abs(z[grp == g])) else 0
  nodes <- switch(method, laplace = 1L, aghq = qk^D, is = qk)
  cat(sprintf("%d,%s,%d,%d,%d,%.2f,%d,%d,%.4f,%.3f,%.3f,%.3f,%.3f\n", D, method, qk, seed, dseed, r$sec, r$evals, nodes,
    ref$ll - ll_hat, max(abs(z)), mz("a"), mz("b"), mz("r")))
}
