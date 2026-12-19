# 甲的原型：grm，ψ = (a[J], cuts[J, 3])，θ 1 維、適應性 GH。比較 ψ 的 Hessian 與三階項的兩種算法：
# (1) K 趟反向傳播（節點固定） (2) 逐列導數 + 節點上的累積量。只量時間與數值是否一致
suppressMessages(library(torch))
torch_set_num_threads(1L)
args <- commandArgs(TRUE)
N <- as.integer(Sys.getenv("BN", "500"))
J <- 20L
n_cat <- 4L
Q <- as.integer(Sys.getenv("BQ", "15"))
set.seed(1)
a_true <- runif(J, 0.8, 2)
c_true <- t(replicate(J, sort(rnorm(n_cat - 1L, 0, 1.2))))
th <- rnorm(N)
y <- sapply(seq_len(J), \(j) {
  p_le <- plogis(outer(-a_true[j] * th, c_true[j, ], `+`))
  1L + rowSums(runif(N) > p_le)
})
K <- J * n_cat
dt <- torch_float64()
psi0 <- torch_tensor(c(a_true, as.numeric(t(c_true))), dtype = dt)
y_t <- torch_tensor(y, dtype = torch_long())
# Golub-Welsch
jac <- matrix(0, Q, Q)
off <- sqrt(seq_len(Q - 1L) / 2)
jac[cbind(1:(Q - 1L), 2:Q)] <- off
jac[cbind(2:Q, 1:(Q - 1L))] <- off
e <- eigen(jac, symmetric = TRUE)
z <- torch_tensor(sqrt(2) * e$values, dtype = dt)
logw <- torch_tensor(log(sqrt(pi) * e$vectors[1, ]^2) + e$values^2 + 0.5 * log(2), dtype = dt)

# ψ 在每一列用到的元素：斜率、下切點、上切點。沒有的切點指到第 K + 1 格
j_idx <- matrix(rep(seq_len(J), each = N), N, J)
i_lo <- ifelse(y > 1L, J + (j_idx - 1L) * 3L + (y - 1L), K + 1L)
i_hi <- ifelse(y < n_cat, J + (j_idx - 1L) * 3L + y, K + 1L)
idx <- torch_tensor(array(c(j_idx, i_lo, i_hi), c(N, J, 3L)), dtype = torch_long())
row_par <- function(psi) {
  ext <- torch_cat(list(psi, torch_zeros(1L, dtype = dt)))
  a <- ext[idx[, , 1]]
  lo <- torch_where(idx[, , 2] <= K, ext[idx[, , 2]], torch_tensor(-1000, dtype = dt))
  hi <- torch_where(idx[, , 3] <= K, ext[idx[, , 3]], torch_tensor(1000, dtype = dt))
  list(a, lo, hi)
}
# 逐列對數機率，形狀跟著輸入廣播
ell <- function(a, lo, hi, x) {
  eta <- a * x
  u1 <- hi - eta
  u0 <- lo - eta
  u1 + torch_log(-torch_expm1(u0 - u1)) - nnf_softplus(u1) - nnf_softplus(u0)
}
solve_mode <- function(psi) {
  rp <- row_par(psi$detach())
  u <- torch_zeros(N, dtype = dt)
  for (it in 1:30) {
    with_enable_grad({
      uu <- u$detach()$requires_grad_(TRUE)
      lj <- ell(rp[[1]], rp[[2]], rp[[3]], uu$unsqueeze(2))$sum(2) - 0.5 * uu^2
      g <- autograd_grad(lj$sum(), uu, create_graph = TRUE)[[1]]
      h <- autograd_grad(g$sum(), uu)[[1]]
    })
    step <- g$detach() / h
    u <- u - step
    if (as.numeric(step$abs()$max()) < 1e-10) break
  }
  list(u = u, s = 1 / torch_sqrt(-h))
}
md <- solve_mode(psi0)
x_node <- (md$u$unsqueeze(2) + md$s$unsqueeze(2) * z$unsqueeze(1))$detach()  # [N, Q]
# 節點固定的目標函數
f_fixed <- function(psi) {
  rp <- row_par(psi)
  S <- ell(rp[[1]]$unsqueeze(2), rp[[2]]$unsqueeze(2), rp[[3]]$unsqueeze(2), x_node$unsqueeze(3))$sum(3) - 0.5 * x_node^2
  -(torch_logsumexp(S + logw, 2L) + torch_log(md$s))$sum()
}
set.seed(2)
B <- matrix(rnorm(K * K), K) / sqrt(K)
M <- torch_tensor(crossprod(B) + diag(K) * 0.1, dtype = dt)

# (1) K 趟
ref <- function(third) {
  psi <- psi0$detach()$clone()$requires_grad_(TRUE)
  f <- f_fixed(psi)
  g <- autograd_grad(f, psi, create_graph = TRUE)[[1]]
  rows <- lapply(seq_len(K), \(k) autograd_grad(g[k], psi, retain_graph = TRUE, create_graph = third)[[1]])
  H <- torch_stack(rows)
  if (!third) return(list(H = H$detach()))
  s <- f + 0.5 * (M * H)$sum()
  list(H = H$detach(), s = s$detach(), ds = autograd_grad(s, psi)[[1]])
}
# (2) 逐列導數 + 累積量
struct <- function(third) {
  psi <- psi0$detach()$clone()$requires_grad_(TRUE)
  rp <- row_par(psi)
  A <- lapply(rp, \(v) v$unsqueeze(2)$expand(c(N, Q, J)))
  l <- ell(A[[1]], A[[2]], A[[3]], x_node$unsqueeze(3))
  S <- l$sum(3) - 0.5 * x_node^2
  lse <- torch_logsumexp(S + logw, 2L)
  f <- -(lse + torch_log(md$s))$sum()
  pi_q <- torch_exp(S + logw - lse$unsqueeze(2))  # [N, Q]
  g1 <- autograd_grad(l$sum(), A, create_graph = TRUE)  # 逐列一階，3 個 [N, Q, J]
  h2 <- lapply(1:3, \(b) autograd_grad(g1[[b]]$sum(), A, create_graph = third, retain_graph = TRUE))  # 逐列 3 x 3
  ix <- idx$unsqueeze(2)$expand(c(N, Q, J, 3L))
  # 每個節點的梯度向量 [N, Q, K + 1]
  G <- torch_zeros(c(N, Q, K + 1L), dtype = dt)
  for (b in 1:3) G <- G$scatter_add(3L, ix[, , , b], g1[[b]])
  G <- G[, , 1:K]
  gbar <- (pi_q$unsqueeze(3) * G)$sum(2)  # [N, K]
  Gw <- G * pi_q$unsqueeze(3)
  cov <- torch_einsum("nqk,nql->kl", list(Gw, G)) - torch_matmul(gbar$t(), gbar)
  # 曲率的期望：每一列的 3 x 3 區塊，乘節點權重後放回 K x K
  flat <- torch_zeros((K + 1L)^2, dtype = dt)
  for (b in 1:3) for (cc in 1:3) {
    v <- (h2[[b]][[cc]] * pi_q$unsqueeze(3))$sum(2)  # [N, J]
    pos <- (idx[, , cc] - 1L) * (K + 1L) + idx[, , b]
    flat <- flat$scatter_add(1L, pos$reshape(-1L), v$reshape(-1L))
  }
  E <- flat$reshape(c(K + 1L, K + 1L))[1:K, 1:K]
  H <- -(E + cov)
  if (!third) return(list(H = H$detach()))
  s <- f + 0.5 * (M * H)$sum()
  list(H = H$detach(), s = s$detach(), ds = autograd_grad(s, psi)[[1]])
}
tm <- function(expr, n = 3L) {
  force(n)
  t <- numeric(n)
  for (i in seq_len(n)) t[i] <- system.time(v <- eval.parent(substitute(expr)))[["elapsed"]]
  list(v = v, t = median(t))
}
f1 <- tm({
  psi <- psi0$detach()$clone()$requires_grad_(TRUE)
  autograd_grad(f_fixed(psi), psi)[[1]]
})
r2 <- tm(ref(FALSE))
s2 <- tm(struct(FALSE))
r3 <- tm(ref(TRUE), 1L)
s3 <- tm(struct(TRUE))
cat(sprintf("N %d J %d Q %d K %d | 一次梯度 %.3f s\n", N, J, Q, K, f1$t))
cat(sprintf("Hessian：K 趟 %.3f s，逐列 %.3f s，倍數 %.1f，最大差 %.2e（最大元素 %.1f）\n", r2$t, s2$t, r2$t / s2$t,
  as.numeric((r2$v$H - s2$v$H)$abs()$max()), as.numeric(r2$v$H$abs()$max())))
cat(sprintf("三階項：K 趟 %.3f s，逐列 %.3f s，倍數 %.1f，s 差 %.2e，梯度最大差 %.2e（最大元素 %.2f）\n", r3$t, s3$t, r3$t / s3$t,
  abs(as.numeric(r3$v$s - s3$v$s)), as.numeric((r3$v$ds - s3$v$ds)$abs()$max()), as.numeric(r3$v$ds$abs()$max())))
