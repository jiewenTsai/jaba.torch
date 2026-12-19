# M6 獨立測試的共用部分。在快照資料夾執行：cd <scratch>/snap_m6 && Rscript <這個資料夾>/m6_xxx.R
S <- "<scratch>/os/"
.libPaths(c(paste0(S, "lib41"), paste0(S, "lib37"), .libPaths()))
for (f in c("engine", "psi", "post", "tape", "cpp", "flow")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
ok <- function(name, cond, note = "") cat(if (isTRUE(cond)) "PASS" else "FAIL", name, if (nzchar(note)) paste("|", note), "\n")
say <- function(...) cat(sprintf(...), "\n")
md <- function(x, y) max(abs(x - y))
try_msg <- function(expr) tryCatch({ force(expr); "" }, error = \(e) paste("ERROR:", conditionMessage(e)), warning = \(w) paste("WARNING:", conditionMessage(w)))
lse <- function(x) { m <- max(x); m + log(sum(exp(x - m))) }
log1pexp <- function(x) ifelse(x > 30, x, log1p(exp(x)))

# ---- 2PL，1 維，遮罩 ----
lj1 <- function(par, u, dat) {
  eta <- u * par$a - par$b
  (dat$m$unsqueeze(2L) * (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
# ---- 2PL，2 維（有跨維負荷，所以不能拆成兩個 1 維積分），遮罩 ----
make_lj2 <- function(load) {
  load_t <- advb_t(load)
  function(par, u, dat) {
    eta <- torch_einsum("nsk,jk->nsj", list(u, load_t * par$a$unsqueeze(2L))) - par$b
    (dat$m$unsqueeze(2L) * (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - log(2 * pi)
  }
}
load2 <- function(j) {
  L <- cbind(as.numeric(seq_len(j) <= j / 2), as.numeric(seq_len(j) > j / 2))
  L[1, 2] <- 0.5
  L[j, 1] <- 0.5
  L
}
sim2pl <- function(n, j, d, seed, a_rng = c(0.8, 2)) {
  set.seed(seed)
  a <- runif(j, a_rng[1], a_rng[2])
  b <- rnorm(j, 0.3, 0.8)
  th <- matrix(rnorm(n * d), n)
  L <- if (d == 1L) matrix(1, j, 1) else load2(j)
  eta <- sweep(th %*% t(L * a), 2, b)
  list(y = matrix(rbinom(n * j, 1, plogis(eta)), n), a = a, b = b, L = L, th = th)
}
# ---- 暴力積分（純 R，沒有 torch）：每個單位的 log 邊際，以及後驗平均與標準差 ----
# 梯形法，格點 [-lim, lim]。回傳 list(lm [n], mean [n, d], sd [n, d])
brute2pl <- function(y, m, a, b, L, G = 2001L, lim = 8) {
  d <- ncol(L)
  g <- seq(-lim, lim, length.out = G)
  h <- g[2] - g[1]
  w1 <- rep(h, G); w1[c(1, G)] <- h / 2
  if (d == 1L) { X <- matrix(g, ncol = 1); lw <- log(w1) } else {
    X <- as.matrix(expand.grid(g, g)); lw <- as.numeric(outer(log(w1), log(w1), `+`)) }
  eta <- sweep(X %*% t(L * a), 2, b)                # [K, J]
  lp1 <- -log1pexp(eta)
  pri <- -0.5 * rowSums(X^2) - 0.5 * d * log(2 * pi) + lw
  n <- nrow(y)
  out <- list(lm = numeric(n), mean = matrix(0, n, d), sd = matrix(0, n, d))
  for (blk in split(seq_len(n), ceiling(seq_len(n) / 200))) {
    lj <- (m[blk, , drop = FALSE] * y[blk, , drop = FALSE]) %*% t(eta) + m[blk, , drop = FALSE] %*% t(lp1)   # [nb, K]
    lj <- sweep(lj, 2, pri, `+`)
    mx <- apply(lj, 1, max)
    p <- exp(lj - mx)
    s <- rowSums(p)
    out$lm[blk] <- mx + log(s)
    p <- p / s
    mu <- p %*% X
    out$mean[blk, ] <- mu
    out$sd[blk, ] <- sqrt(pmax(p %*% X^2 - mu^2, 0))
  }
  out
}
# 梯度的中央差分 Hessian。gfun(x) 回傳梯度向量
fd_hess <- function(gfun, x, h = 1e-5) {
  P <- length(x)
  H <- matrix(0, P, P)
  for (i in seq_len(P)) {
    hi <- h * (1 + abs(x[i]))
    H[, i] <- (gfun(replace(x, i, x[i] + hi)) - gfun(replace(x, i, x[i] - hi))) / (2 * hi)
  }
  0.5 * (H + t(H))
}
# 引擎對引擎：值、梯度（、Hessian）
cmp_eng <- function(lj, data, n, d, nodes, par, chunk_r = 1000L, chunk_c = 2000L, prior = NULL, hess = FALSE) {
  er <- advb_engine(lj, data, n, d, nodes, chunk = chunk_r, prior = prior)
  ec <- advb_engine_cpp(lj, data, d, nodes, par, chunk = chunk_c, prior = prior)
  rr <- er$eval(par)
  rc <- ec$eval(par)
  out <- list(fr = rr$f, fc = rc$f, gr = advb_pack(rr$g_par), gc = rc$g, er = er, ec = ec)
  out$vrel <- abs(rr$f - rc$f) / abs(rc$f)
  out$grel <- md(out$gr, out$gc) / (1 + max(abs(out$gc)))
  if (hess) {
    out$Hr <- as.matrix(er$hess(par))
    out$Hc <- as.matrix(ec$hess(par))
    out$hrel <- md(out$Hr, out$Hc) / max(abs(out$Hc))
  }
  out
}
