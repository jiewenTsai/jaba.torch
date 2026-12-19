# 測試 3、5：極端與重尾的資料，1 維
# 門檻（先定）：
#   T3a R 引擎對 C++ 引擎：值相對差 < 1e-6，梯度相對差 < 1e-6（各個點數）
#   T3b 對暴力積分（細格點梯形，自己先用兩種格點互比 < 1e-9）：最多點數時值相對差 < 1e-5；報告隨點數的變化
#   T3c hess 對梯度差分的 Hessian：相對差 < 1e-5（15 點）
#   雙峰後驗（t 分配、兩個相反的離群值）：只報告行為
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
# 通用的 1 維暴力積分：ljR(g) 回傳 [n, G] 的 log 聯合密度
brute1 <- function(ljR, G, lim = 8) {
  g <- seq(-lim, lim, length.out = G)
  h <- g[2] - g[1]
  lw <- rep(log(h), G); lw[c(1, G)] <- log(h / 2)
  v <- sweep(ljR(g), 2, lw, `+`)
  apply(v, 1, lse)
}
study <- function(tag, lj, ljR, data, n, par, pts, G = 20001L, lim = 8, hess_pts = 15L, tol_b = 1e-5) {
  t1 <- -sum(brute1(ljR, G, lim)); t2 <- -sum(brute1(ljR, as.integer(1.7 * G) + 1L, lim))
  ok(paste(tag, "brute force self-check"), abs(t1 - t2) / abs(t1) < 1e-9, sprintf("truth %.10f | rel diff between grids %.2e", t1, abs(t1 - t2) / abs(t1)))
  last <- NULL
  for (q in pts) {
    nd <- advb_nodes(1L, "mml", points = q)
    r <- tryCatch(cmp_eng(lj, data, n, 1L, nd, par, chunk_r = 33L, chunk_c = 50L), error = \(e) conditionMessage(e))
    if (is.character(r)) {
      # 分開試，看是哪個引擎報錯
      mr <- try_msg(advb_engine(lj, data, n, 1L, nd)$eval(par))
      mc <- try_msg(advb_engine_cpp(lj, data, 1L, nd, par)$eval(par))
      fr <- tryCatch(advb_engine(lj, data, n, 1L, nd)$eval(par, grad = FALSE)$f, error = \(e) NA)
      fc <- tryCatch(advb_engine_cpp(lj, data, 1L, nd, par)$eval(par, grad = FALSE)$f, error = \(e) NA)
      say("%s points %2d | R: %s | C++: %s | R value %s (rel to truth %.2e) | C++ value %s (rel to truth %.2e)", tag, q, if (nzchar(mr)) mr else "ok", if (nzchar(mc)) mc else "ok",
        format(fr, digits = 12), abs(fr - t1) / abs(t1), format(fc, digits = 12), abs(fc - t1) / abs(t1))
      next
    }
    say("%s points %2d | R %.8f | C++ %.8f | engine value rel %.2e grad rel %.2e | R vs brute rel %.2e | C++ vs brute rel %.2e", tag, q, r$fr, r$fc, r$vrel, r$grel, abs(r$fr - t1) / abs(t1), abs(r$fc - t1) / abs(t1))
    ok(sprintf("%s T3a engine vs engine, points %d", tag, q), r$vrel < 1e-6 && r$grel < 1e-6, sprintf("value rel %.2e | grad rel %.2e", r$vrel, r$grel))
    last <- r
    if (q == hess_pts) {
      h <- tryCatch({
        Hc <- as.matrix(r$ec$hess(par)); Hr <- as.matrix(r$er$hess(par))
        Hfd <- fd_hess(\(x) r$ec$eval(advb_unpack(x, par))$g, advb_pack(par))
        sprintf("C++ vs FD rel %.2e | R vs FD rel %.2e | R vs C++ rel %.2e | min eigenvalue %.4g | PASSFLAG %s", md(Hfd, Hc) / max(abs(Hc)), md(Hfd, Hr) / max(abs(Hr)), md(Hr, Hc) / max(abs(Hc)),
          min(eigen(Hc, symmetric = TRUE, only.values = TRUE)$values), md(Hfd, Hc) / max(abs(Hc)) < 1e-5 && md(Hfd, Hr) / max(abs(Hr)) < 1e-5)
      }, error = \(e) paste("ERROR:", conditionMessage(e)))
      ok(sprintf("%s T3c Hessian vs finite differences, points %d", tag, q), grepl("PASSFLAG TRUE", h), h)
    }
  }
  if (!is.null(last)) ok(sprintf("%s T3b vs brute force at the most points that ran", tag), abs(last$fc - t1) / abs(t1) < tol_b && abs(last$fr - t1) / abs(t1) < tol_b,
    sprintf("R rel %.2e | C++ rel %.2e", abs(last$fr - t1) / abs(t1), abs(last$fc - t1) / abs(t1)))
  invisible(t1)
}

# ---- A 高鑑別度 2PL（a 5 到 8），含全對、全錯 ----
set.seed(31)
n <- 100L; j <- 12L
a <- runif(j, 5, 8); b <- rnorm(j, 0, 1) * a      # 截距尺度：難度 b/a ~ N(0,1)
th <- rnorm(n)
y <- matrix(rbinom(n * j, 1, plogis(outer(th, a) - rep(b, each = n))), n)
y[1:5, ] <- 1; y[6:10, ] <- 0
say("[A high a] all-correct units %d, all-wrong units %d", sum(rowSums(y) == j), sum(rowSums(y) == 0))
m <- matrix(1, n, j)
ljR <- function(g) { eta <- outer(g, a) - rep(b, each = length(g)); y %*% t(eta) + m %*% t(-log1pexp(eta)) + rep(dnorm(g, log = TRUE), each = n) }
dataA <- list(y = advb_t(y), m = advb_t(m)); parA <- list(a = advb_t(a), b = advb_t(b))
study("[A high a 5-8, all-correct and all-wrong rows]", lj1, ljR, dataA, n, parA, pts = c(9L, 15L, 21L, 31L, 41L, 61L, 101L), G = 40001L)
# 只有全對與全錯的單位
ljR10 <- function(g) ljR(g)[1:10, , drop = FALSE]
data10 <- list(y = advb_t(y[1:10, ]), m = advb_t(m[1:10, ]))
study("[A2 only all-correct/all-wrong rows, a 5-8]", lj1, ljR10, data10, 10L, parA, pts = c(9L, 21L, 41L, 101L), G = 40001L)
# 一般鑑別度的全對、全錯
a1 <- runif(j, 0.8, 2); b1 <- rnorm(j)
ljR1 <- function(g) { eta <- outer(g, a1) - rep(b1, each = length(g)); y[1:10, ] %*% t(eta) + m[1:10, ] %*% t(-log1pexp(eta)) + rep(dnorm(g, log = TRUE), each = 10L) }
study("[A3 only all-correct/all-wrong rows, a 0.8-2]", lj1, ljR1, data10, 10L, list(a = advb_t(a1), b = advb_t(b1)), pts = c(9L, 15L, 21L, 31L), G = 20001L)

# ---- B Poisson：大計數與很多 0 ----
ljP <- function(par, u, dat) {
  eta <- u * par$ls$exp() + par$b
  (dat$y$unsqueeze(2L) * eta - eta$exp() - dat$lf$unsqueeze(2L))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
set.seed(32)
n <- 120L; j <- 6L
bP <- c(7, 6, 5, -2, -3, -3.5); sP <- 0.7
th <- rnorm(n)
yP <- matrix(rpois(n * j, exp(outer(sP * th, rep(1, j)) + rep(bP, each = n))), n)
say("[B Poisson] max count %d | share of zeros in items 4-6: %.2f | units with all three sparse items zero: %d", max(yP), mean(yP[, 4:6] == 0), sum(rowSums(yP[, 4:6]) == 0))
ljRP <- function(g) { eta <- outer(sP * g, rep(1, j)) + rep(bP, each = length(g)); yP %*% t(eta) - matrix(rowSums(exp(eta)), n, length(g), byrow = TRUE) - rowSums(lgamma(yP + 1)) + rep(dnorm(g, log = TRUE), each = n) }
study("[B Poisson, large counts + many zeros]", ljP, ljRP, list(y = advb_t(yP), lf = advb_t(lgamma(yP + 1))), n, list(b = advb_t(bP), ls = advb_t(log(sP))), pts = c(1L, 3L, 5L, 9L, 15L, 21L), G = 400001L)
# 只有稀疏的題目（很多全 0 的單位）
yZ <- yP[, 4:6]; bZ <- bP[4:6]
ljRZ <- function(g) { eta <- outer(sP * g, rep(1, 3)) + rep(bZ, each = length(g)); yZ %*% t(eta) - matrix(rowSums(exp(eta)), n, length(g), byrow = TRUE) - rowSums(lgamma(yZ + 1)) + rep(dnorm(g, log = TRUE), each = n) }
study("[B2 Poisson, sparse items only]", ljP, ljRZ, list(y = advb_t(yZ), lf = advb_t(lgamma(yZ + 1))), n, list(b = advb_t(bZ), ls = advb_t(log(sP))), pts = c(3L, 5L, 9L, 15L, 21L), G = 20001L)

# ---- C Student-t（df 3）的連續結果 ----
nu <- 3
ljT <- function(par, u, dat) {
  r <- (dat$y$unsqueeze(2L) - par$b - par$ll$exp() * u) / par$lsg$exp()
  (lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * log(nu * pi) - par$lsg - 0.5 * (nu + 1) * torch_log1p(r$pow(2) / nu))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
mkT <- function(yT, bT, lam, sg) function(g) {
  out <- matrix(rep(dnorm(g, log = TRUE), each = nrow(yT)), nrow(yT))
  for (k in seq_len(ncol(yT))) out <- out + dt((outer(yT[, k], lam * g, `-`) - bT[k]) / sg, nu, log = TRUE) - log(sg)
  out
}
set.seed(33)
n <- 150L; j <- 5L
bT <- c(-0.5, 0, 0.3, 0.6, 1); lam <- 0.8; sg <- 0.5
th <- rnorm(n)
yT <- outer(lam * th, rep(1, j)) + rep(bT, each = n) + sg * matrix(rt(n * j, nu), n)
say("[C Student-t] largest |residual| / sigma in the data: %.1f", max(abs(yT - outer(lam * th, rep(1, j)) - rep(bT, each = n))) / sg)
parT <- list(b = advb_t(bT), ll = advb_t(log(lam)), lsg = advb_t(log(sg)))
study("[C Student-t df 3 outcome]", ljT, mkT(yT, bT, lam, sg), list(y = advb_t(yT)), n, parT, pts = c(5L, 9L, 15L, 21L, 31L, 61L), G = 40001L, lim = 10)
# 加入粗大的離群值（每 10 個單位一個 +25）
yO <- yT; yO[seq(1, n, by = 10), 2] <- 25
study("[C2 Student-t with gross outliers (+25)]", ljT, mkT(yO, bT, lam, sg), list(y = advb_t(yO)), n, parT, pts = c(5L, 9L, 15L, 21L, 31L, 61L), G = 40001L, lim = 10)
# 雙峰：兩題，觀測值一正一負離很遠
for (gap in c(2, 3, 4, 6)) {
  yB <- cbind(rep(-gap, 4), c(gap, gap * 1.01, gap * 0.99, gap * 1.3))
  parB <- list(b = advb_t(c(0, 0)), ll = advb_t(0), lsg = advb_t(log(0.5)))
  study(sprintf("[C3 bimodal posterior: t outcome, two items at -%g and about +%g]", gap, gap), ljT, mkT(yB, c(0, 0), 1, 0.5), list(y = advb_t(yB)), 4L, parB, pts = c(9L, 21L, 61L, 101L), G = 40001L, lim = 12, hess_pts = 0L)
}

# ---- D 汙染常態：0.9 N(0, s) + 0.1 N(0, 10 s) ----
ljC <- function(par, u, dat) {
  r <- dat$y$unsqueeze(2L) - par$b - par$ll$exp() * u
  s <- par$lsg$exp()
  l1 <- log(0.9) - par$lsg - 0.5 * (r / s)$pow(2) - 0.5 * log(2 * pi)
  l2 <- log(0.1) - par$lsg - log(10) - 0.5 * (r / (10 * s))$pow(2) - 0.5 * log(2 * pi)
  torch_logsumexp(torch_stack(list(l1, l2), dim = 4L), dim = 4L)$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
mkC <- function(yC, bC, lam, sg) function(g) {
  out <- matrix(rep(dnorm(g, log = TRUE), each = nrow(yC)), nrow(yC))
  for (k in seq_len(ncol(yC))) { r <- outer(yC[, k], lam * g, `-`) - bC[k]; out <- out + log(0.9 * dnorm(r, 0, sg) + 0.1 * dnorm(r, 0, 10 * sg)) }
  out
}
set.seed(34)
e <- matrix(rnorm(n * j), n) * ifelse(matrix(runif(n * j), n) < 0.1, 10, 1)
yC <- outer(lam * th, rep(1, j)) + rep(bT, each = n) + sg * e
say("[D contaminated normal] largest |residual| / sigma: %.1f", max(abs(e)))
study("[D contaminated normal outcome]", ljC, mkC(yC, bT, lam, sg), list(y = advb_t(yC)), n, parT, pts = c(5L, 9L, 15L, 21L, 31L, 61L), G = 40001L, lim = 10)
