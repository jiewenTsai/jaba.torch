# 測試 4：d = 1 加 ψ 層（題目截距 b 在 ψ，b ~ N(mu, exp(ls))），平衡與不平衡／遺漏；d = 3 沒有 ψ
# 門檻（先定）：
#   T4a ψ 層：R exact 對 C++ rows = FALSE：值相對差 < 1e-6，梯度相對差 < 1e-6，ψ̂ 絕對差 < 1e-6
#   T4b ψ 層：R fixed 對 C++ rows = TRUE：同上的門檻
#   T4c exact 對 fixed（兩種 H 的定義不同，README 說差在 1e-3 內）：值絕對差 < 1e-2，只報告
#   T4d 對獨立的真值（純 R：暴力積分的 g(θ, ψ)，nlminb 求 ψ̂，差分 Hessian，Laplace 公式）：21 點時 exact 的值相對差 < 1e-5，ψ̂ 絕對差 < 1e-4
#   T4e Laplace 目標對 θ 的梯度 對 目標值的中央差分：相對差 < 1e-5
#   T4f d = 3：R 對 C++ 值、梯度、Hessian 相對差 < 1e-6；對 3 維暴力積分（81^3 梯形）在 9 點時相對差 < 1e-5
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
prior <- function(par) -(-0.5 * ((par$b - par$mu) / par$ls$exp())$pow(2) - par$ls - 0.5 * log(2 * pi))$sum()
psi_case <- function(tag, n, j, seed, mfun, pts = 21L) {
  s <- sim2pl(n, j, 1L, seed)
  set.seed(seed + 1L)
  m <- mfun(n, j)
  yf <- s$y; yf[m == 0] <- 3
  data <- list(y = advb_t(yf), m = advb_t(m))
  a0 <- s$a * 0.9; mu0 <- 0.1; ls0 <- -0.1
  par <- list(a = advb_t(a0), b = advb_t(rep(0, j)), mu = advb_t(mu0), ls = advb_t(ls0))
  say("%s observed cells %d of %d | per item: %s | all-missing units %d", tag, sum(m), n * j, paste(colSums(m), collapse = " "), sum(rowSums(m) == 0))
  nd <- advb_nodes(1L, "mml", points = pts)
  mk <- function() advb_engine(lj1, data, n, 1L, nd, chunk = 64L, prior = prior)
  res <- list()
  tm <- numeric()
  for (k in c("R exact", "R fixed", "C++ rows=FALSE", "C++ rows=TRUE")) {
    t0 <- proc.time()[[3]]
    res[[k]] <- tryCatch(switch(k,
      "R exact" = advb_psi(mk(), "b", hess = "exact")$eval(par),
      "R fixed" = advb_psi(mk(), "b", hess = "fixed")$eval(par),
      "C++ rows=FALSE" = advb_engine_cpp(lj1, data, 1L, nd, par, psi = "b", chunk = 50L, prior = prior, rows = FALSE)$eval(par),
      "C++ rows=TRUE" = advb_engine_cpp(lj1, data, 1L, nd, par, psi = "b", chunk = 50L, prior = prior, rows = TRUE)$eval(par)), error = \(e) conditionMessage(e))
    tm[k] <- proc.time()[[3]] - t0
    if (is.character(res[[k]])) say("%s %s: ERROR: %s", tag, k, res[[k]]) else
      say("%s %-15s value %.10f | max |g| %.4f | inner iterations %d | max |g_psi| %.1e | %.1f s", tag, k, res[[k]]$f, max(abs(res[[k]]$g)), res[[k]]$inner_iter, res[[k]]$g_psi_max, tm[k])
  }
  good <- !vapply(res, is.character, NA)
  pair <- function(x, y, name, tol) {
    if (!good[[x]] || !good[[y]]) return(ok(paste(tag, name), FALSE, "one side raised an error"))
    A <- res[[x]]; B <- res[[y]]
    v <- abs(A$f - B$f) / abs(A$f); g <- md(A$g, B$g) / (1 + max(abs(A$g))); p <- md(as.numeric(A$par$b), as.numeric(B$par$b))
    ok(paste(tag, name), v < tol && g < tol && p < tol, sprintf("value rel %.2e | grad rel %.2e | psi-hat max diff %.2e", v, g, p))
  }
  pair("R exact", "C++ rows=FALSE", "T4a R exact vs C++ rows=FALSE", 1e-6)
  pair("R fixed", "C++ rows=TRUE", "T4b R fixed vs C++ rows=TRUE", 1e-6)
  if (good[["R exact"]] && good[["R fixed"]]) say("%s T4c exact vs fixed: value diff %.3e | grad max diff %.3e | psi-hat max diff %.2e", tag, abs(res[["R exact"]]$f - res[["R fixed"]]$f),
    md(res[["R exact"]]$g, res[["R fixed"]]$g), md(as.numeric(res[["R exact"]]$par$b), as.numeric(res[["R fixed"]]$par$b)))
  # 獨立的真值
  gfun <- function(bb) -sum(brute2pl(s$y, m, a0, bb, s$L, G = 801L)$lm) - sum(dnorm(bb, mu0, exp(ls0), log = TRUE))
  o <- nlminb(rep(0, j), gfun, control = list(rel.tol = 1e-14, x.tol = 1e-12, iter.max = 500, eval.max = 2000))
  o <- nlminb(o$par, gfun, control = list(rel.tol = 1e-15, x.tol = 1e-13))
  h <- 2e-3; H <- matrix(0, j, j); f0 <- gfun(o$par)
  for (i in 1:j) for (k in i:j) {
    ei <- replace(numeric(j), i, h); ek <- replace(numeric(j), k, h)
    H[i, k] <- H[k, i] <- (gfun(o$par + ei + ek) - gfun(o$par + ei - ek) - gfun(o$par - ei + ek) + gfun(o$par - ei - ek)) / (4 * h^2)
  }
  truth <- f0 + 0.5 * as.numeric(determinant(H)$modulus) - 0.5 * j * log(2 * pi)
  say("%s independent Laplace value %.8f | g at psi-hat %.8f | half log det %.6f | min eig of H %.4f", tag, truth, f0, 0.5 * as.numeric(determinant(H)$modulus), min(eigen(H)$values))
  for (k in names(res)[good]) {
    v <- abs(res[[k]]$f - truth) / abs(truth); p <- md(as.numeric(res[[k]]$par$b), o$par)
    if (k %in% c("R exact", "C++ rows=FALSE")) ok(sprintf("%s T4d %s vs independent truth", tag, k), v < 1e-5 && p < 1e-4, sprintf("value rel %.2e (abs %.2e) | psi-hat max diff %.2e", v, abs(res[[k]]$f - truth), p)) else
      say("%s T4d %s vs independent truth (report only): value rel %.2e (abs %.2e) | psi-hat max diff %.2e", tag, k, v, abs(res[[k]]$f - truth), p)
  }
  # T4e：梯度對目標值的差分（C++ 兩種）
  for (rw in c(FALSE, TRUE)) {
    k <- sprintf("C++ rows=%s", rw)
    if (!good[[k]]) next
    lc <- advb_engine_cpp(lj1, data, 1L, nd, par, psi = "b", chunk = 50L, prior = prior, rows = rw)
    th <- c("a", "mu", "ls")
    x0 <- advb_pack(par[th])
    fv <- function(x) { cur <- res[[k]]$par; cur[th] <- advb_unpack(x, par[th]); lc$eval(cur, grad = FALSE)$f }
    gfd <- vapply(seq_along(x0), \(i) (fv(replace(x0, i, x0[i] + 1e-5)) - fv(replace(x0, i, x0[i] - 1e-5))) / 2e-5, 0)
    ok(sprintf("%s T4e gradient of the Laplace objective vs finite differences, %s", tag, k), md(gfd, res[[k]]$g) / (1 + max(abs(gfd))) < 1e-5, sprintf("max diff %.2e (scale %.2f)", md(gfd, res[[k]]$g), max(abs(gfd))))
  }
  list(data = data, par = par, n = n, m = m, s = s)
}
c1 <- psi_case("[psi d=1 balanced N=150 J=8]", 150L, 8L, 41L, \(n, j) matrix(1, n, j))
c2 <- psi_case("[psi d=1 40% missing + 3 all-missing units + item 8 seen by 6 persons]", 150L, 8L, 42L, \(n, j) {
  m <- matrix(as.numeric(runif(n * j) > 0.4), n); m[c(1, 60, n), ] <- 0; m[, j] <- 0; m[sample(2:(n - 1), 6), j] <- 1; m })
c3 <- psi_case("[psi d=1 planned missing: item 7 never observed, item 8 by 1 person]", 120L, 8L, 43L, \(n, j) {
  m <- matrix(as.numeric(runif(n * j) > 0.2), n); m[, 7] <- 0; m[, 8] <- 0; m[5, 8] <- 1; m })

# 經流程層：ψ 層、不平衡資料、se 與 units
for (be in c("cpp", "r")) {
  t0 <- proc.time()[[3]]
  msg <- NULL
  fit <- withCallingHandlers(tryCatch(list(lj = lj1, par = c2$par, data = c2$data, d = 1L, points = 15L, psi = "b", prior = prior) |> advb_setup(backend = be) |> advb_fit(se = TRUE, units = TRUE, chunk = 64L),
    error = \(e) conditionMessage(e)), warning = \(w) { msg <<- c(msg, conditionMessage(w)); invokeRestart("muffleWarning") })
  if (is.character(fit)) { say("[psi flow, backend %s] ERROR: %s", be, fit); next }
  um <- as.matrix(fit$units$mean); us <- as.matrix(fit$units$sd)
  am <- which(rowSums(c2$m) == 0)
  say("[psi flow unbalanced, backend %s] value %.6f | conv %d | backend used %s | sigma %.3f | SE range %.3g to %.3g | all-missing units: max |mean| %.2e, max |sd-1| %.2e | warnings: %s | %.1f s", be, fit$value, fit$convergence,
    fit$backend, exp(as.numeric(fit$par$ls)), min(fit$se), max(fit$se), max(abs(um[am, ])), max(abs(us[am, ] - 1)), if (length(msg)) paste(unique(msg), collapse = " / ") else "none", proc.time()[[3]] - t0)
  assign(paste0("fit_", be), fit)
}
if (exists("fit_cpp") && exists("fit_r")) ok("[psi flow unbalanced] R backend (exact H) vs C++ backend (rows H): estimates within 1e-2, SE within 5% (two different H definitions, report)",
  md(advb_pack(fit_cpp$par), advb_pack(fit_r$par)) < 1e-2 && max(abs(fit_cpp$se / fit_r$se - 1)) < 0.05,
  sprintf("value %.6f vs %.6f | estimate max diff %.2e | SE max rel diff %.2e", fit_cpp$value, fit_r$value, md(advb_pack(fit_cpp$par), advb_pack(fit_r$par)), max(abs(fit_cpp$se / fit_r$se - 1))))

# ---- d = 3，沒有 ψ ----
n <- 30L; j <- 12L; d <- 3L
set.seed(51)
L3 <- cbind(as.numeric(1:j <= 4), as.numeric(1:j > 4 & 1:j <= 8), as.numeric(1:j > 8))
L3[1, 2] <- 0.5; L3[6, 3] <- 0.4; L3[12, 1] <- 0.6
a <- runif(j, 0.8, 2); b <- rnorm(j, 0.2, 0.8)
th <- matrix(rnorm(n * d), n)
y <- matrix(rbinom(n * j, 1, plogis(sweep(th %*% t(L3 * a), 2, b))), n)
m <- matrix(as.numeric(runif(n * j) > 0.25), n); m[3, ] <- 0; m[4, 1:8] <- 0    # 一個全遺漏、一個有兩個維度完全沒有資料
L3t <- advb_t(L3)
lj3 <- function(par, u, dat) {
  eta <- torch_einsum("nsk,jk->nsj", list(u, L3t * par$a$unsqueeze(2L))) - par$b
  (dat$m$unsqueeze(2L) * (dat$y$unsqueeze(2L) * eta - nnf_softplus(eta)))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 1.5 * log(2 * pi)
}
brute3 <- function(G, lim = 8) {
  g <- seq(-lim, lim, length.out = G); h <- g[2] - g[1]
  w1 <- rep(log(h), G); w1[c(1, G)] <- log(h / 2)
  X <- as.matrix(expand.grid(g, g, g)); lw <- as.numeric(outer(outer(w1, w1, `+`), w1, `+`))
  eta <- sweep(X %*% t(L3 * a), 2, b)
  lp1 <- -log1pexp(eta); pri <- -0.5 * rowSums(X^2) - 1.5 * log(2 * pi) + lw
  vapply(seq_len(n), \(i) lse(as.numeric(eta %*% (m[i, ] * y[i, ]) + lp1 %*% m[i, ]) + pri), 0)
}
t0 <- proc.time()[[3]]
b81 <- brute3(81L); b61 <- brute3(61L)
truth <- -sum(b81)
ok("[d=3] brute force self-check (81^3 vs 61^3)", abs(sum(b81) - sum(b61)) / abs(truth) < 1e-9, sprintf("truth %.10f | rel diff %.2e | %.0f s", truth, abs(sum(b81) - sum(b61)) / abs(truth), proc.time()[[3]] - t0))
yf <- y; yf[m == 0] <- 0
data <- list(y = advb_t(yf), m = advb_t(m)); par <- list(a = advb_t(a), b = advb_t(b))
for (q in c(3L, 5L, 7L, 9L)) {
  r <- tryCatch(cmp_eng(lj3, data, n, d, advb_nodes(d, "mml", points = q), par, chunk_r = 7L, chunk_c = 29L, hess = (q == 5L)), error = \(e) conditionMessage(e))
  if (is.character(r)) { ok(sprintf("[d=3] points %d", q), FALSE, r); next }
  say("[d=3] points %d (%d nodes) | R %.10f | C++ %.10f | engine value rel %.2e grad rel %.2e | vs brute rel %.2e", q, q^3, r$fr, r$fc, r$vrel, r$grel, abs(r$fc - truth) / abs(truth))
  ok(sprintf("[d=3] T4f engine vs engine, points %d", q), r$vrel < 1e-6 && r$grel < 1e-6 && (q != 5L || r$hrel < 1e-6), sprintf("value rel %.2e | grad rel %.2e%s", r$vrel, r$grel, if (q == 5L) sprintf(" | Hessian rel %.2e", r$hrel) else ""))
  if (q == 5L) {
    Hfd <- fd_hess(\(x) r$ec$eval(advb_unpack(x, par))$g, advb_pack(par))
    ok("[d=3] T5 hess vs finite-difference Hessian, points 5", md(Hfd, r$Hc) / max(abs(r$Hc)) < 1e-5, sprintf("rel %.2e | min eigenvalue %.4f", md(Hfd, r$Hc) / max(abs(r$Hc)), min(eigen(r$Hc, symmetric = TRUE, only.values = TRUE)$values)))
  }
  if (q == 9L) ok("[d=3] T4f vs brute force at 9 points", abs(r$fc - truth) / abs(truth) < 1e-5 && abs(r$fr - truth) / abs(truth) < 1e-5, sprintf("R rel %.2e | C++ rel %.2e", abs(r$fr - truth) / abs(truth), abs(r$fc - truth) / abs(truth)))
}
u <- advb_units(lj3, par, data, d, advb_nodes(d, "mml", points = 9L), chunk = 7L)
say("[d=3] unit 3 (all missing): mean %s sd %s | unit 4 (dims 1-2 unobserved): mean %s sd %s", paste(signif(as.numeric(u$mean[3, ]), 3), collapse = ","), paste(signif(as.numeric(u$sd[3, ]), 6), collapse = ","),
  paste(signif(as.numeric(u$mean[4, ]), 3), collapse = ","), paste(signif(as.numeric(u$sd[4, ]), 6), collapse = ","))
