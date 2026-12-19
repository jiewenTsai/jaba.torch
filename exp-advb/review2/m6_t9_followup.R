# 追查前面幾項發現。門檻寫在各項
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
only <- commandArgs(TRUE)
want <- function(k) !length(only) || k %in% only

if (want("A")) {
cat("\n== A 兩個引擎在極端參數值（a 乘 1e4）給不同的數字。真值：暴力積分。門檻：引擎之間值相對差 < 1e-6；對真值 < 1e-5 ==\n")
n <- 60L; j <- 8L
s <- sim2pl(n, j, 1L, 81L)
m <- matrix(1, n, j)
data <- list(y = advb_t(s$y), m = advb_t(m))
bru <- function(a, b, G) {
  g <- seq(-6, 6, length.out = G); h <- g[2] - g[1]
  lw <- rep(log(h), G); lw[c(1, G)] <- log(h / 2)
  pri <- dnorm(g, log = TRUE) + lw
  vapply(seq_len(n), \(i) { v <- pri; for (k in seq_len(j)) { eta <- a[k] * g - b[k]; v <- v + s$y[i, k] * eta - log1pexp(eta) }; lse(v) }, 0)
}
for (mult in c(10, 100, 1e4)) {
  a <- s$a * mult; b <- s$b
  par <- list(a = advb_t(a), b = advb_t(b))
  G <- if (mult >= 1e4) 2400001L else 240001L
  t1 <- -sum(bru(a, b, G)); t2 <- -sum(bru(a, b, as.integer(G * 0.6) + 1L))
  say("[a x %g] brute force %.8f | second grid %.8f | rel diff %.2e", mult, t1, t2, abs(t1 - t2) / abs(t1))
  for (q in c(15L, 61L)) {
    nd <- advb_nodes(1L, "mml", points = q)
    er <- advb_engine(lj1, data, n, 1L, nd)
    fr <- tryCatch(er$eval(par)$f, error = \(e) conditionMessage(e))
    fc <- tryCatch(advb_engine_cpp(lj1, data, 1L, nd, par)$eval(par)$f, error = \(e) conditionMessage(e))
    if (is.character(fr) || is.character(fc)) { say("[a x %g] points %d | R: %s | C++: %s", mult, q, format(fr), format(fc)); next }
    ok(sprintf("[a x %g] points %d engines agree and match brute force", mult, q), abs(fr - fc) / abs(fc) < 1e-6 && abs(fc - t1) / abs(t1) < 1e-5,
      sprintf("R %.6f | C++ %.6f | engine rel diff %.2e | R vs brute rel %.2e | C++ vs brute rel %.2e", fr, fc, abs(fr - fc) / abs(fc), abs(fr - t1) / abs(t1), abs(fc - t1) / abs(t1)))
    if (mult >= 1e4 && q == 15L) {
      # 每個單位：R 引擎找到的眾數 對 細格點上的真眾數
      g <- seq(-6, 6, length.out = 240001L)
      tm <- vapply(seq_len(n), \(i) { v <- dnorm(g, log = TRUE); for (k in seq_len(j)) { eta <- a[k] * g - b[k]; v <- v + s$y[i, k] * eta - log1pexp(eta) }; g[which.max(v)] }, 0)
      um <- as.numeric(er$state$u)
      say("[a x %g] R engine modes vs grid argmax: max abs diff %.3f | units off by more than 0.01: %d of %d", mult, max(abs(um - tm)), sum(abs(um - tm) > 0.01), n)
    }
  }
}
}

if (want("B")) {
cat("\n== B Poisson 大計數：C++ 擬合之後 units = TRUE 走 R 的 advb_solve()。只報告行為 ==\n")
ljP <- function(par, u, dat) {
  eta <- u * par$ls$exp() + par$b
  (dat$y$unsqueeze(2L) * eta - eta$exp() - dat$lf$unsqueeze(2L))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
set.seed(32)
n <- 120L; j <- 6L
bP <- c(7, 6, 5, -2, -3, -3.5); sP <- 0.7
th <- rnorm(n)
yP <- matrix(rpois(n * j, exp(outer(sP * th, rep(1, j)) + rep(bP, each = n))), n)
mod <- list(lj = ljP, par = list(b = advb_t(bP), ls = advb_t(log(sP))), data = list(y = advb_t(yP), lf = advb_t(lgamma(yP + 1))), d = 1L, points = 9L)
for (cfg in list(list(be = "cpp", se = FALSE, units = FALSE), list(be = "cpp", se = TRUE, units = FALSE), list(be = "cpp", se = TRUE, units = TRUE), list(be = "r", se = FALSE, units = FALSE))) {
  t0 <- proc.time()[[3]]
  r <- tryCatch({ f <- mod |> advb_setup(backend = cfg$be) |> advb_fit(se = cfg$se, units = cfg$units); sprintf("value %.6f | conv %d | backend %s%s", f$value, f$convergence, f$backend, if (cfg$se) sprintf(" | max SE %.4f", max(f$se)) else "") },
    error = \(e) paste("ERROR:", conditionMessage(e)))
  say("[Poisson large counts] backend %s, se %s, units %s -> %s | %.1f s", cfg$be, cfg$se, cfg$units, r, proc.time()[[3]] - t0)
}
u <- tryCatch(advb_units(ljP, mod$par, mod$data, 1L, advb_nodes(1L, "mml", points = 9L)), error = \(e) conditionMessage(e))
say("[Poisson large counts] advb_units at the true parameter values -> %s", if (is.character(u)) paste("ERROR:", u) else "ok")
# 梯度的尺度：眾數處的曲率
say("[Poisson large counts] curvature at the mode is about the sum of counts: median %.0f, max %.0f; the R solver stops when the step is below 1e-8 and then demands |gradient| < 1e-5 (absolute)", median(rowSums(yP)), max(rowSums(yP)))
}

if (want("C")) {
cat("\n== C 資訊矩陣不是正定時使用者看到什麼（N = 7，seed 5，2 維 2PL，24 個參數）。只報告行為 ==\n")
n <- 7L; j <- 12L; d <- 2L; seed <- 5L
s <- sim2pl(n, j, d, seed * 1000L + n)
lj <- make_lj2(s$L)
data <- list(y = advb_t(s$y), m = advb_t(matrix(1, n, j)))
set.seed(seed + 7L)
par <- list(a = advb_t(s$a * exp(rnorm(j, 0, 0.15))), b = advb_t(s$b + rnorm(j, 0, 0.2)))
msg <- NULL
fit <- withCallingHandlers(list(lj = lj, par = par, data = data, d = d, points = 9L) |> advb_setup() |> advb_fit(se = TRUE), warning = \(w) { msg <<- c(msg, conditionMessage(w)); invokeRestart("muffleWarning") })
H <- as.matrix(fit$engine$hess(fit$par))
ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
say("advb_fit(se = TRUE): conv %d | warnings: %s | eigenvalues of the information matrix: min %.4g, negative ones %d of %d | NaN SE %d | diag(vcov) < 0: %d | largest finite SE %.3g", fit$convergence,
  if (length(msg)) paste(unique(msg), collapse = " / ") else "none", min(ev), sum(ev < 0), length(ev), sum(is.nan(fit$se)), sum(diag(fit$vcov) < 0), max(fit$se, na.rm = TRUE))
say("advb_report on this fit: %s", try_msg(print(utils::head(advb_report(fit), 3), digits = 3)))
er <- advb_engine(lj, data, n, d, advb_nodes(d, "mml", points = 9L))
say("advb_se() (engine.R) on the same estimate: %s", try_msg(advb_se(er, fit$par)))
}

if (want("D")) {
cat("\n== D NaN 的起始值：C++ 引擎的訊息從哪裡來 ==\n")
n <- 60L; j <- 8L
s <- sim2pl(n, j, 1L, 81L)
data <- list(y = advb_t(s$y), m = advb_t(matrix(1, n, j)))
par <- list(a = advb_t(s$a), b = advb_t(s$b))
pn <- list(a = torch_tensor(replace(s$a, 2, NaN), dtype = advb_dt), b = advb_t(s$b))
nd <- advb_nodes(1L, "mml", points = 15L)
ec <- advb_engine_cpp(lj1, data, 1L, nd, par)
r <- tryCatch(withCallingHandlers(ec$eval(pn), error = \(e) { cat("call stack at the error:\n"); print(utils::head(sys.calls(), 12)) }), error = \(e) conditionMessage(e))
say("C++ eval at a NaN parameter: %s", format(r))
r2 <- tryCatch(withCallingHandlers(advb_engine(lj1, data, n, 1L, nd)$eval(pn), error = \(e) { cat("R engine, deepest call:\n"); print(utils::tail(sys.calls(), 4)[[1]]) }), error = \(e) conditionMessage(e))
say("R eval at a NaN parameter: %s", format(r2))
}

if (want("E")) {
cat("\n== E 高鑑別度資料用預設的 9 點擬合：估計值偏多少、求積檢查的 callback 會不會指出來 ==\n")
cat("   門檻：9 點的估計值與 61 點的估計值相差 < 0.1 SE 才算「預設點數夠用」；quad_check 的 shift_se 應該反映同一個量級\n")
set.seed(91)
n <- 500L; j <- 12L
a <- runif(j, 3, 6); b <- rnorm(j, 0, 1) * a
th <- rnorm(n)
y <- matrix(rbinom(n * j, 1, plogis(outer(th, a) - rep(b, each = n))), n)
data <- list(y = advb_t(y), m = advb_t(matrix(1, n, j)))
par <- list(a = advb_t(rep(1, j)), b = advb_t(rep(0, j)))
fits <- list()
for (q in c(9L, 15L, 61L)) {
  t0 <- proc.time()[[3]]
  fits[[as.character(q)]] <- list(lj = lj1, par = par, data = data, d = 1L, points = q) |> advb_setup() |> advb_fit(se = TRUE, callbacks = list(advb_callback_quad_check(extra = 2L)))
  f <- fits[[as.character(q)]]
  say("[high a 3-6, N 500] points %2d | value %.6f | conv %d | max a-hat %.2f | quad_check shift_se %.4f (points %d -> %d) | %.1f s", q, f$value, f$convergence, max(as.numeric(f$par$a)), f$records$quad_check$shift_se,
    f$records$quad_check$points[1], f$records$quad_check$points[2], proc.time()[[3]] - t0)
}
ref <- fits[["61"]]
bt <- brute2pl(y, matrix(1, n, j), as.numeric(ref$par$a), as.numeric(ref$par$b), matrix(1, j, 1), G = 16001L)
say("[high a 3-6, N 500] 61-point value vs brute force at the 61-point estimate: rel %.2e", abs(ref$value + sum(bt$lm)) / abs(ref$value))
for (q in c("9", "15")) {
  dz <- (advb_pack(fits[[q]]$par) - advb_pack(ref$par)) / ref$se
  ok(sprintf("[high a 3-6, N 500] estimates at %s points within 0.1 SE of the 61-point estimates", q), max(abs(dz)) < 0.1, sprintf("max |diff| / SE %.3f | objective diff %.4f | SE max rel diff %.3f | quad_check said %.4f",
    max(abs(dz)), fits[[q]]$value - ref$value, max(abs(fits[[q]]$se / ref$se - 1)), fits[[q]]$records$quad_check$shift_se))
}
}

if (want("F")) {
cat("\n== F 雙峰後驗下的單位後驗（advb_units），t 分配的結果。只報告 ==\n")
nu <- 3
ljT <- function(par, u, dat) {
  r <- (dat$y$unsqueeze(2L) - par$b - par$ll$exp() * u) / par$lsg$exp()
  (lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * log(nu * pi) - par$lsg - 0.5 * (nu + 1) * torch_log1p(r$pow(2) / nu))$sum(dim = 3L) - 0.5 * u$pow(2)$sum(dim = 3L) - 0.5 * log(2 * pi)
}
yB <- cbind(c(-3, -3, -4, -2), c(3, 3.9, 4, 2))
parB <- list(b = advb_t(c(0, 0)), ll = advb_t(0), lsg = advb_t(log(0.5)))
g <- seq(-12, 12, length.out = 40001L)
tr <- t(vapply(1:4, \(i) { v <- dnorm(g, log = TRUE) + dt((yB[i, 1] - g) / 0.5, nu, log = TRUE) + dt((yB[i, 2] - g) / 0.5, nu, log = TRUE); p <- exp(v - max(v)); p <- p / sum(p); mu <- sum(p * g); c(mu, sqrt(sum(p * g^2) - mu^2)) }, numeric(2)))
for (q in c(9L, 21L, 61L)) {
  u <- tryCatch(advb_units(ljT, parB, list(y = advb_t(yB)), 1L, advb_nodes(1L, "mml", points = q)), error = \(e) conditionMessage(e))
  if (is.character(u)) { say("[bimodal] points %d advb_units: ERROR: %s", q, u); next }
  say("[bimodal] points %2d | posterior mean: engine %s | truth %s || sd: engine %s | truth %s", q, paste(sprintf("%.3f", as.numeric(u$mean)), collapse = " "), paste(sprintf("%.3f", tr[, 1]), collapse = " "),
    paste(sprintf("%.3f", as.numeric(u$sd)), collapse = " "), paste(sprintf("%.3f", tr[, 2]), collapse = " "))
}
u3 <- tryCatch(advb_units(ljT, parB, list(y = advb_t(yB[1:3, ])), 1L, advb_nodes(1L, "mml", points = 21L)), error = \(e) conditionMessage(e))
if (!is.character(u3)) say("[bimodal] without the exactly symmetric unit, 21 points | mean: engine %s | truth %s || sd: engine %s | truth %s", paste(sprintf("%.3f", as.numeric(u3$mean)), collapse = " "), paste(sprintf("%.3f", tr[1:3, 1]), collapse = " "),
  paste(sprintf("%.3f", as.numeric(u3$sd)), collapse = " "), paste(sprintf("%.3f", tr[1:3, 2]), collapse = " ")) else say("[bimodal] 3 units: ERROR: %s", u3)
}
