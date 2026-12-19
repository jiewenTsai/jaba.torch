# 追查 A：C++ 引擎從多大的鑑別度開始和真值分開。1 維 2PL，N 60，J 8，a = 真值（0.8 到 2）乘一個倍數。15 點
# 門檻：引擎之間值相對差 < 1e-6。另外報告每個引擎對暴力積分的相對差，以及去掉哪些單位之後兩個引擎一致
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
n <- 60L; j <- 8L
s <- sim2pl(n, j, 1L, 81L)
m <- matrix(1, n, j)
bru <- function(a, b, G = 2400001L) {
  g <- seq(-6, 6, length.out = G); h <- g[2] - g[1]
  lw <- rep(log(h), G); lw[c(1, G)] <- log(h / 2)
  pri <- dnorm(g, log = TRUE) + lw
  vapply(seq_len(n), \(i) { v <- pri; for (k in seq_len(j)) { eta <- a[k] * g - b[k]; v <- v + s$y[i, k] * eta - log1pexp(eta) }; lse(v) }, 0)
}
nd <- advb_nodes(1L, "mml", points = 15L)
for (mult in c(30, 100, 300, 1000, 3000, 1e4)) {
  a <- s$a * mult; b <- s$b
  par <- list(a = advb_t(a), b = advb_t(b))
  lm <- bru(a, b)
  # 每個單位各自算（一個單位一個引擎），看是哪些單位不同
  one <- function(i, cpp) {
    di <- list(y = advb_t(s$y[i, , drop = FALSE]), m = advb_t(m[i, , drop = FALSE]))
    tryCatch(if (cpp) advb_engine_cpp(lj1, di, 1L, nd, par)$eval(par, grad = FALSE)$f else advb_engine(lj1, di, 1L, 1L, nd)$eval(par, grad = FALSE)$f, error = \(e) NA_real_)
  }
  fr <- vapply(seq_len(n), one, 0, cpp = FALSE); fc <- vapply(seq_len(n), one, 0, cpp = TRUE)
  bad <- which(abs(fc - fr) > 1e-6 * (1 + abs(fr)))
  say("[a x %5g, a from %.0f to %.0f] total: R %.6f | C++ %.6f | brute %.6f | R vs brute rel %.2e | C++ vs brute rel %.2e | units where the engines differ: %d of %d | errors R %d, C++ %d", mult, min(a), max(a),
    sum(fr), sum(fc), -sum(lm), abs(sum(fr) + sum(lm)) / abs(sum(lm)), abs(sum(fc) + sum(lm)) / abs(sum(lm)), length(bad), n, sum(is.na(fr)), sum(is.na(fc)))
  if (length(bad)) for (i in utils::head(bad, 4)) say("     unit %2d | responses %s | -log marginal: R %.6f | C++ %.6f | brute %.6f", i, paste(s$y[i, ], collapse = ""), fr[i], fc[i], -lm[i])
  ok(sprintf("[a x %g] engines agree unit by unit", mult), length(bad) == 0L && !anyNA(fr) && !anyNA(fc))
}
say("item thresholds b/a at mult 1: %s", paste(sprintf("%.2f", s$b / s$a), collapse = " "))
