# 測試 2：其他種子與樣本數。2 維 2PL（有跨維負荷），完整資料與 20% 遺漏交替
# 門檻（先定）：
#   T2a R 引擎對 C++ 引擎（9 點）：值相對差 < 1e-6，梯度相對差 < 1e-6
#   T2b 塊的大小不影響結果（最後一塊 1 個單位、塊 > N、塊 = 1）：值相對差 < 1e-10，梯度相對差 < 1e-8
#   T2c C++ 15 點對暴力積分（161x161，[-8,8]）：值相對差 < 1e-6
#   T2d N = 7、50 經流程層擬合（se = TRUE）：只報告行為（收斂碼、SE、訊息）
source("<repos>/jaba.torch/exp-advb/review2/m6_common.R")
j <- 12L; d <- 2L
last1 <- c(`7` = 3L, `50` = 7L, `301` = 100L, `1999` = 999L)   # 這些塊的大小讓最後一塊剩 1 個單位
nd9 <- advb_nodes(d, "mml", points = 9L)
nd15 <- advb_nodes(d, "mml", points = 15L)
worst <- c(a = 0, b = 0, c = 0)
for (n in c(7L, 50L, 301L, 1999L)) for (seed in 1:5) {
  s <- sim2pl(n, j, d, seed * 1000L + n)
  m <- if (seed %% 2L == 0L) { set.seed(seed); matrix(as.numeric(runif(n * j) > 0.2), n) } else matrix(1, n, j)
  lj <- make_lj2(s$L)
  yf <- s$y; yf[m == 0] <- 0
  data <- list(y = advb_t(yf), m = advb_t(m))
  set.seed(seed + 7L)
  a0 <- s$a * exp(rnorm(j, 0, 0.15)); b0 <- s$b + rnorm(j, 0, 0.2)
  par <- list(a = advb_t(a0), b = advb_t(b0))
  ck <- last1[[as.character(n)]]
  t0 <- proc.time()[[3]]
  r <- tryCatch({
    A <- cmp_eng(lj, data, n, d, nd9, par, chunk_r = ck, chunk_c = ck)            # 最後一塊 1 個單位
    B <- cmp_eng(lj, data, n, d, nd9, par, chunk_r = n + 5L, chunk_c = n + 5L)    # 塊 > N
    c1 <- if (n <= 301L) advb_engine_cpp(lj, data, d, nd9, par, chunk = 1L)$eval(par) else NULL   # 塊 = 1
    r1 <- if (n <= 50L) advb_engine(lj, data, n, d, nd9, chunk = 1L)$eval(par) else NULL
    list(A = A, B = B, c1 = c1, r1 = r1)
  }, error = \(e) conditionMessage(e))
  tag <- sprintf("[N=%d seed=%d miss=%s chunk=%d]", n, seed, if (seed %% 2L == 0L) "20%" else "0", ck)
  if (is.character(r)) { ok(paste(tag, "engines"), FALSE, r); next }
  A <- r$A; B <- r$B
  ee <- max(A$vrel, B$vrel); eg <- max(A$grel, B$grel)
  fs <- c(A$fr, A$fc, B$fr, B$fc, r$c1$f, r$r1$f)
  gs <- list(A$gr, A$gc, B$gr, B$gc, r$c1$g, if (!is.null(r$r1)) advb_pack(r$r1$g_par))
  gs <- gs[!vapply(gs, is.null, NA)]
  cv <- (max(fs) - min(fs)) / abs(fs[1]); cg <- max(vapply(gs, \(g) md(g, gs[[1]]), 0)) / (1 + max(abs(gs[[1]])))
  ok(paste(tag, "T2a R vs C++"), ee < 1e-6 && eg < 1e-6, sprintf("value rel %.2e | grad rel %.2e | value %.8f | %.1f s", ee, eg, A$fc, proc.time()[[3]] - t0))
  ok(paste(tag, "T2b chunk size does not matter"), cv < 1e-10 && cg < 1e-8, sprintf("%d configurations | value spread rel %.2e | grad spread rel %.2e", length(fs), cv, cg))
  bt <- brute2pl(s$y, m, a0, b0, s$L, G = 161L)
  f15 <- advb_engine_cpp(lj, data, d, nd15, par, chunk = ck)$eval(par, grad = FALSE)$f
  e15 <- abs(f15 + sum(bt$lm)) / abs(f15); e9 <- abs(A$fc + sum(bt$lm)) / abs(f15)
  ok(paste(tag, "T2c C++ 15 points vs brute force"), e15 < 1e-6, sprintf("15 points rel %.2e | 9 points rel %.2e | brute %.8f", e15, e9, -sum(bt$lm)))
  worst <- pmax(worst, c(max(ee, eg), max(cv, cg), e15))
  if (n <= 50L) {
    msg <- NULL
    fit <- withCallingHandlers(tryCatch(list(lj = lj, par = par, data = data, d = d, points = 9L) |> advb_setup() |> advb_fit(se = TRUE, units = TRUE), error = \(e) conditionMessage(e)),
      warning = \(w) { msg <<- c(msg, conditionMessage(w)); invokeRestart("muffleWarning") })
    if (is.character(fit)) say("%s T2d flow fit: ERROR: %s", tag, fit) else {
      ev <- tryCatch(min(eigen(solve(fit$vcov), symmetric = TRUE, only.values = TRUE)$values), error = \(e) NA)
      say("%s T2d flow fit: value %.4f | conv %d | max |a| %.2f | max |b| %.2f | SE range %.3g to %.3g | NaN SE %d | min eig of information %.3g | units sd finite %s | warnings: %s", tag, fit$value, fit$convergence,
        max(abs(as.numeric(fit$par$a))), max(abs(as.numeric(fit$par$b))), min(fit$se, na.rm = TRUE), max(fit$se, na.rm = TRUE), sum(!is.finite(fit$se)), ev,
        all(is.finite(as.matrix(fit$units$sd))), if (length(msg)) paste(unique(msg), collapse = " / ") else "none")
    }
  }
}
say("WORST over all: engine-vs-engine %.2e | chunk spread %.2e | 15 points vs brute %.2e", worst[1], worst[2], worst[3])
