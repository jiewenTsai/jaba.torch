# 雙因素模式：特定因素用固定節點積掉，求積檢查也要加多這些節點
test_that("quad_check refines the specific factors: 5 points warn, 21 do not", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 200L; G <- 3L; nt <- 8L; J <- G * nt; g <- rep(seq_len(G), each = nt)
  th <- rnorm(N); sp <- matrix(rnorm(N * G), N); d <- expand.grid(person = seq_len(N), item = seq_len(J)); b <- rep(seq(-1.5, 1.5, length.out = nt), G)
  d$y <- rbinom(nrow(d), 1, plogis(1.2 * th[d$person] + 2 * sp[cbind(d$person, g[d$item])] - b[d$item]))
  dat <- c(as.list(d), N = N, J = J, G = G, list(t = g))
  m <- jaba_model({ b ~ normal(0, 3, dim = J); a ~ lognormal(0, 1); as ~ lognormal(0, 1)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 15); s ~ normal(0, 1, dim = c(N, G)) |> quadrature(points = QS)
    y ~ bernoulli(logit = a * theta[person] + as * s[person, t[item]] - b[item], observed = TRUE) })
  # 5 點時訊息矩陣也不是正定，另有一個警告
  suppressWarnings(expect_warning(f5 <- jaba_fit(m, c(dat, QS = 5L), method = "mml", threads = 2L), "17 points and 11 points for `s`"))
  expect_no_warning(f21 <- jaba_fit(m, c(dat, QS = 21L), method = "mml", threads = 2L))
  expect_true(f5$records$quad_check$warned)
  expect_false(f21$records$quad_check$warned)
  # 節點固定的逐列 Hessian 在這裡要好幾 GB 的記憶體
  expect_identical(f21$records$hessian, "exact")
  expect_true(all(is.finite(f21$se)))
  # 目標值和手算的積分比：每一組對 s 用細格點，再對 theta 用細格點
  exact <- function(p) {
    bb <- p[grep("^b\\[", names(p))]
    tg <- seq(-6, 6, length.out = 121L); sg <- seq(-7, 7, length.out = 141L); Y <- matrix(d$y, N)
    lt <- matrix(dnorm(tg, log = TRUE) + log(tg[2] - tg[1]), N, length(tg), byrow = TRUE)
    for (k in seq_len(G)) {
      it <- which(g == k)
      for (q in seq_along(tg)) {
        eta <- outer(p[["as"]] * sg + p[["a"]] * tg[q], bb[it], `-`)
        l <- Y[, it] %*% t(plogis(eta, log.p = TRUE)) + (1 - Y[, it]) %*% t(plogis(-eta, log.p = TRUE))
        mx <- apply(l, 1, max)
        lt[, q] <- lt[, q] + mx + log(exp(l - mx) %*% (dnorm(sg) * (sg[2] - sg[1])))
      }
    }
    -sum(log(rowSums(exp(lt))))
  }
  expect_equal(f21$value, exact(coef(f21)), tolerance = 1e-5)
  v <- f5$records$quad_check$value
  e5 <- exact(coef(f5))
  expect_lt(abs(v[2] - e5), abs(v[1] - e5))
})
