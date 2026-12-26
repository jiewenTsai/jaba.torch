# 各單位讀不同元素（每人答不同題）時，jaba.torch 用 lumos_index_select() 取元素（0.5.2 前是 one-hot 乘法）
test_that("different items per person: same as the one-hot version, and close to a direct computation", {
  skip_if_not_installed("lumos")
  set.seed(7); N <- 200L; J <- 15L; R <- 8L
  it <- as.vector(sapply(seq_len(N), \(i) sort(sample.int(J, R)))); pe <- rep(seq_len(N), each = R)
  a <- exp(rnorm(J, 0, .3)); b <- rnorm(J); th <- rnorm(N)
  y <- rbinom(N * R, 1, plogis(a[it] * th[pe] - b[it]))
  fit_pts <- function(pts) {
    m <- eval(bquote(jaba.ir::jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J)
      theta ~ normal(0, 1, dim = N) |> quadrature(points = .(pts))
      y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) })))
    # 這份資料的 a 會估到極端值，預設檢查會提醒（下一個測試專門測提醒），這裡只看數值
    suppressWarnings(jaba_fit(m, list(N = N, J = J, person = pe, item = it, y = y), method = "mml", se = FALSE, threads = 1L))
  }
  # 0.5.1（one-hot）在同一份資料、21 點時的值。a[9] 的方向很平，停在哪裡看平台（x86 Linux 差 8e-5）
  expect_equal(as.numeric(logLik(fit_pts(21L))), -932.787574, tolerance = 1e-6)
  # 61 點時和逐人手算（61 點 Gauss-Hermite）相差不到 0.02；索引錯了會差很多。
  # 這份資料每題只有約 100 個作答，MML（無先驗）把第 9 題的 a 估到 10 左右（真值 0.81），答題曲線近乎階梯，
  # 所以要 61 點才準（21 點差 0.16）。真值參數下 21 點的誤差是 1e-11（實驗紀錄 E14）
  f <- fit_pts(61L)
  aa <- exp(as.numeric(f$par$a)); bb <- as.numeric(f$par$b)  # a 在對數尺度
  gh <- lumos::lumos_ghq_1d(61L)
  ll <- sum(vapply(seq_len(N), \(i) {
    k <- which(pe == i)
    log(sum(gh$weights * vapply(gh$nodes, \(z) prod(dbinom(y[k], 1, plogis(aa[it[k]] * z - bb[it[k]]))), 0)))
  }, 0))
  expect_lt(abs(as.numeric(logLik(f)) - ll), 0.02)
})

test_that("default checks: steep and near-zero slopes and a failed information matrix are reported", {
  skip_if_not_installed("lumos")
  set.seed(7); N <- 200L; J <- 15L; R <- 8L
  it <- as.vector(sapply(seq_len(N), \(i) sort(sample.int(J, R)))); pe <- rep(seq_len(N), each = R)
  a <- exp(rnorm(J, 0, .3)); b <- rnorm(J); th <- rnorm(N)
  y <- rbinom(N * R, 1, plogis(a[it] * th[pe] - b[it]))
  d <- list(N = N, J = J, person = pe, item = it, y = y)
  m <- jaba.ir::jaba_model({ a ~ lognormal(0, 0.5, dim = J); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) })
  w <- character()
  f <- withCallingHandlers(jaba_fit(m, d, method = "mml", threads = 1L),
    warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  expect_true(any(grepl("steep effect of the latent variable (a[9] =", w, fixed = TRUE)))
  expect_true(any(grepl("near zero (a[4] =", w, fixed = TRUE)))
  # a[4] 到 0：log a[4] 沒有資訊，它的標準誤很大，但是其他參數的標準誤是對的（和把 a[4] 固定在 0 附近的擬合相同）。
  # a[9] 太陡，21 個點不夠：另有積分不準的警告
  if (lumos::lumos_ad_available()) {
    expect_true(any(grepl("the integral over `theta` is wrong at the estimates", w, fixed = TRUE)))
    expect_identical(f$records$quad_check$se, "ok")
    expect_gt(f$se[[4]], 100)
    m4 <- jaba.ir::jaba_model({ a ~ lognormal(0, 0.5, dim = J) |> fix(v); b ~ normal(0, 2, dim = J)
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 21)
      y ~ bernoulli(logit = a[item] * theta[person] - b[item], observed = TRUE) })
    f4 <- suppressMessages(suppressWarnings(jaba_fit(m4, c(d, list(v = replace(rep(NA_real_, J), 4, 1e-6))), method = "mml", threads = 1L)))
    expect_equal(unname(f$se[-4]), unname(f4$se[f4$se > 0]), tolerance = 5e-3)
  }
  # 真的不能識別的模式：截距和難度分不開
  m0 <- jaba.ir::jaba_model({ m0 ~ normal(0, 5); b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = m0 + theta[person] - b[item], observed = TRUE) })
  w0 <- capture_warnings(f0 <- jaba_fit(m0, d, method = "mml", threads = 1L))
  expect_true(any(grepl("the information matrix is not positive definite (1 eigenvalue", w0, fixed = TRUE)))
  expect_true(any(grepl("quadrature check: the information matrix is not positive definite", w0, fixed = TRUE)))
  expect_identical(f0$records$quad_check$se, "not positive definite")
  expect_null(f0$se)
  # 有先驗（MAP）時沒有提醒；checks = FALSE 時不做
  expect_no_warning(g <- jaba_fit(m, d, method = "map", threads = 1L))
  expect_false(g$records$quad_check$warned)
  expect_null(suppressWarnings(jaba_fit(m, d, method = "mml", threads = 1L, checks = FALSE))$records$latent_slope)
})
