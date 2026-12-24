# 因子當索引：參數元素用因子的水準命名。整數碼照水準的順序，不是資料裡出現的順序，
# 所以 a[1] 不一定是第一題（試跑意見第 13 項）

test_that("a factor index names the elements by its levels, and the estimates follow the labels", {
  skip_if_not_installed("torch")
  set.seed(1)
  N <- 150L; J <- 5L
  a0 <- c(1.2, 0.8, 1.5, 1.0, 0.6); b0 <- c(-1, 0.5, 0, 1, -0.5)
  th <- rnorm(N)
  d <- expand.grid(p = seq_len(N), i = seq_len(J))
  d$y <- rbinom(nrow(d), 1L, plogis(a0[d$i] * (th[d$p] - b0[d$i])))
  # 第 1 題叫 q_e：水準排序後它是第 5 個
  lv <- c("q_e", "q_d", "q_c", "q_b", "q_a")
  d$item <- factor(lv[d$i], levels = sort(lv))
  m <- jaba_model({
    a ~ lognormal(0, 1, dim = J)
    b ~ normal(0, 5, dim = J)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ bernoulli(logit = a[item] * (theta[p] - b[item]), observed = TRUE)
  })
  f_fac <- jaba_fit(m, list(y = d$y, item = d$item, p = d$p, N = N, J = J), method = "mml", threads = 1L)
  f_int <- jaba_fit(m, list(y = d$y, item = d$i, p = d$p, N = N, J = J), method = "mml", threads = 1L)
  cf <- coef(f_fac); ci <- coef(f_int)
  expect_identical(names(cf), c(paste0("a[", sort(lv), "]"), paste0("b[", sort(lv), "]")))
  expect_identical(names(ci), c(paste0("a[", 1:5, "]"), paste0("b[", 1:5, "]")))
  # 同一題在兩種寫法下估計值相同：a[q_e] 是第 1 題
  expect_equal(unname(cf[paste0("a[", lv, "]")]), unname(ci[paste0("a[", 1:5, "]")]), tolerance = 1e-4)
  expect_equal(unname(cf[paste0("b[", lv, "]")]), unname(ci[paste0("b[", 1:5, "]")]), tolerance = 1e-4)
  expect_equal(as.numeric(logLik(f_fac)), as.numeric(logLik(f_int)), tolerance = 1e-6)
  # 用標籤指定剖面的元素
  pr <- jaba_profile(f_fac, "a[q_c]", n_points = 3L)
  pi <- jaba_profile(f_int, "a[3]", n_points = 3L)
  expect_true(is.finite(pr$estimate))
  expect_equal(pr$estimate, pi$estimate, tolerance = 1e-4)
  expect_equal(pr$estimate, unname(cf["a[q_c]"]), tolerance = 1e-4)
})

test_that("coords label the elements as well", {
  skip_if_not_installed("torch")
  set.seed(2)
  G <- 3L; n <- 60L
  g <- rep(seq_len(G), each = n / G)
  y <- rnorm(n, c(-1, 0, 2)[g], 1)
  m <- jaba_model({
    mu ~ normal(0, 5, dim = "school")
    s ~ half_normal(2)
    y ~ normal(mu[g], s, observed = TRUE)
  })
  f <- jaba_fit(m, list(y = y, g = g), coords = list(school = c("north", "mid", "south")), threads = 1L)
  expect_identical(names(coef(f))[1:3], c("mu[north]", "mu[mid]", "mu[south]"))
})
