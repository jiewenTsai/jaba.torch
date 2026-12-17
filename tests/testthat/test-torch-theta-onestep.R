# TD198 A1：θ 層一步帶圖 Newton（options(jaba.torch.theta_onestep = TRUE)）。中心與尺度隨 φ 可微，
# gr 是自適應 AGHQ 目標（每次在目前 φ 重解中心）的精確梯度；估計值與凍結中心版相差求積誤差同階
test_that("theta one-step: gradient of the adaptive objective is exact and the fit matches the frozen-centre fit", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  old <- options(jaba.torch.linpred = FALSE, jaba.torch.louis = FALSE, jaba.torch.jit = FALSE, jaba.torch.theta_onestep = FALSE)
  on.exit(options(old), add = TRUE)
  Y <- mirt::expand.table(mirt::LSAT7)
  d <- expand.grid(person = seq_len(nrow(Y)), item = seq_len(ncol(Y)))
  dat <- list(N = nrow(Y), J = ncol(Y), person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f0 <- jaba_fit(m, dat, method = "ml")
  options(jaba.torch.theta_onestep = TRUE)
  f1 <- jaba_fit(m, dat, method = "ml")
  se0 <- sqrt(diag(f0$vcov))
  expect_lt(max(abs(f1$par - f0$par) / se0), 0.01)
  expect_lt(max(abs(sqrt(diag(f1$vcov)) / se0 - 1)), 0.01)
  o <- f1$objective
  p <- unname(as.numeric(f1$par)) + 0.1
  g <- o$gr(p)
  h <- 1e-5
  gfd <- vapply(seq_along(p), function(k) {
    e <- replace(numeric(length(p)), k, h)
    (o$fn(p + e) - o$fn(p - e)) / (2 * h)
  }, numeric(1))
  expect_lt(max(abs(g - gfd)), 1e-5)
})

# TD200：jaba_fit() 預設補一步精確修正。修正後自適應目標的精確梯度換算成位移要可忽略
test_that("jaba_fit applies the exact centre correction by default, and skips it when it should", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(20261217)
  N <- 200L
  J <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  th <- rnorm(N)
  dat <- list(N = N, J = J, person = g$person, item = g$item,
    y = rbinom(N * J, 1, plogis(1.2 * th[g$person] + seq(-1, 1, length.out = J)[g$item])))
  m <- jaba_model({
    a ~ normal(1, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 7)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f1 <- suppressWarnings(jaba_fit(m, dat, method = "map"))
  expect_true(f1$theta_correct$applied)
  expect_lt(f1$theta_correct$shift_se, 0.1)
  old <- options(jaba.torch.theta_onestep = TRUE, jaba.torch.jit = FALSE)
  o <- as_objective(m, dat, he_mode = "none")
  p <- as.numeric(f1$par)
  invisible(o$fn(p))
  g1 <- as.numeric(o$gr(p))
  options(old)
  expect_lt(max(abs(f1$vcov %*% g1) / sqrt(diag(f1$vcov))), 1e-4)

  old <- options(jaba.torch.theta_correct = FALSE)
  f0 <- suppressWarnings(jaba_fit(m, dat, method = "map"))
  options(old)
  expect_null(f0$theta_correct)
  expect_lt(max(abs(f1$par - f0$par) / sqrt(diag(f0$vcov))), 0.1)

  up <- rep(Inf, length(f0$par))
  up[1] <- as.numeric(f0$par)[1] - 0.2
  fb <- suppressWarnings(jaba_fit(m, dat, method = "map", upper = up))
  expect_false(fb$theta_correct$applied)
  expect_match(fb$theta_correct$reason, "bound")
})

# TE178：矩陣先驗 dim = c(N, D) 的整批求值、節點分塊累加，都要和原本的路徑同值
test_that("chunked node accumulation equals the full graph, with a matrix prior batched over nodes", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  N <- 40L
  J <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  th <- matrix(rnorm(2 * N), N)
  dat <- list(N = N, J = J, person = g$person, item = g$item,
    y = rbinom(N * J, 1, plogis(th[g$person, 1] + 0.5 * th[g$person, 2])))
  m <- jaba_model({
    a ~ normal(1, 1, dim = J)
    b ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = c(N, 2)) |> integrate(points = 5)
    y ~ bernoulli(logit = a[item] * theta[person, 1] + 0.5 * theta[person, 2] + b[item])
  })
  full <- as_objective(m, dat, he_mode = "none")
  chunk <- withr::with_options(list(jaba.torch.chunk_rows = N * J * 7), as_objective(m, dat, he_mode = "none"))
  expect_null(full$env$theta_chunked)
  expect_true(chunk$env$theta_chunked)
  p <- as.numeric(full$par) + 0.1
  full$refresh_centers(p)
  chunk$refresh_centers(p)
  expect_equal(chunk$fn(p), full$fn(p), tolerance = 1e-12)
  expect_equal(chunk$gr(p), full$gr(p), tolerance = 1e-10)
  # 對獨立寫的乘積 GH（同一組節點 5 × 5，非自適應）
  o <- as_objective(m, dat, bayes = FALSE, adaptive = FALSE, he_mode = "none")
  a <- p[names(full$par) == "a"]
  b <- p[names(full$par) == "b"]
  gh <- lumos::lumos_ghq_1d(5L)
  z <- as.matrix(expand.grid(gh$nodes, gh$nodes))
  w <- as.vector(outer(gh$weights, gh$weights))
  Y <- matrix(dat$y, N)
  ll <- sapply(seq_len(nrow(z)), \(q) {
    eta <- a * z[q, 1] + 0.5 * z[q, 2] + b
    as.vector(Y %*% plogis(eta, log.p = TRUE) + (1 - Y) %*% plogis(-eta, log.p = TRUE))
  })
  expect_equal(o$fn(p), -sum(log(exp(ll) %*% w)), tolerance = 1e-8)
})
