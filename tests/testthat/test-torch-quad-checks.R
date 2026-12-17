# integrate() 的求積檢查（2026-12-13 探測 D、G4、G8 與 40474ef 的多維索引）

test_that("2D integrate with a per-unit outcome indexed th[pid, k] matches hand Gauss-Hermite", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  set.seed(5)
  N <- 40L
  J <- 4L
  th <- matrix(rnorm(N * 2), N, 2)
  dim_i <- c(1L, 1L, 2L, 2L)
  Y <- matrix(rbinom(N * J, 1, plogis(th[, dim_i])), N, J)
  # 每人一列的結果；欄索引 k 長度剛好等於 n_unit
  k <- rep(1:2, length.out = N)
  z <- th[cbind(seq_len(N), k)] * 0.8 + rnorm(N, 0, 0.6)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, person = g$person, dd = dim_i[g$item], y = as.vector(Y), z = z, pid = seq_len(N), k = k,
    zero = c(0, 0), I2 = diag(2))
  m <- jaba_model({
    b1 ~ normal(0, 5)
    s ~ half_normal(3)
    th ~ multi_normal(zero, cov = I2, dim = N) |> integrate(points = 15)
    y ~ bernoulli(logit = th[person, dd])
    z ~ normal(b1 * th[pid, k], s)
  })
  q <- c(0.8, 0.6)
  gh <- statmod::gauss.quad.prob(31, "normal")
  G <- as.matrix(expand.grid(gh$nodes, gh$nodes))
  W <- as.vector(outer(gh$weights, gh$weights))
  A <- sapply(seq_len(nrow(G)), \(r) {
    eta <- matrix(G[r, dim_i], N, J, byrow = TRUE)
    rowSums(Y * plogis(eta, log.p = TRUE) + (1 - Y) * plogis(eta, log.p = TRUE, lower.tail = FALSE)) +
      dnorm(z, q[1] * G[r, k], q[2], log = TRUE)
  }) + matrix(log(W), N, nrow(G), byrow = TRUE)
  mx <- apply(A, 1, max)
  hand <- -sum(mx + log(rowSums(exp(A - mx))))
  ob <- as_objective(m, dat, bayes = FALSE)
  expect_lt(abs(ob$fn(q) - hand), 1e-5)
})

test_that("default integrate() rule is the product rule with default_quad_points(d)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(6)
  N <- 20L
  th <- matrix(rnorm(N * 3), N, 3)
  g <- expand.grid(person = seq_len(N), item = 1:3)
  dat <- list(N = N, person = g$person, dd = g$item, y = rbinom(nrow(g), 1, plogis(th[cbind(g$person, g$item)])),
    zero = rep(0, 3), I3 = diag(3))
  m <- jaba_model({
    b ~ normal(0, 3)
    th ~ multi_normal(zero, cov = I3, dim = N) |> integrate()
    y ~ bernoulli(logit = th[person, dd] - b)
  })
  ob <- suppressMessages(as_objective(m, dat, bayes = FALSE))
  expect_identical(ob$env$quad_info$rule, "product")
  expect_equal(ob$env$quad_info$points, default_quad_points(3))
  expect_equal(ob$env$quad_info$Q, default_quad_points(3)^3)
})

test_that("jaba_fit warns when the integrate() objective changes between q and 2q points", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  m2 <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 2)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  expect_warning(f2 <- jaba_fit(m2, dat, method = "ml"), "would move by up to")
  expect_false(f2$quad_check$ok)
  expect_identical(f2$quad_check$criterion, "shift")
  expect_gt(f2$quad_check$shift_se, 0.1)
  expect_identical(f2$quad_check$q2, 4L)
  expect_equal(f2$quad_check$diff_q_fit, f2$quad_check$nll_q - f2$quad_check$nll_fit)
  expect_equal(f2$quad_check$diff_2q_q, f2$quad_check$nll_2q - f2$quad_check$nll_q)
  m10 <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  f10 <- jaba_fit(m10, dat, method = "ml")
  expect_true(f10$quad_check$ok)
  expect_lt(abs(f10$quad_check$nll_q - f10$quad_check$nll_2q), 0.1)
  expect_lt(f10$quad_check$shift_se, 0.1)
})

# F1（12-15 科學組）：以前用 |nll_q − nll_2q| 判，估計值只移 0.02 SE 也會警告。現在用 2q 目標函數的一步 Newton
# 位移 ÷ SE。LSAT7 5 點：nll 差 0.18 但位移 0.08 SE（實際重配 10 點是 0.09 SE），只發 logLik 的訊息
test_that("quad check judges the 2q shift in SE units; a logLik-only change gives a message, not a flag", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  mk <- function(P) eval(bquote(jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = .(P))
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })))
  # 關掉一步修正：開著時 5 點的位移是 0.1003 SE（實際重配 0.1088），剛好跨過 0.1，測不到「只發 logLik 訊息」這條路
  withr::local_options(jaba.torch.theta_correct = FALSE)
  expect_message(f5 <- jaba_fit(mk(5), dat, method = "ml"), "estimates are stable")
  qc <- f5$quad_check
  expect_true(qc$ok)
  expect_false(qc$loglik_ok)
  expect_gt(abs(qc$diff_2q_q), 0.1)
  expect_lt(qc$shift_se, 0.1)
  expect_false(isTRUE(f5$boundary_flag))
  # 一步 Newton 對照實際用 10 點重配
  f10 <- suppressMessages(jaba_fit(mk(10), dat, method = "ml"))
  se <- sqrt(diag(f5$vcov))
  expect_lt(max(abs((f10$par - f5$par) / se - qc$shift / se)), 0.03)
  # 沒有 Hessian（se = FALSE）時退回 nll 差的判準：同一個 5 點模型會警告
  expect_warning(f5n <- jaba_fit(mk(5), dat, method = "ml", se = FALSE), "not stable at the estimate")
  expect_identical(f5n$quad_check$criterion, "nll")
  expect_false(f5n$quad_check$ok)
})

test_that("jaba_check rejects a laplace() variable whose distribution depends on an integrate() variable", {
  skip_if_no_torch()
  dat <- list(y = c(1, 0, 1, 1, 0, 1), person = rep(1:3, 2), item = rep(1:2, each = 3), n = 3L, J = 2L)
  m <- jaba_model({
    b ~ normal(0, 3, dim = J)
    su ~ half_normal(2)
    theta ~ normal(0, 1, dim = n) |> integrate()
    u ~ normal(theta, su, dim = n) |> laplace()
    y ~ bernoulli(logit = u[person] - b[item])
  })
  expect_error(jaba_check(m, dat), "depends on `theta` \\(\\|> integrate\\(\\)\\)")
})

test_that("jaba_check gives no misleading spelling hint for a malformed pipe", {
  skip_if_no_torch()
  dat <- list(y = c(1, 0, 1), person = 1:3, n = 3L)
  expect_error(
    jaba_check(jaba_model({
      theta ~ normal(0, 1, dim = n) |> integrate() |> laplace()
      y ~ bernoulli(logit = theta[person])
    }), dat),
    "must be a distribution"
  )
  err <- tryCatch(jaba_check(jaba_model({
    theta ~ normal(0, 1, dim = n) |> integrate() |> laplace()
    y ~ bernoulli(logit = theta[person])
  }), dat), error = conditionMessage)
  expect_false(grepl("did you mean", err))
})

# 第十輪發現 4（plans/eng/notes.md）：laplace() 加 quadrature() 的模型，檢查用的新物件以前直接在 par_hat 算 fn，
# 內層 laplace() 值從 0 起、θ 中心凍結在錯的地方，所以「換新中心」那一項比擬合值高（M_B 2000 × 20 高 1.97）。
# 這個小 TPPCM 修正前：5 點擬合 594.1613，換新中心 595.8881，10 點 594.2088，誤報。修正後兩者差 8.5e-09
tppcm_small <- function(pts) {
  n_person <- 80L; n_item <- 6L
  set.seed(2026)
  log_a0 <- matrix(rnorm(n_item * 3, 0, 0.3), n_item, 3)
  b0 <- matrix(rnorm(n_item * 3, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, 3)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- integer(length(person))
  for (r in seq_along(y)) {
    lg <- c(0, cumsum(exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])))
    y[r] <- sample.int(4, 1, prob = exp(lg - max(lg)))
  }
  m <- eval(bquote(jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3, dim = 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = .(pts))
    y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
  })))
  list(m = m, dat = list(y = y, person = person, item = item, n_person = n_person, n_item = n_item))
}

test_that("the q vs 2q check recentres before it evaluates a laplace() + quadrature() model", {
  s5 <- tppcm_small(5L)
  w5 <- character()
  f5 <- withCallingHandlers(jaba_fit(s5$m, s5$dat, method = "ml", se = FALSE),
    warning = function(w) {
      w5 <<- c(w5, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  expect_identical(f5$backend, "torch_laplace_quad")
  expect_false(any(grepl("not stable at the estimate", w5)))
  expect_lt(abs(f5$quad_check$nll_fit - f5$quad_check$nll_q), 1e-3)
  expect_true(f5$quad_check$ok)

  # 3 點的求積誤差是真的（3 點 594.3005，6 點 594.1642），檢查仍要報
  s3 <- tppcm_small(3L)
  expect_warning(f3 <- jaba_fit(s3$m, s3$dat, method = "ml", se = FALSE), "not stable at the estimate")
  expect_false(f3$quad_check$ok)
})

test_that("jaba_fit warns about control elements it does not use", {
  y <- c(0.3, -0.2, 1.1, 0.4, -0.7, 0.9)
  m <- jaba_model({
    mu ~ normal(0, 3)
    y ~ normal(mu, 1)
  })
  expect_warning(f <- jaba_fit(m, list(y = y), method = "ml", control = list(torch = list(chunks = 8L))),
    "control element torch not used")
  expect_equal(unname(f$par), mean(y), tolerance = 1e-6)
  # inv_hessian (the BFGS starting inverse Hessian) is read by lumos_outer_optimize, so no warning
  expect_no_warning(jaba_fit(m, list(y = y), method = "ml", control = list(inv_hessian = matrix(1))))
})

# F5（12-15 科學組）：ELGM 的外層格點上，integrate() 的中心凍結在眾數。點數比預設少時警告，預設點數不警告
test_that("ELGM warns when integrate() points are below the default, not at the default", {
  # 這條測的是固定外層形狀下的機制（後端標籤、格點層級、點數警告），不是分層，所以關掉 ELGM 的 INLA 慣例（TD68）
  withr::local_options(jaba.torch.auto_psi = FALSE)
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  skip_if_not_installed("aghq")
  skip_if_not_installed("mvQuad")
  torch::torch_set_num_threads(1L)
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = d$person, item = d$item, y = as.vector(as.matrix(Y)))
  mk <- function(P) eval(bquote(jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate(points = .(P))
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })))
  warns <- function(expr) {
    w <- character()
    withCallingHandlers(suppressMessages(expr), warning = function(e) {
      w <<- c(w, conditionMessage(e))
      invokeRestart("muffleWarning")
    })
    w
  }
  w5 <- warns(jaba_fit(mk(5), dat, method = "elgm"))
  expect_true(any(grepl("uses 5 points per dimension, fewer than the default 10", w5)))
  w10 <- warns(jaba_fit(mk(10), dat, method = "elgm"))
  expect_false(any(grepl("fewer than the default", w10)))
  # 相消比只警告、不設旗標：外層 10 維 k = 3 的相消比約 14，這裡 ELGM 和 IS 參照差在 0.1 SD 內（test-torch-elgm-level.R）
  expect_true(any(grepl("cancellation ratio", w10)))
})
