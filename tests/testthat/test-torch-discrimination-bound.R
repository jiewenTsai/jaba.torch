# 鑑別度的預設盒限制 |a| <= 10（ML、MAP），第四輪

lsat_2pl <- function() {
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  list(dat = list(N = N, J = J, person = g$person, item = g$item, y = as.vector(as.matrix(Y))),
    m = jaba_model({
      a ~ normal(1, 2, dim = J)
      d ~ normal(0, 3, dim = J)
      th ~ normal(0, 1, dim = N) |> integrate()
      y ~ bernoulli(logit = a[item] * th[person] + d[item])
    }))
}

test_that("discrimination_bounds finds the coefficients of integrate() variables", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  L <- lsat_2pl()
  ob <- suppressMessages(as_objective(L$m, L$dat, bayes = FALSE))
  ir <- ob$env$program$meta$ir
  di <- discrimination_bounds(L$m, ir, names(ob$par), ir$layer$transform %||% list(), bound = 10)
  expect_identical(di$vars, "a")
  expect_equal(di$idx, which(names(ob$par) == "a"))
  expect_true(all(di$lower == -10 & di$upper == 10))
  expect_identical(di$label[2], "a[2]")
})

test_that("the default bound leaves an ordinary 2PL fit unchanged", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  L <- lsat_2pl()
  f1 <- jaba_fit(L$m, L$dat, method = "ml")
  f0 <- withr::with_options(list(jaba.torch.discrimination_bound = Inf), jaba_fit(L$m, L$dat, method = "ml"))
  expect_equal(f1$discrimination_bound$vars, "a")
  expect_null(f0$discrimination_bound)
  expect_equal(f1$par, f0$par, tolerance = 1e-8)
  expect_equal(f1$se, f0$se, tolerance = 1e-6)
  expect_false(isTRUE(f1$boundary_flag))
})

test_that("user lower/upper replace the default discrimination bound", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  L <- lsat_2pl()
  ob <- suppressMessages(as_objective(L$m, L$dat, bayes = FALSE))
  ia <- which(names(ob$par) == "a")
  lo <- rep(-Inf, length(ob$par))
  up <- rep(Inf, length(ob$par))
  up[ia] <- 1.2
  w <- character()
  f <- withCallingHandlers(jaba_fit(L$m, L$dat, method = "ml", lower = lo, upper = up),
    warning = function(e) {
      w <<- c(w, conditionMessage(e))
      invokeRestart("muffleWarning")
    })
  expect_true(any(grepl("box bound (lower/upper) on a", w, fixed = TRUE)))
  expect_false(any(grepl("discrimination bound", w)))
  expect_null(f$discrimination_bound)
  expect_true(any(abs(f$par[ia] - 1.2) < 1e-4))
  expect_match(f$boundary_reason, "at box bound: a")
})

test_that("the old 27-point Stroud default for d = 3 now stops at the discrimination bound with a warning", {
  skip_if_no_torch()
  skip_on_cran()
  torch::torch_set_num_threads(2L)
  # 探測 D 格 d = 3（seed 303）：以前 3 維預設 Stroud 7 次 27 點，a 跑到 3.3e4。現在沒有界限時 a[11] 到 −1.8e7
  dd <- 3L
  set.seed(300 + dd)
  N <- 500L
  J <- 5L * dd
  dim_i <- rep(seq_len(dd), each = 5L)
  Rm <- matrix(0.4, dd, dd)
  diag(Rm) <- 1
  th <- matrix(rnorm(N * dd), N, dd) %*% chol(Rm)
  a0 <- runif(J, 0.8, 1.8)
  d0 <- rnorm(J, 0, 1)
  Y <- matrix(rbinom(N * J, 1, plogis(sweep(th[, dim_i] * rep(a0, each = N), 2, d0, "+"))), N, J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = as.vector(Y), dd = dim_i[g$item], zero = rep(0, dd))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    Rc ~ lkj_corr(eta = 1, dim = length(zero))
    th ~ multi_normal(zero, cov = Rc, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * th[person, dd] + d[item])
  })
  w <- character()
  f <- withr::with_options(list(jaba.torch.test_stroud7 = TRUE),
    withCallingHandlers(jaba_fit(m, dat, method = "ml"), warning = function(e) {
      w <<- c(w, conditionMessage(e))
      invokeRestart("muffleWarning")
    }))
  expect_identical(f$objective$env$quad_info$rule, "stroud7")
  ia <- which(names(f$par) == "a")
  at_b <- ia[abs(abs(f$par[ia]) - 10) < 1e-4]
  expect_gt(length(at_b), 0L)
  expect_true(all(abs(f$par[ia]) <= 10 + 1e-8))
  expect_true(any(grepl("reached the default discrimination bound", w)))
  expect_true(any(grepl(sprintf("a[%d]", at_b[1] - min(ia) + 1L), w, fixed = TRUE)))
  expect_true(isTRUE(f$boundary_flag))
  expect_match(f$boundary_reason, "at discrimination bound")
  expect_true(all(is.na(diag(f$vcov)[at_b])))
  expect_false(isTRUE(f$quad_check$ok))
})

test_that("continuous outcomes get no discrimination bound (normal factor model with loadings 20 to 35)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  # 科學組 review_r4 §4.1 的 bound_normal.R：be3e1dd 把 lam 全部截在 −10
  set.seed(1)
  N <- 300
  J <- 4
  th <- rnorm(N)
  lam0 <- c(30, 25, 20, 35)
  mu0 <- c(500, 480, 510, 490)
  g <- expand.grid(person = 1:N, item = 1:J)
  y <- mu0[g$item] + lam0[g$item] * th[g$person] + rnorm(nrow(g), 0, 15)
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = y)
  m <- jaba_model({
    lam ~ normal(0, 100, dim = J)
    mu ~ normal(0, 1000, dim = J)
    s ~ exponential(0.01)
    th ~ normal(0, 1, dim = N) |> integrate()
    y ~ normal(mu[item] + lam[item] * th[person], s)
  })
  f <- jaba_fit(m, dat, method = "ml")
  expect_null(f$discrimination_bound)
  expect_false(isTRUE(f$boundary_flag))
  lam <- f$par[names(f$par) == "lam"]
  # 符號可以整組翻轉；和 lam0 的差在 4 個 SE 以內
  lam <- lam * sign(sum(lam))
  se <- sqrt(diag(f$vcov))[names(f$par) == "lam"]
  expect_true(all(abs(lam - lam0) < 4 * se))
  expect_true(all(abs(lam) > 10))
})

test_that("non-centred sigma * z is bounded only when it enters a discrete outcome", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(2)
  G <- 20
  gi <- rep(1:G, each = 15)
  z0 <- rnorm(G)
  scope <- function(m, dat) {
    ob <- suppressMessages(as_objective(m, dat, bayes = FALSE))
    ir <- ob$env$program$meta$ir
    discrimination_bounds(m, ir, names(ob$par), ir$layer$transform %||% list())
  }
  m_n <- jaba_model({
    b ~ normal(0, 1000)
    sig ~ exponential(0.01)
    s ~ exponential(0.1)
    z ~ normal(0, 1, dim = G) |> integrate()
    u <- sig * z
    y ~ normal(b + u[g], s)
  })
  expect_null(scope(m_n, list(G = G, g = gi, y = 100 + 25 * z0[gi] + rnorm(length(gi), 0, 5))))
  m_b <- jaba_model({
    b ~ normal(0, 3)
    sig ~ exponential(1)
    z ~ normal(0, 1, dim = G) |> integrate()
    u <- sig * z
    y ~ bernoulli(logit = b + u[g])
  })
  di <- scope(m_b, list(G = G, g = gi, y = rbinom(length(gi), 1, plogis(z0[gi]))))
  expect_identical(di$vars, "sig")
  expect_equal(di$upper, log(10))
})
