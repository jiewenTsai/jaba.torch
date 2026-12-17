# 第五輪：integrate() 後端的 SE 用固定中心的精確 Hessian；lkj_corr() 的起始值

test_that("the exact Hessian of an integrate() objective matches central differences of the gradient", {
  skip_if_no_torch()
  skip_if_not_installed("mirt")
  torch::torch_set_num_threads(1L)
  Y <- mirt::expand.table(mirt::LSAT7)
  N <- nrow(Y)
  J <- ncol(Y)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  dat <- list(N = N, J = J, person = g$person, item = g$item, y = as.vector(as.matrix(Y)))
  m <- jaba_model({
    a ~ normal(1, 2, dim = J)
    d ~ normal(0, 3, dim = J)
    th ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * th[person] + d[item])
  })
  # 這裡比的是同一點的 H，關掉擬合後的一步修正（它會移動估計值，vcov 留在修正前的點）
  withr::local_options(jaba.torch.theta_correct = FALSE)
  f <- jaba_fit(m, dat, method = "ml")
  o <- f$objective
  expect_identical(o$env$backend, "torch_quad")
  He <- quad_exact_hessian(o, f$par)
  Hc <- lumos_fd_hessian_central(o$gr, f$par)
  expect_false(is.null(He))
  expect_lt(max(abs(He - t(He))), 1e-10)
  se_e <- sqrt(diag(solve(He)))
  se_c <- sqrt(diag(solve(0.5 * (Hc + t(Hc)))))
  expect_lt(max(abs(se_e - se_c) / se_c), 1e-4)
  # jaba_fit 回報的 SE 就是精確 Hessian 的
  expect_equal(unname(sqrt(diag(f$vcov))), unname(se_e), tolerance = 1e-10)
  # mirt 的 SE（數值上的參考）
  mm <- mirt::mirt(Y, 1, itemtype = "2PL", verbose = FALSE, SE = TRUE, SE.type = "Oakes", quadpts = 61, TOL = 1e-8)
  se_m <- unname(sapply(mirt::coef(mm, printSE = TRUE)[1:J], \(x) x["SE", c("a1", "d")]))
  ord <- c(rbind(which(names(f$par) == "a"), which(names(f$par) == "d")))
  expect_lt(max(abs(se_e[ord] - c(se_m)) / c(se_m)), 1e-2)
  # 故意弄壞 H 的第一欄（乘 1.01）：抽查要擋下來，發 message，改用中央差分
  expect_message(Hb <- withr::with_options(list(jaba.torch.test_break_hessian = TRUE), quad_exact_hessian(o, f$par)),
    "exact Hessian not usable")
  expect_null(Hb)
  fb <- withr::with_options(list(jaba.torch.test_break_hessian = TRUE), suppressMessages(jaba_fit(m, dat, method = "ml")))
  expect_equal(unname(sqrt(diag(fb$vcov))), unname(se_c), tolerance = 1e-8)
})

test_that("lkj_corr() starting values are given as a correlation matrix", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(4)
  N <- 30L
  th <- matrix(rnorm(N * 3), N, 3)
  g <- expand.grid(person = seq_len(N), dd = 1:3)
  dat <- list(N = N, person = g$person, dd = g$dd, y = rbinom(nrow(g), 1, plogis(th[cbind(g$person, g$dd)])), zero = rep(0, 3))
  m <- jaba_model({
    b ~ normal(0, 3)
    Rc ~ lkj_corr(eta = 1, dim = length(zero))
    th ~ multi_normal(zero, cov = Rc, dim = N) |> integrate()
    y ~ bernoulli(logit = th[person, dd] - b)
  })
  R0 <- matrix(c(1, .44, .35, .44, 1, .43, .35, .43, 1), 3)
  ob <- suppressMessages(as_objective(m, dat, inits = list(Rc = R0), bayes = FALSE, points = 3))
  u <- as.numeric(ob$report(ob$par)$Rc_cpc)
  z <- 2 * u - 1
  L <- diag(3)
  L[2, 1] <- z[1]
  L[2, 2] <- sqrt(1 - z[1]^2)
  L[3, 1] <- z[2]
  L[3, 2] <- z[3] * sqrt(1 - z[2]^2)
  L[3, 3] <- sqrt(1 - L[3, 1]^2 - L[3, 2]^2)
  expect_equal(L %*% t(L), R0, tolerance = 1e-8)
  expect_error(as_objective(m, dat, inits = list(Rc = c(.4, .4, .4)), bayes = FALSE, points = 3), "correlation matrix")
})
