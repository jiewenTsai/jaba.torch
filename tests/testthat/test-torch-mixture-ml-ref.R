# 第九輪（plans/science/spec_E.md）：ML 下分得開兩類的混合 2PL。參考值是科學組手算的 ML
# （每類 101 點 GH，BFGS，12 個隨機起點都到同一點，Hessian 正定）。容許值照規格 §4
test_that("separated two-class mixture 2PL (ML) matches the hand-coded reference", {
  skip_if_no_torch()
  skip_on_cran()
  set.seed(909)
  n <- 2000L; J <- 20L
  cls <- sample(1:2, n, replace = TRUE, prob = c(0.4, 0.6))
  delta0 <- 1.75; th <- rnorm(n, c(-delta0, delta0)[cls], 1)
  a0 <- rep(c(0.9, 1.2, 1.5, 1.8), length.out = J); d0 <- seq(-1.5, 1.5, length.out = J)
  Y <- matrix(rbinom(n * J, 1, plogis(outer(th, a0) + matrix(d0, n, J, byrow = TRUE))), n, J)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))
  dat <- list(y = as.vector(Y), person = g$person, item = g$item, n = n, J = J, sgn = c(-1, 1), alpha_p = c(1, 1))
  m <- jaba_model({
    p ~ dirichlet(alpha_p)
    delta ~ normal(0, 3)
    a ~ lognormal(0, 1, dim = J)
    d ~ normal(0, 3, dim = J)
    cls ~ categorical(p, dim = n) |> enumerate()
    theta ~ normal(delta * sgn[cls], 1, dim = n) |> integrate(points = 15)
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  fit <- jaba_fit(m, dat, method = "ml", inits = list(p = c(0.4, 0.6), delta = 1, a = rep(1, J), d = rep(0, J)))
  # 順序：logit p2、delta、log a（20）、d（20）
  ref_par <- c(0.3640116, 1.7872817, -0.1157114, 0.1297893, 0.3864457, 0.5363616, -0.1122138, 0.0531681,
    0.3788083, 0.5746070, -0.1232711, 0.1690190, 0.2790498, 0.5761812, -0.1409736, 0.1436984,
    0.4273378, 0.5382909, -0.1642454, 0.0775263, 0.4688229, 0.5292759, -1.5465104, -1.3348591,
    -1.0626913, -1.0003090, -0.8050949, -0.5771487, -0.6210870, -0.3283272, -0.2232847, -0.1800825,
    0.1751626, 0.1592788, 0.4381349, 0.4613080, 0.8700072, 0.8327211, 1.0131592, 1.1280460,
    1.5277064, 1.4894731)
  ref_se <- c(0.0537689, 0.0656318, 0.0613059, 0.0585546, 0.0590138, 0.0611659, 0.0564759, 0.0551368, 0.0575198,
    0.0612633, 0.0546426, 0.0550552, 0.0554756, 0.0607837, 0.0551123, 0.0547335, 0.0582953,
    0.0600869, 0.0569327, 0.0564695, 0.0610330, 0.0619188, 0.0944836, 0.1025974, 0.1156294,
    0.1298803, 0.0768784, 0.0814767, 0.1050086, 0.1186959, 0.0694833, 0.0838618, 0.0899399,
    0.1161031, 0.0683196, 0.0822316, 0.1085391, 0.1184876, 0.0736233, 0.0873639, 0.1312283,
    0.1365954)
  expect_lt(abs(fit$nll - 16064.457656), 2e-3)
  par_j <- unname(fit$par)
  # jaba 的 p 是兩類的 logit，符號和參考的 logit p2 相反
  par_j[1] <- -par_j[1]
  expect_gt(par_j[2], 0)
  expect_lt(max(abs(par_j - ref_par) / ref_se), 0.02)
  expect_lt(max(abs(sqrt(diag(fit$vcov)) - ref_se) / ref_se), 0.02)
})
