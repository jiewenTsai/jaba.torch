# partial_credit() 每一步一個鑑別度：對照值是手寫的梯形積分
test_that("a discrimination for each step is computed as written", {
  skip_if_not(torch::torch_is_installed())
  set.seed(6)
  N <- 30L
  J <- 5L
  d <- list(person = rep(1:N, J), item = rep(1:J, each = N), N = N, J = J, y = sample(3L, N * J, TRUE))
  f <- suppressWarnings(jaba_fit(jaba.ir::jaba_model({
    k ~ normal(0, 1, dim = c(J, 2))
    a ~ lognormal(0, 0.5, dim = c(J, 2))
    theta ~ normal(0, 1, dim = N) |> quadrature()
    y ~ partial_credit(theta[person], k[item, ], disc = a[item, ], observed = TRUE)
  }), d, slope_prior = "model"))
  est <- coef(f)
  k <- a <- matrix(NA_real_, J, 2)
  for (j in 1:J) for (h in 1:2) {
    k[j, h] <- est[[sprintf("k[%d,%d]", j, h)]]
    a[j, h] <- est[[sprintf("a[%d,%d]", j, h)]]
  }
  lik <- 0
  for (t in seq(-8, 8, by = 0.05)) {
    s <- a * (t - k)
    lp <- cbind(0, s[, 1], s[, 1] + s[, 2])
    lp <- lp - log(rowSums(exp(lp)))
    lik <- lik + 0.05 * stats::dnorm(t) * exp(rowsum(lp[cbind(d$item, d$y)], d$person)[, 1])
  }
  expect_equal(as.numeric(logLik(f)), sum(log(lik)), tolerance = 1e-5)
})

test_that("an NA covariate where the outcome is NA too stops with a way out that works", {
  skip_if_not(torch::torch_is_installed())
  set.seed(6)
  d <- list(x = replace(stats::rnorm(40), 1:3, NA), y = replace(stats::rnorm(40), 1:3, NA), n = 40L)
  m <- jaba.ir::jaba_model({
    r ~ normal(0, 1)
    y ~ normal(r * x, 1, observed = TRUE)
  })
  expect_error(jaba_fit(m, d), "write any number instead of NA")
  d0 <- d
  d0$x[1:3] <- 0
  expect_equal(coef(jaba_fit(m, d0))[["r"]], sum(d$x * d$y, na.rm = TRUE) / (1 + sum(d$x^2, na.rm = TRUE)), tolerance = 1e-5)
})
