# 對抗代理檢討後的修正（TE222、TE223）

test_that("a variance component at or near zero is flagged, and the light is not green", {
  m <- jaba({
    b ~ normal(0, 5)
    s ~ half_flat()
    u ~ normal(0, s, dim = G) |> integrate()
    y ~ bernoulli(logit = b + u[g])
  })
  mk <- function(k) {
    set.seed(k)
    list(G = 60, g = rep(1:60, each = 6), y = rbinom(360, 1, plogis(0.2)))
  }
  f1 <- suppressMessages(suppressWarnings(jaba_fit(m, mk(1), method = "ml", inits = list(b = 0, s = 0.5))))
  expect_lt(f1$par[["s"]], 1e-3)
  expect_match(f1$boundary_reason, "at parameter-space boundary: s", fixed = TRUE)
  expect_equal(jaba_lights(f1, level = "quick")$light[1L], "red")
  f3 <- suppressMessages(suppressWarnings(jaba_fit(m, mk(3), method = "ml", inits = list(b = 0, s = 0.5))))
  expect_gt(f3$par[["s"]], 0.1)
  expect_match(f3$boundary_reason, "within 2 SE of a bound: s", fixed = TRUE)
  expect_equal(jaba_lights(f3, level = "quick")$light[1L], "yellow")
})

test_that("logLik() warns unless the fit is ML", {
  m <- jaba({
    b ~ normal(0, 0.01)
    s ~ half_normal(1)
    y ~ normal(b, s)
  })
  set.seed(1)
  d <- list(y = rnorm(50, 1, 1))
  f_map <- suppressWarnings(jaba_fit(m, d, inits = list(b = 0, s = 1)))
  expect_warning(logLik(f_map), "penalised objective")
  f_ml <- suppressWarnings(jaba_fit(m, d, method = "ml", inits = list(b = 0, s = 1)))
  expect_no_warning(logLik(f_ml))
})

test_that("a model that is symmetric in theta does not stay at the saddle u = 0", {
  set.seed(1)
  N <- 100
  J <- 6
  th <- rnorm(N)
  b0 <- seq(-0.5, 0.5, length.out = J)
  dat <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N))
  dat$y <- b0[dat$item] + th[dat$person]^2 + rnorm(N * J, 0, 0.7)
  m <- jaba({
    b ~ normal(0, 5, dim = J)
    la ~ normal(0, 2)
    ls ~ normal(0, 2)
    theta ~ normal(0, 1, dim = N) |> integrate(points = 15)
    y ~ normal(b[item] + exp(la) * theta[person]^2, exp(ls))
  })
  p <- c(b0, 0, log(0.7))
  ini <- list(b = b0, la = 0, ls = log(0.7))
  # 暴力積分 776.33。只找到兩個對稱眾數之一，所以不會相等；卡在鞍點時是 1173.5
  o <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
  expect_lt(o$fn(p), 850)
  withr::local_options(jaba.torch.sead = TRUE)
  o2 <- suppressMessages(as_objective(m, dat, inits = ini, he_mode = "none"))
  expect_equal(o2$fn(p), o$fn(p), tolerance = 1e-8)
})

test_that("the integrate() light is grey when the Monte Carlo error of the importance sampling rule is missing", {
  fit <- list(method = "map", quad_check = list(diff_q_fit = 0, tol = 0.1, shift_se = 0.01, q2 = 512L, loglik_ok = TRUE),
    mc_error = NULL, objective = list(env = list(quad_info = list(rule = "is"))))
  expect_equal(light_integrate(fit, c(0.1, 0.3))$light, "grey")
  fit$mc_error <- list(max_ratio = 0.02)
  expect_equal(light_integrate(fit, c(0.1, 0.3))$light, "green")
})

test_that("cut(se = \"corrected\") includes the covariance between the two steps", {
  set.seed(3)
  J <- 5
  N <- 200
  x <- as.numeric(scale(rnorm(N)))
  th <- 0.8 * x + rnorm(N)
  person <- rep(1:N, J)
  item <- rep(1:J, each = N)
  dat <- list(N = N, J = J, x = x, person = person, item = item,
    y = rbinom(N * J, 1, plogis(1.2 * th[person] + seq(-1, 1, length.out = J)[item])))
  mk <- function(se) eval(bquote(jaba({
    d ~ normal(0, 5, dim = J) |> cut(se = .(se))
    la ~ normal(0, 2) |> cut(se = .(se))
    bt ~ normal(0, 5)
    theta ~ normal(bt * x, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = exp(la) * theta[person] + d[item])
  })))
  ini <- list(d = rep(0, J), la = 0, bt = 0)
  f_c <- suppressMessages(suppressWarnings(fit(mk("corrected"), dat, method = "ml", inits = ini)))
  f_s <- suppressMessages(suppressWarnings(fit(mk("sandwich"), dat, method = "ml", inits = ini)))
  expect_true(isTRUE(f_c$modular$cross_term))
  k <- which(names(f_c$par) == "bt")
  se_c <- sqrt(diag(f_c$vcov))[k]
  se_s <- sqrt(diag(f_s$vcov))[k]
  # 不含交叉項時是三明治的 1.7 倍（TE222）
  expect_lt(abs(se_c / se_s - 1), 0.25)
  expect_output(print(f_c), "units stage 1 set")
})
