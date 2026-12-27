# jaba_cut()：共變量的單位、沒有人選的類別、估計成 0 的 SD、第一步沒有標準誤的參數

cs_model <- function(...) eval(bquote(jaba_model({ ..(as.list(substitute(list(...)))[-1L]) }), splice = TRUE))
# 執行並收集警告與訊息
cs_run <- function(...) {
  said <- character()
  fit <- withCallingHandlers(jaba_cut(...), warning = \(w) {
    said <<- c(said, conditionMessage(w))
    invokeRestart("muffleWarning")
  }, message = \(m) {
    said <<- c(said, conditionMessage(m))
    invokeRestart("muffleMessage")
  })
  list(fit = fit, said = said)
}
cs_rows <- function(N, J) list(N = N, J = J, p = rep(1:N, J), i = rep(1:J, each = N))

test_that("the relation with the predictors is found in any unit of the covariate, also for gamma() and beta()", {
  skip_if_no_torch()
  set.seed(7)
  N <- 1000
  J <- 4
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  th <- 0.6 * d$x + 0.8 * rnorm(N)
  item2 <- as.numeric(d$i == 2)
  eta <- 0.5 * (th[d$p] - c(-1, 0, 0.5, 1)[d$i])
  d$yg <- rgamma(N * J, 2, 2 / exp(eta))
  d$yb <- pmin(pmax(rbeta(N * J, 5 * plogis(eta), 5 * plogis(-eta)), 1e-6), 1 - 1e-6)
  gamma <- cs_model(b ~ normal(0, 5, dim = J) |> cut(), cz ~ normal(0, 1000) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), yg ~ gamma(2, 2 / exp(theta[p] - b[i] + cz * z), observed = TRUE))
  beta <- cs_model(b ~ normal(0, 5, dim = J) |> cut(), cz ~ normal(0, 1000) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(),
    yb ~ beta(5 * plogis(theta[p] - b[i] + cz * z), 5 * (1 - plogis(theta[p] - b[i] + cz * z)), observed = TRUE))
  noise <- residuals(lm(rnorm(N) ~ d$x))
  cov_of <- \(r) (r * as.vector(scale(d$x)) + sqrt(1 - r^2) * as.vector(scale(noise)))[d$p]
  for (m in list(gamma, beta)) {
    data <- d[names(d) %in% all.vars(m$expr)]
    mods <- \(z) cut_modules(m, c(data, list(z = z)))
    # 標準化、收入、非常大的單位
    for (unit in list(c(0, 1), c(45000, 15000), c(0, 1e9))) {
      expect_error(mods((unit[1] + unit[2] * cov_of(0.45)) * item2), "the elements of `theta` read.*goes together with the predictors of `theta`")
      note <- mods((unit[1] + unit[2] * cov_of(0.2)) * item2)$notes
      expect_match(note, "weakly related")
      r2 <- as.numeric(sub(".*R\\^2 = ([0-9.]+[0-9]).*", "\\1", note))
      expect_lt(abs(r2 - 0.04), 0.003)
    }
  }
})

test_that("the R^2 of a weak relation is the one of lm() for every way of writing the link", {
  skip_if_no_torch()
  set.seed(6)
  N <- 500
  J <- 5
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  z <- 0.25 * d$x + rnorm(N)
  d$z <- z[d$p] * (d$i == 2)
  y <- list(b = rep(0:1, length.out = N * J), p = rep(0:4, length.out = N * J), w = rep(c(0.5, 1, 2), length.out = N * J))
  forms <- expression(b = bernoulli(logit = E), b = bernoulli(plogis(E)), b = bernoulli(1 / (1 + exp(-(E)))), b = bernoulli(exp(E) / (1 + exp(E))),
    b = bernoulli(probit = E), b = binomial(1, logit = E), p = poisson(log = E), p = poisson(exp(E)), w = weibull(1.5, exp(E)))
  r2 <- summary(lm(d$x ~ z))$r.squared
  for (k in seq_along(forms)) {
    d$y <- y[[names(forms)[k]]]
    right <- do.call(substitute, list(forms[[k]], list(E = quote(theta[p] - b[i] + cz * z))))
    right$observed <- TRUE
    m <- eval(bquote(cs_model(b ~ normal(0, 9, dim = J) |> cut(), cz ~ normal(0, 9) |> cut(), g ~ normal(0, 9), s ~ half_normal(5),
      theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ .(right))))
    expect_match(cut_modules(m, d)$notes, paste0("R^2 = ", format(signif(r2, 2)), "."), fixed = TRUE, info = deparse(forms[[k]]))
  }
})

test_that("the R^2 does not count errors of differences as covariates, also with many items", {
  skip_if_no_torch()
  set.seed(3)
  N <- 800
  J <- 40
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  z <- 0.2 * as.vector(scale(d$x)) + sqrt(0.96) * as.vector(scale(residuals(lm(rnorm(N) ~ d$x))))
  d$z <- (45000 + 15000 * z)[d$p] * (d$i == 2)
  d$y <- rnorm(N * J)
  # 平均數是 5 * plogis()：每一題的難度動一點時的變動，在人之間差在第 6 位。以前 R^2 是 0.1 左右
  m <- cs_model(b ~ normal(0, 5, dim = J) |> cut(), cz ~ normal(0, 1000) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ normal(5 * plogis(theta[p] - b[i] + cz * z), 1, observed = TRUE))
  note <- cut_modules(m, d)$notes
  r2 <- as.numeric(sub(".*R\\^2 = ([0-9.]+[0-9]).*", "\\1", note))
  expect_lt(abs(r2 - 0.04), 0.003)
})

test_that("dates that are not centred are checked, and the R^2 is the one of lm()", {
  skip_if_no_torch()
  set.seed(12)
  N <- 800
  J <- 5
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  d$yb <- rep(0:1, length.out = N * J)
  d$yg <- rep(c(0.5, 1, 2), length.out = N * J)
  noise <- as.vector(scale(residuals(lm(rnorm(N) ~ d$x))))
  cov_of <- \(r) r * as.vector(scale(d$x)) + sqrt(1 - r^2) * noise
  # 引數是直線的（logit）和彎的（gamma() 的 rate）
  forms <- list(quote(yb ~ bernoulli(logit = theta[p] - b[i] + cz * z, observed = TRUE)),
    quote(yg ~ gamma(2, 2 / exp(theta[p] - b[i] + cz * z), observed = TRUE)))
  # 儒略日，SD 7 天與 1 天；1970 年起的秒數，SD 1 小時
  for (unit in list(c(2460000, 7), c(2460000, 1), c(1.79e9, 3600))) for (form in forms) {
    m <- eval(bquote(jaba.ir::jaba_model({
      b ~ normal(0, 9, dim = J) |> cut()
      cz ~ normal(0, 1000) |> cut()
      g ~ normal(0, 9)
      s ~ half_normal(5)
      theta ~ normal(g * x, s, dim = N) |> quadrature()
      .(form)
    })))
    notes <- \(r) cut_modules(m, c(d[names(d) %in% all.vars(m$expr)], list(z = (unit[1] + unit[2] * cov_of(r))[d$p])))$notes
    expect_error(notes(0.5), "goes together with the predictors of `theta`")
    expect_match(notes(0.2), "R^2 = 0.04.", fixed = TRUE)
    expect_length(notes(0), 0)
  }
})

test_that("rounding does not add covariates to the R^2 of a relation", {
  set.seed(13)
  z <- rnorm(400)
  x <- 0.25 * z + rnorm(400)
  r2 <- summary(lm(x ~ z))$r.squared
  # 同一個共變量的 15 欄：捨入到 8 位後，每一欄都不一樣
  expect_equal(cut_related(x, 1000 + outer(z, 1:15) / 100)$r2, r2, tolerance = 1e-6)
  # 沒有捨入時，差異在第 10 位的誤差也不是共變量
  expect_equal(cut_related(x, outer(z, rep(1, 15)) + 2010 + rnorm(6000, 0, 1e-7))$r2, r2, tolerance = 1e-6)
})

test_that("a threshold that the data do not determine is named, with the category that nobody chose", {
  skip_if_no_torch()
  set.seed(8)
  N <- 300
  J <- 3
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  d$y <- 1 + rowSums(outer((0.5 * d$x + rnorm(N))[d$p] + rlogis(N * J), c(-1.5, -0.5, 0.5, 1.5), `>`))
  # 中間的兩個類別：兩個切點之間的那一個可以在任何地方
  d$y[d$i == 3 & d$y %in% 2:3] <- 1
  logit <- cs_model(k ~ ordered(normal(0, 9, dim = c(J, 4))) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ ordered_logistic(theta[p], k[i, ], observed = TRUE))
  probit <- cs_model(k ~ ordered(normal(0, 9, dim = c(J, 4))) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ ordered_probit(theta[p], k[i, ], observed = TRUE))
  for (m in list(logit, probit)) {
    expect_error(jaba_cut(m, d), "do not determine `k\\[3, 2\\]`: nobody chose categories 2 and 3 of the item that reads `k\\[3, 2\\]`\\. Join empty categories")
  }
  # 一個空的類別：兩個切點相等，其餘的標準誤照算
  d$y[d$i == 3 & d$y == 1] <- rep(1:2, length.out = sum(d$i == 3 & d$y == 1))
  r <- cs_run(logit, d)
  expect_match(r$said, "estimates of `k\\[3,2\\]` and `k\\[3,3\\]` are equal", all = FALSE)
  expect_equal(r$fit$cut_values$k[3, 2], r$fit$cut_values$k[3, 3], tolerance = 1e-4)
  expect_true(all(is.finite(r$fit$se) & r$fit$se > 0))
})

test_that("estimates and SEs do not depend on the origin and the unit of a covariate with a cut coefficient", {
  skip_if_no_torch()
  set.seed(9)
  N <- 400
  J <- 4
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  z <- rnorm(N)
  d$y <- rbinom(N * J, 1, plogis((0.6 * d$x + rnorm(N))[d$p] - c(-1, 0, 0.5, 1)[d$i] + 0.5 * (d$i == 2) * z[d$p]))
  m <- cs_model(b ~ normal(0, 1e5, dim = J) |> cut(), cz ~ normal(0, 1e5) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ bernoulli(logit = theta[p] - b[i] + cz * z, observed = TRUE))
  fit <- \(from, by, se) jaba_cut(m, c(d, list(z = (from + by * z)[d$p] * (d$i == 2))), se = se)
  for (se in c("corrected", "sandwich")) {
    ref <- summary(fit(0, 1, se))
    # 收入；年份：難度和係數的相關是 -0.999999
    for (u in list(c(45000, 15000), c(2010, 3))) {
      s <- summary(fit(u[1], u[2], se))
      expect_equal(s$estimate, ref$estimate, tolerance = 1e-4)
      expect_equal(s$se, ref$se, tolerance = 1e-3)
    }
  }
})

test_that("an SD that is estimated at 0 has no SE and leaves the other SEs alone", {
  skip_if_no_torch()
  with_school <- cs_model(b ~ normal(0, 9, dim = J) |> cut(), g ~ normal(0, 9), s ~ half_normal(5), tau ~ half_normal(5),
    u ~ normal(0, tau, dim = G) |> laplace(), theta ~ normal(g * x + u[sch], s, dim = N) |> quadrature(), y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE))
  without <- cs_model(b ~ normal(0, 9, dim = J) |> cut(), g ~ normal(0, 9), s ~ half_normal(5), theta ~ normal(g * x, s, dim = N) |> quadrature(),
    y ~ bernoulli(logit = theta[p] - b[i], observed = TRUE))
  # 種子 23：訊息矩陣不正定，以前全部的標準誤都是 NA；22：以前 tau 有一個沒有意義的標準誤
  for (seed in c(22, 23)) {
    set.seed(seed)
    G <- c(30, 60)[1 + seed %% 2]
    d <- cs_rows(6 * G, 5)
    d$G <- G
    d$sch <- rep(1:G, each = 6)
    d$x <- rnorm(d$N)
    th <- 0.5 * d$x + rnorm(d$N)
    d$y <- rbinom(d$N * 5, 1, plogis(th[d$p] - c(-0.5, 0, 0.5, 1, 0.2)[d$i]))
    r <- cs_run(with_school, d)
    s <- summary(r$fit)
    s <- s[match(c("cut_loc_theta", "g", "s", "tau"), s$par), ]
    ref <- summary(jaba_cut(without, d[names(d) %in% all.vars(without$expr)]))
    expect_lt(s$estimate[4], 0.01)
    expect_identical(s$se[4], 0)
    expect_match(r$said, "flat at the estimate of `tau`", all = FALSE)
    expect_no_match(r$said, "not positive definite")
    expect_equal(s$se[1:3], ref$se[match(s$par[1:3], ref$par)], tolerance = 1e-3)
  }
})

test_that("a cut parameter without an SE in stage 1 is named", {
  skip_if_no_torch()
  set.seed(10)
  N <- 300
  J <- 4
  d <- cs_rows(N, J)
  d$x <- rnorm(N)
  d$y <- rnorm(N * J, (0.5 * d$x + rnorm(N))[d$p] - c(-1, 0, 0.5, 1)[d$i], 0.5)
  # 資料要 1，界限是 0.3
  m <- cs_model(b ~ normal(0, 5, lower = -9, upper = 0.3, dim = J) |> cut(), e ~ half_normal(3), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * x, s, dim = N) |> quadrature(), y ~ normal(theta[p] - b[i], e, observed = TRUE))
  r <- cs_run(m, d)
  expect_match(r$said, "`b\\[4\\]` has no standard error in stage 1", all = FALSE)
  # 一般的模式不說
  m$expr[[2]] <- quote(b ~ normal(0, 5, dim = J) |> cut())
  expect_length(grep("no standard error", cs_run(m, d)$said), 0L)
})

test_that("a condition in the mean, a year as covariate, and laplace() persons in schools", {
  skip_if_no_torch()
  set.seed(11)
  G <- 30
  N <- 8 * G
  J <- 4
  d <- cs_rows(N, J)
  d$G <- G
  d$sch <- rep(1:G, each = 8)
  d$gr <- rep(1:2, N / 2)
  d$g01 <- as.numeric(d$gr == 2)
  d$x <- rnorm(N)
  th <- 0.5 * d$x + 0.6 * rnorm(G)[d$sch] + rnorm(N)
  d$y <- rnorm(N * J, th[d$p] + c(-1, 0, 0.5, 1)[d$i], 0.6)
  use <- \(m, x = d) x[names(x) %in% all.vars(m$expr)]
  # (gr == 2) 和 0/1 的變數
  one <- cs_model(b ~ normal(0, 5, dim = J) |> cut(), e ~ half_normal(3) |> cut(), g ~ normal(0, 5), s ~ half_normal(3),
    theta ~ normal(g * (gr == 2), s, dim = N) |> quadrature(), y ~ normal(theta[p] + b[i], e, observed = TRUE))
  two <- one
  two$expr <- eval(bquote(substitute(.(one$expr), list(gr = quote(g01 + 1)))))
  for (se in c("corrected", "sandwich")) {
    a <- summary(jaba_cut(one, use(one), se = se))
    b <- summary(jaba_cut(two, use(two), se = se))
    expect_equal(a$estimate, b$estimate, tolerance = 1e-6)
    expect_equal(a$se, b$se, tolerance = 1e-6)
  }
  # 常態的資料：laplace() 和求積都是精確的
  quad <- cs_model(b ~ normal(0, 5, dim = J) |> cut(), e ~ half_normal(3) |> cut(), g ~ normal(0, 5), s ~ half_normal(3), tau ~ half_normal(3),
    u ~ normal(0, tau, dim = G) |> laplace(), theta ~ normal(g * x + u[sch], s, dim = N) |> quadrature(), y ~ normal(theta[p] + b[i], e, observed = TRUE))
  lap <- quad
  lap$expr[[8]] <- quote(theta ~ normal(g * x + u[sch], s, dim = N) |> laplace())
  own <- c("cut_loc_theta", "g", "s", "tau")
  a <- summary(jaba_cut(quad, use(quad)))
  b <- summary(jaba_cut(lap, use(lap)))
  expect_equal(a$estimate[match(own, a$par)], b$estimate[match(own, b$par)], tolerance = 1e-4)
  expect_equal(a$se[match(own, a$par)], b$se[match(own, b$par)], tolerance = 1e-3)
  # 差分的誤差不能當成共變量：捨入後是常數的欄不算
  y <- rnorm(200)
  expect_identical(cut_related(cbind(y), cbind(2010 + 1e-7 * y))$r2, 0)
})

test_that("print() says that there is no SE when the information matrix of stage 2 is not positive definite", {
  x <- list(cut = "b", stage1 = list(value = 1, convergence = 0L), stage2 = list(value = 1, convergence = 0L, spec = list(psi_method = "laplace")),
    se_kind = "none")
  local_mocked_bindings(summary.cut_fit = function(object, ...) data.frame(par = "g", estimate = 0, se = NA_real_))
  expect_output(print.cut_fit(x), "SE: none, the information matrix of stage 2 is not positive definite")
})
