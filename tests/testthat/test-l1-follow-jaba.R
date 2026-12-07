# 跟進 jaba 的修正（TD-Q）。jaba 的原版在 test-l1-engine-tmb.R、test-l1-ir.R、test-l4-cut.R；分叉版沒有那些檔案，搬到這裡

# jaba a54007f
test_that("tape_left_open() sees RTMB's tape context only while a tape is recorded", {
  expect_false(tape_left_open())
  seen <- NA
  tp <- RTMB::MakeTape(function(x) {
    seen <<- tape_left_open()
    sum(x^2)
  }, c(1, 2))
  expect_true(seen)
  expect_false(tape_left_open())
  expect_silent(stop_if_tape_open("jaba_ml"))
})

test_that("the DataEval readers of louis cannot reach the tapes", {
  le <- new.env(parent = emptyenv())
  le$x <- 1:3
  getter <- le_getter(le, "x")
  expect_identical(getter(0), 1:3)
  expect_setequal(ls(environment(getter)), c("le", "nm"))
  expect_identical(parent.env(environment(getter)), topenv(environment(louis_obj)))
  expect_identical(parent.env(le), emptyenv())
})

# jaba c92881c（BUGS 讀取器，內部路徑）
test_that("a data matrix indexed by loop variables is read row by row, not as a cross product", {
  withr::local_options(jaba.internal_bugs = TRUE)
  x <- matrix(1:6, 2, 3)
  expect_equal(ir_elementwise_bracket(x, c(1, 2, 2), c(1, 3, 2)), c(1L, 6L, 4L))
  expect_equal(ir_elementwise_bracket(x, 2, 1:3), c(2L, 4L, 6L))
  expect_equal(ir_elementwise_bracket(1:5, 2:3), 2:3)
  code <- quote({
    for (p in 1:P) {
      z[p] ~ dnorm(0, sd = 1)
      for (i in 1:J) {
        for (k in 1:2) {
          eta[p, i, k] <- z[p] - beta[sid[i, k]]
        }
        y[p, i] ~ dbern(ilogit(eta[p, i, 1] + eta[p, i, 2]))
      }
    }
    for (s in 1:S) {
      beta[s] ~ dnorm(0, sd = 3)
    }
  })
  set.seed(1)
  n_p <- 200
  sid <- matrix(c(1, 2, 3, 3, 4, 5), 3, 2)
  y <- matrix(rbinom(n_p * 3, 1, 0.5), n_p, 3)
  b <- jaba(code, constants = list(P = n_p, J = 3, S = 5, sid = sid), data = list(y = y),
    inits = list(beta = rep(0, 5)), fixed = "beta", sr = "z")
  decl <- b$ir$decls[[which(vapply(b$ir$decls, `[[`, character(1), "target") == "eta")]]
  beta_ref <- decl$refs[[which(vapply(decl$refs, `[[`, character(1), "var") == "beta")]]
  expect_equal(lengths(beta_ref$axes), decl$n_rows)
  expect_true(is.finite(b$obj$fn(b$obj$par)))
})

# jaba adc85fa：cut(se = "auto") 是預設，301 個獨立單位選堆疊三明治
test_that("cut(se = \"auto\") picks the stacked sandwich with 301 independent units", {
  skip_if_not_installed("lavaan")
  hs <- lavaan::HolzingerSwineford1939
  y_wide <- as.matrix(hs[, paste0("x", 1:6)])
  nh <- nrow(y_wide)
  dat <- list(y = as.vector(y_wide), person = rep(seq_len(nh), 6), ind = rep(1:6, each = nh),
    f1 = c(1, 1, 1, 0, 0, 0), f2 = c(0, 0, 0, 1, 1, 1), n = nh, n_ind = 6)
  m_auto <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut()
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
  m_sw <- jaba_model({
    nu ~ normal(0, 10, dim = n_ind) |> cut(se = "sandwich")
    lambda ~ normal(0, 10, dim = n_ind) |> cut()
    sigma ~ half_normal(10, dim = n_ind) |> cut()
    beta ~ normal(0, 10)
    eta1 ~ normal(0, 1, dim = n) |> laplace()
    eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
    y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
  })
  fit_auto <- jaba(m_auto, data = dat, method = "ml")
  fit_sw <- jaba(m_sw, data = dat, method = "ml")
  expect_equal(fit_auto$modular$se, "sandwich")
  expect_equal(fit_auto$modular$se_auto$n_unit, nh)
  expect_equal(sqrt(diag(vcov(fit_auto))), sqrt(diag(vcov(fit_sw))))
  expect_match(paste(capture.output(print(fit_auto)), collapse = "\n"), "se = \"auto\": 301 independent units")
})
