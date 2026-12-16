# lumos_linpred 融合核心接進 find_mode（TE126）：開與關的 fn、gr 要一致；不合條件的模式要退回 torch，結果照樣一致
skip_if_not_installed("torch")
skip_if_not(torch::torch_is_installed())
skip_if_not("lumos_linpred_fgh" %in% getNamespaceExports("lumos"))

lp_data <- function(N = 150L, J = 5L, seed = 11L) {
  set.seed(seed)
  th <- rnorm(N)
  a <- runif(J, 0.6, 1.6)
  d <- rnorm(J, 0, 0.8)
  person <- rep(seq_len(N), J)
  item <- rep(seq_len(J), each = N)
  y <- rbinom(N * J, 1, plogis(a[item] * th[person] + d[item]))
  list(y = y, person = person, item = item, N = N, J = J)
}

lp_compare <- function(m, dat) {
  old <- options(jaba.torch.linpred = FALSE, jaba.torch.jit = "tape")
  on.exit(options(old), add = TRUE)
  fit0 <- suppressWarnings(jaba_fit(m, dat, method = "map"))
  mu <- unname(fit0$par)
  pts <- lapply(c(-0.3, 0, 0.25), \(s) mu + s)
  one <- function(on) {
    options(jaba.torch.linpred = on)
    o <- suppressWarnings(suppressMessages(as_objective(m, dat, inits = list(), bayes = TRUE,
      points = NULL, adaptive = TRUE, he_mode = "none")))
    invisible(o$refresh_centers(mu))
    list(fn = vapply(pts, o$fn, numeric(1)), gr = do.call(rbind, lapply(pts, o$gr)))
  }
  list(off = one(FALSE), on = one(TRUE))
}

test_that("linpred kernel gives the same fn and gr as torch (slope-intercept 2PL, psi x theta)", {
  dat <- lp_data()
  m <- jaba({
    sd_d ~ lognormal(0, 0.5)
    a ~ normal(1, 0.5, dim = J) |> laplace()
    d ~ normal(0, sd_d, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  r <- lp_compare(m, dat)
  expect_equal(r$on$fn, r$off$fn, tolerance = 1e-9)
  expect_equal(r$on$gr, r$off$gr, tolerance = 1e-7)
})

test_that("a model outside the kernel's scope (psi x psi) falls back to torch with the same result", {
  dat <- lp_data(seed = 12L)
  m <- jaba({
    sd_b ~ lognormal(0, 0.5)
    a ~ normal(1, 0.5, dim = J) |> laplace()
    b ~ normal(0, sd_b, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * (theta[person] - b[item]))
  })
  r <- lp_compare(m, dat)
  expect_equal(r$on$fn, r$off$fn, tolerance = 1e-9)
  expect_equal(r$on$gr, r$off$gr, tolerance = 1e-7)
})

test_that("report() through the kernel (H, sd and the TMC mean) matches the torch path (TE134)", {
  dat <- lp_data(seed = 13L)
  m <- jaba({
    sd_d ~ lognormal(0, 0.5)
    a ~ normal(1, 0.5, dim = J) |> laplace()
    d ~ normal(0, sd_d, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  old <- options(jaba.torch.linpred = TRUE, jaba.torch.jit = "tape")
  on.exit(options(old), add = TRUE)
  fit0 <- suppressWarnings(jaba_fit(m, dat, method = "map"))
  mu <- unname(fit0$par)
  o <- suppressWarnings(suppressMessages(as_objective(m, dat, inits = list(), bayes = TRUE,
    points = NULL, adaptive = TRUE, he_mode = "none")))
  invisible(o$refresh_centers(mu))
  for (s in c(-0.2, 0.15)) {
    options(jaba.torch.linpred_report = TRUE)
    rk <- o$report(mu + s)
    options(jaba.torch.linpred_report = FALSE)
    rq <- o$report(mu + s)
    for (f in c("mode", "sd", "tmc_mean")) expect_equal(unlist(rk[[f]]), unlist(rq[[f]]), tolerance = 1e-9)
    # the TMC correction is not zero here, so the comparison checks it
    expect_gt(max(abs(unlist(rq$tmc_mean) - unlist(rq$mode))), 1e-6)
  }
})

test_that("the fast build path and the direct warm start give the same fn and gr as full checks (TE137)", {
  dat <- lp_data(seed = 17L)
  m <- jaba({
    sd_d ~ lognormal(0, 0.5)
    a ~ normal(1, 0.5, dim = J) |> laplace()
    d ~ normal(0, sd_d, dim = J) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person] + d[item])
  })
  old <- options(jaba.torch.linpred = TRUE, jaba.torch.jit = "tape")
  on.exit(options(old), add = TRUE)
  fit0 <- suppressWarnings(jaba_fit(m, dat, method = "map"))
  mu <- unname(fit0$par)
  pts <- lapply(c(-0.3, -0.1, 0.05, 0.2, 0.35), \(s) mu + s)
  run <- function(chk, wd) {
    options(jaba.torch.linpred_check_every = chk, jaba.torch.linpred_warm_direct = wd)
    o <- suppressWarnings(suppressMessages(as_objective(m, dat, inits = list(), bayes = TRUE,
      points = NULL, adaptive = TRUE, he_mode = "none")))
    invisible(o$refresh_centers(mu))
    list(f = vapply(pts, o$fn, numeric(1)), g = o$gr(pts[[5]]))
  }
  ref <- run(1L, FALSE)
  fast <- run(3L, TRUE)
  expect_equal(fast$f, ref$f, tolerance = 1e-10)
  expect_equal(fast$g, ref$g, tolerance = 1e-8)
})
