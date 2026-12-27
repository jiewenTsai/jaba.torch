# jaba_casewise()、jaba_ipcr()、jaba_score_test()、jaba_dif_tree()（E30、D17）
two_pl <- function() jaba.ir::jaba_model({
  a ~ normal(1, 10, dim = J)
  d ~ normal(0, 10, dim = J)
  th ~ normal(0, 1, dim = N) |> quadrature(points = 21)
  y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
})
long_2pl <- function(y) list(N = nrow(y), J = ncol(y), person = rep(seq_len(nrow(y)), ncol(y)),
  item = rep(seq_len(ncol(y)), each = nrow(y)), y = as.vector(y))
sim_y <- function(n, a, d, seed, shift = 0, group = rep(1, n)) {
  set.seed(seed)
  th <- rnorm(n)
  eta <- outer(th, a) + matrix(d, n, length(d), byrow = TRUE)
  eta[group == 2, 1] <- eta[group == 2, 1] + shift
  matrix(rbinom(length(eta), 1, plogis(eta)), n)
}
golden_case <- function(id) {
  gd <- Sys.getenv("JABA_GOLDEN_DIR")
  f <- file.path(gd, "ref_casewise", paste0(id, ".rds"))
  if (!nzchar(gd) || !file.exists(f)) skip("JABA_GOLDEN_DIR with ref_casewise/ not set")
  readRDS(f)
}

test_that("per-unit log-likelihoods and scores equal the closed form and sum to the fit (2PL, MML)", {
  y <- sim_y(200, c(1, 1.5, 0.8, 1.2), c(0, -0.5, 0.5, 1), seed = 1)
  f <- jaba_fit(two_pl(), long_2pl(y), method = "mml", threads = 1L)
  cw <- jaba_casewise(f)
  expect_equal(cw$loglik_total, cw$loglik_fit, tolerance = 1e-6)
  expect_lt(max(abs(colSums(cw$scores))), 1e-3)
  # 參照：101 點非適應 GH 的逐人邊際對數概似，中央差分
  gh <- lumos::lumos_ghq_1d(101)
  ll <- function(p) {
    eta <- outer(gh$nodes, p[1:4]) + matrix(p[5:8], length(gh$nodes), 4, byrow = TRUE)
    lp <- y %*% t(plogis(eta, log.p = TRUE)) + (1 - y) %*% t(plogis(-eta, log.p = TRUE))
    apply(lp, 1, \(r) max(r) + log(sum(gh$weights * exp(r - max(r)))))
  }
  p0 <- unlist(lapply(f$par, as.numeric))
  expect_equal(cw$loglik, ll(p0), tolerance = 1e-8)
  fd <- sapply(1:8, \(k) { e <- replace(numeric(8), k, 1e-5); (ll(p0 + e) - ll(p0 - e)) / 2e-5 })
  expect_lt(max(abs(cw$scores - fd)), 1e-6)
  expect_equal(unname(colMeans(cw$ipc)), unname(p0), tolerance = 1e-4)
})

test_that("MAP: the scores sum to minus the prior gradient, the centred scores to zero", {
  y <- sim_y(150, c(1, 1.5, 0.8, 1.2), c(0, -0.5, 0.5, 1), seed = 2)
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 21)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, long_2pl(y), method = "map", threads = 1L)
  cw <- jaba_casewise(f)
  expect_true(cw$bayes)
  pv <- torch::torch_cat(lapply(f$par, \(t) t$detach()$reshape(-1)))$requires_grad_(TRUE)
  mod <- f$spec$module
  lens <- vapply(f$par, \(t) as.integer(t$numel()), 1L)
  pl <- list(a = pv[1:4], d = pv[5:8])
  g_prior <- -as.numeric(torch::autograd_grad(mod$prior(pl), pv)[[1]])   # prior() 是負的 log 先驗
  expect_lt(max(abs(colSums(cw$scores) + g_prior)), 1e-3)
  expect_gt(max(abs(colSums(cw$scores))), 0.1)
  expect_lt(max(abs(colSums(cw$scores_centred))), 1e-10)
})

test_that("golden g217, g218: scores, IPCs, IPCR and score tests equal RTMB jaba (and mirt)", {
  for (id in c("g217", "g218")) {
    r <- golden_case(id)
    f <- jaba_fit(two_pl(), long_2pl(r$data$y), method = "mml", threads = 1L)
    cw <- jaba_casewise(f, points = r$q)
    expect_equal(unname(unlist(lapply(f$par, as.numeric))), unname(r$par), tolerance = 1e-4)
    expect_lt(max(abs(cw$loglik - r$loglik)), 1e-4)
    expect_lt(max(abs(cw$scores - r$scores)), 1e-4)
    expect_lt(max(abs(cw$eap[, 1] - r$eap)), 1e-4)
    expect_lt(max(abs(cw$ipc - r$ipc)) / max(abs(r$ipc)), 1e-4)
    if (id == "g217") expect_lt(max(abs(cw$scores - r$mirt_scores)), 1e-4)
    if (id == "g218") {
      ip <- jaba_ipcr(f, data.frame(g2 = as.numeric(r$data$group == 2)), parameters = paste0("d[", 1:5, "]"), casewise = cw)
      expect_equal(ip$estimate, r$ipcr$estimate, tolerance = 1e-4)
      expect_equal(ip$se, r$ipcr$se, tolerance = 1e-4)
      st <- jaba_score_test(f, factor(r$data$group), by_item = TRUE, casewise = cw)
      expect_equal(st$statistic, c(r$score_test[["statistic"]], r$score_test_by_item[, "statistic"]), tolerance = 1e-4)
      expect_lt(st$p_holm[2], 1e-6)
      expect_true(all(st$p_holm[3:6] > 0.05))
    }
  }
})

test_that("golden g221 (Rasch with sigma) and g224 (random intercept) equal RTMB jaba", {
  r <- golden_case("g221")
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 5, dim = n_item)
    sigma ~ half_normal(3)
    theta ~ normal(0, sigma, dim = n) |> quadrature(points = 10)
    y ~ bernoulli(logit = theta[person] - b[item], observed = TRUE)
  })
  f <- jaba_fit(m, r$data, method = "mml", threads = 1L)
  cw <- jaba_casewise(f, points = r$q)
  sg <- exp(as.numeric(f$par$sigma))                  # RTMB: sigma 在自然尺度；jaba.torch: log sigma
  expect_lt(max(abs(cw$loglik - r$loglik)), 1e-5)
  expect_lt(max(abs(cbind(cw$scores[, 1:4], cw$scores[, 5] / sg) - r$scores)), 1e-5)
  expect_lt(max(abs(cw$ipc[, 1:4] - r$ipc[, 1:4])), 1e-4)

  r <- golden_case("g224")
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 10)
    su ~ half_normal(5)
    se ~ half_normal(5)
    u ~ normal(0, su, dim = J) |> quadrature(points = 3)
    y ~ normal(b + u[cl], se, observed = TRUE)
  })
  f <- jaba_fit(m, list(y = r$data$y, cl = r$data$cl, J = 30L), method = "mml", threads = 1L)
  cw <- jaba_casewise(f, points = 3)
  expect_lt(max(abs(cw$loglik - r$loglik)), 1e-5)
  expect_lt(max(abs(cw$scores - r$scores)), 1e-5)
  expect_lt(max(abs(cw$ipc - r$ipc)), 1e-4)
})

test_that("refitting on a subset of units equals a fit of the subset's data", {
  y <- sim_y(200, c(1, 1.5, 0.8, 1.2), c(0, -0.5, 0.5, 1), seed = 3)
  f <- jaba_fit(two_pl(), long_2pl(y), method = "mml", threads = 1L, se = FALSE)
  idx <- seq(1, 200, by = 2)
  f_sub <- jaba.torch:::casewise_refit(f, idx, "mml", 1L)
  f_new <- jaba_fit(two_pl(), long_2pl(y[idx, ]), method = "mml", threads = 1L, se = FALSE)
  expect_equal(f_sub$value, f_new$value, tolerance = 1e-8)
  expect_equal(unlist(lapply(f_sub$par, as.numeric)), unlist(lapply(f_new$par, as.numeric)), tolerance = 1e-5)
})

test_that("jaba_dif_tree() splits on the DIF variable only and not without DIF (MAP)", {
  skip_if_not_installed("partykit")
  skip_if_not_installed("strucchange")
  n <- 600
  set.seed(4)
  x <- data.frame(age = runif(n, 20, 60), noise = rnorm(n))
  y <- sim_y(n, c(1, 1.5, 0.8, 1.2, 1), c(0, -0.5, 0.5, 1, -0.3), seed = 4, shift = -1.2, group = 1 + (x$age > 40))
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, long_2pl(y), threads = 1L)
  tr <- jaba_dif_tree(f, x)
  expect_equal(length(partykit::nodeids(tr, terminal = TRUE)), 2L)
  expect_equal(names(tr$data)[partykit::split_node(tr$node)$varid], "age")
  y0 <- sim_y(n, c(1, 1.5, 0.8, 1.2, 1), c(0, -0.5, 0.5, 1, -0.3), seed = 5)
  f0 <- jaba_fit(m, long_2pl(y0), threads = 1L)
  expect_equal(length(partykit::nodeids(jaba_dif_tree(f0, x), terminal = TRUE)), 1L)
})

test_that("jaba_casewise() refuses laplace() layers", {
  set.seed(6)
  cl <- rep(1:20, each = 4)
  y <- 1 + rnorm(20)[cl] + rnorm(80)
  m <- jaba.ir::jaba_model({
    b ~ normal(0, 10)
    su ~ half_normal(5)
    se ~ half_normal(5)
    u ~ normal(0, su, dim = J) |> laplace()
    y ~ normal(b + u[cl], se, observed = TRUE)
  })
  f <- jaba_fit(m, list(y = y, cl = cl, J = 20L), method = "mml", threads = 1L)
  expect_error(jaba_casewise(f), "not independent")
})

test_that("jaba_dif_tree(impact =): the added latent regression equals one written in the model", {
  skip_if_not_installed("partykit")
  skip_if_not_installed("strucchange")
  n <- 400
  set.seed(11)
  g <- factor(sample(c("A", "B", "C"), n, TRUE))
  x <- rnorm(n)
  y <- sim_y(n, c(1, 1.5, 0.8, 1.2, 1), c(0, -0.5, 0.5, 1, -0.3), seed = 11)
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  dat <- long_2pl(y)
  f <- jaba_fit(m, dat, threads = 1L, se = FALSE, checks = FALSE)
  Z <- jaba.torch:::casewise_impact_design(data.frame(g = g, x = x))
  expect_equal(colnames(Z), c("g=B", "g=C", "x"))
  fz <- jaba.torch:::casewise_impact_fit(f, Z, "map", 1L)
  m_own <- jaba.ir::jaba_model({
    g1 ~ normal(0, 5)
    g2 ~ normal(0, 5)
    g3 ~ normal(0, 5)
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    th ~ normal(g1 * zb + g2 * zc + g3 * x, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f_own <- jaba_fit(m_own, c(dat, list(zb = (g == "B") * 1, zc = (g == "C") * 1, x = as.numeric(scale(x)))), threads = 1L,
    se = FALSE, checks = FALSE)
  expect_equal(fz$value, f_own$value, tolerance = 1e-8)
  expect_equal(as.numeric(fz$par$jaba_impact_1_2), as.numeric(f_own$par$g2), tolerance = 1e-4)
  # a node with groups A and B only: the coefficient of C is not identified there and stays at 0
  fb <- jaba.torch:::casewise_refit(fz, which(g != "C"), "map", 1L, Z)
  expect_identical(as.numeric(fb$par$jaba_impact_1_2), 0)
  expect_gt(abs(as.numeric(fb$par$jaba_impact_1_1)), 0)
})

test_that("jaba_dif_tree(): ability differences alone do not split the tree, and do without the adjustment", {
  skip_if_not_installed("partykit")
  skip_if_not_installed("strucchange")
  n <- 600
  set.seed(12)
  g <- factor(sample(c("A", "B"), n, TRUE))
  a <- c(1, 1.5, 0.8, 1.2, 1)
  eta <- outer(rnorm(n) + (g == "B"), a) + matrix(c(0, -0.5, 0.5, 1, -0.3), n, 5, byrow = TRUE)
  y <- matrix(rbinom(length(eta), 1, plogis(eta)), n)
  m <- jaba.ir::jaba_model({
    a ~ lognormal(0, 0.5, dim = J)
    d ~ normal(0, 2, dim = J)
    th ~ normal(0, 1, dim = N) |> quadrature(points = 15)
    y ~ bernoulli(logit = a[item] * th[person] + d[item], observed = TRUE)
  })
  f <- jaba_fit(m, long_2pl(y), threads = 1L, se = FALSE, checks = FALSE)
  leaves <- function(...) length(partykit::nodeids(jaba_dif_tree(f, data.frame(g = g), ...), terminal = TRUE))
  expect_equal(leaves(), 1L)
  expect_equal(leaves(impact = FALSE), 2L)
  expect_error(jaba_dif_tree(f, data.frame(g = g), impact = "h"), "not in `partition`")
})

test_that("jaba_save() / jaba_load(): the fit works after a round trip; node fits keep user-fixed parameters", {
  y <- sim_y(200, c(1, 1.5, 0.8, 1.2), c(0, -0.5, 0.5, 1), seed = 13)
  f <- jaba_fit(two_pl(), long_2pl(y), method = "mml", threads = 1L, fixed = list(d = c(0, NA, NA, NA)))
  file <- tempfile()
  jaba_save(f, file)
  h <- jaba_load(file)
  expect_equal(summary(h), summary(f), tolerance = 1e-8)
  expect_equal(h$engine$eval(h$par)$f, f$value, tolerance = 1e-8)
  expect_equal(jaba_casewise(h)$scores, jaba_casewise(f)$scores, tolerance = 1e-8)
  sub <- jaba.torch:::casewise_refit(h, 1:120, "mml", 1L)
  expect_equal(as.numeric(sub$par$d)[1], 0)
})

test_that("the derivatives without the C++ engine equal those with it", {
  skip_if_no_torch()
  skip_if_not(lumos::lumos_ad_available())
  x <- torch::torch_tensor(matrix(c(-0.4, 0.3, 1.1, 0.2, -0.7, 0.5), 3L, 2L), dtype = torch::torch_float64())
  fsum <- \(x) (torch::torch_exp(0.3 * x[, 1]) * x[, 2]$square() + x[, 1]$pow(4))$sum()
  h <- \(engine) as.array(jaba.torch:::casewise_unit_hessian(fsum, engine)(x))
  expect_equal(h(FALSE), h(TRUE), tolerance = 1e-12)
  v <- torch::torch_tensor(c(0.2, -0.5), dtype = torch::torch_float64())
  fn <- \(v) torch::torch_sin(x[, 1] * v[1]) + x[, 2] * v[2]$pow(3)
  j <- \(engine) as.array(jaba.torch:::casewise_jacobian(fn, v, engine))
  expect_equal(j(FALSE), j(TRUE), tolerance = 1e-12)
  # rows that no parameter reaches: the derivatives are 0
  fn <- \(v) x[, 1] * 2
  expect_identical(j(FALSE), matrix(0, 3L, 2L))
  expect_equal(j(TRUE), j(FALSE))
})
