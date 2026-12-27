# 兩步 cut 的堆疊三明治標準誤：常態模式的兩步都有封閉解，影響函數在 base R 裡手算
cut_norm_data <- function(seed = 5, N = 150L, J = 3L) {
  set.seed(seed)
  d <- expand.grid(person = seq_len(N), item = seq_len(J))
  x <- rnorm(N)
  # 兩個模組都錯：題目誤差的變異不同，x 的效果有二次項
  th <- 0.6 * x + 0.3 * x^2 + rnorm(N)
  c(as.list(d), list(y = th[d$person] - c(-1, 0, 1)[d$item] + rnorm(N * J, 0, c(0.6, 1, 1.5)[d$item]), x = x, N = N, J = J))
}
cut_norm_model <- function() jaba_model({ b ~ normal(0, 5, dim = J) |> cut(); beta ~ normal(0, 5)
  theta ~ normal(beta * x, 1, dim = N) |> quadrature(points = 11)
  y ~ normal(theta[person] - b[item], 1, observed = TRUE) })

test_that("se = \"sandwich\" is the stacked sandwich of a hand-written two-step normal model", {
  skip_if_not_installed("lumos")
  d <- cut_norm_data()
  Y <- matrix(d$y, d$N)
  J <- d$J
  ld <- function(mu, v) {  # 每個人的對數密度：共變數 I + v 11'
    S <- diag(J) + v
    R <- chol(S)
    -0.5 * colSums(backsolve(R, t(Y - mu), transpose = TRUE)^2) - sum(log(diag(R))) - 0.5 * J * log(2 * pi)
  }
  grad <- function(f, p) vapply(seq_along(p), \(k) { h <- 1e-5; e <- replace(0 * p, k, h); (f(p + e) - f(p - e)) / (2 * h) }, numeric(length(f(p))))
  # 步驟 1：b 與潛在 SD（平均 0）；步驟 2：位置與 beta，b 固定
  l1 <- function(p) ld(matrix(-p[1:J], d$N, J, byrow = TRUE), exp(2 * p[J + 1]))
  o1 <- nlminb(c(-colMeans(Y), 0), \(p) -sum(l1(p)), lower = -5, upper = 5, control = list(rel.tol = 1e-14))
  l2 <- function(q, b) ld(outer(q[1] + q[2] * d$x, b, `-`), 1)
  o2 <- optim(c(0, 0), \(q) -sum(l2(q, o1$par[1:J])), method = "BFGS", control = list(reltol = 1e-15))
  H1 <- optimHess(o1$par, \(p) -sum(l1(p)))
  H2 <- optimHess(o2$par, \(q) -sum(l2(q, o1$par[1:J])))
  if1 <- (grad(l1, o1$par) %*% solve(H1))[, 1:J]
  g2 <- function(b) colSums(grad(\(q) l2(q, b), o2$par))
  C <- vapply(1:J, \(k) { h <- 1e-3; e <- replace(numeric(J), k, h); (g2(o1$par[1:J] + e) - g2(o1$par[1:J] - e)) / (2 * h) }, numeric(2))
  if2 <- (grad(\(q) l2(q, o1$par[1:J]), o2$par) + if1 %*% t(C)) %*% solve(H2)
  cf <- jaba_cut(cut_norm_model(), d, se = "sandwich", threads = 1L)
  est <- lumos::lumos_pack(cf$stage2$par)
  expect_equal(unname(est), o2$par, tolerance = 1e-3)
  expect_equal(unname(cf$se), sqrt(colSums(if2^2)), tolerance = 5e-3)
  expect_identical(cf$se_kind, "sandwich")
  expect_identical(cf$shared_units, "theta")
  expect_output(print(cf), "SE: stacked sandwich")
  # 模式裡的 cut(se = "sandwich") 也生效；corrected 說明是切斷後驗的標準誤
  cc <- jaba_cut(cut_norm_model(), d, threads = 1L)
  expect_identical(cc$se_kind, "corrected")
  expect_equal(cc$vcov, cf$vcov_cut_posterior, tolerance = 1e-8)
  out <- paste(capture.output(print(cc)), collapse = " ")
  expect_match(out, "SE: of the cut posterior", fixed = TRUE)
  expect_match(out, "stage 1, `theta`: adaptive quadrature(11)", fixed = TRUE)
  expect_match(out, "stage 2, `theta`: adaptive quadrature(11)", fixed = TRUE)
  expect_match(out, "both stages use the same units (`theta`)", fixed = TRUE)
  m <- cut_norm_model()
  m$expr[[2L]] <- quote(b ~ normal(0, 5, dim = J) |> cut(se = "sandwich"))
  expect_no_warning(cm <- jaba_cut(m, d, threads = 1L))
  expect_equal(cm$se, cf$se, tolerance = 1e-8)
})

test_that("se = \"sandwich\" with other units in the two stages names se = \"corrected\", which works", {
  skip_if_not_installed("lumos")
  set.seed(1)
  N <- 120
  J <- 4
  id <- rep(1:N, J)
  it <- rep(1:J, each = N)
  th <- rnorm(N)
  et <- 0.5 * th + rnorm(N, 0, 0.8)
  d <- list(N = N, J = J, id = id, it = it, y = th[id] - it / 2 + rnorm(N * J), w = et[id] - it / 3 + rnorm(N * J))
  # stage 1 measures theta and eta apart (2 N units), stage 2 joins them by the regression (N units)
  m <- jaba_model({
    b ~ normal(0, 5, dim = J) |> cut(); k ~ normal(0, 5, dim = J) |> cut(); g ~ normal(0, 5); s ~ half_normal(2)
    theta ~ normal(0, 1, dim = N) |> quadrature()
    eta ~ normal(g * theta, s, dim = N) |> quadrature()
    y ~ normal(theta[id] - b[it], 1, observed = TRUE); w ~ normal(eta[id] - k[it], 1, observed = TRUE)
  })
  expect_error(jaba_cut(m, d, se = "sandwich", threads = 1L), "stage 1 has 240 and stage 2 has 120.*Use se = \"corrected\"")
  f <- jaba_cut(m, d, se = "corrected", threads = 1L)
  expect_true(all(f$se > 0))
})

test_that("collapsed variational inference: the shared effects are listed with their own estimates", {
  skip_if_not(lumos::lumos_ad_available())
  skip_if_not_installed("lumos")
  set.seed(2)
  N <- 80
  J <- 4
  R <- 6
  id <- rep(1:N, J)
  it <- rep(1:J, each = N)
  r <- sample(R, N * J, TRUE)
  v <- rnorm(R, 0, 0.7)
  d <- list(N = N, J = J, R = R, id = id, it = it, r = r, y = rnorm(N)[id] - it / 2 + v[r] + rnorm(N * J, 0, 0.5))
  m <- jaba_model({
    b ~ normal(0, 5, dim = J) |> cut(); s ~ half_normal(2); sr ~ half_normal(2); e ~ half_normal(2)
    v ~ normal(0, sr, dim = R) |> laplace()
    theta ~ normal(0, s, dim = N) |> quadrature()
    y ~ normal(theta[id] - b[it] + v[r], e, observed = TRUE)
  })
  f <- jaba_cut(m, d, psi_method = "cvi", threads = 1L)
  a <- jaba_cut(m, d, threads = 1L)
  s <- summary(f)
  at <- grepl("^v\\[", s$par)
  expect_identical(s$par, summary(a)$par)
  expect_equal(sum(at), R)
  expect_gt(cor(s$estimate[at], v), 0.95)
  expect_equal(s$estimate[at], summary(a)$estimate[at], tolerance = 0.05)
  expect_output(print(f), "the SEs of `v` are posterior SDs that take the cut parameters as known", fixed = TRUE)
})

test_that("se = \"sandwich\" stops before any fit when the units cannot be matched", {
  set.seed(1)
  d <- list(z1 = rnorm(20), y2 = rnorm(20), x1 = rnorm(20))
  m <- jaba_model({ mu ~ normal(0, 5) |> cut(from = z1); beta ~ normal(0, 5)
    z1 ~ normal(mu, 0.5, observed = TRUE); y2 ~ normal(mu + beta * x1, 0.8, observed = TRUE) })
  expect_error(jaba_cut(m, d, se = "sandwich"), "matched unit by unit.*se = \"corrected\"")
  d <- c(cut_norm_data(N = 30L), list(g = rep(1:5, 6), G = 5L))
  m <- jaba_model({ b ~ normal(0, 5, dim = J) |> cut(); beta ~ normal(0, 5); u ~ normal(0, 1, dim = G) |> laplace()
    theta ~ normal(beta * x + u[g], 1, dim = N) |> quadrature(points = 11)
    y ~ normal(theta[person] - b[item], 1, observed = TRUE) })
  expect_error(jaba_cut(m, d, se = "sandwich"), "`u` is integrated by laplace")
})
