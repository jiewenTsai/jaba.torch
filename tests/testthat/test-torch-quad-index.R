# integrate() 變數的各種讀法：在高斯模型上，q = 1、3、7 都要等於精確的 nll（第八輪，review_r6 第 3 項）
idx_setup <- function() {
  set.seed(1); G <- 20; gi <- rep(1:G, each = 15); n <- length(gi)
  x <- rnorm(n); z0 <- rnorm(G); z1 <- rnorm(G)
  y <- 100 + 25 * z0[gi] + (2 + 3 * z1[gi]) * x + rnorm(n, 0, 5)
  list(G = G, g = gi, y = y, x = x, N = n)
}
idx_fn <- function(m, dat, ini, q) {
  ob <- suppressMessages(as_objective(m, dat, inits = ini, bayes = FALSE, points = q))
  ob$refresh_centers(ob$par)
  ob$fn(ob$par)
}

test_that("column indexing u[g, k] and u[k, g] of a matrix integrate() variable matches lme4 for q = 1, 3, 7", {
  skip_if_no_torch()
  skip_if_not_installed("lme4")
  dat <- idx_setup()
  fm <- lme4::lmer(y ~ 1 + x + (1 + x || g), data = data.frame(y = dat$y, x = dat$x, g = dat$g), REML = FALSE)
  vc <- as.data.frame(lme4::VarCorr(fm)); fe <- lme4::fixef(fm)
  ref <- -as.numeric(stats::logLik(fm))
  ini <- list(b = fe[[1]], bx = fe[[2]], sig = vc$sdcor[1], sigx = vc$sdcor[2], s = vc$sdcor[3])
  m_gk <- jaba_model({
    b ~ normal(0, 1000); bx ~ normal(0, 100); sig ~ exponential(0.01); sigx ~ exponential(0.1); s ~ exponential(0.1)
    z ~ normal(0, 1, dim = c(G, 2)) |> integrate()
    y ~ normal(b + sig * z[g, 1] + (bx + sigx * z[g, 2]) * x, s)
  })
  # 單位在第二個索引：以前快速路徑把它當成 (G, 2)，q = 1、3、7 分別錯 24、31、34（第八輪）
  m_kg <- jaba_model({
    b ~ normal(0, 1000); bx ~ normal(0, 100); sig ~ exponential(0.01); sigx ~ exponential(0.1); s ~ exponential(0.1)
    z ~ normal(0, 1, dim = c(2, G)) |> integrate()
    y ~ normal(b + sig * z[1, g] + (bx + sigx * z[2, g]) * x, s)
  })
  for (m in list(m_gk, m_kg)) {
    v <- vapply(c(1, 3, 7), function(q) idx_fn(m, dat, ini, q), numeric(1))
    expect_lt(max(abs(v - ref)), 1e-6)
  }
})

test_that("a whole-vector read sum(u) is integrated jointly (small G) and errors clearly when too many elements", {
  skip_if_no_torch()
  set.seed(3); G <- 3; gi <- rep(1:G, each = 6); n <- length(gi)
  y <- 50 + 10 * rnorm(G)[gi] + rnorm(n, 0, 3)
  dat <- list(G = G, g = gi, y = y, ybar = 0.7)
  ini <- list(b = 50, sig = 9, s = 3)
  m <- jaba_model({
    b ~ normal(0, 1000); sig ~ exponential(0.01); s ~ exponential(0.1)
    z ~ normal(0, 1, dim = G) |> integrate()
    y ~ normal(b + sig * z[g], s)
    ybar ~ normal(sum(z) / G, 0.5)
  })
  # 精確值：(y, ybar) 聯合常態
  A <- rbind(diag(G)[gi, ] * ini$sig, rep(1 / G, G))
  S <- A %*% t(A) + diag(c(rep(ini$s^2, n), 0.5^2))
  ref <- -mvtnorm::dmvnorm(c(y, dat$ybar), c(rep(ini$b, n), 0), S, log = TRUE)
  v <- vapply(c(1, 3, 7), function(q) idx_fn(m, dat, ini, q), numeric(1))
  expect_lt(max(abs(v - ref)), 1e-6)
  dat$G <- 8; dat$g <- rep(1:8, length.out = n)
  expect_error(idx_fn(m, dat, ini, 3), "has 8 latent elements.*sum\\(u\\)")
})
