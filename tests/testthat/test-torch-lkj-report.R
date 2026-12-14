# lkj_corr() 的相關矩陣輸出（F7，12-15 科學組與工程組）：report 與 summary_orig 原本只給 R_cpc
# （u = (r + 1) / 2，不是相關係數），fit$report$R 還會靠 $ 的部分比對拿到 R_cpc

test_that("lkj_corr_t matches the jaba.ir construction and its AD Jacobian matches finite differences", {
  skip_if_no_torch()
  x <- c(0.4, -0.7, 1.1)
  o <- lkj_corr_num(x)
  expect_gt(min(eigen(o$R, symmetric = TRUE)$values), 0)
  expect_equal(diag(o$R), rep(1, 3))
  # lkj_inits() 是 R → R_cpc 的反函數（同一個先列後欄順序）
  m0 <- jaba({
    R ~ lkj_corr(eta = 2, dim = 3)
  })
  expect_lt(max(abs(lkj_inits(m0, list(R = o$R))$R_cpc - plogis(x))), 1e-12)
  x_t <- tt(x)$requires_grad_(TRUE)
  r_t <- lkj_corr_t(x_t)$r
  expect_true(r_t$dtype == torch::torch_float64()) # R 純量在左會升成 float32（P1 的坑）
  J_ad <- t(vapply(1:3, function(m) as.numeric(torch::autograd_grad(r_t[m], x_t, retain_graph = TRUE)[[1L]]), numeric(3)))
  J_fd <- vapply(1:3, function(j) {
    e <- replace(numeric(3), j, 1e-6)
    (lkj_corr_num(x + e)$r - lkj_corr_num(x - e)$r) / 2e-6
  }, numeric(3))
  expect_lt(max(abs(J_ad - J_fd)), 1e-8)
})

test_that("a K = 2 fit reports R itself and the correlation row r = 2u - 1 with SE(r) = 2 SE(u)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(7)
  N <- 150L
  J <- 8L
  dim_of <- rep(1:2, each = 4L)
  th <- matrix(rnorm(N * 2), N) %*% chol(matrix(c(1, 0.5, 0.5, 1), 2))
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(1.5 * th[cbind(g$person, dim_of[g$item])] - seq(-1, 1, length.out = J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, dim_of = dim_of, N = N, J = J, K = 2L, zero = c(0, 0))
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  })
  f <- suppressWarnings(jaba_fit(m, dat, method = "ml"))
  so <- f$summary_orig
  u <- so[so$par == "R_cpc", ]
  r <- so[so$par == "R[2,1]", ]
  expect_identical(r$transform, "lkj_corr")
  expect_equal(r$mean, 2 * u$mean - 1, tolerance = 1e-12)
  expect_equal(r$sd, 2 * u$sd, tolerance = 1e-10)
  expect_true(r$q025 > -1 && r$q975 < 1 && r$q025 < r$mean && r$mean < r$q975)
  expect_true(is.matrix(f$report$R))
  expect_equal(f$report$R[2, 1], r$mean, tolerance = 1e-12)
})
