# 快速 Laplace 路徑接受 logit 轉換（dbeta 先驗的外層參數，例如 lkj_corr 的典型偏相關）：
# 和同一個程式的通用 Laplace（torch_laplace_prog_obj）比 fn、gr；bayes = TRUE 時含 log Jacobian（TE90）
fast_vs_generic <- function(m, dat, bayes) {
  prog <- jaba_torch_program(m, dat, bayes = bayes)
  fast <- torch_fast_laplace_obj(prog)
  gen <- torch_laplace_prog_obj(prog, he_mode = "none")
  list(fast = fast, gen = gen)
}

test_that("fast Laplace with a logit-scale parameter matches the generic Laplace (block-diagonal)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(91)
  N <- 120L; J <- 6L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  th <- rnorm(N, 0, 1.2); b_true <- seq(-1, 1, length.out = J)
  y <- rbinom(nrow(g), 1L, plogis(th[g$p] - b_true[g$i]))
  dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)
  m <- jaba({
    rc ~ beta(2, 2)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 2 * rc, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  for (bayes in c(FALSE, TRUE)) {
    o <- fast_vs_generic(m, dat, bayes)
    expect_false(is.null(o$fast))
    expect_true(o$fast$env$backend %in% c("torch_elgm", "torch_schur"))
    p <- o$gen$par + seq(-0.1, 0.1, length.out = length(o$gen$par))
    expect_lt(abs(o$fast$fn(p) - o$gen$fn(p)), 1e-6)
    expect_lt(max(abs(as.numeric(o$fast$gr(p)) - as.numeric(o$gen$gr(p)))), 1e-5)
  }
})

test_that("fast Laplace with lkj-style correlation via a beta parameter matches the generic Laplace (Schur)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  N <- 150L; J <- 8L; dim_of <- rep(1:2, each = 4L)
  th <- matrix(rnorm(N * 2), N) %*% chol(matrix(c(1, 0.5, 0.5, 1), 2))
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(1.5 * th[cbind(g$person, dim_of[g$item])] - seq(-1, 1, length.out = J)[g$item]))
  d1 <- as.numeric(dim_of[g$item] == 1)
  dat <- list(y = y, person = g$person, item = g$item, d1 = d1, d2 = 1 - d1, N = N, J = J)
  m <- jaba({
    rc ~ beta(2, 2)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    t1 ~ normal(0, 1, dim = N) |> laplace()
    t2 ~ normal(0, 1, dim = N) |> laplace()
    y ~ bernoulli(logit = a[item] * (d1 * t1[person] + d2 * ((2 * rc - 1) * t1[person] + sqrt(1 - (2 * rc - 1)^2) * t2[person])) - b[item])
  })
  o <- suppressWarnings(fast_vs_generic(m, dat, TRUE))
  expect_false(is.null(o$fast))
  p <- o$gen$par + seq(-0.05, 0.05, length.out = length(o$gen$par))
  expect_lt(abs(o$fast$fn(p) - o$gen$fn(p)), 1e-6)
  expect_lt(max(abs(as.numeric(o$fast$gr(p)) - as.numeric(o$gen$gr(p))) / (1 + abs(as.numeric(o$gen$gr(p))))), 1e-6)
})
