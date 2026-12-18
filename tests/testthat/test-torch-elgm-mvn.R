# elgm 樣板的事前精度區塊（TE91）：潛在變數的 multi_normal 先驗（cov = R 或 prec = Q）走 torch_elgm，
# 和同一個程式的通用 Laplace 比 fn、gr、逐單位分數
mvn_data <- function(N = 120L, seed = 3) {
  set.seed(seed)
  J <- 8L
  dim_of <- rep(1:2, each = 4L)
  th <- matrix(rnorm(N * 2), N) %*% chol(matrix(c(1, 0.5, 0.5, 1), 2))
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1, plogis(1.5 * th[cbind(g$person, dim_of[g$item])] - seq(-1, 1, length.out = J)[g$item]))
  list(y = y, person = g$person, item = g$item, dim_of = dim_of, N = N, J = J, K = 2L, zero = c(0, 0))
}

mvn_compare <- function(m, dat, bayes) {
  prog <- jaba_torch_program(m, dat, bayes = bayes)
  list(fast = suppressMessages(torch_fast_laplace_obj(prog)), gen = torch_laplace_prog_obj(prog, he_mode = "none"))
}

test_that("lkj correlation via multi_normal(cov = R) goes through torch_elgm and matches the generic Laplace", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- mvn_data()
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    b ~ normal(0, 3, dim = J)
    theta ~ multi_normal(zero, cov = R, dim = N) |> laplace()
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  })
  for (bayes in c(FALSE, TRUE)) {
    o <- suppressWarnings(mvn_compare(m, dat, bayes))
    expect_identical(o$fast$env$backend, "torch_elgm")
    p <- o$gen$par + seq(-0.05, 0.05, length.out = length(o$gen$par))
    expect_lt(abs(o$fast$fn(p) - o$gen$fn(p)), 1e-6)
    g_f <- as.numeric(o$fast$gr(p))
    g_g <- as.numeric(o$gen$gr(p))
    expect_lt(max(abs(g_f - g_g) / (1 + abs(g_g))), 1e-6)
    if (!bayes) {
      # 逐單位分數（參數複製走 mvn_prep 的 [U, n_phi] 分支）：總和等於 −gr（obj$fn = −logLik）
      s_f <- o$fast$scores(p)
      expect_equal(dim(s_f), c(dat$N, length(p)))
      expect_lt(max(abs(colSums(s_f) + g_g) / (1 + abs(g_g))), 1e-6)
    }
  }
})

test_that("multi_normal(prec = Q) uses Q directly in the precision block", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- mvn_data(N = 100L, seed = 5)
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    b ~ normal(0, 3, dim = J)
    theta ~ multi_normal(zero, prec = R, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[person, dim_of[item]] - b[item])
  })
  o <- suppressWarnings(mvn_compare(m, dat, TRUE))
  expect_identical(o$fast$env$backend, "torch_elgm")
  p <- o$gen$par + seq(-0.05, 0.05, length.out = length(o$gen$par))
  expect_lt(abs(o$fast$fn(p) - o$gen$fn(p)), 1e-6)
  expect_lt(max(abs(as.numeric(o$fast$gr(p)) - as.numeric(o$gen$gr(p)))), 1e-5)
})
