# r10 A1：從 IR 分類（R/torch_class.R）。只分類，不改分派
cls_of <- function(m, d) {
  prog <- suppressWarnings(suppressMessages(jaba_torch_program(m, d, bayes = FALSE)))
  jt_classify(prog$meta$ir)
}

test_that("jt_classify gives classes 0 to 4 on small models", {
  skip_if_no_torch()
  set.seed(1)
  N <- 40L
  J <- 6L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  d <- list(y = rbinom(N * J, 1, 0.5), person = g$p, item = g$i, N = N, J = J)

  c0 <- cls_of(jaba({
    mu ~ normal(0, 3)
    y ~ bernoulli(logit = mu)
  }), d)
  expect_identical(c0$class, 0L)

  c1 <- cls_of(jaba({
    b ~ normal(0, 3, dim = J)
    s ~ pc_sd(2, 0.01)
    theta ~ normal(0, s, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[person] - b[item])
  }), d)
  expect_identical(c1$class, 1L)
  expect_identical(c1$n_unit, N)
  expect_true(c1$elgm_static)

  c1q <- cls_of(jaba({
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item])
  }), d)
  expect_identical(c1q$class, 1L)
  expect_true(c1q$quad_ok)

  # 交叉：兩邊都 laplace()，或人用 integrate()、題目用 laplace()（torch_laplace_quad 的 Louis）
  c2 <- cls_of(jaba({
    mu ~ normal(0, 3)
    s ~ pc_sd(2, 0.01)
    t ~ pc_sd(2, 0.01)
    u ~ normal(0, s, dim = N) |> laplace()
    v ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = mu + u[person] + v[item])
  }), d)
  expect_identical(c2$class, 2L)
  expect_identical(c2$p_vars, "u")
  expect_identical(c2$n_comp, 1L)

  c2q <- cls_of(jaba({
    mu ~ normal(0, 3)
    t ~ pc_sd(2, 0.01)
    u ~ normal(0, 1, dim = N) |> integrate()
    v ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = mu + u[person] + v[item])
  }), d)
  expect_identical(c2q$class, 2L)
  expect_identical(c2q$p_vars, "u")

  # 巢套：每校 20 人，一個單位 21 維（> 16），分成學生（消去）和學校（保留），每校一個元件
  S <- 2L
  d3 <- c(d, list(sch = rep(seq_len(S), each = N / S), S = S))
  c3 <- cls_of(jaba({
    b ~ normal(0, 3, dim = J)
    sd_s ~ pc_sd(2, 0.01)
    school ~ normal(0, sd_s, dim = S) |> laplace()
    theta ~ normal(school[sch], 1, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[person] - b[item])
  }), d3)
  expect_identical(c3$class, 3L)
  expect_identical(c3$n_comp, S)

  # 一條鏈：同一個變數的元素連成一個 20 維的單位，分不成兩側
  K <- 20L
  d4 <- list(y = rnorm(K - 1L), a = seq_len(K - 1L), b = seq_len(K - 1L) + 1L, K = K)
  c4 <- cls_of(jaba({
    s ~ pc_sd(2, 0.01)
    u ~ normal(0, s, dim = K) |> laplace()
    y ~ normal(u[a] + u[b], 1)
  }), d4)
  expect_identical(c4$class, 4L)
  expect_identical(c4$k_lap, K)
})

test_that("jaba_fit records the class without changing the fit", {
  skip_if_no_torch()
  set.seed(2)
  N <- 30L
  J <- 5L
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  d <- list(y = rbinom(N * J, 1, 0.5), person = g$p, item = g$i, N = N, J = J)
  f <- suppressWarnings(jaba_fit(jaba({
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item])
  }), d, method = "ml"))
  expect_identical(f$structure_class$class, 1L)
  expect_identical(f$backend, "torch_quad")
})
