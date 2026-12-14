# 三層（|> integrate() 加 |> laplace()）：內層 ψ 的 Hessian 用 Louis 恆等式（預設，手推的加速器）或穿過 θ 求積的
# AD 批次 Hessian（options(jaba.torch.louis = FALSE)，參照答案）。兩者是同一個量的兩種算法，fn、gr 要一致（TE94，P3）
louis_vs_ad <- function(m, dat, points = 3L) {
  mk <- function(louis) {
    withr::local_options(jaba.torch.louis = louis)
    as_objective(m, dat, points = points, adaptive = FALSE, he_mode = "none")
  }
  o_l <- mk(TRUE)
  o_a <- mk(FALSE)
  p <- o_l$par + seq(-0.05, 0.05, length.out = length(o_l$par))
  list(dfn = abs(o_l$fn(p) - o_a$fn(p)), dgr = max(abs(as.numeric(o_l$gr(p)) - as.numeric(o_a$gr(p)))))
}

test_that("Louis and the AD Hessian agree: person x item, 2D factor, random item residuals", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(7)
  N <- 40L; J <- 6L; dim_of <- rep(1:2, each = 3L)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  th <- matrix(rnorm(N * 2), N)
  y <- rbinom(nrow(g), 1, plogis(th[cbind(g$person, dim_of[g$item])] - rnorm(J)[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, dim_of = dim_of, x = rnorm(J), N = N, J = J, K = 2L, zero = c(0, 0))
  m <- jaba({
    R ~ lkj_corr(eta = 2, dim = K)
    a ~ pc_sd(2, 0.01, dim = J)
    beta ~ normal(0, 3)
    sd_b ~ pc_sd(2, 0.01)
    b ~ normal(beta * x, sd_b, dim = J) |> laplace()
    theta ~ multi_normal(zero, cov = R, dim = N) |> integrate()
    y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
  })
  o <- louis_vs_ad(m, dat)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})

test_that("Louis and the AD Hessian agree: person x rater, random rater severity", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(8)
  N <- 40L; J <- 4L; Rr <- 6L
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  g$rater <- sample.int(Rr, nrow(g), replace = TRUE)
  y <- rbinom(nrow(g), 1, plogis(rnorm(N)[g$person] - rnorm(Rr, 0, 0.5)[g$rater]))
  dat <- list(y = y, person = g$person, item = g$item, rater = g$rater, N = N, J = J, Rr = Rr)
  m <- jaba({
    b ~ normal(0, 3, dim = J)
    sd_r ~ pc_sd(2, 0.01)
    s ~ normal(0, sd_r, dim = Rr) |> laplace()
    theta ~ normal(0, 1, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] - b[item] - s[rater])
  })
  o <- louis_vs_ad(m, dat)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
})
