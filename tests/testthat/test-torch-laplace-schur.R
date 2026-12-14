# 通用 Laplace 的交叉結構（TE94，P2）：p 側自成小塊、q 側少量交叉元素時，H 用一次批次反傳得到，
# Newton 步與 log det 用 Schur 補數。和同一個程式的稠密 Hessian（options(jaba.torch.laplace_schur = FALSE)）比
# fn、gr、事後標準差與 TMC 平均
schur_vs_dense <- function(m, dat) {
  prog <- jaba_torch_program(m, dat, bayes = FALSE)
  sch <- torch_laplace_prog_obj(prog, he_mode = "none")
  old <- options(jaba.torch.laplace_schur = FALSE)
  on.exit(options(old))
  den <- torch_laplace_prog_obj(prog, he_mode = "none")
  p <- sch$par + seq(-0.1, 0.1, length.out = length(sch$par))
  rs <- sch$report(p)
  rd <- den$report(p)
  list(schur = sch$laplace_inner$is_schur, dense = den$laplace_inner$is_schur,
    dfn = abs(sch$fn(p) - den$fn(p)), dgr = max(abs(sch$gr(p) - den$gr(p))),
    dmode = max(abs(unlist(rs$mode) - unlist(rd$mode))), dsd = max(abs(unlist(rs$sd) - unlist(rd$sd))),
    dtmc = max(abs(unlist(rs$tmc_mean) - unlist(rd$tmc_mean))))
}

expect_schur_matches <- function(o) {
  expect_true(o$schur)
  expect_false(o$dense)
  expect_lt(o$dfn, 1e-8)
  expect_lt(o$dgr, 1e-7)
  expect_lt(o$dmode, 1e-7)
  expect_lt(o$dsd, 1e-8)
  expect_lt(o$dtmc, 1e-7)
}

crossed_data <- function(N, J, seed) {
  set.seed(seed)
  g <- expand.grid(p = seq_len(N), i = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(rnorm(N)[g$p] - seq(-1, 1, length.out = J)[g$i]))
  list(y = y, p = g$p, i = g$i, N = N, J = J)
}

test_that("crossed person x item Laplace: Schur structure matches the dense Hessian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- crossed_data(40L, 5L, 2)
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  expect_schur_matches(schur_vs_dense(m, dat))
})

test_that("Schur structure with two latent dimensions per person matches the dense Hessian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- crossed_data(30L, 6L, 3)
  dat$dim_of <- rep(1:2, each = 3L)
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    theta ~ normal(0, s, dim = c(N, 2)) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p, dim_of[i]] - b[i])
  })
  expect_schur_matches(schur_vs_dense(m, dat))
})

test_that("Schur structure with two crossed q-side variables (items and raters) matches the dense Hessian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- crossed_data(30L, 5L, 4)
  dat$k <- rep(1:2, length.out = length(dat$y))
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    r ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    c ~ normal(0, r, dim = 2) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i] + c[k])
  })
  expect_schur_matches(schur_vs_dense(m, dat))
})

test_that("a block-diagonal Laplace does not use the Schur structure", {
  skip_if_no_torch()
  dat <- crossed_data(20L, 4L, 5)
  m <- jaba({
    s ~ exponential(1)
    b ~ normal(0, 3, dim = J)
    theta ~ normal(0, s, dim = N) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  o <- torch_laplace_prog_obj(jaba_torch_program(m, dat, bayes = FALSE), he_mode = "none")
  expect_false(o$laplace_inner$is_schur)
  expect_true(o$laplace_inner$is_block)
})
