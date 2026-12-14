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

test_that("Schur structure with p-side blocks of unequal size, bayes = TRUE and a partly observed q side matches the dense Hessian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- crossed_data(30L, 5L, 6)
  # 前 10 人多一個 xi：p 側的塊大小 2 與 1 混在一起（補齊）；b 的第 1 個元素是資料，只有 4 個進 ψ
  set.seed(9)
  g2 <- expand.grid(p2 = 1:10, i2 = 1:5)
  dat <- c(dat, list(N2 = 10L, p2 = g2$p2, i2 = g2$i2, y2 = rbinom(nrow(g2), 1, 0.5), b = c(0.5, NA, NA, NA, NA)))
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    xi ~ normal(0, 1, dim = N2) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
    y2 ~ bernoulli(logit = theta[p2] + xi[p2] - b[i2])
  })
  prog <- jaba_torch_program(m, dat, bayes = TRUE)
  sch <- torch_laplace_prog_obj(prog, he_mode = "none")
  expect_true(sch$laplace_inner$is_schur)
  expect_identical(sch$laplace_inner$K, 44L)
  withr::local_options(jaba.torch.laplace_schur = FALSE)
  den <- torch_laplace_prog_obj(prog, he_mode = "none")
  p <- sch$par + seq(-0.1, 0.1, length.out = length(sch$par))
  expect_lt(abs(sch$fn(p) - den$fn(p)), 1e-8)
  expect_lt(max(abs(sch$gr(p) - den$gr(p))), 1e-7)
  expect_lt(max(abs(unlist(sch$report(p)$sd) - unlist(den$report(p)$sd))), 1e-8)
})

test_that("Schur draw_random: q-side sd, half log det of S and draws follow N(v_hat, S^-1) from the dense Hessian", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- crossed_data(30L, 5L, 2)
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  prog <- jaba_torch_program(m, dat, bayes = FALSE)
  o <- torch_laplace_prog_obj(prog, he_mode = "none")
  p <- o$par + 0.05
  withr::with_options(list(jaba.torch.laplace_schur = FALSE), {
    den <- torch_laplace_prog_obj(prog, he_mode = "none")
  })
  Sq <- solve(as.matrix(den$laplace_inner$state(p)$H))[31:35, 31:35]
  dr <- o$laplace_schur$draw_random(p, draw = FALSE)
  rp <- o$report(p)
  expect_equal(dr$values$b, rp$mode$b, tolerance = 1e-10)
  expect_equal(dr$sd$b, sqrt(diag(Sq)), tolerance = 1e-8)
  expect_true(all(dr$sd$theta == 0))
  expect_equal(dr$half_ld_s, -0.5 * as.numeric(determinant(Sq)$modulus), tolerance = 1e-8)
  expect_identical(dr$n_i, 5L)
  set.seed(1)
  X <- t(replicate(4000L, o$laplace_schur$draw_random(p)$values$b))
  expect_lt(max(abs(cov(X) - Sq)) / max(Sq), 0.08)
  expect_lt(max(abs(colMeans(X) - rp$mode$b) / sqrt(diag(Sq))), 0.1)
})
