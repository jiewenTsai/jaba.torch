# 通用 Laplace（torch_laplace_prog_obj；P4a 之後 jaba_fit 的純 Laplace 只走它）
# 它的 is_check（逐單位 IS）與 laplace_schur（交叉的共用側）要接上 jaba_laplace_check() 與 jaba_log_lik()

test_that("generic Laplace is_check: exact for a Gaussian model with padded 2-D blocks", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(3)
  N <- 25L
  g <- expand.grid(p = 1:N, k = 1:4)
  g2 <- expand.grid(p2 = 1:10, k = 1:3)
  dd <- list(N = N, N2 = 10L, p = g$p, y = rnorm(nrow(g)), p2 = g2$p2, y2 = rnorm(nrow(g2)))
  m <- jaba({
    s ~ exponential(1)
    sig ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    xi ~ normal(0, 1, dim = N2) |> laplace()
    y ~ normal(theta[p], sig)
    y2 ~ normal(theta[p2] + xi[p2], sig)
  })
  o <- torch_laplace_prog_obj(jaba_torch_program(m, dd), he_mode = "none")
  expect_true(o$laplace_inner$is_block)
  expect_true(o$laplace_inner$has_pad)
  # 線性高斯：Laplace 是精確的，高斯提案的權重是常數，Δ = 0
  r <- o$is_check(o$par, S = 200L, proposal = "gaussian")
  expect_length(r$delta_unit, N)
  expect_lt(max(abs(r$delta_unit)), 1e-10)
  r6 <- o$is_check(o$par, S = 400L)
  expect_lt(abs(r6$delta), 4 * r6$delta_se + 1e-8)
})

test_that("generic is_check on a block-diagonal fit is reproducible, log_lik runs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(1)
  J <- 150L
  g <- rep(seq_len(J), each = 4L)
  y <- rbinom(length(g), 1, plogis(-0.5 + rnorm(J, 0, 1.2)[g]))
  m <- jaba({
    s ~ half_normal(2)
    b0 ~ normal(0, 2)
    u ~ normal(0, s, dim = 150) |> laplace()
    y ~ bernoulli(logit = b0 + u[g])
  })
  # P4a 之後只有通用版：和 elgm 樣板的比對在 P4 準備階段做過（逐單位差 ≤ 1.2e-12），這裡只驗通用版本身
  f2 <- suppressWarnings(jaba_fit(m, list(y = y, g = g), method = "ml"))
  expect_identical(f2$report$backend, "torch_laplace_block")
  r1 <- jaba_laplace_check(f2, S = 400L)
  r2 <- jaba_laplace_check(f2, S = 400L)
  expect_equal(r2$delta_unit, r1$delta_unit, tolerance = 1e-12) # 同一個種子，結果可重現
  expect_length(r2$delta_unit, J)
  expect_true(all(is.finite(r2$delta_unit)))
  expect_identical(dim(jaba_log_lik(f2, S = 20L, seed = 1L)), c(20L, J))
})

test_that("crossed fit carries laplace_schur; unit log-lik rebuilds the joint Laplace", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  set.seed(4)
  N <- 40L
  J <- 6L
  d <- expand.grid(p = seq_len(N), i = seq_len(J))
  dat <- list(y = rbinom(nrow(d), 1, plogis(rnorm(N)[d$p] - rnorm(J)[d$i])), p = d$p, i = d$i, N = N, J = J)
  m <- jaba({
    s ~ exponential(1)
    t ~ exponential(1)
    theta ~ normal(0, s, dim = N) |> laplace()
    b ~ normal(0, t, dim = J) |> laplace()
    y ~ bernoulli(logit = theta[p] - b[i])
  })
  f <- suppressWarnings(jaba_fit(m, dat, method = "ml"))
  info <- lq_schur_info(f)
  expect_false(is.null(f$objective$laplace_schur))
  expect_identical(info$p_vars, "theta")
  dr <- info$draw_random(f$par, draw = FALSE)
  ll1 <- lq_schur_unit_ll(f, points = 1L)(f$par, draw = FALSE)
  expect_length(ll1, N)
  pl <- (f$objective$env$program %||% f$objective$program)$par_list(f$par)
  rebuilt <- -(sum(ll1) + sum(dnorm(dr$values$b, 0, pl$t, log = TRUE))) + dr$half_ld_s - dr$n_i / 2 * log(2 * pi)
  expect_equal(rebuilt, f$objective$fn(f$par), tolerance = 1e-8)
  r <- jaba_laplace_check(f, S = 100L)
  expect_true(is.finite(r$delta) && is.finite(r$delta_se))
  expect_equal(r$delta_inner_layer + r$delta_shared_layer, r$delta)
  expect_identical(r$layer_vars, list(unit = "theta", shared = "b"))
  expect_identical(dim(jaba_log_lik(f, S = 20L, seed = 1L)), c(20L, N))
})
