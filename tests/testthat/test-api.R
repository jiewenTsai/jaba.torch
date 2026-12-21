test_that("jaba_fit takes \"ml\" for \"mml\" and only optimizes; sampling goes through jaba_draws", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(4)
  G <- 12L
  n_g <- 15L
  grp <- rep(seq_len(G), each = n_g)
  y <- 0.5 + rnorm(G, 0, 0.7)[grp] + rnorm(G * n_g)
  m <- jaba_model({
    mu ~ normal(0, 5)
    s_u ~ half_normal(2)
    s_e ~ half_normal(2)
    u ~ normal(0, s_u, dim = G) |> quadrature(points = 11)
    y ~ normal(mu + u[grp], s_e, observed = TRUE)
  })
  dat <- list(G = G, grp = grp, y = y)
  f_mml <- jaba_fit(m, dat, method = "mml", threads = 1L)
  f_ml <- jaba_fit(m, dat, method = "ml", threads = 1L)
  expect_s3_class(f_ml, "lumos_fit")
  expect_identical(f_ml$value, f_mml$value)
  expect_identical(f_ml$se, f_mml$se)

  # 模式直接抽樣：先算 MAP，再用它的共變數當預條件；結果和「先 MAP 再 jaba_draws(fit)」相同
  dr_m <- jaba_draws(m, dat, sampler = "mala", n_chains = 4L, n_warmup = 10L, n_samples = 12L, seed = 3L, threads = 1L)
  f_map <- jaba_fit(m, dat, method = "map", se = TRUE, seed = 3L, threads = 1L)
  dr_f <- jaba_draws(f_map, sampler = "mala", n_chains = 4L, n_warmup = 10L, n_samples = 12L, seed = 3L, threads = 1L)
  expect_s3_class(dr_m, "lumos_draws")
  expect_s3_class(dr_m$map_fit, "lumos_fit")
  expect_identical(dr_m$draws, dr_f$draws)
  # 舊的位置引數寫法 jaba_draws(fit, "mala")
  dr_p <- jaba_draws(f_map, "mala", n_chains = 4L, n_warmup = 10L, n_samples = 12L, seed = 3L, threads = 1L)
  expect_identical(dr_p$draws, dr_f$draws)
  expect_error(jaba_draws(f_map, dat), "only used with a model")
  expect_error(jaba_draws(m, dat, n_chain = 4L), "unknown argument")

  # method = "mala" / "chees_hmc" 仍可用，但警告並轉給 jaba_draws()
  expect_warning(
    dr_d <- jaba_fit(m, dat, method = "mala", n_chains = 4L, n_warmup = 10L, n_samples = 12L, seed = 3L, threads = 1L),
    "deprecated")
  expect_identical(dr_d$draws, dr_f$draws)
})
