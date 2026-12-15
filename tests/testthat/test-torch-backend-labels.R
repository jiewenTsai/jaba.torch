# fit$backend 對每一種分派都有標籤（探測 A、B、D、E 格以前是 NA），E 格（enumerate 加 integrate）的 jaba_ranef 錯誤訊息

bl_irt_data <- function(N = 120L, J = 5L, seed = 4L) {
  set.seed(seed)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  th <- rnorm(N)
  list(y = rbinom(nrow(g), 1, plogis(th[g$person] + seq(-1, 1, length.out = J)[g$item])), person = g$person,
    item = g$item, N = N, J = J)
}

test_that("integrate(), enumerate(), both, and no latent variables all get a backend label", {
  # 這條測的是固定外層形狀下的機制（後端標籤、格點層級、點數警告），不是分層，所以關掉 ELGM 的 INLA 慣例（TD68）
  withr::local_options(jaba.torch.auto_psi = FALSE)
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- bl_irt_data()
  m_a <- jaba_model({
    s ~ half_normal(2)
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, s, dim = N) |> integrate()
    y ~ bernoulli(logit = theta[person] + d[item])
  })
  expect_identical(jaba_fit(m_a, dat, method = "ml")$backend, "torch_quad")
  expect_identical(suppressWarnings(jaba_fit(m_a, dat, method = "elgm"))$backend, "torch_quad")
  dat2 <- dat
  dat2$dim_i <- c(1L, 1L, 1L, 2L, 2L)
  m_d <- jaba_model({
    d ~ normal(0, 3, dim = J)
    theta ~ normal(0, 1, dim = c(N, 2)) |> integrate(points = 10)
    y ~ bernoulli(logit = theta[person, dim_i[item]] + d[item])
  })
  expect_identical(jaba_fit(m_d, dat2, method = "ml")$backend, "torch_quad")
  dat3 <- c(dat, list(n = dat$N, alpha_p = c(1, 1)))
  m_e <- jaba_model({
    p ~ dirichlet(alpha_p)
    mu ~ normal(0, 3, dim = 2)
    d ~ normal(0, 3, dim = J)
    cls ~ categorical(p, dim = n) |> enumerate()
    theta ~ normal(mu[cls], 1, dim = n) |> integrate(points = 9)
    y ~ bernoulli(logit = theta[person] + d[item])
  })
  f_e <- jaba_fit(m_e, dat3, method = "map", inits = list(p = c(0.5, 0.5), mu = c(-0.5, 0.5), d = rep(0, 5)))
  expect_identical(f_e$backend, "torch_quad_enum")
  expect_error(jaba_ranef(f_e), "combined with \\|> enumerate\\(\\).*post_class")
  m_c <- jaba_model({
    p ~ dirichlet(alpha_p)
    b ~ normal(0, 3, dim = c(J, 2))
    cls ~ categorical(p, dim = n) |> enumerate()
    y ~ bernoulli(logit = b[item, cls[person]])
  })
  b0 <- cbind(rep(-1, 5), rep(1, 5))
  f_c <- suppressWarnings(jaba_fit(m_c, dat3, method = "ml", inits = list(b = b0, p = c(0.5, 0.5))))
  expect_identical(f_c$backend, "torch_enum")
  expect_error(jaba_ranef(f_c), "discrete latent variable.*jaba_lca_classify")
  m_o <- jaba_model({
    d ~ normal(0, 3, dim = J)
    y ~ bernoulli(logit = d[item])
  })
  f_o <- jaba_fit(m_o, dat, method = "ml")
  expect_identical(f_o$backend, "torch_outer")
  expect_error(jaba_ranef(f_o), "no random or latent factors")
})
