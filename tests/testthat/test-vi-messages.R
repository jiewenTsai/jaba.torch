# |> vi() / |> variational() 用錯時，錯誤訊息要指到原因和改法

test_that("two crossed latent variables both marked vi() are told to split into quadrature() and variational()", {
  skip_if_no_torch()
  set.seed(4040)
  N <- 40L
  R <- 12L
  person <- rep(seq_len(N), each = 2L)
  br <- ((seq_len(N) - 1L) %% R) + 1L
  rater <- as.integer(rbind(br, (br %% R) + 1L))
  y <- rbinom(length(person), 1L, plogis(0.2 + rnorm(N)[person] + rnorm(R)[rater]))
  dat <- list(N = N, R = R, person = person, rater = rater, y = y)

  m_both <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N) |> vi()
    u ~ normal(0, sd_r, dim = R) |> vi()
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  err <- tryCatch(jaba_fit(m_both, dat, se = FALSE, checks = FALSE), error = conditionMessage)
  expect_match(err, "a unit has 52 latent dimensions", fixed = TRUE)
  expect_match(err, "theta, u do not split into independent units", fixed = TRUE)
  expect_match(err, "`|> quadrature()`", fixed = TRUE)
  expect_match(err, "`|> variational()` (collapsed variational inference)", fixed = TRUE)

  # 一個標了、另一個沒標：講「沒有規則」和怎麼補，不講使用者看不到的 fixed / random / sr
  m_one <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N)
    u ~ normal(0, sd_r, dim = R) |> variational()
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  err1 <- tryCatch(jaba_fit(m_one, dat, se = FALSE, checks = FALSE), error = conditionMessage)
  expect_match(err1, "theta has no inference rule", fixed = TRUE)
  expect_match(err1, "u |> variational()", fixed = TRUE)
  expect_match(err1, "collapsed variational inference", fixed = TRUE)
  expect_no_match(err1, "in no layer", fixed = TRUE)
})

test_that("confint() and the default jaba_profile() interval are numbers on a CVI fit", {
  skip_if_no_torch()
  skip_if_not_installed("Matrix")
  skip_if_not(lumos::lumos_ad_available())
  torch::torch_set_num_threads(1L)
  set.seed(4040)
  N <- 40L
  R <- 12L
  person <- rep(seq_len(N), each = 2L)
  br <- ((seq_len(N) - 1L) %% R) + 1L
  rater <- as.integer(rbind(br, (br %% R) + 1L))
  y <- rbinom(length(person), 1L, plogis(0.2 + rnorm(N)[person] + rnorm(R)[rater]))
  dat <- list(N = N, R = R, person = person, rater = rater, y = y)
  m <- jaba.ir::jaba_model({
    b0 ~ normal(0, 5)
    sd_th ~ half_normal(2.5)
    sd_r ~ half_normal(2.5)
    theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
    u ~ normal(0, sd_r, dim = R) |> variational(S = 12)
    y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
  })
  f <- suppressWarnings(jaba_fit(m, dat, se = TRUE, checks = FALSE, threads = 1L, seed = 7L))
  ci <- confint(f)
  expect_false(anyNA(ci))
  expect_identical(rownames(ci), names(coef(f)))
  expect_true(all(ci[c("sd_th", "sd_r"), 1L] > 0))
  pr <- suppressWarnings(jaba_profile(f, "b0"))
  expect_true(is.finite(pr$lower) && is.finite(pr$upper))
  # jaba_fit(maxit = ) 對 CVI 有作用：外層最多 2 輪
  f2 <- suppressWarnings(jaba_fit(m, dat, se = FALSE, checks = FALSE, threads = 1L, seed = 7L, maxit = 2L))
  expect_lte(length(f2$records$cvi$elbo_hist) - 1L, 2L)
  # 打錯的 CVI 設定名稱報錯
  expect_error(jaba_fit(m, dat, se = FALSE, checks = FALSE, cvi = list(maxrounds = 3L)), "unknown CVI setting")
})
