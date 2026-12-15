# Phase 5 (招牌菜 B+C 正式整合): TMC 三引擎、確定性 cut(mode = "deterministic") 與 jaba_smi()

# P4b：前兩項（tmc_shift 在 torch_laplace、torch_elgm、torch_schur 三個舊樣板間一致；jaba_post(tmc = TRUE) 對 jaba_elgm）
# 測的是封存的舊樣板，移到 jaba-golden/archive/jaba.torch-p4b-e848943/

test_that("Phase 5: cut(mode = 'deterministic'), jaba_post(), and jaba_smi() work end-to-end", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(11L)
  n <- 35L
  J <- 2L
  x <- as.vector(scale(rnorm(n)))
  th <- 0.6 * x + rnorm(n)
  b0 <- c(-0.5, 0.5)
  p <- rep(seq_len(n), times = J)
  it <- rep(seq_len(J), each = n)
  y <- th[p] + b0[it] + rnorm(n * J)

  m_cut <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(mode = "deterministic")
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
  })
  dat <- list(y = y, x = x, person = p, item = it, n = n, J = J)
  # P4b：原本走 jaba(method = "bayes", laplace_engine = "torch")（RTMB 的 jaba_cut_bayes），改成 torch 的 jaba_fit
  fc1 <- suppressWarnings(suppressMessages(jaba_fit(m_cut, dat, method = "elgm")))
  fc2 <- suppressWarnings(suppressMessages(jaba_fit(m_cut, dat, method = "elgm")))

  expect_s3_class(fc1, "jaba_torch_cut")
  expect_identical(fc1$modular$method, "cut_elgm_deterministic")
  expect_lte(max(abs(fc1$summary$mean - fc2$summary$mean)), 1e-12)
  expect_lte(max(abs(fc1$summary$sd - fc2$summary$sd)), 1e-12)
  expect_output(print(fc1), "deterministic")

  row_b <- fc1$summary[fc1$summary$par == "beta", ]
  expect_true(is.finite(row_b$mean) && is.finite(row_b$sd) && row_b$sd > 0)

  post_cut <- jaba_post(fc1)
  expect_s3_class(post_cut, "jaba_posterior")
  expect_lte(max(abs(as.numeric(torch::as_array(post_cut$mean)) - fc1$summary$mean)), 1e-10)

  # 模組 2 含 laplace() 潛在變數 theta：η 只能調溫積分後的概似，jaba_smi() 會警告
  expect_warning(smi <- jaba_smi(fc1, eta = c(0, 0.25, 0.5, 0.75, 1)), "latent")
  expect_s3_class(smi, "jaba_smi")
  expect_output(print(smi), "jaba SMI path")
  p0 <- smi$path[smi$path$eta == 0, ]
  expect_lte(max(abs(p0$mean - fc1$summary$mean)), 1e-12)
  expect_lte(max(abs(p0$sd - fc1$summary$sd)), 1e-12)
  expect_true(all(is.finite(smi$ess_ratio)))

  post_s05 <- jaba_post(smi, eta = 0.5)
  p05 <- smi$path[smi$path$eta == 0.5, ]
  expect_lte(max(abs(as.numeric(torch::as_array(post_s05$mean)) - p05$mean)), 1e-12)

  # Rejection guards
  expect_error(jaba_smi(fc1, eta = 1.5), "eta")
  expect_error(jaba_smi(fc1, eta = -0.1), "eta")
  m_mc <- jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(draws = 4)
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
  })
  # 這裡只測非 deterministic 的 cut 會被 jaba_smi()／jaba_post() 拒絕；draws = 4 的 SIR 只有 20 個提議點，
  # 有效樣本數警告是否出現取決於全套測試的亂數狀態（leads B3），只壓這一則，其他警告照常
  fc_mc <- withCallingHandlers(
    suppressMessages(jaba_fit(m_mc, dat, method = "elgm")),
    warning = function(w) if (grepl("SIR effective sample size", conditionMessage(w))) invokeRestart("muffleWarning"))
  expect_error(jaba_smi(fc_mc), "deterministic")
  expect_error(jaba_post(fc_mc), "deterministic")
})
