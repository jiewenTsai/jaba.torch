# 2026-12-13：jaba_smi() 照 Carmona & Nicholls (2020) 式 (5) 在積分內調溫。
# 常態共軛模型（模組 2 無潛在變數）下 Laplace 為精確，log Z_g(η) 有閉式解。

smi_conj_log_z <- function(psi, y, tau, eta) {
  r <- y - psi
  m <- length(y)
  P <- eta * m + 1 / tau^2
  S <- sum(r)
  -eta * m / 2 * log(2 * pi) - 0.5 * log(tau^2 * P) - eta / 2 * sum(r^2) + eta^2 * S^2 / (2 * P)
}

test_that("jaba_smi tempers inside the module-2 integral (conjugate normal, exact)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(7L)
  nz <- 20L
  ny <- 15L
  z <- rnorm(nz, 0, 1)
  y <- rnorm(ny, 1.2, 1)
  m <- jaba_model({
    psi ~ normal(0, 10) |> cut(mode = "deterministic")
    z ~ normal(psi, 1)
    theta ~ normal(0, 2)
    y ~ normal(psi + theta, 1)
  })
  fc <- suppressMessages(jaba(m, list(z = z, y = y), method = "bayes", control = list(laplace_engine = "torch")))
  expect_identical(fc$modular$method, "cut_elgm_deterministic")
  etas <- c(0, 0.3, 0.7, 1)
  smi <- jaba_smi(fc, eta = etas)
  psi_g <- as.numeric(fc$modular$psi_draws[, 1])
  exact <- t(vapply(etas, \(e) vapply(psi_g, \(p) smi_conj_log_z(p, y, 2, e), numeric(1)), numeric(length(psi_g))))
  expect_lte(max(abs(smi$log_z - exact)), 1e-5)

  # 舊公式 η * log Z_g(1) 在 0 < η < 1 時和 SMI 不同
  old <- outer(etas, exact[length(etas), ])
  expect_gt(max(abs(old[2, ] - exact[2, ])), 1e-3)

  # η = 0 等於 cut，η = 1 的權重和 log Z_g(1) 一致
  expect_lte(max(abs(smi$weights[1, ] - fc$modular$w1 / sum(fc$modular$w1))), 1e-12)
  w1 <- fc$modular$w1 * exp(exact[4, ] - max(exact[4, ]))
  expect_lte(max(abs(smi$weights[4, ] - w1 / sum(w1))), 1e-6)
})

test_that("jaba_smi refuses improper stage-2 priors", {
  skip_if_no_torch()
  set.seed(8L)
  z <- rnorm(10)
  y <- rnorm(10)
  m <- jaba_model({
    psi ~ normal(0, 10) |> cut(mode = "deterministic")
    z ~ normal(psi, 1)
    theta ~ flat()
    y ~ normal(psi + theta, 1)
  })
  fc <- tryCatch(suppressMessages(jaba(m, list(z = z, y = y), method = "bayes",
    control = list(laplace_engine = "torch"))), error = function(e) NULL)
  skip_if(is.null(fc), "flat() prior not accepted by this cut path")
  expect_error(jaba_smi(fc, eta = c(0, 0.5)), "proper")
})
