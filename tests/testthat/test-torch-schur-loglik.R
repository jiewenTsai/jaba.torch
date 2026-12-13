# torch_schur（交叉的 laplace() 變數，例如學生 u_p 與老師/題目 u_i）的 jaba_log_lik() 與 jaba_laplace_check()
# 單位是 Schur 分割的 p 側（塊小、塊數多的一側）。i 側是共用效果，當條件：
#   ll_p(ψ, v) = log ∫ p(y_p | u_p, v, ψ) p(u_p | ψ) du_p，u_p 用自適應 GH（點數同 integrate() 的預設）
#   1 點自適應求積就是每單位的 Laplace，用來做恆等式檢查
#   (ψ, v) 抽自擬合的聯合 Laplace：v ~ N(v̂, S⁻¹)，S 是 i 側的 Schur 補數

schur_ccrem_data <- function(P = 80L, I = 10L, seed = 21L) {
  set.seed(seed)
  d <- expand.grid(person = seq_len(P), item = seq_len(I))
  up <- rnorm(P)
  ui <- rnorm(I, 0, 0.8)
  list(y = rbinom(nrow(d), 1, plogis(-0.2 + up[d$person] + ui[d$item])), person = d$person, item = d$item, P = P, I = I)
}

schur_ccrem_model <- function() {
  jaba_model({
    mu ~ normal(0, 5)
    sigma_p ~ half_normal(2)
    sigma_i ~ half_normal(2)
    u_p ~ normal(0, sigma_p, dim = P) |> laplace()
    u_i ~ normal(0, sigma_i, dim = I) |> laplace()
    y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
  })
}

test_that("torch_schur unit log-likelihood rebuilds the joint Laplace objective and matches hand per-unit Laplace", {
  skip_if_no_torch()
  skip_if_not_installed("statmod")
  torch::torch_set_num_threads(1L)
  dat <- schur_ccrem_data()
  f <- jaba_fit(schur_ccrem_model(), dat, method = "ml")
  expect_identical(f$backend, "torch_schur")
  expect_identical(f$objective$env$fast_laplace$jaba_torch_laplace$p_vars, "u_p")
  fe <- f$objective$env$fast_laplace$env
  dr <- fe$draw_random(f$par, draw = FALSE)
  ll0 <- lq_schur_unit_ll(f, points = 1L)(f$par, draw = FALSE)
  expect_length(ll0, dat$P)
  # 恆等式：聯合 Laplace nll = -(Σ_p ll_p(v̂) + log p(v̂)) + ½ log|S| - (n_i / 2) log 2π
  pl <- f$objective$env$program$par_list(f$par)
  v <- dr$values$u_i
  rebuilt <- -(sum(ll0) + sum(dnorm(v, 0, pl$sigma_i, log = TRUE))) + dr$half_ld_s - dr$n_i / 2 * log(2 * pi)
  expect_lt(abs(as.numeric(f$objective$fn(f$par)) - rebuilt), 1e-7)
  # 手算每人 Laplace（給定 v̂）
  Y <- matrix(NA_real_, dat$P, dat$I)
  Y[cbind(dat$person, dat$item)] <- dat$y
  lap_p <- vapply(seq_len(dat$P), function(p) {
    g <- function(u) sum(dbinom(Y[p, ], 1, plogis(pl$mu + u + v), log = TRUE)) + dnorm(u, 0, pl$sigma_p, log = TRUE)
    o <- optimize(g, c(-10, 10), maximum = TRUE, tol = 1e-12)
    pr <- plogis(pl$mu + o$maximum + v)
    o$objective + 0.5 * log(2 * pi) - 0.5 * log(sum(pr * (1 - pr)) + 1 / pl$sigma_p^2)
  }, numeric(1))
  expect_lt(max(abs(ll0 - lap_p)), 1e-6)
  # 預設（jaba_log_lik 用的）：每人自適應 GH，對手算 61 點 GH（給定 v̂）
  ll_q <- lq_schur_unit_ll(f)(f$par, draw = FALSE)
  gh <- statmod::gauss.quad.prob(61, "normal")
  ex_p <- vapply(seq_len(dat$P), function(p) {
    a <- vapply(gh$nodes * pl$sigma_p, function(u) sum(dbinom(Y[p, ], 1, plogis(pl$mu + u + v), log = TRUE)), numeric(1)) +
      log(gh$weights)
    max(a) + log(sum(exp(a - max(a))))
  }, numeric(1))
  expect_lt(max(abs(ll_q - ex_p)), 1e-6)
  expect_match(attr(lq_schur_unit_ll(f), "unit_integration"), "adaptive Gauss-Hermite, 10 points")
})

test_that("jaba_log_lik and jaba_laplace_check run on torch_schur fits", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  dat <- schur_ccrem_data(P = 60L, I = 10L, seed = 5L)
  f <- jaba_fit(schur_ccrem_model(), dat, method = "ml")
  expect_identical(f$backend, "torch_schur")
  ll <- jaba_log_lik(f, S = 40L, seed = 3L)
  expect_identical(dim(ll), c(40L, dat$P))
  expect_match(attr(ll, "unit_integration"), "conditional on u_i")
  expect_true(all(is.finite(ll)))
  expect_equal(jaba_log_lik(f, S = 40L, seed = 3L), ll, tolerance = 1e-10)
  lc <- jaba_laplace_check(f, S = 100L, proposal = "gaussian")
  expect_s3_class(lc, "jaba_laplace_check")
  expect_true(is.finite(lc$delta) && is.finite(lc$delta_se))
  expect_true(is.finite(lc$delta_inner_layer))
  expect_identical(lc$unit_points, default_quad_points(1L))
  expect_equal(lc$delta_inner_layer + lc$delta_shared_layer, lc$delta)
  expect_identical(lc$layer_vars, list(unit = "u_p", shared = "u_i"))
  expect_true(lc$dominant_layer %in% c("unit", "shared"))
  expect_output(print(lc), "from the unit side \\(u_p\\)")
})

test_that("torch_schur log_lik and laplace_check work for ordinal crossed designs (grm_cross)", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  # 和 jaba-sim/xcheck_torch_tmb 的 grm_cross 同一個生成方式：學生與老師交叉，10% 的配對有資料，
  # 所以有些學生沒有任何觀測（log_lik 要拿掉這些單位）
  set.seed(20265214L)
  J <- 200L
  K <- 20L
  NI <- 10L
  x <- round(rnorm(J), 2)
  z <- round(rnorm(K), 2)
  eta <- 0.7 * x + rnorm(J)
  xi <- 0.3 * z + rnorm(K)
  pr <- expand.grid(stu = seq_len(J), ins = seq_len(K))
  pr <- pr[sort(sample.int(nrow(pr), round(0.1 * nrow(pr)))), ]
  cut0 <- outer(rnorm(NI, 0, 0.3), c(-2.4, -0.8, 0.8, 2.4), `+`)
  d <- pr[rep(seq_len(nrow(pr)), each = NI), ]
  d$item <- rep(seq_len(NI), nrow(pr))
  lin <- 1.41 * eta[d$stu] + 1 * xi[d$ins]
  cp <- plogis(lin - cut0[d$item, , drop = FALSE])
  d$y <- 1L + rowSums(runif(nrow(d)) < cp)
  dat <- list(y = d$y, stu = d$stu, ins = d$ins, item = d$item, x = x, z = z, J = J, K = K, NI = NI)
  n_empty <- sum(!seq_len(J) %in% d$stu)
  m <- jaba_model({
    cut ~ normal(0, 5, dim = c(NI, 4))
    lc ~ half_normal(3)
    lr ~ half_normal(3)
    beta ~ normal(0, 3)
    gamma ~ normal(0, 3)
    eta ~ normal(beta * x, 1, dim = J) |> laplace()
    xi ~ normal(gamma * z, 1, dim = K) |> laplace()
    y ~ ordered_logistic(lc * eta[stu] + lr * xi[ins], cut[item, ])
  })
  f <- suppressWarnings(jaba_fit(m, dat, method = "ml"))
  skip_if(!identical(f$backend, "torch_schur"), "grm_cross did not go to torch_schur")
  # 恆等式（1 點）：單位加回去等於聯合 Laplace
  fe <- f$objective$env$fast_laplace$env
  dr <- fe$draw_random(f$par, draw = FALSE)
  ll1 <- lq_schur_unit_ll(f, points = 1L)(f$par, draw = FALSE)
  pl <- f$objective$env$program$par_list(f$par)
  sh <- f$objective$env$fast_laplace$jaba_torch_laplace$p_vars
  expect_identical(sh, "eta")
  v <- dr$values$xi
  rebuilt <- -(sum(ll1) + sum(dnorm(v, pl$gamma * z, 1, log = TRUE))) + dr$half_ld_s - dr$n_i / 2 * log(2 * pi)
  expect_lt(abs(as.numeric(f$objective$fn(f$par)) - rebuilt), 1e-7)
  expect_message(ll <- jaba_log_lik(f, S = 30L, seed = 2L), "no observations")
  expect_identical(dim(ll), c(30L, J - n_empty))
  expect_identical(sort(as.integer(attr(ll, "empty_units"))), which(!seq_len(J) %in% d$stu))
  expect_true(all(is.finite(ll)))
  # 共用效果的中心差 (v̂_nested − v̂_joint) ÷ sd（review_r3b §4）：有算出來，而且在 0.25 以下（沒有提醒）
  cs <- attr(ll, "centre_shift")
  expect_true(is.finite(cs))
  expect_lt(cs, 0.25)
  lc <- jaba_laplace_check(f, S = 100L, proposal = "defensive_t6")
  expect_true(is.finite(lc$delta) && is.finite(lc$delta_se))
  expect_identical(lc$layer_vars, list(unit = "eta", shared = "xi"))
})
