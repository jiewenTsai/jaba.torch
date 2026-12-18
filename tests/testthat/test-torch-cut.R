test_that("cut(se = 'corrected') in pure torch matches RTMB estimates and corrected SEs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(901)
  mu_true <- 1.2; s_true <- 0.6; b_true <- 1.8; s2_true <- 0.4
  y1 <- rnorm(40, mu_true, s_true)
  y2 <- rnorm(40, b_true * mu_true, s2_true)
  dat <- list(y1 = y1, y2 = y2)

  m_cut <- jaba({
    mu ~ normal(0, 5) |> cut(se = "corrected")
    s ~ pc_sd(2, 0.01) |> cut(se = "corrected")
    y1 ~ normal(mu, s)
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    y2 ~ normal(b * mu, s2)
  })

  fit_t <- m_cut |> fit(dat, method = "ml")
  # RTMB 的 cut（jaba_cut，P4b 封存）凍結在 fixtures/rtmb_ref.rds
  ref_r <- rtmb_ref("cut_corrected_ml", {
    fit_r <- suppressWarnings(jaba(m_cut, data = dat, method = "ml"))
    list(par = fit_r$par, vdiag = diag(vcov(fit_r)))
  })

  expect_s3_class(fit_t, "jaba_torch_cut")
  expect_equal(fit_t$convergence, 0L)
  expect_lt(max(abs(coef(fit_t) - ref_r$par)), 1e-4)
  # jaba（RTMB）的 corrected 是不含兩步交叉項的 V2 + A S11 A'。jaba.torch 補了交叉項（TE222、TE223，使用者 2026-12-18
  # 同意和 jaba 不同），所以拿不含交叉項的部分對 RTMB，再確認差的就是交叉項
  md <- fit_t$modular
  A <- md$cov_naive %*% md$cross_hessian
  ip <- match(c("mu", "s"), rownames(md$stage1$vcov))
  v_base <- md$cov_naive + A %*% md$stage1$vcov[ip, ip] %*% t(A)
  expect_lt(max(abs(diag(v_base) - ref_r$vdiag)), 1e-4)
  expect_true(isTRUE(md$cross_term))
  C21 <- crossprod(jaba_scores(fit_t), jaba_scores(md$stage1) %*% md$stage1$vcov[, ip])
  v_full <- v_base - md$cov_naive %*% (C21 %*% t(md$cross_hessian) + md$cross_hessian %*% t(C21)) %*% md$cov_naive
  expect_lt(max(abs(fit_t$vcov - v_full)), 1e-8)

  # 故意顛倒 Stage-2 與 Stage-1 宣告順序，確認 joint 與 m1/m2 拓撲順序不同時參數名稱仍精確對齊！
  m_cut_rev <- jaba({
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    mu ~ normal(0, 5) |> cut(se = "corrected")
    s ~ pc_sd(2, 0.01) |> cut(se = "corrected")
    y2 ~ normal(b * mu, s2)
    y1 ~ normal(mu, s)
  })
  fit_rev <- m_cut_rev |> fit(dat, method = "ml")
  expect_lt(max(abs(coef(fit_rev)[names(coef(fit_t))] - coef(fit_t))), 1e-5)
  expect_lt(max(abs(fit_rev$vcov[rownames(fit_t$vcov), colnames(fit_t$vcov)] - fit_t$vcov)), 1e-5)
})

test_that("Multilevel Rasch with cut() (integrate + nested laplace+integrate) works in pure torch", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(902)
  S <- 6L
  n_per_s <- 10L
  N <- S * n_per_s
  J <- 5L
  sch_of_p <- rep(seq_len(S), each = n_per_s)
  u_s <- rnorm(S, 0, 0.6)
  th <- rnorm(N, u_s[sch_of_p], 1.0)
  b_true <- seq(-1.0, 1.0, length.out = J)
  g <- expand.grid(person = seq_len(N), item = seq_len(J))
  y <- rbinom(nrow(g), 1L, plogis(th[g$person] - b_true[g$item]))
  dat <- list(y = y, person = g$person, item = g$item, sch = sch_of_p, S = S, N = N, J = J)

  m_ml_cut <- jaba({
    b ~ normal(0, 3, dim = J) |> cut(se = "corrected")
    sd_s ~ pc_sd(2, 0.01)
    school ~ normal(0, sd_s, dim = S) |> laplace()
    theta ~ normal(school[sch], 1, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[person] - b[item])
  })
  inits <- list(b = rep(0, J), sd_s = 0.5)

  fit_ml <- suppressWarnings(m_ml_cut |> fit(dat, method = "ml", inits = inits))
  expect_s3_class(fit_ml, "jaba_torch_cut")
  expect_equal(fit_ml$convergence, 0L)
  expect_true(all(is.finite(diag(fit_ml$vcov))))
  expect_equal(fit_ml$modular$se, "corrected")
})

test_that("Bayesian cut posterior (method = 'elgm') propagates stage-1 uncertainty", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)

  set.seed(903)
  y1 <- rnorm(35, 1.1, 0.5)
  y2 <- rnorm(35, 2.0 * 1.1, 0.4)
  dat <- list(y1 = y1, y2 = y2)

  m_cut <- jaba({
    mu ~ normal(0, 5) |> cut()
    s ~ pc_sd(2, 0.01) |> cut()
    y1 ~ normal(mu, s)
    b ~ normal(0, 5)
    s2 ~ pc_sd(2, 0.01)
    y2 ~ normal(b * mu, s2)
  })

  fit_bc <- m_cut |> fit(dat, method = "elgm", n_draws = 40L, seed = 42L)
  expect_s3_class(fit_bc, "jaba_torch_cut")
  expect_equal(fit_bc$modular$method, "bayes_cut")
  expect_equal(nrow(fit_bc$modular$bayes_cut$draws), 40L)
  expect_gt(fit_bc$vcov["b", "b"], fit_bc$modular$cov_naive["b", "b"])
  # 解析檢查：b * mu ≈ mean(y2) => b_hat ≈ mean(y2) / mean(y1)
  expect_lt(abs(fit_bc$summary$mean[fit_bc$summary$par == "b"] - (mean(y2) / mean(y1))), 0.15)
})

test_that("a non-PD stage-1 Hessian gives NA two-step SEs with a warning, not naive SEs", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  # 第一步只認得 mu + nu，不認得 mu（review_r4 §6）
  set.seed(901)
  dat <- list(y1 = rnorm(40, 1.2, 0.6), y2 = rnorm(40, 1.8 * 1.2, 0.4))
  for (se in c("corrected", "sandwich")) {
    m <- eval(bquote(jaba({
      mu ~ normal(0, 5) |> cut(se = .(se))
      nu ~ normal(0, 5)
      s ~ pc_sd(2, 0.01) |> cut(se = .(se))
      y1 ~ normal(mu + nu, s)
      b ~ normal(0, 5)
      s2 ~ pc_sd(2, 0.01)
      y2 ~ normal(b * mu, s2)
    })))
    w <- character()
    f <- withCallingHandlers(m |> fit(dat, method = "ml"), warning = function(e) {
      w <<- c(w, conditionMessage(e))
      invokeRestart("muffleWarning")
    })
    expect_true(any(grepl("are NA because the stage-1 covariance is not available", w, fixed = TRUE)))
    expect_true(is.na(f$vcov["b", "b"]))
    expect_true(is.finite(f$modular$cov_naive["b", "b"]))
    # 第一步的旗標要帶到回傳的 fit 上（第八輪）
    expect_true(isTRUE(f$boundary_flag))
    expect_match(f$boundary_reason, "stage 1: .*(non-PD|ill-conditioned)")
  }
})

test_that("SMI flags an ill-conditioned tempered stage-2 Hessian (condition number > 1e8)", {
  D <- c(1, 1e-9)
  obj <- list(fn = function(p) 0.5 * sum(D * p^2), gr = function(p) D * p)
  prior <- list(fn = function(p) 0, gr = function(p) c(0, 0))
  r <- smi_tempered_log_ml(obj, prior, 1, c(0.1, 0.1), c(-Inf, -Inf), c(Inf, Inf), list())
  expect_true(r$ok)
  expect_true(r$ill)
  r2 <- smi_tempered_log_ml(list(fn = function(p) 0.5 * sum(p^2), gr = function(p) p), prior, 1, c(0.1, 0.1),
    c(-Inf, -Inf), c(Inf, Inf), list())
  expect_false(r2$ill)
})

test_that("Bayesian cut stage 2 recentres to convergence at every stage-1 node (normal random intercept near 100)", {
  skip_if_no_torch()
  # 第二步的截距跟著 mu 移動 40 * (mu 節點差)，約 35。換中心只跑 2 輪時，位置參數 cut_loc_u 和 sig 吸收了一部分，
  # b 只移動約 17（第七輪重現）。現在每個節點都跑到收斂：平衡設計下 b + cut_loc_u = mean(y) - 40 mu（手算）
  set.seed(11); G <- 10; gi <- rep(1:G, each = 10); z0 <- rnorm(G)
  dat <- list(G = G, g = gi, y1 = rnorm(4, 2, 1), y = 180 + 25 * z0[gi] + rnorm(length(gi), 0, 5))
  m <- jaba({
    mu ~ normal(0, 100) |> cut()
    y1 ~ normal(mu, 1)
    b ~ normal(0, 1000)
    sig ~ exponential(0.01)
    s ~ exponential(0.1)
    u ~ normal(0, sig, dim = G) |> integrate()
    y ~ normal(b + 40 * mu + u[g], s)
  })
  w <- character()
  f <- withCallingHandlers(m |> fit(dat, method = "elgm"),
    warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") })
  bc <- f$modular$bayes_cut
  expect_identical(bc$mode, "deterministic")
  expect_false(any(grepl("Stage 2 failed|did not settle", w)))
  mu_nodes <- as.numeric(f$modular$psi_draws[, 1])
  expect_gt(diff(range(mu_nodes)), 1)
  cm <- bc$cond_mean
  expect_lt(max(abs(cm[, "b"] + cm[, "cut_loc_u"] - (mean(dat$y) - 40 * mu_nodes))), 0.05)
  # 平衡設計下 sig、s 的條件眾數和 mu 無關
  expect_lt(diff(range(cm[, "sig"])), 1e-4)
  expect_lt(diff(range(cm[, "s"])), 1e-4)
  # SMI 的 tempered 第二步也要換中心。eta = 1 時 log Z 就是 log_ml_2；節點之間只差 b 的先驗 normal(0, 1000)。
  # 以前不換中心，偏離中心的節點 log Z 少了約 5.4
  lz <- suppressWarnings(smi_log_ml_matrix(f$modular, 1))[1L, ]
  expect_lt(max(abs(lz - bc$log_ml_2)), 1e-4)
  b_tot <- cm[, "b"]
  expect_lt(max(abs((lz - lz[1]) - (stats::dnorm(b_tot, 0, 1000, log = TRUE) - stats::dnorm(b_tot[1], 0, 1000, log = TRUE)))), 2e-3)
})

test_that("cut_stage2_node_check warns about dropped and unsettled stage-2 nodes", {
  st <- list(list(ok = TRUE, settled = TRUE), list(ok = TRUE, settled = FALSE), list(ok = FALSE, settled = TRUE))
  w <- character()
  r <- withCallingHandlers(cut_stage2_node_check(st, c(TRUE, TRUE, FALSE), "nodes"),
    warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") })
  expect_length(w, 2L)
  expect_match(w[1], "Stage 2 failed at 1 of 3 nodes")
  expect_match(w[2], "did not settle after 50 rounds at 1 of 3 nodes")
  expect_identical(r, c("stage 2 failed at 1 of 3 nodes", "stage-2 integrate() centres did not settle"))
  expect_length(withCallingHandlers(cut_stage2_node_check(st[1], TRUE, "nodes"), warning = function(e) stop("unexpected")), 0L)
})

# 第十輪 D3（plans/science/d3_stage1_analyse.R）：回饋表的 Hausman 型 z、cut 參數本身的列、Bonferroni 旗標
test_that("cut_feedback_table uses the D3 z, adds the cut parameter from stage 1 and drops the 0.2 SD rule", {
  s1 <- data.frame(par = c("psi", "lam"), mean = c(1.0, 0.5), sd = c(0.06, 0.1))
  s2 <- data.frame(par = c("beta", "gamma"), mean = c(0.80, 0.30), sd = c(0.20, 0.1000500))
  sf <- data.frame(par = c("psi", "beta", "gamma", "lam"), mean = c(1.3, 0.76, 0.31, 0.5), sd = c(0.045, 0.19, 0.1, 0.1))
  tab <- cut_feedback_table(s2, sf, s1, psi = "psi")
  expect_identical(tab$par, c("psi", "beta", "gamma"))  # lam is in stage 1 but is not the cut parameter
  expect_identical(tab$source, c("stage 1", "stage 2", "stage 2"))
  expect_false("std_shift" %in% names(tab))
  expect_equal(tab$z[1], (1.0 - 1.3) / sqrt(0.06^2 - 0.045^2), tolerance = 1e-12)
  expect_equal(tab$z[2], (0.80 - 0.76) / sqrt(0.20^2 - 0.19^2), tolerance = 1e-12)
  expect_true(is.na(tab$z[3]))  # sd ratio 1.0005 < 1.001
  expect_match(tab$note[3], "1.001")
  ts <- attr(tab, "test")
  expect_identical(ts$m, 2L)
  expect_equal(ts$crit, stats::qnorm(1 - 0.05 / 4), tolerance = 1e-12)
  expect_true(ts$flag)
  # max |z| is 7.56; alpha 1e-14 gives crit qnorm(1 - 1e-14 / 4) = 7.82, so no flag
  withr::with_options(list(jaba.torch.cut_feedback_alpha = 1e-14), {
    expect_false(attr(cut_feedback_table(s2, sf, s1, psi = "psi"), "test")$flag)
  })
})

test_that("a Bayesian cut fit with feedback = TRUE carries the z table and prints the check", {
  skip_if_no_torch()
  torch::torch_set_num_threads(1L)
  set.seed(2405)
  N <- 45L
  x <- rnorm(N)
  z1 <- rnorm(N, 1.0, 0.35)
  y2 <- rnorm(N, 2.2 + 0.7 * x, 0.6)
  m_cut <- jaba({
    psi ~ normal(0, 3) |> cut(from = z1, feedback = TRUE)
    beta ~ normal(0, 3)
    z1 ~ normal(psi, 0.35)
    y2 ~ normal(psi + beta * x, 0.6)
  })
  f <- suppressWarnings(jaba_fit(m_cut, list(z1 = z1, y2 = y2, x = x), method = "elgm"))
  tab <- f$modular$feedback$table
  expect_identical(tab$par[1], "psi")
  expect_equal(tab$mean_cut[1], f$modular$stage1$summary$mean[f$modular$stage1$summary$par == "psi"])
  expect_true(attr(tab, "test")$flag)  # stage 2 pulls psi toward 2.2: z about -13
  expect_output(print(f), "Feedback check against the full model: max \\|z\\|")
})

# 第二步在部分節點失敗（12-15 工程組）：先換起點重解；還是失敗、而且丟掉的 |w| 超過 1% 就停下，不回偏的數字
cut_fail_case <- function() {
  set.seed(5)
  dat <- list(y1 = rnorm(6, 1, 1), x = rnorm(40), y = NA)
  dat$y <- 0.5 + 1.2 * dat$x + rnorm(40, 0, 0.7)
  m <- jaba({
    mu ~ normal(0, 10) |> cut()
    y1 ~ normal(mu, 1)
    b ~ normal(0, 10)
    s ~ exponential(1)
    y ~ normal(b + mu * x, s)
  })
  list(m = m, dat = dat)
}

test_that("Bayesian cut: a stage-2 failure that a warm restart fixes gives the same answer", {
  skip_if_no_torch()
  cf <- cut_fail_case()
  f0 <- suppressWarnings(cf$m |> fit(cf$dat, method = "elgm"))
  real <- build_fast_stage2_solver
  n_call <- 0L
  local_mocked_bindings(build_fast_stage2_solver = function(...) {
    sol <- real(...)
    out <- function(psi_vals, warm_par = NULL) {
      n_call <<- n_call + 1L
      if (n_call == 1L) stop("simulated failure on the first try")
      sol(psi_vals, warm_par = warm_par)
    }
    attributes(out) <- attributes(sol)
    out
  })
  f1 <- suppressWarnings(cf$m |> fit(cf$dat, method = "elgm"))
  expect_gt(n_call, 1L)
  expect_identical(f1$modular$bayes_cut$mode, "deterministic")
  expect_identical(f1$modular$bayes_cut$n_nodes, f0$modular$bayes_cut$n_nodes)
  expect_equal(f1$modular$bayes_cut$cond_mean, f0$modular$bayes_cut$cond_mean, tolerance = 1e-5)
  expect_equal(f1$summary$mean, f0$summary$mean, tolerance = 1e-6)
  expect_equal(f1$summary$sd, f0$summary$sd, tolerance = 1e-6)
})

test_that("Bayesian cut stops when the failed stage-2 nodes hold more than 1% of the weight", {
  skip_if_no_torch()
  cf <- cut_fail_case()
  real <- build_fast_stage2_solver
  local_mocked_bindings(build_fast_stage2_solver = function(...) {
    sol <- real(...)
    mu0 <- NULL
    out <- function(psi_vals, warm_par = NULL) {
      if (is.null(mu0)) mu0 <<- psi_vals$mu # 第一個節點（中心）一直失敗
      if (abs(psi_vals$mu - mu0) < 1e-12) stop("simulated persistent failure")
      sol(psi_vals, warm_par = warm_par)
    }
    attributes(out) <- attributes(sol)
    out
  })
  expect_error(suppressWarnings(cf$m |> fit(cf$dat, method = "elgm")), "holding .*% of the absolute weight")
})
