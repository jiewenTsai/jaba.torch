# Phase 5 (招牌菜 B+C 正式整合) 驗證腳本（Mac mini 單執行緒）
# 驗證 K-BC-1..K-BC-4

suppressMessages(pkgload::load_all(".", quiet = TRUE))
torch::torch_set_num_threads(1L)

cat("=== K-BC-1: 三引擎 env$tmc_shift(p) 一致性與有限差分 ===\n")
set.seed(2026L)
n_u <- 20L
n_j <- 4L
th <- stats::rnorm(n_u, 0.2, 1.0)
a_true <- c(1.8, 2.0, 2.2, 1.9)
b_true <- c(-1.0, -0.3, 0.4, 1.1)
p_idx <- rep(seq_len(n_u), times = n_j)
i_idx <- rep(seq_len(n_j), each = n_u)
y_2pl <- stats::rbinom(n_u * n_j, 1L, stats::plogis(a_true[i_idx] * th[p_idx] - b_true[i_idx]))

m_2pl <- jaba_model({
  mu ~ normal(0, 5)
  s_th ~ half_normal(2)
  theta ~ laplace(normal(mu, s_th, dim = n_u))
  y ~ bernoulli(ilogit(a[item] * theta[person] - b[item]))
})
dat_2pl <- list(y = y_2pl, person = p_idx, item = i_idx, a = a_true, b = b_true, n_u = n_u)
built_2pl <- jaba(m_2pl, dat_2pl, bayes = TRUE)
p_test <- built_2pl$obj$par + c(0.1, -0.15)

o_d1 <- torch_laplace_obj(built_2pl)
o_el <- torch_elgm_obj(built_2pl, quad_points = 1L)
sh_d1 <- o_d1$env$tmc_shift(p_test)
sh_el <- o_el$env$tmc_shift(p_test)
d_el_d1 <- max(abs(sh_el$shift - sh_d1$shift))

# 有限差分驗證 -H^{-1} grad_z (0.5 log det H)
tmb_2pl <- built_2pl$obj
invisible(tmb_2pl$fn(p_test))
b_hat <- o_d1$env$parList(p_test)$theta
h_sp <- tmb_2pl$env$spHess(tmb_2pl$env$last.par, random = TRUE)
h_mat <- as.matrix(h_sp)
eps <- 1e-5
grad_half_ld <- numeric(n_u)
# 建一個固定 phi 下的 H(z) 函數
# 透過 torch_laplace_obj 的單點數值驗證：直接對 neg_log_joint 算 0.5 log det H
y_mat <- matrix(y_2pl, n_u, n_j)
mu_v <- p_test["mu"]
s_v <- if (identical(built_2pl$ir$layer$transform$s_th$kind, "log")) exp(p_test["s_th"]) else p_test["s_th"]
half_ld_at <- function(z) {
  eta <- outer(z, a_true, `*`) - matrix(b_true, n_u, n_j, byrow = TRUE)
  pp <- stats::plogis(eta)
  h_diag <- rowSums(sweep(pp * (1 - pp), 2L, a_true^2, `*`)) + 1 / (s_v^2)
  0.5 * sum(log(h_diag))
}
for (i in seq_len(n_u)) {
  zp <- b_hat; zp[i] <- zp[i] + eps
  zm <- b_hat; zm[i] <- zm[i] - eps
  grad_half_ld[i] <- (half_ld_at(zp) - half_ld_at(zm)) / (2 * eps)
}
sh_fd <- as.numeric(-solve(h_mat, grad_half_ld))
d_el_fd <- max(abs(sh_el$shift - sh_fd))

# 交叉隨機效應（torch_schur vs torch_laplace）
set.seed(203L)
np <- 12L; ni <- 5L
pc <- rep(seq_len(np), each = ni)
ic <- rep(seq_len(ni), times = np)
yc <- stats::rbinom(length(pc), 1L, stats::plogis(-0.1 + stats::rnorm(np, 0, 0.7)[pc] + stats::rnorm(ni, 0, 0.5)[ic]))
m_cr <- jaba_model({
  mu ~ normal(0, 5)
  sp ~ half_normal(2)
  si ~ half_normal(2)
  theta ~ laplace(normal(0, sp, dim = np))
  b ~ laplace(normal(0, si, dim = ni))
  y ~ bernoulli(ilogit(mu + theta[p] + b[i]))
})
built_cr <- jaba(m_cr, list(y = yc, p = pc, i = ic, n_p = np, n_i = ni), bayes = TRUE)
p_cr <- built_cr$obj$par + c(0.1, -0.15, 0.1)
sh_cr_d1 <- torch_laplace_obj(built_cr)$env$tmc_shift(p_cr)
sh_cr_sc <- torch_schur_obj(built_cr)$env$tmc_shift(p_cr)
d_sc_d1 <- max(abs(sh_cr_sc$shift - sh_cr_d1$shift))

cat(sprintf("  elgm vs d1 = %.3e | elgm vs fd = %.3e | schur vs d1 = %.3e\n", d_el_d1, d_el_fd, d_sc_d1))
stopifnot(d_el_d1 <= 1e-8, d_el_fd <= 1e-6, d_sc_d1 <= 1e-8)

cat("\n=== K-BC-2: jaba_post(..., include_latent = TRUE, tmc = TRUE) ===\n")
set.seed(2026L)
n_u2 <- 60L
th2 <- stats::rnorm(n_u2, 0.2, 1.0)
p_idx2 <- rep(seq_len(n_u2), times = n_j)
i_idx2 <- rep(seq_len(n_j), each = n_u2)
y2 <- stats::rbinom(n_u2 * n_j, 1L, stats::plogis(a_true[i_idx2] * th2[p_idx2] - b_true[i_idx2]))
m_2pl_f <- jaba_model({
  theta ~ laplace(normal(0, 1, dim = n_u))
  y ~ bernoulli(ilogit(a[item] * theta[person] - b[item]))
})
dat2 <- list(y = y2, person = p_idx2, item = i_idx2, a = a_true, b = b_true, n_u = n_u2)
# 加一個外層位置參數 mu 讓 ELGM 有外層參數
m_2pl_outer <- jaba_model({
  mu ~ normal(0, 5)
  theta ~ laplace(normal(mu, 1, dim = n_u))
  y ~ bernoulli(ilogit(a[item] * theta[person] - b[item]))
})
fit_tc <- suppressMessages(jaba_elgm(m_2pl_outer, dat2, k = 3L, control = list(laplace_engine = "torch")))
fit_tmb <- suppressMessages(jaba_elgm(m_2pl_outer, dat2, k = 3L, control = list(laplace_engine = "tmb")))
post_raw <- jaba_post(fit_tc, include_latent = TRUE, tmc = FALSE)
post_tmc <- jaba_post(fit_tc, include_latent = TRUE, tmc = TRUE)

# TMB + tmc = TRUE 應誠實拒絕
tmb_rej <- tryCatch({ jaba_post(fit_tmb, include_latent = TRUE, tmc = TRUE); FALSE },
  error = function(e) grepl("torch", conditionMessage(e)))
stopifnot(tmb_rej)

# 用 fit_tc 格點與權重算 stats::integrate() 精確潛在平均
nw_tc <- jaba.torch:::elgm_nodes_and_weights(fit_tc)
y2_mat <- matrix(y2, n_u2, n_j)
exact_m <- numeric(n_u2)
for (i in seq_len(n_u2)) {
  yi <- y2_mat[i, ]
  m_g <- vapply(seq_along(nw_tc$w), function(g) {
    mu_g <- nw_tc$phi_nodes[g, 1L]
    unnorm <- function(t) {
      vapply(t, function(ti) {
        exp(sum(stats::dbinom(yi, 1L, stats::plogis(a_true * ti - b_true), log = TRUE)) +
          stats::dnorm(ti, mu_g, 1, log = TRUE))
      }, numeric(1))
    }
    zn <- stats::integrate(unnorm, -Inf, Inf, rel.tol = 1e-10)$value
    stats::integrate(function(t) t * unnorm(t), -Inf, Inf, rel.tol = 1e-10)$value / zn
  }, numeric(1))
  exact_m[i] <- sum(nw_tc$w * m_g)
}
m_raw_v <- as.numeric(torch::as_array(post_raw$marginal("theta")$mean))
m_tmc_v <- as.numeric(torch::as_array(post_tmc$marginal("theta")$mean))
mae_raw <- mean(abs(m_raw_v - exact_m))
mae_tmc <- mean(abs(m_tmc_v - exact_m))
mae_red <- 1 - mae_tmc / mae_raw
cat(sprintf("  latent MAE: raw=%.6f -> tmc=%.6f (reduction=%.1f%%), tmb_reject=%s\n",
  mae_raw, mae_tmc, 100 * mae_red, tmb_rej))
stopifnot(mae_red >= 0.50)

cat("\n=== K-BC-3: 確定性 cut(mode = 'deterministic') ===\n")
set.seed(11L)
n_c <- 50L
J_c <- 4L
x_c <- as.vector(scale(stats::rnorm(n_c)))
th_c <- 0.6 * x_c + stats::rnorm(n_c)
b0_c <- c(-1, 0, 0.5, 1)
p_c <- rep(seq_len(n_c), times = J_c)
i_c <- rep(seq_len(J_c), each = n_c)
y_c <- th_c[p_c] + b0_c[i_c] + stats::rnorm(n_c * J_c)

m_cut_det <- jaba_model({
  b ~ normal(0, 10, dim = J) |> cut(mode = "deterministic")
  theta ~ laplace(normal(beta * x, 1, dim = n))
  beta ~ normal(0, 10)
  y ~ normal(theta[person] + b[item], 1)
})
dat_cut <- list(y = y_c, x = x_c, person = p_c, item = i_c, n = n_c, J = J_c)
fc_a <- suppressMessages(jaba(m_cut_det, dat_cut, method = "bayes",
  k = 3L, grid = "sparse", control = list(laplace_engine = "torch")))
fc_b <- suppressMessages(jaba(m_cut_det, dat_cut, method = "bayes",
  k = 3L, grid = "sparse", control = list(laplace_engine = "torch")))
d_rep <- max(abs(fc_a$summary$mean - fc_b$summary$mean), abs(fc_a$summary$sd - fc_b$summary$sd))
zero_mc <- d_rep <= 1e-8
row_beta <- fc_a$summary[fc_a$summary$par == "beta", ]
d_mean_cut <- abs(row_beta$mean - 0.52171)
d_sd_rel_cut <- abs(row_beta$sd - 0.15970) / 0.15970
post_cut <- jaba_post(fc_a)
d_post_cut <- max(abs(as.numeric(torch::as_array(post_cut$mean)) - fc_a$summary$mean))
cat(sprintf("  zero_mc=%s (d_rep=%.3e) | beta=%.6f (err=%.3e) | sd=%.6f (rel=%.3e) | post_diff=%.3e\n",
  zero_mc, d_rep, row_beta$mean, d_mean_cut, row_beta$sd, d_sd_rel_cut, d_post_cut))
stopifnot(zero_mc, d_mean_cut < 1e-3, d_sd_rel_cut < 0.01, d_post_cut <= 1e-10)

cat("\n=== K-BC-4: jaba_smi() eta in [0, 1] 連續路徑 ===\n")
smi <- jaba_smi(fc_a, eta = c(0, 0.25, 0.5, 0.75, 1))
p0_smi <- smi$path[smi$path$eta == 0, ]
d_eta0 <- max(abs(p0_smi$mean - fc_a$summary$mean), abs(p0_smi$sd - fc_a$summary$sd))
# 聯合模式 (無 cut)
m_joint <- jaba_model({
  b ~ normal(0, 10, dim = J)
  theta ~ laplace(normal(beta * x, 1, dim = n))
  beta ~ normal(0, 10)
  y ~ normal(theta[person] + b[item], 1)
})
fj <- suppressMessages(jaba(m_joint, dat_cut, method = "bayes",
  k = 3L, grid = "sparse", control = list(laplace_engine = "torch")))
p1_smi <- smi$path[smi$path$eta == 1 & smi$path$par == "beta", ]
j_beta <- fj$summary[fj$summary$par == "beta", ]
cat(sprintf("  eta=0 vs cut: %.3e | eta=1 beta=%.6f (sd=%.6f) vs joint beta=%.6f (sd=%.6f) | ess_ratio=%.3f\n",
  d_eta0, p1_smi$mean, p1_smi$sd, j_beta$mean, j_beta$sd, smi$ess_ratio[5L]))
stopifnot(d_eta0 <= 1e-12)
# 驗證 jaba_post(smi, eta = 0.5) 與非法輸入拒絕
post_s05 <- jaba_post(smi, eta = 0.5)
p05 <- smi$path[smi$path$eta == 0.5, ]
stopifnot(max(abs(as.numeric(torch::as_array(post_s05$mean)) - p05$mean)) <= 1e-12)
bad_eta <- tryCatch({ jaba_smi(fc_a, eta = 1.5); FALSE }, error = function(e) TRUE)
stopifnot(bad_eta)

cat("\nALL K-BC-1..4 CHECKS PASSED!\n")
