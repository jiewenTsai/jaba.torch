# B+C PoC 與後驗物件精確數值紀錄腳本（供研究組與協調者核對）
suppressMessages(pkgload::load_all(".", quiet = TRUE))
torch::torch_set_num_threads(1L)

cat("=== 1. P-K-2: jaba_laplace_normal$rsample() autograd vs central finite diff ===\n")
set.seed(42)
n_u <- 12L
n_j <- 5L
th_true <- stats::rnorm(n_u)
b_true <- seq(-1, 1, length.out = n_j)
y_mat <- matrix(
  stats::rbinom(n_u * n_j, 1L, stats::plogis(outer(th_true, b_true, "-"))),
  nrow = n_u,
  ncol = n_j
)
y_t <- td_as_f64(y_mat)
b_t <- td_as_f64(b_true)

neg_log_joint_2pl <- function(z, phi) {
  a <- torch::torch_exp(phi[1L])
  mu <- phi[2L]
  eta <- (z$unsqueeze(2L) - b_t$unsqueeze(1L)) * a
  ll_y <- torch::torch_sum(y_t * eta - torch::nnf_softplus(eta), dim = 2L)
  ll_prior <- -(z - mu) * (z - mu) * td_scalar(0.5)
  -(ll_y + ll_prior)
}

eval_rsample_obj <- function(phi_val) {
  phi_t <- td_as_f64(phi_val)$requires_grad_(TRUE)
  cond <- jaba_laplace_normal(
    phi = phi_t,
    neg_log_joint = neg_log_joint_2pl,
    z_hat = rep(0, n_u),
    solve_mode = TRUE
  )
  torch::torch_manual_seed(2026L)
  z_samp <- cond$rsample(64L)
  loss <- torch::torch_mean(torch::torch_sum(z_samp * z_samp, dim = 2L))
  grad <- torch::autograd_grad(loss, list(phi_t))[[1L]]
  list(val = as.numeric(loss$item()), grad = torch::as_array(grad))
}

phi0 <- c(0.2, -0.15)
r0 <- eval_rsample_obj(phi0)
h <- 1e-5
num_g <- vapply(seq_along(phi0), function(k) {
  dp <- replace(numeric(length(phi0)), k, h)
  (eval_rsample_obj(phi0 + dp)$val - eval_rsample_obj(phi0 - dp)$val) / (2 * h)
}, numeric(1))
pk2_rel <- max(abs(r0$grad - num_g)) / max(1, max(abs(num_g)))
cat(sprintf("  autograd grad = (%.10f, %.10f)\n", r0$grad[1L], r0$grad[2L]))
cat(sprintf("  numeric  grad = (%.10f, %.10f)\n", num_g[1L], num_g[2L]))
cat(sprintf("  rel_err       = %.3e (threshold <= 1e-6)\n\n", pk2_rel))

cat("=== 2. K-SM-1: jaba_signed_mixture negative weights cdf/icdf roundtrip ===\n")
w_sm <- c(0.6, 0.6, -0.2)
locs_sm <- c(-0.8, 0.6, 1.8)
sds_sm <- c(0.7, 0.8, 0.6)
sm <- jaba_signed_mixture(weights = w_sm, locs = locs_sm, scales = sds_sm)
ps <- c(0.05, 0.25, 0.5, 0.75, 0.95)
qs <- sm$icdf(ps)
rt_err <- max(abs(torch::as_array(sm$cdf(qs)) - ps))
cat(sprintf("  mean = %.10f (ref %.10f)\n", as.numeric(sm$mean$item()), sum(w_sm * locs_sm)))
cat(sprintf("  sd   = %.10f (ref %.10f)\n", as.numeric(sm$stddev$item()), sqrt(sum(w_sm * (sds_sm^2 + locs_sm^2)) - sum(w_sm * locs_sm)^2)))
cat(sprintf("  max |cdf(icdf(p)) - p| = %.3e (threshold < 1e-6)\n\n", rt_err))

cat("=== 3. B+C PoC (a): normal toy deterministic cut (P-J1-5 & P-K-3) ===\n")
set.seed(11)
n <- 50L
n_item <- 4L
x <- as.vector(scale(stats::rnorm(n)))
th <- 0.6 * x + stats::rnorm(n)
b0 <- c(-1, 0, 0.5, 1)
person <- rep(seq_len(n), times = n_item)
item <- rep(seq_len(n_item), each = n)
y <- th[person] + b0[item] + stats::rnorm(n * n_item)
y_mat_cut <- matrix(y, nrow = n, ncol = n_item)

j_ones <- matrix(1, n_item, n_item)
v_inv <- solve(diag(n_item) + j_ones)
h_b <- n * v_inv + diag(1 / 100, n_item)
sig_b <- solve(h_b)
mu_b <- as.vector(sig_b %*% (v_inv %*% colSums(y_mat_cut)))

y_cut_t <- td_as_f64(y_mat_cut)
x_cut_t <- td_as_f64(x)
s2_bar <- td_scalar(1 + 1 / n_item)
prior_prec <- td_scalar(1 / 100)

mod2_nlj <- function(beta_z, b_phi) {
  y_bar <- torch::torch_mean(y_cut_t - b_phi$unsqueeze(1L), dim = 2L)
  resid <- y_bar - x_cut_t * beta_z[1L]
  torch::torch_sum(resid * resid) * td_scalar(0.5) / s2_bar +
    beta_z[1L] * beta_z[1L] * prior_prec * td_scalar(0.5)
}

gh7 <- elgm_gh(7L)
w_gh7 <- gh7$w / sqrt(pi)
e_b <- eigen(sig_b, symmetric = TRUE)
loc_k <- numeric(length(w_gh7))
sd_k <- numeric(length(w_gh7))
for (k in seq_along(w_gh7)) {
  bk_raw <- mu_b + sqrt(2) * gh7$x[k] * sqrt(e_b$values[1L]) * e_b$vectors[, 1L]
  bk_det <- td_as_f64(bk_raw)$detach()
  cond_k <- jaba_laplace_normal(phi = bk_det, neg_log_joint = mod2_nlj, z_hat = 0, solve_mode = TRUE)
  loc_k[k] <- as.numeric(cond_k$mean$item())
  sd_k[k] <- as.numeric(cond_k$stddev$item())
}
cut_mix <- jaba_latent_marginal(weights = w_gh7, locs = loc_k, scales = sd_k)
beta_mean_mix <- as.numeric(cut_mix$mean$item())
beta_sd_mix <- as.numeric(cut_mix$stddev$item())

b_hat_t <- td_as_f64(mu_b)$requires_grad_(TRUE)
cond_hat <- jaba_laplace_normal(phi = b_hat_t, neg_log_joint = mod2_nlj, z_hat = 0, solve_mode = TRUE)
j_vec <- torch::as_array(torch::autograd_grad(cond_hat$mean$sum(), list(b_hat_t))[[1L]])
sd_grad <- sqrt(as.numeric(cond_hat$variance$item()) + as.numeric(t(j_vec) %*% sig_b %*% j_vec))

cat(sprintf("  exact ref : beta_mean = 0.52171, beta_sd = 0.15970\n"))
cat(sprintf("  node mix  : beta_mean = %.6f (abs err = %.3e), beta_sd = %.6f (rel err = %.3e)\n",
  beta_mean_mix, abs(beta_mean_mix - 0.52171), beta_sd_mix, abs(beta_sd_mix - 0.15970) / 0.15970))
cat(sprintf("  grad delta: beta_sd   = %.6f (rel err = %.3e)\n\n",
  sd_grad, abs(sd_grad - 0.15970) / 0.15970))

cat("=== 4. B+C PoC (b): SMI eta path on conflicting binary IRT toy ===\n")
set.seed(123)
n_u_smi <- 40L
n_j_smi <- 5L
th_smi <- stats::rnorm(n_u_smi)
y_smi <- matrix(
  stats::rbinom(n_u_smi * n_j_smi, 1L, stats::plogis(outer(th_smi, rep(0.3, n_j_smi), "-"))),
  nrow = n_u_smi,
  ncol = n_j_smi
)
w_obs <- 2.2 + 0.5 * stats::rnorm(n_u_smi)
gh15 <- elgm_gh(15L)
th_grid <- sqrt(2) * gh15$x
lw_th <- log(gh15$w) - 0.5 * log(pi)
log_p1_b <- function(b_val) {
  ll_tot <- 0
  for (i in seq_len(n_u_smi)) {
    s_i <- sum(y_smi[i, ])
    eta_q <- th_grid - b_val
    ll_q <- s_i * eta_q - n_j_smi * log1p(exp(pmin(eta_q, 30))) - pmax(eta_q - 30, 0) * n_j_smi
    m <- max(lw_th + ll_q)
    ll_tot <- ll_tot + m + log(sum(exp(lw_th + ll_q - m)))
  }
  ll_tot + stats::dnorm(b_val, 0, 2, log = TRUE)
}
tau_beta <- n_u_smi / 1.0 + 1 / (0.8^2)
sd_beta <- 1 / sqrt(tau_beta)
w_bar <- mean(w_obs)
mu_beta_of_b <- function(b_val) (n_u_smi * (w_bar - b_val)) / tau_beta
log_p2_w <- function(b_val) -0.5 * (w_bar - b_val)^2 / (1 / n_u_smi + 0.8^2)

b_grid <- seq(-1.5, 2.5, length.out = 81L)
lp1 <- vapply(b_grid, log_p1_b, numeric(1))
lp2 <- vapply(b_grid, log_p2_w, numeric(1))
mu_b_grid <- vapply(b_grid, mu_beta_of_b, numeric(1))
sd_b_grid <- rep(sd_beta, length(b_grid))

etas <- c(0, 0.25, 0.5, 0.75, 1)
for (et in etas) {
  lw <- lp1 + et * lp2
  lw <- lw - max(lw)
  wn <- exp(lw) / sum(exp(lw))
  mix <- jaba_latent_marginal(weights = wn, locs = mu_b_grid, scales = sd_b_grid)
  cat(sprintf("  eta = %.2f | beta_mean = %.6f | beta_sd = %.6f\n",
    et, as.numeric(mix$mean$item()), as.numeric(mix$stddev$item())))
}
cat("\n")

cat("=== 5. B+C PoC (c) / K-TMC-1: binary 2PL free TMC (-v) vs raw Laplace vs stats::integrate() ===\n")
set.seed(2026)
n_u_tmc <- 80L
n_j_tmc <- 4L
th_tmc <- stats::rnorm(n_u_tmc, mean = 0.2, sd = 1.0)
a_item <- c(1.8, 2.0, 2.2, 1.9)
b_item <- c(-1.0, -0.3, 0.4, 1.1)
y_tmc <- matrix(
  stats::rbinom(n_u_tmc * n_j_tmc, 1L, stats::plogis(outer(th_tmc, rep(1, n_j_tmc)) * rep(a_item, each = n_u_tmc) - rep(b_item, each = n_u_tmc))),
  nrow = n_u_tmc,
  ncol = n_j_tmc
)
y_tmc_t <- td_as_f64(y_tmc)
a_tmc_t <- td_as_f64(a_item)
b_tmc_t <- td_as_f64(b_item)
nlj_tmc <- function(z, phi) {
  eta <- z$unsqueeze(2L) * a_tmc_t$unsqueeze(1L) - b_tmc_t$unsqueeze(1L)
  ll_y <- torch::torch_sum(y_tmc_t * eta - torch::nnf_softplus(eta), dim = 2L)
  ll_prior <- -(z * z) * td_scalar(0.5)
  -(ll_y + ll_prior)
}

lap_raw <- jaba_laplace_normal(phi = td_as_f64(0), neg_log_joint = nlj_tmc, z_hat = rep(0, n_u_tmc), solve_mode = TRUE, tmc = FALSE)
lap_tmc <- jaba_laplace_normal(phi = td_as_f64(0), neg_log_joint = nlj_tmc, z_hat = rep(0, n_u_tmc), solve_mode = TRUE, tmc = TRUE)

c_thr <- 0.5
exact_mean <- numeric(n_u_tmc)
exact_exc <- numeric(n_u_tmc)
for (i in seq_len(n_u_tmc)) {
  yi <- y_tmc[i, ]
  unnorm <- function(t) {
    vapply(t, function(ti) {
      eta <- a_item * ti - b_item
      exp(sum(stats::dbinom(yi, 1L, stats::plogis(eta), log = TRUE)) + stats::dnorm(ti, log = TRUE))
    }, numeric(1))
  }
  zn <- stats::integrate(unnorm, -Inf, Inf, rel.tol = 1e-11)$value
  exact_mean[i] <- stats::integrate(function(t) t * unnorm(t), -Inf, Inf, rel.tol = 1e-11)$value / zn
  exact_exc[i] <- stats::integrate(unnorm, c_thr, Inf, rel.tol = 1e-11)$value / zn
}

m_raw <- torch::as_array(lap_raw$mean)
m_tmc <- torch::as_array(lap_tmc$mean)
mae_raw <- mean(abs(m_raw - exact_mean))
mae_tmc <- mean(abs(m_tmc - exact_mean))
rmse_raw <- sqrt(mean((m_raw - exact_mean)^2))
rmse_tmc <- sqrt(mean((m_tmc - exact_mean)^2))
exc_exact <- mean(exact_exc)
exc_raw <- mean(1 - torch::as_array(lap_raw$cdf(rep(c_thr, n_u_tmc))))
exc_tmc <- mean(1 - torch::as_array(lap_tmc$cdf(rep(c_thr, n_u_tmc))))

cat(sprintf("  latent mean MAE  : raw = %.6f | tmc = %.6f (reduction = %.1f%%)\n",
  mae_raw, mae_tmc, 100 * (1 - mae_tmc / mae_raw)))
cat(sprintf("  latent mean RMSE : raw = %.6f | tmc = %.6f (reduction = %.1f%%)\n",
  rmse_raw, rmse_tmc, 100 * (1 - rmse_tmc / rmse_raw)))
cat(sprintf("  exceedance (c=%.1f): exact = %.6f | raw = %.6f (err = %.6f) | tmc = %.6f (err = %.6f)\n",
  c_thr, exc_exact, exc_raw, abs(exc_raw - exc_exact), exc_tmc, abs(exc_tmc - exc_exact)))
