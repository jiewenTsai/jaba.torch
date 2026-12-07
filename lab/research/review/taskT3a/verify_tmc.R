# 數值驗證 Z4-P1：Chok (2026) 免費三階平均修正 delta_TMC = -v
# 執行方式：OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript lab/research/review/taskT3a/verify_tmc.R

suppressPackageStartupMessages({
  library(torch)
})
torch::torch_set_num_threads(1L)

dt <- torch::torch_float64()

cat("=== 環境資訊 ===\n")
cat(sprintf("R: %s | torch: %s\n\n", R.version.string, as.character(utils::packageVersion("torch"))))

# 通用精確 Newton-Raphson + 兩條路徑計算 TMC：
# 路徑 1（現行 torch 隱函數伴隨）：v = H^{-1} grad_z(0.5 * log det H(z)), 回傳 -v
# 路徑 2（Chok 式 15 直接三階張量）：T_{abc} = d_a d_b d_c Phi, b_a = sum_{b,c} T_{abc} Sigma_{bc}, delta = -0.5 * H^{-1} b
compute_laplace_tmc <- function(phi_fn, z_init, max_iter = 60L, tol = 1e-13) {
  d <- length(z_init)
  z_cur <- as.numeric(z_init)

  # 1) Newton-Raphson 求條件眾數 z_hat
  for (it in seq_len(max_iter)) {
    zt <- torch::torch_tensor(z_cur, dtype = dt, requires_grad = TRUE)
    val <- phi_fn(zt)
    g_t <- torch::autograd_grad(val, zt, create_graph = TRUE)[[1L]]
    g_num <- as.numeric(g_t)
    if (max(abs(g_num)) < tol) break
    H_mat <- matrix(0, d, d)
    for (i in seq_len(d)) {
      H_mat[i, ] <- as.numeric(torch::autograd_grad(g_t[i], zt, retain_graph = TRUE)[[1L]])
    }
    step <- solve(H_mat, g_num)
    z_cur <- z_cur - step
  }

  # 2) 在 z_hat 同時計算 -v 與 delta_TMC
  zt <- torch::torch_tensor(z_cur, dtype = dt, requires_grad = TRUE)
  val <- phi_fn(zt)
  g_t <- torch::autograd_grad(val, zt, create_graph = TRUE)[[1L]]
  grad_norm <- max(abs(as.numeric(g_t)))

  # 建具計算圖之 Hessian H(z)
  h_rows <- vector("list", d)
  for (i in seq_len(d)) {
    h_rows[[i]] <- torch::autograd_grad(g_t[i], zt, create_graph = TRUE, retain_graph = TRUE)[[1L]]
  }
  H_t <- torch::torch_stack(h_rows, dim = 1L)
  H_num <- as.matrix(H_t)
  Sigma_num <- solve(H_num)

  # 路徑 1：torch 隱函數伴隨 v = H^{-1} grad_z(0.5 * log det H)
  L_chol <- torch::linalg_cholesky(H_t)
  half_logdet <- torch::torch_diagonal(L_chol)$log()$sum()
  a_t <- torch::autograd_grad(half_logdet, zt, retain_graph = TRUE)[[1L]]
  v_num <- as.numeric(solve(H_num, as.numeric(a_t)))
  neg_v <- -v_num

  # 路徑 2：Chok 式 (15) 直接組三階張量 T_{abc} = d_a H_{bc}
  T_arr <- array(0, dim = c(d, d, d))
  for (b_idx in seq_len(d)) {
    for (c_idx in seq_len(d)) {
      g_bc <- torch::autograd_grad(H_t[b_idx, c_idx], zt, retain_graph = TRUE)[[1L]]
      T_arr[, b_idx, c_idx] <- as.numeric(g_bc)
    }
  }
  b_vec <- numeric(d)
  for (a_idx in seq_len(d)) {
    b_vec[a_idx] <- sum(T_arr[a_idx, , ] * Sigma_num)
  }
  delta_tmc <- as.numeric(-0.5 * solve(H_num, b_vec))

  list(
    z_hat = z_cur,
    grad_norm = grad_norm,
    H = H_num,
    Sigma = Sigma_num,
    sd_lap = sqrt(diag(Sigma_num)),
    neg_v = neg_v,
    delta_tmc = delta_tmc,
    id_diff = max(abs(neg_v - delta_tmc))
  )
}

# 精確一維數值積分（移位穩定計算後驗平均、後驗 SD 與超標機率）
exact_1d_posterior <- function(log_unnorm_fn, z_center, z_sd, cuts = c(0.0, 0.5, 1.0)) {
  lo <- z_center - 14 * z_sd
  hi <- z_center + 14 * z_sd
  m0 <- log_unnorm_fn(z_center)
  w_fn <- function(z) exp(log_unnorm_fn(z) - m0)
  Z0 <- stats::integrate(w_fn, lo, hi, rel.tol = 1e-13, abs.tol = 1e-13, subdivisions = 400L)$value
  Z1 <- stats::integrate(function(z) z * w_fn(z), lo, hi, rel.tol = 1e-13, abs.tol = 1e-13, subdivisions = 400L)$value
  mu_ex <- Z1 / Z0
  Z2 <- stats::integrate(function(z) (z - mu_ex)^2 * w_fn(z), lo, hi, rel.tol = 1e-13, abs.tol = 1e-13, subdivisions = 400L)$value
  sd_ex <- sqrt(Z2 / Z0)
  p_ex <- vapply(cuts, function(c_val) {
    if (c_val >= hi) return(0)
    if (c_val <= lo) return(1)
    stats::integrate(w_fn, c_val, hi, rel.tol = 1e-13, abs.tol = 1e-13, subdivisions = 400L)$value / Z0
  }, numeric(1))
  list(mean = mu_ex, sd = sd_ex, probs = p_ex)
}

# ==============================================================================
# 1. 模式 (a)：1PL 與 2PL 二元 IRT（單人極端／一般作答）
# ==============================================================================
cat("=== [模式 (a)-1] 1PL 與 2PL 二元 IRT 單人後驗平均與恆等式驗證 ===\n")
b_items <- c(-1.5, -0.7, 0.0, 0.8, 1.6)
a_1pl <- rep(1.0, 5L)
a_2pl <- c(0.8, 1.2, 1.6, 2.0, 2.5)

patterns <- list(
  "all_1 (1,1,1,1,1)" = c(1, 1, 1, 1, 1),
  "all_0 (0,0,0,0,0)" = c(0, 0, 0, 0, 0),
  "high  (1,1,1,1,0)" = c(1, 1, 1, 1, 0),
  "mid1  (1,0,1,0,1)" = c(1, 0, 1, 0, 1),
  "mid2  (1,1,0,0,0)" = c(1, 1, 0, 0, 0)
)

make_irt_phi <- function(y, a, b, mu_p = 0.0, sd_p = 1.0) {
  yt <- torch::torch_tensor(y, dtype = dt)
  at <- torch::torch_tensor(a, dtype = dt)
  bt <- torch::torch_tensor(b, dtype = dt)
  mp <- torch::torch_scalar_tensor(mu_p, dtype = dt)
  sp <- torch::torch_scalar_tensor(sd_p, dtype = dt)
  half <- torch::torch_scalar_tensor(0.5, dtype = dt)
  function(th) {
    eta <- at * (th - bt)
    # -log p(y|th) = sum(softplus(eta) - y*eta) = sum(logaddexp(0, eta) - y*eta)
    zero <- torch::torch_scalar_tensor(0.0, dtype = dt)
    nll <- (torch::torch_logaddexp(zero, eta) - yt * eta)$sum()
    nprior <- half * ((th - mp) / sp)^2
    nll + nprior
  }
}

make_irt_log_unnorm <- function(y, a, b, mu_p = 0.0, sd_p = 1.0) {
  function(th_vec) {
    vapply(th_vec, function(th) {
      eta <- a * (th - b)
      ll <- sum(y * eta - ifelse(eta > 0, eta + log1p(exp(-eta)), log1p(exp(eta))))
      ll - 0.5 * ((th - mu_p) / sd_p)^2
    }, numeric(1))
  }
}

max_id_diff_all <- 0
for (m_name in c("1PL", "2PL")) {
  a_cur <- if (m_name == "1PL") a_1pl else a_2pl
  cat(sprintf("\n--- %s (J = 5, prior N(0, 1)) ---\n", m_name))
  cat(sprintf("%-18s | %9s | %9s | %9s | %9s | %9s | %7s | %9s\n",
    "Pattern", "Exact", "Lap(zhat)", "TMC(-v)", "Bias_Lap", "Bias_TMC", "Red(%)", "|dTMC+v|"))
  for (pn in names(patterns)) {
    y <- patterns[[pn]]
    res <- compute_laplace_tmc(make_irt_phi(y, a_cur, b_items), 0.0)
    ex <- exact_1d_posterior(make_irt_log_unnorm(y, a_cur, b_items), res$z_hat, res$sd_lap, cuts = c(0.0, 0.5, 1.0))
    tmc_mean <- res$z_hat + res$neg_v
    b_lap <- res$z_hat - ex$mean
    b_tmc <- tmc_mean - ex$mean
    red <- if (abs(b_lap) > 1e-12) 100 * (1 - abs(b_tmc) / abs(b_lap)) else NA_real_
    max_id_diff_all <- max(max_id_diff_all, res$id_diff)
    cat(sprintf("%-18s | % 9.6f | % 9.6f | % 9.6f | % 9.6f | % 9.6f | %6.1f%% | %.2e\n",
      pn, ex$mean, res$z_hat, tmc_mean, b_lap, b_tmc, red, res$id_diff))
  }
}

# ==============================================================================
# 2. 模式 (a)-2：2PL 二元 IRT 群組加總效應 (N = 200)
# ==============================================================================
cat("\n=== [模式 (a)-2] 2PL 二元 IRT 群組加總效應 (N = 200, J = 5) ===\n")
run_irt_group <- function(label, mu_true, mu_prior = 0.0, sd_prior = 1.0, N = 200L, seed = 2026L) {
  set.seed(seed)
  th_true <- stats::rnorm(N, mean = mu_true, sd = 1.0)
  cuts <- c(0.0, 0.5, 1.0)
  zhat <- numeric(N); ztmc <- numeric(N); sd_lap <- numeric(N)
  mu_ex <- numeric(N); sd_ex <- numeric(N)
  p_lap <- matrix(0, N, length(cuts))
  p_tmc <- matrix(0, N, length(cuts))
  p_ex  <- matrix(0, N, length(cuts))
  max_id <- 0

  for (i in seq_len(N)) {
    p_i <- stats::plogis(a_2pl * (th_true[i] - b_items))
    y_i <- stats::rbinom(length(b_items), 1L, p_i)
    res <- compute_laplace_tmc(make_irt_phi(y_i, a_2pl, b_items, mu_prior, sd_prior), 0.0)
    ex <- exact_1d_posterior(make_irt_log_unnorm(y_i, a_2pl, b_items, mu_prior, sd_prior), res$z_hat, res$sd_lap, cuts = cuts)
    zhat[i] <- res$z_hat
    ztmc[i] <- res$z_hat + res$neg_v
    sd_lap[i] <- res$sd_lap
    mu_ex[i] <- ex$mean
    sd_ex[i] <- ex$sd
    p_lap[i, ] <- stats::pnorm((zhat[i] - cuts) / sd_lap[i])
    p_tmc[i, ] <- stats::pnorm((ztmc[i] - cuts) / sd_lap[i])
    p_ex[i, ] <- ex$probs
    max_id <- max(max_id, res$id_diff)
  }

  # 群組平均
  grp_sd_ex <- sqrt(sum(sd_ex^2)) / N
  b_grp_lap <- mean(zhat) - mean(mu_ex)
  b_grp_tmc <- mean(ztmc) - mean(mu_ex)
  sb_lap <- abs(b_grp_lap) / grp_sd_ex
  sb_tmc <- abs(b_grp_tmc) / grp_sd_ex
  red_grp <- 100 * (1 - abs(b_grp_tmc) / abs(b_grp_lap))

  cat(sprintf("\n--- %s (max |dTMC+v| = %.2e) ---\n", label, max_id))
  cat(sprintf("Group Mean: Exact=%.6f (grp_SD=%.6f) | Lap=%.6f (bias=% .6f, std_bias=%.3f) | TMC=%.6f (bias=% .6f, std_bias=%.3f) | Red=%.1f%%\n",
    mean(mu_ex), grp_sd_ex, mean(zhat), b_grp_lap, sb_lap, mean(ztmc), b_grp_tmc, sb_tmc, red_grp))
  for (k in seq_along(cuts)) {
    al <- mean(p_lap[, k]); at <- mean(p_tmc[, k]); ae <- mean(p_ex[, k])
    el <- al - ae; et <- at - ae
    rk <- if (abs(el) > 1e-12) 100 * (1 - abs(et) / abs(el)) else NA_real_
    cat(sprintf("  Exceedance c=%4.1f: Exact=%.5f | Lap=%.5f (err=% .5f) | TMC=%.5f (err=% .5f) | Red=%.1f%%\n",
      cuts[k], ae, al, el, at, et, rk))
  }
  max_id
}

id_g1 <- run_irt_group("A1: 2PL symmetric (mu_true=0.0, prior N(0,1))", mu_true = 0.0, seed = 2026L)
id_g2 <- run_irt_group("A2: 2PL skewed/high-ability (mu_true=0.8, prior N(0,1))", mu_true = 0.8, seed = 2027L)
max_id_diff_all <- max(max_id_diff_all, id_g1, id_g2)

# ==============================================================================
# 3. 模式 (b)：Poisson log-link 小計數 (y in {0, 1, 2})
# ==============================================================================
cat("\n=== [模式 (b)-1] Poisson log-link 小計數單點驗證 (y = 0, 1, 2; sigma = 0.5, 1.0, 1.5) ===\n")

make_pois_phi <- function(y, mu_p = 0.0, sd_p = 1.0) {
  yt <- torch::torch_scalar_tensor(as.numeric(y), dtype = dt)
  mp <- torch::torch_scalar_tensor(mu_p, dtype = dt)
  sp <- torch::torch_scalar_tensor(sd_p, dtype = dt)
  half <- torch::torch_scalar_tensor(0.5, dtype = dt)
  function(z) {
    torch::torch_exp(z) - yt * z + half * ((z - mp) / sp)^2
  }
}

make_pois_log_unnorm <- function(y, mu_p = 0.0, sd_p = 1.0) {
  function(z) y * z - exp(z) - 0.5 * ((z - mu_p) / sd_p)^2
}

cat(sprintf("%-14s | %9s | %9s | %9s | %9s | %9s | %7s | %9s | %s\n",
  "Case(y,sig)", "Exact", "Lap(zhat)", "TMC(-v)", "Bias_Lap", "Bias_TMC", "Red(%)", "|dTMC+v|", "P(z>0): Ex / Lap / TMC"))
for (sig in c(0.5, 1.0, 1.5)) {
  for (y0 in c(0L, 1L, 2L)) {
    res <- compute_laplace_tmc(make_pois_phi(y0, 0.0, sig), 0.0)
    ex <- exact_1d_posterior(make_pois_log_unnorm(y0, 0.0, sig), res$z_hat, res$sd_lap, cuts = c(0.0, 0.5))
    tmc_mean <- res$z_hat + res$neg_v
    b_lap <- res$z_hat - ex$mean
    b_tmc <- tmc_mean - ex$mean
    red <- 100 * (1 - abs(b_tmc) / abs(b_lap))
    p0_lap <- stats::pnorm((res$z_hat - 0.0) / res$sd_lap)
    p0_tmc <- stats::pnorm((tmc_mean - 0.0) / res$sd_lap)
    max_id_diff_all <- max(max_id_diff_all, res$id_diff)
    cat(sprintf("y=%d, sig=%3.1f   | % 9.6f | % 9.6f | % 9.6f | % 9.6f | % 9.6f | %6.1f%% | %.2e | %.4f / %.4f / %.4f\n",
      y0, sig, ex$mean, res$z_hat, tmc_mean, b_lap, b_tmc, red, res$id_diff, ex$probs[1], p0_lap, p0_tmc))
  }
}

# 模式 (b)-2：Poisson 小計數群組加總 (N = 200, prior N(-0.5, 1))
cat("\n=== [模式 (b)-2] Poisson 小計數群組加總效應 (N = 200, z ~ N(-0.5, 1)) ===\n")
set.seed(2028L)
N_p <- 200L
mu_p0 <- -0.5; sd_p0 <- 1.0
z_true_p <- stats::rnorm(N_p, mu_p0, sd_p0)
y_pois <- stats::rpois(N_p, exp(z_true_p))
cat(sprintf("y_pois summary: mean=%.3f, prop(y==0)=%.3f, prop(y<=2)=%.3f\n",
  mean(y_pois), mean(y_pois == 0), mean(y_pois <= 2)))

cuts_p <- c(-0.5, 0.0, 0.5)
zh_p <- numeric(N_p); zt_p <- numeric(N_p); sl_p <- numeric(N_p)
me_p <- numeric(N_p); se_p <- numeric(N_p)
pl_p <- matrix(0, N_p, length(cuts_p))
pt_p <- matrix(0, N_p, length(cuts_p))
pe_p <- matrix(0, N_p, length(cuts_p))
max_id_p <- 0

for (i in seq_len(N_p)) {
  res <- compute_laplace_tmc(make_pois_phi(y_pois[i], mu_p0, sd_p0), mu_p0)
  ex <- exact_1d_posterior(make_pois_log_unnorm(y_pois[i], mu_p0, sd_p0), res$z_hat, res$sd_lap, cuts = cuts_p)
  zh_p[i] <- res$z_hat
  zt_p[i] <- res$z_hat + res$neg_v
  sl_p[i] <- res$sd_lap
  me_p[i] <- ex$mean
  se_p[i] <- ex$sd
  pl_p[i, ] <- stats::pnorm((zh_p[i] - cuts_p) / sl_p[i])
  pt_p[i, ] <- stats::pnorm((zt_p[i] - cuts_p) / sl_p[i])
  pe_p[i, ] <- ex$probs
  max_id_p <- max(max_id_p, res$id_diff)
}
max_id_diff_all <- max(max_id_diff_all, max_id_p)

grp_sd_p <- sqrt(sum(se_p^2)) / N_p
b_gp_lap <- mean(zh_p) - mean(me_p)
b_gp_tmc <- mean(zt_p) - mean(me_p)
cat(sprintf("Group Mean (max |dTMC+v|=%.2e): Exact=%.6f (grp_SD=%.6f) | Lap=%.6f (bias=% .6f, std_bias=%.3f) | TMC=%.6f (bias=% .6f, std_bias=%.3f) | Red=%.1f%%\n",
  max_id_p, mean(me_p), grp_sd_p, mean(zh_p), b_gp_lap, abs(b_gp_lap) / grp_sd_p,
  mean(zt_p), b_gp_tmc, abs(b_gp_tmc) / grp_sd_p, 100 * (1 - abs(b_gp_tmc) / abs(b_gp_lap))))
for (k in seq_along(cuts_p)) {
  al <- mean(pl_p[, k]); at <- mean(pt_p[, k]); ae <- mean(pe_p[, k])
  el <- al - ae; et <- at - ae
  rk <- 100 * (1 - abs(et) / abs(el))
  cat(sprintf("  Exceedance c=%4.1f: Exact=%.5f | Lap=%.5f (err=% .5f) | TMC=%.5f (err=% .5f) | Red=%.1f%%\n",
    cuts_p[k], ae, al, el, at, et, rk))
}

# ==============================================================================
# 4. 模式 (c)：3 維耦合非高斯模式（多維矩陣恆等式 delta_TMC == -v 驗證）
# ==============================================================================
cat("\n=== [模式 (c)] 3 維耦合非高斯模式（矩陣 Cholesky logdet 路徑恆等式驗證）===\n")
S0 <- matrix(c(1.0, 0.5, -0.3,
               0.5, 1.2,  0.4,
              -0.3, 0.4,  0.9), 3, 3, byrow = TRUE)
Q0 <- solve(S0)
Q0_t <- torch::torch_tensor(Q0, dtype = dt)
X_b <- torch::torch_tensor(matrix(c(1.0, -0.5, 0.3,  0.2, 1.1, -0.4), 2, 3, byrow = TRUE), dtype = dt)
y_b <- torch::torch_tensor(c(1.0, 0.0), dtype = dt)
X_p <- torch::torch_tensor(matrix(c(0.5, 0.7, -0.2,  -0.3, 0.4, 1.0), 2, 3, byrow = TRUE), dtype = dt)
y_p <- torch::torch_tensor(c(0.0, 2.0), dtype = dt)

phi_3d <- function(z) {
  zero <- torch::torch_scalar_tensor(0.0, dtype = dt)
  half <- torch::torch_scalar_tensor(0.5, dtype = dt)
  eta_b <- torch::torch_matmul(X_b, z)
  eta_p <- torch::torch_matmul(X_p, z)
  nll_b <- (torch::torch_logaddexp(zero, eta_b) - y_b * eta_b)$sum()
  nll_p <- (torch::torch_exp(eta_p) - y_p * eta_p)$sum()
  nprior <- half * torch::torch_dot(z, torch::torch_matmul(Q0_t, z))
  nll_b + nll_p + nprior
}

res_3d <- compute_laplace_tmc(phi_3d, c(0.0, 0.0, 0.0))
max_id_diff_all <- max(max_id_diff_all, res_3d$id_diff)
cat(sprintf("3D grad_norm = %.3e\n", res_3d$grad_norm))
cat(sprintf("z_hat     = (% .12f, % .12f, % .12f)\n", res_3d$z_hat[1], res_3d$z_hat[2], res_3d$z_hat[3]))
cat(sprintf("-v        = (% .12f, % .12f, % .12f)\n", res_3d$neg_v[1], res_3d$neg_v[2], res_3d$neg_v[3]))
cat(sprintf("delta_TMC = (% .12f, % .12f, % .12f)\n", res_3d$delta_tmc[1], res_3d$delta_tmc[2], res_3d$delta_tmc[3]))
cat(sprintf("max |delta_TMC - (-v)| = %.3e\n", res_3d$id_diff))
cat(sprintf("\n=== 全局最大恆等式誤差 max |delta_TMC - (-v)| = %.3e ===\n", max_id_diff_all))
