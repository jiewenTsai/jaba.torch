# 對抗稽核腳本：R/torch_internal.R 與 R/torch_densities.R 極端邊界與樣本外攻擊
# 執行方式：OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript lab/research/review/taskT3a/audit_t3a.R

suppressPackageStartupMessages({
  library(torch)
  library(RTMB)
})
torch::torch_set_num_threads(1L)

source("R/torch_internal.R")
source("R/torch_densities.R")

dt <- torch::torch_float64()
f64 <- function(x, req_grad = FALSE) {
  torch::torch_tensor(x, dtype = dt, requires_grad = req_grad)$clone()
}

cat("=== 環境資訊 ===\n")
cat(sprintf("R: %s | torch: %s | RTMB: %s | mvtnorm: %s\n\n",
  R.version.string,
  as.character(utils::packageVersion("torch")),
  as.character(utils::packageVersion("RTMB")),
  if (requireNamespace("mvtnorm", quietly = TRUE)) as.character(utils::packageVersion("mvtnorm")) else "not installed"
))

# 輔助：Laplace 連分數精確算 Mills ratio 相關導數（左尾 x < 0）
# h(x) = phi(x) / Phi(x), z = -x > 0, d(z) = h(-z) - z = 1 / (z + 1/(z + 2/(z + ...)))
mills_cf <- function(x) {
  z <- -x
  cf <- 0
  for (k in 120:2) {
    cf <- k / (z + cf)
  }
  d <- 1 / (z + cf)
  h <- z + d
  hp <- -h * d
  list(h = h, hp = hp)
}

# ==============================================================================
# 攻擊 1: t_log_ndtr 於 x = -100, 0, +40
# ==============================================================================
cat("=== [A-T3a-1] t_log_ndtr 極端值與 1/2 階導數 (-100, 0, +40) ===\n")
for (x0 in c(-100, 0, 40)) {
  xt <- torch::torch_tensor(x0, dtype = dt, requires_grad = TRUE)
  vt <- t_log_ndtr(xt)
  g1t <- torch::autograd_grad(vt, xt, create_graph = TRUE)[[1L]]
  g2t <- torch::autograd_grad(g1t, xt)[[1L]]

  v <- as.numeric(vt)
  g1 <- as.numeric(g1t)
  g2 <- as.numeric(g2t)

  ref_v <- stats::pnorm(x0, log.p = TRUE)
  if (x0 < -10) {
    mc <- mills_cf(x0)
    ref_g1 <- mc$h
    ref_g2 <- mc$hp
  } else if (x0 == 0) {
    ref_g1 <- exp(stats::dnorm(0, log = TRUE) - stats::pnorm(0, log.p = TRUE))
    ref_g2 <- -ref_g1 * (ref_g1 + 0)
  } else {
    ref_g1 <- exp(stats::dnorm(x0, log = TRUE) - stats::pnorm(x0, log.p = TRUE))
    ref_g2 <- -ref_g1 * (ref_g1 + x0)
  }

  rel_v <- if (ref_v == 0) abs(v - ref_v) else abs(v - ref_v) / abs(ref_v)
  rel_g1 <- if (ref_g1 == 0) abs(g1 - ref_g1) else abs(g1 - ref_g1) / abs(ref_g1)
  rel_g2 <- if (ref_g2 == 0) abs(g2 - ref_g2) else abs(g2 - ref_g2) / abs(ref_g2)

  cat(sprintf(
    "x = %5.1f | val=% .15e (ref=% .15e, err=%.3e) | g1=% .15e (ref=% .15e, err=%.3e) | g2=% .15e (ref=% .15e, err=%.3e) | finite=%s,%s,%s | dtype=%s\n",
    x0, v, ref_v, rel_v, g1, ref_g1, rel_g1, g2, ref_g2, rel_g2,
    is.finite(v), is.finite(g1), is.finite(g2),
    paste(as.character(vt$dtype), as.character(g1t$dtype), as.character(g2t$dtype), sep = "/")
  ))
}
cat("\n")

# ==============================================================================
# 攻擊 2: td_bern_cloglog 於 eta = -30, +10, +30 (含額外壓力點 +710)
# ==============================================================================
cat("=== [A-T3a-2] td_bern_cloglog 極端 eta = -30, +10, +30 (及壓力點 +710) ===\n")
for (eta0 in c(-30, 10, 30, 710)) {
  for (x0 in c(0, 1)) {
    et <- torch::torch_tensor(eta0, dtype = dt, requires_grad = TRUE)
    vt <- td_bern_cloglog(x0, et)
    g1t <- torch::autograd_grad(vt, et, create_graph = TRUE)[[1L]]
    g2t <- torch::autograd_grad(g1t, et)[[1L]]

    v <- as.numeric(vt)
    g1 <- as.numeric(g1t)
    g2 <- as.numeric(g2t)

    # 解析參考
    if (x0 == 0) {
      ref_v <- -exp(eta0)
      ref_g1 <- -exp(eta0)
      ref_g2 <- -exp(eta0)
    } else {
      if (eta0 < -9) {
        u <- exp(eta0)
        ref_v <- eta0 - 0.5 * u + u^2 / 24
        ref_g1 <- 1 - 0.5 * u + u^2 / 12
        ref_g2 <- -0.5 * u + u^2 / 6
      } else {
        # eta >= 10: exp(-exp(eta)) == 0 in float64
        ref_v <- 0
        ref_g1 <- 0
        ref_g2 <- 0
      }
    }
    err_v <- if (is.finite(ref_v) && ref_v != 0) abs(v - ref_v) / abs(ref_v) else abs(v - ref_v)
    err_g1 <- if (is.finite(ref_g1) && ref_g1 != 0) abs(g1 - ref_g1) / abs(ref_g1) else abs(g1 - ref_g1)
    err_g2 <- if (is.finite(ref_g2) && ref_g2 != 0) abs(g2 - ref_g2) / abs(ref_g2) else abs(g2 - ref_g2)

    cat(sprintf(
      "eta=%5.1f x=%d | val=% .10e (err=%.3e) | g1=% .10e (err=%.3e) | g2=% .10e (err=%.3e) | finite=%s,%s,%s\n",
      eta0, x0, v, err_v, g1, err_g1, g2, err_g2,
      is.finite(v), is.finite(g1), is.finite(g2)
    ))
  }
}
cat("\n")

# ==============================================================================
# 攻擊 3: td_norm_trunc 極窄遠尾 [5.0, 5.001] (及 [10, 10.001], [20, 20.001]) 與 [-Inf, Inf]
# ==============================================================================
cat("=== [A-T3a-3] td_norm_trunc 極窄遠尾與無界退化 ===\n")

# 高精度解析參考：對任意有限截斷區間 [lo, hi]（標準化 a=(lo-mu)/sd, b=(hi-mu)/sd, z=(x-mu)/sd）
# 以 16 點 Gauss-Legendre 求積在 t in [-1, 1] 計算截斷標準常態前四階中心動差（對極窄區間精度達機器精度 1e-16）
gl16 <- list(
  x = c(
    -0.989400934991649932596, -0.944575023073232576078,
    -0.865631202387831743880, -0.755404408355003033895,
    -0.617876244402643748447, -0.458016777657227386342,
    -0.281603550779258913230, -0.095012509837637440185,
     0.095012509837637440185,  0.281603550779258913230,
     0.458016777657227386342,  0.617876244402643748447,
     0.755404408355003033895,  0.865631202387831743880,
     0.944575023073232576078,  0.989400934991649932596
  ),
  w = c(
    0.027152459411754094852, 0.062253523938647892863,
    0.095158511682492784810, 0.124628971255533872052,
    0.149595988816576732081, 0.169156519395002538189,
    0.182603415044923588867, 0.189450610455068496285,
    0.189450610455068496285, 0.182603415044923588867,
    0.169156519395002538189, 0.149595988816576732081,
    0.124628971255533872052, 0.095158511682492784810,
    0.062253523938647892863, 0.027152459411754094852
  )
)

trunc_norm_exact_derivs <- function(x, mu, sd, lo, hi) {
  a <- (lo - mu) / sd
  b <- (hi - mu) / sd
  z <- (x - mu) / sd
  mid <- 0.5 * (a + b)
  half_w <- 0.5 * (b - a)
  # 令 u = mid + d, d = half_w * t in [-half_w, half_w]
  # exp(-0.5*(u^2 - mid^2)) = exp(-mid*d - 0.5*d^2)，無任何大數相減
  d <- half_w * gl16$x
  wt <- gl16$w * exp(-mid * d - 0.5 * d^2)
  I0 <- half_w * sum(wt)
  # 中心動差 E[d^k] = sum(wt * d^k) / sum(wt)（完全避開 u^2 - m1^2 消去誤差！）
  p_wt <- wt / sum(wt)
  c1 <- sum(p_wt * d)
  c2 <- sum(p_wt * d^2)
  c3 <- sum(p_wt * d^3)
  c4 <- sum(p_wt * d^4)

  # ll = -0.5*(z^2 - mid^2) - log(sd) - log(I0)
  ll_val <- -0.5 * ((z - mid) * (z + mid)) - log(sd) - log(I0)

  # 一階導數：g_mu = (z - E[Z])/sd = ((z - mid) - c1) / sd
  # g_lsd = z^2 - E[Z^2] = (z - mid)*(z + mid) - (2*mid*c1 + c2)
  g_mu <- ((z - mid) - c1) / sd
  g_lsd <- (z - mid) * (z + mid) - (2 * mid * c1 + c2)

  # 二階導數（全用中心動差避開消去）：
  # Var(Z) = Var(d) = c2 - c1^2
  var_z <- c2 - c1^2
  h_mumu <- -var_z / (sd^2)

  # h_mulsd = (-2*z + 2*m1 - m3 + m1*m2) / sd
  # 注意 m3 - m1*m2 = Cov(Z, Z^2) = Cov(d, (mid+d)^2) = 2*mid*Var(d) + Cov(d, d^2) = 2*mid*(c2 - c1^2) + (c3 - c1*c2)
  cov_z_z2 <- 2 * mid * var_z + (c3 - c1 * c2)
  h_mulsd <- (-2 * ((z - mid) - c1) - cov_z_z2) / sd

  # h_lsdlsd = -2*z^2 - (m4 - 2*m2 - m2^2) = -2*(z^2 - m2) - Var(Z^2)
  # 其中 Var(Z^2) = Var(2*mid*d + d^2) = 4*mid^2*Var(d) + 4*mid*Cov(d, d^2) + Var(d^2)
  var_z2 <- 4 * mid^2 * var_z + 4 * mid * (c3 - c1 * c2) + (c4 - c2^2)
  h_lsdlsd <- -2 * g_lsd - var_z2

  list(
    val = ll_val,
    g = c(g_mu, g_lsd),
    H = matrix(c(h_mumu, h_mulsd, h_mulsd, h_lsdlsd), 2, 2)
  )
}

narrow_cases <- list(
  list(name = "[5.0, 5.001]", lo = 5.0, hi = 5.001, x = 5.0005, mu = 0.0, sd = 1.0),
  list(name = "[10.0, 10.001]", lo = 10.0, hi = 10.001, x = 10.0005, mu = 0.0, sd = 1.0),
  list(name = "[20.0, 20.001]", lo = 20.0, hi = 20.001, x = 20.0005, mu = 0.0, sd = 1.0)
)
for (cs in narrow_cases) {
  th <- torch::torch_tensor(c(cs$mu, log(cs$sd)), dtype = dt, requires_grad = TRUE)
  vt <- td_norm_trunc(cs$x, th[1L], torch::torch_exp(th[2L]), lo = cs$lo, hi = cs$hi)
  g1t <- torch::autograd_grad(vt, th, create_graph = TRUE)[[1L]]
  h1 <- as.numeric(torch::autograd_grad(g1t[1L], th, retain_graph = TRUE)[[1L]])
  h2 <- as.numeric(torch::autograd_grad(g1t[2L], th)[[1L]])
  H_ag <- rbind(h1, h2)
  g_ag <- as.numeric(g1t)
  v_ag <- as.numeric(vt)

  ref <- trunc_norm_exact_derivs(cs$x, cs$mu, cs$sd, cs$lo, cs$hi)
  rel_v <- abs(v_ag - ref$val) / abs(ref$val)
  rel_g <- max(abs(g_ag - ref$g) / pmax(abs(ref$g), 1e-12))
  rel_H <- max(abs(H_ag - ref$H) / pmax(abs(ref$H), 1e-12))
  cat(sprintf(
    "%-15s | val=% .12e (rel=%.3e) | g_rel=%.3e | H_rel=%.3e | finite=%s\n",
    cs$name, v_ag, rel_v, rel_g, rel_H,
    all(is.finite(c(v_ag, g_ag, H_ag)))
  ))
  cat(sprintf("   g_ag = (% .8e, % .8e) | g_ref = (% .8e, % .8e)\n", g_ag[1], g_ag[2], ref$g[1], ref$g[2]))
  cat(sprintf("   H_ag = [% .6e, % .6e; % .6e, % .6e]\n", H_ag[1,1], H_ag[1,2], H_ag[2,1], H_ag[2,2]))
  cat(sprintf("   H_ref= [% .6e, % .6e; % .6e, % .6e]\n", ref$H[1,1], ref$H[1,2], ref$H[2,1], ref$H[2,2]))
}

# 退化回一般常態：lo = -Inf, hi = Inf
x_vec <- c(-2.3, 0.0, 1.7, 4.2)
mu0 <- 0.35
sd0 <- 1.4
th <- torch::torch_tensor(c(mu0, log(sd0)), dtype = dt, requires_grad = TRUE)
vt <- td_norm_trunc(x_vec, th[1L], torch::torch_exp(th[2L]), lo = -Inf, hi = Inf)$sum()
g1t <- torch::autograd_grad(vt, th, create_graph = TRUE)[[1L]]
h1 <- as.numeric(torch::autograd_grad(g1t[1L], th, retain_graph = TRUE)[[1L]])
h2 <- as.numeric(torch::autograd_grad(g1t[2L], th)[[1L]])
H_ag <- rbind(h1, h2)
g_ag <- as.numeric(g1t)
v_ag <- as.numeric(vt)

# 一般常態精確解析導數（參數 mu, log_sd）
z_vec <- (x_vec - mu0) / sd0
ref_v <- sum(stats::dnorm(x_vec, mu0, sd0, log = TRUE))
ref_g <- c(sum(z_vec) / sd0, sum(z_vec^2 - 1))
ref_H <- matrix(c(
  -length(x_vec) / sd0^2, -2 * sum(z_vec) / sd0,
  -2 * sum(z_vec) / sd0, -2 * sum(z_vec^2)
), 2, 2)
cat(sprintf(
  "[-Inf, +Inf]    | val_rel=%.3e | g_rel=%.3e | H_rel=%.3e | finite=%s\n\n",
  abs(v_ag - ref_v) / abs(ref_v),
  max(abs(g_ag - ref_g) / abs(ref_g)),
  max(abs(H_ag - ref_H) / abs(ref_H)),
  all(is.finite(c(v_ag, g_ag, H_ag)))
))

# ==============================================================================
# 攻擊 4: td_norm_cens 全員右設限、全員左設限、含 NA 觀測列與未設門檻邊界
# ==============================================================================
cat("=== [A-T3a-4] td_norm_cens 設限邊界與 NA 觀測列攻擊 ===\n")

run_cens_case <- function(label, x, lo, hi, status, mu0 = 0.3, sd0 = 1.2) {
  th <- torch::torch_tensor(c(mu0, log(sd0)), dtype = dt, requires_grad = TRUE)
  vt <- td_norm_cens(x, th[1L], torch::torch_exp(th[2L]), lo = lo, hi = hi, status = status)
  v_vec <- as.numeric(vt)
  s_t <- vt$sum()
  g1t <- torch::autograd_grad(s_t, th, create_graph = TRUE)[[1L]]
  h1 <- as.numeric(torch::autograd_grad(g1t[1L], th, retain_graph = TRUE)[[1L]])
  h2 <- as.numeric(torch::autograd_grad(g1t[2L], th)[[1L]])
  g_ag <- as.numeric(g1t)
  H_ag <- rbind(h1, h2)
  cat(sprintf(
    "%-36s | val_fin=%s | g_fin=%s | H_fin=%s | sum=% .8e | g=(% .5e, % .5e)\n",
    label,
    all(is.finite(v_vec)), all(is.finite(g_ag)), all(is.finite(H_ag)),
    as.numeric(s_t), g_ag[1], g_ag[2]
  ))
  invisible(list(v = v_vec, g = g_ag, H = H_ag))
}

# (4a) 全員右設限（門檻在 x）
r1 <- run_cens_case("all_right (thresh in x)", c(1.0, 2.5, 5.0, 15.0), -Inf, Inf, rep(1L, 4L))
ref_r1 <- stats::pnorm((c(1.0, 2.5, 5.0, 15.0) - 0.3) / 1.2, lower.tail = FALSE, log.p = TRUE)
cat(sprintf("   -> max_rel vs stats::pnorm = %.3e\n", max(abs(r1$v - ref_r1) / abs(ref_r1))))

# (4b) 全員右設限（x 全 NA，門檻在 lo）
r2 <- run_cens_case("all_right (x=NA, thresh in lo)", rep(NA_real_, 4L), c(1.0, 2.5, 5.0, 15.0), Inf, rep(1L, 4L))
cat(sprintf("   -> max_rel vs stats::pnorm = %.3e\n", max(abs(r2$v - ref_r1) / abs(ref_r1))))

# (4c) 全員左設限（門檻在 x）
l1 <- run_cens_case("all_left (thresh in x)", c(-1.0, -2.5, -5.0, -15.0), -Inf, Inf, rep(-1L, 4L))
ref_l1 <- stats::pnorm((c(-1.0, -2.5, -5.0, -15.0) - 0.3) / 1.2, log.p = TRUE)
cat(sprintf("   -> max_rel vs stats::pnorm = %.3e\n", max(abs(l1$v - ref_l1) / abs(ref_l1))))

# (4d) 全員左設限（x 全 NA，門檻在 hi）
l2 <- run_cens_case("all_left (x=NA, thresh in hi)", rep(NA_real_, 4L), -Inf, c(-1.0, -2.5, -5.0, -15.0), rep(-1L, 4L))
cat(sprintf("   -> max_rel vs stats::pnorm = %.3e\n", max(abs(l2$v - ref_l1) / abs(ref_l1))))

# (4e) 觀測列 (status = 0) 含 NA 攻擊！
obs_na <- run_cens_case("obs_row_NA (status=0 has NA!)", c(0.5, NA_real_, NA_real_), c(-Inf, -Inf, 1.5), c(Inf, Inf, Inf), c(0L, 0L, 1L))
cat(sprintf("   -> per-row val = [%s]\n", paste(format(obs_na$v, digits = 6), collapse = ", ")))

# (4f) 右設限 x = NA 但 lo = -Inf（未提供門檻）與左設限 x = NA 但 hi = +Inf
r_unb <- run_cens_case("right_cens x=NA & lo=-Inf", c(0.5, NA_real_), c(-Inf, -Inf), c(Inf, Inf), c(0L, 1L))
l_unb <- run_cens_case("left_cens  x=NA & hi=+Inf", c(0.5, NA_real_), c(-Inf, -Inf), c(Inf, Inf), c(0L, -1L))
cat("\n")

# ==============================================================================
# 攻擊 5: td_mnorm_rows 高相關 rho = 0.999 (及 0.99999) 與非方陣／批次邊界
# ==============================================================================
cat("=== [A-T3a-5] td_mnorm_rows 高相關與非方陣／批次邊界 ===\n")

for (rho in c(0.999, 0.99999)) {
  for (m_dim in c(2L, 5L)) {
    set.seed(2026 + m_dim)
    Sigma <- matrix(rho, m_dim, m_dim)
    diag(Sigma) <- 1.0
    L <- t(chol(Sigma))
    r_cnt <- 4L
    x_mat <- matrix(stats::rnorm(r_cnt * m_dim), r_cnt, m_dim)
    mu_vec <- seq(-0.4, 0.4, length.out = m_dim)

    out <- td_mnorm_rows(x_mat, mu_vec, L)
    ref_rtmb <- vapply(seq_len(r_cnt), function(i) as.numeric(RTMB::dmvnorm(x_mat[i, ], mu_vec, Sigma, log = TRUE)), numeric(1))
    rel_rtmb <- max(abs(as.numeric(out) - ref_rtmb) / pmax(abs(ref_rtmb), 1e-12))

    rel_mvtnorm <- NA_real_
    if (requireNamespace("mvtnorm", quietly = TRUE)) {
      ref_mvt <- mvtnorm::dmvnorm(x_mat, mean = mu_vec, sigma = Sigma, log = TRUE)
      rel_mvtnorm <- max(abs(as.numeric(out) - ref_mvt) / pmax(abs(ref_mvt), 1e-12))
    }

    # 一階與二階導數檢驗（對 mu）
    mu_t <- torch::torch_tensor(mu_vec, dtype = dt, requires_grad = TRUE)
    val_t <- td_mnorm_rows(x_mat, mu_t, L)$sum()
    g1_t <- torch::autograd_grad(val_t, mu_t, create_graph = TRUE)[[1L]]
    H_ag <- matrix(0, m_dim, m_dim)
    for (j in seq_len(m_dim)) {
      H_ag[j, ] <- as.numeric(torch::autograd_grad(g1_t[j], mu_t, retain_graph = TRUE)[[1L]])
    }
    # 對 mu 的精確解析梯度與 Hessian：
    # g = Sigma^{-1} sum_i (x_i - mu), H = -R * Sigma^{-1}
    Sinv <- solve(Sigma)
    ref_g <- as.numeric(Sinv %*% colSums(sweep(x_mat, 2L, mu_vec, "-")))
    ref_H <- -r_cnt * Sinv
    rel_g <- max(abs(as.numeric(g1_t) - ref_g) / pmax(abs(ref_g), 1e-12))
    rel_H <- max(abs(H_ag - ref_H) / pmax(abs(ref_H), 1e-12))

    cat(sprintf(
      "rho=%.5f m=%d (cond=%.1e) | rel_RTMB=%.3e | rel_mvtnorm=%s | g_rel=%.3e | H_rel=%.3e\n",
      rho, m_dim, kappa(Sigma), rel_rtmb,
      if (is.na(rel_mvtnorm)) "NA" else sprintf("%.3e", rel_mvtnorm),
      rel_g, rel_H
    ))
  }
}

# 非方陣與維度不匹配錯誤檢驗
cat("\n--- 非方陣與維度不匹配 ---\n")
err_cases <- list(
  list(name = "non-square 3x2 L", fn = function() td_mnorm_rows(matrix(0, 2, 2), c(0, 0), matrix(1, 3, 2))),
  list(name = "non-square batched [2,3,2]", fn = function() td_mnorm_rows(matrix(0, 2, 2), c(0, 0), array(1, c(2, 3, 2)))),
  list(name = "1D L", fn = function() td_mnorm_rows(c(0, 0), c(0, 0), c(1, 1))),
  list(name = "dim mismatch x=[4,3], L=[2,2]", fn = function() td_mnorm_rows(matrix(0, 4, 3), c(0, 0, 0), diag(2)))
)
for (ec in err_cases) {
  msg <- tryCatch({ ec$fn(); "NO_ERROR" }, error = function(e) conditionMessage(e))
  cat(sprintf("%-32s -> %s\n", ec$name, msg))
}

# 批次邊界檢驗
cat("\n--- 批次邊界與廣播 ---\n")
L2 <- matrix(c(1.2, 0.4, 0.0, 0.9), 2, 2)
S2 <- L2 %*% t(L2)
mu2 <- c(0.2, -0.3)

batch_cases <- list(
  list(
    name = "1D x=[m], mu=[m], L=[m,m]",
    fn = function() td_mnorm_rows(c(0.5, -0.1), mu2, L2),
    ref = as.numeric(RTMB::dmvnorm(c(0.5, -0.1), mu2, S2, log = TRUE)),
    exp_shape = integer(0)
  ),
  list(
    name = "single-row x=[1,m], L=[m,m]",
    fn = function() td_mnorm_rows(matrix(c(0.5, -0.1), 1, 2), mu2, L2),
    ref = as.numeric(RTMB::dmvnorm(c(0.5, -0.1), mu2, S2, log = TRUE)),
    exp_shape = 1L
  ),
  list(
    name = "single-row batched L=[1,m,m]",
    fn = function() td_mnorm_rows(matrix(c(0.5, -0.1), 1, 2), matrix(mu2, 1, 2), array(L2, c(1, 2, 2))),
    ref = as.numeric(RTMB::dmvnorm(c(0.5, -0.1), mu2, S2, log = TRUE)),
    exp_shape = 1L
  ),
  list(
    name = "broadcast L=[1,m,m] to x=[4,m]",
    fn = function() td_mnorm_rows(matrix(c(0.5, -0.1, 1.0, 0.2, -0.4, 0.8, 0.0, 0.0), 4, 2, byrow = TRUE), mu2, array(L2, c(1, 2, 2))),
    ref = apply(matrix(c(0.5, -0.1, 1.0, 0.2, -0.4, 0.8, 0.0, 0.0), 4, 2, byrow = TRUE), 1, function(r) as.numeric(RTMB::dmvnorm(r, mu2, S2, log = TRUE))),
    exp_shape = 4L
  ),
  list(
    name = "3D x=[2,3,m], shared L=[m,m]",
    fn = function() {
      x3 <- array(seq(-1, 1, length.out = 12), dim = c(2, 3, 2))
      td_mnorm_rows(x3, mu2, L2)
    },
    ref = {
      x3 <- array(seq(-1, 1, length.out = 12), dim = c(2, 3, 2))
      out <- matrix(0, 2, 3)
      for (i in 1:2) for (j in 1:3) out[i, j] <- as.numeric(RTMB::dmvnorm(x3[i, j, ], mu2, S2, log = TRUE))
      out
    },
    exp_shape = c(2L, 3L)
  ),
  list(
    name = "reverse broadcast x=[m], mu=[3,m]",
    fn = function() td_mnorm_rows(c(0.5, -0.1), matrix(c(0.2, -0.3, 0.0, 0.1, -0.5, 0.4), 3, 2, byrow = TRUE), L2),
    ref = apply(matrix(c(0.2, -0.3, 0.0, 0.1, -0.5, 0.4), 3, 2, byrow = TRUE), 1, function(m_i) as.numeric(RTMB::dmvnorm(c(0.5, -0.1), m_i, S2, log = TRUE))),
    exp_shape = 3L
  )
)

for (bc in batch_cases) {
  res <- tryCatch({
    o <- bc$fn()
    shp <- as.integer(o$shape)
    val <- as.numeric(as.array(o))
    err <- max(abs(val - as.numeric(bc$ref)) / pmax(abs(as.numeric(bc$ref)), 1e-12))
    sprintf("OK | shape=(%s) [exp=(%s)] | max_rel=%.3e | dtype=%s",
      paste(shp, collapse = ","), paste(bc$exp_shape, collapse = ","), err, as.character(o$dtype))
  }, error = function(e) paste0("ERROR: ", conditionMessage(e)))
  cat(sprintf("%-34s -> %s\n", bc$name, res))
}
