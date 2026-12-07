# 純 float64 的 torch 對數密度與設限／截斷原語（T3a 核心零件，對齊 audit_Z6 與 distributions.md §2）。
# 慣例：
# - 所有函數回傳 float64（torch_float64()）張量，且支援一階與二階 autograd_grad(..., create_graph = TRUE)。
# - 絕不將 R 純量置於張量運算左側，所有常數一律以 td_scalar() 封裝為 0 維 float64 張量。
# - 所有 torch_where 分支皆採雙重遮罩，確保非作用分支不出現 Inf/NaN 而污染反傳梯度。

td_scalar <- function(val) {
  torch::torch_scalar_tensor(as.numeric(val), dtype = torch::torch_float64())
}

td_as_f64 <- function(x) {
  dt <- torch::torch_float64()
  if (inherits(x, "torch_tensor")) {
    if (x$dtype == dt) x else x$to(dtype = dt)
  } else {
    if (is.integer(x) || is.logical(x)) {
      storage.mode(x) <- "double"
    }
    torch::torch_tensor(x, dtype = dt)$clone()
  }
}

td_as_long <- function(x) {
  dt <- torch::torch_long()
  if (inherits(x, "torch_tensor")) {
    if (x$dtype == dt) x else x$to(dtype = dt)
  } else {
    torch::torch_tensor(as.integer(x), dtype = dt)$clone()
  }
}

# 穩定計算 log(1 - exp(a))（a < 0），依 Mächler (2012) 在 -log(2) 分段並以雙重 where 防 NaN 反傳
td_log1mexp <- function(a) {
  cut <- td_scalar(-log(2))
  mask <- a >= cut
  a_hi <- torch::torch_where(mask, a, cut)
  a_lo <- torch::torch_where(mask, cut, a)
  torch::torch_where(
    mask,
    torch::torch_log(-torch::torch_expm1(a_hi)),
    torch::torch_log1p(-torch::torch_exp(a_lo))
  )
}

# 標準常態對數密度（內部共用核心）
td_norm_core <- function(xv, meanv, sdv) {
  half <- td_scalar(0.5)
  half_log2pi <- td_scalar(0.5 * log(2 * pi))
  z <- (xv - meanv) / sdv
  -(z * z) * half - torch::torch_log(sdv) - half_log2pi
}

# 穩定計算 log(Phi((hi - mean) / sd) - Phi((lo - mean) / sd))，支援 ±Inf 邊界與一／二階 autograd
td_log_ndtr_diff_safe <- function(lo, hi, mean, sd) {
  b <- torch::torch_broadcast_tensors(list(lo, hi, mean, sd))
  lov <- b[[1L]]
  hiv <- b[[2L]]
  meanv <- b[[3L]]
  sdv <- b[[4L]]

  zero <- td_scalar(0)
  one <- td_scalar(1)

  lo_inf <- torch::torch_isneginf(lov)
  hi_inf <- torch::torch_isposinf(hiv)
  both_inf <- lo_inf & hi_inf
  only_hi <- lo_inf & (!hi_inf)
  only_lo <- (!lo_inf) & hi_inf
  both_fin <- (!lo_inf) & (!hi_inf)

  # 在除以 sd 之前先將 ±Inf 換為有限常數，避免反傳對 sd 出現 0 * Inf = NaN
  lov_safe <- torch::torch_where(lo_inf, meanv$detach(), lov)
  hiv_safe <- torch::torch_where(hi_inf, meanv$detach() + one, hiv)

  z_lo <- (lov_safe - meanv) / sdv
  z_hi <- (hiv_safe - meanv) / sdv

  z_lo_only <- torch::torch_where(only_lo, z_lo, zero)
  z_hi_only <- torch::torch_where(only_hi, z_hi, zero)

  # 兩端皆有限時確保非作用位置維持嚴格 a < b（0 < 1）
  a_fin <- torch::torch_where(both_fin, z_lo, zero)
  b_fin <- torch::torch_where(both_fin, z_hi, one)

  # 利用對稱性 Phi(b) - Phi(a) = Phi(-a) - Phi(-b)，當 a + b > 0 時翻轉到左半以避免 log_ndtr 下溢為 0
  flip <- (a_fin + b_fin) > zero
  hi_arg <- torch::torch_where(flip, -a_fin, b_fin)
  lo_arg <- torch::torch_where(flip, -b_fin, a_fin)

  log_hi <- t_log_ndtr(hi_arg)
  log_lo <- t_log_ndtr(lo_arg)
  ll_fin <- log_hi + td_log1mexp(log_lo - log_hi)

  ll_only_hi <- t_log_ndtr(z_hi_only)
  ll_only_lo <- t_log_ndtr(-z_lo_only)

  torch::torch_where(
    both_inf,
    torch::torch_zeros_like(z_lo),
    torch::torch_where(
      only_hi,
      ll_only_hi,
      torch::torch_where(only_lo, ll_only_lo, ll_fin)
    )
  )
}

# ---- 1. 二元 probit：x * log Phi(eta) + (1 - x) * log Phi(-eta) ----

td_bern_probit <- function(x, eta) {
  xv <- td_as_f64(x)
  ev <- td_as_f64(eta)
  one <- td_scalar(1)
  xv * t_log_ndtr(ev) + (one - xv) * t_log_ndtr(-ev)
}

# ---- 2. 二元 cloglog：p = 1 - exp(-exp(eta)) ----

td_bern_cloglog <- function(x, eta) {
  xv <- td_as_f64(x)
  ev <- td_as_f64(eta)
  one <- td_scalar(1)
  half <- td_scalar(0.5)
  inv24 <- td_scalar(1 / 24)
  cut_left <- td_scalar(-9)
  cut_mid <- td_scalar(log(log(2)))

  is_left <- ev < cut_left
  is_right <- ev > cut_mid
  is_mid <- (!is_left) & (!is_right)

  # 左尾 eta < -9：u = exp(eta) < 1.24e-4，展開式 eta - u/2 + u^2/24 之餘項 < 1e-19，無消去誤差
  e_left <- torch::torch_where(is_left, ev, cut_left)
  u_left <- torch::torch_exp(e_left)
  lp_left <- e_left - u_left * half + (u_left * u_left) * inv24

  # 中段 -9 <= eta <= log(log(2))：log(-expm1(-exp(eta)))
  e_mid <- torch::torch_where(is_mid, ev, cut_mid)
  lp_mid <- torch::torch_log(-torch::torch_expm1(-torch::torch_exp(e_mid)))

  # 右尾 eta > log(log(2))：log1p(-exp(-exp(eta)))
  e_right <- torch::torch_where(is_right, ev, cut_mid)
  lp_right <- torch::torch_log1p(-torch::torch_exp(-torch::torch_exp(e_right)))

  log_p <- torch::torch_where(
    is_left,
    lp_left,
    torch::torch_where(is_right, lp_right, lp_mid)
  )
  xv * log_p - (one - xv) * torch::torch_exp(ev)
}

# ---- 3. Poisson log-link：x * log_lambda - exp(log_lambda) - lgamma(x + 1) ----

td_pois_log <- function(x, log_lambda) {
  xv <- td_as_f64(x)
  lv <- td_as_f64(log_lambda)
  one <- td_scalar(1)
  xv * lv - torch::torch_exp(lv) - torch::torch_lgamma(xv + one)
}

# ---- 4. 負二項（log_mu, log_size）：對齊 stats::dnbinom(x, size = exp(log_size), mu = exp(log_mu), log = TRUE) ----

td_nbinom_log <- function(x, log_mu, log_size) {
  xv <- td_as_f64(x)
  lm <- td_as_f64(log_mu)
  ls <- td_as_f64(log_size)
  one <- td_scalar(1)
  zero <- td_scalar(0)
  size <- torch::torch_exp(ls)
  # 以 logaddexp(0, diff) 直接算 -log(1 + exp(diff))，避開 softplus(threshold=20) 截斷與相減消去
  log_p_size <- -torch::torch_logaddexp(zero, lm - ls)
  log_p_mu <- -torch::torch_logaddexp(zero, ls - lm)
  torch::torch_lgamma(xv + size) -
    torch::torch_lgamma(size) -
    torch::torch_lgamma(xv + one) +
    size * log_p_size +
    xv * log_p_mu
}

# ---- 5. 截斷常態：N(mean, sd^2) 截斷於 [lo, hi] ----

td_norm_trunc <- function(x, mean, sd, lo = -Inf, hi = Inf) {
  xv <- td_as_f64(x)
  meanv <- td_as_f64(mean)
  sdv <- td_as_f64(sd)
  lov <- td_as_f64(lo)
  hiv <- td_as_f64(hi)

  b <- torch::torch_broadcast_tensors(list(xv, meanv, sdv, lov, hiv))
  xv <- b[[1L]]
  meanv <- b[[2L]]
  sdv <- b[[3L]]
  lov <- b[[4L]]
  hiv <- b[[5L]]

  ll_base <- td_norm_core(xv, meanv, sdv)
  log_mass <- td_log_ndtr_diff_safe(lov, hiv, meanv, sdv)
  ll <- ll_base - log_mass

  out_of_bounds <- (xv < lov) | (xv > hiv)
  torch::torch_where(out_of_bounds, td_scalar(-Inf), ll)
}

# ---- 6. 左右／區間設限常態：status = 0 觀測、1 右設限、-1 左設限、2 區間設限 ----

td_norm_cens <- function(x, mean, sd, lo = -Inf, hi = Inf, status) {
  xv <- td_as_f64(x)
  meanv <- td_as_f64(mean)
  sdv <- td_as_f64(sd)
  lov <- td_as_f64(lo)
  hiv <- td_as_f64(hi)
  stv <- td_as_long(status)

  st_vals <- as.integer(as.array(stv))
  if (any(is.na(st_vals) | !(st_vals %in% c(-1L, 0L, 1L, 2L)))) {
    stop("jaba.torch: td_norm_cens() `status` must contain only -1, 0, 1, or 2", call. = FALSE)
  }

  b <- torch::torch_broadcast_tensors(list(xv, meanv, sdv, lov, hiv, stv))
  xv <- b[[1L]]
  meanv <- b[[2L]]
  sdv <- b[[3L]]
  lov <- b[[4L]]
  hiv <- b[[5L]]
  stv <- b[[6L]]

  one <- td_scalar(1)
  is_obs <- stv == 0L
  is_right <- stv == 1L
  is_left <- stv == -1L
  is_int <- stv == 2L

  x_fin <- torch::torch_isfinite(xv)
  anchor <- meanv$detach()

  # 各分支在進入除法前各自清理非作用列，容許設限列的 x 含 NA 或 lo/hi 含 ±Inf
  x_obs <- torch::torch_where(is_obs, xv, anchor)

  c_right_raw <- torch::torch_where(x_fin, xv, lov)
  c_right <- torch::torch_where(is_right, c_right_raw, anchor)

  c_left_raw <- torch::torch_where(x_fin, xv, hiv)
  c_left <- torch::torch_where(is_left, c_left_raw, anchor)

  lo_int <- torch::torch_where(is_int, lov, anchor)
  hi_int <- torch::torch_where(is_int, hiv, anchor + one)

  ll_obs <- td_norm_core(x_obs, meanv, sdv)
  ll_right <- t_log_ndtr((meanv - c_right) / sdv)
  ll_left <- t_log_ndtr((c_left - meanv) / sdv)
  ll_int <- td_log_ndtr_diff_safe(lo_int, hi_int, meanv, sdv)

  torch::torch_where(
    is_obs,
    ll_obs,
    torch::torch_where(
      is_right,
      ll_right,
      torch::torch_where(is_left, ll_left, ll_int)
    )
  )
}

# ---- 7. 多變量常態（批次 Cholesky，低三角 L 滿足 Sigma = L %*% t(L)，支援每列 [R, m]）----

td_mnorm_rows <- function(x, mu, sigma_chol) {
  xv <- td_as_f64(x)
  muv <- td_as_f64(mu)
  lv <- td_as_f64(sigma_chol)

  if (lv$ndim < 2L || lv$size(-1L) != lv$size(-2L)) {
    stop("jaba.torch: td_mnorm_rows() `sigma_chol` must be a square (batched) matrix [..., m, m]", call. = FALSE)
  }
  r <- xv - muv
  m <- r$size(-1L)
  if (lv$size(-1L) != m) {
    stop("jaba.torch: td_mnorm_rows() last dimension of `x - mu` must match `sigma_chol`", call. = FALSE)
  }

  half <- td_scalar(0.5)
  c_const <- td_scalar(-0.5 * as.numeric(m) * log(2 * pi))

  if (lv$ndim == 2L && r$ndim == 2L) {
    # 共用 [m, m] Cholesky 與 [R, m] 觀測：單次三角求解 L Z^T = R^T，免展開 [R, m, m]
    z_t <- torch::linalg_solve_triangular(lv, r$transpose(-1L, -2L), upper = FALSE)
    quad <- (z_t * z_t)$sum(dim = -2L)
  } else {
    sol <- torch::linalg_solve_triangular(lv, r$unsqueeze(-1L), upper = FALSE)$squeeze(-1L)
    quad <- (sol * sol)$sum(dim = -1L)
  }

  log_det_half <- torch::torch_diagonal(lv, dim1 = -2L, dim2 = -1L)$log()$sum(dim = -1L)
  c_const - log_det_half - quad * half
}
