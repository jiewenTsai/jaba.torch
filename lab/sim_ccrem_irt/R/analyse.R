# CCREM 交叉隨機效果 IRT 模擬研究：四種方法估計與純數字指標萃取
# 規則：
#   - Analyse 只回傳平坦命名數值向量，不回傳任何 fit 物件或原始資料
#   - 失敗保留 NA（配合 SimDesign control = list(allow_na = TRUE)）
#   - 內層執行緒鎖定為 1（torch / TMB / OpenMP）避免平行超額訂用

extract_orig_outer <- function(est_unc, se_unc, is_log) {
  est <- ifelse(is_log, exp(est_unc), est_unc)
  se <- ifelse(is_log, est * se_unc, se_unc)
  z975 <- stats::qnorm(0.975)
  lo <- ifelse(is_log, exp(est_unc - z975 * se_unc), est_unc - z975 * se_unc)
  hi <- ifelse(is_log, exp(est_unc + z975 * se_unc), est_unc + z975 * se_unc)
  list(est = est, se = se, lo = lo, hi = hi)
}

compute_icc_pair <- function(sp, si) {
  denom <- sp^2 + si^2 + (pi^2) / 3
  c(icc_p = (sp^2) / denom, icc_i = (si^2) / denom)
}

na_method_block <- function(prefix, with_ranef = FALSE, with_elgm = FALSE, with_hmc = FALSE) {
  base_nms <- c(
    "conv", "sec", "nll",
    "mu_est", "mu_se", "mu_lo", "mu_hi",
    "sp_est", "sp_se", "sp_lo", "sp_hi",
    "si_est", "si_se", "si_lo", "si_hi",
    "iccp_est", "icci_est"
  )
  if (with_ranef) {
    base_nms <- c(
      base_nms,
      "up_mode_rmse", "up_tmc_rmse", "up_mode_cor", "up_tmc_cor", "up_cov95",
      "ui_mode_rmse", "ui_tmc_rmse", "ui_mode_cor", "ui_tmc_cor", "ui_cov95"
    )
  }
  if (with_elgm) {
    base_nms <- c(base_nms, "elgm_nodes", "elgm_wcancel")
  }
  if (with_hmc) {
    base_nms <- c(base_nms, "max_rhat", "min_ess", "n_div")
  }
  out <- rep(NA_real_, length(base_nms))
  names(out) <- paste0(prefix, "_", base_nms)
  out[[paste0(prefix, "_conv")]] <- 0
  out
}

fit_torch_map_block <- function(model, dat, truth) {
  out <- na_method_block("tmap", with_ranef = TRUE)
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    suppressWarnings(suppressMessages(jaba.torch::jaba_fit(model, dat, method = "map"))),
    error = function(e) NULL
  )
  out[["tmap_sec"]] <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) return(out)

  sm <- fit$summary
  idx_mu <- match("mu", sm$par)
  idx_sp <- match("sigma_p", sm$par)
  idx_si <- match("sigma_i", sm$par)
  if (anyNA(c(idx_mu, idx_sp, idx_si))) return(out)

  est_u <- c(sm$mean[idx_mu], sm$mean[idx_sp], sm$mean[idx_si])
  se_u <- c(sm$sd[idx_mu], sm$sd[idx_sp], sm$sd[idx_si])
  ok <- identical(as.integer(fit$convergence), 0L) && all(is.finite(est_u)) && all(is.finite(se_u)) && all(se_u > 0)
  if (!ok) return(out)

  orig <- extract_orig_outer(est_u, se_u, is_log = c(FALSE, TRUE, TRUE))
  iccs <- compute_icc_pair(orig$est[2L], orig$est[3L])

  out[["tmap_conv"]] <- 1
  out[["tmap_nll"]] <- as.numeric(fit$nll)
  out[["tmap_mu_est"]] <- orig$est[1L]
  out[["tmap_mu_se"]] <- orig$se[1L]
  out[["tmap_mu_lo"]] <- orig$lo[1L]
  out[["tmap_mu_hi"]] <- orig$hi[1L]
  out[["tmap_sp_est"]] <- orig$est[2L]
  out[["tmap_sp_se"]] <- orig$se[2L]
  out[["tmap_sp_lo"]] <- orig$lo[2L]
  out[["tmap_sp_hi"]] <- orig$hi[2L]
  out[["tmap_si_est"]] <- orig$est[3L]
  out[["tmap_si_se"]] <- orig$se[3L]
  out[["tmap_si_lo"]] <- orig$lo[3L]
  out[["tmap_si_hi"]] <- orig$hi[3L]
  out[["tmap_iccp_est"]] <- iccs[["icc_p"]]
  out[["tmap_icci_est"]] <- iccs[["icc_i"]]

  re <- tryCatch(jaba.torch::jaba_ranef(fit), error = function(e) NULL)
  if (!is.null(re)) {
    re_p <- re[re$factor == "u_p", , drop = FALSE]
    re_i <- re[re$factor == "u_i", , drop = FALSE]
    if (nrow(re_p) == length(truth$u_p) && nrow(re_i) == length(truth$u_i)) {
      out[["tmap_up_mode_rmse"]] <- sqrt(mean((re_p$mode - truth$u_p)^2))
      out[["tmap_up_tmc_rmse"]] <- sqrt(mean((re_p$mean - truth$u_p)^2))
      out[["tmap_up_mode_cor"]] <- stats::cor(re_p$mode, truth$u_p)
      out[["tmap_up_tmc_cor"]] <- stats::cor(re_p$mean, truth$u_p)
      out[["tmap_up_cov95"]] <- mean(re_p$q025 <= truth$u_p & truth$u_p <= re_p$q975)

      out[["tmap_ui_mode_rmse"]] <- sqrt(mean((re_i$mode - truth$u_i)^2))
      out[["tmap_ui_tmc_rmse"]] <- sqrt(mean((re_i$mean - truth$u_i)^2))
      out[["tmap_ui_mode_cor"]] <- stats::cor(re_i$mode, truth$u_i)
      out[["tmap_ui_tmc_cor"]] <- stats::cor(re_i$mean, truth$u_i)
      out[["tmap_ui_cov95"]] <- mean(re_i$q025 <= truth$u_i & truth$u_i <= re_i$q975)
    }
  }
  out
}

fit_torch_elgm_block <- function(model, dat) {
  out <- na_method_block("telgm", with_elgm = TRUE)
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    suppressWarnings(suppressMessages(jaba.torch::jaba_fit(model, dat, method = "elgm"))),
    error = function(e) NULL
  )
  out[["telgm_sec"]] <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) return(out)

  sm <- fit$summary
  so <- fit$summary_orig
  idx_mu <- match("mu", sm$par)
  idx_sp <- if (!is.null(so)) match("sigma_p", so$par) else NA_integer_
  idx_si <- if (!is.null(so)) match("sigma_i", so$par) else NA_integer_
  if (anyNA(c(idx_mu, idx_sp, idx_si))) return(out)

  vals <- c(
    sm$mean[idx_mu], sm$sd[idx_mu], sm$q025[idx_mu], sm$q975[idx_mu],
    so$mean[idx_sp], so$sd[idx_sp], so$q025[idx_sp], so$q975[idx_sp],
    so$mean[idx_si], so$sd[idx_si], so$q025[idx_si], so$q975[idx_si]
  )
  ok <- identical(as.integer(fit$convergence), 0L) && all(is.finite(vals)) && all(vals[c(2L, 6L, 10L)] > 0)
  if (!ok) return(out)

  iccs <- compute_icc_pair(vals[5L], vals[9L])
  out[["telgm_conv"]] <- 1
  out[["telgm_nll"]] <- as.numeric(fit$nll)
  out[["telgm_mu_est"]] <- vals[1L]
  out[["telgm_mu_se"]] <- vals[2L]
  out[["telgm_mu_lo"]] <- vals[3L]
  out[["telgm_mu_hi"]] <- vals[4L]
  out[["telgm_sp_est"]] <- vals[5L]
  out[["telgm_sp_se"]] <- vals[6L]
  out[["telgm_sp_lo"]] <- vals[7L]
  out[["telgm_sp_hi"]] <- vals[8L]
  out[["telgm_si_est"]] <- vals[9L]
  out[["telgm_si_se"]] <- vals[10L]
  out[["telgm_si_lo"]] <- vals[11L]
  out[["telgm_si_hi"]] <- vals[12L]
  out[["telgm_iccp_est"]] <- iccs[["icc_p"]]
  out[["telgm_icci_est"]] <- iccs[["icc_i"]]
  out[["telgm_elgm_nodes"]] <- as.numeric(fit$elgm_diag$n_nodes %||% NA_real_)
  out[["telgm_elgm_wcancel"]] <- as.numeric(fit$elgm_diag$weight_cancel %||% NA_real_)
  out
}

fit_rtmb_map_block <- function(model, dat) {
  out <- na_method_block("rmap")
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    suppressWarnings(suppressMessages(jaba::jaba(model, dat, bayes = TRUE, method = "ml"))),
    error = function(e) NULL
  )
  out[["rmap_sec"]] <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) return(out)

  # 明確呼叫 jaba 的原尺度摘要（避開與 jaba.torch 同載入時的 S3 覆蓋）
  so <- tryCatch(
    jaba:::summary.jaba_fit(fit, scale = "original"),
    error = function(e) NULL
  )
  if (is.null(so)) return(out)
  idx_mu <- match("mu", so$par)
  idx_sp <- match("sigma_p", so$par)
  idx_si <- match("sigma_i", so$par)
  if (anyNA(c(idx_mu, idx_sp, idx_si))) return(out)

  vals <- c(
    so$est[idx_mu], so$se[idx_mu], so$lower[idx_mu], so$upper[idx_mu],
    so$est[idx_sp], so$se[idx_sp], so$lower[idx_sp], so$upper[idx_sp],
    so$est[idx_si], so$se[idx_si], so$lower[idx_si], so$upper[idx_si]
  )
  ok <- identical(as.integer(fit$opt$convergence), 0L) && all(is.finite(vals)) && all(vals[c(2L, 6L, 10L)] > 0)
  if (!ok) return(out)

  iccs <- compute_icc_pair(vals[5L], vals[9L])
  out[["rmap_conv"]] <- 1
  out[["rmap_nll"]] <- as.numeric(fit$nll)
  out[["rmap_mu_est"]] <- vals[1L]
  out[["rmap_mu_se"]] <- vals[2L]
  out[["rmap_mu_lo"]] <- vals[3L]
  out[["rmap_mu_hi"]] <- vals[4L]
  out[["rmap_sp_est"]] <- vals[5L]
  out[["rmap_sp_se"]] <- vals[6L]
  out[["rmap_sp_lo"]] <- vals[7L]
  out[["rmap_sp_hi"]] <- vals[8L]
  out[["rmap_si_est"]] <- vals[9L]
  out[["rmap_si_se"]] <- vals[10L]
  out[["rmap_si_lo"]] <- vals[11L]
  out[["rmap_si_hi"]] <- vals[12L]
  out[["rmap_iccp_est"]] <- iccs[["icc_p"]]
  out[["rmap_icci_est"]] <- iccs[["icc_i"]]
  out
}

fit_tmbstan_hmc_block <- function(model, dat, fixed_objects) {
  out <- na_method_block("hmc", with_hmc = TRUE)
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    suppressWarnings(suppressMessages(
      jaba::jaba(
        model,
        dat,
        method = "stan",
        chains = fixed_objects$hmc_chains,
        iter = fixed_objects$hmc_iter,
        warmup = fixed_objects$hmc_warmup,
        cores = 1L,
        refresh = 0L,
        control = list(adapt_delta = 0.9)
      )
    )),
    error = function(e) NULL
  )
  out[["hmc_sec"]] <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) return(out)

  sm <- fit$summary
  so <- fit$summary_orig
  idx_mu <- match("mu", sm$par)
  idx_sp <- if (!is.null(so)) match("sigma_p", so$par) else NA_integer_
  idx_si <- if (!is.null(so)) match("sigma_i", so$par) else NA_integer_
  if (anyNA(c(idx_mu, idx_sp, idx_si))) return(out)

  max_rhat <- max(sm$rhat, na.rm = TRUE)
  min_ess <- min(sm$ess, na.rm = TRUE)
  n_div <- tryCatch({
    sp_list <- rstan::get_sampler_params(fit$stanfit, inc_warmup = FALSE)
    sum(vapply(sp_list, \(m) sum(m[, "divergent__"]), numeric(1)))
  }, error = function(e) NA_real_)

  out[["hmc_max_rhat"]] <- max_rhat
  out[["hmc_min_ess"]] <- min_ess
  out[["hmc_n_div"]] <- n_div

  conv_ok <- is.finite(max_rhat) && max_rhat <= 1.01 && is.finite(n_div) && n_div == 0
  vals <- c(
    sm$mean[idx_mu], sm$sd[idx_mu], sm$q025[idx_mu], sm$q975[idx_mu],
    so$mean[idx_sp], so$sd[idx_sp], so$q025[idx_sp], so$q975[idx_sp],
    so$mean[idx_si], so$sd[idx_si], so$q025[idx_si], so$q975[idx_si]
  )
  if (!conv_ok || !all(is.finite(vals))) return(out)

  iccs <- compute_icc_pair(vals[5L], vals[9L])
  out[["hmc_conv"]] <- 1
  out[["hmc_mu_est"]] <- vals[1L]
  out[["hmc_mu_se"]] <- vals[2L]
  out[["hmc_mu_lo"]] <- vals[3L]
  out[["hmc_mu_hi"]] <- vals[4L]
  out[["hmc_sp_est"]] <- vals[5L]
  out[["hmc_sp_se"]] <- vals[6L]
  out[["hmc_sp_lo"]] <- vals[7L]
  out[["hmc_sp_hi"]] <- vals[8L]
  out[["hmc_si_est"]] <- vals[9L]
  out[["hmc_si_se"]] <- vals[10L]
  out[["hmc_si_lo"]] <- vals[11L]
  out[["hmc_si_hi"]] <- vals[12L]
  out[["hmc_iccp_est"]] <- iccs[["icc_p"]]
  out[["hmc_icci_est"]] <- iccs[["icc_i"]]
  out
}

Analyse <- function(condition, dat, fixed_objects) {
  # 內層鎖定單執行緒（防止平行 worker 超額訂用）
  if (requireNamespace("TMB", quietly = TRUE)) {
    try(TMB::openmp(n = 1L), silent = TRUE)
  }

  model <- fixed_objects$model
  obs_dat <- dat$data
  truth <- dat$truth

  res_tmap <- fit_torch_map_block(model = model, dat = obs_dat, truth = truth)
  res_telgm <- fit_torch_elgm_block(model = model, dat = obs_dat)
  res_rmap <- fit_rtmb_map_block(model = model, dat = obs_dat)

  do_hmc <- isTRUE(fixed_objects$run_hmc) && as.integer(condition$P) <= fixed_objects$hmc_max_P
  res_hmc <- if (do_hmc) {
    fit_tmbstan_hmc_block(model = model, dat = obs_dat, fixed_objects = fixed_objects)
  } else {
    na_method_block("hmc", with_hmc = TRUE)
  }

  # 跨後端配對差異（torch_map vs rtmb_map）
  diff_nll <- abs(res_tmap[["tmap_nll"]] - res_rmap[["rmap_nll"]])
  diff_par <- max(abs(c(
    res_tmap[["tmap_mu_est"]] - res_rmap[["rmap_mu_est"]],
    res_tmap[["tmap_sp_est"]] - res_rmap[["rmap_sp_est"]],
    res_tmap[["tmap_si_est"]] - res_rmap[["rmap_si_est"]]
  )))

  c(
    res_tmap,
    res_telgm,
    res_rmap,
    res_hmc,
    cross_diff_nll = diff_nll,
    cross_diff_par = diff_par
  )
}
