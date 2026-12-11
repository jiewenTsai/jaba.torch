# CCREM 交叉隨機效果 IRT 模擬研究：彙整表現指標與 Monte Carlo SE
# 公式依據：Morris, White & Crowther (2019), Table 6

mcse_bias <- function(est) {
  n <- length(est)
  if (n < 2L) return(NA_real_)
  sqrt(stats::var(est) / n)
}

mcse_empse <- function(est) {
  n <- length(est)
  if (n < 2L) return(NA_real_)
  stats::sd(est) / sqrt(2 * (n - 1))
}

mcse_modse <- function(se_vec) {
  n <- length(se_vec)
  if (n < 2L) return(NA_real_)
  se2 <- se_vec^2
  modse <- sqrt(mean(se2))
  if (!is.finite(modse) || modse <= 0) return(NA_real_)
  sqrt(stats::var(se2) / (4 * n * modse^2))
}

mcse_rmse <- function(est, truth) {
  n <- length(est)
  if (n < 2L) return(NA_real_)
  sq <- (est - truth)^2
  mse <- mean(sq)
  if (!is.finite(mse) || mse <= 0) return(NA_real_)
  mcse_mse <- stats::sd(sq) / sqrt(n)
  mcse_mse / (2 * sqrt(mse))
}

mcse_proportion <- function(prop, n) {
  if (n < 1L || !is.finite(prop)) return(NA_real_)
  sqrt(prop * (1 - prop) / n)
}

summarise_one_par <- function(df, prefix, par_tag, truth_val, has_ci = TRUE) {
  est_col <- paste0(prefix, "_", par_tag, "_est")
  conv_col <- paste0(prefix, "_conv")
  ok <- !is.na(df[[conv_col]]) & df[[conv_col]] == 1 & is.finite(df[[est_col]])
  est <- df[[est_col]][ok]
  n_val <- length(est)

  out_names <- c(
    "n_valid", "bias", "mcse_bias", "rel_bias",
    "empse", "mcse_empse", "rmse", "mcse_rmse"
  )
  if (has_ci) {
    out_names <- c(
      out_names,
      "modse", "mcse_modse", "cov95", "mcse_cov95", "becov95"
    )
  }
  res <- stats::setNames(rep(NA_real_, length(out_names)), paste0(prefix, "_", par_tag, "_", out_names))
  res[[paste0(prefix, "_", par_tag, "_n_valid")]] <- n_val
  if (n_val < 1L) return(res)

  m_est <- mean(est)
  b_val <- m_est - truth_val
  res[[paste0(prefix, "_", par_tag, "_bias")]] <- b_val
  res[[paste0(prefix, "_", par_tag, "_mcse_bias")]] <- mcse_bias(est)
  res[[paste0(prefix, "_", par_tag, "_rel_bias")]] <- 100 * b_val / abs(truth_val)
  res[[paste0(prefix, "_", par_tag, "_empse")]] <- if (n_val >= 2L) stats::sd(est) else NA_real_
  res[[paste0(prefix, "_", par_tag, "_mcse_empse")]] <- mcse_empse(est)
  res[[paste0(prefix, "_", par_tag, "_rmse")]] <- sqrt(mean((est - truth_val)^2))
  res[[paste0(prefix, "_", par_tag, "_mcse_rmse")]] <- mcse_rmse(est, truth_val)

  if (has_ci) {
    se_vec <- df[[paste0(prefix, "_", par_tag, "_se")]][ok]
    lo_vec <- df[[paste0(prefix, "_", par_tag, "_lo")]][ok]
    hi_vec <- df[[paste0(prefix, "_", par_tag, "_hi")]][ok]
    cov_v <- mean(lo_vec <= truth_val & truth_val <= hi_vec)
    becov_v <- mean(lo_vec <= m_est & m_est <= hi_vec)
    res[[paste0(prefix, "_", par_tag, "_modse")]] <- sqrt(mean(se_vec^2))
    res[[paste0(prefix, "_", par_tag, "_mcse_modse")]] <- mcse_modse(se_vec)
    res[[paste0(prefix, "_", par_tag, "_cov95")]] <- cov_v
    res[[paste0(prefix, "_", par_tag, "_mcse_cov95")]] <- mcse_proportion(cov_v, n_val)
    res[[paste0(prefix, "_", par_tag, "_becov95")]] <- becov_v
  }
  res
}

Summarise <- function(condition, results, fixed_objects) {
  df <- as.data.frame(results)
  n_sim <- nrow(df)

  mu_t <- fixed_objects$mu_true
  sp_t <- fixed_objects$sigma_p_true
  si_t <- as.numeric(condition$sigma_i)
  iccp_t <- (sp_t^2) / (sp_t^2 + si_t^2 + (pi^2) / 3)
  icci_t <- (si_t^2) / (sp_t^2 + si_t^2 + (pi^2) / 3)

  methods <- c("tmap", "telgm", "rmap", "hmc")
  parts <- list()

  for (m in methods) {
    conv_v <- mean(df[[paste0(m, "_conv")]] == 1, na.rm = TRUE)
    sec_v <- mean(df[[paste0(m, "_sec")]], na.rm = TRUE)
    parts[[paste0(m, "_meta")]] <- stats::setNames(
      c(conv_v, mcse_proportion(conv_v, n_sim), sec_v),
      paste0(m, c("_conv_rate", "_mcse_conv", "_sec_mean"))
    )
    parts[[paste0(m, "_mu")]] <- summarise_one_par(df, m, "mu", mu_t, has_ci = TRUE)
    parts[[paste0(m, "_sp")]] <- summarise_one_par(df, m, "sp", sp_t, has_ci = TRUE)
    parts[[paste0(m, "_si")]] <- summarise_one_par(df, m, "si", si_t, has_ci = TRUE)
    parts[[paste0(m, "_iccp")]] <- summarise_one_par(df, m, "iccp", iccp_t, has_ci = FALSE)
    parts[[paste0(m, "_icci")]] <- summarise_one_par(df, m, "icci", icci_t, has_ci = FALSE)
  }

  # 雙側隨機效果（tmap: mode vs 3rd-order TMC mean + Schur 雙側 95% 覆蓋率）
  ok_re <- df$tmap_conv == 1 & is.finite(df$tmap_up_tmc_rmse)
  ranef_cols <- c(
    "tmap_up_mode_rmse", "tmap_up_tmc_rmse", "tmap_up_mode_cor", "tmap_up_tmc_cor", "tmap_up_cov95",
    "tmap_ui_mode_rmse", "tmap_ui_tmc_rmse", "tmap_ui_mode_cor", "tmap_ui_tmc_cor", "tmap_ui_cov95"
  )
  re_means <- vapply(ranef_cols, \(cn) {
    if (any(ok_re)) mean(df[[cn]][ok_re], na.rm = TRUE) else NA_real_
  }, numeric(1))
  names(re_means) <- paste0(ranef_cols, "_mean")
  parts[["ranef"]] <- re_means

  # 跨後端對齊（torch_map vs rtmb_map）
  parts[["cross"]] <- c(
    cross_diff_nll_max = if (any(is.finite(df$cross_diff_nll))) max(df$cross_diff_nll, na.rm = TRUE) else NA_real_,
    cross_diff_par_max = if (any(is.finite(df$cross_diff_par))) max(df$cross_diff_par, na.rm = TRUE) else NA_real_,
    hmc_max_rhat_med = if (any(is.finite(df$hmc_max_rhat))) stats::median(df$hmc_max_rhat, na.rm = TRUE) else NA_real_,
    hmc_min_ess_med = if (any(is.finite(df$hmc_min_ess))) stats::median(df$hmc_min_ess, na.rm = TRUE) else NA_real_,
    hmc_div_total = if (any(is.finite(df$hmc_n_div))) sum(df$hmc_n_div, na.rm = TRUE) else NA_real_
  )

  unlist(unname(parts), use.names = TRUE)
}
