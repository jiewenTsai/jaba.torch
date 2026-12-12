sim_summarise <- function(condition, results, fixed_objects = NULL) {
  beta_true <- fixed_objects$beta_true
  methods <- c("cut_det", "smi_025", "smi_050", "smi_075", "smi_100", "joint_elgm")
  out <- list()
  for (m in methods) {
    est <- results[[paste0(m, "_est")]]
    lo <- results[[paste0(m, "_lo")]]
    hi <- results[[paste0(m, "_hi")]]
    ok <- is.finite(est) & is.finite(lo) & is.finite(hi)
    n_ok <- sum(ok)
    if (n_ok < 2L) {
      out[[paste0(m, "_bias")]] <- NA_real_
      out[[paste0(m, "_bias_mcse")]] <- NA_real_
      out[[paste0(m, "_empse")]] <- NA_real_
      out[[paste0(m, "_empse_mcse")]] <- NA_real_
      out[[paste0(m, "_rmse")]] <- NA_real_
      out[[paste0(m, "_rmse_mcse")]] <- NA_real_
      out[[paste0(m, "_cov")]] <- NA_real_
      out[[paste0(m, "_cov_mcse")]] <- NA_real_
      out[[paste0(m, "_n_ok")]] <- n_ok
      next
    }
    e_ok <- est[ok]
    err <- e_ok - beta_true
    bias <- mean(err)
    empse <- stats::sd(e_ok)
    mse <- mean(err^2)
    rmse <- sqrt(mse)
    cov <- mean(lo[ok] <= beta_true & beta_true <= hi[ok])
    out[[paste0(m, "_bias")]] <- bias
    out[[paste0(m, "_bias_mcse")]] <- empse / sqrt(n_ok)
    out[[paste0(m, "_empse")]] <- empse
    out[[paste0(m, "_empse_mcse")]] <- empse / sqrt(2 * (n_ok - 1))
    out[[paste0(m, "_rmse")]] <- rmse
    out[[paste0(m, "_rmse_mcse")]] <- stats::sd(err^2) / (2 * rmse * sqrt(n_ok))
    out[[paste0(m, "_cov")]] <- cov
    out[[paste0(m, "_cov_mcse")]] <- sqrt(cov * (1 - cov) / n_ok)
    out[[paste0(m, "_n_ok")]] <- n_ok
  }
  for (m in c("cut_det", "smi_025", "smi_050", "smi_075", "smi_100")) {
    col <- paste0(m, "_ess_ratio")
    if (col %in% names(results)) out[[paste0(col, "_mean")]] <- mean(results[[col]], na.rm = TRUE)
  }
  unlist(out)
}
