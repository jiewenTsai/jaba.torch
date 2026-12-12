sim_analyse <- function(condition, dat, fixed_objects = NULL) {
  m_cut <- fixed_objects$m_cut
  m_joint <- fixed_objects$m_joint
  etas <- c(0, 0.25, 0.5, 0.75, 1)
  m_names <- c("cut_det", "smi_025", "smi_050", "smi_075", "smi_100")

  out <- list()
  fit_cut <- tryCatch(
    suppressMessages(suppressWarnings(
      jaba(m_cut, dat, method = "bayes", k = 3L, grid = "product",
        control = list(laplace_engine = "torch"))
    )),
    error = function(e) e
  )

  if (inherits(fit_cut, "error")) {
    for (nm in m_names) {
      out[[paste0(nm, "_est")]] <- NA_real_
      out[[paste0(nm, "_sd")]] <- NA_real_
      out[[paste0(nm, "_lo")]] <- NA_real_
      out[[paste0(nm, "_hi")]] <- NA_real_
    }
    for (nm in m_names) out[[paste0(nm, "_ess_ratio")]] <- NA_real_
  } else {
    smi <- jaba_smi(fit_cut, eta = etas)
    for (k_i in seq_along(etas)) {
      nm <- m_names[k_i]
      row_k <- smi$path[smi$path$eta == etas[k_i] & smi$path$par == "beta", ]
      out[[paste0(nm, "_est")]] <- row_k$mean
      out[[paste0(nm, "_sd")]] <- row_k$sd
      out[[paste0(nm, "_lo")]] <- row_k$q025
      out[[paste0(nm, "_hi")]] <- row_k$q975
      # 2026-12-13：逐 η 存 ESS（舊版只存 η = 1，lab-log 曾誤讀成沿 η 的下降）
      out[[paste0(nm, "_ess_ratio")]] <- smi$ess_ratio[k_i]
    }
  }

  fit_joint <- tryCatch(
    suppressMessages(suppressWarnings(
      jaba(m_joint, dat, method = "bayes", k = 3L, grid = "sparse",
        control = list(laplace_engine = "torch"))
    )),
    error = function(e) e
  )
  if (inherits(fit_joint, "error")) {
    out[["joint_elgm_est"]] <- NA_real_
    out[["joint_elgm_sd"]] <- NA_real_
    out[["joint_elgm_lo"]] <- NA_real_
    out[["joint_elgm_hi"]] <- NA_real_
  } else {
    rj <- fit_joint$summary[fit_joint$summary$par == "beta", ]
    out[["joint_elgm_est"]] <- rj$mean
    out[["joint_elgm_sd"]] <- rj$sd
    out[["joint_elgm_lo"]] <- rj$q025
    out[["joint_elgm_hi"]] <- rj$q975
  }

  unlist(out)
}
