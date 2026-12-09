# Phase 5 (招牌菜 B+C 正式整合)：SMI η ∈ [0, 1] 連續路徑（jaba_smi）
# 對確定性 cut 後驗（cut(mode = "deterministic")）以模組 2 的對數邊際概似 log p2(Y2 | ψ_g) 調溫：
#   log |w_g(η)| = log |w1_g| + η * log_ml_2[g]，維持符號並正規化。

smi_reweight <- function(w1, log_ml_2, eta) {
  if (eta == 0) return(w1 / sum(w1))
  ok <- is.finite(w1) & (abs(w1) > 0) & is.finite(log_ml_2)
  if (sum(ok) < 1L) stop("jaba_smi: no finite nodes available for reweighting", call. = FALSE)
  lw <- log(abs(w1[ok])) + eta * log_ml_2[ok]
  top <- max(lw)
  w_raw <- numeric(length(w1))
  w_raw[ok] <- sign(w1[ok]) * exp(lw - top)
  w_sum <- sum(w_raw)
  if (!is.finite(w_sum) || w_sum == 0) {
    stop("jaba_smi: reweighted weights sum to zero", call. = FALSE)
  }
  w_raw / w_sum
}

#' Trace the Semi-Modular Inference (SMI) path \eqn{\eta \in [0, 1]} without refitting
#'
#' Reweights the Stage-1 deterministic quadrature weights \eqn{w_{1,g}} of a
#' deterministic cut posterior (`cut(mode = "deterministic")` in [jaba_fit()] / [jaba_torch_cut()])
#' by the Stage-2 marginal log-likelihood \eqn{\log p_2(Y_2 \mid \psi_g)} raised to \eqn{\eta},
#' interpolating continuously between the pure Cut posterior (\eqn{\eta = 0}) and
#' the joint Bayesian posterior (\eqn{\eta = 1}) in zero refits.
#'
#' @param fit A `jaba_torch_cut` or `jaba_cut_bayes` object fitted with deterministic ELGM cut.
#' @param eta Numeric vector of SMI learning rates in `[0, 1]`. Default `c(0, 0.25, 0.5, 0.75, 1)`.
#' @return An object of class `jaba_smi` with `$path`, `$psi_path`, `$weights`, `$ess`, and `$ess_ratio`.
#' @export
jaba_smi <- function(fit, eta = c(0, 0.25, 0.5, 0.75, 1)) {
  is_det_cut <- (inherits(fit, "jaba_torch_cut") || inherits(fit, "jaba_cut_bayes")) &&
    !is.null(fit$modular) &&
    identical(fit$modular$method, "cut_elgm_deterministic")
  if (!is_det_cut) {
    stop("jaba_smi: requires a cut fit estimated with `method = \"elgm\"` and `cut(mode = \"deterministic\")`",
      call. = FALSE)
  }
  if (!is.numeric(eta) || length(eta) < 1L || any(!is.finite(eta)) || any(eta < 0 | eta > 1)) {
    stop("jaba_smi: `eta` must be a numeric vector with values in [0, 1]", call. = FALSE)
  }

  md <- fit$modular
  n_eta <- length(eta)
  n_g <- md$n_nodes
  w_mat <- matrix(0, nrow = n_eta, ncol = n_g)
  ess <- numeric(n_eta)
  ess_ratio <- numeric(n_eta)
  path_list <- vector("list", n_eta)
  psi_list <- vector("list", n_eta)
  psi_names <- colnames(md$psi_draws)

  for (i in seq_len(n_eta)) {
    e <- eta[i]
    w_e <- smi_reweight(md$w1, md$log_ml_2, e)
    w_mat[i, ] <- w_e
    ess_e <- (sum(abs(w_e)))^2 / sum(w_e^2)
    ess_r <- ess_e / n_g
    ess[i] <- ess_e
    ess_ratio[i] <- ess_r

    mix_e <- cut_det_mixture_summary(w_e, md$cond_mean, md$cond_sd, md$par_names)
    path_list[[i]] <- cbind(
      data.frame(eta = e, stringsAsFactors = FALSE),
      mix_e$summary,
      data.frame(ess = ess_e, ess_ratio = ess_r, stringsAsFactors = FALSE)
    )

    psi_m <- as.numeric(colSums(w_e * md$psi_draws))
    psi_s <- sqrt(pmax(as.numeric(colSums(w_e * (md$psi_draws^2))) - psi_m^2, 0))
    psi_list[[i]] <- data.frame(
      eta = e,
      par = psi_names,
      mean = psi_m,
      sd = psi_s,
      stringsAsFactors = FALSE
    )
  }

  out <- list(
    eta = as.numeric(eta),
    path = do.call(rbind, path_list),
    psi_path = do.call(rbind, psi_list),
    weights = w_mat,
    ess = ess,
    ess_ratio = ess_ratio,
    fit = fit
  )
  rownames(out$path) <- NULL
  rownames(out$psi_path) <- NULL
  class(out) <- "jaba_smi"
  out
}

#' @export
print.jaba_smi <- function(x, digits = 4, ...) {
  cat(sprintf("jaba SMI path: %d eta values (%s), %d quadrature nodes\n",
    length(x$eta), paste(format(x$eta, trim = TRUE), collapse = ", "), ncol(x$weights)))
  print(x$path, digits = digits, row.names = FALSE)
  invisible(x)
}
