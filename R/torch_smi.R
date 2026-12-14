# Phase 5 (招牌菜 B+C 正式整合)：SMI η ∈ [0, 1] 連續路徑（jaba_smi）
#
# 2026-12-13 更正：Carmona & Nicholls (2020, AISTATS) 式 (4)–(6) 的 SMI 把 η 加在模組 2 的
# 概似上、在 θ̃ 的積分裡面：
#   p_smi,η(ψ) ∝ p(ψ) p1(Y1 | ψ) ∫ p2(Y2 | ψ, θ̃)^η p(θ̃) dθ̃。
# 舊版用 [∫ p2(Y2 | ψ, θ) p(θ) dθ]^η，也就是 η * log_ml_2[g]。兩者只在 η = 0、1 相同。
# 現在每個 Stage-1 節點 g 上，對 θ 做一次「η × 概似 + 先驗」的 Laplace，得到
#   log Z_g(η) = log ∫ p2(Y2 | ψ_g, θ)^η p(θ) dθ，
# 再以 log |w_g(η)| = log |w1_g| + log Z_g(η) 重加權。η = 0 時 Z_g = 1（需要 proper prior）。
# 限制：模組 2 若含 Laplace／求積潛在變數，這裡調溫的是「對潛在變數積分後」的概似，
# 不是原文嚴格要求的「潛在變數積分內」的概似；jaba_smi() 會發出警告。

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
#' by \eqn{Z_g(\eta) = \int p_2(Y_2 \mid \psi_g, \theta)^{\eta} p(\theta)\, d\theta}, the
#' tempered Stage-2 evidence of Carmona & Nicholls (2020, eq. 5), computed by one Laplace
#' approximation per node and \eqn{\eta} (warm-started). This interpolates between the Cut
#' posterior (\eqn{\eta = 0}) and the joint posterior (\eqn{\eta = 1}). Module-2 parameters
#' need proper priors. When module 2 has latent variables, \eqn{\eta} tempers their
#' integrated likelihood (a warning is issued).
#'
#' Before 2026-12-13 this function used \eqn{[\int p_2(Y_2 \mid \psi_g, \theta) p(\theta) d\theta]^{\eta}},
#' which agrees with SMI only at \eqn{\eta \in \{0, 1\}}.
#'
#' @param fit A `jaba_torch_cut` or `jaba_cut_bayes` object fitted with deterministic ELGM cut.
#' @param eta Numeric vector of SMI learning rates in `[0, 1]`. Default `c(0, 0.25, 0.5, 0.75, 1)`.
#' @return An object of class `jaba_smi` with `$path`, `$psi_path`, `$weights`, `$log_z`
#'   (\eqn{\log Z_g(\eta)}, one row per \eqn{\eta}), `$ess`, and `$ess_ratio`.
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

  log_z <- smi_log_ml_matrix(md, eta)
  for (i in seq_len(n_eta)) {
    e <- eta[i]
    w_e <- if (e == 0) md$w1 / sum(md$w1) else smi_reweight_logz(md$w1, log_z[i, ])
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
    log_z = log_z,
    ess = ess,
    ess_ratio = ess_ratio,
    fit = fit,
    boundary_reason = paste(attr(log_z, "reasons"), collapse = "; ")
  )
  attr(out$log_z, "reasons") <- NULL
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

# ---- 2026-12-13：照 Carmona & Nicholls (2020) 式 (5) 的調溫 Laplace ----

# 只計算外層參數的 log 先驗（含轉換 Jacobian）的負值，供調溫目標 η f_full + (1 - η) f_prior 使用。
# 只執行先驗列需要的 determ 步驟；任何自由參數沒有先驗列、或先驗是 flat 時視為 improper 並停止。
torch_prior_objective <- function(prog) {
  steps <- prog$meta$steps
  entries <- prog$meta$phi_entries
  free_vars <- names(entries)[vapply(entries, \(e) !identical(e$kind, "fixed_const"), logical(1))]
  prior_idx <- which(vapply(steps, \(sp) identical(sp$type, "stoch") && sp$target %in% free_vars, logical(1)))
  has_prior <- free_vars %in% vapply(steps[prior_idx], `[[`, character(1), "target")
  if (!all(has_prior)) {
    stop(sprintf("jaba_smi: stage-2 parameter(s) without a prior: %s. SMI tempering needs proper priors on module-2 parameters.",
      paste(free_vars[!has_prior], collapse = ", ")), call. = FALSE)
  }
  flat <- vapply(steps[prior_idx], \(sp) sp$dist %in% c("dflat", "dhalfflat"), logical(1))
  if (any(flat)) {
    stop(sprintf("jaba_smi: improper (flat) prior on stage-2 parameter(s): %s. SMI tempering needs proper priors.",
      paste(vapply(steps[prior_idx][flat], `[[`, character(1), "target"), collapse = ", ")), call. = FALSE)
  }

  step_vars <- function(sp) {
    ex <- c(list(sp$rhs, sp$lhs), sp$args, sp$rhs_list, if (!is.null(sp$trunc)) list(sp$trunc$lo, sp$trunc$hi))
    unique(unlist(lapply(Filter(Negate(is.null), ex), all.vars)))
  }
  need <- unique(unlist(lapply(steps[prior_idx], step_vars)))
  det_idx <- integer(0)
  repeat {
    add <- which(vapply(steps, \(sp) identical(sp$type, "determ") && sp$target %in% need, logical(1)))
    add <- setdiff(add, det_idx)
    if (length(add) == 0L) break
    det_idx <- c(det_idx, add)
    need <- unique(c(need, unlist(lapply(steps[add], step_vars))))
  }
  use_idx <- sort(c(det_idx, prior_idx))
  ir <- prog$meta$ir

  eval_prior <- function(p_t) {
    up <- prog$unpack(p_t)
    var_env <- new.env(parent = prog$meta$static_parent)
    for (v in names(up$ph)) {
      dims <- ir$vars[[v]]$dims %||% length(ir$values[[v]])
      var_env[[v]] <- jtp_arr(up$ph[[v]], dims)
    }
    ll <- tt(0)
    for (i in use_idx) {
      sp <- steps[[i]]
      lp <- torch_prog_eval_step(sp, var_env, prog$meta$dists, ir)
      if (!is.null(lp)) {
        ll <- ll + torch::torch_sum(lp)
        if (!is.null(sp$trunc_add) && sp$trunc_add != 0) ll <- ll + sp$trunc_add
      }
    }
    if (!is.null(up$jac_t)) ll <- ll + up$jac_t
    -ll
  }
  fn <- function(p) {
    torch::with_no_grad(as.numeric(eval_prior(torch::torch_tensor(as.numeric(p), dtype = dt64()))$item()))
  }
  gr <- function(p) {
    p_t <- torch::torch_tensor(as.numeric(p), dtype = dt64(), requires_grad = TRUE)
    v <- eval_prior(p_t)
    v$backward()
    as.numeric(p_t$grad)
  }
  list(fn = fn, gr = gr)
}

# 一個 Stage-1 節點上的 log Z_g(η) = log ∫ p2(Y2 | ψ_g, θ)^η p(θ) dθ（Laplace）。
# obj：該節點的 Stage-2 bayes 目標（fn = -log p2 - log p(θ) - log J）；prior：torch_prior_objective()。
smi_tempered_log_ml <- function(obj, prior, eta, start, lower, upper, control) {
  if (eta == 0) return(list(ok = TRUE, log_ml = 0, par = start))
  fn_e <- function(p) eta * obj$fn(p) + (1 - eta) * prior$fn(p)
  gr_e <- function(p) eta * as.numeric(obj$gr(p)) + (1 - eta) * prior$gr(p)
  opt <- stats::nlminb(start, fn_e, gr_e, lower = lower, upper = upper, control = control)
  # 第二步有 integrate() 時，求積中心要跟著 θ 換，規則和 jaba_fit、cut 第二步一樣（最多 50 輪）。以前完全不換（第七輪）
  settled <- TRUE
  if (is.function(obj$refresh_centers)) {
    opt <- lumos_recentre_loop(opt, obj$refresh_centers,
      function(p, prev) stats::nlminb(p, fn_e, gr_e, lower = lower, upper = upper, control = control), rounds = 50L)
    settled <- isTRUE(opt$recentre$settled)
  }
  H <- lumos_fd_hessian_central(gr_e, opt$par)
  H <- 0.5 * (H + t(H))
  ev <- tryCatch(eigen(H, symmetric = TRUE, only.values = TRUE)$values, error = function(e) NULL)
  d <- length(start)
  if (is.null(ev) || !lumos_hess_pd(ev) || !is.finite(opt$objective)) {
    return(list(ok = FALSE, log_ml = NA_real_, par = opt$par, settled = settled))
  }
  # 和 jaba_fit 一樣：條件數大於 1e8 要標出來（第八輪）
  list(ok = TRUE, log_ml = -opt$objective + 0.5 * d * log(2 * pi) - 0.5 * sum(log(ev)), par = opt$par, settled = settled,
    ill = max(ev) / min(ev) > 1e8)
}

# 依 md$smi_inputs 對每個節點、每個 η 計算 log Z_g(η)，回傳 n_eta × n_g 矩陣。
smi_log_ml_matrix <- function(md, eta) {
  si <- md$smi_inputs
  if (is.null(si)) {
    stop("jaba_smi: this cut fit was made before the 2026-12-13 SMI correction and lacks `smi_inputs`; refit it",
      call. = FALSE)
  }
  n_g <- length(si$psi_list)
  out <- matrix(NA_real_, nrow = length(eta), ncol = n_g)
  ctrl <- si$control %||% list(iter.max = 1000L, eval.max = 2000L)
  warned <- FALSE
  n_unsettled <- 0L
  n_ill <- 0L
  memo <- list()
  for (g in seq_len(n_g)) {
    # psi 一樣的節點 log Z 也一樣，只算一次
    key_g <- cut_psi_key(si$psi_list[[g]])
    if (!is.null(memo[[key_g]])) {
      out[, g] <- memo[[key_g]]
      next
    }
    st <- si$build_node(si$psi_list[[g]])
    if (!warned && isTRUE(st$has_latent)) {
      warning("jaba_smi: module 2 has latent variables; eta tempers their integrated likelihood, not the conditional likelihood inside the latent integral as in Carmona & Nicholls (2020)",
        call. = FALSE)
      warned <- TRUE
    }
    prior <- torch_prior_objective(st$prog)
    start <- if (!is.null(si$warm) && length(si$warm) == length(st$obj$par)) si$warm else st$obj$par
    start <- pmin(pmax(start, st$lower + 1e-6), st$upper - 1e-6)
    for (i in order(eta, decreasing = TRUE)) {
      r <- smi_tempered_log_ml(st$obj, prior, eta[i], start, st$lower, st$upper, ctrl)
      out[i, g] <- r$log_ml
      if (isFALSE(r$settled)) n_unsettled <- n_unsettled + 1L
      if (isTRUE(r$ill)) n_ill <- n_ill + 1L
      if (isTRUE(r$ok)) start <- pmin(pmax(r$par, st$lower + 1e-6), st$upper - 1e-6)
    }
    memo[[key_g]] <- out[, g]
  }
  if (n_unsettled > 0L) {
    warning(sprintf(paste0("jaba_smi: the adaptive integrate() centres of Stage 2 did not settle after 50 rounds ",
      "in %d of %d (node, eta) fits; those log Z values may be off"), n_unsettled, n_g * length(eta)), call. = FALSE)
  }
  if (n_ill > 0L) {
    warning(sprintf(paste0("jaba_smi: the tempered Stage-2 Hessian is ill-conditioned (condition number > 1e8) ",
      "in %d (node, eta) fits; their Laplace log Z values are unreliable"), n_ill), call. = FALSE)
  }
  attr(out, "reasons") <- c(if (n_unsettled > 0L) "stage-2 integrate() centres did not settle",
    if (n_ill > 0L) "ill-conditioned tempered stage-2 Hessian")
  out
}

smi_reweight_logz <- function(w1, log_z) {
  ok <- is.finite(w1) & (abs(w1) > 0) & is.finite(log_z)
  if (sum(ok) < 1L) stop("jaba_smi: no finite nodes available for reweighting", call. = FALSE)
  n_bad <- sum(is.finite(w1) & (abs(w1) > 0) & !is.finite(log_z))
  if (n_bad > 0L) {
    warning(sprintf(paste0("jaba_smi: the tempered Stage-2 fit failed at %d of %d nodes with positive weight; ",
      "they are left out and the remaining weights are renormalised"), n_bad, sum(is.finite(w1) & abs(w1) > 0)), call. = FALSE)
  }
  lw <- log(abs(w1[ok])) + log_z[ok]
  top <- max(lw)
  w_raw <- numeric(length(w1))
  w_raw[ok] <- sign(w1[ok]) * exp(lw - top)
  w_sum <- sum(w_raw)
  if (!is.finite(w_sum) || w_sum == 0) stop("jaba_smi: reweighted weights sum to zero", call. = FALSE)
  w_raw / w_sum
}
