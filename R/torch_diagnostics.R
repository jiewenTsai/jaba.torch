# 外部生態橋接（loo / coda / posterior / strucchange）與 INLA 風格 CPO 診斷
# 僅實作資料轉出介面與外部套件沒有的 INLA CPO，不重複造輪子

# 內部工具：取得 jaba_torch_fit 對應的逐單位邊際對數概似張量函數 unit_ll_t(p_t)
torch_fit_unit_ll_fn <- function(fit, points = 7L) {
  if (!is.null(fit$objective) && !is.null(fit$objective$env$unit_ll_t)) {
    return(fit$objective$env$unit_ll_t)
  }
  if (!is.null(fit$program)) {
    prog <- fit$program
    lay <- prog$meta$ir$layer$vars
    if (length(lay$sr) > 0L) {
      q_obj <- torch_quad_obj(prog, points = points, adaptive = FALSE, he_mode = "none")
      return(q_obj$env$unit_ll_t)
    }
    if (length(lay$marginalize) > 0L) {
      return(torch_enum_obj(prog, he_mode = "none")$env$unit_ll_t)
    }
    return(torch_outer_obj(prog, he_mode = "none")$env$unit_ll_t)
  }
  stop("torch_fit_unit_ll_fn: fit does not expose a unit log-likelihood evaluator", call. = FALSE)
}

#' @export
vcov.jaba_torch_fit <- function(object, ...) {
  object$vcov
}

#' Draw outer parameter samples from a `jaba_torch_fit` for coda / posterior / bayesplot
#'
#' Samples from the posterior Gaussian approximation (centered at ELGM mean or
#' MAP/ML/GVA mode with covariance `fit$vcov`, including Schur-complement SE for GVA),
#' or resamples directly from ELGM quadrature nodes when `source = "quad"`.
#'
#' @param fit A `jaba_torch_fit` returned by [jaba_fit()] or [jaba_gva()].
#' @param S Number of posterior draws. Default `1000L`.
#' @param seed Optional integer random seed.
#' @param format Output format: `"matrix"` (default), `"mcmc"` (via `coda::as.mcmc`),
#'   or `"draws_matrix"` (via `posterior::as_draws_matrix`).
#' @param source Sampling source: `"auto"` (Gaussian from `vcov`), `"vcov"`, or `"quad"` (ELGM nodes).
#' @return An `S x P` matrix, `coda::mcmc`, or `posterior::draws_matrix`.
#' @export
torch_draws <- function(fit, S = 1000L, seed = NULL,
                        format = c("matrix", "mcmc", "draws_matrix"),
                        source = c("auto", "vcov", "quad")) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("torch_draws: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  format <- match.arg(format)
  source <- match.arg(source)
  S <- as.integer(S)
  if (!is.null(seed)) {
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv)
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)
  }

  par_nms <- names(fit$par)
  d <- length(fit$par)
  if (is.null(par_nms) || any(!nzchar(par_nms))) par_nms <- paste0("p", seq_len(d))
  col_nms <- make.unique(par_nms, sep = "_")

  if (source == "quad" && !is.null(fit$quad) && !is.null(fit$quad$nodesandweights)) {
    nw <- fit$quad$nodesandweights
    w <- pmax(0, nw$weights * exp(nw$logpost - fit$log_normconst))
    w <- w / sum(w)
    th_mat <- as.matrix(nw[, paste0("theta", seq_len(d)), drop = FALSE])
    idx <- sample.int(nrow(th_mat), size = S, replace = TRUE, prob = w)
    mat <- th_mat[idx, , drop = FALSE]
  } else {
    mu <- if (!is.null(fit$summary$mean) && all(is.finite(fit$summary$mean))) {
      as.numeric(fit$summary$mean)
    } else {
      as.numeric(fit$par)
    }
    V <- fit$vcov
    if (is.null(V) || any(!is.finite(V))) {
      stop("torch_draws: finite `vcov` matrix is required for Gaussian draws", call. = FALSE)
    }
    V <- 0.5 * (V + t(V))
    L <- tryCatch(t(chol(V)), error = function(e) {
      ev <- eigen(V, symmetric = TRUE)
      ev$vectors %*% diag(sqrt(pmax(ev$values, 1e-10)), d)
    })
    Z <- matrix(stats::rnorm(S * d), nrow = S, ncol = d)
    mat <- sweep(Z %*% t(L), 2L, mu, "+")
  }
  colnames(mat) <- col_nms

  if (format == "mcmc") {
    if (!requireNamespace("coda", quietly = TRUE)) {
      stop("torch_draws(format = \"mcmc\"): package `coda` is not installed", call. = FALSE)
    }
    return(coda::as.mcmc(mat))
  }
  if (format == "draws_matrix") {
    if (!requireNamespace("posterior", quietly = TRUE)) {
      stop("torch_draws(format = \"draws_matrix\"): package `posterior` is not installed", call. = FALSE)
    }
    return(posterior::as_draws_matrix(mat))
  }
  mat
}

#' Compute `S x N_unit` pointwise marginal log-likelihood matrix for `loo::loo()` / `loo::waic()`
#'
#' @param fit A `jaba_torch_fit` object.
#' @param S Number of parameter draws (ignored if `draws` is supplied). Default `500L`.
#' @param seed Optional integer random seed.
#' @param draws Optional `S x P` parameter matrix from [torch_draws()].
#' @param points Quadrature points per dimension when evaluating a GVA fit. Default `7L`.
#' @return Numeric matrix of dimension `S x N_unit`, ready for `loo::loo()` and `loo::waic()`.
#' @export
jaba_log_lik <- function(fit, S = 500L, seed = NULL, draws = NULL, points = 7L) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_log_lik: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  unit_ll_t <- torch_fit_unit_ll_fn(fit, points = points)
  if (is.null(draws)) {
    draws <- torch_draws(fit, S = S, seed = seed, format = "matrix")
  }
  draws <- as.matrix(draws)
  S_eff <- nrow(draws)
  ll1 <- torch::with_no_grad({
    as.numeric(unit_ll_t(tt(as.numeric(draws[1L, ])))$to(device = "cpu"))
  })
  n_u <- length(ll1)
  out <- matrix(NA_real_, nrow = S_eff, ncol = n_u)
  out[1L, ] <- ll1
  if (S_eff > 1L) {
    torch::with_no_grad({
      for (s in seq.int(2L, S_eff)) {
        out[s, ] <- as.numeric(unit_ll_t(tt(as.numeric(draws[s, ])))$to(device = "cpu"))
      }
    })
  }
  out
}

#' INLA-style Conditional Predictive Ordinate (CPO) and LPML for `jaba_torch_fit`
#'
#' Computes leave-one-unit-out predictive ordinates via importance weighting
#' \eqn{\mathrm{CPO}_i = \big(\frac{1}{S}\sum_s \exp(-\ell_{si})\big)^{-1}},
#' Log Pseudo-Marginal Likelihood (\eqn{\mathrm{LPML} = \sum_i \log \mathrm{CPO}_i}),
#' and max-weight dominance `failure` flags (values > 0.1 indicate high-leverage units).
#'
#' @param fit A `jaba_torch_fit` object.
#' @param S Number of parameter draws (ignored if `log_lik` is supplied). Default `500L`.
#' @param seed Optional integer random seed.
#' @param log_lik Optional `S x N_unit` matrix from [jaba_log_lik()].
#' @param points Quadrature points per dimension when evaluating a GVA fit. Default `7L`.
#' @return A list of class `jaba_cpo` with elements `cpo`, `log_cpo`, `lpml`, and `failure`.
#' @export
jaba_cpo <- function(fit, S = 500L, seed = NULL, log_lik = NULL, points = 7L) {
  if (is.null(log_lik)) {
    log_lik <- jaba_log_lik(fit, S = S, seed = seed, points = points)
  }
  S_eff <- nrow(log_lik)
  neg_ll <- -log_lik
  m <- apply(neg_ll, 2L, max)
  w_mat <- exp(sweep(neg_ll, 2L, m, "-"))
  w_sum <- colSums(w_mat)
  log_cpo <- -(m + log(w_sum) - log(S_eff))
  failure <- apply(w_mat, 2L, max) / w_sum
  structure(list(
    cpo = exp(log_cpo),
    log_cpo = log_cpo,
    lpml = sum(log_cpo),
    failure = failure
  ), class = "jaba_cpo")
}

#' @export
print.jaba_cpo <- function(x, ...) {
  cat(sprintf("jaba_cpo: N = %d units, LPML = %.4f, flagged (failure > 0.1) = %d\n",
    length(x$cpo), x$lpml, sum(x$failure > 0.1, na.rm = TRUE)))
  invisible(x)
}

#' Compute `N_unit x P` per-unit score matrix for `strucchange::gefp()` / score-based invariance tests
#'
#' @param fit A `jaba_torch_fit` object.
#' @param par Optional parameter vector at which to evaluate scores. Defaults to `fit$par`.
#' @param points Quadrature points per dimension when evaluating a GVA fit. Default `7L`.
#' @return Numeric matrix of dimension `N_unit x P`, ready for `strucchange::gefp()`.
#' @export
jaba_scores <- function(fit, par = fit$par, points = 7L) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_scores: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  unit_ll_t <- torch_fit_unit_ll_fn(fit, points = points)
  p_num <- unname(as.numeric(par))
  d <- length(p_num)
  p_t <- tt(p_num)$requires_grad_(TRUE)
  ll_u <- unit_ll_t(p_t)
  n_u <- as.integer(ll_u$numel())
  S_mat <- matrix(0, nrow = n_u, ncol = d)
  for (i in seq_len(n_u)) {
    g_i <- torch::autograd_grad(ll_u[i], p_t, retain_graph = (i < n_u), allow_unused = TRUE)[[1L]]
    if (!is.null(g_i) && !torch::is_undefined_tensor(g_i)) {
      S_mat[i, ] <- as.numeric(g_i$detach()$to(device = "cpu"))
    }
  }
  par_nms <- names(fit$par)
  if (!is.null(par_nms) && length(par_nms) == d) {
    colnames(S_mat) <- make.unique(par_nms, sep = "_")
  }
  S_mat
}

#' Score (Lagrange Multiplier / Modification Index) test without refitting the alternative model
#'
#' Evaluates the gradient and Hessian of `model_alt` at the nested `fit_null`
#' parameter vector (with newly freed parameters initialized to 0 or `par_map`),
#' returning the omnibus LM statistic and per-parameter 1-df Modification Indices.
#'
#' @param fit_null A converged `jaba_torch_fit` for the restricted (null) model.
#' @param model_alt A [jaba_model()] blueprint for the unrestricted (alternative) model.
#' @param data Named list or data.frame of data.
#' @param par_map Optional named numeric vector giving null values for parameters newly
#'   introduced in `model_alt` (default `0`).
#' @param ... Additional arguments passed to [as_objective()].
#' @return A list of class `jaba_score_test` with `statistic`, `df`, `p_value`, `mi`
#'   (1-df modification indices for each freed parameter), `grad`, and `freed`.
#' @export
jaba_score_test <- function(fit_null, model_alt, data, par_map = NULL, ...) {
  if (!inherits(fit_null, "jaba_torch_fit")) {
    stop("jaba_score_test: `fit_null` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  bayes <- !identical(fit_null$method, "ml")
  obj_alt <- as_objective(model_alt, data = data, bayes = bayes, he_mode = "none", ...)
  p_alt_nms <- make.unique(names(obj_alt$par), sep = "_")
  p_null_nms <- make.unique(names(fit_null$par), sep = "_")

  psi0 <- rep(0, length(p_alt_nms))
  names(psi0) <- p_alt_nms
  matched <- intersect(p_alt_nms, p_null_nms)
  psi0[matched] <- unname(fit_null$par[match(matched, p_null_nms)])
  if (!is.null(par_map)) {
    for (nm in names(par_map)) {
      if (nm %in% names(psi0)) psi0[nm] <- par_map[[nm]]
    }
  }
  freed <- setdiff(p_alt_nms, matched)

  g <- as.numeric(obj_alt$gr(unname(psi0)))
  names(g) <- p_alt_nms
  H <- scaled_hessian(obj_alt$gr, unname(psi0))
  H <- 0.5 * (H + t(H))
  ev <- eigen(H, symmetric = TRUE, only.values = TRUE)$values
  if (all(is.finite(ev)) && min(ev) > 1e-8 * max(abs(ev))) {
    I_mat <- H
    info_type <- "hessian"
  } else if (!is.null(obj_alt$env$unit_ll_t)) {
    # 觀測 Hessian 在虛無假設點非正定時，改用必然半正定的 OPG Fisher 資訊矩陣 S^T S
    p_t <- tt(unname(psi0))$requires_grad_(TRUE)
    ll_u <- obj_alt$env$unit_ll_t(p_t)
    n_u <- as.integer(ll_u$numel())
    S_mat <- matrix(0, nrow = n_u, ncol = length(g))
    for (ii in seq_len(n_u)) {
      g_i <- torch::autograd_grad(ll_u[ii], p_t, retain_graph = (ii < n_u), allow_unused = TRUE)[[1L]]
      if (!is.null(g_i) && !torch::is_undefined_tensor(g_i)) {
        S_mat[ii, ] <- as.numeric(g_i$detach()$to(device = "cpu"))
      }
    }
    I_mat <- crossprod(S_mat)
    info_type <- "opg"
  } else {
    eig <- eigen(H, symmetric = TRUE)
    I_mat <- eig$vectors %*% diag(pmax(eig$values, 1e-6), length(g)) %*% t(eig$vectors)
    info_type <- "hessian_pd"
  }
  V <- tryCatch(solve(I_mat), error = function(e) {
    eig <- eigen(I_mat, symmetric = TRUE)
    eig$vectors %*% diag(1 / pmax(eig$values, 1e-8), length(g)) %*% t(eig$vectors)
  })
  lm_stat <- max(0, as.numeric(crossprod(g, V %*% g)))
  df <- max(1L, length(freed))
  p_val <- stats::pchisq(lm_stat, df = df, lower.tail = FALSE)

  # 1-df Modification Index for each freed parameter: g_k^2 * (I^{-1})_{kk}
  mi <- if (length(freed) > 0L) {
    idx_f <- match(freed, p_alt_nms)
    stats::setNames((g[idx_f]^2) * pmax(diag(V)[idx_f], 0), freed)
  } else {
    numeric(0)
  }

  structure(list(
    statistic = lm_stat,
    df = df,
    p_value = p_val,
    mi = mi,
    info_type = info_type,
    grad = g,
    freed = freed
  ), class = "jaba_score_test")
}

#' @export
print.jaba_score_test <- function(x, ...) {
  cat(sprintf("jaba_score_test (LM): stat = %.4f, df = %d, p = %.4g\n",
    x$statistic, x$df, x$p_value))
  if (length(x$mi) > 0L) {
    cat("  1-df Modification Indices:\n")
    print(round(x$mi, 4))
  }
  invisible(x)
}
