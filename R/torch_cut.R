# 純 torch 兩階段模組化推論（|> cut()：兩階段 ML + 修正共變異數，與貝氏 Cut 後驗）
# 重用 cut_modules() 與 cut_data1() 拆分模組，階段一／二／聯合 Hessian 全程使用純 torch（無 RTMB）。

#' Fit a jaba model containing `cut()` using pure torch
#'
#' @param model A `jaba_dsl` blueprint with `|> cut()`.
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (Bayesian cut posterior via Stage-1 posterior draws), `"map"`, `"ml"`, or `"gvem"`.
#' @param inits Optional named list of starting values.
#' @param k,grid,points,adaptive,lower,upper,control Forwarded to [jaba_fit()].
#' @param n_draws Number of Stage-1 posterior draws when `method = "elgm"`. Default `20L`.
#' @param seed Random seed for Stage-1 posterior draws (`method = "elgm"`). Default `1L`.
#' @param ... Extra arguments forwarded to [jaba_fit()].
#' @return An object of class `c("jaba_torch_cut", "jaba_torch_fit")`.
#' @export
jaba_torch_cut <- function(model, data, method = c("elgm", "map", "ml", "gva", "gvem"),
                           inits = list(), k = 3L, grid = c("sparse", "product"),
                           points = NULL, adaptive = TRUE, lower = NULL, upper = NULL,
                           control = list(iter.max = 1000L, eval.max = 2000L),
                           n_draws = 20L, seed = 1L, ...) {
  method <- match.arg(method)
  grid <- match.arg(grid)
  t0 <- proc.time()[["elapsed"]]
  if (is.data.frame(data)) data <- as.list(data)

  mods <- cut_modules(model, data)
  psi <- mods$psi

  start_of <- function(m) {
    nm <- all.vars(m$expr)
    st <- inits[intersect(names(inits), nm)]
    for (v in grep("^cut_(sd|scale)_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 1
    for (v in grep("^cut_loc_", nm, value = TRUE)) st[[v]] <- st[[v]] %||% 0
    st
  }

  m1_method <- if (method == "elgm") "map" else method
  fit1 <- jaba_fit(mods$m1, cut_data1(mods, data), method = m1_method,
    inits = start_of(mods$m1), k = k, grid = grid, points = points,
    adaptive = adaptive, lower = lower, upper = upper, control = control, ...)
  vals1 <- fit1$report[psi]

  data2 <- c(data, vals1)
  m2_method <- if (method == "elgm") "map" else method
  fit2 <- jaba_fit(mods$m2, data2, method = m2_method,
    inits = start_of(mods$m2), k = k, grid = grid, points = points,
    adaptive = adaptive, lower = lower, upper = upper, control = control, ...)
  cov_naive <- fit2$vcov
  dn2 <- list(names(fit2$par), names(fit2$par))
  if (is.null(dimnames(cov_naive))) dimnames(cov_naive) <- dn2
  fit2$vcov <- cov_naive

  se_used <- if (identical(mods$se, "naive")) "naive" else "corrected"
  cov_corrected <- NULL
  H21 <- NULL
  bayes_cut_info <- NULL

  if (method %in% c("ml", "map") && se_used != "naive") {
    obj_joint <- as_objective(mods$joint, data, inits = start_of(mods$joint),
      bayes = (method != "ml"), points = points, adaptive = adaptive, he_mode = "none")
    jn <- names(obj_joint$par)
    n1 <- names(fit1$par)
    n2 <- names(fit2$par)
    par_joint <- numeric(length(jn))
    names(par_joint) <- jn
    for (v in unique(jn)) {
      src <- if (v %in% psi) fit1$par[n1 == v] else fit2$par[n2 == v]
      if (length(src) != sum(jn == v)) {
        stop(sprintf("jaba_torch_cut: `%s` has %d elements in joint model vs %d in module fit",
          v, sum(jn == v), length(src)), call. = FALSE)
      }
      par_joint[jn == v] <- src
    }
    H <- scaled_hessian(obj_joint$gr, par_joint)
    H_sym <- 0.5 * (H + t(H))
    i_psi <- which(jn %in% psi)
    i_beta <- which(!jn %in% psi)
    if (length(i_psi) > 0L && length(i_beta) > 0L) {
      H21 <- H_sym[i_beta, i_psi, drop = FALSE]
      V2 <- cov_naive
      S11 <- fit1$vcov[n1 %in% psi, n1 %in% psi, drop = FALSE]
      A <- V2 %*% H21
      cov_corrected <- V2 + A %*% S11 %*% t(A)
      dimnames(cov_corrected) <- dimnames(V2)
      fit2$vcov <- cov_corrected
      se_c <- sqrt(pmax(0, diag(cov_corrected)))
      fit2$summary$sd <- se_c
      fit2$summary$q025 <- as.numeric(fit2$par) - stats::qnorm(0.975) * se_c
      fit2$summary$q975 <- as.numeric(fit2$par) + stats::qnorm(0.975) * se_c
    }
  } else if (method == "elgm") {
    old_seed <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    } else {
      NULL
    }
    on.exit({
      if (is.null(old_seed)) {
        if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
          rm(".Random.seed", envir = .GlobalEnv)
        }
      } else {
        assign(".Random.seed", old_seed, envir = .GlobalEnv)
      }
    }, add = TRUE)
    set.seed(seed)

    d1 <- length(fit1$par)
    V1_sym <- 0.5 * (fit1$vcov + t(fit1$vcov)) + 1e-10 * diag(d1)
    L1 <- t(chol(V1_sym))
    d2 <- length(fit2$par)
    beta_draws <- matrix(NA_real_, nrow = n_draws, ncol = d2)
    colnames(beta_draws) <- names(fit2$par)
    v_within <- matrix(0, nrow = d2, ncol = d2)

    m2_vars <- all.vars(mods$m2$expr)
    inits2_warm <- fit2$report[intersect(names(fit2$report), m2_vars)]

    for (r in seq_len(n_draws)) {
      draw_r <- as.numeric(fit1$par + L1 %*% stats::rnorm(d1))
      names(draw_r) <- names(fit1$par)
      v1_r <- fit1$objective$env$program$par_list(draw_r)[psi]
      fit2_r <- jaba_fit(mods$m2, c(data, v1_r), method = "map",
        inits = inits2_warm, points = points, adaptive = adaptive,
        lower = lower, upper = upper, control = control)
      beta_draws[r, ] <- as.numeric(fit2_r$par)
      v_within <- v_within + fit2_r$vcov / n_draws
    }

    beta_mean <- colMeans(beta_draws)
    v_between <- stats::cov(beta_draws)
    cov_cut <- v_within + v_between
    dimnames(cov_cut) <- dimnames(cov_naive)
    se_cut <- sqrt(pmax(0, diag(cov_cut)))

    fit2$par <- stats::setNames(beta_mean, names(fit2$par))
    fit2$vcov <- cov_cut
    fit2$summary$mean <- as.numeric(beta_mean)
    fit2$summary$sd <- se_cut
    fit2$summary$q025 <- as.numeric(beta_mean) - stats::qnorm(0.975) * se_cut
    fit2$summary$q500 <- as.numeric(beta_mean)
    fit2$summary$q975 <- as.numeric(beta_mean) + stats::qnorm(0.975) * se_cut
    bayes_cut_info <- list(n_draws = n_draws, draws = beta_draws,
      v_within = v_within, v_between = v_between)
  }

  fit2$modular <- list(
    method = if (method == "elgm") "bayes_cut" else "two_step",
    se = se_used,
    psi = psi,
    psi_hat = vals1,
    stage1 = fit1,
    cov_naive = cov_naive,
    cov_corrected = cov_corrected,
    cross_hessian = H21,
    bayes_cut = bayes_cut_info
  )
  fit2$elapsed <- proc.time()[["elapsed"]] - t0
  class(fit2) <- c("jaba_torch_cut", "jaba_torch_fit")
  fit2
}

#' @export
print.jaba_torch_cut <- function(x, ...) {
  md <- x$modular
  cat(sprintf("jaba_torch_cut (%s, se = %s, cut = %s): %.2f s\n",
    md$method, md$se, paste(md$psi, collapse = ", "), x$elapsed))
  NextMethod()
}
