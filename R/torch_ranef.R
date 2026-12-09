# 招牌菜 C：隨機因子與交叉隨機效果模式（CCREM）專屬推論工具
# 包含：
#   1. jaba_ranef()：BLUP / EB 眾數、三階 TMC 偏誤修正後驗平均、條件標準差、95% 區間與收縮率（信度）
#   2. jaba_icc()：巢套與交叉隨機因子 VPC / ICC 分解 + Nakagawa & Schielzeth (2013, 2017) 邊際 R^2_m 與條件 R^2_c
#   3. jaba_boundary_lrt()：Self & Liang (1987) / Stram & Lee (1994) 邊界變異成分卡方混合概似比檢定

# 從 IR 宣告中解析隨機因子對應的先驗標準差估計值（支援純量、向量索引或固定常數 SD）
ranef_prior_sds <- function(ir, rep_list) {
  out <- list()
  if (is.null(ir)) return(out)
  lat_vars <- unique(c(ir$layer$vars$random, ir$layer$vars$sr))
  eval_env <- list2env(c(ir$inputs, rep_list), parent = baseenv())
  for (dd in ir$decls) {
    if (!identical(dd$type, "stoch") || !dd$target %in% lat_vars) next
    if (dd$dist == "dnorm") {
      da <- ir_dist_args(dd)
      sd_expr <- da$sd %||% (if (!is.null(da$tau)) call("^", da$tau, -0.5) else if (!is.null(da$var)) call("sqrt", da$var) else NULL)
      sd_val <- if (!is.null(sd_expr)) {
        tryCatch(as.numeric(eval(sd_expr, envir = eval_env)), error = function(e) NA_real_)
      } else {
        NA_real_
      }
      if (length(sd_val) >= 1L && all(is.finite(sd_val)) && all(sd_val > 0)) {
        out[[dd$target]] <- sd_val
      }
    }
  }
  out
}

#' Extract random-factor modes, 3rd-order TMC posterior means, conditional SDs, and shrinkage
#'
#' Works seamlessly across nested GLMMs, crossed random-factor / CCREM models
#' (`torch_schur` and `torch_laplace_prog`), quadrature (`|> integrate()`), and GVA (`|> vi()`).
#'
#' @param fit A `jaba_torch_fit` object with random or latent factors.
#' @param tmc Logical; prefer 3rd-order Tierney-Kadane / TMC bias-corrected posterior means
#'   when available (`|> laplace()`)? Default `TRUE`.
#' @return A data.frame of class `c("jaba_ranef", "data.frame")` with columns `factor`, `level`,
#'   `mode`, `mean`, `sd`, `q025`, `q975`, and `shrinkage` (reliability \eqn{1 - \mathrm{sd}^2 / \hat\sigma_g^2}).
#' @export
jaba_ranef <- function(fit, tmc = TRUE) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_ranef: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  rep <- fit$report
  prog <- if (!is.null(fit$objective)) fit$objective$env$program else fit$program
  ir <- if (!is.null(prog)) prog$meta$ir else NULL
  prior_sds <- ranef_prior_sds(ir, rep)

  rows <- list()
  if (!is.null(rep$mode) && is.list(rep$mode)) {
    for (v in names(rep$mode)) {
      md_v <- as.numeric(rep$mode[[v]])
      mn_v <- if (isTRUE(tmc) && !is.null(rep$tmc_mean[[v]])) as.numeric(rep$tmc_mean[[v]]) else md_v
      sd_v <- if (!is.null(rep$sd[[v]])) as.numeric(rep$sd[[v]]) else rep(NA_real_, length(md_v))
      pr_sd <- prior_sds[[v]]
      rel_v <- if (!is.null(pr_sd) && all(is.finite(pr_sd))) {
        pmax(0, pmin(1, 1 - (sd_v^2) / (rep_len(pr_sd, length(md_v))^2)))
      } else {
        rep(NA_real_, length(md_v))
      }
      est_center <- mn_v
      rows[[length(rows) + 1L]] <- data.frame(
        factor = v,
        level = seq_along(md_v),
        mode = md_v,
        mean = mn_v,
        sd = sd_v,
        q025 = est_center - stats::qnorm(0.975) * sd_v,
        q975 = est_center + stats::qnorm(0.975) * sd_v,
        shrinkage = rel_v,
        stringsAsFactors = FALSE
      )
    }
  } else if (!is.null(rep$eap)) {
    lat_nm <- if (!is.null(ir) && length(ir$layer$vars$sr) > 0L) ir$layer$vars$sr[1L] else "theta"
    eap_m <- if (is.matrix(rep$eap)) rep$eap else matrix(as.numeric(rep$eap), ncol = 1L)
    psd_m <- if (!is.null(rep$post_sd)) {
      if (is.matrix(rep$post_sd)) rep$post_sd else matrix(as.numeric(rep$post_sd), ncol = 1L)
    } else {
      matrix(NA_real_, nrow = nrow(eap_m), ncol = ncol(eap_m))
    }
    pr_sd <- prior_sds[[lat_nm]]
    for (col_j in seq_len(ncol(eap_m))) {
      fnm <- if (ncol(eap_m) == 1L) lat_nm else paste0(lat_nm, "[", col_j, "]")
      mn_v <- eap_m[, col_j]
      sd_v <- psd_m[, col_j]
      rel_v <- if (!is.null(pr_sd)) pmax(0, pmin(1, 1 - (sd_v^2) / (pr_sd[min(col_j, length(pr_sd))]^2))) else rep(NA_real_, length(mn_v))
      rows[[length(rows) + 1L]] <- data.frame(
        factor = fnm, level = seq_along(mn_v), mode = mn_v, mean = mn_v, sd = sd_v,
        q025 = mn_v - stats::qnorm(0.975) * sd_v, q975 = mn_v + stats::qnorm(0.975) * sd_v,
        shrinkage = rel_v, stringsAsFactors = FALSE
      )
    }
  } else if (!is.null(fit$variational)) {
    lat_nm <- if (!is.null(ir)) c(ir$layer$vars$sr, ir$layer$vars$random)[1L] else "theta"
    eap_m <- as.matrix(fit$variational$mean)
    psd_m <- as.matrix(fit$variational$sd)
    pr_sd <- prior_sds[[lat_nm]]
    for (col_j in seq_len(ncol(eap_m))) {
      fnm <- if (ncol(eap_m) == 1L) lat_nm else paste0(lat_nm, "[", col_j, "]")
      mn_v <- eap_m[, col_j]
      sd_v <- psd_m[, col_j]
      rel_v <- if (!is.null(pr_sd)) pmax(0, pmin(1, 1 - (sd_v^2) / (pr_sd[min(col_j, length(pr_sd))]^2))) else rep(NA_real_, length(mn_v))
      rows[[length(rows) + 1L]] <- data.frame(
        factor = fnm, level = seq_along(mn_v), mode = mn_v, mean = mn_v, sd = sd_v,
        q025 = mn_v - stats::qnorm(0.975) * sd_v, q975 = mn_v + stats::qnorm(0.975) * sd_v,
        shrinkage = rel_v, stringsAsFactors = FALSE
      )
    }
  } else {
    stop("jaba_ranef: `fit` has no random or latent factors", call. = FALSE)
  }

  tab <- do.call(rbind, rows)
  class(tab) <- c("jaba_ranef", "data.frame")
  tab
}

#' @export
print.jaba_ranef <- function(x, n = 10L, ...) {
  facs <- unique(x$factor)
  cat(sprintf("jaba_ranef: %d random factor(s) (%s), %d total levels\n",
    length(facs), paste(facs, collapse = ", "), nrow(x)))
  print.data.frame(utils::head(x, n), row.names = FALSE)
  if (nrow(x) > n) cat(sprintf("... (%d more rows)\n", nrow(x) - n))
  invisible(x)
}

#' Variance Partition Coefficients (VPC / ICC) and Nakagawa-Schielzeth \eqn{R^2_m, R^2_c}
#'
#' Computes per-factor Variance Partition Coefficients (including crossed CCREM
#' person + item random factors), total Intraclass Correlation (ICC), and
#' Nakagawa & Schielzeth (2013, 2017) marginal (\eqn{R^2_m}, fixed effects only)
#' and conditional (\eqn{R^2_c}, fixed + random effects) coefficients of determination
#' on the linear-predictor / latent scale.
#'
#' @param fit A `jaba_torch_fit` object with at least one random/latent factor.
#' @return A list of class `jaba_icc` with `vpc` (data.frame of variance components & proportions),
#'   `icc_total`, `r2_marginal`, `r2_conditional`, `var_fixed`, and `var_dist`.
#' @export
jaba_icc <- function(fit) {
  if (!inherits(fit, "jaba_torch_fit")) {
    stop("jaba_icc: `fit` must be a `jaba_torch_fit` object", call. = FALSE)
  }
  prog <- if (!is.null(fit$objective)) fit$objective$env$program else fit$program
  if (is.null(prog)) {
    stop("jaba_icc: `fit` does not carry a compiled `jaba_torch_program`", call. = FALSE)
  }
  ir <- prog$meta$ir
  lat_vars <- unique(c(ir$layer$vars$random, ir$layer$vars$sr))
  if (length(lat_vars) == 0L) {
    stop("jaba_icc: model has no random or latent factors", call. = FALSE)
  }

  par_est <- if (!is.null(fit$summary$mean) && all(is.finite(fit$summary$mean))) {
    stats::setNames(fit$summary$mean, names(fit$par))
  } else {
    fit$par
  }
  rep_est <- prog$par_list(par_est)
  prior_sds <- ranef_prior_sds(ir, rep_est)
  if (length(prior_sds) == 0L) {
    stop("jaba_icc: could not extract Gaussian variance components from latent factor priors", call. = FALSE)
  }

  obs_decls <- Filter(\(dd) identical(dd$type, "stoch") && isTRUE(ir$vars[[dd$target]]$data) && !identical(dd$dist, "dinterval"), ir$decls)
  if (length(obs_decls) == 0L) {
    stop("jaba_icc: model has no observed outcome declaration", call. = FALSE)
  }
  od <- obs_decls[[1L]]

  # 分配層級殘差／連結變異 sigma_dist^2（Gaussian 為 sigma_e^2；Logistic 為 pi^2/3；Probit 為 1；Cloglog 為 pi^2/6；Poisson-log 採 Nakagawa 對數正態近似 log(1 + 1/exp(beta0))）
  eval_env0 <- list2env(c(ir$inputs, rep_est), parent = baseenv())
  for (lv in lat_vars) {
    dm <- ir$vars[[lv]]$dims %||% length(ir$values[[lv]])
    eval_env0[[lv]] <- if (length(dm) > 1L) array(0, dim = dm) else numeric(dm[1L])
  }
  for (k_ord in ir$order) {
    dk <- ir$decls[[k_ord]]
    if (identical(dk$type, "determ")) {
      sub_i <- stats::setNames(list(seq_len(dk$n_rows)), colnames(dk$grid)[1L])
      rhs_v <- vectorize_expr(expand_ranges(dk$rhs, list2env(ir$inputs, parent = baseenv())), sub_i)
      val_d <- tryCatch(eval(rhs_v, envir = eval_env0), error = function(e) NULL)
      if (!is.null(val_d)) eval_env0[[dk$target]] <- val_d
    }
  }

  sub_obs <- stats::setNames(list(seq_len(od$n_rows)), colnames(od$grid)[1L])
  const_e <- list2env(ir$inputs, parent = baseenv())
  da_obs <- lapply(ir_dist_args(od), \(ex) vectorize_expr(expand_ranges(ex, const_e), sub_obs))

  dist_nm <- od$dist
  eta_fixed <- NULL
  var_dist <- NA_real_
  if (dist_nm == "dnorm") {
    eta_fixed <- tryCatch(as.numeric(eval(da_obs$mean %||% da_obs[[1L]], envir = eval_env0)), error = function(e) NULL)
    sd_e <- tryCatch(as.numeric(eval(da_obs$sd %||% da_obs[[2L]], envir = eval_env0)), error = function(e) NA_real_)
    var_dist <- mean(sd_e^2)
  } else if (dist_nm %in% c("dbern", "dbin")) {
    p_expr <- da_obs$prob %||% da_obs[[length(da_obs)]]
    if (is.call(p_expr) && as.character(p_expr[[1L]]) %in% c("ilogit", "expit")) {
      eta_fixed <- tryCatch(as.numeric(eval(p_expr[[2L]], envir = eval_env0)), error = function(e) NULL)
      var_dist <- (pi^2) / 3
    } else if (is.call(p_expr) && as.character(p_expr[[1L]]) %in% c("iprobit", "phi")) {
      eta_fixed <- tryCatch(as.numeric(eval(p_expr[[2L]], envir = eval_env0)), error = function(e) NULL)
      var_dist <- 1.0
    } else if (is.call(p_expr) && identical(as.character(p_expr[[1L]]), "icloglog")) {
      eta_fixed <- tryCatch(as.numeric(eval(p_expr[[2L]], envir = eval_env0)), error = function(e) NULL)
      var_dist <- (pi^2) / 6
    }
  } else if (dist_nm %in% c("dordlogit", "dpcm", "dtppcm")) {
    eta_fixed <- tryCatch(as.numeric(eval(da_obs[[1L]], envir = eval_env0)), error = function(e) NULL)
    var_dist <- (pi^2) / 3
  } else if (dist_nm == "dordprobit") {
    eta_fixed <- tryCatch(as.numeric(eval(da_obs[[1L]], envir = eval_env0)), error = function(e) NULL)
    var_dist <- 1.0
  } else if (dist_nm == "dpois") {
    l_expr <- da_obs$lambda %||% da_obs[[1L]]
    if (is.call(l_expr) && identical(as.character(l_expr[[1L]]), "exp")) {
      eta_fixed <- tryCatch(as.numeric(eval(l_expr[[2L]], envir = eval_env0)), error = function(e) NULL)
    } else {
      lam_v <- tryCatch(as.numeric(eval(l_expr, envir = eval_env0)), error = function(e) NULL)
      if (!is.null(lam_v) && all(lam_v > 0)) eta_fixed <- log(lam_v)
    }
    if (!is.null(eta_fixed)) var_dist <- log1p(1 / exp(mean(eta_fixed)))
  }

  if (!is.finite(var_dist)) {
    stop(sprintf("jaba_icc: observation distribution `%s` does not have a standard latent/link residual variance", dist_nm),
      call. = FALSE)
  }
  var_fixed <- if (!is.null(eta_fixed) && length(eta_fixed) > 1L && all(is.finite(eta_fixed))) {
    stats::var(eta_fixed) * (length(eta_fixed) - 1) / length(eta_fixed)
  } else {
    0.0
  }

  comp_vars <- vapply(prior_sds, \(s) mean(s^2), numeric(1))
  var_rand_tot <- sum(comp_vars)
  var_cond_denom <- var_rand_tot + var_dist
  var_tot <- var_fixed + var_rand_tot + var_dist

  vpc_df <- data.frame(
    component = c(names(comp_vars), "residual"),
    variance = c(unname(comp_vars), var_dist),
    vpc = c(unname(comp_vars) / var_cond_denom, var_dist / var_cond_denom),
    share_total = c(unname(comp_vars) / var_tot, var_dist / var_tot),
    stringsAsFactors = FALSE
  )

  structure(list(
    vpc = vpc_df,
    icc_total = var_rand_tot / var_cond_denom,
    r2_marginal = var_fixed / var_tot,
    r2_conditional = (var_fixed + var_rand_tot) / var_tot,
    var_fixed = var_fixed,
    var_random = var_rand_tot,
    var_dist = var_dist
  ), class = "jaba_icc")
}

#' @export
print.jaba_icc <- function(x, digits = 4, ...) {
  cat(sprintf("jaba_icc: Total ICC = %.4f | Nakagawa R2_marginal = %.4f, R2_conditional = %.4f\n",
    x$icc_total, x$r2_marginal, x$r2_conditional))
  print(x$vpc, digits = digits, row.names = FALSE)
  invisible(x)
}

#' Self & Liang (1987) / Stram & Lee (1994) boundary variance-component LRT
#'
#' Tests \eqn{H_0: \sigma_u^2 = 0} on the boundary of the parameter space using the
#' asymptotic \eqn{\bar\chi^2} mixture of chi-square distributions:
#' - `boundary_df = 1, unconstrained_df = 0` (single random intercept variance): \eqn{\tfrac{1}{2}\chi^2_0 + \tfrac{1}{2}\chi^2_1}
#' - `boundary_df = 1, unconstrained_df = q` (adding 1 random slope + \eqn{q} covariances): \eqn{\tfrac{1}{2}\chi^2_q + \tfrac{1}{2}\chi^2_{q+1}}
#' - `boundary_df = 2, unconstrained_df = 0` (2 independent crossed variance components): \eqn{\tfrac{1}{4}\chi^2_0 + \tfrac{1}{2}\chi^2_1 + \tfrac{1}{4}\chi^2_2}
#'
#' @param fit_null Restricted `jaba_torch_fit` (`method = "ml"`).
#' @param fit_alt Unrestricted `jaba_torch_fit` (`method = "ml"`).
#' @param boundary_df Number of variance parameters constrained to the boundary `0` under \eqn{H_0} (`1` or `2`). Default `1L`.
#' @param unconstrained_df Number of unconstrained covariance/fixed parameters simultaneously added (`>= 0`). Default `0L`.
#' @return A list of class `jaba_boundary_lrt` with `statistic`, `p_value`, `p_naive`, `weights`, and `dfs`.
#' @export
jaba_boundary_lrt <- function(fit_null, fit_alt, boundary_df = 1L, unconstrained_df = 0L) {
  if (!inherits(fit_null, "jaba_torch_fit") || !inherits(fit_alt, "jaba_torch_fit")) {
    stop("jaba_boundary_lrt: `fit_null` and `fit_alt` must both be `jaba_torch_fit` objects", call. = FALSE)
  }
  if (!identical(fit_null$method, "ml") || !identical(fit_alt$method, "ml")) {
    stop("jaba_boundary_lrt: likelihood-ratio tests require both models to be fitted with `method = \"ml\"`",
      call. = FALSE)
  }
  boundary_df <- as.integer(boundary_df)
  unconstrained_df <- as.integer(unconstrained_df)
  if (!boundary_df %in% c(1L, 2L) || unconstrained_df < 0L) {
    stop("jaba_boundary_lrt: `boundary_df` must be 1 or 2 and `unconstrained_df` must be >= 0", call. = FALSE)
  }

  ll0 <- as.numeric(stats::logLik(fit_null))
  ll1 <- as.numeric(stats::logLik(fit_alt))
  stat <- max(0, 2 * (ll1 - ll0))

  k_seq <- 0:boundary_df
  mix_w <- stats::dbinom(k_seq, size = boundary_df, prob = 0.5)
  dfs <- unconstrained_df + k_seq

  tail_probs <- vapply(dfs, \(df_j) {
    if (df_j == 0L) {
      if (stat > 0) 0.0 else 1.0
    } else {
      stats::pchisq(stat, df = df_j, lower.tail = FALSE)
    }
  }, numeric(1))
  p_mix <- sum(mix_w * tail_probs)
  p_naive <- stats::pchisq(stat, df = unconstrained_df + boundary_df, lower.tail = FALSE)

  structure(list(
    statistic = stat,
    p_value = p_mix,
    p_naive = p_naive,
    logLik_null = ll0,
    logLik_alt = ll1,
    boundary_df = boundary_df,
    unconstrained_df = unconstrained_df,
    weights = mix_w,
    dfs = dfs
  ), class = "jaba_boundary_lrt")
}

#' @export
print.jaba_boundary_lrt <- function(x, ...) {
  mix_str <- paste(sprintf("%.2g*chisq(%d)", x$weights, x$dfs), collapse = " + ")
  cat(sprintf("jaba_boundary_lrt (%s): LRT = %.4f, p = %.4g (naive chisq p = %.4g)\n",
    mix_str, x$statistic, x$p_value, x$p_naive))
  invisible(x)
}
