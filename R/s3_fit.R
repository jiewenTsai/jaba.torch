# S3 methods strictly on underlying class `jaba_torch_fit` (and `summary.jaba_torch_fit`).
# NEVER registers methods on `jaba_graph_fit` — jaba.ir owns `*.jaba_graph_fit` and calls NextMethod().

#' @export
print.jaba_torch_fit <- function(x, ...) {
  cat(sprintf("jaba.torch %s() fit (converged = %s, logLik = %.4f, engine = %.3fs)\n",
              x$method, x$converged, x$log_lik, x$diagnostics$fit_sec %||% NA_real_))
  if (length(x$estimate) > 0L) {
    tab <- data.frame(estimate = x$estimate, sd = x$sd, row.names = names(x$estimate))
    print(utils::head(tab, 20L), digits = 4L)
    if (nrow(tab) > 20L) cat(sprintf("... (%d more parameters)\n", nrow(tab) - 20L))
  }
  invisible(x)
}

#' @export
summary.jaba_torch_fit <- function(object, ...) {
  ci <- confint.jaba_torch_fit(object)
  tab <- data.frame(
    estimate = object$estimate,
    sd = object$sd,
    lower = ci[, 1L],
    upper = ci[, 2L],
    row.names = names(object$estimate)
  )
  structure(
    list(method = object$method, table = tab, log_lik = object$log_lik, diagnostics = object$diagnostics),
    class = "summary.jaba_torch_fit"
  )
}

#' @export
print.summary.jaba_torch_fit <- function(x, ...) {
  cat(sprintf("Summary of jaba.torch %s() fit (logLik = %.4f)\n", x$method, x$log_lik))
  print(x$table, digits = 4L)
  invisible(x)
}

#' @export
coef.jaba_torch_fit <- function(object, ...) object$estimate

#' @export
vcov.jaba_torch_fit <- function(object, ...) {
  if (is.null(object$vcov)) stop("vcov: covariance matrix was not computed for this fit", call. = FALSE)
  object$vcov
}

#' @export
confint.jaba_torch_fit <- function(object, parm, level = 0.95, ...) {
  a <- (1 - level) / 2
  probs <- c(a, 1 - a)
  p <- length(object$estimate)
  if (p == 0L) {
    ci <- matrix(numeric(0), 0L, 2L)
    colnames(ci) <- sprintf("%.1f %%", 100 * probs)
    return(ci)
  }
  if (!is.null(object$draws) && nrow(object$draws) >= 20L) {
    ci <- t(apply(object$draws, 2L, stats::quantile, probs = probs, names = FALSE, na.rm = TRUE))
  } else {
    z <- stats::qnorm(probs)
    ci <- cbind(object$estimate + z[1L] * object$sd, object$estimate + z[2L] * object$sd)
  }
  rownames(ci) <- names(object$estimate)
  colnames(ci) <- sprintf("%.1f %%", 100 * probs)
  if (!missing(parm)) ci <- ci[parm, , drop = FALSE]
  ci
}

#' @export
logLik.jaba_torch_fit <- function(object, ...) {
  # Count only non-integrated parameters for df when graph is attached
  g <- attr(object, "jaba_graph")
  df_val <- if (!is.null(g)) {
    int_v <- jaba.ir::graph_with(g, "integrate_out")
    base_nms <- sub("\\[.*$", "", names(object$estimate))
    sum(!(base_nms %in% int_v))
  } else {
    length(object$estimate)
  }
  structure(as.numeric(object$log_lik), df = as.integer(df_val), class = "logLik")
}

#' @export
smooth_curve.jaba_torch_fit <- function(fit, basis, slope = "slope", w = "w", at = NULL, level = 0.95, ...) {
  if (!is.null(fit$draws) && nrow(fit$draws) >= 20L) {
    return(jaba.ir::smooth_curve(fit$draws, basis, slope = slope, w = w, at = at, level = level))
  }
  jaba.ir::smooth_curve(list(estimate = fit$estimate, vcov = fit$vcov), basis,
                        slope = slope, w = w, at = at, level = level)
}

# Reconstruct a named list of natural-scale parameter arrays (respecting 2D+ column-major shapes)
torch_flat_to_list <- function(vec, par_shapes = NULL, unit_scores = NULL, l1_cont_specs = NULL,
                               sample_units = FALSE) {
  out <- list()
  nms <- names(vec)
  base_nms <- sub("\\[.*$", "", nms)
  for (v in unique(base_nms)) {
    ix <- which(base_nms == v)
    vals <- unname(as.numeric(vec[ix]))
    shp <- par_shapes[[v]]
    if (!is.null(shp) && length(shp) >= 2L && prod(shp) == length(vals)) {
      dim(vals) <- shp
    }
    out[[v]] <- vals
  }

  # Populate Layer 1 continuous latents so predict()/person_fit()/reliability() see every unknown
  if (!is.null(unit_scores) && !is.null(l1_cont_specs) && length(l1_cont_specs) > 0L) {
    mu_mat <- as.matrix(unit_scores$mean)
    sd_mat <- as.matrix(unit_scores$sd)
    col_at <- 1L
    for (sp in l1_cont_specs) {
      v <- sp$var
      nc <- as.integer(sp$n_cols %||% 1L)
      if (v %in% names(out) || (col_at + nc - 1L) > ncol(mu_mat)) next
      cols <- seq.int(col_at, col_at + nc - 1L)
      m_sub <- mu_mat[, cols, drop = FALSE]
      s_sub <- sd_mat[, cols, drop = FALSE]
      draw_mat <- if (isTRUE(sample_units)) {
        m_sub + matrix(stats::rnorm(length(m_sub)), nrow(m_sub), ncol(m_sub)) * s_sub
      } else {
        m_sub
      }
      out[[v]] <- if (nc == 1L) as.numeric(draw_mat[, 1L]) else draw_mat
      col_at <- col_at + nc
    }
  }
  out
}

fit_values.jaba_torch_fit <- function(f, n = 1) {
  n <- as.integer(n)
  if (!is.null(f$draws) && nrow(f$draws) >= 1L) {
    idx <- sample.int(nrow(f$draws), n, replace = n > nrow(f$draws))
    return(lapply(idx, function(i) {
      torch_flat_to_list(f$draws[i, ], f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = TRUE)
    }))
  }
  rep(list(torch_flat_to_list(f$estimate, f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = FALSE)), n)
}

fit_worlds.jaba_torch_fit <- function(f) {
  if (!is.null(f$draws) && nrow(f$draws) >= 1L) {
    keep <- unique(round(seq(1, nrow(f$draws), length.out = min(200L, nrow(f$draws)))))
    # Pre-draw Layer 1 latent values per world so repeated values(i) calls are consistent
    l1_worlds <- lapply(seq_along(keep), function(i) {
      torch_flat_to_list(f$draws[keep[i], ], f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = TRUE)
    })
    return(list(
      n = length(keep),
      weight = NULL,
      values = function(i) l1_worlds[[i]]
    ))
  }
  one <- torch_flat_to_list(f$estimate, f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = FALSE)
  list(n = 1L, weight = NULL, values = function(i) one)
}

fit_scores.jaba_torch_fit <- function(f, v) {
  us <- f$unit_scores
  if (is.null(us) || is.null(f$l1_cont_specs)) return(NULL)
  col_at <- 1L
  for (sp in f$l1_cont_specs) {
    nc <- as.integer(sp$n_cols %||% 1L)
    if (identical(sp$var, v)) {
      if (nc == 1L) {
        return(data.frame(mean = as.numeric(us$mean[, col_at]), sd = as.numeric(us$sd[, col_at])))
      }
      cols <- seq.int(col_at, col_at + nc - 1L)
      return(list(mean = us$mean[, cols, drop = FALSE], sd = us$sd[, cols, drop = FALSE]))
    }
    col_at <- col_at + nc
  }
  NULL
}
