# S3 methods strictly on underlying class `jaba_torch_fit` (and `summary.jaba_torch_fit`).
# NEVER registers methods on `jaba_graph_fit` — jaba.graph owns `*.jaba_graph_fit` and calls NextMethod().

#' @export
print.jaba_torch_fit <- function(x, ...) {
  torch_print_problem(x)
  if (length(x$estimate) > 0L) {
    tab <- data.frame(estimate = x$estimate, sd = x$sd, row.names = names(x$estimate))
    print(utils::head(tab, 20L), digits = 4L)
    if (nrow(tab) > 20L) cat(sprintf("... (%d more parameters)\n", nrow(tab) - 20L))
  }
  invisible(x)
}

# The parts of the model that the header names: outcomes, and the variables of each layer with their priors
torch_problem <- function(spec) {
  names_in <- function(x) if (is.list(x)) unique(unlist(lapply(x, names_in), use.names = FALSE)) else if (is.character(x)) x
  layers <- list(theta = c(spec$layer1_cont, spec$layer1_disc), parameters = spec$layer2_u, hyper = spec$layer3_h)
  vars <- unlist(lapply(layers, \(l) vapply(l, \(b) b$var, "")), use.names = FALSE)
  part <- function(name, dist, given) sprintf("%s(%s%s)", dist, name, if (length(given) > 0L) paste(" |", paste(given, collapse = ", ")) else "")
  # What a prior is given: its fixed numbers, and the names of the unknowns that it reads
  given <- function(x) {
    if (identical(x$kind, "const")) return(format(x$val))
    reads <- intersect(vars, names_in(x))
    if (length(reads) > 0L) reads else if (identical(x$kind, "var")) x$name else "..."
  }
  prior <- function(b) {
    asts <- Filter(Negate(is.null), if (is.null(b$arg_asts)) unname(b[grep("ast", names(b))]) else b$arg_asts)
    part(b$var, b$dist, unlist(lapply(asts, given)))
  }
  list(
    likelihood = vapply(spec$outcomes, \(o) part(o$name, o$dist, intersect(vars, names_in(list(o$eta_ast, unname(o$extra_asts))))), ""),
    priors = lapply(layers, \(l) vapply(l, prior, "")),
    vars = lapply(layers, \(l) vapply(l, \(b) b$var, "")),
    numbers = vapply(layers, \(l) sum(vapply(l, \(b) prod(unlist(b$dim)), 1)), 1),
    counts = spec$counts
  )
}

# How each layer was solved, in words. NULL for a method without layers
torch_ways <- function(d) {
  how <- c(theta = d$theta, parameters = d$parameters, hyper = d$hyper)
  if (length(how) < 3L) return()
  ml <- identical(d$prior, FALSE)
  K <- d$K %||% 1L
  c(
    theta = if (how[["theta"]] == "exact") paste0("all distributions", if (!is.null(d$shared_nodes)) sprintf(" (%d shared nodes)", d$shared_nodes))
      else paste0("normal distributions", if (K > 1L) sprintf(", %d importance samples per unit", K)),
    parameters = if (how[["parameters"]] == "normal") paste0("normal distributions", if (isFALSE(d$mean_corrected)) " around the mode") else
      paste0(if (ml) "one point, no priors: maximum likelihood" else "one point, sds from the curvature",
        if (length(d$normal) > 0L) sprintf("; %s: normal distributions", paste(unlist(d$normal), collapse = ", "))),
    hyper = if (how[["hyper"]] == "exact") paste0("all distributions (", if (identical(d$outer_method, "psis")) "weighted points" else "a grid", ")") else "one point"
  )
}

#' @exportS3Method jaba.graph::fit_layers
fit_layers.jaba_torch_fit <- function(f) {
  d <- f$diagnostics
  ways <- torch_ways(d)
  if (is.null(ways)) return()
  vars <- f$problem$vars
  out <- data.frame(var = unlist(vars, use.names = FALSE), layer = rep(names(vars), lengths(vars)))
  out$how <- sub(";.*", "", ways[out$layer])
  out$how[out$layer == "parameters" & out$var %in% unlist(d$normal)] <- "normal distributions"
  out$how <- paste("solved:", out$how)
  out
}

# The same fit in two ways: as Bayes' theorem, and as the problem that was solved
torch_print_problem <- function(x) {
  p <- x$problem
  d <- x$diagnostics
  how <- c(theta = d$theta, parameters = d$parameters, hyper = d$hyper)
  if (!is.null(cut <- d$cut)) {
    who <- paste0("`", cut$vars, "`", collapse = ", ")
    cat(sprintf(paste0("Two fits, not the posterior of the whole model:\n  1. %s, ", if (identical(cut$do, "given")) "from" else "without", " `%s`\n  2. the rest, given %s at %d of its values\n%s\n"),
      who, cut$from, who, cut$points, if (x$converged) "converged" else "NOT converged"))
    return(invisible())
  }
  if (is.null(torch_ways(d))) {
    cat(sprintf("jaba.torch %s() fit (converged = %s, logLik = %.4f)\n", x$method, x$converged, x$log_lik))
    return(invisible())
  }
  utf8 <- isTRUE(l10n_info()[["UTF-8"]])
  times <- if (utf8) " \u00d7 " else " * "
  ml <- identical(d$prior, FALSE)
  priors <- if (ml) p$priors$theta else unlist(p$priors, use.names = FALSE)
  cat(strwrap(paste0(if (ml) "likelihood = " else if (utf8) "posterior \u221d " else "posterior is proportional to ", paste(c(p$likelihood, priors), collapse = times)), exdent = 2L), sep = "\n")
  cat(sprintf("minimised: loss of %s responses%s\n", format(p$counts$n_obs, big.mark = ","), if (ml) "" else " + distance from the priors"))
  used <- names(p$vars)[lengths(p$vars) > 0L]
  vars <- vapply(p$vars[used], paste, "", collapse = ", ")
  size <- ifelse(used == "theta", sprintf("%s units", format(p$counts$n_units, big.mark = ",")), sprintf("%s number%s", format(p$numbers[used], big.mark = ",", trim = TRUE), ifelse(p$numbers[used] == 1, "", "s")))
  cat(sprintf("  %s  %s  %s\n", format(vars), format(size), torch_ways(d)[used]), sep = "")
  cat(sprintf("%s%s; %s %.4f\n", if (x$converged) "converged" else "NOT converged",
    if (!is.null(d$distance_sd)) sprintf(", %.2f sd from the %s", d$distance_sd, if (how[["parameters"]] == "normal") "mode" else "optimum") else "",
    if (how[["parameters"]] == "normal") "estimate of log p(y)" else if (how[["theta"]] == "normal" && !ml) "bound of log p(y, parameters)" else "log-likelihood", x$log_lik))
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
  if (missing(parm)) return(ci)
  if (is.character(parm)) {  # the name of a variable stands for all its elements
    all_names <- rownames(ci)
    hit <- lapply(parm, \(v) which(all_names == v | sub("\\[.*$", "", all_names) == v))
    if (any(lengths(hit) == 0L)) {
      stop(sprintf("confint(): no parameter `%s`; the names are %s, ...", parm[lengths(hit) == 0L][1L], paste(utils::head(all_names, 3L), collapse = ", ")), call. = FALSE)
    }
    parm <- unlist(hit)
  }
  ci <- ci[parm, , drop = FALSE]
  ci
}

#' @export
logLik.jaba_torch_fit <- function(object, ...) {
  # Count only non-integrated parameters for df when graph is attached
  g <- attr(object, "jaba_graph")
  df_val <- if (!is.null(object$diagnostics$n_free)) {
    object$diagnostics$n_free  # free numbers of the search: without fixed elements, and K - 1 for a probability vector
  } else if (!is.null(g)) {
    int_v <- jaba.graph::graph_with(g, "integrate_out")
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
    return(jaba.graph::smooth_curve(fit$draws, basis, slope = slope, w = w, at = at, level = level))
  }
  jaba.graph::smooth_curve(list(estimate = fit$estimate, vcov = fit$vcov), basis,
                        slope = slope, w = w, at = at, level = level)
}

# Reconstruct a named list of natural-scale parameter arrays (respecting 2D+ column-major shapes)
torch_flat_to_list <- function(vec, par_shapes = NULL, unit_scores = NULL, l1_cont_specs = NULL,
                               sample_units = FALSE, z = NULL) {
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
      } else if (!is.null(z)) {
        m_sub + rep(z[cols], each = nrow(m_sub)) * s_sub
      } else {
        m_sub
      }
      out[[v]] <- if (nc == 1L) as.numeric(draw_mat[, 1L]) else draw_mat
      col_at <- col_at + nc
    }
  }
  out
}

# One point: every set of values has the parameters at the estimate, and only the units vary
at_one_point <- function(f) identical(f$diagnostics$parameters, "point")

fit_values.jaba_torch_fit <- function(f, n = 1) {
  n <- as.integer(n)
  if (at_one_point(f)) {
    return(lapply(seq_len(n), \(i) torch_flat_to_list(f$estimate, f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = TRUE)))
  }
  if (!is.null(f$draws) && nrow(f$draws) >= 1L) {
    idx <- sample.int(nrow(f$draws), n, replace = n > nrow(f$draws))
    return(lapply(idx, function(i) {
      torch_flat_to_list(f$draws[i, ], f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = TRUE)
    }))
  }
  rep(list(torch_flat_to_list(f$estimate, f$par_shapes, f$unit_scores, f$l1_cont_specs, sample_units = FALSE)), n)
}

fit_worlds.jaba_torch_fit <- function(f) {
  if (at_one_point(f)) {
    # The same 200 points of each unit's distribution every time: fractions that fill the unit cube evenly
    d <- if (is.null(f$unit_scores)) 1L else ncol(as.matrix(f$unit_scores$mean))
    z <- stats::qnorm(outer(seq_len(200L) - 0.5, sqrt(c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29))[(seq_len(d) - 1L) %% 10L + 1L]) %% 1)
    if (d == 1L) z[, 1L] <- stats::qnorm((seq_len(200L) - 0.5) / 200)
    return(list(n = 200L, weight = NULL, values = function(i) {
      torch_flat_to_list(f$estimate, f$par_shapes, f$unit_scores, f$l1_cont_specs, z = z[i, ])
    }))
  }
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

fit_scores.jaba_torch_fit <- function(f, v, method = "mean") {
  if (method != "mean") return(NULL)
  us <- f$unit_scores
  if (is.null(us) || is.null(f$l1_cont_specs)) return(NULL)
  col_at <- 1L
  for (sp in f$l1_cont_specs) {
    nc <- as.integer(sp$n_cols %||% 1L)
    if (identical(sp$var, v)) {
      cols <- seq.int(col_at, col_at + nc - 1L)
      return(data.frame(
        mean = as.numeric(us$mean[, cols, drop = FALSE]),
        sd = as.numeric(us$sd[, cols, drop = FALSE])
      ))
    }
    col_at <- col_at + nc
  }
  NULL
}
