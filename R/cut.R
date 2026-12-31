# cut_from(): two fits in a row. The first leaves the outcome out; the second holds the cut variables at values of the first.
# The model is an expression, so both are ordinary graphs, and nothing in the engine knows about the cut.

# The statements of a model, named by their variables
cut_statements <- function(g) stats::setNames(as.list(g$model$expr)[-1L], names(g$nodes))

cut_graph <- function(g, statements, data, actions) {
  model <- g$model
  model$expr <- as.call(c(list(as.name("{")), unname(statements)))
  model$inference <- model$inference[intersect(names(model$inference), names(statements))]
  actions <- lapply(actions, \(a) utils::modifyList(a, list(vars = intersect(a$vars, names(statements)))))
  out <- jaba.graph::jaba_graph(model, data, g$coords)
  out$actions <- Filter(\(a) length(a$vars) > 0L, actions)
  out
}

# The model without `from`, and without the variables that then reach no data
cut_first <- function(g, from, actions) {
  reads <- lapply(g$nodes, \(x) vapply(x$reads, `[[`, "", "var"))
  keep <- setdiff(names(Filter(\(x) isTRUE(x$observed), g$nodes)), from)
  while (length(more <- setdiff(unlist(reads[keep]), keep)) > 0L) keep <- union(keep, more)
  cut_graph(g, cut_statements(g)[names(g$nodes) %in% keep], g$data, actions)
}

# The whole model with the variables of `values` held there
cut_second <- function(g, values, actions) {
  s <- cut_statements(g)
  held <- paste0("cut_value_", names(values))
  for (i in seq_along(values)) {
    v <- names(values)[i]
    rhs <- s[[v]][[3L]]
    while (is.call(rhs) && identical(rhs[[1L]], as.name("latent"))) rhs <- rhs[[2L]]
    s[[v]][[3L]] <- call("fix", rhs, as.name(held[i]))
  }
  actions <- lapply(actions, \(a) utils::modifyList(a, list(vars = setdiff(a$vars, names(values)))))
  g$model$inference[names(values)] <- NULL
  cut_graph(g, s, c(g$data, stats::setNames(values, held)), actions)
}

torch_cut_fit <- function(method, g) {
  cuts <- Filter(\(a) a$do == "cut_from", g$actions)
  others <- Filter(\(a) a$do != "cut_from", g$actions)
  vars <- vapply(cuts, `[[`, "", "vars")
  from <- unique(vapply(cuts, `[[`, "", "from"))
  if (length(from) > 1L) stop("variational() cuts variables from one outcome, not from several: ", paste0("`", from, "`", collapse = " and "), ".", call. = FALSE)
  if (!identical(method$args$parameters, "normal")) stop("cut_from() needs distributions of the parameters: use variational() without `parameters = \"point\"`.", call. = FALSE)
  times <- as.integer(method$args$cut_points %||% 20L)
  method$args$cut_points <- NULL
  seed <- method$args$seed %||% sample.int(.Machine$integer.max, 1L)
  run <- function(h) {
    m <- method
    m$args$seed <- as.integer(seed)
    jaba.graph::fit_graph(jaba.graph::method_for_graph(m, h), h)
  }

  # A cut variable with one value per person is still the latent variable of the first fit
  nodes <- as.data.frame(g)
  unknown <- nodes[nodes$type == "random" & nodes$observed == 0L, ]
  latent <- length(jaba.graph::graph_with(g, "integrate_out")) > 0L
  units <- if (!latent) intersect(unknown$node[unknown$values == max(unknown$values)], vars)
  g1 <- cut_first(g, from, c(others, if (length(units) > 0L) list(list(do = "integrate_out", vars = units))))
  lost <- setdiff(vars, names(g1$nodes))
  if (length(lost) > 0L) stop(sprintf("Without `%s`, no data tell anything about `%s`: there is nothing to cut.", from, lost[1L]), call. = FALSE)
  first <- run(g1)
  worlds <- jaba.graph::fit_worlds(first)
  at <- unique(round(seq(1, worlds$n, length.out = min(times, worlds$n))))
  values <- lapply(at, \(i) worlds$values(i)[vars])
  # The second fit once for each set of values, so that the uncertainty of the first goes into the second
  second <- lapply(values, \(v) run(cut_second(g, lapply(v, as.vector), others)))

  is_cut <- \(names) sub("\\[.*", "", names) %in% vars
  own <- Filter(is_cut, names(first$estimate))  # the cut parameters; a latent variable is not among the estimates
  rest <- Filter(Negate(is_cut), names(second[[1L]]$estimate))
  n <- ceiling(nrow(second[[1L]]$draws) / length(at))
  draws <- do.call(rbind, lapply(seq_along(at), \(k) {
    f <- second[[k]]
    d <- f$draws[unique(round(seq(1, nrow(f$draws), length.out = n))), , drop = FALSE]
    held <- cut_flat(values[[k]], first$par_shapes)[own]
    cbind(matrix(held, nrow(d), length(own), byrow = TRUE, dimnames = list(NULL, own)), d[, rest, drop = FALSE])
  }))
  means <- vapply(second, \(f) f$estimate[rest], numeric(length(rest)))
  dim(means) <- c(length(rest), length(at))
  within <- rowMeans(matrix(vapply(second, \(f) f$sd[rest]^2, numeric(length(rest))), length(rest)))

  fit <- second[[1L]]
  fit$estimate <- c(first$estimate[own], stats::setNames(rowMeans(means), rest))
  # total variance: within the second fits and between them; the spread of the first fit for the cut variables
  fit$sd <- c(first$sd[own], stats::setNames(sqrt(within + apply(means, 1L, stats::var)), rest))
  R <- suppressWarnings(stats::cor(draws))
  R[!is.finite(R)] <- 0
  diag(R) <- 1
  fit$vcov <- R * outer(fit$sd, fit$sd)
  fit$draws <- draws
  fit$par_shapes <- utils::modifyList(first$par_shapes, fit$par_shapes)
  # The units come from the fit that gave their values
  if (is.null(fit$unit_scores) || length(intersect(vars, vapply(first$l1_cont_specs, \(x) x$var, ""))) > 0L) fit[c("unit_scores", "l1_cont_specs")] <- first[c("unit_scores", "l1_cont_specs")]
  fit$log_lik <- NA_real_  # there is no likelihood of this model behind the answer
  fit$converged <- first$converged && all(vapply(second, \(f) f$converged, NA))
  fit$convergence <- if (fit$converged) 0L else 1L
  fit$diagnostics$cut <- list(vars = vars, from = from, points = length(at), first = names(g1$nodes),
    # the share of the variance of each parameter that comes from the first fit
    between = stats::setNames(apply(means, 1L, stats::var) / pmax(within + apply(means, 1L, stats::var), 1e-300), rest))
  fit
}

# list(b = matrix) -> c("b[1,1]" = , ...)
cut_flat <- function(values, shapes) {
  out <- lapply(names(values), \(v) {
    x <- as.vector(values[[v]])
    dm <- shapes[[v]] %||% length(x)
    if (length(x) == 1L && prod(dm) == 1L) return(stats::setNames(x, v))
    at <- arrayInd(seq_along(x), dm)
    stats::setNames(x, paste0(v, "[", apply(at, 1L, paste, collapse = ","), "]"))
  })
  unlist(out)
}
