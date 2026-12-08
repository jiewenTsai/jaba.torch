# PyMC 風格唯一介面與 6 道建構期靜態防呆：jaba_check()、as_objective()、jaba_fit()

#' Run 6 fail-fast static checks on a jaba_model() + data before fitting
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of observed data and sizes.
#' @param inits Optional named list of starting values.
#' @return Invisibly, a `jaba_check_result` list.
#' @export
jaba_check <- function(model, data, inits = list()) {
  if (!inherits(model, "jaba_dsl")) {
    stop("jaba_check: `model` must be created with jaba_model()", call. = FALSE)
  }
  if (is.data.frame(data)) data <- as.list(data)

  # 1. 翻譯 + 缺漏／拼字錯誤檢查
  tr <- tryCatch(
    jaba.ir::dsl_translate(model, data),
    error = function(e) {
      msg <- conditionMessage(e)
      # 嘗試對缺漏變數提供拼字建議
      m <- regmatches(msg, regexec("`([^`]+)`", msg))[[1L]]
      if (length(m) >= 2L && length(names(data)) > 0L) {
        cand <- agrep(m[2L], names(data), max.distance = 0.3, value = TRUE)
        if (length(cand) > 0L) {
          msg <- paste0(msg, sprintf(" (did you mean `%s`?)", cand[1L]))
        }
      }
      stop(msg, call. = FALSE)
    }
  )

  constants <- tr$constants %||% list()
  data_chk <- data
  for (v in names(tr$data)) {
    if (!is.null(constants[[v]])) constants[[v]] <- tr$data[[v]] else data_chk[[v]] <- tr$data[[v]]
  }
  used <- all.names(tr$code)
  data_used <- data_chk[names(data_chk) %in% used]
  const_used <- constants[names(constants) %in% used]
  for (v in names(tr$fix)) {
    fv <- tr$fix[[v]]
    x <- inits[[v]] %||% fv
    x[!is.na(fv)] <- fv[!is.na(fv)]
    inits[[v]] <- x
  }
  ir <- jaba.ir::ir_compile(tr$code, c(data_used, const_used), inits = inits)

  # 2. 缺漏先驗檢查（所有非觀測、非決定性變數都必須有 ~ 宣告）
  no_prior <- names(Filter(\(v) !isTRUE(v$data) && !isTRUE(v$defined), ir$vars))
  if (length(no_prior) > 0L) {
    stop(sprintf("jaba_check: parameter `%s` has no prior distribution (~); every unknown parameter must have a prior",
      no_prior[1L]), call. = FALSE)
  }

  # 3. 支撐域（Support）檢查
  pos_dists <- c("dgamma", "dexp", "dlnorm", "dinvgamma", "dweib", "dchisq", "dpar",
    "dhalfflat", "dpc_sd", "dpc_prec")
  unit_dists <- c("dbeta", "ddirch")
  var_support <- list()
  for (d in ir$decls) {
    if (d$type != "stoch") next
    lo <- if (isTRUE(d$truncated)) as.list(d$rhs)[["lower_"]] else NULL
    sup <- if (d$dist %in% pos_dists || (isTRUE(d$truncated) && is.numeric(lo) && identical(as.numeric(lo), 0))) {
      "positive"
    } else if (d$dist %in% unit_dists) {
      "unit"
    } else if (d$dist %in% c("dnorm", "dt", "dlogis")) {
      "real"
    } else {
      "other"
    }
    var_support[[d$target]] <- sup
  }
  extract_sym <- function(e) {
    if (is.name(e)) return(as.character(e))
    if (is.call(e) && identical(e[[1L]], as.name("[")) && is.name(e[[2L]])) return(as.character(e[[2L]]))
    NULL
  }
  for (d in ir$decls) {
    if (d$type != "stoch") next
    args <- jaba.ir::ir_dist_args(d)
    if (identical(d$dist, "dnorm") && !is.null(args$sd)) {
      sv <- extract_sym(args$sd)
      if (!is.null(sv) && identical(var_support[[sv]], "real")) {
        stop(sprintf("jaba_check: `sd` parameter `%s` in normal(..., sd) has real support and can be negative; use pc_sd() or half_normal()",
          sv), call. = FALSE)
      }
    }
    if (d$dist %in% c("dbern", "dbin") && !is.null(args$prob)) {
      pv <- extract_sym(args$prob)
      if (!is.null(pv) && identical(var_support[[pv]], "real")) {
        stop(sprintf("jaba_check: probability parameter `%s` in bernoulli(p = ...) is unbounded; use bernoulli(logit = ...) or beta()",
          pv), call. = FALSE)
      }
    }
  }

  # 4. 索引與維度越界檢查（以參數自身宣告維度為準，並攔截資料索引裡的 NA）
  collect_idx_vars <- function(e) {
    if (!is.call(e)) return(character())
    out <- if (identical(e[[1L]], as.name("["))) {
      unique(unlist(lapply(as.list(e)[-(1:2)], all.vars)))
    } else {
      character()
    }
    unique(c(out, unlist(lapply(as.list(e)[-1L], collect_idx_vars))))
  }
  idx_data_vars <- intersect(collect_idx_vars(tr$code), names(data_used))
  for (iv in idx_data_vars) {
    if (anyNA(data_used[[iv]])) {
      stop(sprintf("jaba_check: index variable `%s` contains NA", iv), call. = FALSE)
    }
  }
  decl_dims <- list()
  for (d in ir$decls) {
    if (d$type == "stoch" && !isTRUE(ir$vars[[d$target]]$data)) {
      if (ncol(d$grid) > 0L) {
        decl_dims[[d$target]] <- as.integer(apply(d$grid, 2L, max))
      } else {
        decl_dims[[d$target]] <- ir$vars[[d$target]]$dims
      }
    }
  }
  for (d in ir$decls) {
    for (r in d$refs) {
      dims <- decl_dims[[r$var]] %||% ir$vars[[r$var]]$dims
      if (is.null(dims) || is.null(r$axes)) next
      for (ax in seq_along(r$axes)) {
        if (ax > length(dims)) next
        vals <- r$axes[[ax]]
        if (is.list(vals)) vals <- unlist(vals, use.names = FALSE)
        if (!is.numeric(vals) || length(vals) == 0L) next
        if (anyNA(vals)) {
          stop(sprintf("jaba_check: index into `%s` (axis %d) contains NA", r$var, ax), call. = FALSE)
        }
        if (any(vals < 1L | vals > dims[ax])) {
          stop(sprintf("jaba_check: index into `%s` (axis %d) out of bounds [1, %d] (got [%d, %d])",
            r$var, ax, dims[ax], min(vals), max(vals)), call. = FALSE)
        }
      }
    }
  }

  # 5. 混合模式對稱性檢查（僅在尚有未給定 inits 的未知參數時才跑 marg_setup）
  symmetry_inits <- list()
  marg_vars <- c(tr$latent$marginalize, tr$latent$sum) %||% character()
  need_sym <- setdiff(names(Filter(\(v) !isTRUE(v$data), ir$vars)),
    c(names(inits), marg_vars))
  if (length(marg_vars) > 0L && length(need_sym) > 0L) {
    mz <- jaba.ir::marg_setup(ir, marg_vars[1L])
    if (!isTRUE(mz$multi)) {
      C <- mz$n_class
      for (k in mz$block_decl) {
        d <- ir$decls[[k]]
        for (r in d$refs) {
          v <- r$var
          if (v %in% names(inits) || isTRUE(ir$vars[[v]]$data)) next
          dims <- ir$vars[[v]]$dims
          if (length(dims) == 1L && dims[1L] == C) {
            symmetry_inits[[v]] <- seq(-0.5, 0.5, length.out = C)
          } else if (length(dims) == 2L && dims[2L] == C) {
            symmetry_inits[[v]] <- matrix(rep(seq(-0.5, 0.5, length.out = C), each = dims[1L]),
              nrow = dims[1L], ncol = C)
          }
        }
      }
    }
  }

  # 6. 短測驗二元/序位使用 |> laplace() 提醒
  warn_msgs <- character()
  rnd_vars <- c(tr$latent$random, tr$latent$laplace) %||% character()
  if (length(rnd_vars) > 0L) {
    has_bin <- any(vapply(ir$decls, \(d) d$type == "stoch" && d$dist %in% c("dbern", "dordlogit", "dordprobit"), logical(1)))
    if (has_bin) {
      n_u <- length(jaba.ir::ir_var_rows(ir, rnd_vars[1L]))
      n_obs <- sum(vapply(ir$decls, \(d) if (d$type == "stoch" && d$dist %in% c("dbern", "dordlogit", "dordprobit")) d$n_rows else 0L, integer(1)))
      if (n_u > 0L && (n_obs / n_u) < 10) {
        w <- sprintf("jaba_check: binary/ordinal model has %.1f observations per `%s` unit (< 10); consider |> integrate() instead of |> laplace()",
          n_obs / n_u, rnd_vars[1L])
        warning(w, call. = FALSE)
        warn_msgs <- c(warn_msgs, w)
      }
    }
  }

  invisible(structure(list(
    ok = TRUE,
    model = model,
    data = data,
    inits = inits,
    layers = tr$latent,
    symmetry_inits = symmetry_inits,
    warnings = warn_msgs,
    compiled = list(tr = tr, ir = ir, data_used = data_used, dat_all = c(data_used, const_used))
  ), class = "jaba_check_result"))
}

#' Build a universal MakeADFun-compatible objective {par, fn, gr, he, report, scores, env}
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param inits Optional named list of starting values.
#' @param bayes Logical; include priors and parameter transform Jacobians? Default `TRUE`.
#' @param points Optional quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; use adaptive Gauss-Hermite quadrature? Default `TRUE`.
#' @param he_mode One of `"auto"`, `"exact"`, `"none"`.
#' @return A `jaba_torch_obj` exposing `{par, fn, gr, he, report, scores, env}`.
#' @export
as_objective <- function(model, data, inits = list(), bayes = TRUE, points = NULL,
                         adaptive = TRUE, he_mode = c("auto", "exact", "none")) {
  he_mode <- match.arg(he_mode)
  chk <- jaba_check(model, data, inits = inits)
  compiled <- chk$compiled
  if (length(chk$symmetry_inits) > 0L) {
    for (nm in names(chk$symmetry_inits)) {
      if (is.null(inits[[nm]])) {
        inits[[nm]] <- chk$symmetry_inits[[nm]]
        if (!any(compiled$ir$row_obs[jaba.ir::ir_var_rows(compiled$ir, nm)])) {
          compiled$ir$values[[nm]] <- as.numeric(inits[[nm]])
        } else {
          compiled <- NULL
        }
      }
    }
  }
  prog <- jaba_torch_program(model, data, inits = inits, bayes = bayes, compiled = compiled)
  lay <- prog$meta$ir$layer$vars
  if (length(lay$random) > 0L && length(lay$sr) > 0L) {
    q_inner <- torch_quad_obj(prog, points = points, adaptive = FALSE,
      he_mode = "none", allow_random = TRUE)
    return(torch_laplace_prog_obj(prog, he_mode = "none",
      eval_joint_fn = q_inner$eval_joint_fn))
  }
  if (length(lay$sr) > 0L) {
    return(torch_quad_obj(prog, points = points, adaptive = adaptive, he_mode = he_mode))
  }
  if (length(lay$marginalize) > 0L) {
    return(torch_enum_obj(prog, he_mode = he_mode))
  }
  if (length(lay$random) > 0L) {
    return(torch_laplace_prog_obj(prog, he_mode = "none"))
  }
  torch_outer_obj(prog, he_mode = he_mode)
}

#' Fit a jaba_model() using pure torch (ELGM by default, or MAP / ML)
#'
#' @param model A model from [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (default), `"map"`, `"ml"`, or `"gva"` (`"gvem"` is accepted as an alias).
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`).
#' @param grid Outer quadrature grid type: `"sparse"` (default) or `"product"`.
#' @param points Optional inner quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; adaptive inner quadrature? Default `TRUE`.
#' @param lower,upper Optional box bounds passed to [stats::nlminb()]. Defaults to `[-Inf, Inf]` for `identity` parameters and `[-15, 15]` for transformed (`log`, `logit`, `simplex`, `pd`) parameters.
#' @param control Control list passed to [stats::nlminb()].
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`.
#' @export
jaba_fit <- function(model, data, method = c("elgm", "map", "ml", "gva", "gvem"), inits = list(),
                     k = 3L, grid = c("sparse", "product"), points = NULL,
                     adaptive = TRUE, lower = NULL, upper = NULL,
                     control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  method <- match.arg(method)
  if (inherits(model, "jaba_dsl") && dsl_has_cut(model)) {
    return(jaba_torch_cut(model, data = data, method = method, inits = inits,
      k = k, grid = grid, points = points, adaptive = adaptive,
      lower = lower, upper = upper, control = control, ...))
  }
  if (method %in% c("gva", "gvem")) {
    return(jaba_gva(model, data = data, inits = inits, lower = lower, upper = upper, ...))
  }
  grid <- match.arg(grid)
  bayes <- method != "ml"

  t0 <- proc.time()[["elapsed"]]
  obj <- as_objective(model, data, inits = inits, bayes = bayes,
    points = points, adaptive = adaptive, he_mode = "none")
  d <- length(obj$par)

  if (is.null(lower) || is.null(upper)) {
    tr_plan <- obj$env$program$meta$ir$layer$transform %||% list()
    par_nms <- names(obj$par)
    is_tr <- vapply(par_nms, \(nm) {
      k_tr <- tr_plan[[nm]]$kind %||% "identity"
      k_tr != "identity"
    }, logical(1))
    if (is.null(lower)) lower <- ifelse(is_tr, -15, -Inf)
    if (is.null(upper)) upper <- ifelse(is_tr, 15, Inf)
  }

  opt <- stats::nlminb(obj$par, obj$fn, obj$gr, lower = lower, upper = upper, control = control)
  if (opt$convergence != 0L) {
    warning(sprintf("jaba_fit: nlminb did not converge (code %d: %s)", opt$convergence, opt$message),
      call. = FALSE)
  }
  par_hat <- stats::setNames(opt$par, names(obj$par))
  H <- if (!is.null(obj$he)) obj$he(par_hat) else scaled_hessian(obj$gr, par_hat)
  H_sym <- 0.5 * (H + t(H))
  vcov_mat <- tryCatch(solve(H_sym), error = function(e) matrix(NA_real_, d, d))
  se <- sqrt(pmax(0, diag(vcov_mat)))

  quad <- NULL
  log_normconst <- NA_real_
  summary_tab <- data.frame(
    par = names(par_hat),
    mean = as.numeric(par_hat),
    sd = se,
    q025 = as.numeric(par_hat) - stats::qnorm(0.975) * se,
    q500 = as.numeric(par_hat),
    q975 = as.numeric(par_hat) + stats::qnorm(0.975) * se,
    stringsAsFactors = FALSE
  )

  if (method == "elgm") {
    if (!requireNamespace("aghq", quietly = TRUE) || !requireNamespace("mvQuad", quietly = TRUE)) {
      stop("jaba_fit(method = \"elgm\"): requires `aghq` and `mvQuad` packages", call. = FALSE)
    }
    ff <- list(
      fn = function(x) -obj$fn(x),
      gr = function(x) -obj$gr(x),
      he = function(x) -scaled_hessian(obj$gr, x)
    )
    basegrid <- if (grid == "sparse") {
      mvQuad::createNIGrid(d, "GHe", k, "sparse")
    } else {
      mvQuad::createNIGrid(d, "GHe", k, level.trans = FALSE)
    }
    optres <- list(ff = ff, mode = unname(par_hat), hessian = H_sym, convergence = opt$convergence)
    quad <- grid_normalize(optres, k = k, basegrid = basegrid, cores = 1L)
    nw <- quad$nodesandweights
    log_normconst <- quad$lognormconst
    w_post <- nw$weights * exp(nw$logpost - log_normconst)
    th_mat <- as.matrix(nw[, paste0("theta", seq_len(d)), drop = FALSE])
    q_mean <- as.numeric(crossprod(w_post, th_mat))
    q_var <- as.numeric(crossprod(w_post, sweep(th_mat, 2L, q_mean, "-")^2))
    q_sd <- sqrt(pmax(0, q_var))
    summary_tab$mean <- q_mean
    summary_tab$sd <- q_sd
    summary_tab$q025 <- summary_tab$mean - stats::qnorm(0.975) * summary_tab$sd
    summary_tab$q500 <- summary_tab$mean
    summary_tab$q975 <- summary_tab$mean + stats::qnorm(0.975) * summary_tab$sd
  }

  rep <- obj$report(par_hat)
  elapsed <- proc.time()[["elapsed"]] - t0

  structure(list(
    method = method,
    par = par_hat,
    nll = opt$objective,
    convergence = opt$convergence,
    summary = summary_tab,
    vcov = vcov_mat,
    quad = quad,
    log_normconst = log_normconst,
    report = rep,
    objective = obj,
    elapsed = elapsed
  ), class = "jaba_torch_fit")
}

#' @importFrom generics fit
#' @export
generics::fit

#' Fit a jaba model blueprint using pure torch (luz-style: `jaba({ ... }) |> fit(data)`)
#'
#' @param object A model blueprint from [jaba()] or [jaba_model()].
#' @param data Named list or data.frame of data.
#' @param method One of `"elgm"` (default), `"map"`, `"ml"`, or `"gva"` (`"gvem"` is accepted as an alias).
#' @param inits Optional named list of starting values.
#' @param k Quadrature order per dimension for outer ELGM (`method = "elgm"`).
#' @param grid Outer quadrature grid type: `"sparse"` (default) or `"product"`.
#' @param points Optional inner quadrature points per dimension for `|> integrate()`.
#' @param adaptive Logical; adaptive inner quadrature? Default `TRUE`.
#' @param lower,upper Optional box bounds passed to [stats::nlminb()].
#' @param control Control list passed to [stats::nlminb()].
#' @param ... Extra arguments forwarded to [jaba_gva()] when `method = "gva"`.
#' @return An object of class `jaba_torch_fit`.
#' @export
fit.jaba_dsl <- function(object, data, method = c("elgm", "map", "ml", "gva", "gvem"), inits = list(),
                         k = 3L, grid = c("sparse", "product"), points = NULL,
                         adaptive = TRUE, lower = NULL, upper = NULL,
                         control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  jaba_fit(object, data = data, method = method, inits = inits, k = k, grid = grid,
    points = points, adaptive = adaptive, lower = lower, upper = upper, control = control, ...)
}

#' @rdname fit.jaba_dsl
#' @export
fit.jaba_check_result <- function(object, method = c("elgm", "map", "ml", "gva", "gvem"),
                                  k = 3L, grid = c("sparse", "product"), points = NULL,
                                  adaptive = TRUE, lower = NULL, upper = NULL,
                                  control = list(iter.max = 1000L, eval.max = 2000L), ...) {
  jaba_fit(object$model, data = object$data, method = method, inits = object$inits,
    k = k, grid = grid, points = points, adaptive = adaptive,
    lower = lower, upper = upper, control = control, ...)
}

#' @export
print.jaba_torch_fit <- function(x, ...) {
  if (identical(x$method, "gva") || identical(x$method, "gvem")) {
    cat(sprintf("jaba_torch_fit (gva, %s/%s/%s): ELBO = %.4f, max_grad = %.2g, convergence = %d, %.2f s\n",
      x$variational$cov_type %||% "full", x$variational$rule %||% "auto",
      x$variational$optimizer %||% "newton",
      x$elbo, x$max_grad %||% NA_real_, x$convergence, x$elapsed))
  } else {
    cat(sprintf("jaba_torch_fit (%s): -logObj = %.4f, convergence = %d, %.2f s\n",
      x$method, x$nll, x$convergence, x$elapsed))
  }
  print(x$summary, digits = 4, row.names = FALSE)
  invisible(x)
}

#' @export
summary.jaba_torch_fit <- function(object, ...) {
  object$summary
}

#' @export
coef.jaba_torch_fit <- function(object, ...) {
  object$par
}

#' @export
logLik.jaba_torch_fit <- function(object, ...) {
  structure(-object$nll, df = length(object$par), class = "logLik")
}
