# jaba.torch 統一使用者介面（v0.4.0）：SEAD / ADVB 單一引擎 + lumos Batched MALA / ChEES-HMC
#
#   fit <- jaba_fit(model, data, method = "mml")      # 預設：解的 MML（3D 以下格點、4D+ gauss_s1.3 Halton、auto 逐列 Hessian）
#   fit <- jaba_fit(model, data, method = "map")      # 貝氏 MAP（含 Jacobian）
#   fit <- jaba_fit(model, data, method = "iwvi")     # 4D+ 學的 IWVI + 一步 Newton 到 MLE
#   res <- jaba_fit(model, data, method = "mala")     # MAP 預條件 + lumos Preconditioned Batched MALA
#   res <- jaba_draws(fit)                            # 從既有 lumos_fit 直接抽外層 MALA / ChEES-HMC
#   cut <- jaba_cut(model, data)                      # 兩階段 Cut / 修正標準誤

#' @rawNamespace import(jaba.ir, except = c(jaba))
#' @import lumos
NULL

#' @importFrom jaba.ir jaba_model dsl_set_inference
#' @export
jaba.ir::jaba_model

#' @export
jaba.ir::dsl_set_inference

#' @importFrom generics fit
#' @export
generics::fit

#' Check a jaba_model() + data before fitting
#'
#' @param model A model created with [jaba_model()].
#' @param data Named list or data.frame of observed data and sizes.
#' @param inits Optional named list of starting values.
#' @param coords Optional named list of coordinate labels (DSL v2).
#' @param bayes Logical: include priors and Jacobians (`TRUE` for MAP / MALA)?
#' @return Invisibly, a list containing the compiled `advb` functional model.
#' @export
jaba_check <- function(model, data, inits = list(), coords = NULL, bayes = FALSE) {
  if (!inherits(model, "jaba_dsl")) {
    stop("jaba_check: `model` must be created with jaba_model()", call. = FALSE)
  }
  if (is.data.frame(data)) data <- as.list(data)
  if (!is.list(data)) stop("jaba_check: `data` must be a named list or data.frame", call. = FALSE)
  if (!is.list(inits)) stop("jaba_check: `inits` must be a named list", call. = FALSE)
  gm <- gen_model(model, data, inits = inits, bayes = bayes, coords = coords, check = TRUE)
  if (!gen_ok(gm)) {
    stop("jaba_check: ", attr(gm, "why"), call. = FALSE)
  }
  invisible(structure(list(model = model, data = data, inits = inits, coords = coords,
    gen = gm, d = gm$d, psi = gm$psi, n_unit = gm$n_unit), class = "jaba_check_result"))
}

#' Fit a jaba_model() with the unified SEAD / ADVB engine or Batched MALA
#'
#' @param model A model created with [jaba_model()], or a functional model from [gen_model()].
#' @param data Named list or data.frame of observed data and sizes (optional if `model` already carries data).
#' @param method Estimation method: `"mml"` (default), `"map"`, `"laplace"`, `"elbo"`, `"iwvi"`, `"mala"`, or `"chees_hmc"`.
#' @param inits Optional named list of starting values.
#' @param coords Optional named list of coordinate labels (DSL v2).
#' @param se Logical: compute observed-information / sandwich standard errors (default `TRUE`).
#' @param units Logical: compute unit-level posterior summaries / SIR draws (default `FALSE`).
#' @param points Optional integer quadrature points per dimension (grid for d <= 3).
#' @param K Optional integer node count (Halton for d >= 4, or IWVI importance draws).
#' @param hessian Outer Hessian algorithm: `"auto"` (default), `"fixed"`, or `"exact"`.
#' @param fixed Optional named list of outer parameter elements fixed on the **natural** scale (`NA` for free elements).
#' @param threads Number of C++ worker threads (`NULL` = automatic physical cores).
#' @param maxit Maximum outer optimizer iterations.
#' @param seed Integer random seed.
#' @param ... Additional arguments passed to `lumos::lumos_setup()`, `lumos::lumos_fit()`, or `lumos::lumos_draws()`.
#' @return An `lumos_fit` object (for optimization methods) or an `lumos_draws` object (for `"mala"` / `"chees_hmc"`).
#' @export
jaba_fit <- function(model, data = NULL,
                     method = c("mml", "map", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
                     inits = list(), coords = NULL, se = TRUE, units = FALSE,
                     points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
                     fixed = NULL, threads = NULL, maxit = 500L, seed = 1L, ...) {
  method <- match.arg(method)
  hessian <- match.arg(hessian)
  if (is.data.frame(data)) data <- as.list(data)
  is_bayes <- method %in% c("map", "mala", "chees_hmc")

  gm <- if (inherits(model, "jaba_dsl")) {
    gen_model(model, data, inits = inits, bayes = is_bayes, points = points, coords = coords)
  } else {
    model
  }
  if (inherits(gm, "gen_refused")) {
    stop("jaba_fit: ", attr(gm, "why"), call. = FALSE)
  }

  dots <- list(...)
  setup_formals <- names(formals(lumos_setup))
  fit_formals <- names(formals(lumos_fit))
  mala_formals <- names(formals(lumos_draws))

  emb <- if (method %in% c("elbo", "iwvi")) "learned" else "solved"
  obj <- switch(method,
    mml = "mml",
    map = "mml",
    mala = "mml",
    chees_hmc = "mml",
    laplace = "laplace",
    elbo = "elbo",
    iwvi = "iwae"
  )
  K_arg <- if (method == "iwvi" && is.null(K)) 16L else K

  setup_args <- c(
    list(module = gm, embedding = emb, objective = obj, points = points, K = K_arg,
         seed = seed, hessian = hessian),
    dots[intersect(names(dots), setdiff(setup_formals, c("module", "embedding", "objective", "points", "K", "seed", "hessian")))]
  )
  spec <- do.call(lumos_setup, setup_args)

  fixed_unc <- if (!is.null(fixed)) {
    if (is.list(gm) && is.function(gm$transform$to_unconstrained)) {
      gm$transform$to_unconstrained(fixed)
    } else {
      fixed
    }
  }
  need_se <- isTRUE(se) || method %in% c("mala", "chees_hmc")
  fit_units <- isTRUE(units) && !(method %in% c("mala", "chees_hmc"))
  fit_args <- c(
    list(spec = spec, se = need_se, units = fit_units, threads = threads, maxit = maxit, fixed = fixed_unc),
    dots[intersect(names(dots), setdiff(fit_formals, c("spec", "data", "se", "units", "threads", "maxit", "fixed")))]
  )
  res_fit <- do.call(lumos_fit, fit_args)

  if (method %in% c("mala", "chees_hmc")) {
    mala_args <- c(
      list(fit = res_fit, sampler = method, seed = seed, threads = threads, units = isTRUE(units)),
      dots[intersect(names(dots), setdiff(mala_formals, c("fit", "sampler", "seed", "threads", "units", "...")))]
    )
    res_mcmc <- do.call(lumos_draws, mala_args)
    res_mcmc$map_fit <- res_fit
    return(res_mcmc)
  }
  res_fit
}

#' @export
fit.jaba_dsl <- function(object, data = NULL, ...) {
  jaba_fit(object, data = data, ...)
}

#' @export
fit.jaba_check_result <- function(object, ...) {
  jaba_fit(object$gen, ...)
}

#' Two-stage Cut inference with corrected standard errors
#'
#' @param model A model from [jaba_model()] containing `cut()` declarations.
#' @param data Named list or data.frame of observed data.
#' @param inits Optional named list of starting values.
#' @param se Either `"corrected"` (default) or `"naive"`.
#' @param ... Additional arguments passed to [cut_fit()].
#' @return A list with stage 1 and stage 2 fits and corrected covariance matrix.
#' @export
jaba_cut <- function(model, data, inits = list(), se = c("corrected", "naive"), ...) {
  if (is.data.frame(data)) data <- as.list(data)
  cut_fit(model, data, inits = inits, se = match.arg(se), ...)
}

#' Draw posterior samples of outer parameters via Preconditioned Batched MALA / ChEES-HMC
#'
#' @param fit An `lumos_fit` object fitted with `se = TRUE`.
#' @param sampler Either `"chees_hmc"` (default) or `"mala"`.
#' @param ... Additional arguments passed to [lumos_draws()].
#' @return An `lumos_draws` object.
#' @export
jaba_draws <- function(fit, sampler = c("chees_hmc", "mala"), ...) {
  lumos_draws(fit, sampler = match.arg(sampler), ...)
}

#' Natural-scale parameter summary table
#'
#' @param fit An `lumos_fit` or `lumos_draws` object.
#' @param level Confidence / credible level (default `0.95`).
#' @return A data.frame of estimates, standard errors, and intervals.
#' @export
jaba_report <- function(fit, level = 0.95) {
  if (inherits(fit, "lumos_draws")) return(summary(fit))
  lumos_report(fit, level = level)
}

#' Extract unit-level posterior summaries
#'
#' @param fit An `lumos_fit` or `lumos_draws` object fitted with `units = TRUE`.
#' @return A list containing unit-level posterior means and SDs (or draws).
#' @export
jaba_ranef <- function(fit) {
  if (is.null(fit$units)) stop("jaba_ranef: refit with units = TRUE", call. = FALSE)
  fit$units
}

#' Weak-identification diagnostics via outer Hessian eigendecomposition
#'
#' @param fit An `lumos_fit` object fitted with `se = TRUE` (works even when the Hessian is not positive definite).
#' @param k Number of smallest eigenvalues / flattest directions to show.
#' @param top Number of largest parameter loadings to show per direction.
#' @return An `lumos_weak` object.
#' @export
jaba_weak <- function(fit, k = 3L, top = 5L) {
  lumos_weak(fit, k = k, top = top)
}

#' Profile likelihood over a single outer parameter element
#'
#' @param fit An `lumos_fit` object fitted with solved embeddings and `objective = "mml"`.
#' @param par Outer parameter name.
#' @param index Element index within `par` (default `1L`).
#' @param grid Optional numeric vector of fixed values on the **natural** scale.
#' @param n_points Number of grid points when `grid` is `NULL`.
#' @param span Half-width in unconstrained SEs when `grid` is `NULL`.
#' @param level Confidence level for the profile likelihood interval (default `0.95`).
#' @param natural Logical: is `grid` (and the reported interval) on the natural scale? Default `TRUE`.
#' @param ... Additional arguments passed to [lumos_profile()].
#' @return An `lumos_profile` object.
#' @export
jaba_profile <- function(fit, par, index = 1L, grid = NULL, n_points = 7L, span = 2, level = 0.95, natural = TRUE, ...) {
  lumos_profile(fit, par = par, index = index, grid = grid, n_points = n_points, span = span, level = level, natural = natural, ...)
}
