# Method constructors (`cvb()`, `gva()`, `iwvi()`) and `fit_graph()` S3 dispatchers for jaba.torch v1.0.0.
# Each constructor calls jaba.ir::graph_method() directly at top level so method$call is captured accurately.

#' PyTorch-based GLLVAM inference methods for `fit()`
#'
#' Construct method specifications for [jaba.ir::fit()] over a [jaba.ir::jaba_graph()]:
#' - `cvb()`: primary 3-layer Collapsed Variational / Quadrature-Laplace Bayes estimator
#'   (adaptive Gauss-Hermite quadrature or discrete enumeration in Layer 1, Distance-2 colored
#'   sparse Hessian + RCM Cholesky in Layer 2, product AGHQ or Vehtari PSIS + Algorithm 1 in Layer 3).
#' - `gva()`: reparameterized Monte Carlo Gaussian Variational Approximation (scales linearly to `d_theta > 3`).
#' - `iwvi()`: Importance-Weighted Variational Inference / IWAE (scales to `d_theta > 3`, minibatchable).
#'
#' @param points Quadrature points per continuous Layer 1 dimension (default `11L`).
#' @param outer_method Layer 3 outer integration rule: `"auto"` (AGHQ for 1-3D, PSIS for 4-15D),
#'   `"aghq"`, or `"psis"`.
#' @param outer_gh Quadrature points per Layer 3 dimension when using `"aghq"` (default `5L`).
#' @param S Number of posterior draws (default `1000L`).
#' @param M Number of antithetic PSIS proposal draws for Layer 3 (default `800L`).
#' @param k_stop Vehtari Pareto-k hard stop for PSIS (default `0.7`).
#' @param K Monte Carlo / IWAE sample count per unit for `gva()` and `iwvi()`.
#' @param batch Minibatch unit count for `iwvi()`.
#' @param steps Adam optimization steps for `gva()` and `iwvi()`.
#' @param lr Initial learning rate for `gva()` and `iwvi()`.
#' @param threads CPU threads for the persistent Python worker (default `1L`, fork/simulation-safe).
#' @param device Compute device: `"cpu"` (default) or `"cuda"`.
#' @param seed Optional integer RNG seed. When `NULL` (default), draws a fresh 31-bit seed from
#'   R's active RNG stream (integrating cleanly with `set.seed()`, `SimDesign`, and `future.seed`).
#' @param curvature Layer 2 curvature matrix for `cvb()`: `"auto"` (defaults to observed sparse
#'   `"hessian"` for classical `jaba.ir` graphs), `"hessian"`, `"ggn"`, `"louis_ggn"`
#'   (colored matrix-free Louis-corrected GGN with automatic `"fisher_mc"` fallback if non-PD),
#'   or `"fisher_mc"` (Monte Carlo expected marginal Fisher).
#' @param louis_gamma Optional explicit damping factor in `(0, 1]` for `curvature = "louis_ggn"`.
#' @param fisher_mc_draws Integer number of simulated replicate datasets for `curvature = "fisher_mc"`
#'   (default `32L`).
#' @param python Optional explicit path to a Python executable.
#' @param ... Unused; passing `objective` raises an error.
#' @return A `jaba_method` object for [jaba.ir::fit()].
#' @name jaba_torch_methods
NULL

#' @rdname jaba_torch_methods
#' @export
cvb <- function(points = 11L, outer_method = c("auto", "aghq", "psis"),
                outer_gh = 5L, S = 1000L, M = 800L, k_stop = 0.7,
                curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"),
                louis_gamma = NULL, fisher_mc_draws = 32L,
                threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.ir::graph_method_dots("cvb", ...)
  outer_method <- match.arg(outer_method)
  curvature <- match.arg(curvature)
  jaba.ir::graph_method(
    name = "cvb",
    objective = NULL,
    integral = NULL,
    args = list(
      points = as.integer(points),
      outer_method = outer_method,
      outer_gh = as.integer(outer_gh),
      S = as.integer(S),
      M = as.integer(M),
      k_stop = as.numeric(k_stop),
      curvature = curvature,
      louis_gamma = if (is.null(louis_gamma)) NULL else as.numeric(louis_gamma),
      fisher_mc_draws = as.integer(fisher_mc_draws),
      threads = as.integer(threads),
      device = as.character(device),
      seed = if (is.null(seed)) NULL else as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "bayes",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = 3L,
      max_C = 64L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = TRUE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
gva <- function(K = 16L, steps = 600L, lr = 0.04, S = 1000L,
                cov = c("auto", "full", "diag"), se = c("auto", "schur", "cond"),
                polish = 40L,
                threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.ir::graph_method_dots("gva", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  jaba.ir::graph_method(
    name = "gva",
    objective = NULL,
    integral = NULL,
    args = list(
      K = as.integer(K),
      steps = as.integer(steps),
      lr = as.numeric(lr),
      S = as.integer(S),
      cov = cov,
      se = se,
      polish = as.integer(polish),
      threads = as.integer(threads),
      device = as.character(device),
      seed = if (is.null(seed)) NULL else as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "vi",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = Inf,
      max_C = 1L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = FALSE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
iwvi <- function(K = 16L, batch = 500L, steps = 800L, lr = 0.04, S = 1000L,
                 cov = c("auto", "full", "diag"), se = c("auto", "schur", "cond"),
                 polish = 40L,
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.ir::graph_method_dots("iwvi", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  jaba.ir::graph_method(
    name = "iwvi",
    objective = NULL,
    integral = NULL,
    args = list(
      K = as.integer(K),
      batch = as.integer(batch),
      steps = as.integer(steps),
      lr = as.numeric(lr),
      S = as.integer(S),
      cov = cov,
      se = se,
      polish = as.integer(polish),
      threads = as.integer(threads),
      device = as.character(device),
      seed = if (is.null(seed)) NULL else as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "vi",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = Inf,
      max_C = 1L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = FALSE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
gvaq <- function(points = 15L, maxiter = 300L, S = 1000L,
                 cov = c("auto", "full", "diag"), se = c("schur", "naive"),
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.ir::graph_method_dots("gvaq", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  jaba.ir::graph_method(
    name = "gvaq",
    objective = NULL,
    integral = NULL,
    args = list(
      gh_points = as.integer(points),
      maxiter = as.integer(maxiter),
      S = as.integer(S),
      cov = cov,
      se = se,
      threads = as.integer(threads),
      device = as.character(device),
      seed = if (is.null(seed)) NULL else as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "vi",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = Inf,
      max_C = 1L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = FALSE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
amvi <- function(points = 15L, hidden = 64L, steps = 400L, batch = 256L,
                 lr = 0.02, polish = 30L, S = 1000L,
                 cov = c("auto", "full", "diag"), se = c("schur", "naive"),
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.ir::graph_method_dots("amvi", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  jaba.ir::graph_method(
    name = "amvi",
    objective = NULL,
    integral = NULL,
    args = list(
      gh_points = as.integer(points),
      hidden = as.integer(hidden),
      steps = as.integer(steps),
      batch = as.integer(batch),
      lr = as.numeric(lr),
      polish = as.integer(polish),
      S = as.integer(S),
      cov = cov,
      se = se,
      threads = as.integer(threads),
      device = as.character(device),
      seed = if (is.null(seed)) NULL else as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "vi",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = Inf,
      max_C = 1L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = FALSE
    )
  )
}

#' @rdname jaba_torch_methods
#' @param name Registered Python solver name (for `torch_solver()`).
#' @param file Optional path to an external `.py` plugin file registering `name` via
#'   `@jaba_py.engine.register_solver(name)`. Automatically reloaded when modified on disk.
#' @param mode Inference mode metadata for `jaba.ir`: `"vi"`, `"bayes"`, or `"point"`.
#' @param max_d_theta Maximum continuous Layer 1 dimension supported by the plugin (default `Inf`).
#' @param max_C Maximum discrete Layer 1 states supported by the plugin (default `1L`).
#' @param max_dim_h Maximum Layer 3 hyperparameter dimension supported (default `15L`).
#' @param has_marginal_lik Logical; whether the plugin returns a valid marginal log-likelihood.
#' @export
torch_solver <- function(name, file = NULL, ...,
                         mode = c("vi", "bayes", "point"),
                         max_d_theta = Inf, max_C = 1L, max_dim_h = 15L,
                         has_marginal_lik = FALSE,
                         threads = 1L, device = "cpu", seed = NULL, python = NULL) {
  if (!is.character(name) || length(name) != 1L || !nzchar(name)) {
    stop("torch_solver(): `name` must be a non-empty single character string", call. = FALSE)
  }
  mode <- match.arg(mode)
  solver_file <- NULL
  if (!is.null(file)) {
    if (!is.character(file) || length(file) != 1L || !file.exists(file)) {
      stop(sprintf("torch_solver(): external Python file not found: %s", as.character(file)[1]), call. = FALSE)
    }
    solver_file <- normalizePath(file, winslash = "/", mustWork = TRUE)
  }
  extra <- list(...)
  if ("objective" %in% names(extra)) {
    stop("torch_solver(): `objective` is not supported", call. = FALSE)
  }
  base_args <- list(
    solver_name = name,
    solver_file = solver_file,
    threads = as.integer(threads),
    device = as.character(device),
    seed = if (is.null(seed)) NULL else as.integer(seed),
    python = python
  )
  jaba.ir::graph_method(
    name = "torch_solver",
    objective = NULL,
    integral = NULL,
    args = c(base_args, extra),
    capabilities = list(
      mode = mode,
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = max_d_theta,
      max_C = as.integer(max_C),
      max_dim_h = as.integer(max_dim_h),
      supports_fix_integrated = TRUE,
      has_marginal_lik = isTRUE(has_marginal_lik)
    )
  )
}

# Read Fortran-order little-endian float64 arrays from companion result.bin
read_result_bin <- function(bin_path, manifest) {
  out <- list()
  if (is.null(manifest) || length(manifest) == 0L || !file.exists(bin_path)) return(out)
  con <- file(bin_path, "rb")
  tryCatch({
    for (nm in names(manifest)) {
      info <- manifest[[nm]]
      nb <- as.numeric(info$nbytes)
      cnt <- as.integer(nb / 8)
      seek(con, where = as.numeric(info$offset), origin = "start")
      vals <- if (cnt > 0L) readBin(con, what = "double", n = cnt, size = 8L, endian = "little") else numeric(0)
      shp <- as.integer(unlist(info$shape, use.names = FALSE))
      if (length(shp) >= 2L) {
        dim(vals) <- shp
      }
      out[[nm]] <- vals
    }
  }, finally = close(con))
  out
}

# Core runner shared by cvb(), gva(), and iwvi()
torch_fit_graph_core <- function(method, g) {
  view <- jaba.ir::graph_gllvam_view(g)
  jaba.ir::graph_gllvam_validate(view, method)

  a <- method$args
  mname <- method$name
  # Draw a fresh 31-bit seed from R's active RNG stream when seed is NULL (SimDesign / set.seed compatible!)
  resolved_seed <- if (is.null(a$seed)) sample.int(.Machine$integer.max, 1L) else as.integer(a$seed)

  work_dir <- file.path(tempdir(), sprintf("jaba_py_%d_%d", Sys.getpid(), next_req_id()))
  dir.create(work_dir, recursive = TRUE, showWarnings = FALSE)
  # Note: worker_send_request kills worker on interrupt/timeout BEFORE this on.exit runs (Windows lock-safe)
  on.exit(unlink(work_dir, recursive = TRUE, force = TRUE), add = TRUE)

  t_exp0 <- proc.time()[["elapsed"]]
  spec_obj <- jaba.ir::graph_gllvam_spec(g, out_dir = work_dir, allow_3pl = TRUE)
  export_sec <- proc.time()[["elapsed"]] - t_exp0

  out_json <- file.path(work_dir, "result.json")
  out_bin <- file.path(work_dir, "result.bin")
  req_method <- if (identical(mname, "torch_solver")) as.character(a$solver_name) else mname
  solver_file <- if (identical(mname, "torch_solver")) a$solver_file else NULL
  py_args <- Filter(Negate(is.null), a[setdiff(names(a), c("python", "solver_name", "solver_file"))])
  py_args$seed <- resolved_seed

  req <- list(
    cmd = "fit",
    method = req_method,
    solver_file = solver_file,
    spec = normalizePath(spec_obj$spec_path, winslash = "/", mustWork = TRUE),
    data = normalizePath(spec_obj$bin_path, winslash = "/", mustWork = TRUE),
    out = normalizePath(out_json, winslash = "/", mustWork = FALSE),
    out_bin = normalizePath(out_bin, winslash = "/", mustWork = FALSE),
    args = py_args
  )

  t_ipc0 <- proc.time()[["elapsed"]]
  reply <- worker_send_request(req, threads = a$threads %||% 1L, python = a$python)
  ipc_sec <- proc.time()[["elapsed"]] - t_ipc0

  res <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  arrays <- read_result_bin(out_bin, res$result_manifest)
  par_names <- as.character(res$par_names %||% character(0))
  p <- length(par_names)

  est <- if (p > 0L) stats::setNames(as.numeric(arrays$estimate), par_names) else stats::setNames(numeric(0), character(0))
  sd_v <- if (p > 0L) stats::setNames(as.numeric(arrays$sd), par_names) else stats::setNames(numeric(0), character(0))
  vc <- if (p == 0L) {
    matrix(numeric(0), 0L, 0L)
  } else {
    M_vc <- matrix(as.numeric(arrays$vcov), nrow = p, ncol = p)
    rownames(M_vc) <- colnames(M_vc) <- par_names
    M_vc
  }
  draws <- if (p == 0L) {
    matrix(numeric(0), nrow = as.integer(py_args$S %||% 0L), ncol = 0L)
  } else {
    D <- arrays$draws
    if (!is.matrix(D)) D <- matrix(as.numeric(D), ncol = p)
    colnames(D) <- par_names
    D
  }

  unit_scores <- NULL
  if (!is.null(arrays$unit_mean) && length(arrays$unit_mean) > 0L) {
    um <- arrays$unit_mean
    us <- arrays$unit_sd
    if (!is.matrix(um)) um <- matrix(as.numeric(um), ncol = 1L)
    if (!is.matrix(us)) us <- matrix(as.numeric(us), ncol = ncol(um))
    unit_scores <- list(mean = um, sd = us)
  }

  # Save parameter shapes from spec so fit_values()/fit_worlds() reconstruct 2D+ arrays accurately
  par_shapes <- list()
  for (blk in c(spec_obj$spec$layer3_h, spec_obj$spec$layer2_u)) {
    par_shapes[[blk$var]] <- as.integer(blk$shape)
  }

  log_ev <- if (is.null(res$log_evidence)) NA_real_ else as.numeric(res$log_evidence)

  structure(
    list(
      method = mname,
      view = spec_obj$view,
      par_shapes = par_shapes,
      l1_cont_specs = spec_obj$spec$layer1_cont,
      estimate = est,
      sd = sd_v,
      vcov = vc,
      draws = draws,
      unit_scores = unit_scores,
      log_lik = log_ev,
      converged = isTRUE(res$converged),
      convergence = if (isTRUE(res$converged)) 0L else 1L,
      diagnostics = c(
        res$diagnostics,
        list(export_sec = export_sec, ipc_sec = ipc_sec, rss_mb = reply$rss_mb)
      )
    ),
    class = "jaba_torch_fit"
  )
}

fit_graph.jaba_method_cvb  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_gva  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_iwvi <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_gvaq <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_amvi <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_torch_solver <- function(method, g) torch_fit_graph_core(method, g)
