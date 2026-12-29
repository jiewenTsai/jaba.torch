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
gvaq <- function(points = 15L, maxiter = NULL, S = 1000L,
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
      maxiter = if (is.null(maxiter)) NULL else as.integer(maxiter),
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

.solver_registry <- new.env(parent = emptyenv())

.resolve_solver_file <- function(name, file = NULL, code = NULL) {
  if (!is.null(file) && !is.null(code)) {
    stop("Provide either `file` or `code`, not both", call. = FALSE)
  }
  if (!is.null(code)) {
    if (!is.character(code) || length(code) == 0L) {
      stop("`code` must be a non-empty character vector of Python source lines", call. = FALSE)
    }
    tmp <- file.path(tempdir(), sprintf("jaba_solver_%s_%d.py", gsub("[^A-Za-z0-9_]", "_", name), Sys.getpid()))
    writeLines(code, tmp, useBytes = TRUE)
    return(normalizePath(tmp, winslash = "/", mustWork = TRUE))
  }
  if (!is.null(file)) {
    if (!is.character(file) || length(file) != 1L || !file.exists(file)) {
      stop(sprintf("External Python solver file not found: %s", as.character(file)[1]), call. = FALSE)
    }
    return(normalizePath(file, winslash = "/", mustWork = TRUE))
  }
  if (exists(name, envir = .solver_registry, inherits = FALSE)) {
    return(get(name, envir = .solver_registry, inherits = FALSE)$file)
  }
  NULL
}

#' Plugin API for custom PyTorch solvers in `jaba.torch`
#'
#' Load and call custom Python/PyTorch inference algorithms (registered via
#' `@jaba_py.plugin.solver(name)`) directly on any certified `jaba.ir` GLLVAM graph:
#' - `register_torch_solver()`: register a `.py` plugin file (or inline `code`) once and
#'   receive a reusable R method constructor that works identically to `gvaq()` / `cvb()`.
#' - `torch_solver()`: construct a `jaba_method` for a built-in or external plugin solver.
#' - `list_torch_solvers()`: list all built-in, loaded, and R-registered solver names.
#' - `use_torch_solver_template()`: write a clean, runnable plugin `.py` starter file.
#'
#' External plugin files are automatically hot-reloaded whenever their mtime changes on disk.
#'
#' @param name Registered Python solver name.
#' @param file Optional path to an external `.py` plugin file.
#' @param code Optional character vector of inline Python source code (alternative to `file`).
#' @param ... Default or per-call solver-specific keyword arguments forwarded to Python.
#' @param mode Inference mode metadata for `jaba.ir`: `"vi"`, `"bayes"`, or `"point"`.
#' @param max_d_theta Maximum continuous Layer 1 dimension supported by the plugin (default `Inf`).
#' @param max_C Maximum discrete Layer 1 states supported by the plugin (default `1L`).
#' @param max_dim_h Maximum Layer 3 hyperparameter dimension supported (default `15L`).
#' @param has_marginal_lik Logical; whether the plugin returns a valid marginal log-likelihood.
#' @param threads CPU threads for the persistent Python worker (default `1L`).
#' @param device Compute device (`"cpu"` or `"cuda"`).
#' @param seed Optional integer RNG seed.
#' @param python Optional explicit path to a Python executable.
#' @param path File path where `use_torch_solver_template()` writes the starter `.py` file.
#' @param overwrite Logical; overwrite existing file in `use_torch_solver_template()`.
#' @name jaba_torch_plugins
#' @export
torch_solver <- function(name, file = NULL, code = NULL, ...,
                         mode = c("vi", "bayes", "point"),
                         max_d_theta = Inf, max_C = 1L, max_dim_h = 15L,
                         has_marginal_lik = FALSE,
                         threads = 1L, device = "cpu", seed = NULL, python = NULL) {
  if (!is.character(name) || length(name) != 1L || !nzchar(name)) {
    stop("torch_solver(): `name` must be a non-empty single character string", call. = FALSE)
  }
  reg <- if (exists(name, envir = .solver_registry, inherits = FALSE)) {
    get(name, envir = .solver_registry, inherits = FALSE)
  } else {
    NULL
  }
  mode <- if (missing(mode) && !is.null(reg)) reg$mode else match.arg(mode)
  if (missing(max_d_theta) && !is.null(reg)) max_d_theta <- reg$max_d_theta
  if (missing(max_C) && !is.null(reg)) max_C <- reg$max_C
  if (missing(max_dim_h) && !is.null(reg)) max_dim_h <- reg$max_dim_h
  if (missing(has_marginal_lik) && !is.null(reg)) has_marginal_lik <- reg$has_marginal_lik

  solver_file <- .resolve_solver_file(name, file = file, code = code)
  extra <- list(...)
  if (!is.null(reg) && length(reg$defaults) > 0L) {
    merged <- reg$defaults
    for (nm in names(extra)) merged[[nm]] <- extra[[nm]]
    extra <- merged
  }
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

#' @rdname jaba_torch_plugins
#' @export
register_torch_solver <- function(name, file = NULL, code = NULL, ...,
                                  mode = c("vi", "bayes", "point"),
                                  max_d_theta = Inf, max_C = 1L, max_dim_h = 15L,
                                  has_marginal_lik = FALSE) {
  if (!is.character(name) || length(name) != 1L || !nzchar(name)) {
    stop("register_torch_solver(): `name` must be a non-empty single character string", call. = FALSE)
  }
  mode <- match.arg(mode)
  solver_file <- .resolve_solver_file(name, file = file, code = code)
  if (is.null(solver_file)) {
    stop("register_torch_solver(): supply either `file` or `code`", call. = FALSE)
  }
  defaults <- list(...)
  assign(
    name,
    list(
      name = name,
      file = solver_file,
      defaults = defaults,
      mode = mode,
      max_d_theta = max_d_theta,
      max_C = as.integer(max_C),
      max_dim_h = as.integer(max_dim_h),
      has_marginal_lik = isTRUE(has_marginal_lik)
    ),
    envir = .solver_registry
  )
  # Return a clean ready-to-call method constructor (e.g., my_algo(steps = 200))
  function(..., threads = 1L, device = "cpu", seed = NULL, python = NULL) {
    torch_solver(
      name = name,
      ...,
      threads = threads,
      device = device,
      seed = seed,
      python = python
    )
  }
}

#' @rdname jaba_torch_plugins
#' @export
list_torch_solvers <- function(python = NULL) {
  built_in <- c("amvi", "cvb", "gva", "gvaq", "iwvi")
  r_reg <- ls(envir = .solver_registry, all.names = FALSE)
  worker_solvers <- character(0)
  if (jaba_py_available(python)) {
    rep <- tryCatch(worker_send_request(list(cmd = "ping"), threads = 1L, python = python), error = function(e) NULL)
    if (is.list(rep) && !is.null(rep$solvers)) {
      worker_solvers <- as.character(unlist(rep$solvers, use.names = FALSE))
    }
  }
  sort(unique(c(built_in, worker_solvers, r_reg)))
}

#' @rdname jaba_torch_plugins
#' @export
use_torch_solver_template <- function(path, name = "my_solver", overwrite = FALSE) {
  if (file.exists(path) && !isTRUE(overwrite)) {
    stop(sprintf("File already exists: %s (pass overwrite = TRUE to replace)", path), call. = FALSE)
  }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  lines <- c(
    sprintf('"""Custom jaba.torch / pyjaba plugin solver: %s"""', name),
    "import time",
    "import numpy as np",
    "import torch",
    "from scipy import optimize",
    "from jaba_py.plugin import (",
    "    solver, adaptive_maxiter, init_params, unpack_params,",
    "    gh_1d, phi_dim, unpack_variational,",
    "    elbo_1d_gh, schur_vcov, unit_scores, pack_fit_result,",
    ")",
    "",
    sprintf('@solver("%s")', name),
    sprintf("def solve_%s(eng, gh_points=15, maxiter=None, S_draws=1000, seed=1, **_):", gsub("[^A-Za-z0-9_]", "_", name)),
    "    t0 = time.perf_counter()",
    "    rng = np.random.default_rng(int(seed))",
    "    full_cov = 1 < eng.d_theta <= 8",
    "    r_phi = phi_dim(eng.d_theta, full_cov)",
    "    p_psi = eng.q_u + eng.dim_h",
    "    eff_maxiter = adaptive_maxiter(eng, full_cov) if maxiter is None else int(maxiter)",
    "    gh_x, gh_w = gh_1d(gh_points, eng.device)",
    "",
    "    def neg_elbo(psi_t, phi_t):",
    "        p_e, lp_u, lp_h = unpack_params(eng, psi_t)",
    "        mu, lsd, L = unpack_variational(phi_t, eng.d_theta, full_cov)",
    "        u_elbo = elbo_1d_gh(eng, mu, lsd, L, p_e, gh_x, gh_w)",
    "        return -(torch.where(eng.has_obs_unit, u_elbo, torch.zeros_like(u_elbo)).sum() + lp_u + lp_h)",
    "",
    "    u0, h0 = init_params(eng)",
    "    phi0 = np.zeros((eng.n_units, r_phi))",
    "    phi0[:, eng.d_theta : 2 * eng.d_theta] = -0.35",
    "    x0 = np.concatenate([u0, h0, phi0.reshape(-1)])",
    "",
    "    def fg(x):",
    "        pt = torch.tensor(x[:p_psi], dtype=torch.float64, device=eng.device, requires_grad=True)",
    "        ph = torch.tensor(x[p_psi:].reshape(eng.n_units, r_phi), dtype=torch.float64, device=eng.device, requires_grad=True)",
    "        loss = neg_elbo(pt, ph)",
    "        gp, gph = torch.autograd.grad(loss, (pt, ph))",
    "        return float(loss.item()), np.concatenate([gp.detach().cpu().numpy(), gph.detach().cpu().numpy().reshape(-1)])",
    "",
    "    res = optimize.minimize(fg, x0, method='L-BFGS-B', jac=True, options={'maxiter': eff_maxiter, 'gtol': 1e-5})",
    "    psi_hat = res.x[:p_psi].copy()",
    "    phi_hat = res.x[p_psi:].reshape(eng.n_units, r_phi).copy()",
    "    draws_u, draws_h, se_meta = schur_vcov(eng, neg_elbo, psi_hat, phi_hat, S_draws, rng)",
    "    with torch.no_grad():",
    "        mu_d, _, L_d = unpack_variational(torch.tensor(phi_hat, device=eng.device), eng.d_theta, full_cov)",
    "    u_m, u_s = unit_scores(eng, mu_d, L_d, torch.tensor(psi_hat[:eng.q_u], device=eng.device), torch.tensor(psi_hat[eng.q_u:], device=eng.device))",
    "    return pack_fit_result(",
    "        eng, psi_hat, log_evidence=-float(res.fun), converged=bool(res.success),",
    "        draws_u=draws_u, draws_h=draws_h, unit_mean=u_m, unit_sd=u_s,",
    sprintf("        diagnostics={'method': '%s', 'fit_sec': time.perf_counter() - t0, 'maxiter_used': eff_maxiter, **se_meta},", name),
    "    )"
  )
  writeLines(lines, path, useBytes = TRUE)
  invisible(normalizePath(path, winslash = "/", mustWork = TRUE))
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

  if (length(reply$warnings) > 0L) {
    for (w in as.character(unlist(reply$warnings, use.names = FALSE))) {
      warning(w, call. = FALSE)
    }
  }

  res <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  if (isTRUE(res$diagnostics$hit_maxiter)) {
    warning(
      sprintf(
        "%s() reached maxiter = %d without full convergence (max_grad = %.2e); consider increasing `maxiter`",
        req_method,
        as.integer(res$diagnostics$maxiter_used %||% NA_integer_),
        as.numeric(res$diagnostics$max_grad %||% NA_real_)
      ),
      call. = FALSE
    )
  }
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
