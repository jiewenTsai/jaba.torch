# Method constructors (`cvb()`, `mml()`, `iwvi()`)
# and `fit_graph()` S3 dispatchers for jaba.torch v1.0.0.
# Each constructor calls jaba.graph::graph_method() directly at top level so method$call is captured accurately.

#' PyTorch-based GLLVAM inference methods for `fit()`
#'
#' Construct method specifications for [jaba.graph::fit()] over a [jaba.graph::jaba_graph()]:
#' - `cvb()`: collapsed variational Bayes in three layers. The latent variables of the units are integrated out
#'   (adaptive Gauss-Hermite quadrature, or a sum over classes). The shared parameters then get a normal
#'   approximation, centred where its expected gradient is zero (the mode when these steps do not converge, see
#'   `mean_corrected` in the diagnostics), with the curvature there. The hyperparameters are integrated on a grid
#'   or by Pareto-smoothed importance sampling. It is not the CVB algorithm for topic models.
#' - `mml()`: marginal maximum likelihood. The same integrals as `cvb()`, but the parameters are at one point and have no
#'   priors, so `logLik()`, `AIC()`, `BIC()` and `anova()` work. All parameters move together, with the gradient that the E
#'   step of EM gives. At most three continuous latent variables for each unit; classes too. A model in which one parameter is
#'   the mean or the sd of another one needs `cvb()`.
#' - `iwvi()`: unified Importance-Weighted Variational Inference (Domke & Sheldon 2018;
#'   non-amortized / auto-decoding). Supports `rule = "mc"` (scales to `d_theta > 3`,
#'   minibatchable; `K = 1L` recovers MC-GVA ELBO) and `rule = "gh"` (deterministic
#'   Gauss-Hermite quadrature; `K = 1L` gives each unit the normal distribution that natural gradient steps find, for any
#'   number of latent variables; `K > 1L`, for `d_theta <= 3`, gives deterministic importance-weighted GH-VI).
#'
#' To add a method of your own, see [register_torch_solver()] and the three commented plugins in
#' `system.file("plugins", package = "jaba.torch")`.
#'
#' @param n_points Quadrature points per continuous Layer 1 dimension (default `11L`, at least 3 for `cvb()`).
#'   When all units can share one grid, its spacing is such that this many points cover the narrowest posterior.
#' @param outer_method Layer 3 outer integration rule: `"auto"` (AGHQ for 1-3D, PSIS for 4-15D),
#'   `"aghq"`, or `"psis"`.
#' @param outer_n_points Quadrature points per Layer 3 dimension when using `"aghq"` (default `5L`).
#' @param draws Number of posterior draws (default `1000L`).
#' @param outer_draws Number of antithetic PSIS proposal draws for Layer 3 (default `800L`).
#' @param k_stop Vehtari Pareto-k hard stop for PSIS (default `0.7`).
#' @param K Importance samples per unit for `iwvi()`: 1 is the Gaussian variational approximation. By default 64, and 16 for Adam and
#'   for `rule = "gh"`.
#' @param rule Nodes for `iwvi()`. `"mc"` (default), for any number of latent dimensions: with a predictor that is linear in them,
#'   natural gradient steps give the normal distribution of each unit, and the parameters are then found on quasi-random nodes
#'   with importance weights. For another predictor, or when `batch_size` or `lr` is given, Adam with new nodes in every step.
#'   `"gh"`: Gauss-Hermite nodes, for at most 3 dimensions unless `K = 1`.
#' @param amortized A neural network returns the normal distribution of each unit. It uses the bound of
#'   `rule = "gh"` with `K = 1`.
#' @param max_iter Largest number of iterations. By default 800 steps of Adam, 400 for `rule = "gh"` with `K > 1`,
#'   and 500 for the other ways and for `mml()`.
#' @param batch_size,lr For `rule = "mc"` and `amortized` only: units per step of Adam (default 500, 0 takes all) and its
#'   learning rate (default 0.04).
#' @param hidden,polish For `amortized` only: width of the network (default 64), and iterations of L-BFGS-B after Adam that
#'   free the distributions of the units from it (default 40).
#' @param cov Normal distribution of a unit: `"full"` or `"diag"`. `"auto"` is `"full"`, except above 8 latent variables with
#'   `rule = "mc"`.
#' @param se Standard errors of `iwvi()`: `"schur"` lets the distributions of the units move with the parameters (`K = 1`),
#'   `"cond"` holds them, `"qmc"` uses many quasi-random nodes (`rule = "mc"` with `K > 1`).
#'   An argument that the chosen way does not use is an error.
#' @param num_threads CPU threads for the persistent Python worker (default `1L`, fork/simulation-safe).
#' @param device Compute device: `"cpu"` (default) or `"cuda"`.
#' @param seed Optional integer RNG seed. When `NULL` (default), draws a fresh 31-bit seed from
#'   R's active RNG stream (integrating cleanly with `set.seed()`, `SimDesign`, and `future.seed`).
#' @param curvature Layer 2 curvature matrix for `cvb()`: `"auto"` (defaults to observed sparse
#'   `"hessian"` for classical `jaba.graph` graphs), `"hessian"`, `"ggn"`, `"louis_ggn"`
#'   (colored matrix-free Louis-corrected GGN with automatic `"fisher_mc"` fallback if non-PD),
#'   or `"fisher_mc"` (Monte Carlo expected marginal Fisher).
#' @param louis_gamma Optional explicit damping factor in `(0, 1]` for `curvature = "louis_ggn"`.
#' @param fisher_draws Integer number of simulated replicate datasets for `curvature = "fisher_mc"`
#'   (default `32L`).
#' @param python Optional explicit path to a Python executable.
#' @param ... Unused; passing `objective` raises an error.
#' @return A `jaba_method` object for [jaba.graph::fit()].
#' @name jaba_torch_methods
NULL

.normalize_compile_arg <- function(compile) {
  if (is.logical(compile) && length(compile) == 1L && !is.na(compile)) {
    return(if (isTRUE(compile)) "on" else "off")
  }
  match.arg(as.character(compile)[1L], c("auto", "off", "on"))
}

#' @rdname jaba_torch_methods
#' @export
cvb <- function(n_points = 11L, outer_method = c("auto", "aghq", "psis"),
                outer_n_points = 5L, draws = 1000L, outer_draws = 800L, k_stop = 0.7,
                curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"),
                louis_gamma = NULL, fisher_draws = 32L,
                sparse_curvature = c("auto", "on", "off"),
                align = FALSE, compile = "auto",
                num_threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("cvb", ...)
  outer_method <- match.arg(outer_method)
  curvature <- match.arg(curvature)
  sparse_curvature <- match.arg(sparse_curvature)
  compile <- .normalize_compile_arg(compile)
  jaba.graph::graph_method(
    name = "cvb",
    objective = NULL,
    integral = NULL,
    args = list(
      n_points = as.integer(n_points),
      outer_method = outer_method,
      outer_n_points = as.integer(outer_n_points),
      draws = as.integer(draws),
      outer_draws = as.integer(outer_draws),
      k_stop = as.numeric(k_stop),
      curvature = curvature,
      louis_gamma = if (is.null(louis_gamma)) NULL else as.numeric(louis_gamma),
      fisher_draws = as.integer(fisher_draws),
      sparse_curvature = sparse_curvature,
      align = isTRUE(align),
      compile = compile,
      num_threads = as.integer(num_threads),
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
mml <- function(n_points = 11L, max_iter = NULL, draws = 1000L, compile = "auto",
                num_threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("mml", ...)
  jaba.graph::graph_method(
    name = "mml",
    objective = "ml",
    integral = NULL,
    args = list(
      n_points = as.integer(n_points),
      max_iter = if (!is.null(max_iter)) as.integer(max_iter),
      draws = as.integer(draws),
      compile = .normalize_compile_arg(compile),
      num_threads = as.integer(num_threads),
      device = as.character(device),
      seed = if (!is.null(seed)) as.integer(seed),
      python = python
    ),
    capabilities = list(
      mode = "point",
      supports_actions = "integrate_out",
      supports_crossed_mixed = FALSE,
      requires_gllvam = TRUE,
      max_d_theta = 3L,
      max_C = 64L,
      max_dim_h = Inf,
      supports_fix_integrated = TRUE,
      one_objective = TRUE,
      has_marginal_lik = TRUE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
iwvi <- function(K = NULL, rule = NULL, n_points = NULL, batch_size = NULL,
                 max_iter = NULL, lr = NULL, draws = 1000L,
                 cov = c("auto", "full", "diag"), se = c("auto", "schur", "cond", "qmc"),
                 polish = NULL, amortized = FALSE, hidden = NULL, align = FALSE, compile = "auto",
                 num_threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  if ("optimizer" %in% names(list(...))) stop("iwvi(): there is no `optimizer`: rule = \"mc\" uses Adam, rule = \"gh\" uses L-BFGS-B.", call. = FALSE)
  jaba.graph::graph_method_dots("iwvi", ...)
  amortized <- isTRUE(amortized)
  rule <- if (is.null(rule)) if (amortized) "gh" else "mc" else match.arg(rule, c("mc", "gh"))
  K <- as.integer(K %||% if (amortized) 1L else if (rule == "gh") 16L)
  if (length(K) == 0L) K <- NULL
  if (rule == "mc" && !is.null(n_points)) stop("iwvi(rule = \"mc\") does not use `n_points`.", call. = FALSE)
  whole <- \(x) if (!is.null(x)) as.integer(x)
  jaba.graph::graph_method(
    name = "iwvi",
    objective = NULL,
    integral = NULL,
    args = list(
      K = K,
      rule = rule,
      n_points = whole(n_points),
      batch_size = whole(batch_size),
      max_iter = whole(max_iter),
      lr = if (!is.null(lr)) as.numeric(lr),
      draws = as.integer(draws),
      cov = match.arg(cov),
      se = match.arg(se),
      polish = whole(polish),
      amortized = amortized,
      hidden = whole(hidden),
      align = isTRUE(align),
      compile = .normalize_compile_arg(compile),
      num_threads = as.integer(num_threads),
      device = as.character(device),
      seed = whole(seed),
      python = python
    ),
    capabilities = list(
      mode = "vi",
      supports_actions = "integrate_out",
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      max_d_theta = if (rule == "gh" && isTRUE(K > 1L)) 3L else Inf,
      max_C = 1L,
      max_dim_h = Inf,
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
#' `@jaba_py.plugin.solver(name)`) directly on any certified `jaba.graph` GLLVAM graph:
#' - `register_torch_solver()`: register a `.py` plugin file (or inline `code`) once and
#'   receive a reusable R method constructor that works like `cvb()`.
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
#' @param mode Inference mode metadata for `jaba.graph`: `"vi"`, `"bayes"`, or `"point"`.
#' @param max_d_theta Maximum continuous Layer 1 dimension supported by the plugin (default `Inf`).
#' @param max_C Maximum discrete Layer 1 states supported by the plugin (default `1L`).
#' @param max_dim_h Maximum Layer 3 hyperparameter dimension supported (default `15L`).
#' @param has_marginal_lik Logical; whether the plugin returns a valid marginal log-likelihood.
#' @param num_threads CPU threads for the persistent Python worker (default `1L`).
#' @param device Compute device (`"cpu"` or `"cuda"`).
#' @param seed Optional integer RNG seed.
#' @param python Optional explicit path to a Python executable.
#' @param path File path where `use_torch_solver_template()` writes the starter `.py` file.
#' @param kind Template tier for `use_torch_solver_template()`: `"objective"` (Tier 1, 10 lines,
#'   write only the per-unit variational objective), `"optimizer"` (Tier 2, custom PyTorch Adam loop
#'   using `VariationalProblem`), or `"neural"` (Tier 2, custom PyTorch MLP amortized encoder).
#' @param overwrite Logical; overwrite existing file in `use_torch_solver_template()`.
#' @name jaba_torch_plugins
#' @export
torch_solver <- function(name, file = NULL, code = NULL, ...,
                         mode = c("vi", "bayes", "point"),
                         max_d_theta = Inf, max_C = 1L, max_dim_h = 15L,
                         has_marginal_lik = FALSE,
                         num_threads = 1L, device = "cpu", seed = NULL, python = NULL) {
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
    num_threads = as.integer(num_threads),
    device = as.character(device),
    seed = if (is.null(seed)) NULL else as.integer(seed),
    python = python
  )
  jaba.graph::graph_method(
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
  # Return a clean ready-to-call method constructor (e.g., my_algo(max_iter = 200))
  function(..., num_threads = 1L, device = "cpu", seed = NULL, python = NULL) {
    torch_solver(
      name = name,
      ...,
      num_threads = num_threads,
      device = device,
      seed = seed,
      python = python
    )
  }
}

#' @rdname jaba_torch_plugins
#' @export
list_torch_solvers <- function(python = NULL) {
  built_in <- c("cvb", "iwvi", "mml")
  r_reg <- ls(envir = .solver_registry, all.names = FALSE)
  worker_solvers <- character(0)
  if (jaba_py_available(python)) {
    rep <- tryCatch(worker_send_request(list(cmd = "ping"), num_threads = 1L, python = python), error = function(e) NULL)
    if (is.list(rep) && !is.null(rep$solvers)) {
      worker_solvers <- as.character(unlist(rep$solvers, use.names = FALSE))
    }
  }
  sort(unique(c(built_in, worker_solvers, r_reg)))
}

#' @rdname jaba_torch_plugins
#' @export
use_torch_solver_template <- function(path, name = "my_solver",
                                      kind = c("objective", "optimizer", "neural"),
                                      overwrite = FALSE) {
  kind <- match.arg(kind)
  if (file.exists(path) && !isTRUE(overwrite)) {
    stop(sprintf("File already exists: %s (pass overwrite = TRUE to replace)", path), call. = FALSE)
  }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  fn_id <- gsub("[^A-Za-z0-9_]", "_", name)

  lines <- if (kind == "objective") {
    c(
      sprintf('"""Tier-1 jaba.torch plugin (write only the per-unit objective): %s"""', name),
      "from jaba_py.plugin import variational_objective",
      "",
      sprintf('@variational_objective("%s", se="schur")', name),
      sprintf("def %s_obj(ctx):", fn_id),
      "    # Available on `ctx`:",
      "    #   ctx.params, ctx.log_prior, ctx.mu, ctx.L, ctx.kl_neg",
      "    #   ctx.elbo_1d_gh(), ctx.eta_moments(), ctx.sample_z(K), ctx.log_joint(z)",
      "    return ctx.elbo_1d_gh()"
    )
  } else if (kind == "optimizer") {
    c(
      sprintf('"""Tier-2 jaba.torch plugin (custom PyTorch optimizer loop): %s"""', name),
      "import time",
      "import torch",
      "from jaba_py.plugin import solver, VariationalProblem",
      "",
      sprintf('@solver("%s")', name),
      sprintf("def solve_%s(eng, max_iter=300, lr=0.03, draws=1000, seed=1):", fn_id),
      "    t0 = time.perf_counter()",
      "    prob = VariationalProblem(eng, seed=seed)",
      "    psi, phi = prob.init_tensors(requires_grad=True)",
      "    opt = torch.optim.Adam([psi, phi], lr=float(lr))",
      "",
      "    def neg_elbo(p, ph):",
      "        ctx = prob.eval_context(p, ph)",
      "        return -ctx.sum_observed(ctx.elbo_1d_gh())",
      "",
      "    last_loss = float('nan')",
      "    for _ in range(int(max_iter)):",
      "        opt.zero_grad()",
      "        loss = neg_elbo(psi, phi)",
      "        loss.backward()",
      "        opt.step()",
      "        last_loss = float(loss.item())",
      "",
      "    return prob.finish(",
      "        psi, phi, log_evidence=-last_loss, converged=True,",
      "        se='schur', neg_obj_fn=neg_elbo, draws=draws,",
      sprintf("        diagnostics={'method': '%s', 'fit_sec': time.perf_counter() - t0, 'max_iter': int(max_iter)},", name),
      "    )"
    )
  } else {
    c(
      sprintf('"""Tier-2 jaba.torch plugin (custom PyTorch neural encoder): %s"""', name),
      "import time",
      "import torch",
      "import torch.nn as nn",
      "from jaba_py.plugin import solver, VariationalProblem",
      "",
      sprintf('@solver("%s")', name),
      sprintf("def solve_%s(eng, hidden=64, max_iter=300, lr=0.02, draws=1000, seed=1):", fn_id),
      "    t0 = time.perf_counter()",
      "    torch.manual_seed(int(seed))",
      "    prob = VariationalProblem(eng, seed=seed)",
      "    X = prob.encoder_features()",
      "    psi = prob.init_psi(requires_grad=True)",
      "",
      "    encoder = nn.Sequential(",
      "        nn.Linear(X.shape[1], int(hidden), dtype=torch.float64),",
      "        nn.SiLU(),",
      "        nn.Linear(int(hidden), prob.r_phi, dtype=torch.float64),",
      "    ).to(prob.device)",
      "    opt = torch.optim.Adam([psi, *encoder.parameters()], lr=float(lr))",
      "",
      "    def neg_elbo(p, ph):",
      "        ctx = prob.eval_context(p, ph)",
      "        return -ctx.sum_observed(ctx.elbo_1d_gh())",
      "",
      "    last_loss = float('nan')",
      "    for _ in range(int(max_iter)):",
      "        opt.zero_grad()",
      "        loss = neg_elbo(psi, encoder(X))",
      "        loss.backward()",
      "        opt.step()",
      "        last_loss = float(loss.item())",
      "",
      "    phi_hat = encoder(X).detach()",
      "    return prob.finish(",
      "        psi, phi_hat, log_evidence=-last_loss, converged=True,",
      "        se='schur', neg_obj_fn=neg_elbo, draws=draws,",
      sprintf("        diagnostics={'method': '%s', 'fit_sec': time.perf_counter() - t0, 'hidden': int(hidden)},", name),
      "    )"
    )
  }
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

# Core runner shared by the methods
torch_fit_graph_core <- function(method, g) {
  view <- jaba.graph::graph_gllvam_view(g)
  jaba.graph::graph_gllvam_validate(view, method)

  a <- method$args
  mname <- method$name
  # Draw a fresh 31-bit seed from R's active RNG stream when seed is NULL (SimDesign / set.seed compatible!)
  resolved_seed <- if (is.null(a$seed)) sample.int(.Machine$integer.max, 1L) else as.integer(a$seed)

  work_dir <- file.path(tempdir(), sprintf("jaba_py_%d_%d", Sys.getpid(), next_req_id()))
  dir.create(work_dir, recursive = TRUE, showWarnings = FALSE)
  # Note: worker_send_request kills worker on interrupt/timeout BEFORE this on.exit runs (Windows lock-safe)
  on.exit(unlink(work_dir, recursive = TRUE, force = TRUE), add = TRUE)

  t_exp0 <- proc.time()[["elapsed"]]
  spec_obj <- jaba.graph::graph_gllvam_spec(g, out_dir = work_dir, allow_3pl = TRUE)
  export_sec <- proc.time()[["elapsed"]] - t_exp0

  out_json <- file.path(work_dir, "result.json")
  out_bin <- file.path(work_dir, "result.bin")
  req_method <- if (identical(mname, "torch_solver")) as.character(a$solver_name) else mname
  solver_file <- if (identical(mname, "torch_solver")) a$solver_file else NULL
  py_args <- Filter(Negate(is.null), a[setdiff(names(a), c("python", "solver_name", "solver_file", "align"))])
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
  reply <- worker_send_request(req, num_threads = a$num_threads %||% 1L, python = a$python)
  ipc_sec <- proc.time()[["elapsed"]] - t_ipc0

  if (length(reply$warnings) > 0L) {
    for (w in as.character(unlist(reply$warnings, use.names = FALSE))) {
      warning(w, call. = FALSE)
    }
  }

  res <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  if (isTRUE(res$diagnostics$hit_max_iter)) {
    warning(
      sprintf(
        "%s() reached max_iter = %d without full convergence (max_grad = %.2e); consider a larger `max_iter`",
        req_method,
        as.integer(res$diagnostics$max_iter_used %||% NA_integer_),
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
    matrix(numeric(0), nrow = as.integer(py_args$draws %||% 0L), ncol = 0L)
  } else {
    D <- arrays$draws
    if (!is.matrix(D)) D <- matrix(as.numeric(D), ncol = p)
    colnames(D) <- par_names
    D
  }

  align_info <- NULL
  if (isTRUE(a$align) && p > 0L && nrow(draws) > 1L) {
    al <- tryCatch(jaba.graph::align_draws(g, draws, chains = 1L), error = function(e) NULL)
    if (is.matrix(al)) {
      al_attr <- attr(al, "alignment")
      attr(al, "alignment") <- NULL
      draws <- al
      est <- stats::setNames(colMeans(draws), par_names)
      vc <- stats::cov(draws)
      if (!is.matrix(vc)) vc <- matrix(as.numeric(vc), nrow = p, ncol = p)
      rownames(vc) <- colnames(vc) <- par_names
      sd_v <- stats::setNames(sqrt(pmax(diag(vc), 0)), par_names)
      align_info <- c(list(applied = TRUE), if (is.list(al_attr)) al_attr else list())
    }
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
        list(
          export_sec = export_sec,
          ipc_sec = ipc_sec,
          rss_mb = reply$rss_mb,
          alignment = align_info,
          worker_threads = as.integer(a$num_threads %||% 1L),
          worker_python = a$python
        )
      )
    ),
    class = "jaba_torch_fit"
  )
}

#' Response curves with intervals from a `cvb()` fit
#'
#' Gives the linear predictor at chosen values of the latent variables, with its standard deviation and interval, and the
#' probability for a binary outcome. The interval comes from the delta method: the curve is treated as linear in the
#' parameters around the estimate. The hyperparameters are held at their mode.
#'
#' For the usual item response models the draws of the fit serve as well. Use this function for a neural predictor
#' (`nn_monotone()`, `nn_mlp()`): there, curves computed from draws of the weights are far too wide. In 6 simulated data sets
#' they were 2.3 times as wide as those of a long HMC run, and the curves of this function 1.1 to 1.2 times.
#'
#' @param fit A `jaba_graph_fit` or `jaba_torch_fit` object produced by `cvb()`.
#' @param outcome Optional character name of the outcome variable (defaults to the first outcome).
#' @param theta Optional numeric vector or matrix of latent ability values at which to evaluate
#'   predictions (defaults to the fitted posterior unit means `unit_scores$mean`).
#' @param level Credible interval probability level in `(0, 1)` (default `0.95`).
#' @return A named list of numeric arrays containing `eta_mean`, `eta_sd`, `eta_lower`,
#'   `eta_upper`, and (when applicable) `prob_mean`, `prob_lower`, `prob_upper`, or `y_sd`.
#' @export
predict_curve <- function(fit, outcome = NULL, theta = NULL, level = 0.95) {
  raw <- if (inherits(fit, "jaba_torch_fit")) {
    fit
  } else if (is.list(fit) && inherits(fit$raw, "jaba_torch_fit")) {
    fit$raw
  } else {
    stop("predict_curve(): `fit` must be a `cvb()` fit returned by jaba.torch.", call. = FALSE)
  }
  fid <- raw$diagnostics$fit_id
  if (is.null(fid) || !nzchar(as.character(fid))) {
    stop("predict_curve(): this fit has no cached Laplace state (use cvb()).", call. = FALSE)
  }
  td <- tempfile("jaba_pl_")
  dir.create(td, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(td, recursive = TRUE, force = TRUE), add = TRUE)
  out_json <- file.path(td, "pred.json")
  out_bin <- file.path(td, "pred.bin")

  th_arg <- if (is.null(theta)) {
    NULL
  } else if (is.matrix(theta)) {
    lapply(seq_len(nrow(theta)), function(i) as.numeric(theta[i, ]))
  } else {
    as.numeric(theta)
  }

  req <- list(
    cmd = "predict_curve",
    fit_id = as.character(fid),
    outcome = if (is.null(outcome)) NULL else as.character(outcome)[1L],
    theta = th_arg,
    level = as.numeric(level)[1L],
    out = normalizePath(out_json, winslash = "/", mustWork = FALSE),
    out_bin = normalizePath(out_bin, winslash = "/", mustWork = FALSE)
  )
  worker_send_request(
    req,
    num_threads = raw$diagnostics$worker_threads %||% 1L,
    python = raw$diagnostics$worker_python
  )
  meta <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  read_result_bin(out_bin, meta$result_manifest)
}

fit_graph.jaba_method_cvb  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_mml  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_iwvi <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_torch_solver <- function(method, g) torch_fit_graph_core(method, g)
