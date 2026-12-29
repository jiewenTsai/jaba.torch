# Method constructors (`cvb()`, `iwvi()`, plus thin aliases `gvaq()`, `gva()`)
# and `fit_graph()` S3 dispatchers for jaba.torch v1.0.0.
# Each constructor calls jaba.graph::graph_method() directly at top level so method$call is captured accurately.

#' PyTorch-based GLLVAM inference methods for `fit()`
#'
#' Construct method specifications for [jaba.graph::fit()] over a [jaba.graph::jaba_graph()]:
#' - `cvb()`: primary 3-layer Collapsed Variational / Quadrature-Laplace Bayes estimator
#'   (adaptive Gauss-Hermite quadrature or discrete enumeration in Layer 1, Distance-2 colored
#'   sparse Hessian / Louis-GGN / Fisher MC + RCM Cholesky in Layer 2, product AGHQ or Vehtari
#'   PSIS in Layer 3).
#' - `iwvi()`: unified Importance-Weighted Variational Inference (Domke & Sheldon 2018;
#'   non-amortized / auto-decoding). Supports `rule = "mc"` (scales to `d_theta > 3`,
#'   minibatchable; `K = 1L` recovers MC-GVA ELBO) and `rule = "gh"` (deterministic
#'   Gauss-Hermite quadrature for `d_theta <= 3`; `K = 1L` gives deterministic GVAQ,
#'   `K > 1L` gives deterministic importance-weighted GH-VI).
#' - `gvaq()` / `gva()`: thin aliases (`gvaq()` calls `iwvi(K = 1L, rule = "gh")`;
#'   `gva()` runs multi-sample MC-ELBO).
#'
#' @param points Quadrature points per continuous Layer 1 dimension (default `11L`).
#' @param outer_method Layer 3 outer integration rule: `"auto"` (AGHQ for 1-3D, PSIS for 4-15D),
#'   `"aghq"`, or `"psis"`.
#' @param outer_gh Quadrature points per Layer 3 dimension when using `"aghq"` (default `5L`).
#' @param S Number of posterior draws (default `1000L`).
#' @param M Number of antithetic PSIS proposal draws for Layer 3 (default `800L`).
#' @param k_stop Vehtari Pareto-k hard stop for PSIS (default `0.7`).
#' @param K Importance / Monte Carlo samples per unit for `iwvi()` (`K = 1L` = GVA) and `gva()`.
#' @param rule Layer 1 integration rule for `iwvi()`: `"mc"` (default, reparameterized Monte Carlo
#'   scaling to any `d_theta`) or `"gh"` (deterministic Gauss-Hermite quadrature for `d_theta <= 3`).
#' @param batch Minibatch unit count for `iwvi(rule = "mc")` (`0L` disables minibatching).
#' @param steps Maximum optimization iterations (`L-BFGS-B` iterations for `rule = "gh"` / `gvaq()`,
#'   Adam steps for `rule = "mc"` / `gva()`).
#' @param lr Initial Adam learning rate for `iwvi()`, `gva()`, or `gvaq(optimizer = "adam")`.
#' @param optimizer Optimizer for `iwvi()` / `gvaq()`: `"auto"` (`"lbfgs"` for `rule = "gh"`,
#'   `"adam"` for `rule = "mc"`), `"lbfgs"`, or `"adam"`.
#' @param threads CPU threads for the persistent Python worker (default `1L`, fork/simulation-safe).
#' @param device Compute device: `"cpu"` (default) or `"cuda"`.
#' @param seed Optional integer RNG seed. When `NULL` (default), draws a fresh 31-bit seed from
#'   R's active RNG stream (integrating cleanly with `set.seed()`, `SimDesign`, and `future.seed`).
#' @param curvature Layer 2 curvature matrix for `cvb()`: `"auto"` (defaults to observed sparse
#'   `"hessian"` for classical `jaba.graph` graphs), `"hessian"`, `"ggn"`, `"louis_ggn"`
#'   (colored matrix-free Louis-corrected GGN with automatic `"fisher_mc"` fallback if non-PD),
#'   or `"fisher_mc"` (Monte Carlo expected marginal Fisher).
#' @param louis_gamma Optional explicit damping factor in `(0, 1]` for `curvature = "louis_ggn"`.
#' @param fisher_mc_draws Integer number of simulated replicate datasets for `curvature = "fisher_mc"`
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
cvb <- function(points = 11L, outer_method = c("auto", "aghq", "psis"),
                outer_gh = 5L, S = 1000L, M = 800L, k_stop = 0.7,
                curvature = c("auto", "hessian", "ggn", "louis_ggn", "fisher_mc"),
                louis_gamma = NULL, fisher_mc_draws = 32L,
                sparse_curvature = c("auto", "on", "off"),
                align = FALSE, compile = "auto",
                threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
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
      points = as.integer(points),
      outer_method = outer_method,
      outer_gh = as.integer(outer_gh),
      S = as.integer(S),
      M = as.integer(M),
      k_stop = as.numeric(k_stop),
      curvature = curvature,
      louis_gamma = if (is.null(louis_gamma)) NULL else as.numeric(louis_gamma),
      fisher_mc_draws = as.integer(fisher_mc_draws),
      sparse_curvature = sparse_curvature,
      align = isTRUE(align),
      compile = compile,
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
iwvi <- function(K = 16L, rule = c("mc", "gh"), points = 11L, batch = 500L,
                 optimizer = c("auto", "adam", "lbfgs"), steps = 800L, lr = 0.04, S = 1000L,
                 cov = c("auto", "full", "diag"), se = c("auto", "schur", "cond", "qmc"),
                 polish = 40L, amortized = FALSE, hidden = 64L, align = FALSE, compile = "auto",
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("iwvi", ...)
  rule <- match.arg(rule)
  optimizer <- match.arg(optimizer)
  cov <- match.arg(cov)
  se <- match.arg(se)
  compile <- .normalize_compile_arg(compile)
  K_int <- as.integer(K)
  amort <- isTRUE(amortized)
  jaba.graph::graph_method(
    name = "iwvi",
    objective = NULL,
    integral = NULL,
    args = list(
      K = K_int,
      rule = rule,
      points = as.integer(points),
      batch = as.integer(batch),
      optimizer = optimizer,
      steps = as.integer(steps),
      lr = as.numeric(lr),
      S = as.integer(S),
      cov = cov,
      se = se,
      polish = as.integer(polish),
      amortized = amort,
      hidden = as.integer(hidden),
      align = isTRUE(align),
      compile = compile,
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
      max_d_theta = if (!amort && identical(rule, "gh") && K_int > 1L) 3L else Inf,
      max_C = 1L,
      max_dim_h = 15L,
      supports_fix_integrated = TRUE,
      has_marginal_lik = FALSE
    )
  )
}

#' @rdname jaba_torch_methods
#' @export
gva <- function(K = 16L, steps = 600L, lr = 0.04, S = 1000L,
                cov = c("auto", "full", "diag"), se = c("auto", "schur", "cond"),
                polish = 40L, align = FALSE, compile = "auto",
                threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("gva", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  compile <- .normalize_compile_arg(compile)
  jaba.graph::graph_method(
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
      align = isTRUE(align),
      compile = compile,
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
                 align = FALSE, compile = "auto",
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("gvaq", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  compile <- .normalize_compile_arg(compile)
  jaba.graph::graph_method(
    name = "gvaq",
    objective = NULL,
    integral = NULL,
    args = list(
      gh_points = as.integer(points),
      maxiter = if (is.null(maxiter)) NULL else as.integer(maxiter),
      S = as.integer(S),
      cov = cov,
      se = se,
      align = isTRUE(align),
      compile = compile,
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
                 align = FALSE, compile = "auto",
                 threads = 1L, device = "cpu", seed = NULL, python = NULL, ...) {
  jaba.graph::graph_method_dots("amvi", ...)
  cov <- match.arg(cov)
  se <- match.arg(se)
  compile <- .normalize_compile_arg(compile)
  jaba.graph::graph_method(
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
      align = isTRUE(align),
      compile = compile,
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
#' `@jaba_py.plugin.solver(name)`) directly on any certified `jaba.graph` GLLVAM graph:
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
#' @param mode Inference mode metadata for `jaba.graph`: `"vi"`, `"bayes"`, or `"point"`.
#' @param max_d_theta Maximum continuous Layer 1 dimension supported by the plugin (default `Inf`).
#' @param max_C Maximum discrete Layer 1 states supported by the plugin (default `1L`).
#' @param max_dim_h Maximum Layer 3 hyperparameter dimension supported (default `15L`).
#' @param has_marginal_lik Logical; whether the plugin returns a valid marginal log-likelihood.
#' @param threads CPU threads for the persistent Python worker (default `1L`).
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
      sprintf("def %s_obj(ctx, gh_points=15):", fn_id),
      "    # Available on `ctx`:",
      "    #   ctx.params, ctx.log_prior, ctx.mu, ctx.L, ctx.kl_neg",
      "    #   ctx.elbo_1d_gh(points), ctx.eta_moments(), ctx.sample_z(K), ctx.log_joint(z)",
      "    return ctx.elbo_1d_gh(points=gh_points)"
    )
  } else if (kind == "optimizer") {
    c(
      sprintf('"""Tier-2 jaba.torch plugin (custom PyTorch optimizer loop): %s"""', name),
      "import time",
      "import torch",
      "from jaba_py.plugin import solver, VariationalProblem",
      "",
      sprintf('@solver("%s")', name),
      sprintf("def solve_%s(eng, steps=300, lr=0.03, gh_points=15, S_draws=1000, seed=1, **_):", fn_id),
      "    t0 = time.perf_counter()",
      "    prob = VariationalProblem(eng, seed=seed)",
      "    psi, phi = prob.init_tensors(requires_grad=True)",
      "    opt = torch.optim.Adam([psi, phi], lr=float(lr))",
      "",
      "    def neg_elbo(p, ph):",
      "        ctx = prob.eval_context(p, ph)",
      "        return -ctx.sum_observed(ctx.elbo_1d_gh(gh_points))",
      "",
      "    last_loss = float('nan')",
      "    for _ in range(int(steps)):",
      "        opt.zero_grad()",
      "        loss = neg_elbo(psi, phi)",
      "        loss.backward()",
      "        opt.step()",
      "        last_loss = float(loss.item())",
      "",
      "    return prob.finish(",
      "        psi, phi, log_evidence=-last_loss, converged=True,",
      "        se='schur', neg_obj_fn=neg_elbo, S_draws=S_draws,",
      sprintf("        diagnostics={'method': '%s', 'fit_sec': time.perf_counter() - t0, 'steps': int(steps)},", name),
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
      sprintf("def solve_%s(eng, hidden=64, steps=300, lr=0.02, gh_points=15, S_draws=1000, seed=1, **_):", fn_id),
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
      "        return -ctx.sum_observed(ctx.elbo_1d_gh(gh_points))",
      "",
      "    last_loss = float('nan')",
      "    for _ in range(int(steps)):",
      "        opt.zero_grad()",
      "        loss = neg_elbo(psi, encoder(X))",
      "        loss.backward()",
      "        opt.step()",
      "        last_loss = float(loss.item())",
      "",
      "    phi_hat = encoder(X).detach()",
      "    return prob.finish(",
      "        psi, phi_hat, log_evidence=-last_loss, converged=True,",
      "        se='schur', neg_obj_fn=neg_elbo, S_draws=S_draws,",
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

# Core runner shared by cvb(), gva(), and iwvi()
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
  reply <- worker_send_request(req, threads = a$threads %||% 1L, python = a$python)
  ipc_sec <- proc.time()[["elapsed"]] - t_ipc0

  if (length(reply$warnings) > 0L) {
    for (w in as.character(unlist(reply$warnings, use.names = FALSE))) {
      warning(w, call. = FALSE)
    }
  }

  res <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  if (isTRUE(res$diagnostics$affine_fallback)) {
    message(sprintf(
      "%s(): non-affine predictor eta(theta) detected; automatically used exact %s instead of 1D-GH collapse.",
      as.character(res$diagnostics$requested_method %||% req_method),
      as.character(res$diagnostics$objective %||% res$diagnostics$method %||% "fallback")
    ))
  }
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
          worker_threads = as.integer(a$threads %||% 1L),
          worker_python = a$python
        )
      )
    ),
    class = "jaba_torch_fit"
  )
}

#' Linearized Laplace / GGN predictive distribution for a `cvb()` fit
#'
#' Computes deterministic function-space predictive means, epistemic standard
#' deviations, credible intervals, and MacKay probit-approximated probabilities
#' (`bernoulli(logit)` / `bernoulli_3pl` / `bernoulli_4pl`) or analytical probit /
#' Gaussian predictive SDs using the fit's dense or banded RCM Cholesky factor.
#'
#' @param fit A `jaba_graph_fit` or `jaba_torch_fit` object produced by `cvb()`.
#' @param outcome Optional character name of the outcome variable (defaults to the first outcome).
#' @param theta Optional numeric vector or matrix of latent ability values at which to evaluate
#'   predictions (defaults to the fitted posterior unit means `unit_scores$mean`).
#' @param level Credible interval probability level in `(0, 1)` (default `0.95`).
#' @return A named list of numeric arrays containing `eta_mean`, `eta_sd`, `eta_lower`,
#'   `eta_upper`, and (when applicable) `prob_mean`, `prob_lower`, `prob_upper`, or `y_sd`.
#' @export
predict_linearized <- function(fit, outcome = NULL, theta = NULL, level = 0.95) {
  raw <- if (inherits(fit, "jaba_torch_fit")) {
    fit
  } else if (is.list(fit) && inherits(fit$raw, "jaba_torch_fit")) {
    fit$raw
  } else {
    stop("predict_linearized(): `fit` must be a `cvb()` fit returned by jaba.torch.", call. = FALSE)
  }
  fid <- raw$diagnostics$fit_id
  if (is.null(fid) || !nzchar(as.character(fid))) {
    stop("predict_linearized(): this fit has no cached Laplace state (use cvb()).", call. = FALSE)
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
    cmd = "predict_linearized",
    fit_id = as.character(fid),
    outcome = if (is.null(outcome)) NULL else as.character(outcome)[1L],
    theta = th_arg,
    level = as.numeric(level)[1L],
    out = normalizePath(out_json, winslash = "/", mustWork = FALSE),
    out_bin = normalizePath(out_bin, winslash = "/", mustWork = FALSE)
  )
  worker_send_request(
    req,
    threads = raw$diagnostics$worker_threads %||% 1L,
    python = raw$diagnostics$worker_python
  )
  meta <- jsonlite::fromJSON(out_json, simplifyVector = TRUE)
  read_result_bin(out_bin, meta$result_manifest)
}

fit_graph.jaba_method_cvb  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_iwvi <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_gva  <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_gvaq <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_amvi <- function(method, g) torch_fit_graph_core(method, g)
fit_graph.jaba_method_torch_solver <- function(method, g) torch_fit_graph_core(method, g)
