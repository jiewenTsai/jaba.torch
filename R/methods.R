# `variational()` and the dispatchers of `fit()` for jaba.torch.

#' Variational inference: the posterior as an optimisation problem
#'
#' A method for [jaba.graph::fit()]. Of all distributions in a family, it finds the one with the smallest
#' *expected loss of the data + distance from the prior*. When the family has every distribution, the answer is the posterior of
#' Bayes' theorem, the likelihood times the prior; for a smaller family it is the nearest member. The model stays as you wrote
#' it: the package finds the integrals, derivatives, steps and standard errors. The derivatives come from automatic
#' differentiation in PyTorch.
#'
#' The unknowns are in three layers, and each has its own family:
#'
#' | argument | layer | families |
#' |---|---|---|
#' | `theta` | latent variables of each unit, such as the ability of a person | `"exact"`, `"normal"` |
#' | `parameters` | shared parameters, such as those of the items | `"normal"`, `"point"` |
#' | `hyper` | sds and other parameters of the priors | `"exact"`, `"point"` |
#'
#' `"exact"` is every distribution: the layer is integrated out. `"normal"` is the normal distributions, `"point"` a single value.
#' What you do not give follows from the graph: `theta` is `"exact"` for at most three latent variables per unit and `"normal"`
#' above that; `parameters` and `hyper` are then the first row of this table that fits. These combinations exist:
#'
#' | `theta` | `parameters` | `hyper` | known as |
#' |---|---|---|---|
#' | `"exact"` | `"normal"` | `"exact"` | normal approximation after the latent variables are integrated out |
#' | `"exact"` | `"point"` | `"point"` | posterior mode; with `prior = FALSE` marginal maximum likelihood |
#' | `"normal"` | `"point"` | `"point"` | Gaussian variational approximation (`K = 1`); importance weighted (`K > 1`) |
#' | `"normal"` | `"normal"` | `"exact"` | as the first row, for any number of latent variables: `K` weighted points for each unit |
#'
#' `$variational()` of cmdstanr has the same name and another content: it uses a normal distribution for the latent variables
#' too, and one family for all unknowns.
#'
#' With `parameters = "point"` the standard errors come from the curvature at that point. With `theta = "exact"` it is the mode in
#' the scale of the model, as that of `ecm()`; with `theta = "normal"` in the unconstrained scale, such as the log of a slope.
#'
#' Random effects, the parameters whose mean or sd is another parameter, have no such point. They keep a normal distribution, and
#' only the others are one point. They need no `integrate_out()`. When their posterior is too far from normal, a warning names them.
#' `parameters = c(b = "normal")` does the same for a variable that you name.
#'
#' To add a method of your own, see [register_torch_solver()] and the commented plugins in
#' `system.file("plugins", package = "jaba.torch")`.
#'
#' @section Cutting feedback:
#' After [cut_from()][jaba.graph::cut_from] there are two fits in a row, for a second outcome that one does not trust, such as response
#' times. The first is the model without that outcome. The second is the whole model with the cut variables held at a value of
#' the first, once for each of `cut_points` values (20 by default), so the uncertainty of the first goes into the second. Item
#' parameters and latent variables can be cut. [given()][jaba.graph::given] does the same with a first fit of your own, such as the
#' measurement model of a structural model. For a latent variable: `undo(g, theta) |> cut_from(theta, time)`.
#'
#' @section Further settings:
#' These go in `...`. A setting that the chosen way does not use is an error.
#'
#' For `theta = "exact"`, `parameters = "normal"`:
#' * `curvature`: `"auto"` (the Hessian), `"hessian"`, `"ggn"`, `"louis_ggn"` or `"fisher_mc"`, with `louis_gamma`,
#'   `fisher_draws` (32) and `sparse_curvature`.
#' * `outer_method`: how the hyperparameters are integrated, `"aghq"` (a grid, for at most 3 of them) or `"psis"` (weighted
#'   points), with `outer_n_points` (5), `outer_draws` (800) and `k_stop` (0.7), the largest Pareto k.
#'
#' For `theta = "exact"`, `parameters = "point"`: `max_iter`.
#'
#' For `theta = "normal"`:
#' * `K`: importance samples per unit, 64 by default. With `K = 1` and a predictor that is linear in the latent variables, all
#'   integrals are one-dimensional quadrature.
#' * `rule`: `"mc"` (quasi-random nodes) or `"gh"` (Gauss-Hermite nodes, with `K = 1`).
#' * `cov`: `"full"` or `"diag"`, the covariance matrix of a unit. `se`: `"schur"`, `"cond"` (holds the distributions of the
#'   units) or `"qmc"`. `max_iter`.
#' * `batch_size`, `lr`: use Adam, with this many units per step (0 is all). It is the way for a nonlinear predictor.
#' * `amortized = TRUE`: a network gives the distribution of each unit, with `hidden` and `polish`.
#'
#' @param theta,parameters,hyper The family of each layer; see Details. `parameters` can also name variables, such as
#'   `c(b = "normal")`; those that it leaves out are one point.
#' @param prior With `parameters = "point"` only: `FALSE` leaves out the priors of the parameters, so the
#'   answer is the maximum likelihood estimate, not a posterior. Then `AIC()`, `BIC()` and `anova()` work.
#' @param ... Further settings; see below.
#' @param n_points Quadrature points per latent variable (11 by default).
#'   When all units can share one grid, its spacing is such that this many points cover the narrowest posterior.
#' @param draws Number of posterior draws.
#' @param align Give the classes or dimensions the same labels in all draws.
#' @param compile Compile the likelihood with `torch.compile`: `"auto"`, `"on"` or `"off"`.
#' @param num_threads CPU threads for the persistent Python worker (default `1L`, fork/simulation-safe).
#' @param device Compute device: `"cpu"` (default) or `"cuda"`.
#' @param seed Optional integer RNG seed. When `NULL` (default), draws a fresh 31-bit seed from
#'   R's active RNG stream (integrating cleanly with `set.seed()`, `SimDesign`, and `future.seed`).
#' @param python Optional explicit path to a Python executable.
#' @return A `jaba_method` object for [jaba.graph::fit()].
#' @examples
#' \dontrun{
#' g <- jaba_graph(model, data) |> integrate_out(theta)
#' fit(g, variational())                                     # the posterior
#' fit(g, variational(parameters = "point"))                 # its mode
#' fit(g, variational(parameters = "point", prior = FALSE))  # maximum likelihood
#' fit(g, variational(theta = "normal", K = 1))              # Gaussian variational approximation
#' }
#' @export
variational <- function(theta = NULL, parameters = NULL, hyper = NULL, prior = TRUE, ...,
                        n_points = NULL, draws = 1000L, align = FALSE, compile = "auto",
                        num_threads = 1L, device = "cpu", seed = NULL, python = NULL) {
  family <- function(x, name, known) {
    if (!is.null(x) && !(is.character(x) && length(x) == 1L && x %in% known)) {
      stop(sprintf("variational(): `%s` is %s.", name, paste0("\"", known, "\"", collapse = " or ")), call. = FALSE)
    }
    x
  }
  settings <- list(...)
  integers <- c("K", "max_iter", "batch_size", "polish", "hidden", "outer_n_points", "outer_draws", "fisher_draws", "cut_points")
  numbers <- c("lr", "k_stop", "louis_gamma")
  others <- c("rule", "cov", "se", "amortized", "curvature", "sparse_curvature", "outer_method")
  known <- c(integers, numbers, others)
  bad <- setdiff(names(settings) %||% rep("", length(settings)), known)
  if (length(bad) > 0L) {
    do.call(jaba.graph::graph_method_dots, c("variational", settings[!names(settings) %in% known]))
  }
  for (k in intersect(names(settings), integers)) if (!is.null(settings[[k]])) settings[[k]] <- as.integer(settings[[k]])
  for (k in intersect(names(settings), numbers)) if (!is.null(settings[[k]])) settings[[k]] <- as.numeric(settings[[k]])
  if (is.logical(compile) && !is.na(compile[1L])) compile <- if (compile[1L]) "on" else "off"

  jaba.graph::graph_method(
    name = "variational",
    objective = if (identical(prior, FALSE)) "ml",
    args = c(
      list(
        theta = family(theta, "theta", c("exact", "normal")),
        parameters = if (is.null(names(parameters))) family(parameters, "parameters", c("normal", "point")) else
          lapply(as.list(parameters), family, "parameters", c("normal", "point")),
        hyper = family(hyper, "hyper", c("exact", "point")),
        prior = isTRUE(prior)
      ),
      settings,
      list(
        n_points = if (!is.null(n_points)) as.integer(n_points),
        draws = as.integer(draws),
        align = isTRUE(align),
        compile = match.arg(as.character(compile)[1L], c("auto", "off", "on")),
        num_threads = as.integer(num_threads),
        device = as.character(device),
        seed = if (!is.null(seed)) as.integer(seed),
        python = python
      )
    ),
    capabilities = list(
      mode = "bayes",
      supports_actions = c("integrate_out", "cut_from", "given"),
      supports_crossed_mixed = TRUE,
      requires_gllvam = TRUE,
      supports_fix_integrated = TRUE,
      has_marginal_lik = TRUE,
      max_C = 64L
    )
  )
}

# The families that the call leaves out follow from the graph, and what the method can do follows from the families.
# The same rule as choose_way() of pyjaba.
method_for_graph.jaba_method_variational <- function(method, g) {
  a <- method$args
  if (is.null(a$theta)) a$theta <- if (jaba.graph::graph_gllvam_view(g)$counts$d_theta <= 3L) "exact" else "normal"
  exact <- a$theta == "exact"
  if (is.null(a$parameters)) a$parameters <- if ((exact && !identical(a$hyper, "point")) || identical(a$hyper, "exact")) "normal" else "point"
  normal <- identical(a$parameters, "normal")
  if (is.null(a$hyper)) a$hyper <- if (normal) "exact" else "point"
  method$args <- utils::modifyList(a, a[c("theta", "parameters", "hyper")])
  if (!normal) method$objective <- if (a$prior) "map" else "ml"
  if (!exact && !is.null(a$n_points) && !identical(a$K, 1L) && !identical(a$rule, "gh") && !isTRUE(a$amortized)) {
    stop("variational(theta = \"normal\") uses `n_points` with `K = 1` or `rule = \"gh\"` only.", call. = FALSE)
  }
  if (normal) {
    caps <- list(max_d_theta = if (exact) 3L else Inf, max_dim_h = 15L)
  } else if (exact || !a$prior) {
    caps <- list(mode = "point", prior_argument = TRUE, max_d_theta = if (exact) 3L else Inf)
  } else {
    caps <- list(mode = "vi", has_marginal_lik = FALSE, max_d_theta = Inf)
    method$objective <- NULL
  }
  if (!exact) caps$max_C <- 1L
  caps$keeps_distributions <- TRUE  # of every parameter whose prior has unknowns
  method$capabilities <- utils::modifyList(method$capabilities, caps)
  method
}

#' Former methods
#'
#' `cvb()`, `mml()` and `iwvi()` are now one function, [variational()]. They stop with the new call.
#' @param ... Not used.
#' @name former_methods
#' @keywords internal
#' @export
cvb <- function(...) stop("cvb() is now variational().", call. = FALSE)

#' @rdname former_methods
#' @export
mml <- function(...) stop("mml() is now variational(parameters = \"point\", prior = FALSE).", call. = FALSE)

#' @rdname former_methods
#' @export
iwvi <- function(...) stop("iwvi() is now variational(theta = \"normal\").", call. = FALSE)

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
#'   receive a reusable R method constructor that works like `variational()`.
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
  built_in <- "variational"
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
      "        # finish() also checks how far the parameters are from the optimum",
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
      "        # finish() also checks how far the parameters are from the optimum",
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
  if (length(res$diagnostics$at_bound) > 0L) {
    message(sprintf("%s ran to a bound of its range: the data do not ask for more. It has no standard error.",
      paste(sprintf("`%s`", res$diagnostics$at_bound), collapse = ", ")))
  }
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
  far <- unlist(res$diagnostics$not_normal)
  if (length(far) > 0L) {
    warning(sprintf("The posterior of %s is far from normal: %s; compare them with nuts().", paste0("`", far, "`", collapse = " and "),
      if (isFALSE(res$diagnostics$mean_corrected)) "these estimates are the mode, and can be far off" else
        "estimates can be off by up to about 0.4 sd, and the ends of intervals by more"), call. = FALSE)
  }
  arrays <- read_result_bin(out_bin, res$result_manifest)
  # The names and the order that all methods share
  named <- jaba.graph::graph_name_elements(g, as.character(res$par_names %||% character(0)))
  par_names <- named$name
  p <- length(par_names)
  if (p > 0L) {
    arrays$estimate <- as.numeric(arrays$estimate)[named$at]
    arrays$sd <- as.numeric(arrays$sd)[named$at]
    arrays$vcov <- matrix(as.numeric(arrays$vcov), p, p)[named$at, named$at, drop = FALSE]
    arrays$draws <- matrix(as.numeric(arrays$draws), ncol = p)[, named$at, drop = FALSE]
  }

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
    # One point is aligned as one more draw, and stays that point
    point <- identical(res$diagnostics$parameters, "point")
    al <- tryCatch(jaba.graph::align_draws(g, if (point) rbind(draws, est) else draws, chains = 1L), error = function(e) NULL)
    if (is.matrix(al)) {
      al_attr <- attr(al, "alignment")
      attr(al, "alignment") <- NULL
      moved <- if (point) !isTRUE(all.equal(unname(al[nrow(al), ]), unname(est))) else TRUE
      est <- stats::setNames(if (point) al[nrow(al), ] else colMeans(al), par_names)
      draws <- if (point) al[-nrow(al), , drop = FALSE] else al
      dimnames(draws) <- list(NULL, par_names)
      if (moved) vc <- stats::cov(draws)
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
      problem = torch_problem(spec_obj$spec),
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

#' Response curves with intervals
#'
#' Gives the linear predictor at chosen values of the latent variables, with its standard deviation and interval, and the
#' probability for a binary outcome. The interval comes from the delta method: the curve is treated as linear in the
#' parameters around the estimate. The hyperparameters are held at their mode.
#'
#' For the usual item response models the draws of the fit serve as well. Use this function for a neural predictor
#' (`nn_monotone()`, `nn_mlp()`): there, curves computed from draws of the weights are far too wide. In 6 simulated data sets
#' they were 2.3 times as wide as those of a long HMC run, and the curves of this function 1.1 to 1.2 times.
#'
#' @param fit A `jaba_graph_fit` or `jaba_torch_fit` object with `parameters = "normal"`.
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
    stop("predict_curve(): `fit` must be a fit of jaba.torch.", call. = FALSE)
  }
  fid <- raw$diagnostics$fit_id
  if (is.null(fid) || !nzchar(as.character(fid))) {
    stop("predict_curve(): use variational(parameters = \"normal\").", call. = FALSE)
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

fit_graph.jaba_method_variational <- function(method, g) {
  if (any(vapply(g$actions, \(a) a$do %in% c("cut_from", "given"), NA))) torch_cut_fit(method, g) else torch_fit_graph_core(method, g)
}
fit_graph.jaba_method_torch_solver <- function(method, g) torch_fit_graph_core(method, g)
