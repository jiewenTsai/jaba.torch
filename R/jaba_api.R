# jaba.torch 統一使用者介面（v0.4.0）：SEAD / ADVB 單一引擎 + lumos Batched MALA / ChEES-HMC
#
#   fit <- jaba_fit(model, data)                      # 預設：解的 MML（"ml" 同義；3D 以下格點、4D+ Halton）
#   fit <- jaba_fit(model, data, method = "map")      # 貝氏 MAP（含 Jacobian）
#   fit <- jaba_fit(model, data, method = "iwvi")     # 4D+ 學的 IWVI + 最多 3 步 Newton 往 MLE 走
#   dr  <- jaba_draws(model, data)                    # 先算 MAP，再用它的共變數當預條件跑 ChEES-HMC
#   dr  <- jaba_draws(fit)                            # 從既有的 fit 直接抽外層（ChEES-HMC 或 MALA）
#   cut <- jaba_cut(model, data)                      # 兩階段 Cut / 修正標準誤
# jaba_fit() 只做最佳化與變分，永遠回傳 lumos_fit；抽樣只走 jaba_draws()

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

#' @export
print.jaba_check_result <- function(x, ...) {
  gm <- x$gen
  gp <- gm$graph_plan
  cat(sprintf("jaba_check: OK (d = %d, n_unit = %d, n_obs = %d)\n",
    as.integer(gm$d %||% 0L), as.integer(gm$n_unit %||% 0L), as.integer(gm$n_obs %||% 0L)))
  outer_nm <- setdiff(names(gm$par), gm$psi)
  if (length(outer_nm) > 0L) {
    cnts <- vapply(outer_nm, \(v) as.integer(gm$par[[v]]$numel()), integer(1))
    cat(sprintf("  Outer parameters (%d total): %s\n", sum(cnts),
      paste(sprintf("%s[%d]", outer_nm, cnts), collapse = ", ")))
  }
  if (length(gm$cut)) {
    cat(sprintf("  cut(): %s; estimate with jaba_cut(model, data), jaba_fit() stops\n", paste(gm$cut, collapse = ", ")))
  }
  bkt <- gp$buckets %||% list()
  integ_parts <- character()
  if (length(bkt$quadrature %||% character()) > 0L) {
    integ_parts <- c(integ_parts, sprintf("quadrature(%d pts): %s", gm$points %||% NA_integer_, paste(bkt$quadrature, collapse = ", ")))
  }
  if (length(bkt$enumerate %||% character()) > 0L) {
    integ_parts <- c(integ_parts, sprintf("enumerate: %s", paste(bkt$enumerate, collapse = ", ")))
  }
  if (length(gm$psi %||% character()) > 0L) {
    pm <- gm$psi_method %||% "laplace"
    q_psi <- sum(vapply(gm$psi, \(v) as.integer(gm$par[[v]]$numel()), integer(1))) - length(unlist(gm$psi_held))
    integ_parts <- c(integ_parts, sprintf("psi/%s (%d total): %s", pm, q_psi, paste(gm$psi, collapse = ", ")))
  }
  if (length(integ_parts) > 0L) {
    cat(sprintf("  Integrated latents: %s\n", paste(integ_parts, collapse = "; ")))
  } else {
    cat("  Integrated latents: none (all unknown variables are outer parameters)\n")
  }
  # 預設的方法：單位層有 variational() 時是 "elbo"
  for (h in jaba_mark_notes(list(gm), list(psi_method = gm$psi_method, points = gm$points), if (length(gm$vi_vars)) "elbo" else "map")) {
    cat("  Marks: ", h, "\n", sep = "")
  }
  for (h in gm$held_notes) cat("  Fixed values: ", h, "\n", sep = "")
  if (length(gm$obs_summary %||% list()) > 0L) {
    obs_txt <- vapply(names(gm$obs_summary), \(v) {
      s <- gm$obs_summary[[v]]
      sprintf("%s (%s, n=%d, range=[%g, %g])", v, s$dist, s$n, s$min, s$max)
    }, character(1))
    cat(sprintf("  Observed responses: %s\n", paste(obs_txt, collapse = "; ")))
  }
  if (!is.null(gp$elim_tree$kind) && !identical(gp$elim_tree$kind, "none")) {
    cat(sprintf("  Elimination tree: %s\n", gp$elim_tree$kind))
  }
  invisible(x)
}

#' Fit a jaba_model() by marginal maximum likelihood, MAP or a variational objective
#'
#' @param model A model created with [jaba_model()], or a compiled model from [jaba_check()].
#' @param data Named list or data.frame of observed data and sizes (optional if `model` already carries data).
#' @param method Estimation method: `"map"` (default), `"mml"` (`"ml"` is the same), `"laplace"`, `"elbo"` or `"iwvi"`.
#'   `"map"` is the posterior mode with the priors written in the model (empirical Bayes for the integrated latent
#'   variables, Bayes modal for the outer parameters); `"mml"` ignores the priors of the outer parameters, as mirt
#'   and TAM do by default. `"iwvi"` ends with up to 3 Newton steps towards the maximum of the marginal likelihood
#'   (`"mml"`). It stops when the next step would move no parameter by more than 0.05 SE. When more than 0.1 SE is
#'   left after the last step, the `"mml"` optimizer finishes the fit. The standard errors use the Hessian at the
#'   estimates before the Newton steps. `fit$records$iwvi` has the steps and what was left. `"mala"` and `"chees_hmc"` are deprecated: they warn and call [jaba_draws()].
#' @param inits Optional named list of starting values.
#' @param coords Optional named list of coordinate labels (DSL v2).
#' @param se Logical: compute observed-information / sandwich standard errors (default `TRUE`).
#' @param units Logical: compute unit-level posterior summaries (default `FALSE`).
#' @param points Optional integer quadrature points per dimension (grid for d <= 3). When neither this argument nor
#'   the model gives the number of points, the fit starts with 10 (7 for three latent variables per unit). If the dense
#'   check (see `checks`) then finds that the integral is wrong, a model with one or two latent variables per unit is
#'   refitted once with 61 or 21 points, with a message, unless the data are very large. `fit$records$refit` says so.
#' @param K Optional integer node count (Halton for d >= 4, or IWVI importance draws).
#' @param hessian Outer Hessian algorithm: `"auto"` (default), `"fixed"`, or `"exact"`. For a bifactor model with folded
#'   specific factors `"auto"` is `"exact"`: the row-by-row algorithm of `"fixed"` needs many GB there.
#' @param fixed Optional named list of outer parameter elements fixed on the **natural** scale (`NA` for free elements).
#'   This argument does not take variables that are integrated out. `|> fix()` in the model does, see the section on
#'   fixed values. Not available with `method = "iwvi"`.
#' @param threads Number of C++ worker threads (`NULL` = automatic physical cores).
#' @param maxit Maximum outer optimizer iterations. With collapsed variational inference it caps the outer
#'   rounds: the smaller of `maxit` and the default 20 rounds is used, unless `cvi = list(max_rounds = )` is given.
#' @param psi How the shared latent layer is handled (latent variables that the units have in common, such as
#'   raters or random item effects, marked `|> laplace()` or `|> variational()`). `"auto"` (default) follows the
#'   model: `|> variational()` (or its short form `|> vi()`) on the shared variable together with
#'   `|> quadrature()` on the variable of each unit gives collapsed variational inference, otherwise Laplace.
#'   `"cvi"` asks for collapsed variational inference on a model written with `|> laplace()`; it needs a variable
#'   integrated by quadrature for each unit. `"laplace"` uses the Laplace approximation and warns when it
#'   overrides a `|> variational()` in the model. All shared variables get one method, see the section on marks.
#' @param seed Integer random seed. It also sets the random starting values of latent classes, see that section.
#' @param checks Run the default checks (`TRUE`). With `method = "mml"` or `"map"`: the quadrature check
#'   ([lumos::lumos_callback_quad_check()], two more points, one more evaluation at the estimates; the specific
#'   factors of a bifactor model, which are integrated at fixed points, get more than twice as many); it warns when
#'   the estimates would move by more than 0.5 SE, or, without standard errors, when the objective changes by more
#'   than 0.05 or the information matrix is not positive definite. The dense check computes the integral of each unit
#'   again at the estimates. A small grid around the mode is enough for a unit whose posterior has one peak and whose
#'   integral stays the same with half of the nodes. The other units, and all units when the log-likelihood on this grid
#'   differs from that of the fit by more than 0.1, get a fine grid that finds its own range (one latent variable per
#'   unit) or a wide grid around the mode (two or three). The check warns when the log-likelihood with your points is
#'   wrong by more than 0.1 and
#'   this matters for the estimates, and says how many units have a posterior with two peaks. With four or more latent
#'   variables per unit it looks for a second peak. Large data are checked on a part of the units. With `"mml"`,
#'   `"map"` or `"laplace"`: the slope
#'   check, which warns when a parameter multiplying a quadrature latent variable is above 5 latent SDs (the
#'   integral then needs many points) or below 0.05 in absolute value; and the Laplace check, which warns when the
#'   effects integrated by the Laplace approximation have a median below 8 binary observations each. Results are in
#'   `fit$records$quad_check`, `fit$records$dense_check`, `fit$records$latent_slope` and `fit$records$laplace_counts`.
#' @param jacobian With `method = "map"`: include the log-Jacobian of the transforms to the unconstrained scale.
#'   `FALSE` (default) gives the mode on the natural scale, as Stan's `optimize` and PyMC's `find_MAP` do, so a
#'   prior means what the literature means (for example gamma(2, rate) is the boundary-avoiding prior of Chung et
#'   al., 2013). The standard errors come from the inverse Hessian at the mode, on the unconstrained scale: a Laplace
#'   approximation of the posterior of the outer parameters. Without the Jacobian an estimate can lie on a bound of its
#'   prior (`lower =`, `upper =`, `uniform()`): it then has no standard error (0), and the other standard errors take
#'   it as fixed. With `TRUE` the mode is that of the unconstrained scale;
#'   [jaba_draws()] always uses it, and its draws do not rely on the approximation.
#' @param boundary With `method = "map"` and `jacobian = FALSE`: for the SD of an integrated latent variable
#'   (`quadrature()`, `laplace()`) whose prior has positive density at SD = 0 (half_normal, exponential, pc_sd, ...),
#'   multiply the prior by the SD, the boundary-avoiding gamma(2, 0) kernel (Chung et al., 2013, Psychometrika;
#'   Stan's prior recommendations for modal estimation), so that the mode is not at SD = 0. The SD is found from the
#'   model, not from how it is written: `u ~ normal(0, s)`, `s * z` with `z ~ normal(0, 1)`, `normal(0, sqrt(v))`,
#'   `normal(0, 1 / sqrt(tau))` and `normal(0, exp(ls))` all get log SD. The printed fit names the parameters with
#'   this term, or says why there is none. The `sd` vector of a
#'   `multi_normal()` latent variable is handled the same way, and its correlation matrix (`corr =`, or `cov =` with
#'   an `lkj_corr(eta <= 1)` or `wishart(nu <= d + 1)` prior) gets 0.5 log det R added to the log density, so that
#'   together they are the Wishart(d + 2, scale to infinity) prior of Chung et al. (2015, JEBS) and the mode is not
#'   at a correlation of +-1. Default `TRUE`.
#' @param slope_prior With `method = "map"`: `"float"` (default) replaces the prior of every parameter that multiplies
#'   a quadrature latent variable (`a[item] * theta[person]`, `exp(la[item]) * theta[person]`) by the floating prior of
#'   BILOG (Mislevy & Stocking, 1989): log a ~ normal(mu, 0.5), mu the mean of the log slopes. `"model"` keeps the
#'   priors written in the model. The floating prior fixes only the ratios of the slopes, so a latent variable whose SD
#'   is also free has no scale; such a model stops with an error, however it is written. Fix the SD at 1 or use
#'   `"model"`. The choices are printed with the fit and are in `fit$records$map`.
#' @param ... Additional arguments passed to `lumos::lumos_setup()` or `lumos::lumos_fit()`. A name that neither
#'   function knows is an error. `cvi = list(...)` sets collapsed variational inference: `S` (draws for the
#'   expectation over the shared layer, default 16; also `|> variational(S = )`), `max_rounds` (outer rounds, 20),
#'   `inner_maxit` (steps of the inner solve for the variational mean, 25), `damp` (damping of the precision
#'   update in (0, 1], 1 is none), `tol_p` and `tol_L` (convergence of the outer parameters and of the precision,
#'   5e-4 and 1e-4), `warm_start` (`"auto"`, `"laplace"`, `"coarse"`, `"cold"`), `se_eps` and `se_side`.
#' @section Collapsed variational inference:
#' For crossed designs (persons by raters, persons by random items) the latent variables do not split into
#' independent units. Mark the variable of each unit with `|> quadrature()` and the shared one with
#' `|> variational()`:
#'
#' ```r
#' m <- jaba_model({
#'   b0 ~ normal(0, 5)
#'   sd_th ~ half_normal(2.5)
#'   sd_r ~ half_normal(2.5)
#'   theta ~ normal(0, sd_th, dim = N) |> quadrature(points = 5)
#'   u ~ normal(0, sd_r, dim = R) |> variational(S = 16)
#'   y ~ bernoulli(logit = b0 + theta[person] + u[rater], observed = TRUE)
#' })
#' fit <- jaba_fit(m, data)
#' ```
#'
#' Each unit's latent variable is integrated out by quadrature, the shared layer gets a Gaussian whose precision
#' matrix follows the graph of the model, and the outer parameters maximize the resulting lower bound. The
#' printed objective is an estimate of that bound from `S` draws and quadrature, so it is not itself guaranteed to lie
#' below the log-likelihood (`logLik()` warns that it is not a log-likelihood). `summary()` and
#' `confint()` report the outer parameters with profiled linear-response standard errors and the shared layer
#' with its posterior means and standard deviations. `fit$records$cvi` holds the number of draws, the rounds and
#' the bound; `fit$records$psi_check` the check that doubles `S`.
#' @section Marks that are not followed:
#' The marks in the model (`quadrature()`, `laplace()`, `variational()`) say how each latent variable is integrated out. In
#' some models the fit uses another method. It then gives one message with the names of the variables, what the model says and
#' what is used. `print()` repeats it, and `fit$records$marks` holds the text.
#'
#' * All shared variables get one method. When one is marked `laplace()` and another `variational()`, collapsed variational
#'   inference is used for all of them. `psi = "laplace"` uses the Laplace approximation for all of them, with a warning.
#' * `method = "map"`, `"mml"` and `"laplace"` integrate a variable of the units that is marked `variational()` by quadrature or by
#'   the Laplace approximation. `method = "elbo"`, the default for such a model, uses the variational approximation.
#' * With four or more latent variables per unit the integral uses quasi-Monte Carlo (Halton) points, also when the model has
#'   `quadrature(points = )`. The argument `points` of `jaba_fit()` gives a grid.
#'
#' There is no message when an argument names the method itself, such as `method = "elbo"` with `quadrature()` in the model or
#' `psi = "cvi"` when all shared variables are marked `laplace()`.
#' @section Fixed values:
#' `|> fix(values)` holds elements of a variable at known values (`NA` = free): `b ~ normal(0, 2, dim = J) |> fix(v)`. This
#' works for parameters and for variables that are integrated out, such as the abilities of some persons in
#' `theta ~ normal(0, s, dim = N) |> fix(v)`.
#'
#' * By default the fixed values do not count as data for the parameters of the prior: `s` is estimated from the free
#'   elements only. The observations that depend on a fixed element are in the likelihood as always.
#' * `|> fix(v, as_data = TRUE)` counts them, as if the fixed values were observed draws from the prior. Use it for known
#'   values from the same population.
#'
#' Each fit prints which rule it used, and `print()` and `summary()` repeat it. When the prior has no unknown parameters
#' both give the same estimates. The rule also holds for the default prior of the slopes (`slope_prior = "float"`): a fixed
#' slope is in the mean of the log slopes only with `as_data = TRUE`. This changes the estimates also when the prior in the
#' model has no unknown parameters.
#'
#' When all elements that inform a parameter are fixed, for example the effects of group 2 in
#' `u ~ normal(0, tau[group], dim = J) |> fix(v)`, there are no data for `tau[2]`. The fit names such parameters. Do not
#' interpret their values.
#'
#' `coef()`, `summary()` and `jaba_draws()` show fixed elements at their values. They have no uncertainty (the standard error
#' is 0, the layer in `summary()` is `fixed`) and are not in `vcov(natural = TRUE)` or in the number of parameters of `AIC()`
#' and `BIC()`. With `as_data = TRUE` the density of the fixed values is part of `logLik()`, so compare `AIC()` only between
#' fits with the same rule.
#'
#' `nobs()`, which `BIC()` uses, counts one for each unit with a free latent variable. The responses of a person whose
#' latent variable is fixed are independent given the parameters, so each of them counts one: 60 free and 60 fixed persons
#' with 6 responses each give 60 + 360 = 420. With `as_data = TRUE` each fixed value counts one more when the prior has
#' unknown parameters. jaba.rtmb counts in the same way. When no variable is integrated by quadrature (only the Laplace
#' approximation of effects together), `nobs()` is the number of observations, with or without `fix()`.
#'
#' A variable with `fix()` cannot be marked with `quadrature()` or `laplace()`: the method is chosen for it. With
#' `method = "map"` it gets the defaults of a marked variable, the boundary-avoiding term for its SD (`boundary = TRUE`) and
#' the floating slope prior, and the fit prints this. A variable without `fix()` and without a mark does not get them. To
#' compare it with the same model with `fix()`, mark it, or fit both with `boundary = FALSE` and `slope_prior = "model"`.
#' A variable with `fix()` is integrated out only when its prior has an unknown parameter. With `theta ~ normal(0, 1, dim = N)
#' |> fix(v)` the free abilities are estimated as parameters, which is not what `quadrature()` does. Write
#' `s ~ half_normal(1)`, `theta ~ normal(0, s, dim = N) |> fix(v)` and `jaba_fit(fixed = list(s = 1))`.
#' A variable of the units with `fix()` together with `|> variational()` on the shared one gives collapsed variational inference.
#' `fix()` works with `tie()`. In `multi_normal()` some elements of a row can be fixed; the free ones then have their marginal distribution, and
#' with 3 or more dimensions they are integrated by the Laplace approximation. Classes cannot be fixed here: give the known
#' classes in `data` with `NA` for the others and write `z ~ categorical(w, observed = TRUE) |> enumerate()`. They count as data
#' for `w`. `fix()` at the end of the range of a prior, such as a guessing parameter with a `beta()` prior at 0, stops.
#'
#' A model with `cut()` stops: its estimates come from two stages, see [jaba_cut()].
#' @section Predictors with large numbers:
#' With `method = "mml"` and `"laplace"` the slope of a calendar year or of an income gets the same estimate, log-likelihood and
#' standard error as with the scaled predictor: the optimizer centres and scales by itself. It is still better to subtract the
#' mean of the predictor and to divide it by its SD:
#'
#' * With `method = "elbo"` the fit can stop a little short of the best estimates or have no standard errors. Centre and scale the
#'   predictor there.
#' * A year next to its square can have no standard errors when it spans only a few years, such as 2018 to 2022, also in a large sample. A
#'   warning says so. The estimates can then be wrong as well. Subtract the mean of the year before you square it.
#' * The intercepts, difficulties or thresholds are the values at 0 of the predictor. For a year they are far from the data and have large
#'   standard errors.
#' * With `method = "map"` the priors of the intercepts act on these values and can change the slope and its standard error a lot. When
#'   the mean of a predictor is more than 5 SDs, as for a year, `jaba_fit()` estimates from the information matrix how far the slope, or
#'   the mean of random slopes, would move without the priors of the intercepts. A warning comes when this is more than 0.3 standard
#'   errors, or when the standard error would be more than 1.3 times as large.
#'   The predictor can be multiplied by weights, known loadings or a 0/1 variable, and rates by an exposure, when the model has this
#'   product. When you compute the product first and give it in `data`, its mean can be less than 5 SDs, and there is no warning.
#' * This cannot be computed with `se = FALSE`, when all intercepts or difficulties are integrated out and their prior has no free mean, such as
#'   `b ~ normal(0, 3, dim = J) |> laplace()`, or when a positive intercept is estimated at 0. The warning then comes only for predictors
#'   with large numbers, such as a year, and it can come when the priors do not matter. An age with a mean of 15.8 and an SD of 0.3
#'   gives no warning there, although its slope can be far too small. Slopes written as `exp(lg) * year` are not checked either.
#'   No warning does not prove that the priors do not matter: the safe way is to subtract the mean.
#' * The sampler of [jaba_draws()] is not tested with such predictors.
#'
#' @section Latent classes:
#' Without `inits` the parameters of all classes (`b[item, z[person]]`) usually have the same starting values. The
#' gradient is then the same for every class, and the optimizer ends at a point where all classes are equal, which is
#' usually not the maximum. When classes have the same or almost the same estimates, or the fit uses only one class, it
#' is started again from 10 random points (`seed` makes them reproducible, and your own random numbers are not affected):
#'
#' * A better fit is found, and you gave no `inits` for the classes: the best result is kept, and a message says how many
#'   of the 10 reached it.
#' * A better fit is found, and you gave `inits` for the classes: your result is kept with `convergence = 1` and a
#'   warning. `fit$records$class_starts$inits` has the starting values of the better fit.
#' * Nothing better is found and the information matrix is positive definite: this is the best fit found, and the data and
#'   the priors do not ask for that many classes. `convergence` does not change, and a message says which classes are equal.
#' * Nothing better is found and the information matrix is not positive definite: the data do not tell the classes apart,
#'   and the fit has `convergence = 1` and a warning.
#'
#' `fit$records$class_starts` has the objectives of the 10 fits. They take about 10 times as long as one fit without
#' standard errors; `inits` that differ between the classes avoid them. The starts lie around the first fit, and a fit with
#' different classes is not checked, so a better maximum can exist: compare several sets of `inits`. The numbers of the
#' classes have no order; `|> ordered()` or `inits` sets one.
#' @section Hidden Markov models and latent transitions:
#' `markov()` is not supported. For a few time points and few states use one class for each path through the states, with
#' the paths in `data`. For two states, four time points and data in long form (`y`, `id`, `t`):
#'
#' ```r
#' state <- as.matrix(expand.grid(rep(list(1:2), 4)))  # one row for each of the 2^4 paths
#' m <- jaba_model({
#'   mu ~ normal(0, 2, dim = 2) |> ordered()
#'   p0 ~ dirichlet(c(2, 2))
#'   P ~ dirichlet(c(2, 2), dim = 2)
#'   path <- p0[s1] * P[s1, s2] * P[s2, s3] * P[s3, s4]
#'   z ~ categorical(p = path, dim = N) |> enumerate()
#'   y ~ normal(mu[state[z[id], t]], 1, observed = TRUE)
#' })
#' fit <- jaba_fit(m, list(N = N, y = y, id = id, t = t, state = state,
#'   s1 = state[, 1], s2 = state[, 2], s3 = state[, 3], s4 = state[, 4]))
#' ```
#'
#' The likelihood is that of the forward algorithm. With one class variable for each time point
#' (`z2 ~ categorical(p = P[z1[id], ], dim = N) |> enumerate()`) the packages jaba and jaba.rtmb fit the same model.
#' @section AIC and BIC:
#' `logLik()` of a MAP fit is the log-likelihood at the posterior mode, without the priors, with the latent variables
#' integrated out. `AIC()` and `BIC()` use it and the number of outer parameters. The mode does not maximize the
#' likelihood, so they are a little larger than those of `method = "mml"`. With strong priors the number of parameters
#' overstates how flexible the model is.
#' @return A `lumos_fit` object.
#' @export
jaba_fit <- function(model, data = NULL,
                     method = c("map", "mml", "ml", "laplace", "elbo", "iwvi", "mala", "chees_hmc"),
                     inits = list(), coords = NULL, se = TRUE, units = FALSE,
                     points = NULL, K = NULL, hessian = c("auto", "fixed", "exact"),
                     fixed = NULL, threads = NULL, maxit = 500L, seed = 1L, checks = TRUE,
                     jacobian = FALSE, boundary = TRUE, slope_prior = c("float", "model"),
                     psi = c("auto", "laplace", "cvi"), ...) {
  method_missing <- missing(method)
  method <- match.arg(method)
  slope_prior <- match.arg(slope_prior)
  psi <- match.arg(psi)
  hessian <- match.arg(hessian)
  if (inherits(model, "jaba_dsl")) jaba_refuse_cut(names(jaba_cut_vars(model)))
  said <- FALSE
  run <- function(points) {
    fit <- jaba_fit_once(model, data, method, inits, coords, se, units, points, K, hessian, fixed, threads, maxit, seed, checks, jacobian, boundary,
      slope_prior, psi, method_missing, ..., quiet = said)
    # fix() 的固定值算不算先驗參數的資料：每次估計都說用了哪一種
    if (!said && inherits(fit, "lumos_fit")) for (h in fit$spec$module$held_notes) message("jaba_fit: ", h)
    said <<- TRUE
    fit
  }
  if (!isTRUE(checks) || !is.null(points) || !method %in% c("map", "mml", "ml")) return(run(points))
  # 沒指定點數：預設的點數不夠時（細格點檢查有警告），用比較多的點數重配一次。第一次的警告留著，不重配才發出
  held <- list()
  emit <- TRUE
  on.exit(if (emit) for (w in held) warning(w))
  fit <- withCallingHandlers(run(NULL), warning = function(w) {
    held[[length(held) + 1L]] <<- w
    invokeRestart("muffleWarning")
  })
  more <- jaba_more_points(fit)
  if (is.null(more)) return(fit)
  r <- fit$records$dense_check
  message(sprintf("jaba_fit: the default of %d points is not enough here (log-likelihood %.2f, on a fine grid %.2f). Refitting with %d points",
    as.integer(fit$spec$points), r$value, r$dense, more))
  out <- tryCatch(run(more), error = \(e) e)
  if (inherits(out, "error")) {
    message("jaba_fit: the second fit did not finish (", conditionMessage(out), "). This is the first one")
    return(fit)
  }
  emit <- FALSE
  out$records$refit <- list(from = as.integer(fit$spec$points), to = more, difference = r$difference)
  out
}

# cut() 是兩步的模式：聯合擬合讓全部資料一起估計被切斷的參數，得到的是另一個量。不靜默忽略
jaba_cut_vars <- function(model) {
  out <- list()
  for (s in as.list(model$expr)[-1L]) {
    if (!is.call(s) || !identical(s[[1L]], as.name("~")) || length(s) < 3L) next
    r <- s[[3L]]
    while (is.call(r) && is.name(r[[1L]]) && length(r) > 1L && is.null(jaba.ir::dsl_dists[[as.character(r[[1L]])]])) {
      if (identical(r[[1L]], as.name("cut"))) out[[deparse1(s[[2L]])]] <- TRUE
      r <- r[[2L]]
    }
  }
  out
}
jaba_refuse_cut <- function(vars) {
  if (!length(vars)) return(invisible())
  v <- paste(sprintf("`%s`", vars), collapse = ", ")
  stop(sprintf(paste0("jaba_fit: the model has cut() on %s, and jaba_fit() estimates all parameters together, which lets all the data change %s. ",
    "Use jaba_cut(model, data), which estimates %s first and then the rest. For the joint estimates take cut() out of the model"), v,
    if (length(vars) > 1L) "them" else "it", v), call. = FALSE)
}

# 預設的點數不夠時要用的點數，不必或太貴時是 NULL。只看計算量，不看花了多少時間：同一份資料每次的結果要相同
jaba_more_points <- function(fit, cells = 2e7) {
  r <- fit$records$dense_check
  md <- fit$spec$module
  d <- as.integer(fit$spec$d %||% 0L)
  if (!isTRUE(r$warned) || is.null(r$value) || !d %in% 1:2 || length(md$graph_plan$elim_tree$folded_spec)) return(NULL)
  if (any(!vapply(md$rules, \(x) is.null(x$points), logical(1)))) return(NULL)
  to <- if (d == 1L) 61L else 21L
  n <- fit$data[[1L]]$shape[1L]
  width <- max(vapply(fit$data, \(t) t$numel() / n, numeric(1)))
  if (to <= fit$spec$points || n * width * to^d > cells) NULL else to
}

jaba_fit_once <- function(model, data, method, inits, coords, se, units, points, K, hessian, fixed, threads, maxit, seed, checks,
                          jacobian, boundary, slope_prior, psi_opt, method_missing, ..., quiet = FALSE) {
  if (method == "ml") method <- "mml"
  if (method %in% c("mala", "chees_hmc")) {
    warning(sprintf("jaba_fit: method = \"%s\" is deprecated; use jaba_draws(model, data, sampler = \"%s\")", method, method),
      call. = FALSE)
    return(jaba_draws(model, data, sampler = method, inits = inits, coords = coords, units = units, points = points, K = K,
      hessian = hessian, fixed = fixed, threads = threads, maxit = maxit, seed = seed, ...))
  }
  if (is.data.frame(data)) data <- as.list(data)
  # 檢查 ... 裡的不認識參數名，立刻報錯並提示拼寫相近項（避免 mehtod = "mml" / 裸 S = 64 被默默吞掉）
  dots <- list(...)
  setup_formals <- names(formals(lumos_setup))
  fit_formals <- names(formals(lumos_fit))
  allowed_dots <- union(
    setdiff(setup_formals, c("module", "embedding", "objective", "points", "K", "seed", "hessian", "psi_method", "cvi")),
    setdiff(fit_formals, c("spec", "data", "se", "units", "threads", "maxit", "fixed"))
  )
  allowed_dots <- union(allowed_dots, c("psi_method", "cvi"))
  if (length(dots) > 0L) {
    dnm <- names(dots) %||% rep("", length(dots))
    if (any(dnm == "")) {
      stop("jaba_fit: unnamed extra arguments in `...` are not allowed", call. = FALSE)
    }
    bad_dots <- setdiff(dnm, allowed_dots)
    if (length(bad_dots) > 0L) {
      all_known <- union(setdiff(names(formals(jaba_fit)), "..."), allowed_dots)
      hints <- vapply(bad_dots, function(b) {
        if (identical(b, "S")) return("`S` (pass `cvi = list(S = ...)` or `|> variational(S = ...)`)")
        d_edit <- utils::adist(b, all_known)[1L, ]
        best <- all_known[which.min(d_edit)]
        if (min(d_edit) <= 2L) sprintf("`%s` (did you mean `%s`?)", b, best) else sprintf("`%s`", b)
      }, character(1))
      stop("jaba_fit: unrecognized argument(s): ", paste(hints, collapse = ", "), call. = FALSE)
    }
  }
  # 僅在純單位層 |> vi()/|> variational()（沒有同時指定 quadrature() 的跨單位 CVI）時自動切換至 method = "elbo"
  if (method_missing && inherits(model, "jaba_dsl")) {
    has_vi <- any(c("vi", "variational") %in% all.names(model$expr)) ||
      any(vapply(model$inference %||% list(), \(x) x$name %in% c("vi", "variational"), logical(1)))
    has_quad <- any(c("quadrature", "grid") %in% all.names(model$expr)) ||
      any(vapply(model$inference %||% list(), \(x) x$name %in% c("quadrature", "grid"), logical(1)))
    if (has_vi && !has_quad) method <- "elbo"
  }
  is_bayes <- method == "map"

  # MAP 的目標（D13）：預設不含 Jacobian（眾數在自然尺度，和 Stan optimize、PyMC find_MAP 相同），
  # 被積掉的潛在變項的尺度參數加 boundary-avoiding 項，鑑別度用 floating 先驗（jaba_map_outer()）
  outer <- if (is_bayes && inherits(model, "jaba_dsl")) {
    jaba_map_outer(model, jacobian = isTRUE(jacobian), boundary = isTRUE(boundary), slope_prior = slope_prior, data = data, fixed = fixed)
  } else {
    list()
  }
  gm <- if (inherits(model, "jaba_dsl")) {
    gen_model(model, data, inits = inits, bayes = is_bayes, points = points, coords = coords, outer = outer)
  } else {
    model
  }
  if (inherits(gm, "gen_refused")) {
    stop("jaba_fit: ", attr(gm, "why"), call. = FALSE)
  }
  if (is.list(gm)) jaba_refuse_cut(gm$cut)
  # 雙變數 bifactor 的 g |> vi() + s |> quadrature() 仍屬單位層 VI（gm$vi_vars 非空且 gm$psi_method != "cvi"），維持 method = "elbo"
  if (method_missing && length(gm$vi_vars %||% character()) > 0L && !identical(gm$psi_method, "cvi")) {
    method <- "elbo"
    if (is_bayes && inherits(model, "jaba_dsl")) {
      is_bayes <- FALSE
      gm <- gen_model(model, data, inits = inits, bayes = FALSE, points = points, coords = coords, outer = list())
    }
  }
  psi_method_eff <- if (identical(psi_opt, "auto")) {
    dots_pm <- dots$psi_method
    if (!is.null(dots_pm)) dots_pm else (gm$psi_method %||% "laplace")
  } else {
    psi_opt
  }
  if (identical(psi_method_eff, "cvi")) {
    if (length(gm$psi %||% character()) == 0L) {
      stop("jaba_fit: psi = \"cvi\" requires a shared psi layer (e.g. crossed random effects or |> laplace() / |> variational())", call. = FALSE)
    }
    if (as.integer(gm$d %||% 0L) == 0L) {
      stop("jaba_fit: psi = \"cvi\" requires one side to be integrated by quadrature (d >= 1); mark the person/unit latent variable with `|> quadrature()` and the shared latent with `|> variational()` or `|> laplace()`", call. = FALSE)
    }
  }
  if (method %in% c("elbo", "iwvi") && is.list(gm)) jaba_check_vi(gm, model, method, fixed)
  # 偵測疑似忘記加 |> quadrature() / |> laplace() 的高維外層參數（例如 300 人的 theta 未標註積分）
  if (isTRUE(checks) && as.integer(gm$d %||% 0L) == 0L && length(gm$psi %||% character()) == 0L) {
    outer_nm <- setdiff(names(gm$par), gm$psi)
    big_outer <- outer_nm[vapply(outer_nm, \(v) as.integer(gm$par[[v]]$numel()) >= 30L, logical(1))]
    if (length(big_outer) > 0L) {
      v <- big_outer[1L]
      # 有 fix() 的變數不能標記：先驗有未知數時才會被積掉，把那個未知數固定住就是原來的模式
      warning(sprintf("jaba_fit: %s has %d free outer elements and no integrated latent variables; if this is a person/group random effect, %s",
        v, as.integer(gm$par[[v]]$numel()), if (v %in% jaba_fix_vars(model)) {
          jaba_fix_advice(v)
        } else "add `|> quadrature()` or `|> laplace()` in jaba_model()"), call. = FALSE)
    }
  }

  emb <- if (method %in% c("elbo", "iwvi")) "learned" else "solved"
  obj <- switch(method,
    mml = "mml",
    map = "mml",
    laplace = "laplace",
    elbo = "elbo",
    iwvi = "iwae"
  )
  K_arg <- if (method == "iwvi" && is.null(K)) 16L else K

  cvi_arg <- dots$cvi %||% list()
  if (identical(psi_method_eff, "cvi") && is.null(cvi_arg$S) && length(gm$cvi_psi_vars %||% character()) > 0L) {
    r1 <- gm$rules[[gm$cvi_psi_vars[1L]]]
    if (!is.null(r1$S)) cvi_arg$S <- as.integer(r1$S)
  }
  # 摺疊的特定因素：一列裡有「題目 × 節點」個元素，節點固定的逐列 Hessian 要記住它們的每一對（21 點、30 題時用到 29 GB）。
  # 一般的 Hessian 不到 0.3 GB
  if (identical(hessian, "auto") && is.list(gm) && length(gm$graph_plan$elim_tree$folded_spec)) hessian <- "exact"
  setup_args <- c(
    list(module = gm, embedding = emb, objective = obj, points = points, K = K_arg,
         seed = seed, hessian = hessian, psi_method = psi_method_eff, cvi = cvi_arg),
    dots[intersect(names(dots), setdiff(setup_formals, c("module", "embedding", "objective", "points", "K", "seed", "hessian", "psi_method", "cvi")))]
  )
  spec <- do.call(lumos_setup, setup_args)
  # 模式裡寫的方法沒有照用：說一次，擬合之前說（擬合停下時也看得到）。psi = "laplace" 蓋過 variational() 的是警告
  marks <- if (is.list(gm)) jaba_mark_notes(list(gm), spec, method)
  over <- !identical(psi_method_eff, "cvi") & names(marks) == "shared"
  if (any(over)) warning("jaba_fit: ", marks[over], call. = FALSE)
  if (!quiet && any(!over)) message("jaba_fit: ", paste(marks[!over], collapse = ". "))

  fixed_unc <- if (!is.null(fixed)) {
    if (is.list(gm) && is.function(gm$transform$to_unconstrained)) {
      gm$transform$to_unconstrained(fixed)
    } else {
      fixed
    }
  }
  fit_args <- c(
    list(spec = spec, se = isTRUE(se), units = isTRUE(units), threads = threads, maxit = maxit, fixed = fixed_unc),
    dots[intersect(names(dots), setdiff(fit_formals, c("spec", "data", "se", "units", "threads", "maxit", "fixed")))]
  )
  # 預設的檢查（E14）：求積檢查（加 2 點重算一次目標）與 CVI 的共用層檢查（lumos_callback_psi_check）
  if (isTRUE(checks) && method %in% c("mml", "map")) {
    cbs <- fit_args$callbacks %||% list()
    if (identical(psi_method_eff, "cvi")) {
      if (!any(vapply(cbs, \(cb) identical(cb$name, "psi_check"), logical(1)))) cbs <- c(cbs, list(lumos_callback_psi_check()))
    } else {
      # 摺疊掉的特定因素有自己的固定節點：檢查時一起加多
      fold <- if (is.list(gm)) gm$graph_plan$elim_tree$folded_spec
      refine <- if (length(fold) && inherits(model, "jaba_dsl")) function() {
        g2 <- gen_model(model, data, inits = inits, bayes = is_bayes, points = points, coords = coords, outer = outer, check = FALSE, fold_fine = TRUE)
        if (!gen_ok(g2)) return(NULL)
        list(module = g2, label = paste(sprintf("%d points for `%s`", g2$graph_plan$elim_tree$folded_points, fold), collapse = ", "))
      }
      if (!any(vapply(cbs, \(cb) identical(cb$name, "quad_check"), logical(1)))) cbs <- c(cbs, list(lumos_callback_quad_check(refine = refine)))
    }
    fit_args$callbacks <- cbs
  }
  lap <- NULL
  if (isTRUE(checks) && is.list(gm) && method %in% c("mml", "map", "laplace")) {
    lv <- c(if (identical(psi_method_eff, "laplace")) gm$psi, if (method == "laplace") setdiff(gm$graph_plan$buckets$quadrature, gm$psi))
    lap <- jaba_check_laplace(model, data, lv, crossed = as.integer(gm$d %||% 0L) > 0L && method != "laplace")
  }
  again <- jaba_class_fit(fit_args, gm, \(g) do.call(lumos_setup, utils::modifyList(setup_args, list(module = g))), seed = seed)
  fit <- again$fit
  gm <- again$gm
  fit <- jaba_held_fit(fit, gm)
  if (is.list(gm) && isTRUE(se)) fit <- jaba_bound_se(fit, warn = isTRUE(checks))
  if (is.list(gm) && isTRUE(se) && isTRUE(checks)) fit <- jaba_flat_note(fit)
  if (is_bayes) fit$loglik <- jaba_map_loglik(fit, model, data, inits, coords)
  if (is.list(gm) && isTRUE(checks) && method %in% c("mml", "map", "laplace", "iwvi")) {
    fit <- jaba_bend_check(jaba_dense_check(fit, method = method))
  }
  if (!is.null(lap)) fit$records$laplace_counts <- lap
  if (isTRUE(checks) && method %in% c("mml", "map", "laplace")) {
    sc <- jaba_check_slopes(jaba_mark_held(model, if (is.list(gm)) gm$held_how), fit)
    if (!is.null(sc)) fit$records$latent_slope <- sc
    jaba_check_df(model, fit)
  }
  if (is_bayes) {
    oi <- if (is.list(gm)) gm$outer_info
    fit$records$map <- list(jacobian = isTRUE(gm$jacobian), boundary_avoiding = oi$boundary %||% character(),
      slope_prior = if (length(oi$slope)) slope_prior else "none", slope_params = names(oi$slope %||% list()),
      slope_written = oi$slope_written, no_boundary = oi$no_boundary)
    if (isTRUE(checks)) fit$records$map$at_boundary <- jaba_check_boundary(jaba_mark_held(model, if (is.list(gm)) gm$held_how), fit)
  }
  if (isTRUE(checks) && is_bayes) jaba_check_raw_prior(model, fit, data, inits, coords)
  if (length(marks)) fit$records$marks <- marks
  if (is.list(gm)) fit$records$methods <- tryCatch(jaba_method_lines(gm, fit, method, fit$records$map), error = \(e) NULL)
  # 各類相同的起始值換過之後：之後用同一份模式重新擬合時（jaba_draws()、jaba_dif_tree()）從找到的估計值出發，類別的號碼才不會變
  if (isTRUE(fit$records$class_starts$replaced) && inherits(model, "jaba_dsl")) {
    ci <- gm$classes
    inits[names(ci$vars)] <- Map(\(x, e) if (length(e$dims) > 1L) array(x, e$dims) else x,
      ci$value(if (is.function(gm$bounded)) gm$bounded(fit$par) else fit$par), ci$vars)
  }
  # jaba_draws(fit) 需要時用同一份模式與資料重建含 Jacobian 的目標
  fit$jaba_call <- list(model = model, data = data, inits = inits, coords = coords, points = points, K = K,
    hessian = hessian, fixed = fixed, threads = threads, maxit = maxit, seed = seed, psi = psi_opt, dots = list(...),
    map = list(jacobian = isTRUE(jacobian), boundary = isTRUE(boundary), slope_prior = slope_prior))
  fit
}

# 估計值跑到範圍的盡頭（SD 估計成 0、猜測參數估計成 0、沒有人選的類別）：log、logit 尺度上的目標是平的，那裡的標準誤可以是幾萬，沒有意義。
# 沒有標準誤時 lumos 已經說了
jaba_flat_note <- function(fit) {
  if (is.null(fit$vcov)) return(fit)
  flat <- cut_flat_scales(fit)
  # 三明治的變異數不是曲率：平的地方它可以很小。那時也看 Hessian
  if (identical(fit$records$se_kind, "sandwich")) flat <- sort(union(flat, cut_flat_scales(replace(fit, "vcov", list(NULL)))))
  nm <- setdiff(cut_free_names(fit)$nm[flat], fit$records$at_bound)
  if (!length(nm)) return(fit)
  fit$records$flat_scales <- nm
  warning(sprintf(paste0("jaba_fit: the likelihood is flat at the estimate of %s%s, as it is for an SD estimated at 0, a probability at 0 or 1, ",
    "or a threshold equal to the one before it. The standard error there has no meaning"), paste(sprintf("`%s`", utils::head(nm, 6L)), collapse = ", "),
    if (length(nm) > 6L) sprintf(" and %d more", length(nm) - 6L) else ""), call. = FALSE)
  fit
}

# MAP，而且共變量的平均數比 SD 大很多（年份）：截距是共變量等於 0 時的值，離 0 很遠，它的先驗把截距和斜率一起拉走。
# ML 沒有這個問題。截距的先驗拿掉之後，斜率會移動 0.3 個標準誤以上，或標準誤會大 1.3 倍以上時才警告
jaba_check_raw_prior <- function(model, fit, data, inits = NULL, coords = NULL) {
  if (!inherits(model, "jaba_dsl")) return(invisible())
  x <- tryCatch(jaba_data_slopes(model, data, cut_free_names(fit)$nm), error = \(e) NULL)
  if (!length(x$far)) return(invisible())
  v <- tryCatch(jaba_prior_pull(model, fit, data, inits, coords, x), error = \(e) NULL)
  # 沒有 Hessian（se = FALSE）：lumos 記下的數字很大的共變量的斜率（records$raw_units）
  if (is.null(v)) v <- intersect(x$far, fit$records$raw_units)
  if (!length(v)) return(invisible())
  warning(sprintf(paste0("jaba_fit: %s looks like the slope of a predictor whose mean is large for its SD, such as a calendar year. The intercepts are ",
    "then the values at 0 of the predictor, far from 0, and their priors pull them and the slope. Subtract the mean of the predictor ",
    "and divide it by its SD, or use method = \"mml\""), paste(sprintf("`%s`", utils::head(v, 5L)), collapse = ", ")), call. = FALSE)
}

# 每個外層參數元素（nm）乘在什麼資料上。隨機斜率的平均數（b ~ normal(g, sb)，b[sc] * x）算是乘在 x 上。
# far：資料的平均數大於 5 個 SD（mean：平均數）。資料是幾個因子的乘積時（年份乘上權重、已知的鑑別度或 0/1 變數），有一個因子是這樣就算。
# slope：其他有三個以上不同值的資料；free：有不乘資料的地方，不是 SD，也不是潛在變項的斜率（截距這一類）。
# hidden：有積掉的變數是這一類；spread：在 SD 或形狀參數裡的參數。
# dummy：其他只有兩個值的資料。mixed：far 裡，乘積有正有負、平均數接近 0 的（標準化的變數乘上年份）
jaba_data_slopes <- function(model, data, nm) {
  if (length(model$data)) data <- utils::modifyList(as.list(model$data), as.list(data %||% list()))
  base <- sub("\\[.*$", "", nm)
  st <- lapply(jaba_statements(model), \(s) list(v = all.vars(s[[2L]])[1L], e = s[[3L]], dist = jaba_unpipe(s[[3L]])$dist))
  left <- vapply(st, `[[`, "", "v")
  latent <- setdiff(left, c(base, names(data)))
  # 整個 SD（或形狀參數）乘上的參數：e、e * w、e / sqrt(n)。exp(k * x) 裡的不算
  whole <- function(e) {
    if (is.name(e)) return(as.character(e))
    if (!is.call(e) || !is.name(e[[1L]])) return(NULL)
    f <- as.character(e[[1L]])
    if (f == "[") whole(e[[2L]]) else if (f %in% c("(", "*", "/", "^", "sqrt")) unlist(lapply(as.list(e)[-1L], whole))
  }
  sds <- unlist(lapply(st, \(s) lapply(c("sigma", "s", "sd", "phi", "alpha", "shape", "nu"), \(a) jaba_dist_arg(s$dist, a))))
  scale <- unlist(lapply(sds, whole))
  # 算不出來的那一次出現不看：x 不是數字
  safe <- function(x) tryCatch(x, error = \(e) matrix(""), warning = \(w) matrix(""))
  times <- function(fac) {
    f <- Filter(\(e) length(all.vars(e)) && all(all.vars(e) %in% names(data)), fac)
    if (length(f)) safe(as.matrix(Reduce(`*`, lapply(f, eval, data, model$env)))) else matrix(1)
  }
  # 乘積裡平均數大於 5 個 SD 的因子，每一欄一個平均數（沒有時 NA）
  parts <- function(e) {
    f <- if (is.call(e) && is.name(e[[1L]])) as.character(e[[1L]]) else ""
    if (f == "(") parts(e[[2L]]) else if (f == "*") c(parts(e[[2L]]), parts(e[[3L]])) else
      if (f == "/" && length(e) == 3L) c(parts(e[[2L]]), list(call("/", 1, e[[3L]]))) else list(e)
  }
  large <- function(fac) {
    out <- NA_real_
    for (e in unlist(lapply(fac, parts))) if (length(all.vars(e)) && all(all.vars(e) %in% names(data))) {
      z <- safe(as.matrix(eval(e, data, model$env)))
      if (!is.numeric(z) || nrow(z) < 2L) next
      m <- abs(colMeans(z, na.rm = TRUE))
      sd <- apply(z, 2L, stats::sd, na.rm = TRUE)
      out <- first_of(out, ifelse(!is.na(sd) & sd > 0 & m > 5 * sd, m, NA_real_))
    }
    out
  }
  first_of <- function(a, b) {
    n <- max(length(a), length(b))
    if (n %% length(a) || n %% length(b)) return(NA_real_)
    ifelse(is.na(rep(a, length.out = n)), rep(b, length.out = n), rep(a, length.out = n))
  }
  # v 的每一次出現：下標、乘在它上面的資料、乘在它上面的有沒有潛在變項
  occ <- function(v, seen = v) {
    out <- list()
    for (s in st) {
      mu <- if (!s$v %in% c(names(data), seen)) jaba_dist_arg(s$dist, "mu")
      up <- if (v %in% all.vars(mu)) occ(s$v, c(seen, s$v))
      for (p in up) for (o in jaba_occurrences(mu, v)) {
        z <- times(o$fac)
        # b[sc, 2] * x，b ~ multi_normal(mb, ...)：mb 的第 2 個；其他的下標是組別
        k <- if (length(p$idx) == 2L) jaba_number(p$idx[[2L]])
        i <- k %||% if (length(p$idx)) tryCatch(eval(p$idx[[1L]], data, model$env), error = \(e) NULL)
        if (nrow(z) > 1L && !is.null(i)) z <- z[i, , drop = FALSE]
        x <- safe(if (length(p$x) == 1L) p$x[1L] * z else as.matrix(drop(p$x) * drop(z)))
        out <- c(out, list(list(idx = if (length(o$idx) || is.null(k)) o$idx else list(k), x = x, big = first_of(large(o$fac), p$big), lat = p$lat)))
      }
      if (!length(up)) for (o in jaba_occurrences(s$e, v)) {
        out <- c(out, list(list(idx = o$idx, x = times(o$fac), big = large(o$fac), lat = any(unlist(lapply(o$fac, all.vars)) %in% latent))))
      }
    }
    out
  }
  far <- slope <- dummy <- mixed <- free <- character()
  mean <- c()
  for (v in unique(base)) for (o in tryCatch(occ(v), error = \(e) NULL)) {
    own <- nm[base == v]
    # 常數的下標：b[2]、b[sc, 2]
    if (length(own) > 1L) for (j in seq_along(o$idx)) if (!is.null(k <- jaba_number(o$idx[[j]]))) {
      own <- own[vapply(strsplit(gsub("^.*\\[|\\]$", "", own), ", *"), \(i) identical(suppressWarnings(as.numeric(i[j])), as.numeric(k)), NA)]
    }
    x <- o$x
    if (!is.numeric(x)) next
    of <- function(hit) if (!any(hit)) character() else if (length(own) == ncol(x)) own[hit] else own
    sd <- if (nrow(x) > 1L) apply(x, 2L, stats::sd, na.rm = TRUE) else rep(0, ncol(x))
    if (v %in% scale) next
    m <- abs(colMeans(x, na.rm = TRUE))
    big <- sd > 0 & m > 5 * sd
    part <- if (ncol(x) %% length(o$big)) NA_real_ else rep(o$big, length.out = ncol(x))
    mixed <- c(mixed, of(!big & !is.na(part) & m < 0.5 * sd))
    m <- ifelse(big | is.na(part), m, pmin(part, colMeans(abs(x), na.rm = TRUE)))
    big <- big | (sd > 0 & !is.na(part))
    far <- c(far, of(big))
    mean[of(big)] <- if (length(own) == ncol(x)) m[big] else max(m[big], 0)
    slope <- c(slope, of(apply(x, 2L, \(z) length(unique(z[!is.na(z)])) > 2L)))
    if (!o$lat) free <- c(free, of(sd == 0))
    if (!o$lat) dummy <- c(dummy, of(apply(x, 2L, \(z) length(unique(z[!is.na(z)])) == 2L)))
  }
  hidden <- any(vapply(latent, \(v) any(vapply(tryCatch(occ(v), error = \(e) NULL), \(o) nrow(o$x) == 1L, NA)), NA))
  list(far = intersect(nm, far), mean = mean, slope = setdiff(slope, far), free = setdiff(free, c(far, slope)), hidden = hidden,
    spread = unlist(lapply(sds, all.vars)), dummy = setdiff(dummy, c(far, slope, free)), mixed = mixed)
}

# x$far 裡被截距的先驗拉走的：從估計值走一步 Newton，目標裡截距的先驗只留 1%（全部拿掉時，只有先驗分得開的截距沒有解）。
# 模組的 prior() 是負的 log 先驗，兩份模組（貝氏與 ML）的差只有外層參數的先驗與 Jacobian。
# 先拿掉 x$free 的先驗。截距在裡面時：斜率加 1，它就減少那份資料的平均數（這裡只要十分之一以上）。不在時加上其他的（0/1 變數的係數、SD、
# 乘在權重上的截距），只留下別的共變量的斜率；它們要讓斜率的變異數膨脹 10 倍（平均數比 SD 大很多的資料幾乎是常數）才算包含截距。
# 還是不在：截距都積掉了，或停在先驗的盡頭，這裡算不出來，改用 records$raw_units；沒有截距時不警告。沒有 Hessian 時 NULL
# 乘在資料上的參數對年份來說也可以是截距：rate * exposure、m0 * w 旁邊有 g * year * w、k * (0/1) 旁邊有 g * year * (0/1)。同一個變數的元素
# （或所有乘在 0/1 變數上的）一起讓年份的斜率的變異數膨脹 26 倍以上（平均數大於 5 個 SD 的資料旁邊的截距就是這樣）時，算是截距。
# 幾個正的截距裡有一個估計成 0：它的界限也把斜率拉走，這裡算不出多少，也改用 records$raw_units
jaba_prior_pull <- function(model, fit, data, inits, coords, x) {
  mod <- fit$spec$module
  th <- setdiff(names(fit$par), fit$spec$psi)
  at <- lumos_pack(fit$par[th])
  free <- !(fit$records$fixed_mask %||% rep(FALSE, length(at)))
  lab <- cut_free_names(fit)
  nm <- lab$nm
  H <- fit$hessian
  if (is.null(H) || nrow(H) != sum(free)) return(NULL)
  kind <- rep(vapply(mod$fixed_meta[th], \(m) as.character(m$kind)[1L], ""), vapply(fit$par[th], \(t) as.integer(t$numel()), 1L))
  # 有序的切點是每一塊的第一個。有界限的換過尺度，它的先驗是平的
  on <- (kind %in% c("identity", "log", "logit") | (kind == "ordered" & is.na(lab$before))) & free
  if (is.function(mod$bounded)) on <- on & lumos_pack(mod$bounded(fit$par)[th]) == at
  # 自然尺度對這個尺度的微分：正的截距，它的先驗在自然尺度上拉
  J <- ifelse(kind == "log", exp(at), ifelse(kind == "logit", stats::dlogis(at), 1))
  g0 <- gen_model(model, data, inits = inits, bayes = FALSE, coords = coords, check = FALSE)
  grad <- function(z) {
    par <- fit$par
    par[th] <- lapply(lumos_unpack(z, fit$par[th]), \(t) t$detach()$clone()$requires_grad_(TRUE))
    d <- mod$prior(par)
    if (is.function(g0$prior)) d <- d - g0$prior(if (is.function(mod$bounded)) mod$bounded(par) else par)
    # 先驗都是平的
    if (!d$requires_grad) return(numeric(length(at)))
    unlist(Map(\(g, p) if (inherits(g, "torch_tensor") && length(g)) as.numeric(g$reshape(-1L)) else numeric(p$numel()),
      torch::autograd_grad(d, par[th], allow_unused = TRUE), par[th]))
  }
  # 停在界限上的：先驗把它固定在那裡。估計成 0（log 尺度上沒有曲率）的：不知道資料會把它拉多遠，當成已知
  held <- nm %in% fit$records$at_bound
  lost <- kind %in% c("log", "logit") & (held | replace(numeric(length(at)), free, diag(H)) < 1 / 400)
  on <- on & !lost
  base <- sub("\\[.*$", "", nm)
  V <- pd_inverse(H[!(lost | held)[free], !(lost | held)[free], drop = FALSE])
  if (is.null(V)) return(NULL)
  se <- replace(rep(NA_real_, length(at)), free & !lost & !held, sqrt(diag(V)))
  use <- which(free & !lost)
  H <- H[!lost[free], !lost[free], drop = FALSE]
  nat <- function(z) ifelse(kind == "log", exp(z), ifelse(kind == "logit", stats::plogis(z), z))
  slope <- function(z) grad(z) / ifelse(kind == "log", exp(z), ifelse(kind == "logit", stats::dlogis(z), 1))
  # on 的先驗在自然尺度上的曲率，換回這個尺度
  curve <- function(on) {
    h <- 1e-4 * (1 + abs(at)) * on
    ifelse(on, J^2 * (slope(at + h) - slope(at - h)) / (nat(at + h) - nat(at - h)), 0)
  }
  g <- grad(at)
  pull <- function(on, curv) {
    curv <- curv * on
    H1 <- H - diag(0.99 * curv[use], length(use))
    V1 <- pd_inverse(H1)
    if (is.null(V1)) return(NULL)
    full <- \(z) replace(rep(NA_real_, length(at)), use, z)
    s1 <- full(sqrt(diag(V1)))
    list(H = H1, on = which(on[use]), moves = full(abs(as.numeric(V1 %*% (0.99 * g * on)[use]))) > 0.3 * s1 | s1 > 1.3 * se)
  }
  # 斜率 k 的變異數因為 on 膨脹幾倍
  vif <- function(p, k) {
    k <- match(k, use)
    if (is.na(k)) return(0)
    i <- c(k, setdiff(p$on, k))
    B <- pd_inverse(p$H[i, i, drop = FALSE])
    if (is.null(B)) Inf else B[1L, 1L] * p$H[k, k]
  }
  # 斜率 k 加 1 時，on 裡面的參數最多移動多少
  shift <- function(p, k) {
    B <- if (length(p$on) && k %in% use) pd_inverse(p$H[p$on, p$on, drop = FALSE])
    if (is.null(B)) return(numeric(length(p$on)))
    i <- use[p$on]
    as.numeric(abs(B %*% p$H[p$on, match(k, use)]) * ifelse(kind[i] == "log", pmax(1, J[i]), J[i]))
  }
  all <- curve(on)
  other <- on & nm %in% c(x$slope, x$dummy)
  on <- on & !nm %in% x$slope
  key <- ifelse(nm %in% x$dummy, "0/1", base)
  # 這些參數的先驗拿掉之後，斜率 k 的變異數膨脹幾倍
  joint <- function(v, k, with = FALSE) {
    p <- pull((other & key == v | with) & seq_along(nm) != k, all)
    if (is.null(p)) Inf else vif(p, k)
  }
  stand_in <- function(k) other & key %in% Filter(\(v) joint(v, k) >= 26, unique(key[other])) & seq_along(nm) != k
  # seen：斜率改變時跟著移動的截距
  edge <- (lost | held) & !base %in% x$spread
  zero <- function(k, seen = NULL) {
    any(edge & nm %in% x$free & (kind == "log" | base %in% seen)) ||
      any(vapply(unique(key[edge & kind == "log" & nm %in% c(x$slope, x$dummy)]), \(v) {
        f <- on & nm %in% x$free
        any(other & key == v) && joint(v, k, f) >= 1.5 * joint("", k, f)
      }, NA))
  }
  blind <- x$hidden || any((lost | held) & nm %in% x$free)
  hit <- function(k) {
    own <- seq_along(nm) == k
    also <- stand_in(k)
    raw <- nm[k] %in% setdiff(fit$records$raw_units, x$mixed)
    near <- on & nm %in% x$free | also
    first <- pull(near, all)
    if (is.null(first)) return(TRUE)
    s <- shift(first, k) >= 0.1 * x$mean[[nm[k]]]
    if (any(s)) {
      if (first$moves[k] || (raw && zero(k, base[use[first$on][s]]))) return(TRUE)
      # 年份和它的平方：平方的係數也被年份的係數的先驗拉走
      far <- on & nm %in% x$far & !own
      if (vif(replace(first, "on", list(union(first$on, which(far[use])))), k) < 100 * vif(first, k)) return(FALSE)
      p <- pull(near | far, all)
      return(is.null(p) || p$moves[k])
    }
    p <- pull((on | also) & !own, all)
    if (is.null(p) || vif(p, k) >= 10) return(is.null(p) || p$moves[k])
    raw && (blind || zero(k))
  }
  k <- which(nm %in% x$far & free)
  nm[k][vapply(k, \(k) isTRUE(hit(k)), NA)]
}

jaba_fix_advice <- function(v) {
  sprintf(paste0("give its prior an unknown SD, `s ~ half_normal(1)` and `%s ~ normal(0, s, dim = ...) |> fix(...)`: it is then integrated out. ",
    "jaba_fit(fixed = list(s = 1)) holds the SD at 1"), v)
}
# method = "elbo"、"iwvi"：每個單位要有自己的、被積掉的潛在變項。lumos 也會擋下，但是它的話沒有說怎麼辦
jaba_check_vi <- function(gm, model, method, fixed = NULL) {
  use <- "Use method = \"map\" or \"mml\""
  if (length(gm$psi)) {
    v <- sprintf("`%s`", gm$psi)
    stop(sprintf(paste0("jaba_fit: method = \"%s\" needs latent variables that belong to one unit each, such as the ability of a person. ",
      "The units share %s. %s"), method, paste(v, collapse = ", "), use), call. = FALSE)
  }
  if (as.integer(gm$d %||% 0L) == 0L) {
    v <- intersect(jaba_fix_vars(model), names(gm$par))
    v <- v[vapply(v, \(k) as.integer(gm$par[[k]]$numel()) > 1L, logical(1))]
    stop(sprintf("jaba_fit: method = \"%s\" needs a latent variable that is integrated out, and this model has none. %s", method,
      if (length(v)) sprintf("If `%s` is a latent variable, %s. If not, use method = \"map\" or \"mml\"", v[1L], jaba_fix_advice(v[1L])) else use), call. = FALSE)
  }
  if (method == "iwvi" && length(fixed)) {
    stop("jaba_fit: `fixed` cannot be used with method = \"iwvi\". Use method = \"mml\", \"map\" or \"elbo\"", call. = FALSE)
  }
}

# 有折角的函數（max()、abs()）：某些單位的眾數正好在折角上時，lumos 找不到眾數。用使用者的名字說原因
jaba_run_fit <- function(fit_args, gm) {
  tryCatch(do.call(lumos_fit, fit_args), error = function(e) {
    b <- if (is.list(gm)) gm$bends
    if (!grepl("cannot be evaluated|mode search|not a maximum|no mode found", conditionMessage(e))) stop(e)
    # lumos 的原因，去掉它自己的建議（下面用 jaba_fit() 的詞講）
    said <- sub("\\. (It could not be evaluated at the starting|Give starting) values.*$", "", sub("^lumos: ", "", conditionMessage(e)))
    if (identical(fit_args$spec$embedding, "learned")) {
      me <- if (identical(fit_args$spec$objective, "elbo")) "elbo" else "iwvi"
      stop(sprintf("jaba_fit: method = \"%s\" found no estimates (%s). Give starting values (`inits`), for example the estimates of method = \"mml\", or use method = \"mml\"",
        me, said), call. = FALSE)
    }
    if (!length(b)) {
      cvi <- identical(fit_args$spec$psi_method, "cvi")
      lap <- if (is.list(gm)) c(if (!cvi) gm$psi, if (identical(fit_args$spec$objective, "laplace")) gm$graph_plan$buckets$quadrature)
      v <- if (length(lap)) lap else if (is.list(gm)) gm$graph_plan$buckets$quadrature
      if (!length(v)) stop(e)
      v <- paste(sprintf("`%s`", unique(v)), collapse = ", ")
      stop(sprintf(paste0("jaba_fit: the integral over %s cannot be computed (%s). %s puts its nodes at the peak of the density of %s and needs one ",
        "peak with a finite curvature there. A function like theta^2 or sqrt(theta^2) can give two peaks or a sharp corner. %s, or write the model with ",
        "a function that rises or falls over the whole range. Bad starting values are another possible cause: give `inits`"), v,
        said, if (length(lap)) "The Laplace approximation" else "Adaptive quadrature", v,
        if (any(lap %in% gm$psi & lap %in% names(gm$held_how))) "Use jaba::cond_gibbs()" else
          if (any(lap %in% names(gm$held_how))) "Use `points = 61` in jaba_fit() with method = \"map\" or \"mml\", or jaba::cond_gibbs()" else
          if (length(lap)) "Use `|> quadrature(points = 61)` with method = \"map\" or \"mml\", or jaba::cond_gibbs()" else
          "Use jaba::cond_ecm(adaptive = FALSE) or jaba::cond_gibbs()"), call. = FALSE)
    }
    stop(sprintf(paste0("jaba_fit: the integral over `%s` cannot be computed. `%s` depends on it through `%s`, which has a bend, and for some units the ",
      "peak of the posterior lies on the bend, where adaptive quadrature finds no curvature. Use jaba::cond_ecm(adaptive = FALSE) or ",
      "jaba::cond_gibbs(), or write a smooth function, for example log(1 + exp(5 * x)) / 5 for max(x, 0)"),
      paste(b[[1L]]$vars, collapse = "`, `"), names(b)[1L], b[[1L]]$call), call. = FALSE)
  })
}

# MAP 估計值上不含先驗的對數概似（logLik()、AIC()、BIC() 用）。目標 = 概似 + 外層的先驗項，先驗項不含隨機效果，
# 所以不改變它們的眾數與 Hessian：把有先驗與沒有先驗兩個版本的外層項相減就好，不必再積分一次
jaba_map_loglik <- function(fit, model, data, inits, coords) {
  if (!inherits(model, "jaba_dsl") || is.null(fit$value)) return(NULL)
  g0 <- tryCatch(gen_model(model, data, inits = inits, bayes = FALSE, coords = coords, check = FALSE), error = \(e) NULL)
  if (!is.list(g0) || inherits(g0, "gen_refused")) return(NULL)
  outer <- function(mod, par) if (is.function(mod$prior)) as.numeric(torch::with_no_grad(mod$prior(par))$cpu()) else 0
  tryCatch(-as.numeric(fit$value) + outer(fit$spec$module, fit$par) - outer(g0, if (is.function(fit$spec$module$bounded)) fit$spec$module$bounded(fit$par) else fit$par), error = \(e) NULL)
}

#' @export
fit.jaba_dsl <- function(object, data = NULL, ...) {
  jaba_fit(object, data = data, ...)
}

#' @export
fit.jaba_check_result <- function(object, ...) {
  jaba_fit(object$gen, ...)
}

#' Save a fit to a file and read it back
#'
#' `saveRDS()` cannot write torch tensors, so a fit read back with `readRDS()` is empty. These functions write the
#' tensors too, and the loaded fit works as before. They are [lumos::lumos_save()] and [lumos::lumos_load()].
#'
#' @param fit A fit of [jaba_fit()], draws of [jaba_draws()], or another object that holds them.
#' @param file Path of the file.
#' @param ... Arguments of [lumos::lumos_save()] or [lumos::lumos_load()].
#' @return `jaba_save()`: `file`, invisibly. `jaba_load()`: the object.
#' @export
jaba_save <- function(fit, file, ...) lumos_save(fit, file, ...)

#' @rdname jaba_save
#' @export
jaba_load <- function(file, ...) lumos_load(file, ...)

#' Two-stage Cut inference
#'
#' Stage 1 estimates the parameters marked with `cut()` from their own part of the data. Stage 2 estimates the rest with
#' these values held fixed, so stage 2 cannot change them.
#'
#' The three kinds of standard errors answer different questions:
#'
#' * `"corrected"` (default) is the SE of the cut posterior: the variance of stage 2 plus the uncertainty of the cut
#'   parameters from stage 1. When both stages use the same units (the same persons), it leaves out the covariance of
#'   the two stages and is then not the sampling SD of the estimates. In simulations with the same 250 persons in both
#'   stages it was 1.2 to 1.5 times as large for a regression coefficient and 2.3 to 2.9 times for the mean and the
#'   slope of the latent variable; the sandwich SE was within 4 percent.
#' * `"sandwich"` is the stacked sandwich SE from the scores of every unit in both stages ([jaba_casewise()]). It
#'   estimates the sampling SD of the two-stage estimates, for the same units in both stages, also when a stage is
#'   misspecified. Both stages need the same latent variable of the units, integrated by `quadrature()`, and no other
#'   integrated layer. Observations that do not read the latent variable, such as `z ~ normal(g, 1)`, belong to no unit.
#'   Each of them counts as one independent observation, and `print()` names them. A model with two latent variables that are
#'   related in one of the stages only has different units in the two stages, and `jaba_cut()` stops: use `"corrected"`.
#' * `"naive"` takes the cut parameters as known.
#'
#' The prior of a cut parameter may have an unknown parameter, `b ~ normal(0, sb, dim = J) |> cut()`. Stage 1 then
#' estimates `sb` and integrates `b` out with the Laplace approximation; the values that stage 2 gets are the modes of
#' `b`. When another variable is marked, for example with `quadrature()`, write `|> laplace() |> cut()`.
#'
#' An SD that is estimated at 0 has no standard error, and neither has a parameter at a bound of its prior. It is shown as 0 with a
#' warning, and the other standard errors take the parameter as known. When a cut parameter has no standard error in stage 1, a
#' warning names it: the standard errors of stage 2 can then be too small.
#'
#' Both stages integrate shared variables, such as school or rater effects, by the Laplace approximation, and variables of the
#' units by quadrature. This also holds when the model marks them with `variational()`. One message then names the variables.
#'
#' `fix()` follows the rule in [jaba_fit()] (section Fixed values), and each stage prints it. Fixed elements of a cut
#' parameter keep their values and places in `cut_values`, with a variance of 0. When elements of the latent variable are
#' fixed (`theta ~ normal(g * x, 1, dim = N) |> fix(v)`), they set its scale: stage 1 estimates its mean and SD, and stage 2
#' uses the model as it is written.
#'
#' @section Origin and unit of the latent variable:
#' Both stages must use the same origin and unit of a latent variable. `jaba_cut()` works out from the model what sets them,
#' with the rule of `cut()` in the package jaba.rtmb:
#'
#' * Free difficulties, intercepts or thresholds do not set the origin. Stage 1 holds the mean at 0. Stage 2 adds
#'   `cut_loc_<name>`, unless the model has a free intercept.
#' * Free slopes or loadings do not set the unit. Stage 1 holds the SD at 1. Stage 2 adds `cut_scale_<name>`, unless the
#'   model has a free SD.
#' * A fixed difficulty, difficulties in `data`, or a model without intercepts set the origin. Stage 1 estimates the mean
#'   (`cut_mean_<name>`).
#' * A fixed loading, or a Rasch model, sets the unit. Stage 1 estimates the SD (`cut_sd_<name>`).
#'
#' Sometimes the distribution of the latent variable cannot take up the added parameters, for example when its mean is
#' known. The measurement part then reads a converted latent variable, and the structural parameters keep the units of your
#' model. `print()` names what was added and says in which units the structural parameters are.
#'
#' Stage 1 leaves out the predictors of the latent variable. When these go together with the items or covariates that a
#' person has, or when an observation reads two related latent variables, the cut parameters are wrong also in large
#' samples. With R^2 of 0.1 or more, `jaba_cut()` stops. A smaller R^2 that is not chance (p < 0.0001) gives a note with its
#' size: compare the result with a fit without `cut()`. The R^2 is the largest one over all combinations of the predictors. The
#' check runs before the fit, so it does not know which predictor matters. School effects (random, or one intercept for each of
#' 20 or more schools) are not checked. A covariate with an SD below 0.00001 percent of its value, such as a time in
#' seconds since 1970 within a few minutes, is not checked either: subtract its mean.
#'
#' `jaba_cut()` also stops when the data of stage 1 do not determine a cut parameter, for example a DIF parameter that is cut
#' without the difficulties. When only a prior with unknown parameters (`b ~ normal(mb, sb, dim = J)`) tells the two apart, it
#' stops as well. Thresholds are not determined when nobody chose two neighbouring categories of an item. The message names the
#' item and the categories: join them with their neighbours.
#'
#' @param model A model from [jaba_model()] containing `cut()` declarations.
#' @param data Named list or data.frame of observed data.
#' @param inits Optional named list of starting values.
#' @param se `"corrected"` (default), `"sandwich"` or `"naive"`, see Details. When not given, a `cut(se = )` in the
#'   model decides.
#' @param ... Arguments of the model generator (`points`, `coords`), of [lumos::lumos_setup()] and of
#'   [lumos::lumos_fit()] (`threads`, `maxit`, `fixed`, ...). `fixed` is on the unconstrained scale here (the log of an SD).
#' @return A `cut_fit` object: a list with the fits `stage1` and `stage2`, the values of the cut parameters
#'   (`cut_values`) and their covariance (`vcov_cut`), `par`, `se`, `vcov` (unconstrained scale), `vcov_naive`,
#'   `se_kind` and `shared_units`, the latent variables of the units that both stages use. `added` names the parameters that
#'   stage 2 got for the origin and the unit, `mapped` the latent variables that the measurement part reads converted, and
#'   `notes` holds the printed notes. `summary()` gives the estimates and SEs of stage 2 on the natural scale.
#' @export
jaba_cut <- function(model, data, inits = list(), se = c("corrected", "sandwich", "naive"), ...) {
  if (is.data.frame(data)) data <- as.list(data)
  # se not given: the model's cut(se = ) decides (cut_fit), else "corrected"
  if (missing(se)) cut_fit(model, data, inits = inits, ...) else cut_fit(model, data, inits = inits, se = match.arg(se), ...)
}

#' Draw posterior samples of outer parameters via Preconditioned Batched ChEES-HMC / MALA
#'
#' @param fit A fit from [jaba_fit()] with standard errors, or a model from [jaba_model()] / [jaba_check()]:
#'   a model is first fitted by MAP (with priors and Jacobians) and its covariance preconditions the sampler.
#' @param data Data for a model (not used with a fit).
#' @param sampler `"chees_hmc"` (default) or `"mala"`.
#' @param ... Arguments of `lumos::lumos_draws()` (`n_chains`, `n_warmup`, `n_samples`, `units`, ...); with a model
#'   also arguments of [jaba_fit()] for the MAP fit. `seed` and `threads` go to both.
#' @details The sampler integrates shared variables, such as rater effects, by the Laplace approximation, also when the model
#'   marks them with `variational()`. A message says so.
#' @return A `lumos_draws` object; with a model, `$map_fit` holds the MAP fit.
#' @export
jaba_draws <- function(fit, data = NULL, sampler = c("chees_hmc", "mala"), ...) {
  # 舊的位置引數寫法 jaba_draws(fit, "mala")
  if (is.character(data) && length(data) == 1L && data %in% c("chees_hmc", "mala") && missing(sampler)) {
    sampler <- data
    data <- NULL
  }
  sampler <- match.arg(sampler)
  if (inherits(fit, "lumos_fit")) {
    if (!is.null(data)) stop("jaba_draws: `data` is only used with a model; a fit already has its data", call. = FALSE)
    # MAP 不含 Jacobian 時，它的目標不是未受限尺度的後驗，不能拿來抽樣：用同一份模式與資料重建含 Jacobian 的 MAP
    if (isTRUE(fit$spec$module$bayes) && !isTRUE(fit$spec$module$jacobian)) {
      jc <- fit$jaba_call
      if (is.null(jc) || !inherits(jc$model, "jaba_dsl")) {
        stop("jaba_draws: this MAP fit has no Jacobian, so its objective is not the posterior on the unconstrained scale; ",
          "call jaba_draws(model, data) or refit with jaba_fit(..., jacobian = TRUE)", call. = FALSE)
      }
      message("jaba_draws: the MAP fit has no Jacobian (mode on the natural scale); refitting with jacobian = TRUE for the sampler")
      dots <- list(...)
      return(do.call(jaba_draws, c(list(jc$model, jc$data, sampler = sampler), jc[setdiff(intersect(c("inits", "coords", "points", "K", "hessian", "fixed", "maxit", "psi"), names(jc)), names(dots))],
        dots, jc$dots[setdiff(names(jc$dots), names(dots))])))
    }
    if (any(is.finite(c(fit$spec$module$lower, fit$spec$module$upper)))) {
      stop("jaba_draws: some parameters of this fit have bounds (lower, upper or uniform()), and the sampler needs the unbounded scale. ",
        "Call jaba_draws(model, data)", call. = FALSE)
    }
    jaba_say_sampler(fit)
    return(jaba_held_draws(lumos_draws(fit, sampler = sampler, ...), fit))
  }
  # 模式：先算 MAP（含先驗與 Jacobian）與 SE。units 只給抽樣（單位層 SIR），seed、threads 兩邊都給
  dots <- list(...)
  if (inherits(fit, "jaba_check_result")) {
    data <- data %||% fit$data
    if (is.null(dots$inits)) dots$inits <- fit$inits
    if (is.null(dots$coords)) dots$coords <- fit$coords
    fit <- fit$model
  }
  draw_keys <- setdiff(names(formals(lumos_draws)), c("fit", "sampler", "..."))
  fit_keys <- setdiff(names(formals(jaba_fit)), c("model", "data", "method", "se", "units", "..."))
  fit_keys <- c(fit_keys, setdiff(c(names(formals(lumos_setup)), names(formals(lumos_fit))), c(draw_keys, "module", "spec", "data", "se", "units")))
  bad <- setdiff(names(dots), c(draw_keys, fit_keys))
  if (length(bad)) stop("jaba_draws: unknown argument(s): ", paste(bad, collapse = ", "), call. = FALSE)
  both <- intersect(c("seed", "threads"), names(dots))
  # 抽樣的目標是未受限尺度的後驗：MAP 一律含 Jacobian，也不加 MAP 專用的調整（boundary-avoiding、floating 先驗）
  map_args <- dots[intersect(names(dots), c(fit_keys, both))]
  map_args[c("jacobian", "boundary", "slope_prior")] <- list(TRUE, FALSE, "model")
  map_fit <- do.call(jaba_fit, c(list(fit, data, method = "map", se = TRUE), map_args))
  jaba_say_sampler(map_fit)
  out <- do.call(lumos_draws, c(list(map_fit, sampler = sampler), dots[intersect(names(dots), draw_keys)]))
  out <- jaba_held_draws(out, map_fit)
  out$map_fit <- map_fit
  out
}

# lumos_draws() 對共用層只有 Laplace 近似，MAP 用 CVI 時也一樣
jaba_say_sampler <- function(fit) {
  if (!length(fit$spec$psi) || !identical(fit$spec$psi_method, "cvi")) return(invisible())
  message(sprintf("jaba_draws: the sampler integrates %s by the Laplace approximation. Collapsed variational inference is only used for the fit that it starts from",
    paste(sprintf("`%s`", fit$spec$psi), collapse = ", ")))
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
#' @return A list containing unit-level posterior means and SDs (or draws). Elements held by `fix()` keep their place, with
#'   the fixed value and an SD of 0, also together with `tie()`.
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
#' @param index Element index within `par` (default `1L`). With `fix()` it is the position in the variable.
#' @param grid Optional numeric vector of fixed values on the **natural** scale.
#' @param n_points Number of grid points when `grid` is `NULL`.
#' @param span Half-width of the grid in unconstrained SEs when `grid` is `NULL`. The default (`NULL`) is 1.5 times
#'   the Wald half-width (about 2.94 SEs at `level = 0.95`), so that the profile reaches the cutoff on both sides
#'   when it is wider than a quadratic. A bound the grid does not reach is `NA`, and printing says so.
#' @param level Confidence level for the profile likelihood interval (default `0.95`).
#' @param natural Logical: is `grid` (and the reported interval) on the natural scale? Default `TRUE`.
#' @param ... Additional arguments passed to [lumos_profile()].
#' @return An `lumos_profile` object.
#' @export
jaba_profile <- function(fit, par, index = 1L, grid = NULL, n_points = 7L, span = NULL, level = 0.95, natural = TRUE, ...) {
  at <- jaba_held_index(fit, par, index)
  if (is.null(at)) {
    return(lumos_profile(fit, par = par, index = index, grid = grid, n_points = n_points, span = span, level = level, natural = natural, ...))
  }
  out <- lumos_profile(at$fit, par = at$par, index = at$index, grid = grid, n_points = n_points, span = span, level = level, natural = natural, ...)
  out$par <- at$label
  out
}

#' Write a jaba model
#'
#' `jaba({ ... })` writes a model in the jaba language and returns it unestimated, the same as [jaba_model()].
#' Estimate it with [jaba_fit()] or `fit()`:
#'
#' ```r
#' m <- jaba({
#'   b ~ normal(0, 3, dim = J)
#'   theta ~ normal(0, 1, dim = N) |> quadrature()
#'   y ~ bernoulli(logit = theta[person] - b[item])
#' })
#' f <- m |> fit(dat, method = "mml")
#' ```
#'
#' jaba.torch estimates models with its torch engine only. The RTMB engine (`jaba()` with data, `jaba_ml()`,
#' `jaba_elgm()`, `jaba_mcmc()`) is in the jaba.rtmb package, and BUGS code (JAGS, WinBUGS, nimble) goes through the
#' jabaBugs package: <https://github.com/jiewenTsai/jabaBugs>.
#'
#' @param code A model block `{ ... }`.
#' @param data,... Not used here; giving them is an error that points to [jaba_fit()].
#' @return An object of class `jaba_dsl`.
#' @export
jaba <- function(code, data = list(), ...) {
  expr_sub <- substitute(code)
  is_block <- is.call(expr_sub) && identical(expr_sub[[1L]], as.name("{"))
  if (is_block && missing(data) && ...length() == 0L) {
    return(structure(list(expr = expr_sub, env = parent.frame()), class = "jaba_dsl"))
  }
  if (is_block || inherits(tryCatch(code, error = function(e) NULL), c("jaba_dsl", "jaba_model"))) {
    stop("jaba: jaba.torch does not build models from data any more; estimate with jaba_fit(model, data) ",
      "or model |> fit(data). The RTMB engine (jaba(model, data), jaba_ml(), jaba_elgm(), jaba_mcmc()) is in ",
      "the jaba.rtmb package", call. = FALSE)
  }
  stop("jaba: write the model as a block, jaba({ ... }) or jaba_model({ ... }); BUGS code goes through the ",
    "jabaBugs package (https://github.com/jiewenTsai/jabaBugs)", call. = FALSE)
}

#' @importFrom stats anova coef fitted logLik nobs residuals setNames simulate vcov
NULL

# ..: torch's ellipsis index (x[s, ..])
utils::globalVariables("..")
