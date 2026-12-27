# jaba.torch (development version)

`jaba_cut()` has a new rule for the origin and the unit of a latent variable. This changes estimates.

- The first stage held the mean of the latent variable at 0 and, with free slopes, its SD at 1. The second stage added
  `cut_loc_<name>` and `cut_scale_<name>` in some models only. This went by how the equations were written, and the numbers
  could be wrong without a message. jaba now works out from the model itself what sets the origin and the unit. The rule is
  the one of `cut()` in jaba.rtmb. On 32 test models the two packages give the same estimates and the same corrected standard
  errors. These models were wrong:
    - Free thresholds (`ordered_logistic()`, `ordered_probit()`, `partial_credit()`) with a latent mean that is not 0. In one
      model a slope was 0.37 for 0.72. The second stage now adds `cut_loc_<name>`.
    - Origin set by a difficulty that is fixed (`|> fix()`) or in `data`, or by a model without intercepts. The first stage now
      has a free mean (`cut_mean_<name>`). In one model with known difficulties a slope was 0.52 for 0.66.
    - One difficulty fixed at a value that is not 0, with free slopes and no intercept. In one model a slope was 0.29 for 0.68.
    - Structural parts that cannot take up the change, such as a latent mean that is known, and models with more data that read
      the latent variable. The measurement part now reads a converted latent variable, such as `cut_loc + cut_scale * theta`,
      and the structural parameters keep the units of your model.
    - Two groups with a latent variable each and common items. The first stage held both means at 0.
- `cut_loc_<name>` is no longer added next to a free intercept. The two could not be told apart, and the fit had no standard
  errors.
- `jaba_cut()` stops, and says what to write, where the two stages differ also in large samples: items or covariates that go
  together with the predictors of the latent variable (R^2 of 0.1 or more), and observations that read two related latent
  variables. When the relation is weak (R^2 below 0.1), it fits the model and prints a note with the R^2.
  Each predictor is compared with each parameter and covariate that a person reads, so a predictor with large numbers does
  not hide the others, and groups and school-level predictors are seen. School effects are not checked.
- `jaba_cut()` stops when the data of the first stage do not determine a cut parameter, such as a DIF parameter that is cut
  without the difficulties. This also holds when the difficulties have a prior with unknown parameters, such as
  `b ~ normal(mb, sb, dim = J)`: only that prior would then tell the two apart.
- These checks do not depend on the unit of a covariate. With an income in a `gamma()` or `beta()` model, `jaba_cut()` could miss
  that the covariate goes together with the predictors, and with very large numbers it could stop for no reason.
  Dates need not be centred: Julian days that span a week and seconds since 1970 that span a few hours are checked. Only a
  covariate with an SD below 0.00001 percent of its value, such as seconds since 1970 within a few minutes, is not checked.
  Subtract its mean.
- The R^2 of these checks no longer counts rounding errors as covariates. With 40 items and a mean such as `5 * plogis(...)`, or with
  a `beta()` model, the R^2 could be 0.12 where `lm()` gives 0.04, and `jaba_cut()` stopped for no reason, or the note was missing.
  For a logistic function written by hand and for `exp()` in any distribution, the R^2 is measured on the linear predictor.
  With many items or with years the R^2 could still be 0.01 above the one of `lm()`, and the note could be missing. This is repaired.
- When the data do not determine a threshold because nobody chose some categories of an item, the message names the threshold,
  the item and the categories.
- `jaba_cut()` looks at the model near the starting values in steps that fit the size of the predictors. With `exp()` links and
  a predictor such as an income, a step could make the likelihood infinite, and the model was refused.
- A latent variable without a mark and with SD 1 is integrated out in the first stage. The first stage estimated it person
  by person, and `jaba_cut()` stopped because there was no covariance.
- `jaba_cut()` warns when a latent variable is partly in `data`: its distribution then helps to estimate the cut parameters.
- With the package jaba.rtmb loaded as well, `max()`, `min()`, `ilogit()` and some other functions in a model were evaluated one
  row at a time, which was slow. They are evaluated for all rows at once again. The numbers do not change.
- `print()` names the added parameters and says in which units the structural parameters are and where the origin is.

The fit says when it does not use the method that the model marks. The estimates do not change.

- All shared variables get one method. When one is marked `laplace()` and another `variational()`, collapsed variational inference
  is used for all of them, and the fit did not say so. `jaba_fit()` now gives one message with the names of the variables, what is
  marked and what is used. `psi = "laplace"` uses the Laplace approximation for all of them, with one warning, also when it is given
  as `psi_method = "laplace"`.
- The same message comes when a variable of the units is marked `variational()` and `method = "map"`, `"mml"` or `"laplace"`
  integrates it by quadrature or the Laplace approximation, and when a model with four or more latent variables per unit has
  `quadrature(points = )`, because quasi-Monte Carlo points are used there. `points =` in `jaba_fit()` gives a grid.
- `jaba_cut()` uses the Laplace approximation for shared variables and quadrature for variables of the units, also when they are
  marked `variational()`. It now says so, in one message for both stages.
- `print()`, `summary()` and `jaba_check()` show these lines, and `jaba_score_check()` repeats the message.
- `print()` said quasi-Monte Carlo for fits with four or more latent variables per unit and `points =`. These use a grid, and
  `print()` now says so.
- `jaba_draws()` integrates shared variables by the Laplace approximation, also after a fit with collapsed variational inference. It
  now says so. On a MAP fit made with `psi =` it did not keep `psi` when it fitted the model again to start the sampler. It does
  now. This does not change the posterior that is sampled.

Standard errors of `jaba_cut()`. The estimates do not change. Please compute these again.

- When a covariate with a cut coefficient has large numbers, such as an income or a year, the corrected and the sandwich standard
  errors were wrong. In a model with a year, the standard error of a regression coefficient was 0.70 and is now 0.079, as with the
  same covariate centred.
- An SD that is estimated at 0, such as the SD of school effects, has no standard error. `jaba_cut()` showed a number without
  meaning, and in some data sets the other standard errors were wrong or missing. It now shows 0 with a warning, and the other
  standard errors are those of the model with this SD at 0.
- `jaba_cut()` warns when a cut parameter has no standard error in stage 1, for example because it is at a bound. Stage 2 takes it
  as known. It also warns when two ordered thresholds are equal because nobody chose the category between them.
- When stage 2 has no standard errors, `print()` says so. It called them corrected.

Standard errors that left out some of the data. The estimates do not change. Please compute these again.

- `jaba_fit(method = "laplace")` left out data that read no free latent variable: the responses of persons held by `fix()`, and
  statements such as `z ~ normal(m, e)`. In a normal model with 400 persons, 200 of them fixed, the standard error of the mean was
  0.0072 and is now 0.0248 (by hand 0.0248). With 500 observations of `z` it was 0.0154 and is now 0.0366.
- `jaba_cut(se = "sandwich")` left out the same data, in both stages. In one model the standard error of a slope was 0.0326 and is
  now 0.0397 (by hand 0.0397). The default `se = "corrected"` was right. `print()` names these variables.
- `jaba_casewise()` returns their scores in the new element `scores_outside`.
- Each of these observations counts as one independent observation.

Elements held by `|> fix()` follow one rule in every engine now. This changes estimates.

- The fixed values do not count as data for the parameters of their prior. In `u ~ normal(0, s, dim = 12) |> fix(v)` with
  8 fixed elements, `s` is estimated from the 4 free ones. `|> fix(v, as_data = TRUE)` counts the 8 values as data for `s`.
  Each fit prints which rule it used, and `print()` and `summary()` show it.
- Estimates change when the prior of the variable has an unknown parameter. Before, `fix()` had no effect there: the
  variable was integrated out as if nothing was fixed. It now works for variables that are integrated out, with every
  method, with `tie()`, and for some elements of a `multi_normal()` row.
- Estimates of MAP change when some slopes are fixed: the default slope prior (`slope_prior = "float"`) takes the mean over
  the free slopes only. With `as_data = TRUE` it takes all slopes, as before. The printed line says so.
- `nobs()`, and so `BIC()`, counts one for each unit with a free latent variable and one for each observation of a unit
  whose latent variable is fixed, as jaba.rtmb does.
- With MAP a variable that is integrated out and has `fix()` gets the defaults of a variable marked `quadrature()` or
  `laplace()`: the boundary term for its SD and the floating slope prior. It cannot be marked, so adding `fix()` used to drop
  them without a message. The fit prints which defaults it used. `boundary = FALSE` and `slope_prior = "model"` turn them off.
- `fix()` follows the same rule with `psi = "cvi"`. When the shared variable is marked `|> variational()` and the variable of
  each unit has `fix()`, the model is fitted by collapsed variational inference; `fix()` counts as the mark it replaces.
- The warning about many free outer elements says how to integrate a variable with `fix()` whose prior has no unknown
  parameter, such as `theta ~ normal(0, 1, dim = N) |> fix(v)`.
- With two kinds of slopes in one model, `a[item]` and `exp(la[item])`, the floating slope prior used the scale of the last one
  for both. Each now has its own scale. MAP estimates of such models change.
- `method = "elbo"` works when a parameter is called `m` or `s`. It stopped with "the outer optimizer ended at a point where
  the objective cannot be evaluated", with and without `fix()`. The fault was in lumos and is repaired in 0.9.1.
  When ELBO or IWVI finds no estimates, the message says why and what to do.
- Poor starting values (`inits`) could give wrong estimates with `convergence` 0 and no warning. This is repaired in lumos 0.9.1.
- The message about too few points and the warning about a wrong integral print the log-likelihood of the whole fit, the same as
  `logLik()`. With fixed persons, or with effects shared by the units, they printed the part that the check computes. For a
  variable with `fix()` they advise `points =` in `jaba_fit()`, because it cannot be marked with `quadrature()`.
- `jaba_fit(method = "elbo", fixed = )` works. Before, it stopped.
- `method = "elbo"` and `"iwvi"` say what to do when the units share a latent variable (crossed effects) or when no variable is
  integrated out.
- The fit names parameters that only fixed elements depend on, such as the SD of a group whose effects are all fixed.
- Other models with `fix()` keep their estimates.
- The objective of a MAP fit no longer has the prior density of fixed elements whose prior has no unknown parameters. This is a
  constant, so the estimates stay the same, but `fit$value` is not comparable with an earlier version.
- `summary()` shows fixed elements with the layer `fixed` and a standard error of 0. They are not in `vcov(natural = TRUE)`,
  and `jaba_profile()`, `jaba_casewise()` and `fit$hessian` use the numbers of the elements in the variable.
- `jaba_cut()` takes `fix()` on the latent variable: the fixed values set its origin and scale.
- `fix()` on classes stops, and the message says how to give known classes in `data`. It had no effect before.
- Needs jaba.ir 0.7.0 and lumos 0.9.1.

Warnings and standard errors:

- Predictors with large numbers, such as a calendar year or an income, give the right estimates and standard errors in `jaba_fit()`
  and `jaba_cut()`. Before, the fit could stop far from the best estimates, and it had no standard errors. In a Rasch model with a year
  as predictor the log-likelihood was -2007.53 and is now -2002.29, as with the centred and scaled year. The repair is in lumos 0.9.1.
  This holds for `method = "mml"` and `"laplace"`. With `method = "elbo"` centre and scale the predictor. Models for counts or with
  `gamma()` that have `laplace()` effects and a time in seconds or an income stopped with an error. They now fit.
- A year next to its square has the same standard errors as the centred year. It had none, with a warning. This can still happen when
  the years span only a few years, such as 2018 to 2022, also in a large sample. The estimates can then be wrong as well. A warning
  says that there are no standard errors. Subtract the mean of the year before you square it.
- Models with `laplace()` effects keep their estimates when the standard errors cannot be computed. `jaba_fit()` and `jaba_cut()` could
  stop with an error when an SD was estimated at 0 or when one predictor was a multiple of another. The repair is in lumos 0.9.1.
- Models with `laplace()` effects whose parameters the data do not determine have no standard errors, with a warning. This includes
  models where only a product matters, such as free slopes with a free SD of the latent variable. Some fits gave
  standard errors around 1e11 without a warning, and wrong ones for other parameters.
- `jaba_fit()` warns when the likelihood is flat at an estimate, as for an SD estimated at 0 or a guessing parameter at 0. The standard
  error there has no meaning: it can be a very large number, or a very small one with `method = "laplace"`.
- `jaba_cut()` no longer says that there are no standard errors when only an estimate on a bound of its prior has none.
- A slope with a narrow prior, such as `uniform(-1e-7, 1e-7)` for a time in seconds, was treated as on a bound when it was not.
- `method = "map"` warns when the priors of the intercepts change the slope of a predictor with a mean of more than 5 SDs, such as a
  calendar year: subtract the mean and divide by the SD, or use `method = "mml"`. In a Rasch model with
  `b ~ normal(0, 3)` the slope of a year was 0.0001, and 0.07 with the centred year. In a model for test scores with usual priors it was
  0.03 (standard error 0.10), and 3.6 (0.93) with the centred year. There is no warning when the priors are so wide that they do not matter.
  The mean of random slopes (`b ~ normal(g, sb, dim = G) |> laplace()`), intercepts with a positive or bounded prior, rates with an
  exposure, and a predictor that the model multiplies by weights, known loadings or a 0/1 variable are covered. When a positive intercept
  is estimated at 0, the effect is not computed either.
  When all difficulties are integrated out and their prior has no free mean, the effect is not computed: the warning then comes only for
  predictors with large numbers, such as a year, and not for an age with a mean of 15.8 and an SD of 0.3. See `?jaba_fit`.
- `method = "laplace"` with an estimate on a bound of its prior: the standard errors of the other parameters were wrong. In one
  model the standard error of the mean was 0.0733 and is now 0.0822 (by hand 0.0825, bootstrap 0.0820). Please compute these again.
- The warning about a steep latent effect no longer appears for a parameter that multiplies a function of the latent variable,
  such as the precision `ph` in `beta(mu * ph, (1 - mu) * ph)` with `mu <- plogis(b[item] + theta[person])`.
- `jaba_cut()` also warns when the degrees of freedom of `student_t()` go to a very large value.
- `jaba_cut(se = "sandwich")` says what to use when the two stages have different units: `se = "corrected"`.
- `print()` and `summary()` of `jaba_cut(psi_method = "cvi")` listed the estimates of other parameters in the rows of the shared
  effects. They now show the effects.
- `zero_inflated_poisson()` models with `quadrature()` get standard errors. The repair is in lumos 0.9.1.
- A new warning when the degrees of freedom of `student_t()` go to a very large value. A fit from poor starting values can
  stop there with `convergence` 0, far from the best estimates.
- The warnings about a steep latent effect and about one near zero no longer appear for `normal()` and `lognormal()` outcomes that
  are linear in the latent variable. There the size depends on the unit of the outcome, and the integral is exact.

New:

- New `jaba_score_check()` measures, for a fit with a shared layer, how far the approximation of that layer (Laplace or
  collapsed variational inference) and the quadrature points of the unit layer move the estimates, in standard errors.
  It simulates data sets from the fit and compares gradients; no model is refitted. New `jaba_simulate()` draws data
  sets from a fit. Elements held by `fix()` keep their values in the simulated data, also with `as_data = TRUE`.
- `psi = "cvi"` is faster in small models and gives the same estimates: the generated model evaluates the draws of the shared
  layer in one pass. One thread, against the previous version: 1.35 s for 3.1 s in a crossed model with 420 responses, but
  11.5 s for 10.1 s with 5000 responses. Models with a quantity derived from the shared layer keep the separate
  evaluation. `fit$records$cvi$stacked` tells which one was used.
- An expression of data inside a statement is computed for each row, as it is written. Terms such as
  `x + min(visits, 1)`, `X %*% w + min(visits, 1)` or `x * sum(X[1:3, 1:3])` could give wrong estimates without a
  message: all rows were computed at once, `min()` then took the smallest value of all rows, and only the first and the
  last row were checked. `min(visits, 1)` alone was right. Please refit models with such a term. `jaba_simulate()` uses
  the same rule, so simulated data and fit agree.
- Your own functions: one that puts the rows together, for example with `min(x, 0)` in a loop, now stops with its name
  (it gave wrong numbers when applied to a parameter); one with `if ()` works on data; arguments given by name in another
  order are matched.
- Checks after a fit with `psi = "cvi"`: the check for bends (`max(b, 0)`) uses the objective of the variational fit. It
  used the Laplace objective and could warn at a correct maximum. An estimate next to a bound of its prior is noted, and
  a posterior mode on a bend is explained, as in the other fits.
- `smooth_curve(fit, basis)` gives a smooth curve with its band from a `jaba_fit()` result. `smooth_basis()` and
  `smooth_curve()` are re-exported from jaba.ir; `?smooth_basis` shows how to write the model.
- `partial_credit()` takes a discrimination for each step (`disc = a[item, ]`), as the other packages do.
- `ifelse()` works when its condition comes from the data or from a class that is summed over (`enumerate()`). A row
  computes only the branch it takes, so `0 / 0` or `log(0)` in the other branch does no harm.
- `max()`, `min()`, `pmax()` and `pmin()` take any number of arguments, and `max(b)` of a parameter vector works. So do
  `&`, `|` and `!` on unknowns.
- Your own functions (`options(jaba.ir.custom_funs = list(f = f))`) may use `ifelse()`, `pmin()`, `plogis()` and
  assignments: the function is written out as an expression, and the checks for bends and jumps see what is in it. A
  function that cannot be written out, for example one with `if ()`, stops with its name. Your function is also used when
  it has the name of a built-in one (`tanh`, `cloglog`, `gamma`, `abs`, `step`, ...); the built-in one was used without
  a message. `exp()`, `log()`, `sqrt()`, `ifelse()`, `max()` and the like cannot be replaced: registering one stops the fit.
- When neither the model nor `points =` gives a number of points and the default of 10 is found to be too few,
  `jaba_fit()` refits once with 61 points (21 for two latent variables per unit) and says so.
- When a factor indexes a parameter (`a[item]` with `item` a factor), the elements are named by the levels:
  `a[q01]`, not `a[1]`. The integer codes of a factor follow the order of its levels, which need not be the order
  in the data, so `a[1]` could be any item. Named dimensions with `coords` label the elements in the same way.
  Integer indices keep `a[1]`, `a[2]`. `jaba_profile(fit, "a[q01]")` takes the label. Needs jaba.ir with
  `dsl_translate()$labels`.
- Collapsed variational inference is documented in `?jaba_fit`: `|> quadrature()` on the latent variable of each
  unit with `|> variational()` (the same as `|> vi()`) on the shared one, `psi = "cvi"`, and `cvi = list(...)`.
  `jaba_fit(maxit = )` now caps its outer rounds, and an unknown name in `cvi = list()` is an error.
- `jaba_mermaid()`, `jaba_dot()` and `jaba_plot_graph()` draw the model graph (jaba.ir). Bifactor models with several specific
  factors per unit are folded to one-dimensional quadratures.

Models that were computed wrong now stop, or are computed right:

- `jaba_fit()`, `fit()` and `jaba_draws()` stop on a model with `cut()` and name `jaba_cut()`. They ignored `cut()` and
  gave the joint estimates. `jaba_check()` still accepts the model and says which function estimates it.
- Latent classes without starting values: all classes started at the same values, and the fit ended there with equal
  classes and `convergence = 0`. When classes have the same or almost the same estimates, `jaba_fit()` and `jaba_cut()` now
  start again from 10 random points (`seed`) and keep the best, with a message. If you gave `inits` for the classes and a
  better fit exists, your result is kept with `convergence = 1`, a warning, and better starting values in
  `fit$records$class_starts$inits`. Equal classes at the maximum keep `convergence = 0`. Fits that told the classes apart
  are not changed. See `?jaba_fit`.
- `jaba_cut()` accepts a cut parameter whose prior has an unknown parameter, `b ~ normal(0, sb) |> cut()`. It stopped with a
  message about `sb`.
- The message for `markov()` no longer sends you to jaba.rtmb, which does not support it either. It gives the form with one
  class variable for each time point (jaba, jaba.rtmb), and `?jaba_fit` the form that works here.
- Bounds (`lower =`, `upper =`) are used for `lognormal()`, `gamma()`, `exponential()` and `beta()` priors as well. They
  were ignored without a message. `student_t()` with a bound runs. Bounds can be one number or one per element.
- An estimate on a bound of its prior has no standard error (shown as 0, with a warning), and the other standard errors
  take it as fixed there. The curvature at a bound is not a variance. `jaba_draws()` samples parameters with bounds on
  a scale without bounds.
- A latent variable with a bound (`u ~ normal(0, 1, lower = 0)` with `quadrature()` or `laplace()`), and `ordered()`
  parameters whose prior has a bound, stop with what to write instead. The bound was ignored.
- `jaba_fit()` checks the integral of each unit on a second, fine grid at the estimates and warns when the
  log-likelihood is wrong. The old check added two points at the same place, so it missed posteriors with two peaks:
  a model with `theta^2` and 61 points was wrong by 6.4 and passed. The fine grid is used only for the units that need
  it: a small grid around the mode is enough when the posterior has one peak and half of its nodes give the same integral.
- Jumps in an unknown number (`step(theta - b)`, `ifelse(theta > b, 1, 0)`, `abs(x) / x`) stop. Quadrature
  gave a wrong integral, and a parameter inside a jump stayed at its starting value. A condition whose two sides meet,
  such as `(theta > 0) * theta`, is a bend and not a jump, also inside `exp()`: `poisson(log = b + w * max(x - k, 0))`.
- Functions with a bend (`max(theta, 0)`, `abs(theta)`) are checked: the fit is right, warns, or stops with the name of
  the function. The error was "the outer optimizer ended at a point where the objective cannot be evaluated". A warning
  tells when the optimizer stopped at a bend of a function of the parameters. When the objective still gets
  better in one direction there, the fit has `convergence = 1`.
- `jaba_fit()` stops when the SD of a latent variable and its slopes are both free under the floating slope prior
  (`slope_prior = "float"`, the default of MAP): that prior fixes only the ratios of the slopes, so the scale was
  not identified. The same holds for `s * theta` with a fixed SD of `theta`. Fix the SD at 1 or use
  `slope_prior = "model"`.
- The boundary-avoiding term of MAP no longer depends on how the model is written. `normal(0, s)`, `s * z`,
  `normal(0, sqrt(v))`, `normal(0, 1 / sqrt(tau))`, `normal(0, exp(ls))` and `normal(0, exp(1 + ls))` give the same
  estimates; only the first got the term before, so estimates of models written in the other ways change. A parameter
  that appears twice counts twice: `normal(0, s * s)` is `normal(0, s^2)`.
- `fix()` at the end of the range of a prior (a guessing parameter with a `beta()` prior or a slope with a `gamma()` prior
  fixed at 0) stops with the name of the element and what to write.
- `grid(nodes = )` stops with the `quadrature(points = )` to write in its place, and `points` must be one whole number.
  `points = 2.5` was used as 2, and `points = 0` ended in an error of torch.
- A prior whose range lies far in its tail (`beta(2, 30, lower = .8)`) is fitted. It stopped with "zero probability".
- Unknown integers that are not summed over (`k ~ poisson(3)` as a latent variable) stop. They were treated as
  continuous. A vector in a row that needs one number (`y ~ normal(b * x[1:n], 1)`) stops as well: every `y` was paired
  with every `x`. The messages for `markov()` and for two `enumerate()` variables say what to write instead.
- `asymmetric_laplace()` and `double_exponential()` densities that depend on an integrated variable stop with the reason
  and the name of a package that can fit them. They used to end with "the objective cannot be evaluated".

Checks, messages and output:

- `print()` and `summary()` of a fit say how each latent variable was handled (exact sum, quadrature with its points,
  Laplace, variational), which slope prior is active and whether the one in the model is unused, which parameters have
  a boundary-avoiding term or why none has, and what the standard errors are.
- `print()` of a fit notes when the objective is nearly flat in one direction and names the parameters involved
  (from lumos). A 2PL with free slopes and a free standard deviation of the latent variable is reported this way.
- `jaba_fit()` warns when the effects integrated by the Laplace approximation have a median below 8 binary observations
  each. The counts are in `fit$records$laplace_counts`. For `X %*% u` they count the rows where a column is not 0.
- The quadrature check also refines the specific factors of a bifactor model. They are integrated at fixed points,
  which the check left alone: a model with 5 points passed.
- Guards: a misspelled argument of `jaba_fit()` is an error with the nearest name; responses outside the support
  of their distribution (binary data coded 1 and 2) stop before fitting; a latent variable with 30 or more free
  elements and no integration rule warns; `psi = "laplace"` warns when it overrides `|> variational()`.
- Two errors point to the cause. Two crossed latent variables both at the unit level ("a unit has 52 latent
  dimensions") says that they do not split into independent units and how to mark them. A latent variable left
  without a rule when another one has one says so, in place of "has a prior in the BUGS code but is in no layer".
- When the integral cannot be computed at all (`theta^2` with `laplace()`), the message names the latent variable, the
  probable cause and what to use instead.
- `logLik()` of a MAP fit is the log-likelihood at the mode without the priors, and `AIC()` and `BIC()` use it. They
  used to count the priors and to warn. Needs a lumos that reads it.
- `nobs()` of a fit with latent variables at the unit level is the number of units (persons); it was the number
  of responses. `BIC()` changes accordingly and agrees with mirt and lavaan. `nobs(fit, type = "rows")` gives
  the number of observed rows (lumos).
- `confint()` on a fit gives the intervals of `summary()` (it returned NA for every parameter), and the default
  `jaba_profile()` interval no longer has NA bounds when the profile is wider than a quadratic (lumos).
- `jaba_cut(se = "sandwich")` gives the stacked sandwich SE from the scores of every unit in both stages: the sampling
  SD of the two-stage estimates when the same persons enter both stages. The default stays the SE of the cut posterior
  and is now called that. `print()` and `summary()` of a cut fit are new and note when both stages use the same units.
- `jaba_draws(units = TRUE)` draws the latent variables from their continuous posterior (needs the new lumos).
- Standard errors of a bifactor model no longer need many GB of memory (29 GB with 30 items and 21 points for the
  specific factors): `hessian = "auto"` uses the exact Hessian there, which needs less than 0.3 GB.
- `?jaba_fit` says that `"iwvi"` ends with up to 3 Newton steps, that the value of a variational fit is not a guaranteed
  bound, and that the standard errors of MAP are a Laplace approximation. `?jaba_psis` says when it applies.

Other changes:

- `jaba_fit()` and `jaba_casewise()` work with a lumos without the C++ engine, which is the lumos of Windows. Every
  model with a latent variable used to stop with "the generated function cannot be recorded".
- `jaba_casewise()` with one latent dimension: the quadrature nodes are copied (a one-column matrix was borrowed from R).
- Two guards for the code of the package (`R/aaa_tensor.R`): every tensor made from R data goes through one function that
  copies it and makes doubles float64, and `+ - * / ^` give an R number or vector the dtype of the tensor it meets. Code
  outside the package is not changed. A test fails when a function calls `torch::torch_tensor()` directly. Both can go
  when R torch fixes the two traps (mlverse/torch pull requests 1471 and 1496).
- The README example carries its own data. Messages and the help page name the jaba.rtmb package.

# jaba.torch 0.8.0

- `jaba_dif_tree()` adjusts for impact: with `impact = TRUE` (new, the default) the mean of the latent variable is
  regressed on the partitioning variables, in every node again, so groups that differ in ability but not in the items no
  longer split the tree. In a simulation (2PL, 600 persons, 8 items, three groups that differ in mean, no DIF) the tree
  split in 100% of 200 data sets without the adjustment and in 4% with it. Without impact it costs some power (0.90 to
  0.86 for two items with DIF 0.9) and time (one more fit of the root, more parameters). Only the mean is adjusted: with a
  group whose SD is 1.4 instead of 1 the tree still split in 12%. **Trees can differ from 0.7**; `impact = FALSE` gives the
  old behaviour. Models with other than univariate normal latent variables need `impact = FALSE`, or a latent regression
  written in the model.
- `jaba_dif_tree()`: node fits keep the parameters fixed with `jaba_fit(fixed = )` (they were estimated freely in the
  nodes).
- `jaba_save()` / `jaba_load()`: write a fit to a file and read it back in another session (`saveRDS()` cannot write
  torch tensors). Needs lumos 0.8.7.

# jaba.torch 0.7.2

- MAP prior adjustments: `lkj_corr(eta)` and `wishart(nu, diag(D))` with `eta`, `nu` or `D` given in the data (or the
  model's environment) now get the boundary-avoiding term when they should (review 17b).
- `jaba_cut()`: `se = "naive"` no longer fits the first module's Hessian and covariance (only its values are used);
  `fixed =` goes to the module that owns each name (it was passed to both, and the first rejected names it lacks); the
  joint covariance with a psi layer uses a pseudo-inverse (fixed elements made it singular); a `cut(se = "naive")` or
  `cut(se = "corrected")` in the model is the default when `se` is not given. Needs lumos 0.8.6.

# jaba.torch 0.7.1

Fixes from an external review (each reproduced first):

- `jaba_casewise()`: the unit modes started at 0 and took plain Newton steps, so units whose log density is not concave
  there (a 3PL with steep slopes: 735 of 2000 units) ended at a saddle or on the wrong side, and the function failed.
  It now starts at the best of 0 and the quadrature nodes, corrects the Newton direction with the absolute eigenvalues,
  keeps a unit in place when 30 halvings do not help, and checks that every mode is a maximum.
- `jaba_casewise()`, `jaba_score_test()`, `jaba_ipcr()`, `jaba_dif_tree()`: models with `fix()`, a derived quantity, or
  `lkj_corr()` stopped with "length of 'dimnames' [2] not equal to array extent" (the natural-scale names have another
  length than the unconstrained vector). The labels are now those of the unconstrained parameters in that case.
- `jaba_ipcr(se = "HC3")`: collinear covariates stopped (singular X'X); a unit of leverage 1 made every SE NaN.
- MAP prior adjustments (`jaba_map_outer()`): a single slope lost the user's prior under the floating prior (log a minus
  its own mean is 0), so it was flat; it now keeps its prior. `lkj_corr()` without `eta` (1) gets the boundary-avoiding
  term. Pipes are unwrapped through `fix()`, `tie()`, `ordered()`, and deterministic statements (`eta <- ...`) are
  substituted, so slopes and scales written that way are found (also by the slope check after a fit).
- `ord_logit(probit = TRUE)`: far in the right tail (about 38 SD) the category probability was -Inf with a NaN
  gradient; it now uses the left tail there, as the node masses do.
- `jaba_draws(fit, ...)` on a MAP fit without the Jacobian: arguments given now override those stored in the fit.
- `jaba_psis()`: a log ratio of +Inf stops with a clear message.
- `jaba_cut()`: `cut(se = , draws = , feedback = )` settings in the model that the two-step fit does not use give a
  warning instead of being ignored.
- Posterior SD in `jaba_casewise()` uses the centred second moment.

# jaba.torch 0.7.0

- Per-unit results and score-based tests for fits whose units are independent given the parameters
  (`quadrature()` latent variables; E30 and D17 in the lab log):
  - `jaba_casewise()`: each unit's marginal log-likelihood, scores on the unconstrained scale,
    individual parameter contributions and posterior means and SDs, by adaptive Gauss-Hermite
    quadrature at each unit's mode and one forward-mode Jacobian. For a MAP fit the scores sum to
    minus the prior gradient and are centred (Debelak, Pawel, Strobl & Merkle, 2022).
  - `jaba_score_test()`: double maximum, Cramer-von Mises, supLM, LMuo and maxLMo tests along a
    unit moderator (strucchange), overall and by item with Holm-adjusted p-values.
  - `jaba_ipcr()`: individual parameter contribution regression (model or HC3 standard errors).
  - `jaba_dif_tree()`: DIF trees with `partykit::mob()`; each node is refitted from the same
    module on its units; numeric partitioning variables are cut into quantile groups and tested
    with maxLMo.
  - Checked against the RTMB jaba references frozen in jaba-golden `ref_casewise/` (g217, g218,
    g221, g224: scores to 1e-5, IPCR to 1e-6, and mirt's `estfun()`). In a simulation (2PL, 200
    replications) the centred MAP tests had the same type I error and power as the MML tests;
    without centring they rejected up to twice as often.

# jaba.torch 0.6.1

- With `method = "map"` and `boundary = TRUE` (the default), the boundary-avoiding prior also covers multivariate
  normal latent variables: the `sd` vector gets the gamma(2, 0) kernel like other scales, and the correlation matrix
  (`corr =`, or `cov =` with an `lkj_corr(eta <= 1)` or `wishart(nu <= d + 1)` prior) gets 0.5 log det R, so that
  together they are the Wishart(d + 2, scale to infinity) prior of Chung et al. (2015, JEBS). In a random intercept
  and slope model with 10 to 50 groups and a true correlation of 0.8, 20 to 45 percent of the fits without it ended
  at a correlation of +-1 and some failed; with it none did, at the cost of shrinking the correlation towards 0
  (bias -0.16 with 10 groups, -0.03 with 50).
- `jaba_fit(optimizer = "nlminb")` passes through to `lumos_fit()` (lumos 0.8.2); the default stays L-BFGS-B.

# jaba.torch 0.6.0

## Changes in behaviour

- `jaba_fit()` now defaults to `method = "map"` (it was `"mml"`): the mode with the priors written in the model,
  empirical Bayes for the integrated latent variables. `method = "mml"` still ignores the priors of the outer
  parameters, as mirt and TAM do by default.
- The MAP is the mode on the natural scale (`jacobian = FALSE`), as Stan's `optimize` and PyMC's `find_MAP` give it:
  a prior means what the literature means, and estimates no longer depend on which transform jaba.torch uses
  internally. Its standard errors are those of the penalized likelihood. `jacobian = TRUE` gives the previous
  mode on the unconstrained scale.
- `boundary = TRUE` (default): the scale of an integrated latent variable whose prior has positive density at 0
  (half_normal, exponential, pc_sd, ...) gets the boundary-avoiding gamma(2, 0) kernel (Chung et al., 2013), so the
  mode is not at 0. Without it a half_normal(1) scale went to 5e-5 on sparse 2PL data; with it, 0.21. An estimate
  at the boundary is reported.
- `slope_prior = "float"` (default): parameters that multiply a quadrature latent variable get BILOG's floating
  prior, log a ~ normal(mean of log a, 0.5), in place of the prior written in the model. On sparse 2PL data
  (simulation E16, 50 replications per condition) it had the smallest error of a when the slopes were centred away
  from 1 (bias 0.03 to 0.06, against -0.24 for a fixed lognormal(0, 0.5)), and the same error otherwise; MML
  put a above 5 or below 0.05 in 10% to 38% of the data sets. `slope_prior = "model"` keeps the model's priors.
- `jaba_draws()` always samples the posterior on the unconstrained scale: its MAP start uses `jacobian = TRUE` and
  none of the MAP-only adjustments. Given a MAP fit without the Jacobian, it refits with it (with a message).
- What was chosen is in `fit$records$map`.

# jaba.torch 0.5.2

- `jaba_fit()` runs two checks by default (`checks = TRUE`). With `"mml"` and `"map"`: the quadrature check (two
  more points, one more evaluation). With `"mml"`, `"map"` and `"laplace"`: a slope check that warns when a
  parameter multiplying a quadrature latent variable is above 5 latent SDs (the integral then needs many points and
  too few pull the estimate further) or near zero. Results are in `fit$records$quad_check` and
  `fit$records$latent_slope`.

* Designs where units read different elements of a parameter (each person answers a different set of items, planned
  missingness, adaptive tests) index the parameter with lumos 0.8.0's `lumos_index_select()` instead of a one-hot
  product of size units x rows x items. Same estimates and standard errors to the last digit; one evaluation of a
  2PL with 2000 persons, 20 answers each, took 20.5 ms with 100 items and 79.9 ms with 400 items, now 5.6 ms for both.
  Needs lumos >= 0.8.0.

# jaba.torch 0.5.1

* `jaba_draws(sampler = )` stays `"chees_hmc"` (default) or `"mala"`: the two samplers lumos 0.7.2 keeps. GHMC and
  MEADS were tried (lumos 0.7.1) and removed; see lumos's NEWS for the comparison.
* `mixture()` works again. When the compilers were merged in 0.4.6 the `lpdf_<dist>()` components that jaba.ir's
  `mixture()` writes were left out, so every mixture model stopped with "function `lpdf_dnorm` is not supported". They
  now use lumos's elementwise densities; a test checks the log-likelihood against the closed-form mixture.

# jaba.torch 0.5.0

Phase 2, step 2.1 of the 2026-12-20 refactor: the engines moved to lumos.

* The estimation engines (`advb_engine.R`, `advb_cpp.R`, `advb_psi.R`, `advb_iwvi.R`, `advb_mala.R`, `advb_post.R`,
  `advb_flow.R`, about 2,700 lines) are now in lumos 0.7.0 as `lumos_setup()`, `lumos_fit()`, `lumos_draws()`,
  `lumos_report()`, `lumos_weak()`, `lumos_profile()` and relatives. jaba.torch compiles a `jaba_model()` into a lumos
  functional model and calls them. `R/` is 5,929 -> 3,281 lines.
* The `advb_*` exports are gone; use the `jaba_*` functions (or the `lumos_*` functions on a compiled model from
  `jaba_check()`). Fits have class `lumos_fit`, draws `lumos_draws`; messages start with `lumos:`.
* The compiled model carries `transform = list(to_natural, to_unconstrained, names, kinds, shapes, order)` in place of
  `natural`, `natural_names`, `natural_kind`, `natural_shape` and `natural_order`.
* Estimates are unchanged: the 436 golden cases give the same `f0` and `f1` as 0.4.4 (relative difference 0 on the 420
  cases both support).
* Requires `lumos (>= 0.7.0)`.

Phase 2, step 2.2: one `jaba_*` family.

* `jaba_fit()` only optimizes or fits a variational approximation. `method = "ml"` is the same as `"mml"`.
  `method = "mala"` and `"chees_hmc"` still work but warn and call `jaba_draws()`.
* `jaba_draws(fit_or_model, data = NULL, sampler = c("chees_hmc", "mala"), ...)`: with a model it first fits the MAP
  (with `se = TRUE`) and uses its covariance; the MAP fit is kept in `$map_fit`. The old `jaba_draws(fit, "mala")`
  still works.
* Messages say `quadrature()`, not `integrate()`.
* Requires `jaba.ir (>= 0.3.0)` (43 exports instead of 121).

# jaba.torch 0.4.6

Closes the four gaps left by 0.4.5 against the 2026-12-20 handoff.

* One compiler. Outer (non-unit) statements are compiled by the same node compiler as the unit rows (all outer rows
  are one pseudo-unit), so the separate outer evaluator (`R/gen_outer.R`, `R/gen_dists.R`, about 1,300 lines) is gone.
  The density and link tables moved to lumos (`lumos::lumos_lpdf()`, `lumos::lumos_links()`). `R/` is 7,539 -> 5,929
  lines. On the 436 golden cases every previously supported case gives the same `f0` and `f1` (relative difference 0),
  and two more are supported (g154, g407).
* Saved fits are small and no longer grow with N: generated closures keep only the variables they use
  (2PL, J = 10, N = 2000: 18.6 MB in 0.4.4, 9.8 MB in 0.4.5, 0.33 MB now).
* `jaba_cut()` compiles the second stage once for the cross term: the cut parameters enter as `flat()` parameters of
  one extra compile and each finite-difference step only changes their values (`fit$cross_single_compile`). The
  per-step rebuild remains as the fallback. Standard errors are unchanged.
* ChEES-HMC is not slower by the earlier benchmarks' own measure (time to min ESS 400). On flagship c (N = 300) the
  fixed 60 + 80 iterations take longer than in 0.4.4 (387 s against 237 s) because trajectories are longer (L = 4
  against 2), but min ESS is 1280 against 332, so the time to ESS 400 is about 121 s against 285 s.
* Requires `lumos (>= 0.6.5)`.

# jaba.torch 0.4.5

Phase 1 of the 2026-12-20 refactor (HANDOFF_REFACTOR_2026-12-20.md; adversarial audit of the same day).

## Correctness (audit P0)

* `jaba_draws(units = TRUE)` with a `|> laplace()` layer now draws psi from its conditional posterior
  `N(psi_hat(phi), H(phi)^-1)` by Cholesky for each outer draw (it used the mode, so `psi_sd` was about 4x too small).
  Failed draws are `NA` with one warning instead of repeating the previous draw.
* `coef(fit, natural = TRUE)` and `summary(fit)` no longer need `vcov`: `se = FALSE` fits give the same natural-scale
  estimates and names as `se = TRUE` fits (`summary()` then has `NA` standard errors).
* One-sided zero-truncated outer parameters (`half_normal()`, `half_t()`, `half_cauchy()`, `T(., 0, Inf)`) use the log
  transform. `jaba_profile()` clips its grid to the parameter bounds; the unit posteriors (`units = TRUE`) skip fixed
  parameters and use one-sided differences next to a bound.
* Saved fits no longer carry the model IR, the input data or a second copy of the data tensors (about half the size
  at N = 2000, J = 10).
* New `nobs()` method; `logLik()` carries `nobs` (so `BIC()` works) and warns for MAP or variational objectives.
* `markov() |> enumerate()` and more than one `enumerate()` variable are refused with a clear message (they were silently
  wrong). `|> laplace()` variables with positive or truncated support start inside their support.

## Stability and speed

* The outer optimizer survives a trial step where the inner Newton fails (large penalty, zero gradient).
* `jaba_draws()` records the C++ unit-marginal engine once and clones it for the other chains
  (`lumos::lumos_unit_marginal_clone()`).
* Natural-scale draw summaries are computed in one batch and have the same columns as the unconstrained summary:
  `par, mean, sd, q025, q500, q975, rhat, ess`; constant and duplicated derived entries are dropped.
* Delta-method Jacobians in `jaba_report()` use one batched backward pass.
* `jaba_cut()` routes `...` to the generator (`points`, `coords`, `latent`, `share`), `advb_setup()` and `advb_fit()`
  separately (unknown names are an error), and the cross term reuses all of the second stage's node settings.
* Because lumos 0.6.4 adapts the ChEES step size from `log(2 * step)` with a preconditioner, chains take somewhat
  smaller steps with a higher acceptance rate than in 0.4.4.

## Removed

* The old compile layer (`torch_program()` and its step compiler, the tape helpers, BUGS-code `cut()`): about 900 lines.
  The outer prior and deterministic evaluator that the generator still needs now lives in `R/gen_outer.R`,
  `R/gen_dists.R` and `R/ir_plan.R`. Old notes, experiments and reports moved to `jaba.torch-legacy`.
* Requires `jaba.ir (>= 0.2.1)` and `lumos (>= 0.6.4)`.

# jaba.torch 0.4.4

* `jaba_draws()` / `advb_mala()` now supports `units = TRUE` on models with a `psi` (`|> laplace()`) layer, solving conditional `psi_hat(phi)` per outer draw and returning both unit-level SIR draws and conditional `psi` summaries (`psi_draws`, `psi_mean`, `psi_sd`).
* Updated `README.md` and `NEWS.md` to match the unified v0.4.x SEAD / ADVB + Batched ChEES-HMC architecture.
* Requires `lumos (>= 0.6.3)` (CRAN-clean C++ logging with 0 `R CMD check` NOTEs).

# jaba.torch 0.4.3

* Changed the default outer MCMC sampler in `jaba_draws()` and `advb_mala()` to `"chees_hmc"` (retaining `"mala"` as an option) after 12/12 Tier 1 + Tier 2 benchmarks showed 1.35x–5.92x higher ESS/sec.
* Fixed `chunk_orig` reuse and zero-unpack fast path in `advb_mala()`, plus universal `cell_cap` memory guard and few-chain batching guard (1.48x–2.42x faster outer MCMC).

# jaba.torch 0.4.2

* Wired `lumos` v0.6.2 C++ independent per-chain `laplace_psi` / `laplace_psi_f` damped Newton solver into `advb_engine_cpp()` and `advb_mala()`.

# jaba.torch 0.4.1

* Retained `fit$hessian` (even when non-PD) and added `jaba_weak()` / `advb_weak()` weak-identifiability diagnostics.
* Added natural-scale `fixed = list(...)` support in `jaba_fit()` and profile-likelihood CIs via `jaba_profile()` / `advb_profile()`.

# jaba.torch 0.4.0

* Unified the package around the SEAD / ADVB engine (`R/advb_*.R`, `R/jaba_api.R`) with `gauss_s1.3` shifted-Halton for `d >= 4`, `hessian = "auto"`, `d = 0` single-pass Laplace, two-stage Cut (`jaba_cut()`), and preconditioned batched MALA / ChEES-HMC (`jaba_draws()`). Archived v0.1–v0.3 legacy solvers to `jiewenTsai/jaba.torch-legacy`.

# jaba.torch 0.3.0.9000

## Speed of the generic path (`options(jaba.torch.sead = TRUE)`, 2026-12-18)

* The ordered logistic density computes the observed category only (all paths; same values).
* With a one-dimensional `integrate()` layer and the C++ engine, the Hessian for the standard errors comes from
  `lumos_unit_marginal(mode = "hess")`, checked against a difference of gradients in one direction.
* The check of the number of points and the first freezing of the centres no longer run the R mode search on the
  generic path (grm, N 500: whole fit 285.5 to 20.5 s).
* `laplace()` on the latent trait of an ordered model starts the inner search at 0 where the start value is missing.
* A fit whose objective is not finite at the estimate is flagged.
* The `laplace()` layer above `integrate()` takes its Hessian row by row, with the nodes held fixed (lumos 0.5.15,
  `lumos_unit_marginal(rows = TRUE)`). Each chunk of units is checked once against the general Hessian and keeps the
  general way when they differ by more than 1e-3 (always with one node, or few). `options(jaba.torch.sead_rows = FALSE)`
  turns it off. N 2000, item parameters in `laplace()`, with a threshold of 1e-4: rasch 13.5 s (default path 14.5),
  grm 75.7 (68.9), b 126.9 (93.9), a 212.0 (132.5); estimates within 0.0001 SE.

## Fixes after a review of the estimation framework (2026-12-18)

* `cut(se = "corrected")` now includes the covariance between the scores of the two steps (the full Murphy and Topel
  formula) when unit scores are available. Without it the SE was wrong when both steps use the same units (0.104
  against a sampling SD of 0.065 in one test). jaba's `"corrected"` leaves that term out, so the two can differ.
  Without unit scores (crossed `laplace()` layers) the term cannot be computed and there is always a warning.
* A parameter on its own scale that ends within `max(1e-4, 0.02 SE)` of a bound of its support (an SD from
  `half_flat()` at 0 under `method = "ml"`) is flagged as at the boundary; within 2 SE of a bound there is a warning and
  a yellow light.
* `logLik()` warns for fits other than `method = "ml"`: the value is the penalised objective.
* `jaba_lights()`: the `integrate()` light is grey, not green, when the Monte Carlo error of the importance sampling
  rule could not be computed.
* The mode search leaves a stationary point that is not a maximum (`u = 0` in a model with only `theta^2`).
* `print()` of a cut fit says when the structural parameters are in the units that stage 1 set, and how many
  parameters the feedback check could not compare.
* `method = "gvem"` and `jaba_gvem()` are errors that point to `method = "gva"`; fewer than 32 points under
  `options(jaba.torch.theta_rule = "is")` is an error.

## Renamed options

* `options(jaba.torch.theta_rule = "rqmc")` is now `"is"` (importance sampling with the Laplace approximation as the
  proposal, so the objective is a K-sample IWAE bound), and `jaba.torch.rqmc_seed` is now `jaba.torch.is_seed`. The
  points still come from a randomised Sobol sequence (RQMC); results do not change. Any other value of
  `jaba.torch.theta_rule`, including the old name, is an error.

## Fixed: covariates with some values missing

* When some elements of a variable are data and the missing ones are integrated out, `integrate()` and `method = "gva"`
  left out the rows whose covariate was observed and the density of the missing elements themselves. The log-likelihood
  and the estimates were wrong, without a warning. They now agree with the closed form (linear normal model) and with
  RTMB. Fits with `laplace()` were already right. Other models do not change.
* `jaba_log_lik()` on a `laplace()` fit now stops, as it did for `integrate()`, when some observed values belong to no
  unit. It used to leave them out silently.

## Generic autograd path (off by default)

* `options(jaba.torch.sead = TRUE)` evaluates models with a latent vector per unit by automatic differentiation only: no
  row pass, closed-form Hessian or other hand-written derivative, so it covers any likelihood. The units are split into
  chunks; each unit's mode is solved by Newton's method and moves with the parameters (the last Newton steps stay in
  the graph), so there is no recentring loop and no correction afterwards.
* The work is done by `lumos::lumos_unit_marginal()` (lumos >= 0.5.12): the log density of the units is recorded once and
  replayed in C++, with chunks on several threads (`options(jaba.torch.sead_threads = )`, default the torch setting).
  If it cannot be recorded, gives another value than the R version at the first evaluation, or fails at a point, the R
  version of the same objective is used; `fit$objective$env$sead_state` has the engine and the reason.
* It covers adaptive `integrate()` models with or without `laplace()` variables, including several `integrate()`
  variables, `integrate()` with `enumerate()` (each class has its own centre), and `laplace()` models with independent
  units (one node). Other models keep the default path. All 263 golden cases
  with a latent vector per unit run in C++.
* Estimates and standard errors match the default path within 0.001 SE and 0.1%. Two-dimensional 2PL with random items,
  N = 500: 93 s and 2.4 GB on 6 threads, 248 s on one (default path, one thread: 33 s and 4.0 GB). Longitudinal model,
  N = 300: 54 s and 3.5 GB on 6 threads, 155 s on one (49 s and 12.9 GB). One run each. The 2PL with 256 randomised
  points per person takes 516 s and 7.1 GB; the default path does not finish within 16 GB.
* `options(jaba.torch.sead_cells = )` sets the chunk size in node-observation pairs (default 2e5),
  `options(jaba.torch.sead_cpp = FALSE)` uses the R version, and `options(jaba.torch.theta_onestep = FALSE)` freezes the
  centres and corrects afterwards.

## C++ row pass for `integrate()`-only models

* Models whose random effects are all under `integrate()` now evaluate the rows in C++
  (`lumos::lumos_linpred_theta()`, lumos >= 0.5.10) when the likelihood is Bernoulli with a logit link, ordered logistic
  (graded response), partial credit or categorical with a logit link, and the linear predictor is affine in the
  `integrate()` variables. Other likelihoods on the same variables, and their prior, stay in
  torch. Bifactor 2PL, N = 1000: 48 s in 5 dimensions (617 s before) and 69 s in 6, with the same estimates. Affinity
  is checked at every evaluation, and a model that fails it falls back to torch.
  `options(jaba.torch.linpred = FALSE)` turns this off.

* Graded response model, N = 2000, 20 items with 4 categories: 14 s and 0.9 GB (37 s and 9.7 GB before). Generalised partial credit:
  15 s and 0.7 GB (28 s and 7.1 GB). `mirt` needs 4 to 5 s and 0.3 GB; estimates agree within 0.001 SE.
* For these models the Hessian now comes from differences of the gradient from 1e5 node-observation pairs up.
* The correction and the quadrature check reuse the compiled model of the fit. 2PL, N = 20000, 20 items: 26 s and
  1.8 GB (39 s and 3.1 GB before).

## Monte Carlo error of the estimates

* Fits with the randomised rule report `$mc_error`: the Monte Carlo SD of each estimate, from the gradient at the
  estimate under 8 new randomisations. `options(jaba.torch.mc_reps = 0)` turns it off.

## Randomised quasi-Monte Carlo for 5 and 6 dimensions

* `integrate()` units with 5 or 6 latent dimensions and no `points` now use randomised quasi-Monte Carlo (Owen-scrambled
  Sobol points, a t proposal with 6 df at each unit's mode, antithetic pairs) instead of 4 Gauss-Hermite points per
  dimension. On one bifactor 2PL data set per dimension (N = 1000) the fit took 843 s instead of 1824 s in 5
  dimensions, with estimates within 0.02 SE of `mirt::bfactor()` in 5 and 6. Up to 4 dimensions nothing changes.
  `options(jaba.torch.theta_rule = "gh")` restores the old rule.
* `-logLik` from this rule has Monte Carlo error (0.04 to 1.1 from the `mirt` value at 512 points in those fits). `$quad_check`
  now covers the rule and a message says so; raise `points` before likelihood-ratio tests or AIC.
* The points come from `lumos::lumos_sobol()` (lumos >= 0.5.7); qrng and spacefillr are no longer needed.

## Exact correction for moving quadrature centres

* `jaba_fit()` now ends an adaptive `integrate()` fit with one exact Newton correction. During the fit the quadrature
  centres are held fixed and refreshed between rounds; the correction uses the gradient of the objective whose centres
  move with the parameters. `fit$theta_correct` reports whether it was applied and the shift in SE units. It is skipped
  with `se = FALSE`, when a parameter is at its bound, when the shift is above 0.5 SE, or when the objective does not
  improve. `options(jaba.torch.theta_correct = FALSE)` turns it off.

## Faster inner layer: the lumos kernel and taped forward passes

* The inner Newton solve for `laplace()` effects runs in a fused C++ kernel (`lumos::lumos_linpred_fgh()`, lumos
  >= 0.5.5) when the likelihood is `dbern_logit` and the linear predictor is linear in the `laplace()` effects with at
  most one `integrate()` factor per term (for example `a[item] * theta[person] + d[item]`, or the flagship type c
  model). Each outer point first records eta and its coefficients once, checks the decomposition against the torch
  forward pass, and then evaluates f, the gradient and the Louis Hessian in one pass over the data. Models outside
  this scope fall back to torch with the same result. `options(jaba.torch.linpred = FALSE)` turns it off.
* `report()` (the mixture summaries of the `laplace()` effects) takes H, the SDs and the third-order mean correction
  from the same kernel when the outer prior of those effects is Gaussian (`options(jaba.torch.linpred_report =
  FALSE)` turns this off). Against the torch path: SDs within 5e-13, corrected means within 4e-15.
* After the first full check at each set of frozen `integrate()` centres, later outer points reuse the term
  decomposition, and a full check runs every `jaba.torch.linpred_check_every` (16) points. With a converged warm
  start the inner Newton starts there directly (`jaba.torch.linpred_warm_direct`). Both give the same `fn` and
  gradient (within 2e-12).
* `options(jaba.torch.jit =)` now defaults to `"tape"`: the forward pass is recorded once with `lumos::lumos_tape()`
  and replayed in C++, and checked against the interpreted pass when the centres change. `FALSE` restores the
  interpreted pass. The quadrature stability check after a fit always evaluates its two fresh objectives
  interpreted, since it calls them only a few times.
* Flagship type c (N = 300, 5 points per dimension), one outer evaluation: about 100 ms before, 63 ms now. Outer
  importance sampling with AMIS (1024 draws, 4 workers) plus the mixture summaries: 85.9 s before, 58.7 s now, with
  the same estimates (within 1e-13). With 7 points per dimension, which the flagship type c now uses because 5
  points bias `sd_eta` (7 and 9 points agree), the same run takes 90.6 s.

## Checks of the two Bayesian-approximation knobs

* `jaba_fit(method = "elgm", control = list(outer_is = M))` checks ELGM with importance sampling of the outer
  parameters: `M` draws from the defensive Gaussian + t_6 mixture of `torch_draws(source = "sir")` (now a shared
  internal), centred at the mode with covariance H^-1, so the check does not use the ELGM grid. `fit$elgm_diag$outer_is`
  has the Pareto k-hat, ESS, IS means and SDs, their distance from ELGM and the IS log marginal likelihood; `print()`
  shows the verdict. A warning says when ELGM is off (mean > 0.1 SD, SD > 10%, log_ml > 0.1) or when k-hat is too
  high for IS to judge. LSAT7 (10 outer parameters): k-hat 0.32, ELGM within 0.03 SD.
* `jaba_fit(method = "elgm", cores = n)` (or `options(jaba.torch.cores = n)`) evaluates the ELGM grid in `n` background
  R sessions (PSOCK; forked processes hang in torch's autograd). Each builds the same objective and freezes the
  `integrate()` centres at the same point as the main session, so the result is the same as on one core (flagship
  type c, N = 300: means, SDs and log_ml within 1e-12). Type c: 343 s on 1 core, 238 s on 4 (NUTS with 4 chains on
  4 cores: 545 s); about 200 s of the fit (MAP, the u-scale refit and Hessian) still runs on one core.
* `outer_is` now runs adaptive multiple importance sampling (AMIS) in `outer_is_rounds` rounds (default 3): each
  round after the first is centred at the weighted mean of all draws so far with 1.5 times their weighted covariance,
  and the weights use the mixture of all proposals. `outer_is_rounds = 1` keeps the single proposal at the mode.
  Reason: on the flagship type c model (N = 300) the single proposal had k-hat 0.42 but SDs 6-26% below NUTS, while
  the same importance sampling with the NUTS mean and covariance as proposal came within 4-8%: a low k-hat does not
  show that the proposal covers the tails. Skewed random intercept (G = 4) against a dense-grid integral, 10 seeds:
  RMSE of the means 0.040 / 0.049 (single) vs 0.019 / 0.025 (AMIS), ESS 1222 vs 2459. The 1.5 inflation keeps k-hat
  stable (above 0.67 in 1 of 20 runs instead of 5 of 20 without it).
* `jaba_laplace_check(shift = TRUE)` reports how far the inner Laplace IS correction would move the estimates, in SE
  units (one Newton step V grad(Delta), central differences with common random numbers). Bernoulli random
  intercept with 4 observations per group: predicted 0.244 SE for tau, a 20-point quadrature refit moves it 0.247 SE.
  On the flagship CCREM types a, b and c the shift is at most 0.001 SE: their inner Laplace layer is accurate, so the
  type c posterior SDs that are too small (README) come from the outer layer.

## The RTMB engine has moved out (P4b)

* jaba.torch now has one engine, torch. The RTMB engine and everything that worked only on its fits are moved,
  unchanged, to the jaba-golden repository (`archive/jaba.torch-p4b-e848943/`, the tree at commit e848943); the
  jaba package keeps the RTMB engine. Removed exports: `jaba_ml()`, `jaba_elgm()`, `jaba_mcmc()`, `jaba_rtmb()`,
  `jaba_rtmb_build()`, `jaba_register()`, `jaba_casewise()`, `jaba_code()`, `jaba_delta()`, `jaba_draws()`,
  `jaba_fit_indices()`, `jaba_ipcr()`, `jaba_latent()`, `jaba_moment()`, `jaba_pbmi()`, `jaba_rotate()`,
  `jaba_values()`, `jaba_vi()`, `jaba_wald()`, `post_class()`. Also gone: the four hand-written torch templates
  (`torch_laplace_obj`, `torch_elgm_obj`, `torch_schur_obj`, `torch_louis_obj`), which nothing called since the
  generic Laplace, and with them the Neural-GLMM hook `surrogate_from_cg`.
* `jaba({ ... })` only writes a model. Giving it data or estimation settings is an error that points to
  `jaba_fit(model, data)`; BUGS code is an error that points to the jabaBugs package.
* `jaba_post()` takes `jaba_torch_fit` (ELGM), `jaba_torch_cut` and `jaba_smi` results; the `jaba_bayes` branch
  went with the RTMB engine.
* Tests that compared torch with RTMB read frozen RTMB values (`tests/testthat/helper-rtmb-ref.R`). To re-freeze, set
  `JABA_TORCH_FREEZE_RTMB=1`: the helper then builds the references with the jaba package (0.9.1 gives the same 108
  values as the old in-package engine, largest relative difference 1.2e-5, in ML optimum estimates).
* Suggests drops TMB, tmbstan, rstan, blavaan and eight packages only the archived code used.

## One Laplace engine for pure `laplace()` models

* `jaba_fit()` and `jaba_torch_cut()` fit every pure `laplace()` model with the generic AD Laplace. The
  hand-written block-diagonal (elgm) and crossed (Schur) templates are no longer called. The generic Laplace
  builds the Hessian with one batched backward pass (`lumos_batched_grad`, lumos 0.5.3) and finds block-diagonal
  and crossed structure itself; it is as fast as the templates were (crossed N = 1000: 0.066 s per fn + gr,
  was 3.3 s). `report$backend` is `torch_laplace_block`, `torch_laplace_schur` or `torch_laplace_dense`.
* `options(jaba.torch.laplace_dense = TRUE)` forces the dense Hessian (the reference answer).
* The "fast path does not apply" message is gone; a message now appears only when the Hessian is dense and has
  more than 50 dimensions, and the 500-dimension limit applies only to the dense case.

## Fixes

* `jaba_post(include_latent = TRUE)` failed on a torch ELGM fit ("replacement has length zero").
* `multi_normal()`: a covariance that is not positive definite (for example `lkj_corr()` at a correlation of +-1)
  now gives a log density of -Inf instead of a Cholesky error, so the objective is `Inf` and the optimizer steps back.
  Positive-definite covariances give bit-identical values; time and memory are unchanged. (The RTMB engine in jaba
  returns +Inf there instead, which is the jaba bug noted in `design/p4b-inventory.md` A5.)

* `lkj_corr()`: `summary_orig` and `report` gave `R_cpc`, which is u = (r + 1) / 2, not the correlation (0.786
  meant r = 0.571), and `fit$report$R` partially matched `R_cpc`. `report$R` is now the correlation matrix and
  `summary_orig` has one row per correlation (`R[2,1]`, transform `"lkj_corr"`) with a delta-method SE (AD
  Jacobian) and an interval built on the atanh scale.
* `jaba_scores()` failed on a generic Laplace fit, so the `jaba_torch_cut()` sandwich SE silently fell back to
  the Murphy-Topel SE when stage 2 was a pure `laplace()` model.
* Bayesian cut (deterministic mode): a stage-1 node where stage 2 fails is retried from the nearest successful
  node's solution. If failed nodes still hold more than 1% of the absolute weight
  (`options(jaba.torch.cut_node_tol)`), the fit stops instead of renormalizing the rest, which biased the cut
  posterior (dropping the centre node of a 7-point rule moved a mean from 1.30 to 1.55).
* A transformed parameter close to, but not at, the edge of its space (logit scale |x| > 7, log scale x < -7) is
  now flagged in `boundary_flag` with a warning; before, a correlation at +-1 could come back with convergence
  code 0 and no flag.
* Crossed Laplace: the Schur complement no longer builds an [n_u, n_q, n_q] intermediate (7.0 GB -> 0.88 GB at
  n_u = 1000, n_q = 450).
* `integrate()` quadrature check: the q-versus-2q test now asks how far the estimates would move, one Newton step
  under the 2q objective in SE units (`quad_check$shift_se`, tolerance 0.1), instead of how far `-logLik` moves.
  The old test warned on fits whose estimates moved 0.02 SE. When only `-logLik` moves by more than 0.1, a
  message says so (relevant for likelihood-ratio tests and AIC) and no flag is set. Without a Hessian
  (`se = FALSE`) the old test is kept.
* `method = "elgm"`: a warning when `|> integrate()` uses fewer points than the default (and fewer than 10). At the
  outer grid nodes the integrate() centres stay at the mode, which is accurate to 3e-4 with the default points.
  The sparse-grid cancellation ratio still only warns and does not set `boundary_flag`: it is set almost entirely
  by the outer dimension and `k` (14.1 at 10 outer parameters, where ELGM matches an importance-sampling
  reference to within 0.1 SD), so it cannot tell a good fit from a bad one.
* `method = "ml"`: a message when a `laplace()` variable has a distribution with no estimated parameters (for
  example `b ~ normal(0, 3, dim = J) |> laplace()`): the result is an integrated likelihood over it, not ML with
  it as a fixed effect. A standard `normal(0, 1)` (non-centred random effects) gives no message.

## Documentation

* README: a type c factor-CCREM example (correlated level and slope with crossed occasion effects) fitted by
  `method = "map"`, with the reason ML is not recommended for it, and `lognormal(0, 0.5)` as the default prior
  for discrimination and loading scales in place of `pc_sd(2, 0.01)`.

## Speed: `integrate()` with `laplace()` (path 1) and the flagship CCREM models

* Fits that put `integrate()` on the persons and `laplace()` on another crossed factor (path 1) are 4.6 to 5.9
  times faster. Measured alone with 4 threads, ML with SE, N = 300 (before -> after): CCREM type a (persons x
  items, item difficulty regression) 137 -> 23.2 s, type b (persons x raters x items) 110 -> 21.3 s, type c
  (growth x time-point shocks) 140 -> 30.4 s. At N = 1000: 60.6, 37.5 and 59.2 s. Estimates and logLik are
  unchanged. Where the time went:
  * The quadrature interpreter returns contiguous index ranges as views (`narrow`) instead of gathering
    120 000 positions on each call (-40% per objective call).
  * The Louis Hessian of the inner Newton is split into a forward part and an assembly part, and only the outer
    steps that involve the random effects are recomputed for the prior Hessian.
  * The closed-form local derivatives of `bernoulli(logit = )` and `dtppcm` never fired (the check counted the
    recorded values after the arguments had already been evaluated, so the difference was always 0). Fixed;
    a path-1 TPPCM fit went from 616 to 322 s with the same logLik.
  * The first optimisation round now starts from AGHQ centres frozen at the starting values
    (`options(jaba.torch.freeze_start = FALSE)` turns this off).
  * The finite-difference Hessian for the SE warm-starts the inner Laplace mode at each step
    (+h from u(x), -h from 2 u(x) - u(x + h)).
* Moving the item parameters into the inner layer (`b ~ normal(0, 3, dim = J) |> laplace()`, a positive slope as
  `exp(la)` with `la ~ normal()`) leaves only the hyperparameters outside. CCREM type b then fits in 8.2 s at
  N = 300 and 20.2 s at N = 1000.
* Requires lumos >= 0.5.2. lumos 0.5.0 and 0.5.1 loaded their compiled code before torch started, so with
  `library(jaba.torch)` before `library(torch)` torch's thread pool spun and fits took about twice as long
  (CCREM type b, N = 300: 49 s instead of 23 s, with 420 s of system time).
* TorchScript tracing of the path-1 objective is available with `options(jaba.torch.jit = TRUE)` and is off by
  default: TorchScript is deprecated from PyTorch 2.9 and R torch tracing conflicts with gc.

## New features

* The fast Laplace paths (block-diagonal ELGM template and Schur) accept parameters with a `logit` transform,
  such as `lkj_corr()`'s `R_cpc` or a `beta()` prior. Before, any such model fell back to the generic Laplace.
* The ELGM template takes a latent `multi_normal()` prior as a precision block: (1/2) r'Q r - (1/2) log|Q| is
  added to the inner problem, with Q = solve(cov) or `prec = ` used directly. A 2PL with `lkj_corr()` (N = 300)
  went from 22.4 to 4.0 s (ML) and from 14.0 to 2.8 s (MAP); fn, gradient, estimates and SE agree with the
  generic Laplace to 3e-6 or better. Precision matrices that link units (ICAR, AR1) are not covered yet.

## Bug fixes

* The q vs 2q integration check in `jaba_fit()` gave false warnings on models with both `laplace()` and
  `quadrature()` (or `integrate()`). It rebuilt the objective and evaluated it at the estimate without moving the
  quadrature centres to the Laplace mode, so the "fresh centres" value came out too high (by 1.97 on a 2000 x 20
  partial-credit model). The check now recentres first, as the fit does. On a small partial-credit model the gap
  went from 1.73 to 8.5e-09; with 3 points per dimension the check still warns, as it should.
* `jaba_fit()` now warns about `control` elements it does not use, such as `control = list(torch = list(chunks =
  8))`, which only `jaba()` reads. Before, they were ignored without a word.
* `print()` of a Bayesian `cut()` fit failed with "missing value where TRUE/FALSE needed" (it read the leverage of
  two-step fits).

## Changes that alter results

* When a `laplace()` model cannot use the fast Laplace paths (block-diagonal or Schur) and has more than 500
  Laplace dimensions, `jaba_fit()` now stops with an error instead of starting the generic dense Laplace. The
  error suggests `quadrature()` for the person-side effects, or jaba for large sparse problems. Raise the limit
  with `options(jaba.torch.generic_laplace_max_dim = )`. At or below the limit the generic path runs as before,
  with its message.

  Why: on a crossed model (persons and items, both `laplace()`, one ML fit with SE, one thread) the generic path
  took 33.55 s and 0.88 GB more memory at 500 dimensions, and 179.72 s and 2.51 GB at 1000. The Schur path fitted
  the same model in 5.83 s and 9.80 s.

* The `cut(feedback = TRUE)` comparison table (`fit$modular$feedback$table`) now has a row for the cut parameter
  itself, taken from stage 1 (`source = "stage 1"`), and a Hausman-type z for each row:
  z = (mean_cut - mean_full) / sqrt(sd_cut^2 - sd_full^2). Rows with sd_cut / sd_full below 1.001 get `z = NA`
  with a note, since the variance difference there is rounding noise. The table's `test` attribute and `print()`
  report max |z| against a Bonferroni two-sided critical value over the rows used (alpha 0.05, set with
  `options(jaba.torch.cut_feedback_alpha = )`). The `std_shift` column (shift in full-model SDs, used with a 0.2
  rule) is gone.

  Why: in the science group's simulation (D3 stage 1, normal model) the 0.2 SD rule flagged 71% to 72% of fits
  with no conflict. The z rule flagged 5.7% (n = 50) and 3.3% (n = 200), and every fit with a large conflict.

* `jaba_fit(method = "elgm")` now uses sparse-grid level `k = 3` by default for any number of outer parameters
  (before: `k = 4` with exactly 3 outer parameters). Pass `k = 4L` to raise it by hand.

  Why: in the science group's simulation with 3 easy items (2PL, 6 outer parameters, an importance-sampling
  reference), level 4 was not more accurate than level 3. Level 3 log_ml was on average 0.022 too low at N = 300
  and 0.041 too low at N = 1000; level 4 was 0.044 too low at both. Level-3 fits off by more than 0.03: 13% at
  N = 300 and 82% at N = 1000 (3 easy items). These numbers come from few easy items only. With 6 outer
  parameters level 3 uses 73 nodes and level 4 uses 257.

  What changes: `log_normconst`, the posterior summaries, draws and anything built on them for ELGM fits with
  exactly 3 outer parameters (19 nodes instead of 39).

* `jaba_log_lik()` on a GVA fit whose only latent layer is `integrate()` now evaluates each unit by adaptive
  Gauss-Hermite quadrature centred at the modes at the estimate, as ML fits do. Before it used importance
  sampling from the variational distribution fixed at the estimate (16 draws) and ignored `points`; at
  posterior draws away from the estimate a unit's log-likelihood was off by up to 1.70.

* `jaba_log_lik()` and `jaba_cpo()` now default to `points = NULL`: the points declared in
  `integrate(points = )`, or the default rule an ML fit of the same model uses (before: 7). ML and GVA fits of
  one model then give the same per-unit values on the same draws (1.3e-6 apart on an 11-point Rasch model).
  GVA fits with `laplace()` or `enumerate()` layers still use importance sampling from the variational
  distribution fixed at the estimate, and `jaba_log_lik()` now says so in a message.

## Documentation

* `control$elgm_check`: with 10 outer parameters at `k = 3` it often misses the error altogether.
* The weight-cancellation warning of sparse ELGM grids no longer suggests that the ratio measures the error; it
  describes the grid.
* `jaba_fit()` states the memory of models with both `laplace()` and `quadrature()` (no dimension limit; about
  2.4 GB more at 300 Laplace dimensions in a 500-person crossed model).

## New features

* `control = list(elgm_check = TRUE)` also computes the ELGM log marginal likelihood at level `k + 1` and stores
  log_ml(k) minus log_ml(k + 1) in `fit$elgm_diag$log_ml_check`. It is off by default, since it refits the outer
  grid. Read it as indicative only: it can understate the error (on a 6-parameter 2PL, the first 3 LSAT7 items,
  levels 3 and 4 agree to 1.5e-4 while both are about 0.028 too low against product grids).
* `print()` of an ELGM fit states the grid, its level and node count and the error order. At `k <= 4` without the
  check it reminds that log_ml can be too low (with 3 easy items, level 3 was on average 0.022 too low at N = 300
  and 0.041 at N = 1000, and level 4 was not better), that the check reports the difference to level `k + 1`
  (indicative only), and that posterior SDs may be too small.
* The outer optimiser and Hessian helpers moved to lumos 0.5.0 (`lumos_outer_optimize()`,
  `lumos_fd_hessian_central()`, `lumos_exact_hessian()` and others), and posterior objects are built with
  `lumos_posterior()` and friends instead of the deprecated `jaba_*` aliases. jaba.torch now needs
  lumos (>= 0.5.0). Results are unchanged (probe A to F, D, ri_rasch, normal random intercept and grm_cross give
  identical nll, par and SE).
