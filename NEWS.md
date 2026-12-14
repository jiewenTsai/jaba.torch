# jaba.torch (development version)

## Bug fixes

* The q vs 2q integration check in `jaba_fit()` gave false warnings on models with both `laplace()` and
  `quadrature()` (or `integrate()`). It rebuilt the objective and evaluated it at the estimate without moving the
  quadrature centres to the Laplace mode, so the "fresh centres" value came out too high (by 1.97 on a 2000 x 20
  partial-credit model). The check now recentres first, as the fit does. On a small partial-credit model the gap
  went from 1.73 to 8.5e-09; with 3 points per dimension the check still warns, as it should.
* `jaba_fit()` now warns about `control` elements it does not use, such as `control = list(torch = list(chunks =
  8))`, which only `jaba()` reads. Before, they were ignored without a word.

## Changes that alter results

* `jaba_fit(method = "elgm")` now uses sparse-grid level `k = 4` by default when the model has at most 6 outer
  parameters (before: `k = 4` only with exactly 3, otherwise `k = 3`). With more than 6 outer parameters the
  default stays `k = 3`. Pass `k = 3L` to get the old grid back.

  Why: levels 1 to 3 have the same order of error as the Laplace approximation (about 1/n) and levels 4 and 5 the
  next order (about 1/n^2) (Bilodeau, Stringer and Tang, JASA, Theorem 1). On the B cell (LSAT7 2PL, 10 outer
  parameters) compared with an importance-sampling reference (200,000 draws, Pareto k 0.369):

  | level | nodes | log_ml minus IS | posterior SD of `a`, ratio to IS |
  |---|---|---|---|
  | 3 | 201 | -0.0196 | 0.955, 0.952, 0.941, 0.941, 0.946 |
  | 4 | 1201 | -0.0104 | 0.978, 0.991, 0.959, 1.008, 0.994 |
  | 5 | 5301 | 0.0037 | 0.991, 0.998, 0.974, 0.991, 1.011 |

  Level 3 gives posterior SDs about 5% too small. Level 4 took 2.75 times as long as level 3 on that cell; with 6
  outer parameters the grid has 257 nodes (73 at level 3) and the fit took 1.8 times as long.

  Level 4 is not always that accurate. With a small sample and a skewed outer posterior its log_ml error can
  still be about 0.03. On a 6-parameter model (the first 3 LSAT7 items, 2PL), with product Gauss-Hermite grids
  as the reference (log_ml -1604.2616, -1604.2442, -1604.2372, -1604.2325 at 3, 4, 5, 6 points per dimension,
  still rising), the sparse grid gives -1604.2604 at level 3, -1604.2605 at level 4 and -1604.2454 at level 5:
  levels 3 and 4 agree to 1.5e-4 but are both about 0.028 or more too low.

  What changes: `log_normconst`, the posterior summaries, draws and anything built on them (`jaba_log_lik()`,
  `loo`) for ELGM fits with 2 to 6 outer parameters, except those with exactly 3 (already `k = 4`). For example,
  on the ri_rasch cell the log marginal likelihood moves from -2673.619222 to -2673.611621 (+0.0076) and elpd_loo
  from -2648.6195 to -2648.6306. A model with 2 outer parameters now uses a 16-node product grid (was 9).

* `jaba_log_lik()` on a GVA fit whose only latent layer is `integrate()` now evaluates each unit by adaptive
  Gauss-Hermite quadrature centred at the modes at the estimate, as ML fits do. Before it used importance
  sampling from the variational distribution fixed at the estimate (16 draws) and ignored `points`; at
  posterior draws away from the estimate a unit's log-likelihood was off by up to 1.70.

* `jaba_log_lik()` and `jaba_cpo()` now default to `points = NULL`: the points declared in
  `integrate(points = )`, or the default rule an ML fit of the same model uses (before: 7). ML and GVA fits of
  one model then give the same per-unit values on the same draws (1.3e-6 apart on an 11-point Rasch model).
  GVA fits with `laplace()` or `enumerate()` layers still use importance sampling from the variational
  distribution fixed at the estimate, and `jaba_log_lik()` now says so in a message.

## New features

* `control = list(elgm_check = TRUE)` also computes the ELGM log marginal likelihood at level `k + 1` and stores
  log_ml(k) minus log_ml(k + 1) in `fit$elgm_diag$log_ml_check`. It is off by default (with 6 outer parameters
  it made the fit 4.1 times as slow). Read it as indicative only: it can understate the error (on the
  6-parameter model above, level 4 minus level 5 is -0.015 while the level-4 error is about -0.03).
* `print()` of an ELGM fit states the grid, its level and node count and the error order. At `k <= 4` without the
  check it reminds that log_ml can be too low by about 0.01 to 0.03 (the check reports the difference to level
  `k + 1`, indicative only) and that posterior SDs may be too small.
* The outer optimiser and Hessian helpers moved to lumos 0.5.0 (`lumos_outer_optimize()`,
  `lumos_fd_hessian_central()`, `lumos_exact_hessian()` and others), and posterior objects are built with
  `lumos_posterior()` and friends instead of the deprecated `jaba_*` aliases. jaba.torch now needs
  lumos (>= 0.5.0). Results are unchanged (probe A to F, D, ri_rasch, normal random intercept and grm_cross give
  identical nll, par and SE).
