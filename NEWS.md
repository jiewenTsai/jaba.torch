# jaba.torch (development version)

## Changes that alter results

* When a `laplace()` model cannot use the fast Laplace paths (block-diagonal or Schur) and has more than 500
  Laplace dimensions, `jaba_fit()` now stops with an error instead of starting the generic dense Laplace. The
  error suggests `quadrature()` for the person-side effects, or jaba for large sparse problems. Raise the limit
  with `options(jaba.torch.generic_laplace_max_dim = )`. At or below the limit the generic path runs as before,
  with its message.

  Why: on a crossed model (persons and items, both `laplace()`, one ML fit with SE, one thread) the generic path
  took 33.55 s and 0.88 GB more memory at 500 dimensions, and 179.72 s and 2.51 GB at 1000. The Schur path fitted
  the same model in 5.83 s and 9.80 s.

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
