# Simulation-based calibration of `jaba_draws()`: batched MALA and ChEES-HMC

Simulation-based calibration (SBC; Talts, Betancourt, Simpson, Vehtari & Gelman, 2018) of the two gradient
samplers of lumos (`lumos_batched_mala()` and `lumos_chees_hmc()` in `lumos/R/torch_mcmc.R`), run the way a user
reaches them: `jaba.torch::jaba_draws()`, which calls `lumos::lumos_draws()`. Run on 2026-12-24 with jaba.torch at
commit `3e767c5` and lumos at commit `593c81d`, on CPU.

| Study | Call | Model | Replications | Draws per replication | Smallest p-value | Verdict |
|---|---|---|---|---|---|---|
| `mala_2pl` | `jaba_draws(model, data, sampler = "mala", n_chains = 16, n_warmup = 100, n_samples = 400, seed = seed, threads = 1)` | 2PL, 100 persons, 5 items, `theta` by quadrature | 500 | 99 (thinned from 6400) | 0.01759 | no miscalibration found |
| `chees_hmc_2pl` | `jaba_draws(model, data, sampler = "chees_hmc", n_chains = 16, n_warmup = 100, n_samples = 100, seed = seed, threads = 1)` | the same | 500 | 99 (thinned from 1600) | 0.04882 | no miscalibration found |

`n_chains = 16`, `n_warmup = 100` and, for ChEES-HMC, `n_samples = 100` are the defaults of `lumos_draws()`.
MALA got 400 samples per chain because its draws are more autocorrelated and have to be thinned.

The first six replications of each study were run again with the current lumos (commit `96ce0fc`) and the same
seeds: all 72 ranks are identical.

## What is tested

`jaba_draws(model, data)` does three things, and the study covers all of them together:

1. It finds the posterior mode of the outer parameters on the unconstrained scale (MAP with the Jacobian of the
   transform) and its covariance.
2. It starts 16 chains at the mode with a small jitter and whitens the parameters with that covariance.
3. It runs the sampler: 100 warmup iterations that tune the step size (and for ChEES-HMC the trajectory length),
   then the kept iterations with everything fixed.

The sampler draws `log(a)` and `b`. `theta` is integrated inside the objective by adaptive Gauss–Hermite
quadrature. The model here asks for 15 points, which is close to exact, so the samplers should be calibrated.

Not covered: GPU, `threads > 1` (the batched C++ path; a test in `tests/testthat` checks that it gives the same
draws), models with a Laplace layer, latent classes, unit-level draws (`units = TRUE`), `adapt_mass` (it is only
used without a preconditioner), and the samplers called directly with a `log_prob_fn`.

## Design

One replication:

1. Draw `a`, `b` and `theta` from the prior and simulate the responses.
2. Call `jaba_draws()` as in the table.
3. Thin the kept draws to L = 99 (see below).
4. For each scalar quantity, the rank is the number of the 99 draws below the true value (0 to 99).

If the sampler draws from the posterior, each rank is uniform on 0, ..., 99.

**Model and prior.** All priors are proper.

```r
# N = 100 persons, J = 5 items
a ~ lognormal(0, 0.5, dim = J)
b ~ normal(0, 1.5, dim = J)
theta ~ normal(0, 1, dim = N) |> quadrature(points = 15)
y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
```

**Quantities.** `a[1]`, `a[2]`, `b[1]`, `b[2]`, `b_mean` (the mean difficulty) and `loglik`, the marginal
log-likelihood `log p(y | a, b)`. It is computed in the script on a fixed grid of 201 points, not with the
package's quadrature. The ranks use the natural-scale draws (`$natural$draws`).

**Thinning.** The integrated autocorrelation time tau of the ten parameters is estimated from the kept draws of
the 16 chains (Geyer's initial monotone sequence on the autocovariances averaged over chains; `sbc_tau()` in
`sbc_common.R`). Each chain is thinned with the same fixed spacing, counted back from its last draw, to 7 draws,
and 13 draws are dropped to leave 99. The spacing has to be at least 2 times the largest tau. If it is not, the
replication is run again with 4 times the samples, once.

**Tests and figures.** The 100 possible ranks are put in 20 bins of 5. The tables give the chi-square test of
uniform bin counts (19 degrees of freedom). The histograms show the 99% binomial band of one bin. The ECDF plots
show the ECDF of the ranks minus the uniform ECDF with a 95% simultaneous band (found by simulation, as in
Säilynoja, Bürkner & Vehtari, 2022). The rule set before the runs: look for a cause when a p-value is below 0.05
divided by the number of quantities, or when an ECDF leaves its band.

**Seeds.** Replication `i` uses `set.seed(20261224 + i)` for the prior draw and the data and `seed = 20261224 + i`
for the sampler. The data of replication `i` are the same in `mala_2pl`, in `chees_hmc_2pl` and in the
random-walk MH study of jaba.rtmb (`jaba.rtmb/bench/sbc/sbc_mh.R`). So the three sets of p-values are not
independent of each other, and the ranks can be compared replication by replication.

## Results

`mean_rank` is the mean rank divided by 99, `max_ecdf_diff` the largest distance between the ECDF and the
uniform ECDF, `cover50` and `cover90` the shares of ranks in the central 50 and 90 of the 100 rank values.

### `mala_2pl`

Printed by `sbc_draws.R mala` (`results/mala_2pl_table.csv`). 500 replications, none failed.

```
 quantity   n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
     a[1] 500 17.36 19 0.56549    0.5079         0.034             FALSE   0.544   0.892
     a[2] 500 20.56 19 0.36161    0.4944         0.020             FALSE   0.506   0.912
     b[1] 500 34.16 19 0.01759    0.4996         0.032             FALSE   0.530   0.886
     b[2] 500 21.28 19 0.32154    0.5064         0.036             FALSE   0.558   0.914
   b_mean 500 14.40 19 0.75989    0.4946         0.020             FALSE   0.512   0.896
   loglik 500 31.04 19 0.03997    0.5029         0.030             FALSE   0.552   0.876
thinning: spacing >= 2 tau in 500 of 500 replications; median spacing/tau 4.22, min 2.03
smallest p-value 0.01759 (b[1]); Bonferroni limit for 6 quantities at 0.05: 0.008333
```

![](fig/mala_2pl_hist.png)
![](fig/mala_2pl_ecdf.png)

- Two p-values are below 0.05 (`b[1]` and `loglik`). Neither is below the limit of 0.008333, and no ECDF leaves
  its band. The `b[1]` histogram has two high bins (ranks 5 to 9 and 70 to 74) and no shape that points to a
  posterior that is too wide, too narrow or shifted.
- Four replications needed the longer run (1600 samples per chain). The largest tau per replication had a median
  of 13.6 iterations.
- The acceptance rate was between 0.581 and 0.668, the tuned step size between 0.84 and 1.02 (on the whitened
  scale). The mode search converged in all 500 replications and nothing was warned.
- The largest R-hat reported by lumos had a median of 1.042 and a maximum of 1.156, with 16 chains of 400 draws.

### `chees_hmc_2pl`

Printed by `sbc_draws.R chees_hmc` (`results/chees_hmc_2pl_table.csv`). 500 replications, none failed.

```
 quantity   n chisq df p_value mean_rank max_ecdf_diff outside_ecdf_band cover50 cover90
     a[1] 500 11.52 19 0.90511    0.5091         0.038             FALSE   0.530   0.916
     a[2] 500 14.96 19 0.72514    0.4908         0.028             FALSE   0.510   0.906
     b[1] 500 30.24 19 0.04882    0.5008         0.032             FALSE   0.492   0.876
     b[2] 500 15.04 19 0.72005    0.5069         0.036             FALSE   0.536   0.900
   b_mean 500 14.40 19 0.75989    0.4950         0.026             FALSE   0.498   0.888
   loglik 500 20.32 19 0.37556    0.5000         0.028             FALSE   0.528   0.880
thinning: spacing >= 2 tau in 500 of 500 replications; median spacing/tau 6.95, min 2.32
smallest p-value 0.04882 (b[1]); Bonferroni limit for 6 quantities at 0.05: 0.008333
```

![](fig/chees_hmc_2pl_hist.png)
![](fig/chees_hmc_2pl_ecdf.png)

- One p-value is just below 0.05 (`b[1]`), none is below the limit, and no ECDF leaves its band.
- No replication needed the longer run. The largest tau per replication had a median of 2.0 iterations, so 100
  samples per chain are thinned by a spacing of about 14.
- The number of leapfrog steps chosen in the warmup was between 2 and 14 (median 5), the step size between 0.69
  and 0.94, the acceptance rate between 0.656 and 0.777.
- The largest R-hat reported by lumos had a median of 1.015 and a maximum of 1.083, with 16 chains of 100 draws.
  The mode search converged in all 500 replications and nothing was warned.

### The three samplers on the same data

`compare_samplers.R` (`results/compare_samplers.csv`). The difference of the ranks of the same true value, in
rank units (0 to 99). Two exact samplers with 99 independent draws each give a mean difference of 0 and an SD of
the difference near 5.7.

```
             pair quantity   n   cor mean_diff    se sd_diff
        mh - mala     a[1] 500 0.980     0.374 0.255    5.70
        mh - mala     a[2] 500 0.981    -0.416 0.252    5.63
        mh - mala     b[1] 500 0.980    -0.054 0.257    5.74
        mh - mala     b[2] 500 0.979    -0.218 0.254    5.68
        mh - mala   b_mean 500 0.981     0.152 0.252    5.64
        mh - mala   loglik 500 0.982    -0.216 0.246    5.51
   mh - chees_hmc     a[1] 500 0.979     0.252 0.261    5.83
   mh - chees_hmc     a[2] 500 0.980    -0.056 0.255    5.70
   mh - chees_hmc     b[1] 500 0.980    -0.176 0.262    5.87
   mh - chees_hmc     b[2] 500 0.978    -0.272 0.262    5.86
   mh - chees_hmc   b_mean 500 0.982     0.116 0.250    5.59
   mh - chees_hmc   loglik 500 0.981     0.078 0.253    5.66
 mala - chees_hmc     a[1] 500 0.977    -0.122 0.269    6.01
 mala - chees_hmc     a[2] 500 0.981     0.360 0.247    5.53
 mala - chees_hmc     b[1] 500 0.979    -0.122 0.267    5.96
 mala - chees_hmc     b[2] 500 0.977    -0.054 0.271    6.06
 mala - chees_hmc   b_mean 500 0.983    -0.036 0.240    5.38
 mala - chees_hmc   loglik 500 0.982     0.294 0.242    5.41
```

`mh` is the random-walk MH of jaba.rtmb (`jaba_mcmc(method = "mh")`, 10 quadrature points; its `log(a)` ranks
are the same as ranks of `a`). No mean difference is larger than 1.7 of its standard errors, and the SDs of the
differences are between 5.4 and 6.1. So the three samplers, two code bases and two autodiff engines, give the
same posterior for each data set, within the noise of 99 draws. The low p-values of `b[1]` do not come with a
shift between samplers (mean differences -0.054, -0.176 and -0.122).

## What this shows and what it does not

- Shown: on this 2PL, `jaba_draws()` with `sampler = "mala"` and with `sampler = "chees_hmc"` gives draws whose
  ranks are consistent with uniform ranks by the rule set before the runs, and that agree replication by
  replication with an independent random-walk sampler in another package. This covers the mode search and
  preconditioner, the jittered start, the step-size adaptation that stops after the warmup, the MALA proposal
  correction, the leapfrog integrator and its acceptance step, the jittered trajectory length, and the map back
  to the natural scale.
- The defaults are short: 100 warmup iterations and, for ChEES-HMC, 100 samples per chain. Calibration held with
  them here. The chains start at the mode with a small jitter (`init_sd = 0.2`), so on this unimodal
  posterior they need little warmup. A posterior with several modes or a poor mode would be a different test.
- The size of error this can find is limited. With 500 replications the test finds a posterior SD that is wrong
  by 20% or a mean that is off by 0.3 SD almost surely, and can miss an SD wrong by 10% (`sbc_selftest.R`; the
  table is in `jaba.rtmb/bench/sbc/README.md`). The comparison between samplers has a standard error of about
  0.25 rank units, which is 0.0025 on the probability scale, but it only shows that the samplers agree.
- `b[1]` has p = 0.018 (MALA) and p = 0.049 (ChEES-HMC). The two studies share their data, so these are not two
  independent signals. Across the 12 tests of the two studies, 3 are below 0.05.
- Not shown: anything listed under "Not covered", larger models, and the quality of the R-hat and ESS that lumos
  reports.

## Files

| File | Content |
|---|---|
| `sbc_common.R` | helpers: tau, thinning, ranks, chi-square test, ECDF band, figures (base R only; the same file is in the other packages) |
| `sbc_draws.R` | the two studies (`mala` or `chees_hmc` as first argument) |
| `compare_samplers.R` | ranks of MH, MALA and ChEES-HMC on the same data |
| `sbc_selftest.R` | the helpers on a model with a known posterior |
| `results/<study>.rds` | written by the scripts, not kept in the repository: the contents of the CSV files, the settings and the session information |
| `results/<study>_ranks.csv`, `_info.csv`, `_table.csv`, `.log` | the same as text, and the time of every replication |
| `fig/<study>_hist.png`, `_ecdf.png` | the figures |

## Running it again

From the package root, with jaba.torch, lumos and torch installed:

```sh
Rscript bench/sbc/sbc_draws.R mala 500 5
Rscript bench/sbc/sbc_draws.R chees_hmc 500 5
Rscript bench/sbc/compare_samplers.R
```

The arguments are the sampler, the number of replications and the number of processes. The replications run in
separate R processes (a PSOCK cluster), because torch cannot be loaded in a forked process on macOS. Each process
uses one thread. Set `SBC_CACHE=<dir>` to save every finished replication, so that an interrupted run can go on.

Wall time on a 10-core Apple M-series machine that was busy with other jobs, 5 processes: `mala_2pl` 49.5 min
(median 28.0 s per replication), `chees_hmc_2pl` 60.3 min (median 34.5 s per replication). The MALA run was
stopped once after 17 replications and started again from the cache, so `results/mala_2pl.log` and the 49.5
minutes cover the other 483. The times of all 500 are in `results/mala_2pl_info.csv`.

`bench` was not in this package's `.Rbuildignore` when the study was written. It has to be there (`^bench$`), or this
folder goes into the built package.
