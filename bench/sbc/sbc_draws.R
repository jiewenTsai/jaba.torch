# SBC of the two batched gradient samplers of lumos, reached through jaba.torch::jaba_draws(), on a 2PL model.
#   Rscript bench/sbc/sbc_draws.R mala      [n_rep = 500] [cores = 6]   preconditioned batched MALA
#   Rscript bench/sbc/sbc_draws.R chees_hmc [n_rep = 500] [cores = 6]   preconditioned batched ChEES-HMC
# jaba_draws(model, data) first finds the posterior mode (MAP with Jacobian) and uses its covariance as the
# preconditioner. The sampler draws the outer parameters (log a, b) on the unconstrained scale; theta is
# integrated inside the objective by adaptive Gauss-Hermite quadrature (15 points here).
# The replications run in separate R processes (a PSOCK cluster): torch cannot be loaded in a forked process on
# macOS. Every process uses one thread.
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
source(file.path(here, "sbc_common.R"))
args <- commandArgs(TRUE)
sampler <- if (length(args) >= 1) match.arg(args[1], c("mala", "chees_hmc")) else "chees_hmc"
n_rep <- if (length(args) >= 2) as.integer(args[2]) else 500L
cores <- if (length(args) >= 3) as.integer(args[3]) else 6L
name <- if (length(args) >= 4) args[4] else paste0(sampler, "_2pl")
# optional: n_warmup and n_samples (used for the follow-up runs described in the README)
n_warmup <- if (length(args) >= 5) as.integer(args[5]) else 100L
n_samples <- if (length(args) >= 6) as.integer(args[6]) else if (sampler == "mala") 400L else 100L

set <- list(sampler = sampler, N = 100L, J = 5L, points = 15L, n_chains = 16L, n_warmup = n_warmup, n_samples = n_samples,
  retry_mult = 4L, seed0 = 20261224L,
  call = sprintf("jaba_draws(model, data, sampler = \"%s\", n_chains = 16, n_warmup = %d, n_samples = %d, seed = seed, threads = 1)",
    sampler, n_warmup, n_samples))
model <- jaba.ir::jaba_model({
  a ~ lognormal(0, 0.5, dim = J)
  b ~ normal(0, 1.5, dim = J)
  theta ~ normal(0, 1, dim = N) |> quadrature(points = 15)
  y ~ bernoulli(logit = a[item] * (theta[person] - b[item]), observed = TRUE)
})
N <- set$N
J <- set$J
person <- rep(seq_len(N), times = J)
item <- rep(seq_len(J), each = N)

# marginal log-likelihood log p(y | a, b), theta ~ N(0, 1) integrated on a fine fixed grid
# (201 equally spaced points on [-8, 8]; independent of the package's quadrature)
grid_t <- seq(-8, 8, length.out = 201)
grid_lw <- stats::dnorm(grid_t, log = TRUE) + log(grid_t[2] - grid_t[1])
loglik_marg <- function(a, b, ymat) {
  eta <- outer(grid_t, b, "-") * rep(a, each = length(grid_t))
  ll <- ymat %*% t(-log1p(exp(-eta))) + (1 - ymat) %*% t(-log1p(exp(eta)))
  ll <- sweep(ll, 2, grid_lw, "+")
  m <- apply(ll, 1, max)
  sum(m + log(rowSums(exp(ll - m))))
}

one <- function(i, seed) {
  suppressPackageStartupMessages(library(jaba.torch))
  torch::torch_set_num_threads(1L)
  set.seed(seed)
  a <- stats::rlnorm(J, 0, 0.5)
  b <- stats::rnorm(J, 0, 1.5)
  theta <- stats::rnorm(N)
  y <- stats::rbinom(N * J, 1, stats::plogis(a[item] * (theta[person] - b[item])))
  ymat <- matrix(y, N, J)
  dat <- list(y = y, person = person, item = item, N = N, J = J)
  ia <- paste0("a[", seq_len(J), "]")
  ib <- paste0("b[", seq_len(J), "]")
  warn <- character(0)
  for (mult in c(1L, set$retry_mult)) {
    run <- sbc_quiet(jaba_draws(model, dat, sampler = sampler, n_chains = set$n_chains, n_warmup = set$n_warmup,
      n_samples = set$n_samples * mult, seed = seed, threads = 1L))
    dr <- run$value
    warn <- run$warnings
    S <- dim(dr$draws)[1]
    C <- dim(dr$draws)[2]
    chain <- rep(seq_len(C), each = S)
    u <- matrix(dr$draws, S * C, dim(dr$draws)[3], dimnames = list(NULL, dr$par_names))        # unconstrained scale
    stopifnot(identical(dr$natural$summary$par, c(ia, ib)))
    x <- matrix(dr$natural$draws, S * C, dim(dr$natural$draws)[3], dimnames = list(NULL, c(ia, ib)))  # natural scale
    th <- sbc_thin(u, chain)
    if (th$ok) break
  }
  xk <- x[th$keep, , drop = FALSE]
  qk <- cbind(xk[, c("a[1]", "a[2]", "b[1]", "b[2]")], b_mean = rowMeans(xk[, ib]),
    loglik = vapply(seq_len(nrow(xk)), function(r) loglik_marg(xk[r, ia], xk[r, ib], ymat), numeric(1)))
  truth <- c(a[1], a[2], b[1], b[2], mean(b), loglik_marg(a, b, ymat))
  list(ranks = sbc_rank(qk, truth),
    info = list(n_samples = set$n_samples * mult, spacing = th$spacing, tau_max = th$tau_max, ratio = th$ratio, ok = th$ok,
      accept = dr$accept_rate, step_size = dr$step_size,
      num_leapfrog = if (is.null(dr$mcmc$num_leapfrog)) NA_integer_ else dr$mcmc$num_leapfrog,
      rhat_max = max(dr$summary$rhat), ess_min = min(dr$summary$ess), map_conv = isTRUE(dr$map_fit$convergence == 0),
      n_warn = length(warn), warn1 = if (length(warn)) substr(warn[1], 1, 80) else ""))
}

dir.create(file.path(here, "results"), showWarnings = FALSE)
log <- file.path(here, "results", paste0(name, ".log"))
unlink(log)
t0 <- proc.time()[["elapsed"]]
cache <- Sys.getenv("SBC_CACHE", "")
res <- sbc_run(one, n_rep, set$seed0, cores, log, cache = if (nzchar(cache)) file.path(cache, name), psock = TRUE)
sbc_finish(res, name, here, sprintf("jaba.torch jaba_draws(sampler = \"%s\"), 2PL", sampler), set, proc.time()[["elapsed"]] - t0)
