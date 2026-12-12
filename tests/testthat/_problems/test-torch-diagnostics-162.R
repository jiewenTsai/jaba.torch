# Extracted from test-torch-diagnostics.R:162

# test -------------------------------------------------------------------------
skip_if_no_torch()
torch::torch_set_num_threads(1L)
set.seed(1302)
N <- 80L
J <- 6L
g <- expand.grid(p = seq_len(N), i = seq_len(J))
th <- rnorm(N, 0, 1.0)
b_true <- seq(-1.2, 1.2, length.out = J)
y <- rbinom(nrow(g), 1L, plogis(th[g$p] - b_true[g$i]))
dat <- list(y = y, p = g$p, i = g$i, N = N, J = J)
m_rasch <- jaba({
    b ~ normal(0, 3, dim = J)
    sig ~ pc_sd(2, 0.01)
    theta ~ normal(0, sig, dim = N) |> integrate(points = 11)
    y ~ bernoulli(logit = theta[p] - b[i])
  })
fit_ml <- jaba_fit(m_rasch, dat, method = "ml")
fit_gva <- jaba_fit(m_rasch, dat, method = "gva", points = 11L)
expect_equal(fit_gva$variational$n_samples, 11L)
expect_true(is.matrix(vcov(fit_ml)))
dr <- torch_draws(fit_ml, S = 80L, seed = 42L)
expect_equal(dim(dr), c(80L, length(fit_ml$par)))
expect_true(all(is.finite(dr)))
if (requireNamespace("coda", quietly = TRUE)) {
    mc <- torch_draws(fit_ml, S = 50L, seed = 42L, format = "mcmc")
    expect_s3_class(mc, "mcmc")
  }
if (requireNamespace("posterior", quietly = TRUE)) {
    dm <- torch_draws(fit_ml, S = 50L, seed = 42L, format = "draws_matrix")
    expect_true(inherits(dm, "draws_matrix"))
  }
ll_ml <- jaba_log_lik(fit_ml, S = 60L, seed = 42L)
expect_equal(dim(ll_ml), c(60L, N))
expect_true(all(is.finite(ll_ml)))
cpo_ml <- jaba_cpo(fit_ml, log_lik = ll_ml)
expect_s3_class(cpo_ml, "jaba_cpo")
expect_equal(length(cpo_ml$cpo), N)
expect_true(is.finite(cpo_ml$lpml))
expect_true(all(cpo_ml$failure >= 0 & cpo_ml$failure <= 1))
ll_gva <- jaba_log_lik(fit_gva, S = 40L, seed = 42L)
expect_equal(dim(ll_gva), c(40L, N))
expect_true(all(is.finite(ll_gva)))
expect_gt(cor(colMeans(ll_gva), colMeans(ll_ml)), 0.995)
expect_lt(max(abs(colMeans(ll_gva) - colMeans(ll_ml))), 0.12)
