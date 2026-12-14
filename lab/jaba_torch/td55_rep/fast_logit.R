suppressMessages(library(jaba.torch)); torch::torch_set_num_threads(2L)
set.seed(3); N <- 300L; J <- 8L; dim_of <- rep(1:2, each = 4L)
R_true <- matrix(c(1, .5, .5, 1), 2); th <- matrix(rnorm(N * 2), N) %*% chol(R_true)
a_t <- runif(J, 1, 2); b_t <- seq(-1, 1, length.out = J)
g <- expand.grid(person = seq_len(N), item = seq_len(J))
y <- rbinom(nrow(g), 1, plogis(a_t[g$item] * th[cbind(g$person, dim_of[g$item])] - b_t[g$item]))
dat <- list(y = y, person = g$person, item = g$item, dim_of = dim_of, N = N, J = J, K = 2L, zero = c(0, 0))
d1 <- as.numeric(dim_of[g$item] == 1); d2 <- 1 - d1; dat$d1 <- d1; dat$d2 <- d2
m <- if (Sys.getenv("VAR") == "mvn") jaba({
  R ~ lkj_corr(eta = 2, dim = K)
  a ~ pc_sd(2, 0.01, dim = J)
  b ~ normal(0, 3, dim = J)
  theta ~ multi_normal(zero, cov = R, dim = N) |> laplace()
  y ~ bernoulli(logit = a[item] * theta[person, dim_of[item]] - b[item])
}) else jaba({
  rc ~ beta(2, 2)
  a ~ pc_sd(2, 0.01, dim = J)
  b ~ normal(0, 3, dim = J)
  t1 ~ normal(0, 1, dim = N) |> laplace()
  t2 ~ normal(0, 1, dim = N) |> laplace()
  y ~ bernoulli(logit = a[item] * (d1 * t1[person] + d2 * ((2 * rc - 1) * t1[person] + sqrt(1 - (2 * rc - 1)^2) * t2[person])) - b[item])
})
out <- list()
for (bayes in c(FALSE, TRUE)) {
  o <- as_objective(m, dat, bayes = bayes)
  p <- o$par + seq(-0.05, 0.05, length.out = length(o$par))
  out[[paste0("obj_bayes", bayes)]] <- list(backend = o$env$backend %||% NA, fn = o$fn(p), gr = as.numeric(o$gr(p)))
}
for (meth in c("ml", "map")) {
  t0 <- proc.time()[3]; f <- m |> fit(dat, method = meth)
  out[[meth]] <- list(backend = f$backend, time = proc.time()[3] - t0, nll = f$nll, par = f$par, se = sqrt(diag(f$vcov)))
}
saveRDS(out, Sys.getenv("OUT")); for (n in names(out)) cat(n, out[[n]]$backend, if (!is.null(out[[n]]$time)) round(out[[n]]$time, 1), "\n")
