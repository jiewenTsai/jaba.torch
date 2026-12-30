# The log joint density of the engine against jaba.graph::ir_logjoint(), which has its own table of densities and shares
# no code with the engine. The solver in logjoint_point.py evaluates the engine at one random point, so the way from the
# graph to the engine is tested as well.

test_that("the log joint density equals the reference for every kind of row", {
  skip_if_no_jaba_py()
  set.seed(20261230)
  N <- 12L
  J <- 4L
  n <- N * J
  base <- list(N = N, J = J, person = rep(1:N, J), item = rep(1:J, each = N), x = rnorm(N), z0 = c(0, 0))
  yes <- rbinom(n, 1, 0.5)
  ord <- sample(3L, n, TRUE)
  count <- rpois(n, 1)
  num <- rnorm(n)
  model <- jaba.graph::jaba_model
  models <- list(
    "2PL" = list(yes, "theta", model({
      a ~ lognormal(0, 0.5, dim = J)
      b ~ normal(0, 1.5, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ bernoulli(logit = a[item] * (theta[person] - b[item])) |> manifest()
    })),
    "3PL" = list(yes, "theta", model({
      a ~ lognormal(0, 0.5, dim = J)
      b ~ normal(0, 1.5, dim = J)
      g ~ beta(5, 17, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ bernoulli(g[item] + (1 - g[item]) * plogis(a[item] * (theta[person] - b[item]))) |> manifest()
    })),
    "probit" = list(yes, "theta", model({
      b ~ normal(0, 1, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ bernoulli(probit = theta[person] - b[item]) |> manifest()
    })),
    "graded response" = list(ord, "theta", model({
      a ~ lognormal(0, 0.5, dim = J)
      k ~ normal(0, 2, dim = c(J, 2)) |> ordered(axis = 2)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ ordered_logistic(a[item] * theta[person], k[item, ]) |> manifest()
    })),
    "partial credit" = list(ord, "theta", model({
      k ~ normal(0, 2, dim = c(J, 2))
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ partial_credit(theta[person], k[item, ]) |> manifest()
    })),
    "factor analysis" = list(num, "theta", model({
      l ~ normal(0, 2, dim = J)
      s ~ half_normal(1, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ normal(l[item] * theta[person], s[item]) |> manifest()
    })),
    "hierarchical prior" = list(yes, "theta", model({
      mu ~ normal(0, 2)
      tau ~ half_normal(1)
      b ~ normal(mu, tau, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
    })),
    "latent regression" = list(yes, "theta", model({
      b ~ normal(0, 1, dim = J)
      w ~ normal(0, 1)
      s ~ half_normal(1)
      theta ~ normal(w * x, s, dim = N) |> latent()
      y ~ bernoulli(logit = theta[person] - b[item]) |> manifest()
    })),
    "Poisson" = list(count, "theta", model({
      b ~ normal(0, 1, dim = J)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ poisson(log = theta[person] + b[item]) |> manifest()
    })),
    "negative binomial" = list(count, "theta", model({
      b ~ normal(0, 1, dim = J)
      r ~ gamma(2, 1)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ negative_binomial(log = theta[person] + b[item], phi = r) |> manifest()
    })),
    "Student t and exponential priors" = list(num, "theta", model({
      b ~ student_t(4, 0.5, 2, dim = J)
      s ~ exponential(1.5)
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ normal(theta[person] - b[item], s) |> manifest()
    })),
    "correlated factors" = list(yes, "th", model({
      R ~ lkj_corr(2, dim = 2)
      s ~ half_normal(1, dim = 2)
      b ~ normal(0, 1, dim = J)
      th ~ multi_normal(z0, sd = s, corr = R, dim = N) |> latent()
      y ~ bernoulli(logit = th[person, 1] + 0.5 * th[person, 2] - b[item]) |> manifest()
    })),
    "latent classes" = list(yes, "z", model({
      w ~ dirichlet(c(1, 2))
      p ~ beta(2, 2, dim = c(J, 2))
      z ~ categorical(w, dim = N) |> latent()
      y ~ bernoulli(p[item, z[person]]) |> manifest()
    }))
  )
  point <- register_torch_solver("logjoint_point", file = test_path("logjoint_point.py"), mode = "bayes", max_C = 8L)
  # One model for each prior, with arguments that are not the defaults
  priors <- alist(
    normal(0.5, 2), lognormal(0.3, 0.7), half_normal(2), student_t(4, 0.5, 2), exponential(1.5), gamma(2, 3), beta(2, 5),
    uniform(-1, 2)
  )
  for (p in priors) {
    p$dim <- quote(J)
    rows <- substitute({
      b ~ P
      theta ~ normal(0, 1, dim = N) |> latent()
      y ~ normal(theta[person] - b[item], 1) |> manifest()
    }, list(P = p))
    models[[paste("prior", deparse1(p))]] <- list(num, "theta", eval(call("model", rows)))
  }
  for (name in names(models)) {
    data <- c(base, list(y = models[[name]][[1]]))
    g <- jaba.graph::jaba_graph(models[[name]][[3]], data)
    if (name == "hierarchical prior") g <- jaba.graph::integrate_out(g, b)
    tr <- jaba.graph::dsl_translate(models[[name]][[3]], data)
    ir <- jaba.graph::ir_compile(tr$code, c(data, tr$constants))
    for (seed in 1:3) {
      f <- suppressMessages(jaba.graph::fit(g, point(seed = seed)))
      est <- f$estimate
      values <- c(split(unname(est), factor(sub("\\[.*", "", names(est)), unique(sub("\\[.*", "", names(est))))),
        stats::setNames(list(as.numeric(as.matrix(f$unit_scores$mean))), models[[name]][[2]]))
      scale <- 0
      if (name == "correlated factors") {
        # The reference has the density of cpc = (r + 1) / 2, the engine that of r
        values <- c(values[names(values) != "R"], list(R_cpc = (values$R[2] + 1) / 2))
        scale <- -log(2)
      }
      expect_equal(f$log_lik, jaba.graph::ir_logjoint(ir, values) + scale, tolerance = 1e-9, info = paste(name, seed))
    }
  }
})
