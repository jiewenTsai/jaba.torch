# second / third model for S2. M2 = "2pl" (random items, 2 per item) or "grm" (random log_a, fixed cuts)
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
m2_kind <- Sys.getenv("M2", "2pl")
set.seed(2027)
if (m2_kind == "2pl") {
  n_person <- 500
  n_item <- 20
  log_a0 <- rnorm(n_item, 0, 0.3)
  b0 <- rnorm(n_item, 0, 1)
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  y <- rbinom(length(person), 1, plogis(exp(log_a0[item]) * (theta0[person] - b0[item])))
  dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
  model_def <- jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = n_item) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = n_item) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ bernoulli(logit = exp(log_a[item]) * (theta[person] - b[item]))
  })
  p_true <- c(mu_a = 0, sigma_a = 0.3, mu_b = 0, sigma_b = 1)
} else {
  n_person <- 500
  n_item <- 8
  n_cut <- 3
  log_a0 <- rnorm(n_item, 0, 0.3)
  cut0 <- t(apply(matrix(rnorm(n_item * n_cut, rep(c(-1, 0, 1), each = n_item), 0.3), n_item, n_cut), 1, sort))
  theta0 <- rnorm(n_person)
  person <- rep(seq_len(n_person), times = n_item)
  item <- rep(seq_len(n_item), each = n_person)
  eta <- exp(log_a0[item]) * theta0[person]
  y <- 1L + rowSums(matrix(runif(length(eta) * n_cut), length(eta), n_cut) > 1 / (1 + exp(-(cut0[item, ] - eta))))
  dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
  model_def <- jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    cut ~ normal(0, 3, dim = c(n_item, 3))
    log_a ~ normal(mu_a, sigma_a, dim = n_item) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ ordered_logistic(exp(log_a[item]) * theta[person], cut[item, ])
  })
  p_true <- c(mu_a = 0, sigma_a = 0.3, as.vector(cut0))
}
