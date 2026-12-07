# 共用格點 + 相同列合併（options(jaba.louis_shared = Q)）：正確性與時間
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
n_person <- as.integer(Sys.getenv("NP", "400"))
n_item <- as.integer(Sys.getenv("NI", "10"))
mode_run <- Sys.getenv("MODE", "check")
set.seed(2026)
n_step <- 3
log_a0 <- matrix(rnorm(n_item * n_step, 0, 0.3), n_item, n_step)
b0 <- matrix(rnorm(n_item * n_step, rep(c(-1, 0, 1), each = n_item), 0.5), n_item, n_step)
theta0 <- rnorm(n_person)
person <- rep(seq_len(n_person), times = n_item)
item <- rep(seq_len(n_item), each = n_person)
y <- integer(length(person))
for (r in seq_along(y)) {
  eta <- exp(log_a0[item[r], ]) * (theta0[person[r]] - b0[item[r], ])
  logit <- c(0, cumsum(eta))
  y[r] <- sample.int(n_step + 1, 1, prob = exp(logit - max(logit)))
}
dat <- list(y = y, person = person, item = item, n_person = n_person, n_item = n_item)
tppcm_random <- jaba_model({
  mu_a ~ normal(0, 1)
  sigma_a ~ half_normal(1)
  mu_b ~ normal(0, 3, dim = 3)
  sigma_b ~ half_normal(2)
  log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
  b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
  theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
  y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
})
timed <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  value <- force(expr)
  list(value = value, sec = proc.time()[["elapsed"]] - t0)
}

