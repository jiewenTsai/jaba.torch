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


p_hat <- c(0.01101, 0.28265, -1.02365, 0.02304, 0.66002, 0.36236)
model <- model_or_build(tppcm_random, dat, list(), "dbg", bayes = FALSE)
names(p_hat) <- names(model$obj$par)
model$laplace_engine <- "louis"
model$sr_units <- sr_unit_info(model)
model$quad_tape <- quad_tape_choice(model, 10)$tape
o10 <- adaptive_obj(model, p_hat, 10)
ee <- environment(o10$fn)
print(ls(ee))
print(sapply(c("tp_l", "tp_j", "tp_h", "tp_o", "tp_og", "tp_oh", "tp_ot", "tp_wh", "gt", "le", "n_tp", "n_cc", "n_x", "n_xl"),
  exists, envir = ee, inherits = FALSE))
