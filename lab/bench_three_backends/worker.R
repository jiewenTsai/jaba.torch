#!/usr/bin/env Rscript
# Isolated single-backend benchmark worker (invoked by run_bench.R)
args <- commandArgs(trailingOnly = TRUE)
data_rds <- args[1]
model_id <- args[2]
backend  <- args[3]
out_rds  <- args[4]

dat <- readRDS(data_rds)

# 共用 jaba.ir 語法（四個後端吃完全同一份模式定義）
make_model <- function(id) {
  if (id == "ri_rasch") {
    jaba.ir::jaba_model({
      mu_b ~ normal(0, 5)
      sd_b ~ gamma(2, 2)
      b ~ normal(mu_b, sd_b, dim = J) |> laplace()
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
      y ~ bernoulli(logit = theta[p] - b[i])
    })
  } else if (id == "ri_tppcm") {
    jaba.ir::jaba_model({
      mu_a ~ normal(0, 1)
      sigma_a ~ uniform(0, 5)
      mu_b ~ normal(0, 3)
      sigma_b ~ uniform(0, 5)
      la ~ normal(mu_a, sigma_a, dim = c(J, H)) |> laplace()
      b ~ normal(mu_b, sigma_b, dim = c(J, H)) |> laplace()
      theta ~ normal(0, 1, dim = N) |> quadrature(points = 7)
      y ~ partial_credit(theta[p], b[i, ], disc = exp(la[i, ]))
    })
  } else if (id == "ccrem") {
    jaba.ir::jaba_model({
      mu ~ normal(0, 5)
      sigma_p ~ half_normal(2)
      sigma_i ~ half_normal(2)
      u_p ~ normal(0, sigma_p, dim = P) |> laplace()
      u_i ~ normal(0, sigma_i, dim = I) |> laplace()
      y ~ bernoulli(logit = mu + u_p[person] + u_i[item])
    })
  } else {
    stop("Unknown model_id: ", id)
  }
}

m <- make_model(model_id)

res <- list(
  model = model_id,
  backend = backend,
  status = "error",
  ok = FALSE,
  nll = NA_real_,
  par = numeric(),
  wall_sec = NA_real_,
  warm_sec = NA_real_,
  convergence = NA_integer_,
  error = ""
)

tryCatch({
  if (backend == "jaba_torch") {
    suppressPackageStartupMessages(library(jaba.torch))
    t0 <- proc.time()[["elapsed"]]
    fit <- jaba_fit(m, dat, method = "ml")
    t1 <- proc.time()[["elapsed"]]
    res$ok <- TRUE
    res$status <- "ok"
    res$nll <- -as.numeric(logLik(fit))
    res$par <- coef(fit)
    res$wall_sec <- t1 - t0
    res$convergence <- if (length(fit$opt$convergence) == 1L) as.integer(fit$opt$convergence) else 0L
  } else if (backend %in% c("rtmb_tmb", "rtmb_louis", "rtmb_anvl")) {
    suppressPackageStartupMessages(library(jaba))
    ctrl <- switch(backend,
      rtmb_tmb   = list(laplace_engine = "tmb"),
      rtmb_louis = list(laplace_engine = "louis"),
      rtmb_anvl  = list(backend = "anvl")
    )
    t0 <- proc.time()[["elapsed"]]
    md <- jaba(m, data = dat, bayes = FALSE)
    fit <- suppressMessages(jaba_ml(md, control = ctrl))
    t1 <- proc.time()[["elapsed"]]
    res$ok <- TRUE
    res$status <- "ok"
    res$nll <- as.numeric(fit$nll)
    res$par <- coef(fit)
    res$wall_sec <- t1 - t0
    conv_val <- if (!is.null(fit$convergence)) fit$convergence else if (!is.null(fit$opt$convergence)) fit$opt$convergence else 0L
    res$convergence <- if (length(conv_val) == 1L) as.integer(conv_val) else 0L
    if (backend == "rtmb_anvl") {
      t2 <- proc.time()[["elapsed"]]
      fit2 <- suppressMessages(jaba_ml(md, control = ctrl))
      t3 <- proc.time()[["elapsed"]]
      res$warm_sec <- t3 - t2
    }
  } else {
    stop("Unknown backend: ", backend)
  }
}, error = function(e) {
  msg <- conditionMessage(e)
  res$error <<- msg
  res$status <<- if (grepl("not covered|cannot be used|not supported|unsupported|no Laplace layer|not implemented", msg, ignore.case = TRUE)) {
    "unsupported"
  } else {
    "error"
  }
})

saveRDS(res, out_rds)
