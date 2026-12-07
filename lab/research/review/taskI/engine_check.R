# 任務 G：T2a 的 RTMB 端 ELGM 參考值（jaba a5f2cd6 快照，單執行緒，核 6 計時、核 7 空著）
# 用法：Rscript elgm_ref.R <case,...>；每案存 elgm_ref/<case>.rds
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
snap <- file.path(root, "checks/golden/jaba_a5f2cd6")
old <- setwd(snap)
source("bench/elgm/common.R")
setwd(old)
reg <- utils::read.csv(file.path(root, "checks/golden/registry.csv"), stringsAsFactors = FALSE)
build_args <- function(a) {
  keep <- intersect(names(a), setdiff(names(formals(jaba)), c("method", "...")))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  unnamed <- which(nms == "" | is.na(nms))
  b <- c(a[unnamed], a[keep])
  b$bayes <- NULL
  b
}
golden_model <- function(id) {
  r <- reg[reg$id == id, ]
  case <- readRDS(file.path(root, "checks/golden", r$path))
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  a <- build_args(case$args)
  a$bayes <- TRUE
  suppressWarnings(suppressMessages(do.call(jaba, a, quote = TRUE)))
}
tppcm <- function(n_person, n_item) {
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
  m <- jaba_model({
    mu_a ~ normal(0, 1)
    sigma_a ~ half_normal(1)
    mu_b ~ normal(0, 3, dim = 3)
    sigma_b ~ half_normal(2)
    log_a ~ normal(mu_a, sigma_a, dim = c(n_item, 3)) |> laplace()
    b ~ normal(mu_b, sigma_b, dim = c(n_item, 3)) |> laplace()
    theta ~ normal(0, 1, dim = n_person) |> quadrature(points = 10)
    y ~ partial_credit(theta[person], b[item, ], disc = exp(log_a[item, ]))
  })
  jaba(m, data = dat, bayes = TRUE)
}

# 任務 I-1：TPPCM 400 × 10 的 ELGM 實際用哪個 Laplace 引擎（auto 與強制 louis）
ns <- asNamespace("jaba")
calls <- new.env()
calls$log <- character()
trace("louis_dispatch", where = ns, print = FALSE,
  exit = quote(calls$log <- c(calls$log, if (is.null(returnValue())) "NULL (TMB)" else "louis object")))
model <- tppcm(400, 10)
cat("sr_adaptive after build:", format(model$sr_adaptive), "\n")
cat("model$laplace_engine after build:", format(model$laplace_engine), "\n")
for (eng in c("auto", "louis")) {
  calls$log <- character()
  ctrl <- if (eng == "auto") list() else list(laplace_engine = "louis")
  fz <- ns$freeze_adaptive(model, NULL, ctrl)
  cat(sprintf("[%s] freeze_adaptive: is_louis(obj) = %s; class(obj$jaba_louis) = %s; laplace_engine = %s\n",
    eng, ns$is_louis(fz$model$obj), paste(class(fz$model$obj$jaba_louis), collapse = ","),
    format(fz$model$laplace_engine)))
  cat(sprintf("[%s] louis_dispatch calls: %d; returns: %s\n", eng, length(calls$log),
    paste(unique(calls$log), collapse = " | ")))
  if (ns$is_louis(fz$model$obj)) {
    cat(sprintf("[%s] jaba_louis elements: %s\n", eng, paste(names(fz$model$obj$jaba_louis), collapse = ", ")))
  }
  calls$log <- character()
  out <- suppressWarnings(jaba_elgm(model, k = 1, control = ctrl))
  cat(sprintf("[%s] jaba_elgm(k = 1): is_louis(out$model$obj) = %s; log_ml = %.9f; dispatch calls %d (%s)\n",
    eng, ns$is_louis(out$model$obj), out$log_ml, length(calls$log), paste(unique(calls$log), collapse = " | ")))
}
