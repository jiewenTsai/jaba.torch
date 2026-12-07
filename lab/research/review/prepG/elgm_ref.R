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
builders <- list(
  eight = \() bench_eight()$model,
  glmm = \() bench_glmm()$model,
  twopl3000 = \() bench_2pl()$model,
  tppcm400 = \() tppcm(400, 10),
  tppcm400_louis = \() tppcm(400, 10),
  g189 = \() golden_model("g189"),
  g393 = \() golden_model("g393"),
  g400 = \() golden_model("g400"),
  g025 = \() golden_model("g025")
)
ctrl <- list(tppcm400_louis = list(laplace_engine = "louis"))
wd_snap <- c("eight")
for (cs in strsplit(commandArgs(TRUE)[1], ",")[[1]]) {
  t0 <- proc.time()[["elapsed"]]
  here <- getwd()
  if (cs %in% wd_snap) setwd(snap)
  model <- tryCatch(builders[[cs]](), error = function(e) e)
  setwd(here)
  sec_build <- proc.time()[["elapsed"]] - t0
  res <- list(case = cs, sec_build = sec_build)
  if (inherits(model, "error")) {
    res$error <- paste("build:", conditionMessage(model))
  } else {
    set.seed(11)
    t1 <- proc.time()[["elapsed"]]
    f <- tryCatch(suppressWarnings(jaba_elgm(model, control = ctrl[[cs]] %||% list())), error = function(e) e)
    res$sec_elgm <- proc.time()[["elapsed"]] - t1
    if (inherits(f, "error")) {
      res$error <- conditionMessage(f)
    } else {
      res$method <- f$method
      res$log_ml <- f$log_ml
      res$mode <- f$mode
      res$summary <- f$summary
      res$convergence <- f$convergence
      res$sec_reported <- f$sec
      res$laplace_engine <- f$model$obj$jaba_louis$engine %||% (if (isTRUE(f$model$obj$jaba_laplace)) "laplace" else NA)
      res$checks_log_ml <- tryCatch(f$checks$log_ml_is %||% f$checks$log_ml, error = function(e) NA)
      res$checks_names <- names(f$checks)
    }
  }
  saveRDS(res, file.path("elgm_ref", paste0(cs, ".rds")))
  cat(sprintf("%s: %s  log_ml %s  build %.1f s  elgm %.1f s  %s\n", cs, res$method %||% "-", format(res$log_ml %||% NA, digits = 12),
    sec_build, res$sec_elgm %||% NA, res$error %||% ""))
}
