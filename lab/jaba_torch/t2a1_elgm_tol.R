# t2a1_elgm_trace.R 的複本（原檔在跑，不改），另外讀環境變數 JT_INNER_TOL 設 options(jaba.torch_inner_tol)。
# 原說明：t2a1_elgm.R 的複本：另外存每次內層求解的 itrace（含浮點極限停止的旗標與當時的 |g|）。
# T2a-1（TD12）：TPPCM 400 × 10 的 ELGM（d = 6，product k = 3，729 點），Laplace 層用 torch 或 RTMB louis。
# 模式與資料同研究組 prepG/elgm_ref.R 的 tppcm(400, 10)；set.seed(11) 後 jaba_elgm()。
# 用法：JABA_SRC=<jaba.torch 根目錄> bash run.sh t2a1_elgm.R <torch|louis> <cores> <tag> [is]
#   is：加 control$laplace_is = 400（E3，預期 torch 報錯）
args <- commandArgs(trailingOnly = TRUE)
arm <- args[1]
cores <- as.integer(args[2])
tag <- args[3]
use_is <- length(args) >= 4 && args[4] == "is"
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
cat("namespace:", environmentName(environment(jaba)), " commit:",
  system2("git", c("-C", Sys.getenv("JABA_SRC"), "rev-parse", "--short", "HEAD"), stdout = TRUE), "\n")
status_kb <- function(key) as.numeric(gsub("[^0-9]", "", grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)))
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
ctrl <- if (arm == "torch") list(laplace_engine = "torch", torch = list(chunks = 4, threads = 1)) else
  list(laplace_engine = "louis")
if (use_is) ctrl$laplace_is <- 400
options(jaba.torch_trace = TRUE)
options(jaba.torch_inner_tol = as.numeric(Sys.getenv("JT_INNER_TOL", "1e-8")))
cat("inner_tol:", getOption("jaba.torch_inner_tol"), "\n")
t0 <- proc.time()[["elapsed"]]
model <- tppcm(400, 10)
res <- list(tag = tag, arm = arm, cores = cores, use_is = use_is, sec_build = proc.time()[["elapsed"]] - t0,
  rss_build_gb = status_kb("VmRSS") / 1e6)
warns <- character()
set.seed(11)
t1 <- proc.time()[["elapsed"]]
f <- tryCatch(withCallingHandlers(jaba_elgm(model, control = ctrl, cores = cores), warning = function(w) {
  warns <<- c(warns, conditionMessage(w))
  invokeRestart("muffleWarning")
}), error = function(e) e)
res$sec_elgm <- proc.time()[["elapsed"]] - t1
res$peak_gb <- status_kb("VmHWM") / 1e6
res$warnings <- warns
if (inherits(f, "error")) {
  res$error <- conditionMessage(f)
} else {
  res$log_ml <- f$log_ml
  res$summary <- f$summary
  res$mode <- f$mode
  res$convergence <- f$convergence
  res$checks <- f$checks
  res$is_louis <- is_louis(f$model$obj)
  res$backend <- f$model$obj$jaba_louis$backend %||% "jaba louis"
}
if (length(torch_state$stats) > 0) {
  res$torch <- do.call(rbind, lapply(torch_state$stats, \(st) {
    steps <- if (!is.null(st$itrace)) st$itrace[, "steps"] else NA
    data.frame(n_fn = st$n_fn, n_gr = st$n_gr, n_inner = st$n_inner, n_newton = st$n_newton, n_hess = st$n_hess,
      n_stall_stop = st$n_stall_stop, max_steps = max(steps), n_over50 = sum(steps > 50), sec_fn = st$sec_fn,
      sec_gr = st$sec_gr)
  }))
}
res$itrace <- lapply(torch_state$stats, \(st) st$itrace)
saveRDS(res, sprintf("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/t2a1_%s.rds", tag))
cat(sprintf("%s: arm %s cores %d  log_ml %s  elgm %.1f s  peak %.2f GB  %s\n", tag, arm, cores,
  format(res$log_ml %||% NA, digits = 16), res$sec_elgm, res$peak_gb, res$error %||% ""))
if (length(warns) > 0) cat("warnings:", unique(warns), sep = "\n  ")
if (!is.null(res$torch)) {
  tt <- colSums(res$torch[, c("n_inner", "n_newton", "n_hess", "n_stall_stop", "n_over50")])
  cat(sprintf("torch objects %d: solves %d, Newton steps %d (mean %.2f), Hessians %d, floor stops %d, max steps %d, > 50 steps %d\n",
    nrow(res$torch), tt[["n_inner"]], tt[["n_newton"]], tt[["n_newton"]] / tt[["n_inner"]], tt[["n_hess"]],
    tt[["n_stall_stop"]], max(res$torch$max_steps), tt[["n_over50"]]))
}
