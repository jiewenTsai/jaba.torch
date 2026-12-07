# TD26：TPPCM 400 × 10 的 ELGM 參考值，用 jaba 5028497 快照（newton_polish）重新凍結。
# 模式、資料、種子同研究組 prepG/elgm_ref.R 的 tppcm400_louis（強制 louis，set.seed(11) 後 jaba_elgm()）。
# newton_polish() 換成記錄版（計算同 5028497 的 converge.R），記下補步前後的 Newton decrement。
# 用法：Rscript t1_elgm_ref.R <out.rds>（JABA_SRC 預設 checks/golden/jaba_5028497）
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
out_rds <- commandArgs(trailingOnly = TRUE)[1]
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
jaba_src <- Sys.getenv("JABA_SRC", file.path(root, "checks/golden/jaba_5028497"))
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
ns_jaba <- environment(jaba)
cat("namespace of jaba():", environmentName(ns_jaba), "from", jaba_src, "\n")
status_kb <- function(key) as.numeric(gsub("[^0-9]", "", grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)))
polish_log <- list()
newton_decrement <- get("newton_decrement", envir = ns_jaba)
polish_rec <- function(fn, gr, par, h, free = rep(TRUE, length(par))) {
  out <- list(par = par, objective = NA_real_, nu = NA_real_, moved = FALSE)
  g <- tryCatch(gr(par), error = function(e) NULL)
  if (is.null(g)) return(out)
  nu_old <- newton_decrement(g, h)
  out$nu <- nu_old
  step <- tryCatch(as.numeric(solve(h, g)), error = function(e) NULL)
  rec <- list(nu_before = nu_old, nu_after = nu_old, moved = FALSE, max_g_before = max(abs(g)), max_step = NA_real_)
  on.exit(polish_log[[length(polish_log) + 1]] <<- rec)
  if (!is.finite(nu_old) || is.null(step) || !all(is.finite(step))) return(out)
  rec$max_step <- max(abs(step))
  p_new <- par
  p_new[free] <- p_new[free] - step
  f_new <- tryCatch(as.numeric(fn(p_new)), error = function(e) NaN)
  g_new <- tryCatch(gr(p_new), error = function(e) NULL)
  if (!is.finite(f_new) || is.null(g_new)) return(out)
  nu_new <- newton_decrement(g_new, h)
  if (is.finite(nu_new) && nu_new < nu_old) {
    out$par <- p_new
    out$objective <- f_new
    out$nu <- nu_new
    out$moved <- TRUE
    rec$nu_after <- nu_new
    rec$moved <- TRUE
  }
  out
}
unlockBinding("newton_polish", ns_jaba)
assign("newton_polish", polish_rec, envir = ns_jaba)
lockBinding("newton_polish", ns_jaba)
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
model <- tppcm(400, 10)
set.seed(11)
t1 <- proc.time()[["elapsed"]]
f <- jaba_elgm(model, control = list(laplace_engine = "louis"))
res <- list(case = "tppcm400_louis", jaba_src = jaba_src, sec_elgm = proc.time()[["elapsed"]] - t1,
  peak_gb = status_kb("VmHWM") / 1e6, method = f$method, log_ml = f$log_ml, mode = f$mode, summary = f$summary,
  convergence = f$convergence, checks = f$checks, polish = do.call(rbind, lapply(polish_log, as.data.frame)))
saveRDS(res, out_rds)
cat(sprintf("log_ml %.15f  conv %s  decrement (checks) %.3g  elgm %.1f s  peak %.2f GB\n", res$log_ml, res$convergence,
  res$checks$newton_decrement %||% NA, res$sec_elgm, res$peak_gb))
print(res$polish)
