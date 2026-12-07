# TD30 V3：TPPCM 400 × 10 的 ELGM 參考值，用分叉版自己的引擎（V1：ML 一律補步；V2：補步後重算 Hessian）重新凍結。
# 模式、資料、種子同 t1_elgm_ref.R（研究組 prepG/elgm_ref.R 的 tppcm400_louis：強制 louis，set.seed(11) 後 jaba_elgm()）。
# 每一次補步都記（options(jaba.polish_trace = TRUE)，TD30 V4），眾數閘門用 mode_gate()（TD29）。
# 用法：Rscript v3_elgm_ref.R <out.rds>（JABA_SRC：分叉版某個 commit 的 worktree）
Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1", NOT_CRAN = "true")
out_rds <- commandArgs(trailingOnly = TRUE)[1]
jaba_src <- Sys.getenv("JABA_SRC")
suppressMessages(pkgload::load_all(jaba_src, quiet = TRUE))
ns_jaba <- environment(jaba)
cat("namespace of jaba():", environmentName(ns_jaba), "from", jaba_src, "\n")
options(jaba.polish_trace = TRUE)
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
model <- tppcm(400, 10)
set.seed(11)
t1 <- proc.time()[["elapsed"]]
f <- jaba_elgm(model, control = list(laplace_engine = "louis"))
calls <- get("polish_trace_take", envir = ns_jaba)()
res <- list(case = "tppcm400_louis", jaba_src = jaba_src, sec_elgm = proc.time()[["elapsed"]] - t1,
  peak_gb = status_kb("VmHWM") / 1e6, method = f$method, log_ml = f$log_ml, mode = f$mode, summary = f$summary,
  convergence = f$convergence, checks = f$checks, polish = f$polish, polish_calls = calls,
  gate = get("mode_gate", envir = ns_jaba)(f$polish))
saveRDS(res, out_rds)
cat(sprintf("log_ml %.15f  conv %s  gate %s  decrement (checks) %.3g  elgm %.1f s  peak %.2f GB\n", res$log_ml,
  res$convergence, res$gate, res$checks$newton_decrement %||% NA, res$sec_elgm, res$peak_gb))
cat("every polish (the first is the ML start inside freeze_adaptive, the last is the ELGM mode):\n")
print(calls)
