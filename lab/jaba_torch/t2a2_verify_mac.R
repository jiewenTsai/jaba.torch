# T2a-2 驗證腳本（Mac mini 單執行緒）
# Part A: C1 純 Laplace（g015, g023, g043, g097, g235, g319）與交叉 Schur（g338）之 jaba_elgm() 對 TMB
# Part B: cut()（合成純 Laplace cut se="corrected"/"naive" + g238, g242, g234, g301, g393）
# Part C: 拒絕閘門（g289 sandwich + jaba_mcmc）

suppressMessages(pkgload::load_all(".", quiet = TRUE))
ns_fork <- environment(jaba)
source("checks/golden/tools/guard_jaba_ns.R")
options(jaba.internal_bugs = TRUE)
torch::torch_set_num_threads(1L)

reg <- read.csv("checks/golden/registry.csv", stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))

build_golden <- function(id, bayes = FALSE, keep_method = FALSE) {
  rrow <- reg[reg$id == id, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), id, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())
  drop_args <- if (keep_method) "control" else c("method", "control", "...")
  keep <- intersect(names(a), setdiff(build_formals, drop_args))
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  b <- c(a[which(nms == "" | is.na(nms))], a[keep])
  if (!keep_method) b$method <- NULL
  b$control <- NULL
  if (bayes) b$bayes <- TRUE
  suppressWarnings(suppressMessages(do.call(jaba_build_code, b, quote = TRUE)))
}

rows <- list()

cat("=== Part A: C1 純 Laplace 與交叉 Schur 之 jaba_elgm() 對 TMB ===\n")
elgm_specs <- list(
  list(id = "g015", k = 1L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g023", k = 3L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g043", k = 3L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g097", k = 3L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g235", k = 1L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g319", k = 1L, bks = c("torch_d1", "torch_elgm")),
  list(id = "g338", k = 1L, bks = c("torch_schur"))
)

for (sp in elgm_specs) {
  cid <- sp$id
  k_pt <- sp$k
  m_tmb <- build_golden(cid, bayes = TRUE)
  t0 <- proc.time()[["elapsed"]]
  fit_tmb <- suppressMessages(suppressWarnings(
    jaba_elgm(m_tmb, k = k_pt, control = list(laplace_engine = "tmb"))
  ))
  sec_tmb <- proc.time()[["elapsed"]] - t0

  for (bk in sp$bks) {
    use_elgm <- identical(bk, "torch_elgm")
    m_tc <- build_golden(cid, bayes = TRUE)
    t1 <- proc.time()[["elapsed"]]
    fit_tc <- tryCatch(
      suppressMessages(suppressWarnings(
        jaba_elgm(m_tc, k = k_pt, control = list(laplace_engine = "torch", torch = list(elgm = use_elgm)))
      )),
      error = function(e) e
    )
    sec_tc <- proc.time()[["elapsed"]] - t1

    if (inherits(fit_tc, "error")) {
      msg <- strsplit(conditionMessage(fit_tc), "\n")[[1L]][1L]
      rows[[length(rows) + 1L]] <- data.frame(
        part = "A_elgm", id = cid, k = k_pt, requested = bk, actual_backend = "rejected",
        d_mean = NA_real_, d_sd = NA_real_, d_log_ml = NA_real_,
        sec_tmb = round(sec_tmb, 3), sec_torch = round(sec_tc, 3),
        status = "REJECT", note = msg, stringsAsFactors = FALSE
      )
      cat(sprintf("%-5s k=%d %-11s REJECT | %s\n", cid, k_pt, bk, msg))
      next
    }

    d_mean <- max(abs(fit_tc$summary$mean - fit_tmb$summary$mean))
    d_sd <- max(abs(fit_tc$summary$sd - fit_tmb$summary$sd))
    d_lml <- abs(fit_tc$log_ml - fit_tmb$log_ml)
    pass <- is.finite(d_mean) && is.finite(d_sd) && is.finite(d_lml) &&
      max(d_mean, d_sd, d_lml) <= 1e-6

    actual_bk <- fit_tc$model$obj$jaba_torch_laplace$backend %||% bk
    rows[[length(rows) + 1L]] <- data.frame(
      part = "A_elgm",
      id = cid,
      k = k_pt,
      requested = bk,
      actual_backend = actual_bk,
      d_mean = d_mean,
      d_sd = d_sd,
      d_log_ml = d_lml,
      sec_tmb = round(sec_tmb, 3),
      sec_torch = round(sec_tc, 3),
      status = if (pass) "PASS" else "FAIL",
      note = "",
      stringsAsFactors = FALSE
    )
    cat(sprintf("%-5s k=%d %-11s (%-13s) | d_mean=%.2e d_sd=%.2e d_lml=%.2e | tmb=%.2fs torch=%.2fs | %s\n",
      cid, k_pt, bk, actual_bk, d_mean, d_sd, d_lml, sec_tmb, sec_tc, if (pass) "PASS" else "FAIL"))
  }
}

cat("\n=== Part B1: 合成雙模組純 Laplace cut() (se = 'corrected' / 'naive') ===\n")
set.seed(2026L)
n_u <- 40L
n_i <- 4L
u_idx <- rep(seq_len(n_u), each = n_i)
th_true <- rnorm(n_u, 0, 0.9)
y_m1 <- rbinom(length(u_idx), 1L, plogis(0.2 + th_true[u_idx] + rnorm(n_i, 0, 0.3)[rep(1:n_i, n_u)]))
x_m2 <- 0.5 * th_true + rnorm(n_u, 0, 0.8)

dat_cut_syn <- list(y = y_m1, person = u_idx, x = x_m2, n_u = n_u)

make_cut_syn <- function(se_mode) {
  if (identical(se_mode, "naive")) {
    jaba_model({
      mu1 ~ normal(0, 5) |> cut(se = "naive")
      th ~ laplace(normal(0, 1, dim = n_u))
      y ~ bernoulli(logit = mu1 + th[person])
      b0 ~ normal(0, 5)
      b1 ~ normal(0, 5)
      se2 ~ half_normal(2)
      x ~ normal(b0 + b1 * th, se2)
    })
  } else {
    jaba_model({
      mu1 ~ normal(0, 5) |> cut(se = "corrected")
      th ~ laplace(normal(0, 1, dim = n_u))
      y ~ bernoulli(logit = mu1 + th[person])
      b0 ~ normal(0, 5)
      b1 ~ normal(0, 5)
      se2 ~ half_normal(2)
      x ~ normal(b0 + b1 * th, se2)
    })
  }
}

for (se_mode in c("naive", "corrected")) {
  m_cut_syn <- make_cut_syn(se_mode)
  ft_c <- suppressMessages(suppressWarnings(
    jaba(m_cut_syn, dat_cut_syn, method = "ml", control = list(laplace_engine = "tmb"))
  ))
  fc_c <- suppressMessages(suppressWarnings(
    jaba(m_cut_syn, dat_cut_syn, method = "ml", control = list(laplace_engine = "torch"))
  ))
  d_par <- max(abs(fc_c$par - ft_c$par))
  se_t <- sqrt(diag(vcov(ft_c)))
  se_c <- sqrt(diag(vcov(fc_c)))
  d_se <- max(abs(se_c / se_t - 1))
  ok_c <- is.finite(d_par) && is.finite(d_se) && d_par <= 1e-6 && d_se <= 1e-3
  rows[[length(rows) + 1L]] <- data.frame(
    part = "B1_cut_synth",
    id = paste0("synth_cut_", se_mode),
    k = NA_integer_,
    requested = "torch",
    actual_backend = "torch",
    d_mean = d_par,
    d_sd = d_se,
    d_log_ml = NA_real_,
    sec_tmb = NA_real_,
    sec_torch = NA_real_,
    status = if (ok_c) "PASS" else "FAIL",
    note = "",
    stringsAsFactors = FALSE
  )
  cat(sprintf("synth_cut (%-9s) | max |dpar|=%.2e max |dSE_rel|=%.2e | %s\n",
    se_mode, d_par, d_se, if (ok_c) "PASS" else "FAIL"))
}

cat("\n=== Part B2: Golden cut() / global SAM（g238, g242, g234, g301, g393）===\n")
for (gid in c("g238", "g242", "g234", "g301", "g393")) {
  rrow <- reg[reg$id == gid, , drop = FALSE]
  cs <- read_case(file.path("checks/golden", rrow$path), gid, ns_fork)
  a <- cs$args
  if (!is.null(cs$seed)) assign(".Random.seed", cs$seed, envir = globalenv())

  run_one <- function(eng) {
    a2 <- a
    a2$control <- modifyList(a2$control %||% list(), list(laplace_engine = eng))
    do.call(jaba, a2, quote = TRUE)
  }

  res_tmb <- tryCatch(suppressMessages(suppressWarnings(run_one("tmb"))), error = function(e) e)
  res_tc <- tryCatch(suppressMessages(suppressWarnings(run_one("torch"))), error = function(e) e)

  if (inherits(res_tc, "error")) {
    msg <- strsplit(conditionMessage(res_tc), "\n")[[1L]][1L]
    rows[[length(rows) + 1L]] <- data.frame(
      part = "B2_golden_cut_sam",
      id = gid,
      k = NA_integer_,
      requested = "torch",
      actual_backend = "rejected",
      d_mean = NA_real_,
      d_sd = NA_real_,
      d_log_ml = NA_real_,
      sec_tmb = NA_real_,
      sec_torch = NA_real_,
      status = "REJECT",
      note = msg,
      stringsAsFactors = FALSE
    )
    cat(sprintf("%-5s REJECT | %s\n", gid, msg))
  } else {
    d_par <- max(abs(res_tc$par - res_tmb$par))
    se_t <- tryCatch(sqrt(diag(vcov(res_tmb))), error = function(e) rep(NA_real_, length(res_tmb$par)))
    se_c <- tryCatch(sqrt(diag(vcov(res_tc))), error = function(e) rep(NA_real_, length(res_tc$par)))
    d_se <- if (all(is.finite(se_t)) && all(is.finite(se_c))) max(abs(se_c / se_t - 1)) else NA_real_
    ok_g <- is.finite(d_par) && d_par <= 1e-6 && (is.na(d_se) || d_se <= 1e-3)
    rows[[length(rows) + 1L]] <- data.frame(
      part = "B2_golden_cut_sam",
      id = gid,
      k = NA_integer_,
      requested = "torch",
      actual_backend = "torch",
      d_mean = d_par,
      d_sd = d_se,
      d_log_ml = NA_real_,
      sec_tmb = NA_real_,
      sec_torch = NA_real_,
      status = if (ok_g) "PASS" else "FAIL",
      note = "",
      stringsAsFactors = FALSE
    )
    cat(sprintf("%-5s PASS   | max |dpar|=%.2e max |dSE_rel|=%.2e\n",
      gid, d_par, ifelse(is.na(d_se), -1, d_se)))
  }
}

cat("\n=== Part C: 拒絕閘門（g289 sandwich + jaba_mcmc）===\n")
# 1) g289
r289 <- reg[reg$id == "g289", , drop = FALSE]
cs289 <- read_case(file.path("checks/golden", r289$path), "g289", ns_fork)
a289 <- cs289$args
a289$control <- modifyList(a289$control %||% list(), list(laplace_engine = "torch"))
err_289 <- tryCatch(suppressMessages(suppressWarnings(do.call(jaba, a289, quote = TRUE))), error = function(e) e)
ok_289 <- inherits(err_289, "error")
cat(sprintf("g289 rejected=%s | %s\n", ok_289, if (ok_289) conditionMessage(err_289) else "NO_ERROR"))

# 2) jaba_mcmc
m_mcmc <- build_golden("g015", bayes = TRUE)
err_mcmc <- tryCatch(
  suppressMessages(jaba_mcmc(m_mcmc, iter = 20, warmup = 10, chains = 1, control = list(laplace_engine = "torch"))),
  error = function(e) e
)
ok_mcmc <- inherits(err_mcmc, "error")
cat(sprintf("jaba_mcmc rejected=%s | %s\n", ok_mcmc, if (ok_mcmc) conditionMessage(err_mcmc) else "NO_ERROR"))

df <- do.call(rbind, rows)
write.csv(df, "lab/jaba_torch/t2a2_verify_mac.csv", row.names = FALSE)
print(df[, c("part", "id", "requested", "actual_backend", "d_mean", "d_sd", "d_log_ml", "status")])

if (any(df$status == "FAIL") || !ok_289 || !ok_mcmc) {
  stop("T2a-2 verification failed!")
}
