# 任務 2 cut(from =) 的驗證（eng_U1_cut_from.md §3 的 P2–P8；P1 另外跑 golden 與測試）。
# 用法：bash run.sh u1_from_check.R <out.rds> [parts]（JABA_SRC：分叉版）。parts 預設 "ml,split,bayes,sandwich,errors,print"
args <- commandArgs(trailingOnly = TRUE)
out_rds <- args[1]
parts <- strsplit(if (length(args) >= 2) args[2] else "ml,split,bayes,sandwich,errors,print", ",")[[1]]
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
# 資料同 lab/research/review/taskU/u1_cut_feedback.R
set.seed(7)
j_op <- 5
n_cal <- 300
n_pil <- 300
n <- n_cal + n_pil
a0 <- exp(rnorm(j_op, 0, 0.25))
d0 <- rnorm(j_op)
th <- rnorm(n)
grid_op <- expand.grid(person = seq_len(n), item = seq_len(j_op))
y_op <- rbinom(nrow(grid_op), 1, plogis(a0[grid_op$item] * th[grid_op$person] + d0[grid_op$item]))
pp <- n_cal + seq_len(n_pil)
y_pi <- rbinom(n_pil, 1, plogis(1.5 * th[pp] - 1))
cohort <- ifelse(grid_op$person <= n_cal, 1, 2)
dat_all <- list(y_op = y_op, person = grid_op$person, item = grid_op$item, y_pi = y_pi, pp = pp, n = n, j_op = j_op,
  cohort = cohort)
keep <- cohort == 1
dat_split <- list(y_cal = y_op[keep], person_c = grid_op$person[keep], item_c = grid_op$item[keep],
  y_pil = y_op[!keep], person_p = grid_op$person[!keep], item_p = grid_op$item[!keep], y_pi = y_pi, pp = pp, n = n,
  j_op = j_op)
dat_cal <- list(y_op = y_op[keep], person = grid_op$person[keep], item = grid_op$item[keep], n = n_cal, j_op = j_op)
mk_from <- function(se) {
  e <- substitute({
    a ~ lognormal(0, 1, dim = j_op) |> cut(se = SE, from = y_op[cohort == 1])
    d ~ normal(0, 3, dim = j_op) |> cut()
    aj ~ lognormal(0, 1)
    dj ~ normal(0, 3)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
    y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
  }, list(SE = se))
  structure(list(expr = e, env = globalenv()), class = "jaba_dsl")
}
m_nofrom <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op) |> cut(se = "corrected")
  d ~ normal(0, 3, dim = j_op) |> cut(se = "corrected")
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
m_split <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op) |> cut(se = "corrected", from = y_cal)
  d ~ normal(0, 3, dim = j_op) |> cut(se = "corrected")
  aj ~ lognormal(0, 1)
  dj ~ normal(0, 3)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_cal ~ bernoulli(logit = a[item_c] * theta[person_c] + d[item_c])
  y_pil ~ bernoulli(logit = a[item_p] * theta[person_p] + d[item_p])
  y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
})
m_2pl <- jaba_model({
  a ~ lognormal(0, 1, dim = j_op)
  d ~ normal(0, 3, dim = j_op)
  theta ~ normal(0, 1, dim = n) |> quadrature()
  y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
})
pick <- function(p) p[grepl("^(a|d)(\\[|$)", names(p))]
q <- function(x) suppressWarnings(suppressMessages(x))
gate <- function(f) mode_gate(f$opt$polish)
tm <- function(expr) {
  t0 <- proc.time()[["elapsed"]]
  v <- expr
  list(v = v, sec = proc.time()[["elapsed"]] - t0)
}
res <- list()
if ("ml" %in% parts) {
  f_from <- tm(q(jaba(mk_from("corrected"), data = dat_all, method = "ml")))
  f_cal <- tm(q(jaba(m_2pl, data = dat_cal, method = "ml")))
  f_no <- q(jaba(m_nofrom, data = dat_all, method = "ml"))
  s1 <- f_from$v$modular$stage1
  res$ml <- list(par_diff = max(abs(pick(s1$par) - pick(f_cal$v$par))), nll_diff = s1$nll - f_cal$v$nll,
    gate_from1 = gate(s1), gate_from2 = gate(f_from$v), gate_cal = gate(f_cal$v),
    nofrom_vs_cal = max(abs(pick(f_no$modular$stage1$par) - pick(f_cal$v$par))),
    sec_stage1 = s1$sec, sec_cal = f_cal$sec, sec_from_total = f_from$sec, fit = f_from$v)
  with(res$ml, cat(sprintf(paste0("P2 stage-1 par vs cal-only: max abs %.3g; nll diff %.3g; gate from s1 %s s2 %s cal %s; ",
    "without from vs cal-only %.3g\nP6 time: cut(from) total %.1f s, cal-only fit %.1f s\n"), par_diff, nll_diff,
    gate_from1, gate_from2, gate_cal, nofrom_vs_cal, sec_from_total, sec_cal)))
  cat("  stage-1 sec field:", format(s1$sec), "\n")
}
if ("split" %in% parts) {
  f_from <- res$ml$fit %||% q(jaba(mk_from("corrected"), data = dat_all, method = "ml"))
  f_sp <- q(jaba(m_split, data = dat_split, method = "ml"))
  se_a <- sqrt(diag(vcov(f_from)))
  se_b <- sqrt(diag(vcov(f_sp)))
  res$split <- list(s1 = max(abs(pick(f_from$modular$stage1$par) - pick(f_sp$modular$stage1$par))),
    s2 = max(abs(f_from$par - f_sp$par)), se = max(abs(se_a / se_b - 1)), se_from = se_a,
    se_naive = sqrt(diag(f_from$modular$cov_naive)))
  with(res$split, cat(sprintf("P3 one-line vs split variables: stage 1 %.3g, stage 2 %.3g, corrected SE rel %.3g\n",
    s1, s2, se)))
  cat("  corrected SE:", format(signif(res$split$se_from, 5)), " naive:", format(signif(res$split$se_naive, 5)), "\n")
}
if ("bayes" %in% parts) {
  m_b <- mk_from("naive")
  m_b$expr[[2]][[3]]$draws <- 4
  f_b <- q(jaba(m_b, data = dat_all, method = "bayes"))
  f_cb <- q(jaba(m_2pl, data = dat_cal, method = "bayes"))
  s_a <- f_b$modular$stage1$summary
  s_b <- f_cb$summary
  i <- match(s_b$par, s_a$par)
  res$bayes <- list(mean = max(abs(s_a$mean[i] - s_b$mean), na.rm = TRUE), sd = max(abs(s_a$sd[i] - s_b$sd), na.rm = TRUE),
    n_matched = sum(!is.na(i)), n_par = nrow(s_b))
  with(res$bayes, cat(sprintf("P4 cut bayes stage 1 vs cal-only ELGM: mean %.3g, sd %.3g (%d of %d parameters matched)\n",
    mean, sd, n_matched, n_par)))
}
if ("sandwich" %in% parts) {
  f_sw <- q(jaba(mk_from("sandwich"), data = dat_all, method = "ml"))
  sw <- f_sw$modular$sandwich
  # H21 from a joint model with pilot data only (calibration rows dropped): the calibration rows add nothing
  dat_pil <- dat_all
  dat_pil$y_op <- y_op[!keep]
  dat_pil$person <- grid_op$person[!keep]
  dat_pil$item <- grid_op$item[!keep]
  dat_pil$cohort <- cohort[!keep]
  cr <- f_sw$modular$cross_hessian
  rf <- f_sw$modular$refit
  cr_p <- cut_corrected_cov(rf$mods, f_sw$modular$stage1, f_sw, dat_pil, rf$start_of(rf$mods$joint), rf$run)
  se_sw <- sqrt(diag(sw$cov))
  se_cor <- sqrt(diag(f_sw$modular$cov_corrected))
  res$sandwich <- list(r_i = max(abs(sw$r_i)), h21 = max(abs(cr - cr_p$cross)), h21_max = max(abs(cr)),
    n_joint_rows = c(length(cr_p$joint$data$y_op %||% NA), length(rf$data$y_op)), ratio = se_sw / se_cor, n_unit = sw$n_unit)
  with(res$sandwich, cat(sprintf("P5 max |R_I| %.3g; H21 all rows vs pilot rows only %.3g (max |H21| %.3g); sandwich / corrected SE %s (%d units)\n",
    r_i, h21, h21_max, paste(sprintf("%.3f", ratio), collapse = " "), n_unit)))
}
if ("errors" %in% parts) {
  base <- quote({
    a ~ lognormal(0, 1, dim = j_op) |> cut(se = "naive", from = FROM)
    d ~ normal(0, 3, dim = j_op) |> cut()
    aj ~ lognormal(0, 1)
    dj ~ normal(0, 3)
    theta ~ normal(0, 1, dim = n) |> quadrature()
    y_op ~ bernoulli(logit = a[item] * theta[person] + d[item])
    y_pi ~ bernoulli(logit = aj * theta[pp] + dj)
  })
  with_from <- function(f, body = base) {
    structure(list(expr = do.call(substitute, list(body, list(FROM = f))), env = globalenv()), class = "jaba_dsl")
  }
  cases <- list(
    not_in_data = list(with_from(quote(y_zz)), dat_all),
    not_observed = list(with_from(quote(n)), dat_all),
    no_psi = list(with_from(quote(c(y_op, y_pi))), dat_all),
    psi_unused = list(local({
      b <- base
      b[[7]] <- quote(y_op ~ bernoulli(logit = a[item] * theta[person]))
      b[[8]] <- quote(y_pi ~ bernoulli(logit = aj * theta[pp] + d[1]))
      with_from(quote(y_op), b)
    }), dat_all),
    cond_not_logical = list(with_from(quote(y_op[cohort])), dat_all),
    cond_length = list(with_from(quote(y_op[pp > 400])), dat_all),
    cond_na = list(with_from(quote(y_op[ifelse(cohort == 1, NA, TRUE)])), dat_all),
    cond_all_false = list(with_from(quote(y_op[cohort == 3])), dat_all),
    two_from = list(local({
      b <- base
      b[[3]] <- quote(d ~ normal(0, 3, dim = j_op) |> cut(from = y_op))
      with_from(quote(y_op[cohort == 1]), b)
    }), dat_all),
    deterministic = list(local({
      b <- base
      b[[7]] <- quote(eta <- a[item] * theta[person] + d[item])
      b[[9]] <- quote(y_op ~ bernoulli(logit = eta))
      with_from(quote(y_op[cohort == 1]), b)
    }), dat_all),
    matrix_y = list(with_from(quote(y_op[cohort == 1])), local({
      d <- dat_all
      d$y_op <- matrix(y_op, ncol = 1)
      d
    })),
    bad_form = list(with_from(quote(y_op + 1)), dat_all))
  res$errors <- lapply(names(cases), \(k) {
    r <- tryCatch(q(jaba(cases[[k]][[1]], data = cases[[k]][[2]], method = "ml")), error = function(e) e)
    ok <- inherits(r, "error")
    cat(sprintf("P7 %-16s %s  %s\n", k, if (ok) "error" else "RETURNED A FIT", if (ok) conditionMessage(r) else ""))
    ok
  })
  names(res$errors) <- names(cases)
}
if ("print" %in% parts) {
  f_no <- q(jaba(m_nofrom, data = dat_all, method = "ml"))
  res$print_nofrom <- utils::capture.output(print(f_no))
  f_from <- tryCatch(res$ml$fit %||% q(jaba(mk_from("corrected"), data = dat_all, method = "ml")), error = function(e) NULL)
  if (!is.null(f_from)) {
    cat("P8 print of a fit with from:\n")
    print(f_from)
  }
}
res$ml$fit <- NULL
saveRDS(res, out_rds)
