# T1b Part B: 大規模合成純 Laplace 完整 jaba_ml() 記憶體與時間基準（Mac mini 單執行緒）
# 獨立子行程 + /usr/bin/time -l 量測 peak RSS；比對 tmb vs torch_d1 vs torch_elgm
# 模式：sem (d=2), twopl (d=1), grm_k5 (d=1) 於 N=10000, 20000；另加 twopl N=50000

args <- commandArgs(trailingOnly = TRUE)

make_synth_case <- function(model_id, n) {
  set.seed(1L)
  J <- 6L
  th <- rnorm(n)
  g <- expand.grid(person = seq_len(n), item = seq_len(J))

  if (identical(model_id, "sem")) {
    lam <- c(1, 0.8, 0.9, 1, 0.7, 0.8)
    f1 <- c(1, 1, 1, 0, 0, 0)
    eta2 <- 0.4 * th + rnorm(n)
    y_sem <- lam[g$item] * (f1[g$item] * th[g$person] + (1 - f1[g$item]) * eta2[g$person]) +
      rnorm(nrow(g), 0, 0.6)
    dat <- list(y = y_sem, person = g$person, ind = g$item, f1 = f1, f2 = 1 - f1, n = n, n_ind = J)
    m <- jaba_model({
      nu ~ normal(0, 10, dim = n_ind)
      lambda ~ normal(0, 10, dim = n_ind)
      sigma ~ half_normal(10, dim = n_ind)
      beta ~ normal(0, 10)
      eta1 ~ normal(0, 1, dim = n) |> laplace()
      eta2 ~ normal(beta * eta1, 1, dim = n) |> laplace()
      y ~ normal(nu[ind] + lambda[ind] * (f1[ind] * eta1[person] + f2[ind] * eta2[person]), sigma[ind])
    })
    return(list(model = m, data = dat, inits = NULL))
  }

  if (identical(model_id, "twopl")) {
    a0 <- exp(rnorm(J, 0, 0.3))
    y_2pl <- rbinom(nrow(g), 1L, plogis(a0[g$item] * th[g$person] - rnorm(J)[g$item]))
    dat <- list(y = y_2pl, person = g$person, item = g$item, n = n, J = J)
    m <- jaba_model({
      a ~ normal(1, 1, dim = J)
      d ~ normal(0, 3, dim = J)
      theta ~ normal(0, 1, dim = n) |> laplace()
      y ~ bernoulli(logit = a[item] * theta[person] + d[item])
    })
    return(list(model = m, data = dat, inits = NULL))
  }

  if (identical(model_id, "grm_k5")) {
    K <- 5L
    ct <- t(apply(matrix(rnorm(J * (K - 1L)), J), 1L, sort))
    # 向量化產生避免 N=20000 120000 列 vapply 過慢
    eta_mat <- matrix(th[g$person], ncol = 1L)[, rep(1L, K - 1L)]
    cut_mat <- ct[g$item, , drop = FALSE]
    cdf_mat <- cbind(0, plogis(cut_mat - eta_mat), 1)
    u <- runif(nrow(g))
    y_grm <- rowSums(cdf_mat[, -ncol(cdf_mat), drop = FALSE] <= u)
    y_grm <- (K + 1L) - y_grm
    dat <- list(y = y_grm, person = g$person, item = g$item, n = n, J = J, K = K)
    m <- jaba_model({
      cut ~ normal(0, 3, dim = c(J, K - 1))
      theta ~ normal(0, 1, dim = n) |> laplace()
      y ~ ordered_logistic(theta[person], cut[item, ])
    })
    return(list(model = m, data = dat, inits = list(cut = ct)))
  }

  stop("Unknown model_id: ", model_id)
}

if (length(args) >= 5L && identical(args[1L], "--worker")) {
  model_id <- args[2L]
  n <- as.integer(args[3L])
  backend <- args[4L]
  rds_out <- args[5L]

  suppressMessages(pkgload::load_all(".", quiet = TRUE))
  torch::torch_set_num_threads(1L)

  rss0 <- as.numeric(ps::ps_memory_info()[["rss"]])
  spec <- make_synth_case(model_id, n)
  b <- suppressMessages(
    if (is.null(spec$inits)) jaba(spec$model, data = spec$data)
    else jaba(spec$model, data = spec$data, inits = spec$inits)
  )

  ctrl <- if (identical(backend, "tmb")) {
    list(laplace_engine = "tmb")
  } else if (identical(backend, "torch_d1")) {
    list(laplace_engine = "torch", torch = list(elgm = FALSE))
  } else if (identical(backend, "torch_elgm")) {
    list(laplace_engine = "torch", torch = list(elgm = TRUE))
  } else {
    stop("Unknown backend: ", backend)
  }

  t0 <- proc.time()[["elapsed"]]
  fit <- suppressMessages(suppressWarnings(jaba_ml(b, control = ctrl)))
  ml_wall_sec <- proc.time()[["elapsed"]] - t0

  se <- tryCatch(sqrt(diag(vcov(fit))), error = function(e) rep(NA_real_, length(fit$par)))

  # P-T1b-1: 收斂後於 fit$par + 1e-4 * i (i=1..5) 量測單點 fn + gr 中位數時間
  obj <- fit$model$obj
  p_hat <- fit$par
  invisible(obj$fn(p_hat))
  invisible(obj$gr(p_hat))
  eval_times <- vapply(1:5, function(i) {
    q <- p_hat + 1e-4 * i
    proc_t <- proc.time()[["elapsed"]]
    invisible(obj$fn(q))
    invisible(obj$gr(q))
    proc.time()[["elapsed"]] - proc_t
  }, numeric(1))
  med_eval_sec <- stats::median(eval_times)

  gc(FALSE)
  rss1 <- as.numeric(ps::ps_memory_info()[["rss"]])

  actual_bk <- if (!is.null(obj$jaba_torch_laplace$backend)) {
    obj$jaba_torch_laplace$backend
  } else if (!is.null(obj$torch_elgm)) {
    "torch_elgm"
  } else {
    "tmb"
  }
  n_chunk <- obj$jaba_torch_laplace$n_chunk %||% obj$torch_stats$n_chunk %||% NA_integer_
  conv_val <- fit$converged %||% identical(fit$convergence, 0L) %||% NA

  saveRDS(list(nll = fit$nll, par = fit$par, se = se), rds_out)

  cat(sprintf(
    "WORKER_RESULT|model=%s|n=%d|backend=%s|actual_backend=%s|n_chunk=%s|rss_before_mb=%.2f|rss_after_mb=%.2f|rss_delta_mb=%.2f|ml_wall_sec=%.3f|med_eval_sec=%.4f|nll=%.8f|converged=%s\n",
    model_id, n, backend, actual_bk, as.character(n_chunk)[1L],
    rss0 / (1024^2), rss1 / (1024^2), (rss1 - rss0) / (1024^2),
    ml_wall_sec, med_eval_sec, fit$nll, as.character(conv_val)[1L]
  ))
  quit(save = "no", status = 0L)
}

# Driver mode
jobs <- list(
  list(model = "sem", n = 10000L),
  list(model = "sem", n = 20000L),
  list(model = "twopl", n = 10000L),
  list(model = "twopl", n = 20000L),
  list(model = "grm_k5", n = 10000L),
  list(model = "grm_k5", n = 20000L),
  list(model = "twopl", n = 50000L)
)
backends <- c("tmb", "torch_d1", "torch_elgm")

parse_time_metric <- function(lines, pattern) {
  hit <- grep(pattern, lines, value = TRUE)
  if (length(hit) == 0L) return(NA_real_)
  val <- sub(paste0("^\\s*([0-9]+)\\s+", pattern, ".*$"), "\\1", hit[1L])
  suppressWarnings(as.numeric(val))
}

rows <- list()
log_lines <- character(0)
tmp_dir <- tempdir()

for (jb in jobs) {
  ref_rds <- NULL
  ref_res <- NULL
  for (bk in backends) {
    rds_path <- file.path(tmp_dir, sprintf("t1b_%s_%d_%s.rds", jb$model, jb$n, bk))
    cmd <- "/usr/bin/time"
    cmd_args <- c(
      "-l", "Rscript", "lab/jaba_torch/t1b_synth_mac.R",
      "--worker", jb$model, as.character(jb$n), bk, rds_path
    )
    out <- system2(cmd, args = cmd_args, stdout = TRUE, stderr = TRUE)
    log_lines <- c(log_lines, sprintf("=== %s N=%d [%s] ===", jb$model, jb$n, bk), out)

    wline <- grep("^WORKER_RESULT\\|", out, value = TRUE)
    if (length(wline) == 0L) {
      stop("Worker failed for ", jb$model, " N=", jb$n, " [", bk, "]:\n", paste(out, collapse = "\n"))
    }
    kv <- strsplit(sub("^WORKER_RESULT\\|", "", wline[1L]), "\\|")[[1L]]
    vals <- setNames(sub("^[^=]+=", "", kv), sub("=.*$", "", kv))

    max_rss_bytes <- parse_time_metric(out, "maximum resident set size")
    peak_fp_bytes <- parse_time_metric(out, "peak memory footprint")

    res_obj <- readRDS(rds_path)
    unlink(rds_path)

    if (identical(bk, "tmb")) {
      ref_res <- res_obj
      dnll <- 0
      dpar_se <- 0
      dse_rel <- 0
    } else {
      dnll <- abs(res_obj$nll - ref_res$nll)
      dpar_se <- max(abs(res_obj$par - ref_res$par) / pmax(ref_res$se, 1e-12))
      dse_rel <- max(abs(res_obj$se / ref_res$se - 1))
    }

    row_df <- data.frame(
      model = jb$model,
      n = jb$n,
      backend = bk,
      actual_backend = vals[["actual_backend"]],
      n_chunk = suppressWarnings(as.integer(vals[["n_chunk"]])),
      peak_rss_mb = round(max_rss_bytes / (1024^2), 2),
      peak_footprint_mb = round(peak_fp_bytes / (1024^2), 2),
      rss_delta_mb = as.numeric(vals[["rss_delta_mb"]]),
      ml_wall_sec = as.numeric(vals[["ml_wall_sec"]]),
      med_eval_sec = as.numeric(vals[["med_eval_sec"]]),
      dnll = dnll,
      max_dpar_se = dpar_se,
      max_dse_rel = dse_rel,
      converged = as.logical(vals[["converged"]]),
      stringsAsFactors = FALSE
    )
    rows[[length(rows) + 1L]] <- row_df
    cat(sprintf(
      "%-6s N=%-5d %-10s (%-13s) | rss=%.1fMB | ml=%.2fs eval=%.4fs | dnll=%.2e dpar/SE=%.2e dSE=%.2e\n",
      jb$model, jb$n, bk, vals[["actual_backend"]],
      row_df$peak_rss_mb, row_df$ml_wall_sec, row_df$med_eval_sec,
      dnll, dpar_se, dse_rel
    ))
  }
}

df <- do.call(rbind, rows)
df$peak_rss_ratio_vs_tmb <- NA_real_
df$eval_ratio_vs_tmb <- NA_real_
df$ml_ratio_vs_tmb <- NA_real_

for (jb in jobs) {
  idx <- df$model == jb$model & df$n == jb$n
  tmb_rss <- df$peak_rss_mb[idx & df$backend == "tmb"]
  tmb_ev <- df$med_eval_sec[idx & df$backend == "tmb"]
  tmb_ml <- df$ml_wall_sec[idx & df$backend == "tmb"]
  df$peak_rss_ratio_vs_tmb[idx] <- round(df$peak_rss_mb[idx] / tmb_rss, 3)
  df$eval_ratio_vs_tmb[idx] <- round(df$med_eval_sec[idx] / tmb_ev, 3)
  df$ml_ratio_vs_tmb[idx] <- round(df$ml_wall_sec[idx] / tmb_ml, 3)
}

write.csv(df, "lab/jaba_torch/t1b_synth_mac.csv", row.names = FALSE)
writeLines(log_lines, "lab/jaba_torch/t1b_synth_mac.log")
print(df[, c("model", "n", "backend", "peak_rss_mb", "peak_rss_ratio_vs_tmb",
             "ml_wall_sec", "med_eval_sec", "eval_ratio_vs_tmb", "dnll", "max_dpar_se", "max_dse_rel")])
